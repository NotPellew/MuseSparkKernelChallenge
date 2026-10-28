"""Build the np2b roofline tables (ROOFLINE_np2b.md body) from the Phase-0 measurements.

Inputs (lab/results/fusion/):
  np2b_nsys_cuda_gpu_trace.csv + np2b_nsys.order.json   job 0235  per-kernel start / duration in graph replays
  np2b_ncu_raw.csv                                       job 0235  per-kernel DRAM / L2 bytes, tensor-pipe %, PM samples
  np2b_ncug_raw.csv                                      job 0235  whole-graph DRAM bytes (one flush per replay)
  route_stats.json                                       job 0245  routing-dependent bytes / FLOPs per shape
  bw_probe.json                                          job 0245  DRAM read ceiling on this H200
  abl*_nsys_cuda_gpu_trace.csv                           jobs 0236 / 0245  glue-kernel ablations
Constants: launch floor 0.66 us plain / 0.59 us with PDL (MEASURED, h200/results/spec/k-graphfloor on okc-h200p);
tensor peak 989 TFLOP/s dense BF16 (ESTIMATED: H100/H200 SXM datasheet at 1.98 GHz).

lost us (per kernel) = incr - max(bytes / BW_ceiling, flops / peak, launch floor), clipped at 0, where incr =
end(k) - end(k-1) is the chain time the kernel adds (the incrs of a replay sum to its span; with PDL a kernel's
duration overlaps its predecessor's, so durations do not). bytes = ncu DRAM read + write with a cold L2 before the
kernel (upper bound in-graph; the whole-graph DRAM total is within 1-3 % of the per-kernel sum, job 0235).

usage: python3 roofline.py <results/fusion> > out.md
"""
import csv
import json
import math
import re
import statistics
import sys

D = sys.argv[1]
PEAK_FLOPS = 989e12
LAUNCH = {True: 0.59, False: 0.66}
HID, DEXP, QKV, OIN = 8192, 4096, 2304, 1024


def label(t):
    b = re.search(r"batch (\d+)", t).group(1)
    return f"{'verify' if 'q_len 8' in t else 'decode'} {b} {'sliding' if 'sliding' in t else 'full'}"


def short(n):
    n = n.replace("void ", "")
    m = re.match(r"(?:<unnamed>::|okc::|qb_[0-9a-f]+::)?([A-Za-z_0-9]+)", n)
    return (m.group(1) if m else n)[:28]


def stage_labels(names):
    lab, stage = [], "qkv"
    for n in names:
        if "attn" in n:
            stage = "attn"
        elif "_boundary1" in n:
            stage = "bnd1"
        elif "_route" in n:
            stage = "route"
        elif "moe" in n:
            stage = "moe"
        elif "_boundary2" in n:
            stage = "bnd2"
        else:
            stage = {"qkv": "qkv", "attn": "o", "o": "o", "bnd1": "pr", "pr": "pr", "route": "moe", "moe": "un",
                     "un": "un", "bnd2": "bnd2"}[stage]
        lab.append(stage)
    return lab


def replays(tag):
    order = json.load(open(f"{D}/{tag}_nsys.order.json"))
    rows = list(csv.DictReader(open(f"{D}/{tag}_nsys_cuda_gpu_trace.csv")))
    rps, cur = [], None
    for r in rows:
        if "reduce_kernel" in r["Name"]:
            cur = []
            rps.append(cur)
        elif cur is not None:
            cur.append((int(r["Start (ns)"]), int(r["Duration (ns)"]), r["Name"], r["GrdX"]))
    for rp in rps:
        while rp and rp[-1][2].startswith("[CUDA memset]"):
            rp.pop()
    return order, rps


def timeline(tag):
    order, rps = replays(tag)
    reps, out = order["reps"], []
    for si, s in enumerate(order["shapes"]):
        rs = rps[si * reps:(si + 1) * reps][2:]
        n = statistics.mode(len(r) for r in rs)
        rs = [r for r in rs if len(r) == n]
        pos = []
        for k in range(n):
            pos.append({"name": rs[0][k][2], "grid": rs[0][k][3],
                        "start": statistics.median(r[k][0] - r[0][0] for r in rs) / 1e3,
                        "dur": statistics.median(r[k][1] for r in rs) / 1e3,
                        "end": statistics.median(r[k][0] + r[k][1] - r[0][0] for r in rs) / 1e3})
        for k, p in enumerate(pos):
            p["gap"] = pos[k + 1]["start"] - p["end"] if k + 1 < n else 0.0
            p["incr"] = p["end"] - (pos[k - 1]["end"] if k else 0.0)
        for p, l in zip(pos, stage_labels([p["name"] for p in pos])):
            p["stage"] = l
        span = statistics.median(max(x[0] + x[1] for x in r) - r[0][0] for r in rs) / 1e3
        out.append({"text": s["text"], "T": s["T"], "pos": pos, "span": span})
    return out


def ncu_rows():
    raw = list(csv.reader(open(f"{D}/np2b_ncu_raw.csv")))
    hdr, units, data = raw[0], raw[1], raw[2:]
    col = {h: i for i, h in enumerate(hdr)}

    def num(r, k):
        try:
            return float(r[col[k]].split("(")[0].strip().replace(",", ""))
        except (KeyError, ValueError):
            return float("nan")

    def scale(k):
        return {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}.get(units[col[k]], 1)

    def inst(r, k):
        v = r[col[k]]
        if "(" not in v:
            return []
        return [float(x.strip().replace(",", "") or 0) for x in v[v.index("(") + 1:v.rindex(")")].split(";")]
    out = []
    for r in data:
        pm = inst(r, "TPC.TriageCompute.sm__cycles_active.avg")
        ivl = num(r, "profiler__pmsampler_interval_time")
        nz = [i for i, v in enumerate(pm) if v > 0]
        low = sum(1 for v in pm[nz[0]:nz[-1] + 1] if v / (ivl * 1980) < 0.5) * ivl if nz else float("nan")
        out.append({"ncu_us": num(r, "gpu__time_duration.sum") * (1e-3 if units[col["gpu__time_duration.sum"]] == "nsecond" else 1),
                    "dram": num(r, "dram__bytes_read.sum") * scale("dram__bytes_read.sum")
                    + num(r, "dram__bytes_write.sum") * scale("dram__bytes_write.sum"),
                    "l2": num(r, "lts__t_bytes.sum") * scale("lts__t_bytes.sum"),
                    "tensor_pct": num(r, "TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed"),
                    "low50": low, "waves": num(r, "launch__waves_per_multiprocessor")})
    return out


TL = timeline("np2b")
NC = ncu_rows()
RS = json.load(open(f"{D}/route_stats.json"))
BW = json.load(open(f"{D}/bw_probe.json"))
BW_CEIL = max(x["tbs"] for x in BW["read"]) * 1e12
CURVE = sorted((x["mb"], x["us"]) for x in BW["read"] if x["ctas_per_sm"] == 8)


def t_curve(nbytes):
    """MEASURED (0245) time of one streaming read kernel of this size, cold L2, ramp + tail included."""
    mb = nbytes / 1e6
    if mb <= CURVE[0][0]:
        return CURVE[0][1]
    for (a, ta), (b, tb) in zip(CURVE, CURVE[1:]):
        if a <= mb <= b:
            return ta + (tb - ta) * (mb - a) / (b - a)
    return CURVE[-1][1] * mb / CURVE[-1][0]
W = [46 if "sliding" in s["text"] else 16 for s in TL]
SW = sum(W)

ki = 0
for si, s in enumerate(TL):
    rs = RS["shapes"][si]
    pdl = s["T"] <= 32
    for p in s["pos"]:
        n = NC[ki]
        ki += 1
        p.update(n)
        st = p["stage"]
        fl = {"qkv": rs["dense_flops"]["qkv"], "o": rs["dense_flops"]["o"], "un": rs["dense_flops"]["un"],
              "attn": rs["attn_flops"], "moe": rs["moe_flops"]}.get(st, 0)
        if st == "pr":
            two = sum(1 for q in s["pos"] if q["stage"] == "pr") == 2
            first = next(q for q in s["pos"] if q["stage"] == "pr") is p
            fl = 2 * s["T"] * HID * (DEXP if first else 512) if two else rs["dense_flops"]["pr"]
        p["flops"] = fl
        p["t_bw"] = p["dram"] / BW_CEIL * 1e6
        p["t_fl"] = fl / PEAK_FLOPS * 1e6
        p["t_launch"] = LAUNCH[pdl]
        p["floor"] = max(p["t_bw"], p["t_fl"], p["t_launch"])
        p["bound"] = ["memory", "compute", "launch"][[p["t_bw"], p["t_fl"], p["t_launch"]].index(p["floor"])]
        p["lost"] = max(p["incr"] - p["floor"], 0.0)
        p["floor_c"] = max(t_curve(p["dram"]) if p["stage"] not in ("bnd1", "route", "bnd2") else 0.0, p["t_fl"], p["t_launch"])
        p["lost_c"] = max(p["incr"] - p["floor_c"], 0.0)
assert ki == len(NC), (ki, len(NC))


def gain(si, us):
    span = TL[si]["span"]
    return W[si] / SW * math.log(span / max(span - us, 1e-9)) * 100


L = []
L.append(f"Ceiling: DRAM read {BW_CEIL / 1e12:.2f} TB/s (MEASURED 0245, best of the bw_probe curve); tensor "
         f"{PEAK_FLOPS / 1e12:.0f} TFLOP/s (ESTIMATED, datasheet); launch floor 0.59 us with PDL (T <= 32) / 0.66 us "
         "plain (MEASURED k-graphfloor).\n")
for si, s in enumerate(TL):
    lost = sum(p["lost"] for p in s["pos"])
    L.append(f"### {label(s['text'])} (T={s['T']}, weight {W[si]}): span {s['span']:.1f} us (MEASURED 0235), "
             f"sum of floors {sum(p['floor'] for p in s['pos']):.1f} us, **lost {lost:.1f} us = "
             f"{lost / s['span'] * 100:.0f} % of span**\n")
    L.append("| # | stage | kernel | grid | waves (last-wave fill) | incr us | dur us | gap us | DRAM MB | TB/s | GFLOP | % peak | tensor pipe % | "
             "<50 % SM us | floor us (bound) | lost us |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, p in enumerate(s["pos"]):
        tbs = p["dram"] / (p["incr"] * 1e-6) / 1e12 if p["incr"] > 0 else float("nan")
        wv = p["waves"]
        fill = (wv - math.floor(wv)) if wv > 1 and wv != math.floor(wv) else (wv if wv < 1 else 1.0)
        L.append(f"| {k} | {p['stage']} | `{short(p['name'])}` | {p['grid']} | {wv:.2f} ({fill:.2f}) | {p['incr']:.2f} | {p['dur']:.2f} | "
                 f"{p['gap']:+.2f} | {p['dram'] / 1e6:.2f} | {tbs:.2f} | {p['flops'] / 1e9:.2f} | "
                 f"{p['t_fl'] / p['incr'] * 100 if p['incr'] > 0 else 0:.1f} | {p['tensor_pct']:.1f} | "
                 f"{p['low50']:.1f} | {p['floor']:.2f} ({p['bound']}) | **{p['lost']:.2f}** |")
    L.append("")

stg = ["qkv", "attn", "o", "bnd1", "pr", "route", "moe", "un", "bnd2"]
L.append("## Lost us per shape and stage (ESTIMATED from MEASURED times / bytes)\n")
L.append("| shape | weight | span | " + " | ".join(stg) + " | total lost | lost % |")
L.append("|---|---|---|" + "---|" * len(stg) + "---|---|")
for si, s in enumerate(TL):
    by = {x: sum(p["lost"] for p in s["pos"] if p["stage"] == x) for x in stg}
    tot = sum(by.values())
    L.append(f"| {label(s['text'])} | {W[si]} | {s['span']:.1f} | " + " | ".join(f"{by[x]:.1f}" for x in stg)
             + f" | **{tot:.1f}** | {tot / s['span'] * 100:.0f} % |")
row = {x: sum(gain(si, sum(p["lost"] for p in s["pos"] if p["stage"] == x)) for si, s in enumerate(TL)) for x in stg}
L.append("| **score gain if recovered (%)** | | | " + " | ".join(f"**{row[x]:.2f}**" for x in stg)
         + f" | **{sum(gain(si, sum(p['lost'] for p in s['pos'])) for si, s in enumerate(TL)):.1f}** | |")
L.append("")
rowc = {x: sum(gain(si, sum(p["lost_c"] for p in s["pos"] if p["stage"] == x)) for si, s in enumerate(TL)) for x in stg}
L.append("## Same, against the MEASURED single-kernel curve (time a lone streaming kernel of the same DRAM bytes needs, "
         "ramp and tail included; glue kernels: launch floor only)\n")
L.append("| shape | " + " | ".join(stg) + " | total lost | lost % |")
L.append("|---|" + "---|" * len(stg) + "---|---|")
for si, s in enumerate(TL):
    by = {x: sum(p["lost_c"] for p in s["pos"] if p["stage"] == x) for x in stg}
    tot = sum(by.values())
    L.append(f"| {label(s['text'])} | " + " | ".join(f"{by[x]:.1f}" for x in stg) + f" | **{tot:.1f}** | {tot / s['span'] * 100:.0f} % |")
L.append("| **score gain if recovered (%)** | " + " | ".join(f"**{rowc[x]:.2f}**" for x in stg)
         + f" | **{sum(gain(si, sum(p['lost_c'] for p in s['pos'])) for si, s in enumerate(TL)):.1f}** | |")
L.append("")
L.append("## Ranked: lost us x score weight (score gain if that stage's lost time were recovered, all shapes)\n")
L.append("| rank | stage | score gain % (vs asymptote) | score gain % (vs single-kernel curve) | lost us vs asymptote by shape (d1s d1f d16s d16f d32s d32f v1s v1f v16s v16f v32s v32f) |")
L.append("|---|---|---|---|---|")
for r_, (x, g) in enumerate(sorted(row.items(), key=lambda t: -t[1]), 1):
    L.append(f"| {r_} | {x} | **{g:.2f}** | {rowc[x]:.2f} | " + " ".join(
        f"{sum(p['lost'] for p in s['pos'] if p['stage'] == x):.1f}" for s in TL) + " |")
print("\n".join(L))
json.dump([{"text": s["text"], "span": s["span"], "pos": s["pos"]} for s in TL], open(f"{D}/roofline_np2b.json", "w"), indent=0)
