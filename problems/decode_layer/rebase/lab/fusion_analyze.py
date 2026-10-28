"""Phase-0 analysis: per-kernel timeline table and ranked boundaries from fusion_profile.sh outputs.

nsys (20 cold-L2 graph replays per shape): per kernel position the median start / duration, the gap to the next
kernel (negative = PDL overlap) and the exclusive increment `incr` = end(k) - end(k-1) (what the chain advances while
kernel k is the last one running; with PDL a kernel starts early and waits, so its duration overlaps its predecessor).
ncu (one replay, every kernel node, cold L2 before EACH kernel): duration, DRAM bytes, grid / waves, SM active
fraction (avg / max over SMs), PM-sampled SM activity over time -> time at < 50% (ramp = leading run, tail = trailing).
Boundaries: the stage pair (k, k+1), with the analytic bytes of the intermediates handed across it (from the code in
_after_attention / kernel_fn), and a fusion-saving bound: gap (if > 0) + tail(k) + ramp(k+1) + launch (0.6 us) +
the intermediate round trip at L2 speed. Ranked by score weight x saving / shape time (the score is a weighted
geomean of per-shape speedups, so a us at decode 1 is worth ~6x one at verify 32 full).

usage: python3 fusion_analyze.py <results/fusion> <tag> [--md OUT.md]
"""
import csv
import json
import math
import re
import statistics
import sys

D, TAG = sys.argv[1], sys.argv[2]
MD = sys.argv[sys.argv.index("--md") + 1] if "--md" in sys.argv else None
HID, DEXP, QKV, OIN, NEXP = 8192, 4096, 2304, 1024, 256
LAUNCH_US = 0.6         # graph node launch, H200 probe k-graphfloor (0.66, 0.59 with PDL)
L2_BW = 7.0e12          # B/s, conservative H200 L2 read+write for the round trip of an L2-resident intermediate


def short(n):
    n = n.replace("void ", "")
    m = re.match(r"(?:<unnamed>::|okc::|qb_[0-9a-f]+::)?([A-Za-z_0-9]+)(<[^>(]*>)?", n)
    base = m.group(1) if m else n[:30]
    tpl = re.sub(r"\(int\)|\(bool\)", "", m.group(2) or "") if m else ""
    return (base + tpl)[:48]


def stage_labels(names):
    """qkv, attn, o, bnd1, pr, route, moe, un, bnd2 by position (GEMM-like kernels named by the stage they sit in)."""
    lab, stage = [], "qkv"
    for n in names:
        if "attn" in n or "flash" in n.lower():
            stage = "attn"
        elif "_boundary1" in n or "_bnd1" in n or "_gemm_o" in n:
            stage = "bnd1"
        elif "_route" in n:
            stage = "route"
        elif "moe" in n or "marlin" in n.lower():
            stage = "moe"
        elif "_boundary2" in n or "_bnd2" in n:
            stage = "bnd2"
        else:   # a GEMM or helper: the stage after the last labelled one
            stage = {"qkv": "qkv", "attn": "o", "o": "o", "bnd1": "pr", "pr": "pr", "route": "moe",
                     "moe": "un", "un": "un", "bnd2": "bnd2"}[stage]
        lab.append(stage)
    return lab


def inter_bytes(T, frm, to, slice_un):
    """Analytic bytes written by stage `frm` and read by stage `to` (np2b's tensors, per call)."""
    un_n = 1024 if slice_un else HID
    tbl = {("qkv", "attn"): T * QKV * 2 * 2,                    # qkv bf16 written, read
           ("attn", "o"): T * OIN * 2 * 2,                        # o_in bf16 (norm * gate applied)
           ("o", "bnd1"): T * HID * 2 * 2,                        # o-proj out bf16 [1, T, 8192] (bfp / v18)
           ("bnd1", "pr"): T * HID * 2 * 2 + T * HID * 4,          # h bf16 w+r, s1 fp32 written (read by bnd2)
           ("pr", "route"): (T * DEXP * 2 + T * NEXP * 4) * 2,    # pooled bf16 + logits fp32
           ("route", "moe"): (T * DEXP * 2 + T * 8 * 12) * 2,      # xm bf16 + ids / lids / wts
           ("moe", "un"): T * DEXP * 2 * 2,                       # m bf16
           ("un", "bnd2"): T * un_n * 2 * 2 + T * HID * 4}         # un out bf16 + s1 fp32 read
    return tbl.get((frm, to), 0)


# ------------------------------------------------------------------ nsys
order = json.load(open(f"{D}/{TAG}_nsys.order.json"))
rows = list(csv.DictReader(open(f"{D}/{TAG}_nsys_cuda_gpu_trace.csv")))
reps = order["reps"]
replays, cur = [], None
for r in rows:
    n = r["Name"]
    if "reduce_kernel" in n:
        cur = []
        replays.append(cur)
        continue
    if n.startswith("[CUDA memset]") and cur is not None and False:
        continue
    if cur is not None:
        cur.append((int(r["Start (ns)"]), int(r["Duration (ns)"]), n, r["GrdX"], r["BlkX"]))
for rp in replays:   # drop the memset that precedes the next flush (outside the graph)
    while rp and rp[-1][2].startswith("[CUDA memset]"):
        rp.pop()
shapes = order["shapes"]
assert len(replays) == reps * len(shapes), (len(replays), reps, len(shapes))
NS = {}
for si, s in enumerate(shapes):
    rs = replays[si * reps:(si + 1) * reps][2:]           # drop 2 warm replays
    cnt = statistics.mode(len(r) for r in rs)
    rs = [r for r in rs if len(r) == cnt]
    names = [k[2] for k in rs[0]]
    pos = []
    for k in range(cnt):
        st = [r[k][0] - r[0][0] for r in rs]
        du = [r[k][1] for r in rs]
        en = [r[k][0] + r[k][1] - r[0][0] for r in rs]
        pos.append({"name": names[k], "short": short(names[k]), "grid": rs[0][k][3], "block": rs[0][k][4],
                    "start": statistics.median(st) / 1e3, "dur": statistics.median(du) / 1e3,
                    "end": statistics.median(en) / 1e3})
    span = statistics.median(max(x[0] + x[1] for x in r) - r[0][0] for r in rs) / 1e3
    for k, p in enumerate(pos):
        p["gap"] = (pos[k + 1]["start"] - p["end"]) if k + 1 < cnt else 0.0
        p["incr"] = p["end"] - (pos[k - 1]["end"] if k else 0.0)
    lab = stage_labels(names)
    for p, l in zip(pos, lab):
        p["stage"] = l
    NS[si] = {"pos": pos, "span": span, "n": len(rs)}

# ------------------------------------------------------------------ ncu (optional)
NCU = {}
try:
    raw = list(csv.reader(open(f"{D}/{TAG}_ncu_raw.csv")))
    hdr, units, data = raw[0], raw[1], raw[2:]
    col = {h: i for i, h in enumerate(hdr)}

    def num(row, key):
        v = row[col[key]] if key in col else ""
        v = v.split("(")[0].strip().replace(",", "")
        try:
            return float(v)
        except ValueError:
            return float("nan")

    def inst(row, key):
        v = row[col[key]] if key in col else ""
        if "(" not in v:
            return []
        out = []
        for x in v[v.index("(") + 1:v.rindex(")")].split(";"):
            x = x.strip().replace(",", "")
            try:
                out.append(float(x))
            except ValueError:
                out.append(0.0)
        return out

    def unit_scale(key, base):
        u = units[col[key]] if key in col else ""
        return {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "ns": 1e-3, "us": 1, "usecond": 1, "nsecond": 1e-3,
                "msecond": 1e3, "ms": 1e3}.get(u, base)
    act_col = "TPC.TriageCompute.sm__cycles_active.avg" if "TPC.TriageCompute.sm__cycles_active.avg" in col else None
    CLOCK_GHZ = 1.98     # the dev box's SM clock is locked (nvidia-smi -lgc 1980), ncu --clock-control none
    kern = [r for r in data]
    ki = 0
    for si, s in enumerate(shapes):
        nk = sum(1 for p in NS[si]["pos"] if not p["name"].startswith("[CUDA"))
        lst = kern[ki:ki + nk]
        ki += nk
        out = []
        for r in lst:
            dur = num(r, "gpu__time_duration.sum") * unit_scale("gpu__time_duration.sum", 1e-3)
            rd = num(r, "dram__bytes_read.sum") * unit_scale("dram__bytes_read.sum", 1)
            wr = num(r, "dram__bytes_write.sum") * unit_scale("dram__bytes_write.sum", 1)
            act_avg, act_max = num(r, "sm__cycles_active.avg"), num(r, "sm__cycles_active.max")
            el = num(r, "gpc__cycles_elapsed.max")
            ramp = tail = low = float("nan")
            if act_col:
                vals = inst(r, act_col)
                ivl = num(r, "profiler__pmsampler_interval_time")     # us per sample
                nz = [i for i, v in enumerate(vals) if v > 0]
                if nz and ivl == ivl:
                    win = vals[nz[0]:nz[-1] + 1]            # the samples that overlap the kernel
                    fr = [v / (ivl * CLOCK_GHZ * 1e3) for v in win]   # fraction of SMs active in that sample
                    low = sum(1 for v in fr if v < 0.5) * ivl
                    i0 = next((i for i, v in enumerate(fr) if v >= 0.5), len(fr))
                    i1 = next((i for i, v in enumerate(reversed(fr)) if v >= 0.5), len(fr))
                    ramp, tail = i0 * ivl, i1 * ivl
                    if i0 == len(fr):                          # never reaches 50%: the whole kernel is "low"
                        ramp, tail = low, 0.0
            out.append({"kname": r[col["Kernel Name"]] if "Kernel Name" in col else "", "dur": dur, "rd": rd, "wr": wr,
                        "bw": (rd + wr) / (dur * 1e-6) / 1e12 if dur > 0 else float("nan"),
                        "act": act_avg / el if el else float("nan"), "actmax": act_max / el if el else float("nan"),
                        "waves": num(r, "launch__waves_per_multiprocessor"), "low": low, "ramp": ramp, "tail": tail})
        NCU[si] = out
    print(f"ncu: {len(kern)} kernel rows, PM activity column: {act_col}", file=sys.stderr)
except FileNotFoundError:
    print("ncu: no raw csv yet", file=sys.stderr)

# ------------------------------------------------------------------ tables
W = {s["i"]: (46 if "sliding" in s["text"] else 16) for s in shapes}
SW = sum(W.values())
lines = []


def P(x=""):
    lines.append(x)


def label(s):
    t = s["text"]
    b = re.search(r"batch (\d+)", t).group(1)
    return f"{'verify' if 'q_len 8' in t else 'decode'} {b} {'sliding' if 'sliding' in t else 'full'}"


bounds = []
for si, s in enumerate(shapes):
    pos, span = NS[si]["pos"], NS[si]["span"]
    nc = NCU.get(si, [])
    kpos = [p for p in pos if not p["name"].startswith("[CUDA")]
    for p, n in zip(kpos, nc):
        p.update({f"ncu_{k}": v for k, v in n.items()})
    P(f"### {label(s)} (T={s['T']}, weight {W[si]}): span {span:.1f} us, {len(pos)} ops, {NS[si]['n']} replays")
    P()
    P("| # | stage | kernel | grid | dur us | incr us | gap→next | ncu us | DRAM R+W MB | TB/s | SM act avg/max | waves | <50% us (ramp/tail) |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, p in enumerate(pos):
        nc_ = "ncu_dur" in p
        P(f"| {k} | {p['stage']} | `{p['short']}` | {p['grid']} | {p['dur']:.2f} | {p['incr']:.2f} | {p['gap']:+.2f} | "
          + (f"{p['ncu_dur']:.2f} | {(p['ncu_rd'] + p['ncu_wr']) / 1e6:.2f} | {p['ncu_bw']:.2f} | "
             f"{p['ncu_act']:.2f}/{p['ncu_actmax']:.2f} | {p['ncu_waves']:.2f} | "
             f"{p['ncu_low']:.2f} ({p['ncu_ramp']:.2f}/{p['ncu_tail']:.2f}) |" if nc_ else " | | | | | |"))
    P()
    slice_un = s["T"] <= 8
    for k in range(len(pos) - 1):
        a, b = pos[k], pos[k + 1]
        if a["stage"] == b["stage"]:
            continue
        ib = inter_bytes(s["T"], a["stage"], b["stage"], slice_un)
        tail = a.get("ncu_tail", 0.0) if not math.isnan(a.get("ncu_tail", float("nan"))) else 0.0
        ramp = b.get("ncu_ramp", 0.0) if not math.isnan(b.get("ncu_ramp", float("nan"))) else 0.0
        save = max(a["gap"], 0.0) + tail + ramp + LAUNCH_US + ib / L2_BW * 1e6
        bounds.append({"shape": label(s), "si": si, "w": W[si], "T": s["T"], "pair": f"{a['stage']}→{b['stage']}",
                       "gap": a["gap"], "tail": tail, "ramp": ramp, "bytes": ib, "save": save, "span": span,
                       "score": W[si] / SW * math.log(span / max(span - save, 1e-9)) * 100})

P("## Boundaries ranked (sum over shapes of weight x saving / shape span)")
P()
agg = {}
for b in bounds:
    a = agg.setdefault(b["pair"], {"score": 0.0, "save": [], "bytes": 0, "rows": []})
    a["score"] += b["score"]
    a["rows"].append(b)
P("| boundary | est. score gain % (sum) | per shape: saving us (gap / tail / ramp / bytes) |")
P("|---|---|---|")
for pair, a in sorted(agg.items(), key=lambda t: -t[1]["score"]):
    per = "; ".join(f"{r['shape']}: {r['save']:.1f} ({r['gap']:+.1f}/{r['tail']:.1f}/{r['ramp']:.1f}/{r['bytes'] / 1e6:.2f} MB)"
                    for r in a["rows"])
    P(f"| {pair} | {a['score']:.2f} | {per} |")
P()
P("## Kernel time by stage (incr us, i.e. the chain time each stage adds) and share of span")
P()
stg = ["qkv", "attn", "o", "bnd1", "pr", "route", "moe", "un", "bnd2"]
P("| shape | span | " + " | ".join(stg) + " |")
P("|---|---|" + "---|" * len(stg))
for si, s in enumerate(shapes):
    pos, span = NS[si]["pos"], NS[si]["span"]
    by = {x: sum(p["incr"] for p in pos if p["stage"] == x) for x in stg}
    P(f"| {label(s)} | {span:.1f} | " + " | ".join(f"{by[x]:.1f} ({by[x] / span * 100:.0f}%)" for x in stg) + " |")
txt = "\n".join(lines) + "\n"
if MD:
    open(MD, "w").write(txt)
print(txt)


# ------------------------------------------------------------------ excess over the memory floor + fusion candidates
BW_ACH = 4.0e12          # B/s: best streaming rate seen in-chain on this box (attention 3.98, pooler 3.83 TB/s)
GLUE = ("bnd1", "route", "bnd2")


def stage_stats(si):
    pos = NS[si]["pos"]
    st = {}
    for p in pos:
        x = st.setdefault(p["stage"], {"incr": 0.0, "bytes": 0.0, "ramp": 0.0, "tail": 0.0})
        x["incr"] += p["incr"]
        x["bytes"] += p.get("ncu_rd", 0.0) + p.get("ncu_wr", 0.0)
    for k, x in st.items():
        x["floor"] = x["bytes"] / (L2_BW if k in GLUE else BW_ACH) * 1e6
        x["excess"] = max(x["incr"] - x["floor"], 0.0)
    return st


def gain(si, save):
    span = NS[si]["span"]
    return W[si] / SW * math.log(span / max(span - max(save, 0.0), 1e-9)) * 100


SS = {si: stage_stats(si) for si in NS}
txt2 = []
txt2.append("\n## Where the chain time goes beyond the memory floor (incr - bytes / BW; BW = 4.0 TB/s DRAM, "
            "7 TB/s L2 for the glue kernels)\n")
txt2.append("| shape | span | " + " | ".join(stg) + " |")
txt2.append("|---|---|" + "---|" * len(stg))
for si, s in enumerate(shapes):
    st = SS[si]
    txt2.append(f"| {label(s)} | {NS[si]['span']:.1f} | " + " | ".join(
        f"{st[x]['excess']:.1f}" if x in st else "-" for x in stg) + " |")
tot = {x: sum(gain(si, SS[si][x]["excess"]) for si in NS if x in SS[si]) for x in stg}
txt2.append("| **score % if the excess were 0** | | " + " | ".join(f"**{tot[x]:.2f}**" for x in stg) + " |")

SYNC = 1.5    # us: one grid-wide reduction (atomics + flag) replacing a kernel boundary inside the fused kernel
CANDS = {
    "F1 o-proj epilogue + boundary1 (o→bnd1)": lambda st: st["bnd1"]["excess"] - SYNC,
    "F2 unpooler epilogue + boundary2 (un→bnd2)": lambda st: st["bnd2"]["excess"] - SYNC,
    "F3 routing into the MoE prologue (route→moe)": lambda st: st["route"]["excess"] - 0.5,
    "F3b routing into the pooler/router epilogue (pr→route)": lambda st: st["route"]["excess"] - SYNC,
    "F4 attention epilogue → o-proj (attn→o)": lambda st: min(st["o"]["excess"], 1.0),
    "F5 qkv → attention prologue (qkv→attn)": lambda st: min(st["attn"]["excess"], 1.0),
    "F6 persistent chain attn..bnd2 (T <= 32 only)": lambda st: (st["bnd1"]["excess"] + st["route"]["excess"]
                                                                  + st["bnd2"]["excess"] - 2 * SYNC + 4 * 0.6),
    "M  MoE kernel at 4.0 TB/s (not a fusion)": lambda st: st["moe"]["excess"],
    "P  pooler/router GEMM at 4.0 TB/s (not a fusion)": lambda st: st["pr"]["excess"],
    "A  attention at 4.0 TB/s (not a fusion)": lambda st: st["attn"]["excess"],
}
txt2.append("\n## Fusion / efficiency candidates ranked by estimated score gain (sum over the 12 shapes of "
            "weight x ln(span / (span - saving)))\n")
hdr = [label(s).replace("decode", "d").replace("verify", "v").replace("sliding", "s").replace("full", "f") for s in shapes]
txt2.append("| candidate | score gain % | " + " | ".join(hdr) + " |")
txt2.append("|---|---|" + "---|" * len(hdr))
rank = []
for name, fn in CANDS.items():
    sav = {}
    for si, s in enumerate(shapes):
        if name.startswith("F6") and s["T"] > 32:
            sav[si] = 0.0
            continue
        try:
            sav[si] = max(fn(SS[si]), 0.0)
        except KeyError:
            sav[si] = 0.0
    g = sum(gain(si, v) for si, v in sav.items())
    rank.append((g, name, sav))
for g, name, sav in sorted(rank, key=lambda t: -t[0]):
    txt2.append(f"| {name} | **{g:.2f}** | " + " | ".join(f"{sav[si]:.1f}" for si in range(len(shapes))) + " |")
t2 = "\n".join(txt2) + "\n"
if MD:
    open(MD, "a").write(t2)
print(t2)
