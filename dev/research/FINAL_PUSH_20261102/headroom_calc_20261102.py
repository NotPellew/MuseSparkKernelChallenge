#!/usr/bin/env python3
"""Portable decode headroom calculator (2026-11-02, for PORTABLE_HEADROOM_20261102.md). CPU only, stdlib only.

Reads the two judge profiles of the best portable decode files (keell p3_sow4b 39e82c36, p3_sow6 2d1e5d4a), maps every
profiled kernel to a layer stage (regex on the printed kernel name; mapping from the keell source, see STAGES), and
prints markdown tables: measured spans, practical floors, gaps, and board impact under the judge's load model
(per load: 46 sliding + 16 full shapes; board = geometric mean over the 6 loads of SGLang load time / our load time).

Floors (CLAIMED model, constants below): bytes / R_STREAM or FLOPs / F_PEAK, whichever is larger, plus C_KERNEL per
kernel launch (a real dependent kernel cannot cost less than one PDL hand-off + first-byte latency + tail drain).
Bytes are what the portable file must move: the 12-bit lossless dense codec at T <= 32 (sk2 kernels), BF16 at T >= 128
(cuBLAS nvjet), NVFP4 experts (0.5 + 1/16 B per weight) for the mean distinct local experts back-solved from the judge's
own speed_of_light_ns (ft1_floors.backsolve; ROUTER_DISTINCT below), FP8 K+V for the mean attended length.

Usage: python3 -I headroom_calc_20261102.py [--json out.json]
"""
import argparse
import json
import math
import pathlib
import re
import statistics

REPO = pathlib.Path(__file__).resolve().parents[3]
PROF = REPO / "problems/decode_layer/pubbase_20261102/keell/profiles"
FILES = {"4b": PROF / "cand_keell_p3_sow4b.39e82c36037e4d3d.json", "6": PROF / "cand_keell_p3_sow6.2d1e5d4aa3134185.json"}

R_STREAM = 4.0e12      # B/s, practical large-stream HBM rate (MEASURED ours: TMA 4.05 TB/s at 512 MB, KB infra.md:156)
F_PEAK = 900e12        # FLOP/s, judge clocks 1.70-1.79 GHz (KB infra.md:156); cuBLAS measured peak 807 (KB G-1)
C_KERNEL = 1.2         # us per kernel launch, trxphxle MEASURED: deleting one glue launch saves 1.2-2.0 us
H, QS, KVS, QKV, DE, NE = 8192, 1024, 128, 2304, 4096, 256
EXPERT_B = 3 * DE * DE * (0.5 + 1 / 16)          # 28.31 MB per expert, NVFP4 + E4M3 scales
ROUTER_DISTINCT = {"decode 1": 2.50, "decode 16": 7.53, "decode 32": 9.00, "verify 1": 7.50, "verify 16": 18.44,
                   "verify 32": 21.35}            # back-solved from the judge SOL (mean of the s / f values)
STAGE_ORDER = ["qkv", "attention", "o", "boundary1", "pooler+router", "route", "MoE", "unpooler", "boundary2"]
SHORT = {"decode 1": "d1", "decode 16": "d16", "decode 32": "d32", "verify 1": "v1", "verify 16": "v16",
         "verify 32": "v32"}


def regime(T):
    return "t8" if T <= 8 else "t16" if T <= 16 else "t32" if T <= 32 else "big"


STAGES = {  # regex on the profile's printed kernel name -> stage (keell source: graft b1 / b2c, sk2 template args)
    "t8": [(r"sk2_kernel(_narrow\w*)?<1, 8, 3,", "qkv"), (r"attn_kernel", "attention"),
           (r"sk2_kernel<1, 8, 4, 1, 4, 1, 4,", "o"), (r"glue_cluster_boundary", "boundary1"),
           (r"sk2_kernel_gle", "pooler+router"), (r"_graft_route", "route"), (r"sow_kernel|moe_fused", "MoE"),
           (r"sk2_kernel<1, 8, 1, 1, 8, 2, 4,", "unpooler"), (r"_boundary2", "boundary2")],
    "t16": [(r"sk2_kernel<1, 16, 3,", "qkv"), (r"attn_kernel", "attention"), (r"sk2_kernel<1, 16, 4, 1, 4, 1, 4,", "o"),
            (r"glue_cluster_boundary<4, 32, false", "boundary1"), (r"sk2_kernel<1, 16, 4, 1, 8, 1, 5,", "pooler+router"),
            (r"_sl_tile_route", "route"), (r"moe_fused", "MoE"), (r"sk2_kernel<1, 16, 4, 1, 4, 1, 5,", "unpooler"),
            (r"glue_cluster_boundary<4, 32, true", "boundary2")],
    "t32": [(r"sk2_kernel<2, 32, 3,", "qkv"), (r"attn_kernel", "attention"), (r"sk2_kernel<2, 32, 2, 2, 2, 2, 3,", "o"),
            (r"_graft_row_boundary_pre", "boundary1+2"), (r"sk2_kernel<2, 32, 4, 1, 8, 1, 3,", "pooler+router"),
            (r"_sl_tile_route", "route"), (r"moe_fused", "MoE"), (r"sk2_kernel<2, 32, 4, 2, 2, 2, 3,", "unpooler")],
    "big": [(r"nvjet", "dense (4 cuBLAS GEMMs)"), (r"attn_kernel", "attention"), (r"_graft_row_boundary", "boundary1+2"),
            (r"_graft_route", "route"), (r"moe_fused", "MoE")],
}
LINE = re.compile(r"^(?P<name>\S.*?)\s+(?P<us>[\d.]+) µs\s+(?P<share>[\d.]+)%\s+(?P<calls>\d+)\s*$")


def parse_report(text):
    rows = []
    for ln in text.splitlines():
        m = LINE.match(ln)
        if m and not ln.startswith(("total", "GPU busy")):
            rows.append((m["name"], float(m["us"]), int(m["calls"])))
    return rows


def stage_spans(rows, T):
    out = {}
    for name, us, calls in rows:
        for rx, st in STAGES[regime(T)]:
            if re.search(rx, name):
                out[st] = out.get(st, 0.0) + us
                break
        else:
            raise SystemExit(f"unmapped kernel at T={T}: {name}")
    if "boundary1+2" in out:                       # two calls of one kernel: split evenly (equal bytes)
        out["boundary1"] = out["boundary2"] = out.pop("boundary1+2") / 2
    return out


def floors(case):
    """practical floor per stage (us) = max(bytes / R, flops / F) + C_KERNEL per launch, and the bytes / flops used"""
    b, q = case["batch"], case.get("q_len", 1)
    T = b * q
    load = case["load"]
    full = case["layer"] == "full"
    codec = T <= 32                                 # sk2 12-bit codec at T <= 32, BF16 cuBLAS above
    wb = 1.5 if codec else 2.0
    unp_rows = 1024 if T <= 8 else H
    router_rows_b = NE * H * 4                      # FP32 at T <= 8, BF16 hi + lo above: same bytes
    attended = (80000 if full else 2048) + q - 1    # mean length (agentic spread is symmetric), plus the new tokens
    kv_tok = b * attended
    act_b = T * H * 12                              # one boundary: read BF16 branch + FP32 stream, write FP32 + BF16
    st = {
        "qkv": (QKV * H * wb, 2 * T * QKV * H, 1),
        "attention": (kv_tok * KVS * 2, 4 * kv_tok * q * QS, 1),
        "o": (H * QS * wb, 2 * T * H * QS, 1),
        "boundary1": (act_b, 0, 1),
        "pooler+router": (DE * H * wb + router_rows_b, 2 * T * (DE * H + NE * H * (1 if T <= 8 else 2)), 1),
        "route": (T * NE * 4, 0, 1),
        "MoE": (ROUTER_DISTINCT[load] * EXPERT_B, 2 * T * 8 / 8 * 1.5 * 3 * DE * DE, 1),   # flops: busiest GPU ~1.5x mean routes (CLAIMED), never binding
        "unpooler": (unp_rows * DE * wb, 2 * T * unp_rows * DE, 1),
        "boundary2": (act_b, 0, 1),
    }
    out = {}
    for k, (by, fl, n) in st.items():
        out[k] = {"bytes": by, "flops": fl, "stream_us": 1e6 * max(by / R_STREAM, fl / F_PEAK), "launches": n}
    if T > 32:                                      # the four dense GEMMs as one row (cuBLAS kernel -> GEMM map INFERRED)
        d = {"bytes": 0.0, "flops": 0.0, "stream_us": 0.0, "launches": 4}
        for k in ("qkv", "o", "pooler+router", "unpooler"):
            d["bytes"] += out[k]["bytes"]
            d["flops"] += out[k]["flops"]
            d["stream_us"] += out[k]["stream_us"]
            del out[k]
        out["dense (4 cuBLAS GEMMs)"] = d
    for v in out.values():
        v["floor_us"] = v["stream_us"] + C_KERNEL * v["launches"]
    return out


def board(times, base):
    """geomean over loads of (46 * sglang_s + 16 * sglang_f) / (46 * ours_s + 16 * ours_f)"""
    loads = {}
    for (load, layer), t in times.items():
        w = 46 if layer == "sliding" else 16
        lo = loads.setdefault(load, [0.0, 0.0])
        lo[0] += w * base[(load, layer)]
        lo[1] += w * t
    return math.exp(statistics.fmean(math.log(s / o) for s, o in loads.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    data = {k: json.loads(p.read_text()) for k, p in FILES.items()}
    shapes = []
    for i, bm in enumerate(data["4b"]["benchmarks"]):
        c = bm["case"]
        T = c["batch"] * c.get("q_len", 1)
        key = (c["load"], c["layer"])
        rec = {"key": key, "T": T, "case": c, "per_file": {}}
        for f, d in data.items():
            b2 = d["benchmarks"][i]
            assert (b2["case"]["load"], b2["case"]["layer"]) == key
            rows = parse_report(d["profiles"][i]["report"])
            sp = stage_spans(rows, T)
            rec["per_file"][f] = {"judge_us": b2["median_ns"] / 1e3, "sglang_us": b2["baseline_ns"] / 1e3,
                                  "spans": sp, "sum_spans": sum(sp.values()),
                                  "sol_us": b2["speed_of_light_ns"] / 1e3}
        pf = rec["per_file"]
        rec["judge_us"] = statistics.fmean(v["judge_us"] for v in pf.values())
        rec["sglang_us"] = statistics.fmean(v["sglang_us"] for v in pf.values())
        rec["sum_spans"] = statistics.fmean(v["sum_spans"] for v in pf.values())
        rec["spans"] = {k: statistics.fmean(v["spans"].get(k, 0.0) for v in pf.values()) for k in pf["4b"]["spans"]}
        rec["floors"] = floors(c)
        rec["scale"] = rec["judge_us"] / rec["sum_spans"]   # spans -> critical-path share (INFERRED)
        shapes.append(rec)

    # wait-stripped duration per stage (INFERRED): a PDL-launched kernel's span includes its wait for the predecessor,
    # so for stages whose work is identical across draws (same T, same weights: everything but attention and MoE) take
    # the MIN over {4b, 6} x {sliding, full} of that T; attention: min over {4b, 6} of the shape; MoE: MEAN over
    # {4b, 6} x {sliding, full} of the load (routing changes the work per draw; the judge median averages it)
    by_T = {}
    for s in shapes:
        by_T.setdefault(s["T"], []).append(s)
    for s in shapes:
        dur = {}
        for k in s["spans"]:
            if k == "attention":
                dur[k] = min(v["spans"][k] for v in s["per_file"].values())
            elif k == "MoE":
                dur[k] = statistics.fmean(v["spans"][k] for s2 in by_T[s["T"]] for v in s2["per_file"].values())
            else:
                dur[k] = min(v["spans"][k] for s2 in by_T[s["T"]] for v in s2["per_file"].values())
        s["dur"] = dur

    base = {s["key"]: s["sglang_us"] for s in shapes}
    ours = {s["key"]: s["judge_us"] for s in shapes}
    b0 = board(ours, base)
    b4b = board({s["key"]: s["per_file"]["4b"]["judge_us"] for s in shapes},
                {s["key"]: s["per_file"]["4b"]["sglang_us"] for s in shapes})
    b6 = board({s["key"]: s["per_file"]["6"]["judge_us"] for s in shapes},
               {s["key"]: s["per_file"]["6"]["sglang_us"] for s in shapes})
    print(f"board model: p3_sow4b {b4b:.4f} (judge 2.1175), p3_sow6 {b6:.4f} (judge 2.1159), mean-of-both base {b0:.4f}")

    def name(s):
        return f"{SHORT[s['key'][0]]}{s['key'][1][0]}"

    stages_all = STAGE_ORDER[:]
    big_rows = ["dense (4 cuBLAS GEMMs)"]
    # ---- table 1: per shape, per stage
    out_rows = []
    for s in shapes:
        rows = []
        for k in list(s["floors"].keys()):
            pass
        order = [k for k in STAGE_ORDER if k in s["floors"]] if s["T"] <= 32 else \
            ["dense (4 cuBLAS GEMMs)", "attention", "boundary1", "route", "MoE", "boundary2"]
        for k in order:
            m4, m6 = s["per_file"]["4b"]["spans"].get(k, 0.0), s["per_file"]["6"]["spans"].get(k, 0.0)
            meas = s["dur"].get(k, 0.0)
            fl = s["floors"][k]["floor_us"]
            gap = max(0.0, meas - fl)
            cp_gap = gap
            t2 = dict(ours)
            t2[s["key"]] = ours[s["key"]] - cp_gap
            imp = board(t2, base) / b0 - 1
            rows.append({"stage": k, "m4b": m4, "m6": m6, "meas": meas, "bytes_MB": s["floors"][k]["bytes"] / 1e6,
                         "gflop": s["floors"][k]["flops"] / 1e9, "stream_us": s["floors"][k]["stream_us"],
                         "floor": fl, "gap": gap, "cp_gap": cp_gap, "board_pct": 100 * imp})
        s["rows"] = rows
        out_rows.append(s)

    for s in shapes:
        print(f"\n#### {name(s)}: {s['key'][0]} {s['key'][1]}, T = {s['T']}; judge {s['per_file']['4b']['judge_us']:.2f} / "
              f"{s['per_file']['6']['judge_us']:.2f} us (4b / 6), SGLang {s['sglang_us']:.1f}, nominal SOL "
              f"{s['per_file']['4b']['sol_us']:.1f}")
        print("| stage | span 4b | span 6 | duration (wait-stripped) | bytes MB | GFLOP | stream floor | practical floor | gap | board if only this closes |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for r in s["rows"]:
            print(f"| {r['stage']} | {r['m4b']:.1f} | {r['m6']:.1f} | {r['meas']:.1f} | {r['bytes_MB']:.1f} | {r['gflop']:.2f} | "
                  f"{r['stream_us']:.1f} | {r['floor']:.1f} | {r['gap']:.1f} | {r['board_pct']:+.2f} % |")
        fsum = sum(r["floor"] for r in s["rows"])
        dsum = sum(r["meas"] for r in s["rows"])
        print(f"| **Σ** | {s['per_file']['4b']['sum_spans']:.1f} | {s['per_file']['6']['sum_spans']:.1f} | {dsum:.1f} | "
              f"{sum(r['bytes_MB'] for r in s['rows']):.0f} | | {sum(r['stream_us'] for r in s['rows']):.1f} | {fsum:.1f} | "
              f"{sum(r['gap'] for r in s['rows']):.1f} | |")
        print(f"| launch gaps / overlap: judge − Σ | {s['per_file']['4b']['judge_us'] - s['per_file']['4b']['sum_spans']:+.1f} | "
              f"{s['per_file']['6']['judge_us'] - s['per_file']['6']['sum_spans']:+.1f} | {s['judge_us'] - dsum:+.1f} | | | | | | |")

    # ---- per-stage board impact summed over shapes (each stage alone at its floor on every shape)
    print("\n### Board impact per stage (that stage alone at its practical floor on all 12 shapes)")
    allk = ["qkv", "o", "pooler+router", "unpooler", "dense (4 cuBLAS GEMMs)", "attention", "boundary1", "route", "MoE",
            "boundary2"]
    groups = {"dense T<=32 (qkv+o+pooler+router+unpooler)": ["qkv", "o", "pooler+router", "unpooler"],
              "dense T>=128 (cuBLAS)": ["dense (4 cuBLAS GEMMs)"], "attention": ["attention"],
              "MoE": ["MoE"], "glue (boundary1+route+boundary2)": ["boundary1", "route", "boundary2"]}
    res = {}
    for g, ks in list(groups.items()) + [(k, [k]) for k in allk]:
        t2 = dict(ours)
        for s in shapes:
            for r in s["rows"]:
                if r["stage"] in ks:
                    t2[s["key"]] -= r["cp_gap"]
        res[g] = board(t2, base)
        print(f"| {g} | {res[g]:.4f} | {100 * (res[g] / b0 - 1):+.2f} % |")
    t_all = {s["key"]: s["judge_us"] - sum(r["cp_gap"] for r in s["rows"]) for s in shapes}
    t_floor = {s["key"]: sum(r["floor"] for r in s["rows"]) for s in shapes}
    t_stream = {s["key"]: sum(r["stream_us"] for r in s["rows"]) for s in shapes}
    print(f"| all stages at floor (critical-path gaps removed) | {board(t_all, base):.4f} | "
          f"{100 * (board(t_all, base) / b0 - 1):+.2f} % |")
    print(f"| Σ practical floors as the shape time | {board(t_floor, base):.4f} | {100 * (board(t_floor, base) / b0 - 1):+.2f} % |")
    print(f"| Σ stream floors, zero fixed cost | {board(t_stream, base):.4f} | {100 * (board(t_stream, base) / b0 - 1):+.2f} % |")

    # ---- leader
    lead = 2.4884
    need = lead / b0
    print(f"\nleader {lead}: needs x{need:.4f} on the geomean = every load {100 * (1 - 1 / need):.1f} % less time")
    # MoE-only and attention-only shrink factors
    for g, ks in (("MoE", ["MoE"]), ("attention", ["attention"]), ("dense", ["qkv", "o", "pooler+router", "unpooler",
                                                                               "dense (4 cuBLAS GEMMs)"]),
                  ("glue", ["boundary1", "route", "boundary2"])):
        lo, hi = 0.0, 1.0   # fraction of each stage's critical-path time removed
        def f(x):
            t2 = dict(ours)
            for s in shapes:
                for r in s["rows"]:
                    if r["stage"] in ks:
                        t2[s["key"]] -= x * r["meas"]
            return board(t2, base)
        if f(1.0) < lead:
            print(f"  {g} alone: even deleting it entirely gives {f(1.0):.4f} < {lead}")
            continue
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < lead else (lo, mid)
        print(f"  {g} alone must lose {100 * lo:.1f} % of its time on every shape (deleting it: {f(1.0):.4f})")
    # stage shares
    print("\nstage share of the judge time (critical-path scaled spans), per shape:")
    for s in shapes:
        tot = s["judge_us"]
        parts = {}
        for r in s["rows"]:
            g = ("dense" if r["stage"] in ("qkv", "o", "pooler+router", "unpooler", "dense (4 cuBLAS GEMMs)") else
                 "glue" if r["stage"] in ("boundary1", "route", "boundary2") else r["stage"])
            parts[g] = parts.get(g, 0.0) + r["meas"]
        print(f"  {name(s)} {tot:6.1f}: " + ", ".join(f"{g} {v:5.1f} ({100 * v / tot:4.1f} %)" for g, v in parts.items())
              + f", rest (gaps, judge minus durations) {tot - sum(parts.values()):+5.1f}")
    print("\nstage share line label: durations are wait-stripped (see the dur comment), not scaled spans")

    # ---- scenarios (all CLAIMED: model arithmetic on MEASURED durations)
    def scen(fn):
        t2 = {}
        for s in shapes:
            t = s["judge_us"]
            for r in s["rows"]:
                t -= fn(s, r)
            t2[s["key"]] = t
        return board(t2, base)

    def gap_if(cond):
        return lambda s, r: r["gap"] if cond(s, r) else 0.0
    dense = ("qkv", "o", "pooler+router", "unpooler", "dense (4 cuBLAS GEMMs)")
    glue = ("boundary1", "route", "boundary2")
    print("\n### Scenarios (board, change vs base)")
    sc = {
        "MoE at floor, T=1 only (d1)": gap_if(lambda s, r: r["stage"] == "MoE" and s["T"] == 1),
        "MoE at floor, T=8..32 only (v1, d16, d32)": gap_if(lambda s, r: r["stage"] == "MoE" and 8 <= s["T"] <= 32),
        "MoE at floor, T>=128 only (v16, v32)": gap_if(lambda s, r: r["stage"] == "MoE" and s["T"] >= 128),
        "attention at floor, verify full only (v1f, v16f, v32f)": gap_if(
            lambda s, r: r["stage"] == "attention" and s["key"][0].startswith("verify") and s["key"][1] == "full"),
        "attention at floor, decode full only (d1f, d16f, d32f)": gap_if(
            lambda s, r: r["stage"] == "attention" and s["key"][0].startswith("decode") and s["key"][1] == "full"),
        "attention at floor, sliding only (6 shapes)": gap_if(
            lambda s, r: r["stage"] == "attention" and s["key"][1] == "sliding"),
        "dense at floor, T<=32 only": gap_if(lambda s, r: r["stage"] in dense and s["T"] <= 32),
        "dense at floor, T>=128 only": gap_if(lambda s, r: r["stage"] in dense and s["T"] >= 128),
        "glue at floor (b1, route, b2)": gap_if(lambda s, r: r["stage"] in glue),
        "MoE + attention at floor": gap_if(lambda s, r: r["stage"] in ("MoE", "attention")),
        "MoE + attention + dense at floor": gap_if(lambda s, r: r["stage"] in ("MoE", "attention") + dense),
        "everything at floor": gap_if(lambda s, r: True),
        # trxphxle note 4 (CLAIMED): the decode leader vs their base: MoE ~15 %, attention ~21 %, dense ~6.5 % faster
        "trx attribution applied to us (MoE /1.15, attention /1.21, dense /1.065)": lambda s, r: (
            r["meas"] * (1 - 1 / 1.15) if r["stage"] == "MoE" else r["meas"] * (1 - 1 / 1.21) if r["stage"] == "attention"
            else r["meas"] * (1 - 1 / 1.065) if r["stage"] in dense else 0.0),
        # the realistic MoE: SOW-like fixed cost (8.5 us) + WGS-like marginal (one expert 28.31 MB at 4.0 TB/s) on T<=32
        "MoE = 8.5 us + experts at 4.0 TB/s on T<=32 (SOW fixed + stream)": lambda s, r: (
            max(0.0, r["meas"] - (8.5 + r["stream_us"])) if r["stage"] == "MoE" and s["T"] <= 32 else 0.0),
        # big streams at 4.4 TB/s (judge bulk copies 4.42-4.49, guild t/5, CLAIMED) for MoE T>=128 and full attention
        "stretch: MoE T>=128 + full attention at 4.4 TB/s": lambda s, r: (
            max(0.0, r["meas"] - (r["bytes_MB"] * 1e6 / 4.4e12 * 1e6 + C_KERNEL))
            if (r["stage"] == "MoE" and s["T"] >= 128) or (r["stage"] == "attention" and s["key"][1] == "full") else 0.0),
    }
    # the one-layout tax at T = 8 (WGS_FIXEDCOST_NOTE.md section 0: ~6-7 us over TINY2's start / tail), all of T = 8..32
    sc["MoE -6.5 us at T=8..32 (the one-layout tax, if fully recovered)"] = lambda s, r: (
        6.5 if r["stage"] == "MoE" and 8 <= s["T"] <= 32 else 0.0)
    # concrete small-T glue items: route folded into the pooler (-2 us, R3) + a cluster boundary2 at T <= 8 (-1.7 us)
    sc["glue items: route fold (-2 us, T<=8) + cluster b2 (-1.7 us, T<=8)"] = lambda s, r: (
        2.0 if r["stage"] == "route" and s["T"] <= 8 else 1.7 if r["stage"] == "boundary2" and s["T"] <= 8 else 0.0)
    # sensitivity: gaps scaled by judge / sum(durations) (the timed replay overlaps kernels the profile shows serial)
    for g, ks in (("MoE", ("MoE",)), ("attention", ("attention",)), ("dense", dense), ("glue", glue)):
        sc[f"sensitivity, {g} at floor with gaps x judge/Σdur"] = (
            lambda ks: lambda s, r: r["gap"] * s["judge_us"] / sum(x["meas"] for x in s["rows"]) if r["stage"] in ks
            else 0.0)(ks)
    scen_res = {}
    for k, fn in sc.items():
        v = scen(fn)
        scen_res[k] = v
        print(f"| {k} | {v:.4f} | {100 * (v / b0 - 1):+.2f} % |")
    # ---- leader: uniform cut per shape vs this shape's total gap to the practical floors
    print("\n### Leader: a uniform 14.9 % cut per shape against each shape's gap to its practical floors")
    print("| shape | judge (mean) | cut needed | Σ gaps to floor | share of the gap the leader would need | MoE gap | attention gap | dense gap | glue gap |")
    print("|---|---|---|---|---|---|---|---|---|")
    for s in shapes:
        cut = s["judge_us"] * (1 - 1 / need)
        gsum = sum(r["gap"] for r in s["rows"])
        by = {"MoE": 0.0, "attention": 0.0, "dense": 0.0, "glue": 0.0}
        for r in s["rows"]:
            by["dense" if r["stage"] in dense else "glue" if r["stage"] in glue else r["stage"]] += r["gap"]
        print(f"| {name(s)} | {s['judge_us']:.1f} | {cut:.1f} | {gsum:.1f} | {100 * cut / gsum:.0f} % | {by['MoE']:.1f} | "
              f"{by['attention']:.1f} | {by['dense']:.1f} | {by['glue']:.1f} |")
    # ---- per-kernel fixed cost: sk2 dense kernels at T <= 8 (durations vs 12-bit bytes), least squares
    pts = []
    for s in shapes:
        if s["T"] <= 8:
            for r in s["rows"]:
                if r["stage"] in ("qkv", "o", "pooler+router", "unpooler"):
                    pts.append((r["bytes_MB"], r["meas"]))
    n = len(pts)
    mx = statistics.fmean(x for x, _ in pts)
    my = statistics.fmean(y for _, y in pts)
    sl = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    ic = my - sl * mx
    print(f"\nsk2 dense kernels at T<=8 (n={n}): duration = {ic:.2f} us + {sl:.4f} us/MB -> marginal {1 / sl / 1e3 * 1e3:.2f} TB/s")
    for x, y in sorted(set(pts)):
        print(f"  {x:6.1f} MB  {y:5.1f} us  fit {ic + sl * x:5.1f}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps({"board_base": b0, "shapes": [
            {"key": list(s["key"]), "T": s["T"], "judge_us": s["judge_us"], "sglang_us": s["sglang_us"],
             "sum_spans": s["sum_spans"], "scale": s["scale"], "rows": s["rows"]} for s in shapes], "impact": res},
            indent=1))


if __name__ == "__main__":
    main()
