#!/usr/bin/env python3
"""Writes dev/research/megakernel/idle_budget_sonnet.md from idle_budget_data.json (run idle_budget.py first). python3 -I make_report.py"""
import json, math, os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import idle_budget as ib
import agg

D = agg.D
SH, BR = agg.SH, agg.BR
V2 = D["v2bw4"]["shapes"]
JY, JS = ib.JY, ib.JS
SHN = ib.SHAPES
LONG = ["decode 1 sliding", "decode 1 full", "decode 16 sliding", "decode 16 full", "decode 32 sliding", "decode 32 full",
        "verify 1 sliding", "verify 1 full", "verify 16 sliding", "verify 16 full", "verify 32 sliding", "verify 32 full"]
TOK = [1, 1, 16, 16, 32, 32, 8, 8, 128, 128, 256, 256]
WT = ib.W
KNUM = {"qkv": "K1", "attn": "K2", "o": "K3", "b1": "K4", "pr": "K5", "rt2": "K5b", "route": "K6", "moe": "K7", "un": "K8", "b2": "K9"}
KNAME = {"qkv": "qkv", "attn": "attn", "o": "o-proj", "b1": "_boundary1", "pr": "pooler+router", "rt2": "router", "route": "route", "moe": "moe_fused", "un": "unpooler", "b2": "_boundary2"}
# MoE producer tail stamps (np2b s4, job 0252, MEASURED): barrier wait, final combine median / last CTA
MOE_STAMP = {"d1s": (0.8, 0.2, 2.1), "d1f": (0.8, 0.2, 2.2), "d16s": (1.1, 0.3, 0.9), "d16f": (1.0, 0.4, 1.0), "d32s": (0.8, 1.2, 5.3), "d32f": (0.8, 1.0, 5.4),
             "v1s": (1.0, 0.4, 0.9), "v1f": (1.0, 0.4, 1.3), "v16s": (1.0, 4.0, 4.9), "v16f": (1.0, 4.5, 5.0), "v32s": (0.9, 6.5, 8.1), "v32f": (0.8, 6.3, 7.9)}


def f(x, d=2):
    return f"{x:.{d}f}"


def sg(x, d=2):
    return f"{x:+.{d}f}"


def pct(x, d=2):
    return f"{x:.{d}f}"


def table(head, rows, align=None):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


L = []
A = L.append
now = subprocess.run(["date", "-u", "+%Y-%m-%d %H:%M UTC"], capture_output=True, text=True).stdout.strip()

# ---------------------------------------------------------------- numbers used in the text
lad = [agg.ladder(i) for i in range(12)]
V = [l["V"] for l in lad]; T2 = [l["t2"] for l in lad]; T3 = [l["t3"] for l in lad]
g_T1 = agg.gain(V); g_T1h = agg.gain([v / 2 for v in V])
g_T12 = agg.gain([a + b for a, b in zip(V, T2)]); g_T123 = agg.gain([a + b + c for a, b, c in zip(V, T2, T3)])
g_asym = agg.gain([SH[i]["span"] - lad[i]["floor_a"] for i in range(12)])
parts = ["P1 [qkv,attn]|[o..b2]", "P2 [qkv..route]|[moe]|[un,b2]", "P3 one kernel"]
PV = {}
for nm in parts:
    PV[nm] = {}
    for mode in ("node", "launch"):
        PV[nm][mode] = {}
        for ts in (0.0, 0.9, 2.0, 6.0):
            vv = agg.vec(lambda i: agg.price_partition(i, agg.partitions(i)[nm], ts, mode)[0])
            PV[nm][mode][ts] = (agg.gain(vv), vv)
net_all = agg.vec(lambda i: sum(b["V"] - agg.TS for b in BR[i]))
net_sel = agg.vec(lambda i: sum(max(0, b["V"] - agg.TS) for b in BR[i]))
g_net_all, g_net_sel = agg.gain(net_all), agg.gain(net_sel)
FNG = [l["floor_c"] - l["glue_floor"] for l in lad]          # floors without the glue kernels' launch-like floors
def xs(role, idx):
    return [next(b["X"] for b in BR[i] if b["cons"] == role) for i in idx]
def rng(v, d=1):
    a, b = f"{min(v):.{d}f}", f"{max(v):.{d}f}"
    return a if a == b else f"{a}–{b}"
SLID = [0, 2, 4, 6, 8, 10]; FULL = [1, 3, 5, 7, 9, 11]; LOW = [0, 1, 2, 3, 4, 5, 6, 7]
o_x = xs("o", LOW); un_x = xs("un", LOW); pr_x = xs("pr", LOW)
attn_t2 = {i: next(b["rest"] for b in BR[i] if b["cons"] == "attn") for i in range(12)}
jr = [100 * (JY[i] / V2[i]["span"] - 1) for i in range(12)]
d_o1 = [V2[i]["span"] - SH[i]["span"] for i in range(8) if TOK[i] <= 8]

# ---------------------------------------------------------------- header
A("# Decode-layer idle budget per shape and per kernel boundary (deliverable 1, megakernel investigation)")
A("")
A(f"Written {now} by the Sonnet 5.5 research sub-agent for team NotPellew. Desk analysis only: no GPU, no box, no okc, no compile, no git write. "
  "Everything below is computed by the scripts in this folder from files that already exist in the repo "
  "(`trace_parse.py`, `idle_budget.py`, `agg.py`, `make_report.py`; outputs `trace_tables.json`, `idle_budget_data.json`).")
A("")
A("Labels: **MEASURED** `file` (a number read from a repo file or an nsys trace), **DERIVED** (arithmetic on measured numbers, shown), "
  "**ESTIMATE** (a judgement or an unmeasured assumption, with its basis). Where a number comes from a specific code version it says which.")
A("")
A("## 0. Headline numbers")
A("")
A(f"- **Where the time goes at d1 sliding (stack8b, MEASURED trace):** span {f(SH[0]['span'],1)} µs = {f(FNG[0],1)} µs lone-kernel byte floors "
  f"({100*FNG[0]/SH[0]['span']:.0f} %, glue launch floors excluded) + {f(lad[0]['xq'],1)} µs qkv cold start + {f(lad[0]['V'],1)} µs handoff-type cost (the only part a boundary-removing fusion can touch, tier 1) "
  f"+ {f(lad[0]['t2'],1)} µs inside attention and MoE (tier 2) + {f(lad[0]['t3']+lad[0]['resid'],1)} µs other (GEMM excess beyond the edge cap, surviving glue edge).")
A(f"- **Upper bound on what a perfect megakernel removes (tier 1: gaps, launch/PDL overhead, handoff tails, glue nodes at zero fused-work cost): "
  f"{f(min(V[i]/SH[i]['span']*100 for i in range(12)),1)}–{f(max(V[i]/SH[i]['span']*100 for i in range(12)),1)} % of a shape's span; "
  f"**+{pct(g_T1)} % decode score**; the \"half of it\" case is **+{pct(g_T1h)} %**.** Net of in-kernel syncs at 0.9 µs per fused edge it is +{pct(g_net_all)} % (all edges fused) / "
  f"+{pct(g_net_sel)} % (fuse only edges worth more than one sync).")
A(f"- **Outer bound if the megakernel also removes attention's latency chain (overlapped with the qkv stream) and the MoE's structural holes (tier 2): +{pct(g_T12)} %.** "
  f"That needs designs (a) and (b) of the brief to work completely; nothing in the data shows they can.")
A("- **Most kernel boundaries into a streaming kernel are already nearly free.** At T ≤ 32 the o-proj and unpooler consumers add only " + rng(o_x) + " / " + rng(un_x) + " µs beyond a lone streaming kernel of their size (X, §1) "
  "because every sk2 kernel pre-stages weights before `griddepcontrol.wait`, and PDL already overlaps " + f"{-max(sum(b['gap'] for b in BR[i]) for i in LOW):.0f}–{-min(sum(b['gap'] for b in BR[i]) for i in LOW):.0f}" + " µs per shape at T ≤ 32. The money is in the glue nodes "
  "(K4 `_boundary1`: 2.5–2.8 µs at T = 16/32 and 5.9–10.2 µs at T = 128/256 [absent at T ≤ 8 since O1]; K6 `_route_split` at T = 32: 4.0 µs, `_route` at T ≥ 128: 5.4–6.7 µs; K9 `_boundary2`: 4.0–4.5 µs at T ≤ 32, 6.1–8.7 µs at T ≥ 128), "
  "and K8\\|K9 alone is worth +3.3 % score (the largest single boundary).")
A("- **The score model is validated:** with np2b's measured glue-node removals (b1 2.85, route 3.95, b2 4.4 µs at T ≤ 32 and 9.4 / 6.2 / 7.15 at T ≥ 128) on np2b spans, the exact load-level geomean "
  "gives +2.60 / +2.86 / +3.23 % and +9.25 % for all three, against np2b's MEASURED +2.74 / +2.80 / +3.35 % and +9.42 % (`agg.py`, last lines of its output).")
A("")

# ---------------------------------------------------------------- 1. what is measured
A("## 1. Sources, files and conventions")
A("")
A(table(["what", "file", "code version it describes", "label"], [
    ["per-kernel start / duration, 12 scored shapes, 20 cold-L2 graph replays each (2 dropped, 18 medians)",
     "`problems/decode_layer/o7splitk/results/stks8b_3_cand_stack8b_nsys_cuda_gpu_trace.csv` (+ `.order.json`)", "**stack8b** f26366b8 = board v2bw4 + O1 (no `_boundary1` at T ≤ 8) + rw8 + TG/FINPF. **Primary table.**", "MEASURED"],
    ["same, board file", "`.../stks8b_1_cand_v2bw4_nsys_cuda_gpu_trace.csv`", "**v2bw4** 7e60888d (judge run 72eeacf8, 2.1229×)", "MEASURED"],
    ["DRAM MB and GFLOP per kernel (ncu)", "`problems/decode_layer/rebase/ROOFLINE_np2b.md` §9", "np2b (job 0235). Weights and attention bytes do not change between np2b and stack8b; the MoE bytes depend on the routing draw (same dev seeds)", "MEASURED, reused"],
    ["lone-kernel streaming time vs size (cold L2, best CTA config)", "`problems/decode_layer/rebase/lab/results/fusion/bw_probe.json` (= ROOFLINE_np2b §1, job 0245)", "-", "MEASURED"],
    ["glue-node ablations (work skipped / node removed)", "ROOFLINE_np2b §3 (jobs 0236, 0251, 0253)", "np2b", "MEASURED"],
    ["MoE phase stamps (barrier, final combine)", "ROOFLINE_np2b §4 (job 0252)", "np2b-era MoE", "MEASURED"],
    ["judge times of the board file", "`problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.{72eeacf8,98626206}.txt`", "v2bw4, mean of the two runs; base times for the score maps", "MEASURED"],
    ["PDL placement (where each kernel triggers)", "ROOFLINE_np2b §11", "np2c line numbers", "SOURCE"],
]))
A("")
A("Not used: `h200/results/stk_s8b_gate/` and `stk_stack8_gate/` `census_cuda_gpu_trace.csv`. They are census traces of the gate cases (`ctx 8000`, batch 1–16), not the scored `ctx 80000` shapes. "
  "`problems/decode_layer/o7splitk/COUNT.md` + `handoff.py` read the same two nsys traces I use; I reproduce their K7→K8→K9 numbers (e.g. K8 starts 1.73 µs before K7 ends at d1 sliding on v2bw4) in the same session.")
A("")
A("**Definitions** (one kernel k in the replay order, medians over 18 replays):")
A("- `start`, `end`, `dur` from the trace, `start` relative to the first kernel's start; **span** = end of the last kernel. The cold-L2 flush kernel and the graph-launch latency before the first kernel are not in the span.")
A("- **gap** = start(k) − end(k−1). Negative = PDL overlap: the kernel's CTAs are resident (and spinning in `griddepcontrol.wait` or pre-staging weights) before the producer ends. **incr** = end(k) − end(k−1) = gap + dur. The incr of all kernels sum to the span exactly.")
A("- **floor** = max(lone-kernel time for the kernel's DRAM bytes from the measured size curve, FLOPs / 989 TFLOP/s). The curve point used is printed in every row (§3). "
  "Above 128 MB the curve is the probe's own points (172 MB 4.27, 256 MB 4.27, 347 MB 4.36, 520 MB 4.40, 660 MB 4.39 TB/s), so a lone kernel pays its ramp and tail in the floor. "
  "The asymptotic floor (bytes / 4.43 TB/s) is also given in the summary. For glue kernels the floor is the smallest probe point (0.66–0.8 µs), i.e. a launch-like floor.")
A("- **in-kernel idle** = dur − floor (as asked). Caution: under PDL, `dur` counts from CTA launch, so it contains the time the CTAs sit in `griddepcontrol.wait` while the producer is still running. "
  "That is why the sum of idle is large and the sum of gaps is negative; the identity is exact: **span = Σ floor + Σ (dur − floor) + Σ gap** (DERIVED; the residual in the tables is "
  "only that a sum of medians is not the median of sums, ≤ 1.1 µs).")
A("- The more useful **critical-path view**: **X = incr − floor** is what each kernel adds to the chain beyond a lone streaming kernel of its size. Σ X (incl. qkv) = span − Σ floor.")
A("- **Edge cost is attributed to the consumer kernel** (boundary k−1|k carries X of k). A glue node owns both of its edges: its price sits on its input edge.")
A(f"- **Score model** (DERIVED, exact): load_j = 46·t_sliding,j + 16·t_full,j, 6 loads, gain = (1/6) Σ_j ln(L_j / (L_j − ΔL_j)). Base times L_j are the judge's "
  f"`yours` for the board file (mean of two runs: {', '.join(f(x,1) for x in JY)} µs for the 12 shapes in table order); savings are applied in µs as measured in nsys. "
  "np2b's approximation Σ w/372·ln(span/(span−s)) agrees with the exact form within 0.02 pt.")
A("")

# ---------------------------------------------------------------- 2. summary
A("## 2. Summary table (stack8b trace; judge column = board file v2bw4)")
A("")
rows = []
for i in range(12):
    l = lad[i]; sr = SH[i]
    idle = sum(k["idle"] for k in sr["kernels"]); gaps = sum(b["gap"] for b in BR[i])
    rows.append([LONG[i], WT[i], f(sr["span"], 1), f(V2[i]["span"], 1), f(JY[i], 1), f(l["floor_c"], 1), f(l["floor_a"], 1), f(idle, 1), sg(gaps, 1),
                 f(FNG[i], 1), f(l["V"], 1) + f" ({100*l['V']/sr['span']:.0f} %)", f(l["t2"], 1), f(l["t3"] + l["resid"] + l["xq"], 1)])
A(table(["shape", "w", "span stack8b", "span v2bw4", "judge v2bw4", "Σ floor (curve)", "Σ floor (4.43 TB/s)", "Σ in-kernel idle (dur−floor)", "Σ gaps",
         "floors excl. glue", "**megakernel-removable UB (tier 1)**", "tier 2 (attn chain + MoE structure)", "rest (qkv cold start, GEMM excess, surviving glue edge)"], rows))
A("")
A("Units µs. Σ floor + Σ idle + Σ gap = span (± ≤ 1.1 µs, see §1). Σ floor (4.43 TB/s) is np2b's asymptotic floor without the launch term; span − that = np2b's \"lost\" in the new code. "
  "Tier 1 is defined in §4, tier 2 in §5. **Exact ladder (DERIVED):** span = floors excl. glue + tier 1 + tier 2 + rest, where the glue kernels' own launch-like floors (0.7–3.8 µs) are inside tier 1 "
  "(a glue node's price is its whole incr minus the edge that survives its removal).")
A("")
A("Sessions differ: stack8b vs v2bw4 spans at T ≥ 16 (identical code except TG/FINPF in the tiny MoE builds) differ by "
  f"{min(SH[i]['span']-V2[i]['span'] for i in range(2,12)):+.1f}…{max(SH[i]['span']-V2[i]['span'] for i in range(2,12)):+.1f} µs, so treat ±1 µs as session noise. "
  f"At T ≤ 8 stack8b is {min(d_o1):.1f}–{max(d_o1):.1f} µs faster than v2bw4 (O1 + rw8 + TG/FINPF; stack HANDOFF spans 0601: o1c alone −2.6 d1s, −2.3 d1f, −2.2 v1s). "
  "The judge column is the board file v2bw4 on the judge GPU, vs the v2bw4 nsys span: " + ", ".join(f"{SHN[i]} {jr[i]:+.0f} %" for i in range(12)) +
  " (v1 is higher on the judge because its routing draw touches more experts: its profile shows `moe_fused` 74 µs at v1 sliding vs 50 µs here; d1/d32 are lower on the judge).")
A("")

# ---------------------------------------------------------------- 3. per-shape tables
A("## 3. Per-shape tables (stack8b trace; floors from the measured curve)")
A("")
A("Columns: MB = DRAM MB (ncu, np2b §9); rate = interpolated lone-kernel TB/s at that size, with the two probe points that bracket it (MB: TB/s from bw_probe); "
  "floor = lone-kernel µs for those bytes; tensor = FLOPs/989 TFLOP/s (shown when ≥ 1 µs; the floor is the max of the two); start/dur/end from the trace; "
  "idle = dur − floor; gap = start − previous end; X = incr − floor.")
A("")
for i in range(12):
    sr = SH[i]; l = lad[i]
    A(f"### {LONG[i]} (T = {TOK[i]}, weight {WT[i]}): span {f(sr['span'],2)} µs stack8b / {f(V2[i]['span'],2)} v2bw4 / judge {f(JY[i],1)}")
    A("")
    rows = []
    for k in sr["kernels"]:
        lo, hi = ib.bracket(k["mb"]) if k["mb"] > 0 else (0, 0)
        def probe(mb):
            if mb <= 0:
                return ""
            ys = [y for x, y in zip(ib.CX, ib.CY) if x == mb]
            return f"{mb:g}: {mb/ys[0]:.2f}" if ys else ""
        cur = f"{f(k['rate'],2)} [{probe(lo)} .. {probe(hi)}]" if k["mb"] > 0.6 else f"{f(k['rate'],2)} (launch-bound)"
        rows.append([f"{KNUM[k['role']]} {KNAME[k['role']]} ({k['grid'][0]}×{k['grid'][1]})", f(k["mb"], 1), f(k["gflop"], 2), cur, f(k["floor_c"], 2),
                     f(k["t_tensor"], 1) if k["t_tensor"] >= 1 else "-", f(k["start"], 2), f(k["dur"], 2), f(k["end"], 2), f(k["incr"], 2),
                     sg(k["idle"], 2), sg(k["gap"], 2) if k is not sr["kernels"][0] else "-", sg(k["X"], 2)])
    A(table(["kernel", "MB", "GFLOP", "rate TB/s [probe pts]", "floor µs", "tensor µs", "start", "dur", "end", "incr", "idle = dur−floor", "gap", "X = incr−floor"], rows))
    fc = sum(k["floor_c"] for k in sr["kernels"]); idle = sum(k["idle"] for k in sr["kernels"]); gaps = sum(b["gap"] for b in BR[i])
    A("")
    A(f"- **Total (DERIVED):** Σ floor {f(fc,2)} + Σ idle {f(idle,2)} + Σ gap {sg(gaps,2)} = {f(fc+idle+gaps,2)} µs vs measured span {f(sr['span'],2)} (residual {sg(sr['span']-fc-idle-gaps,2)}). "
      f"Σ floor + Σ X = {f(fc + sum(k['X'] for k in sr['kernels']),2)}.")
    A(f"- **Ladder (DERIVED, defs in §4–5):** floors excl. glue {f(FNG[i],1)} | qkv cold start {f(l['xq'],1)} | tier 1 handoff-type {f(l['V'],1)} | tier 2 attention chain + MoE structure {f(l['t2'],1)} | "
      f"tier 3 GEMM inefficiency {f(l['t3'],1)} | surviving glue edge {f(l['resid'],1)}.")
    if TOK[i] <= 8:
        d = V2[i]["span"] - sr["span"]
        A(f"- v2bw4 trace of the same shape: span {f(V2[i]['span'],2)} (stack8b is {f(d,1)} µs faster) with `_boundary1` ({f(next(k['incr'] for k in V2[i]['kernels'] if k['role']=='b1'),2)} µs incr) still present.")
    A("")

# ---------------------------------------------------------------- 4. per-boundary
A("## 4. Per-boundary table (the pricing input for 2–3-kernel partitions)")
A("")
A("**Boundaries.** Today's kernels are K1 qkv, K2 attention, K3 o-proj, K4 `_boundary1`, K5 pooler+router (fused `sk2f`), K5b router (only at T = 32, separate), K6 `_route`/`_route_split`, K7 `moe_fused`, "
  "K8 unpooler, K9 `_boundary2`. The sequence depends on T (trace-verified, stack8b):")
A("")
A(table(["T", "kernel sequence in the graph", "boundaries"], [
    ["1, 8 (decode 1 / verify 1)", "K1 K2 K3 **K5** K7 K8 K9 (O1 deletes K4; rw8 puts the routing into K5)", "K1\\|K2, K2\\|K3, **K3\\|K5**, **K5\\|K7**, K7\\|K8, K8\\|K9 (6)"],
    ["16 (decode 16)", "K1 K2 K3 K4 K5 K7 K8 K9 (routing inside K5 through RR)", "K1\\|K2, K2\\|K3, K3\\|K4, K4\\|K5, **K5\\|K7**, K7\\|K8, K8\\|K9 (7)"],
    ["32 (decode 32)", "K1 K2 K3 K4 K5 K5b K6 K7 K8 K9", "K1\\|K2, K2\\|K3, K3\\|K4, K4\\|K5, K5\\|K5b, K5b\\|K6, K6\\|K7, K7\\|K8, K8\\|K9 (9)"],
    ["128, 256 (verify 16 / 32; plain launches, no PDL)", "K1 K2 K3 K4 K5 K6 K7 K8 K9 (K5 = one cuBLAS GEMM over pooler+router)", "K1\\|K2 … K8\\|K9 (8)"],
]))
A("")
A("**What each producer does at its trigger (SOURCE, ROOFLINE_np2b §11; np2c line numbers, same design in v2bw4):** sk2 kernels (K1, K3, K5, K8) trigger `launch_dependents` after their main loop, before the epilogue stores; "
  "the attention kernel at the end of its tile loop, before merge/finalize; the Triton glue kernels (K4, K6, K9) at **entry**; the MoE after phases A/B, before its grid barrier and final combine. "
  "The MoE takes every SM's shared memory, so K8's CTAs only become resident as K7 CTAs exit. Consequence: the nsys gap K7→K8 is set by how early MoE CTAs without final work exit, not by the trigger.")
A("")
A("**Price columns (all per call, µs; DERIVED from the trace unless stated):**")
A("- *gap*, *lead* (= start(next) − start(prev)), *PDL overlap* (= max(0, −gap)): MEASURED trace. *Producer tail*: not observable in nsys; the lower bound is the overlap (the consumer cannot start before the trigger). "
  "For the MoE producer the tail after its last phase-B tile is MEASURED (0252, np2b §4): barrier wait + final combine of the last CTA; the part not hidden by K8's early start is *exposed tail* = tail − overlap.")
A("- *X* = consumer incr − consumer floor (ceiling of what removing this edge could return, if the consumer's own work were free to sit anywhere).")
A("- **V (tier-1 price)** = handoff-type cost removable at **zero fused-work cost**: glue consumers (K4, K6/K5b→K6, K9): incr − the edge that survives node removal "
  "(class constants from np2b §3: resid b1 2.12 µs, route 0.01, b2 0.49 at T ≤ 32; 0 at T ≥ 128, plain launches); sk2/GEMM consumers: min(X, 1.5 µs) at T ≤ 32 (PDL), min(X, 1.0 µs) at T ≥ 128 "
  "[ESTIMATE; basis: an empty glue node costs 2.6 µs = two edges in np2b §3, D-MEGA lab 1.0 µs/edge, plain gaps +0.3…+0.9 µs measured]; attention consumer: min(X, 1.0 µs) "
  "[np2b §10: sliding attention is within 0.1–1.2 µs of its lone-kernel fit]; MoE consumer: min(X, 0.3 µs) [D-RF-NP2RR-P4: MoE enters 0.29–0.35 µs after the producer's last CTA]; "
  "edges out of a glue node: 0 (priced in the node). The remainder of X is tier 2 (attention, MoE) or tier 3 (GEMMs).")
A("- **Pl (glue input edges only)** = launch/handoff part if the glue chain itself stays (removal − work-skipped, np2b §3 class mids): b1 0.45, route 1.05, b2 1.45 µs at T ≤ 32; 1.1 / 1.65 / 1.65 at T ≥ 128. "
  "np2b states the boundary alone is worth 0.7–1.1 % per glue kernel.")
A("- **Score of the cell** = exact geomean gain from saving V on that one shape only (weights and judge base times from §1); the cells of a row add up to about the row total (the geomean is mildly convex).")
A("")
# matrix of V
keys = []
for i in range(12):
    for b in BR[i]:
        k = (b["prod"], b["cons"])
        if k not in keys:
            keys.append(k)
order = [("qkv", "attn"), ("attn", "o"), ("o", "b1"), ("b1", "pr"), ("o", "pr"), ("pr", "rt2"), ("rt2", "route"), ("pr", "route"), ("pr", "moe"), ("route", "moe"), ("moe", "un"), ("un", "b2")]
order = [k for k in order if k in keys]
def klabel(k):
    p, c = k
    note = {("o", "pr"): " (T≤8: K4 deleted by O1)", ("pr", "moe"): " (T≤16: routing inside K5)", ("rt2", "route"): " (T=32)", ("pr", "rt2"): " (T=32)",
            ("pr", "route"): " (T≥128)", ("route", "moe"): " (T≥32)"}.get(k, "")
    return f"{KNUM[p]}\\|{KNUM[c]} {p}→{c}{note}"
A("### 4a. Tier-1 price V per boundary and shape (µs) and the score of removing that boundary in every shape where it exists")
A("")
rows = []
tot_by_key = {}
for k in order:
    vals = []
    sv = [0.0] * 12
    for i in range(12):
        b = next((b for b in BR[i] if (b["prod"], b["cons"]) == k), None)
        vals.append("-" if b is None else f(b["V"], 1))
        if b is not None:
            sv[i] = b["V"]
    tot_by_key[k] = (sv, agg.gain(sv))
    rows.append([klabel(k)] + vals + [f"**{pct(agg.gain(sv))}**"])
A(table(["boundary"] + SHN + ["score %"], rows))
A("")
sv_all = [sum(tot_by_key[k][0][i] for k in order) for i in range(12)]
A(f"Σ of the rows = {f(sum(tot_by_key[k][1] for k in order),2)} % (the tier-1 total is {pct(g_T1)} %: the log-ratio is convex when a load loses 10–20 % of its time, so rows under-add by about 7 %; price a partition from the µs or with the exact partition table in §6). "
  "Glue nodes: K4 is priced on K3\\|K4, K6 on K5(b)\\|K6, K9 on K8\\|K9; the node's output edge carries 0.")
A("")
A("### 4b. Measured gap, PDL overlap and exposed producer tail per boundary (µs, MEASURED trace; stack8b)")
A("")
rows = []
for k in order:
    gc = []
    for i in range(12):
        b = next((b for b in BR[i] if (b["prod"], b["cons"]) == k), None)
        gc.append("-" if b is None else sg(b["gap"], 2))
    rows.append([klabel(k)] + gc)
A(table(["boundary"] + SHN, rows))
A("")
A("Negative = the consumer starts before the producer ends (PDL). Positive (T ≥ 128) = plain launch gap (0.2–0.8 µs per edge). At T ≤ 32 the PDL overlap sums to "
  + ", ".join(f"{SHN[i]} {f(-sum(b['gap'] for b in BR[i]),1)}" for i in range(8)) + " µs; at T = 128/256 the positive gaps sum to "
  + ", ".join(f"{SHN[i]} {f(sum(b['gap'] for b in BR[i]),1)}" for i in range(8, 12)) + " µs.")
A("")
A("**MoE producer tail (K7→K8), MEASURED 0252 / np2b §4 (np2b-era MoE; the c1b/TG builds differ slightly):** barrier wait + final combine (last CTA) = *tail*; K8's early start hides part of it.")
A("")
rows = []
for i in range(12):
    bar, med, last = MOE_STAMP[SHN[i]]
    b = next(b for b in BR[i] if b["prod"] == "moe")
    tail = bar + last
    rows.append([LONG[i], f(bar, 1), f"{med:.1f} / {last:.1f}", f(tail, 1), f(b["overlap"], 2), sg(b["gap"], 2), f(max(0.0, tail - b["overlap"]), 1), f(b["cons_incr"], 2)])
A(table(["shape", "barrier wait", "final combine median / last CTA", "tail = barrier + last", "K8 start before K7 end (overlap)", "gap K7→K8", "exposed tail = tail − overlap (DERIVED)", "K8 incr"], rows))
A("")
A("The exposed tail is 0.7–2.2 µs at T ≤ 16 and 1.3–1.5 µs at T = 32; at T = 128/256 it is 5.9–9.0 µs because K8 is a plain launch and cannot start until the MoE ends "
  "(final combine 4.0–6.5 µs median, 4.9–8.1 µs last CTA; ROOFLINE_np2b §4). A persistent design that starts the unpooler's weight stream on SMs that finished phase B could in principle hide most of that "
  "at T ≥ 128, but this is inside the MoE (tier 2), not a launch gap, and the PDL-at-T ≥ 128 probe (job 0314) measured noise (−0.10 / −0.04 / +0.09 %).")
A("")
A("### 4c. Detail per boundary (one table per boundary, rows = shapes)")
A("")
for k in order:
    A(f"#### {klabel(k)}")
    A("")
    rows = []
    for i in range(12):
        b = next((b for b in BR[i] if (b["prod"], b["cons"]) == k), None)
        if b is None:
            continue
        sv = [0.0] * 12; sv[i] = b["V"]
        if b["prod"] == "moe":
            bar, med, last = MOE_STAMP[SHN[i]]; ptail = f"{bar+last:.1f} (stamps 0252)"
        else:
            ptail = f"≥ {b['overlap']:.2f}"
        rows.append([LONG[i], sg(b["gap"], 2), f(b["lead"], 2), f(b["overlap"], 2), ptail, f(b["prod_dur"], 2), f(b["cons_dur"], 2), f(b["cons_incr"], 2), f(b["cons_floor"], 2),
                     sg(b["X"], 2), f(b["V"], 2), "-" if b["Pl"] is None else f(b["Pl"], 2), f(b["rest"], 2), pct(agg.gain(sv), 3)])
    A(table(["shape", "gap", "lead", "PDL overlap", "producer tail", "producer dur", "consumer dur", "consumer incr", "consumer floor", "X", "V (tier 1)", "Pl (glue chain stays)", "rest of X", "score % (this cell)"], rows))
    A("")

# ---------------------------------------------------------------- 5. what cannot be removed
A("## 5. What a perfect megakernel could NOT remove, and the tier ladder")
A("")
A("Per shape (µs), stack8b; every row sums to the span (± ≤ 1.1 µs median residual):")
A("")
rows = []
for i in range(12):
    l = lad[i]
    rows.append([LONG[i], f(FNG[i], 1), f(l["xq"], 1), f(l["V"], 1), f(l["t2"], 1), f(l["t3"], 1), f(l["resid"], 1), f(FNG[i] + l["xq"] + l["V"] + l["t2"] + l["t3"] + l["resid"], 1), f(l["span"], 1)])
A(table(["shape", "floors excl. glue", "qkv cold start (X of K1)", "**tier 1 removable**", "tier 2: attn chain + MoE structure", "tier 3: GEMM inefficiency", "surviving glue edge", "Σ", "span"], rows))
A("")
A("What stays under any partition (each item with its evidence):")
A("")
A(table(["item", "size", "evidence", "label"], [
    ["Byte floors (HBM streaming; tensor floor at T = 128/256 for qkv/pooler/unpooler/attention)", "Σ floor above; at T = 256 the memory and tensor floors coincide (pooler+router 19.7 vs 19.5 µs, unpooler 17.3 vs 17.4 µs, ridge)", "bw_probe curve; GFLOP from ncu", "MEASURED / DERIVED"],
    ["First-node cold start (K1): DRAM pipeline cold after the L2 flush, nothing earlier to overlap with", f"{f(min(l['xq'] for l in lad),1)}–{f(max(l['xq'] for l in lad),1)} µs", "X of qkv; np2b §17: a 132-CTA stream-K proxy does not beat it (10.0 vs 10.2 µs)", "MEASURED"],
    ["Attention's dependent chain (page table → K/V → softmax → merge) on 8–33 CTAs at sliding layers", "tier-2 part of K2 at sliding layers: " + rng([attn_t2[i] for i in (0, 6)]) + " µs at T ≤ 8, " + rng([attn_t2[i] for i in (2, 4)]) + " µs at T = 16/32, " + rng([attn_t2[i] for i in (8, 10)]) + " µs at T = 128/256", "lone fit t = 4.7 µs + MB/3.2 (q1), 7.0 + MB/2.4 (q8); sliding incr within 0.1–1.2 µs of it (np2b §10)", "MEASURED fits"],
    ["Full-layer attention beyond its byte floor (tile quantization, merge, 3.3–3.9 TB/s sustained)", rng([attn_t2[i] + 1.0 for i in FULL]) + " µs of X at full layers (d1f 5.3 … v32f 36.6)", "np2b §5, OP2: 3.2–3.4 TB/s at verify 16/32 with 42–83 GFLOP (near the bandwidth/compute ridge)", "MEASURED; the tail/efficiency split is NOT measured"],
    ["Grid-wide dependencies a fused chain still needs: qkv→attn (head group readiness), attn→o (K = 1024 contraction over all heads), o→norm (Σa² over 8192), pooler/router→top-k (logits complete), MoE phase A→B (`doneAs`), MoE→unpooler (ss complete), unpooler→norms (Σf², Σs2² over 8192)", "≥ 0.8–1.0 µs each hot (MoE grid barrier 0.8–1.0 µs); 5.8–6.3 µs at T = 1 for a glue-sized dependency with partial reads (D-B1PX); 3.7 µs (T = 1) – 14 µs (T = 8) for a one-CTA finisher tail (D-B2FOLD)", "np2b §4 stamps; COUNT.md (0.80 / 1.0 µs); dev/kb/decode_layer.md D-B1PX, D-B2FOLD", "MEASURED"],
    ["Top-8 over 256 logits: 16 dependent block reductions (argmax + masked sum) per token", "1.8–4.0 µs of work (np2b §3 work-skip); a single-warp redux top-8 is slower (np2b §18.3)", "np2b §3, §18.3", "MEASURED"],
    ["MoE structure: routing-table prologue 1.8–2.8 µs, WGS gather 2–4.6 µs (T ≥ 32), A→B bubble 3–4.5 µs, barrier ~1 µs, final combine 0.2–8 µs, A-phase spread up to 16 µs; sustained 3.3–3.5 TB/s vs 4.4 lone", "Σ holes ~7–9 µs (T ≤ 16), ~12 µs (T = 32), 25–30 µs (T ≥ 128); X(MoE) 8–42 µs", "np2b §4 (0252); tier 2 above", "MEASURED / ESTIMATE for the sum"],
    ["Output-norm chain at the end of the layer (ρ8(f) then s2 then ρ5(s2), outputs must be materialized for 8192 × T)", "K9 incr 4.3–4.9 µs at T ≤ 32; the only fusion tried (F2, B2FOLD) lost", "np2b §14 (F2 v1 −10.8 %, v2 −2.23 %), D-B2FOLD NO-GO", "MEASURED"],
]))
A("")
A("Not removable by *moving* a chain: np2b §14/§16/§18 and dev/kb show that moving a glue chain into a GEMM tail or the MoE prologue (F1/F2, np2g, many-CTA glue) "
  "costs as much as the node it replaces. The one measured exception is O1 (`_boundary1` deleted at T ≤ 8 through deferred scalars in the o epilogue and the pooler K-loop): "
  "realized −2.6 / −2.3 / −2.2 µs at d1s / d1f / v1s (stack HANDOFF spans 0601), against a tier-1 price for K4 of 2.5–2.8 µs at T = 16/32 (V = incr − 2.12). "
  "So the node-removal price is reachable only where the chain can be split into linear pieces (input norms); the end-of-layer output norms (K9) and the top-k (K6) are not of that kind.")
A("")

# ---------------------------------------------------------------- 6. score mapping
A("## 6. Score mapping (exact geomean, weights 46 / 16, judge base times)")
A("")
rows = [
    ["tier 1 upper bound (all handoff-type cost, glue nodes at zero fused-work cost)", f"**+{pct(g_T1)} %**", f"+{pct(g_T1h)} %"],
    ["tier 1, net of one in-kernel sync (0.9 µs, MEASURED MoE grid barrier) per fused edge, all edges fused", f"+{pct(g_net_all)} %", f"+{pct(agg.gain([x/2 for x in net_all]))} %"],
    ["tier 1, net of syncs, fuse only edges with V > 0.9 µs", f"+{pct(g_net_sel)} %", f"+{pct(agg.gain([x/2 for x in net_sel]))} %"],
    ["tier 1 + tier 2 (attention chain overlapped with qkv, MoE holes fully closed): outer bound", f"+{pct(g_T12)} %", f"+{pct(agg.gain([(a+b)/2 for a,b in zip(V,T2)]))} %"],
    ["tier 1 + 2 + 3 (everything above the lone-kernel curve except qkv cold start)", f"+{pct(g_T123)} %", f"+{pct(agg.gain([(a+b+c)/2 for a,b,c in zip(V,T2,T3)]))} %"],
    ["reference: everything above the 4.43 TB/s asymptote (np2b \"lost\", new code)", f"+{pct(g_asym)} %", "-"],
]
A(table(["case", "upper bound", "\"half of it\""], rows))
A("")
A("Per shape, tier 1 in µs and the contribution of each load (the score is a geomean over 6 loads; sliding and full shapes of one load are merged by their weights):")
A("")
rows = []
for j, (nm, a, b) in enumerate(ib.LOADS):
    Lj = ib.load_times(JY)[j]
    dj = 46 * V[a] + 16 * V[b]
    rows.append([nm, f(Lj, 0), f"{f(V[a],1)} / {f(V[b],1)}", f(dj, 0), f"{100*dj/Lj:.1f} %", f"{100*math.log(Lj/(Lj-dj))/6:.2f} %"])
A(table(["load", "L_j µs (46·t_s+16·t_f, judge)", "tier-1 µs (sliding / full)", "ΔL_j µs", "ΔL_j / L_j", "score contribution"], rows))
A("")
A("### Partition examples (Yannic's addendum), tier-1 prices, score %")
A("")
A("Edge sets: **P1** = [K1+K2] | [K3 … K9] (fuses K1\\|K2 and every edge among K3…K9, keeps K2\\|K3); **P2** = [K1 … K6] | [K7] | [K8+K9] (keeps K6\\|K7 and K7\\|K8; "
  "at T ≤ 16 the first kernel is K1…K5); **P3** = one persistent kernel. Pricing rule for a glue node: both its edges fused → V (chain assumed free); only one edge fused → Pl (chain stays); "
  "column \"chain stays\" prices every fused glue node at Pl. Sync columns subtract t per fused edge (ESTIMATE: 0.9 µs = measured hot MoE barrier; 2 µs; 6 µs = D-B1PX T = 1 floor).")
A("")
rows = []
for nm in parts:
    nf = [agg.price_partition(i, agg.partitions(i)[nm])[1] for i in range(12)]
    rows.append([nm.replace("|", "\\|"), f"{min(nf)}–{max(nf)}"] + [pct(PV[nm]["node"][ts][0]) for ts in (0.0, 0.9, 2.0, 6.0)] + [pct(PV[nm]["launch"][ts][0]) for ts in (0.0, 0.9)])
A(table(["partition", "fused edges per shape", "V, no sync cost", "V − 0.9/edge", "V − 2/edge", "V − 6/edge", "chain stays (Pl), no sync", "chain stays, − 0.9/edge"], rows))
A("")
A("Reading: before sync costs the three partitions are worth +7.4…9.3 % if every fused glue chain disappears for free, and only +3.7…4.7 % if the glue chains stay and only their launches go. "
  "With an in-kernel sync of 2 µs per fused edge the net is −0.6…+0.4 %, with 0.9 µs +4.1…4.6 % (chain free) / +0.2…0.7 % (chain stays); a partition that fuses GEMM→GEMM edges "
  "(worth 0.2–1.5 µs each today) loses on those edges. The worthwhile edges are the glue nodes (K3\\|K4 at T ≥ 16, K8\\|K9 at every T, K5b\\|K6 at T = 32, K5\\|K6 at T ≥ 128) — and only if their "
  "chain really disappears (O1-style linear splitting) rather than moving.")
A("")
A("Per-boundary-row scores (what a partition gains for each edge it removes, tier 1, all shapes where the edge exists) are in §4a; sum the rows of the edges a partition fuses and subtract the sync cost per fused edge.")
A("")

# ---------------------------------------------------------------- 7. does not tell
A("## 7. What the data does NOT tell us")
A("")
for t in [
    "**The producer tail of non-MoE kernels.** nsys gives start/end, not when the last useful byte was written or when `launch_dependents` fired. The \"tail\" column for sk2/attention/glue producers is only the lower bound (the PDL overlap). A per-CTA %globaltimer stamp build (like job 0252 for the MoE) would be needed.",
    "**How much of a PDL-resident consumer's `dur` is waiting vs working.** `dur − floor` (the requested \"in-kernel idle\") mixes pre-wait residency, post-wait latency chain, and genuine inefficiency; only X = incr − floor is a clean critical-path number, and even X does not say which part a fusion would remove. The tier-1 caps (1.5 / 1.0 / 1.0 / 0.3 µs) are ESTIMATES with the evidence given in §4; the tier-1 total moves by about ±1 µs per shape for ±0.3 µs on the edge caps.",
    "**The price of an in-kernel dependency in a persistent kernel on this machine.** 0.9 µs is a hot MoE barrier (132 CTAs, all arrive together); 5.8–6.3 µs is a flag poll with partial reads at T = 1 (D-B1PX); one-CTA finisher tails are 3.7–14 µs. Nothing measures fine-grained per-tile readiness flags between heterogeneous stages. The sync-adjusted columns are therefore sensitivity cases, not predictions.",
    "**Glue-node removal prices per shape.** np2b §3 gives ranges over groups of shapes (T ≤ 32: 2.0–3.7 / 3.4–4.5 / 3.6–5.2 µs; T ≥ 128: 6.6–12.2 / 5.3–7.1 / 5.3–9.0), not per shape, and was measured on np2b. I used trace incr minus a class constant; the results fall inside the measured ranges except K4 at T = 128 (5.9 vs 6.6 µs).",
    "**Whether stage overlap of weight streams pays at all.** ROOFLINE_np2b §12/§13/§15 measured four negative L2-prefetch experiments (side-branch, PDL window, self-prefetch, piggyback CTAs): L2-resident weights speed up sk2 by only 0.24–0.48 µs and any fill slows the latency-bound neighbour. D-MEGA (r7 lab, 78cb3f9e, d1s weight chain only, **no glue kernels, old kernels**): plain 91.17, PDL 88.24, PDL + 32 KB pre-stage 80.98, persistent megakernel 82.98 µs. "
    "Nothing here separates \"the megakernel was badly built\" from \"overlap has little to buy\"; this report's tier 1 says the latter for GEMM edges, but the glue nodes were not in that lab.",
    "**The routing draw.** The nsys traces use the dev inputs; MoE bytes and times depend on how many local experts are touched (judge v1 sliding MoE profile 74 µs vs 50 µs here). Per-shape MoE X, tier 2 and the span of the T ≥ 8 shapes can shift by several µs on the judge; the glue / GEMM / attention numbers do not.",
    "**Sessions and clocks.** The two traces are different nsys sessions at locked 1980 MHz on the dev box (judge image); judge `yours` differs from the v2bw4 nsys span by " + f"{min(jr):+.0f} % … {max(jr):+.0f} %" + " (§2). Savings are applied in nsys µs to judge base times; if the judge's clock behaviour scales savings, the percentages move proportionally (±5–10 %).",
    "**Bytes.** DRAM MB come from the np2b ncu run, not from stack8b. The RR/rw8/O1 changes move well under 1 MB, but the MoE bytes are routing-draw-dependent, and the attention bytes at full layers are ncu-measured (e.g. 336 MB at d16f vs the reference's 0.925·80000 tokens assumption in the SOL).",
    "**Attention full-layer tail.** 5–37 µs of X at full layers (d1f 5.3, d16f 11.9, d32f 17.6, v1f 9.3, v16f 25.1, v32f 36.6); the data cannot split a tile-quantization tail (overlappable with the o-proj weight stream by a persistent design) from kernel inefficiency. This is the biggest unquantified candidate beyond tier 1.",
    "**T = 33…64 and the nearby-shape check.** The final review reruns nearby shapes; this analysis covers only the 12 scored ones.",
]:
    A("- " + t)
A("")
A("## 8. Reproduce")
A("")
A("```")
A("python3 -I dev/research/megakernel/trace_parse.py > /dev/null   # trace_tables.json")
A("python3 -I dev/research/megakernel/idle_budget.py               # idle_budget_data.json + console summary")
A("python3 -I dev/research/megakernel/agg.py                       # tier ladder, boundary scores, partitions, np2b validation")
A("python3 -I dev/research/megakernel/make_report.py               # this file")
A("```")
open(os.path.join(HERE, "idle_budget_sonnet.md"), "w").write("\n".join(L) + "\n")
print("wrote", len(L), "lines")
