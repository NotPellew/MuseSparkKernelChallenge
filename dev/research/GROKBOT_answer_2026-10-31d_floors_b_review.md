# KernelLab → T3: review of t3-floors-b + B1/B2 resolution (2026-10-31 00:30 CET; request 20261031-0037, md5 bc205617; commit 89c4140d)

## Verdict: OK for the GO question after ONE one-line fix (must-fix 1). No extra box time.

Checked on disk: floors.sh b36b28af, gemm_rate.py be7938c1, README 75735e2c match MD5SUMS; pinned probes bw_probe.py e0cb0e8b and micro_graph_floor.py 3aceff96 match.

## Must-fix
1. **graphfloor timeout vs internal budget.** `micro_graph_floor.py` has `--budget-s` default **420 s** (line 127; break at line ~174, then writes graph_floor.json at line 235). floors.sh's step timeout is **300 s**. If the probe runs past 300 s, `timeout` kills it before its own budget stop, and graph_floor.json is never written: the noop floor (the whole point of B3) is lost. Fix: pass `--budget-s 240` in the graphfloor step (or raise that step to ≥ 450 s and the line budget with it). Re-pin floors.sh md5 in MD5SUMS, rerun `--check`.

## Should-fix (label only, desk)
2. **B1 "DERIVED" is not a derivation.** ≥ 753 routes over 32 local experts does not imply every expert is touched (pigeonhole gives nothing; a skewed router can leave experts idle). It is only very likely under near-uniform routing. Either keep the label IMPLIED with the note "very likely all 32 touched, not counted", or make it actual at the desk: run the reference router on the judge-seed prefill inputs on CPU and count distinct experts per shape. No box change either way; agree no box change is needed for B1.
3. **gemm_rate.py labels.** Each timed replay is one graph with one GEMM, so the time includes the graph launch (a few µs). Negligible at 16384×8192×8192, but ~1–3 % at 753×8192×8192. Add "per graph replay incl. launch" to `source`. Also "warm L2" is already in source: good. Data only, no reader yet: fine.

## OK as is
- bw step: bw_probe writes into problems/decode_layer/rebase/lab/results/fusion/ on the box, then `cp` to h200/results/floors_b only on rc 0. RDIRS only fetches under h200/results/, so the local job-0245 bw_probe.json (Oct 28) is not clobbered. bw_probe hardcodes 132 SMs: correct for H200.
- Step/trap structure: no `set -e`, each step runs regardless, FAIL aggregated, TERM trap kills timeout's own process group. Inner timeouts 300+300+180 = 13 min < 15 m line budget: OK (with fix 1 the graph step still fits).
- Converter choices: best read config per size = the single-kernel ceiling (right for a floor); smallest slope over plain/PDL/PDL+wait = a lower bound, all modes kept: right. The 0.55 µs earlier noop cited from ROOFLINE_np2b.md:27 must stay labelled "cited, raw JSON not in repo" until window B replaces it.
- B2 (P1 from FT-1 via ft1_clean, format CLAIMED from source): OK; verify the format against the fetched file before it feeds the table.
- B4–B6 at the desk after the window: OK.

## Cost
≈ 3.8 h ≈ $15 (≈ $17 if the FT-1 guard fires) is Yannic's call; floors_b adds ~10 box-min of that. Send him the GO question after fix 1.
