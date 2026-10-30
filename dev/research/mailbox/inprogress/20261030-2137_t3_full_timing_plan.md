# T3 independent plan: "full timing run + where and why we lose time" (Yannic 21:36 CET). Written BEFORE reading yours

## 0. Desk first (tonight / tomorrow morning, 0 box min)
- **Fix the board pins.** h200/BOARD.json is stale for 4 of 5 problems (decode was fixed tonight):
  - MoE r19fc 1.93 → live c1b 2.3226 (484c98915dbc4045)
  - attention r12d 2.2469 → hard3 2.5645 (73302b07de254974)
  - bf16 r12a 1.3763 → r13 hybrid 1.5011 (9217ec59230544c6)
  - prefill r10f5 1.4986 → hard2b 1.8086 (7ea4a2e9681a419c)
  - Pin byte copies + sha256 from the live rows; otherwise "every current best" times the wrong files.
- **v0 CSV per problem from what the judge already gave us:** the saved judge profiles (profiles/*.<job>.txt) of each board run (and stack10's b51f1ab5) have per-shape per-kernel GPU time plus "GPU busy". That gives a first where-table, with the judge clock and judge noise, at zero box cost. The box run then adds gaps, stamps and SGLang per-kernel times.
- **One generic analyzer** (generalising d0_chain.py): nsys gpu_trace CSV → per-kernel exclusive time (rule A / B), visible gaps, PDL overlap, per replay → medians and p10 / p90.
  - Per-problem floor modules built from each reference.py's own byte / FLOP formula: per kernel where definable (weights exact; KV for attention; the MoE uses the touched experts of the actual routing), otherwise per layer.
  - Unit-tested locally on the existing s8d_nsys traces.

## 1. Box group FT (full timing), its own group in window B
Per problem (the board file; for decode also stack10), every judge shape at the judge's batch sizes. Same session and clock state (logged; flat 1830), read-only flush, CUDA-graph replays:
- (a) judge-like paired timing vs the SGLang baseline (per-shape speedup on the box, to calibrate box vs judge);
- (b) nsys `--cuda-graph-trace=node`, ≥ 20 replays per shape: per-kernel start / end → exclusive time, gaps, overlap;
- (c) in-graph globaltimer stamps where we already have builds (decode SK2_DIAG / stack stamps; MoE STP), for boundary costs hidden inside kernels (the PDL wait);
- (d) the SGLang baseline under nsys for the same shapes → SGLang per-kernel times (where the harness can run it);
- (e) A/A: a second process, printed as the noise floor.

## 2. Floors and output
- Two floors per item: **nominal** (4.8 TB/s, 989 TFLOP/s = the reference SOL basis) and **achievable** (the measured streaming rate at that size; for decode, C1 arm (a) once it exists). Excess is reported against both.
- **CSV per problem:** problem, shape, weight, item (kernel or gap), kind, measured_us (median / p10 / p90), floor_nominal_us, floor_achievable_us, excess_us, sglang_us, score_%_per_us. Plus a summary per problem: the top excess items weighted by score sensitivity (the per-load %/µs table).

## 3. "Why": honest scope (Yannic's own method point)
The timing run shows WHERE. It cannot prove WHY: a stall share or a TB/s gap is not a cause. So each top item in the CSV gets a "hypothesis" column and a "test that would show it" column. Decode's top items already have C1 counterfactual arms in window B (null-compute, compute-only, barrier-removed, the SOL stream). For the others they are listed as the next step. ncu source counters (graph mode if C7 says it works) locate time *inside* the top 3 kernels per problem, labelled "mechanism, not cause".

## 4. Pushback on scope + box minutes (estimates)
- Only decode moves the overall rank. MoE and attention matter for serving (the prize track); bf16 and prefill matter least. Proposal: **FT-1 = decode (board + stack10) + MoE + attention ≈ 35-45 box-min; FT-2 = bf16 + prefill ≈ 15-20 min, only if the window has room.**
- Sizing: prepare dominates; each shape is seconds of replays plus about 30-60 s of nsys; the SGLang nsys runs add ~10-15 min across all five.

## 5. Window B order (yours, plus FT)
1. direct s10 vs v2bw4 A/B + s10 vs s9 repeat (Yannic's hold);
2. stack10 W soaks / sanitizers, O1 on / off;
3. **FT-1**;
4. C1 causal arms (decode);
5. carveout (a, b', c1, c3), tail-fill ceiling, module A/A;
6. FT-2.
Realistically two windows: B1 = 1-3, B2 = 4-6.
