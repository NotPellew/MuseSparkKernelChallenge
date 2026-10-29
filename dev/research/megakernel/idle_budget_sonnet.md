# Decode-layer idle budget per shape and per kernel boundary (deliverable 1, megakernel investigation)

Written 2026-10-29 12:27 UTC by the Sonnet 5.5 research sub-agent for team NotPellew. Desk analysis only: no GPU, no box, no okc, no compile, no git write. Everything below is computed by the scripts in this folder from files that already exist in the repo (`trace_parse.py`, `idle_budget.py`, `agg.py`, `make_report.py`; outputs `trace_tables.json`, `idle_budget_data.json`).

Labels: **MEASURED** `file` (a number read from a repo file or an nsys trace), **DERIVED** (arithmetic on measured numbers, shown), **ESTIMATE** (a judgement or an unmeasured assumption, with its basis). Where a number comes from a specific code version it says which.

## 0. Headline numbers

- **Where the time goes at d1 sliding (stack8b, MEASURED trace):** span 75.2 µs = 49.9 µs lone-kernel byte floors (66 %, glue launch floors excluded) + 2.4 µs qkv cold start + 10.2 µs handoff-type cost (the only part a boundary-removing fusion can touch, tier 1) + 11.4 µs inside attention and MoE (tier 2) + 1.3 µs other (GEMM excess beyond the edge cap, surviving glue edge).
- **Upper bound on what a perfect megakernel removes (tier 1: gaps, launch/PDL overhead, handoff tails, glue nodes at zero fused-work cost): 4.0–13.5 % of a shape's span; **+9.34 % decode score**; the "half of it" case is **+4.45 %**.** Net of in-kernel syncs at 0.9 µs per fused edge it is +4.61 % (all edges fused) / +5.54 % (fuse only edges worth more than one sync).
- **Outer bound if the megakernel also removes attention's latency chain (overlapped with the qkv stream) and the MoE's structural holes (tier 2): +31.18 %.** That needs designs (a) and (b) of the brief to work completely; nothing in the data shows they can.
- **Most kernel boundaries into a streaming kernel are already nearly free.** At T ≤ 32 the o-proj and unpooler consumers add only 0.2–1.6 / 0.6–1.7 µs beyond a lone streaming kernel of their size (X, §1) because every sk2 kernel pre-stages weights before `griddepcontrol.wait`, and PDL already overlaps 6–13 µs per shape at T ≤ 32. The money is in the glue nodes (K4 `_boundary1`: 2.5–2.8 µs at T = 16/32 and 5.9–10.2 µs at T = 128/256 [absent at T ≤ 8 since O1]; K6 `_route_split` at T = 32: 4.0 µs, `_route` at T ≥ 128: 5.4–6.7 µs; K9 `_boundary2`: 4.0–4.5 µs at T ≤ 32, 6.1–8.7 µs at T ≥ 128), and K8\|K9 alone is worth +3.3 % score (the largest single boundary).
- **The score model is validated:** with np2b's measured glue-node removals (b1 2.85, route 3.95, b2 4.4 µs at T ≤ 32 and 9.4 / 6.2 / 7.15 at T ≥ 128) on np2b spans, the exact load-level geomean gives +2.60 / +2.86 / +3.23 % and +9.25 % for all three, against np2b's MEASURED +2.74 / +2.80 / +3.35 % and +9.42 % (`agg.py`, last lines of its output).

## 1. Sources, files and conventions

| what | file | code version it describes | label |
|---|---|---|---|
| per-kernel start / duration, 12 scored shapes, 20 cold-L2 graph replays each (2 dropped, 18 medians) | `problems/decode_layer/o7splitk/results/stks8b_3_cand_stack8b_nsys_cuda_gpu_trace.csv` (+ `.order.json`) | **stack8b** f26366b8 = board v2bw4 + O1 (no `_boundary1` at T ≤ 8) + rw8 + TG/FINPF. **Primary table.** | MEASURED |
| same, board file | `.../stks8b_1_cand_v2bw4_nsys_cuda_gpu_trace.csv` | **v2bw4** 7e60888d (judge run 72eeacf8, 2.1229×) | MEASURED |
| DRAM MB and GFLOP per kernel (ncu) | `problems/decode_layer/rebase/ROOFLINE_np2b.md` §9 | np2b (job 0235). Weights and attention bytes do not change between np2b and stack8b; the MoE bytes depend on the routing draw (same dev seeds) | MEASURED, reused |
| lone-kernel streaming time vs size (cold L2, best CTA config) | `problems/decode_layer/rebase/lab/results/fusion/bw_probe.json` (= ROOFLINE_np2b §1, job 0245) | - | MEASURED |
| glue-node ablations (work skipped / node removed) | ROOFLINE_np2b §3 (jobs 0236, 0251, 0253) | np2b | MEASURED |
| MoE phase stamps (barrier, final combine) | ROOFLINE_np2b §4 (job 0252) | np2b-era MoE | MEASURED |
| judge times of the board file | `problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.{72eeacf8,98626206}.txt` | v2bw4, mean of the two runs; base times for the score maps | MEASURED |
| PDL placement (where each kernel triggers) | ROOFLINE_np2b §11 | np2c line numbers | SOURCE |

Not used: `h200/results/stk_s8b_gate/` and `stk_stack8_gate/` `census_cuda_gpu_trace.csv`. They are census traces of the gate cases (`ctx 8000`, batch 1–16), not the scored `ctx 80000` shapes. `problems/decode_layer/o7splitk/COUNT.md` + `handoff.py` read the same two nsys traces I use; I reproduce their K7→K8→K9 numbers (e.g. K8 starts 1.73 µs before K7 ends at d1 sliding on v2bw4) in the same session.

**Definitions** (one kernel k in the replay order, medians over 18 replays):
- `start`, `end`, `dur` from the trace, `start` relative to the first kernel's start; **span** = end of the last kernel. The cold-L2 flush kernel and the graph-launch latency before the first kernel are not in the span.
- **gap** = start(k) − end(k−1). Negative = PDL overlap: the kernel's CTAs are resident (and spinning in `griddepcontrol.wait` or pre-staging weights) before the producer ends. **incr** = end(k) − end(k−1) = gap + dur. The incr of all kernels sum to the span exactly.
- **floor** = max(lone-kernel time for the kernel's DRAM bytes from the measured size curve, FLOPs / 989 TFLOP/s). The curve point used is printed in every row (§3). Above 128 MB the curve is the probe's own points (172 MB 4.27, 256 MB 4.27, 347 MB 4.36, 520 MB 4.40, 660 MB 4.39 TB/s), so a lone kernel pays its ramp and tail in the floor. The asymptotic floor (bytes / 4.43 TB/s) is also given in the summary. For glue kernels the floor is the smallest probe point (0.66–0.8 µs), i.e. a launch-like floor.
- **in-kernel idle** = dur − floor (as asked). Caution: under PDL, `dur` counts from CTA launch, so it contains the time the CTAs sit in `griddepcontrol.wait` while the producer is still running. That is why the sum of idle is large and the sum of gaps is negative; the identity is exact: **span = Σ floor + Σ (dur − floor) + Σ gap** (DERIVED; the residual in the tables is only that a sum of medians is not the median of sums, ≤ 1.1 µs).
- The more useful **critical-path view**: **X = incr − floor** is what each kernel adds to the chain beyond a lone streaming kernel of its size. Σ X (incl. qkv) = span − Σ floor.
- **Edge cost is attributed to the consumer kernel** (boundary k−1|k carries X of k). A glue node owns both of its edges: its price sits on its input edge.
- **Score model** (DERIVED, exact): load_j = 46·t_sliding,j + 16·t_full,j, 6 loads, gain = (1/6) Σ_j ln(L_j / (L_j − ΔL_j)). Base times L_j are the judge's `yours` for the board file (mean of two runs: 74.4, 81.6, 135.7, 212.4, 158.5, 306.2, 111.0, 120.2, 248.0, 332.8, 319.2, 485.2 µs for the 12 shapes in table order); savings are applied in µs as measured in nsys. np2b's approximation Σ w/372·ln(span/(span−s)) agrees with the exact form within 0.02 pt.

## 2. Summary table (stack8b trace; judge column = board file v2bw4)

| shape | w | span stack8b | span v2bw4 | judge v2bw4 | Σ floor (curve) | Σ floor (4.43 TB/s) | Σ in-kernel idle (dur−floor) | Σ gaps | floors excl. glue | **megakernel-removable UB (tier 1)** | tier 2 (attn chain + MoE structure) | rest (qkv cold start, GEMM excess, surviving glue edge) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 1 sliding | 46 | 75.2 | 79.6 | 74.4 | 50.5 | 44.3 | 30.1 | -6.0 | 49.9 | 10.2 (14 %) | 11.4 | 3.8 |
| decode 1 full | 16 | 80.8 | 85.3 | 81.6 | 55.6 | 48.9 | 31.1 | -6.0 | 54.9 | 9.9 (12 %) | 11.8 | 4.3 |
| decode 16 sliding | 46 | 138.8 | 137.6 | 135.7 | 101.6 | 94.0 | 44.4 | -7.6 | 100.0 | 9.3 (7 %) | 19.3 | 10.2 |
| decode 16 full | 16 | 229.3 | 228.2 | 212.4 | 183.3 | 175.6 | 53.9 | -8.1 | 181.7 | 9.3 (4 %) | 28.7 | 9.7 |
| decode 32 sliding | 46 | 176.1 | 176.9 | 158.5 | 127.3 | 118.4 | 60.7 | -12.1 | 124.6 | 14.8 (8 %) | 28.1 | 8.5 |
| decode 32 full | 16 | 321.2 | 320.9 | 306.2 | 261.9 | 253.3 | 71.6 | -12.9 | 259.3 | 14.1 (4 %) | 39.5 | 8.3 |
| verify 1 sliding | 46 | 101.0 | 102.9 | 111.0 | 70.1 | 63.7 | 37.7 | -6.9 | 69.4 | 10.1 (10 %) | 15.8 | 5.7 |
| verify 1 full | 16 | 101.6 | 103.2 | 120.2 | 68.5 | 61.9 | 39.0 | -6.6 | 67.9 | 10.0 (10 %) | 17.6 | 6.0 |
| verify 16 sliding | 46 | 247.5 | 247.1 | 248.0 | 177.8 | 170.3 | 65.0 | +3.9 | 172.3 | 20.4 (8 %) | 39.4 | 15.5 |
| verify 16 full | 16 | 335.2 | 336.2 | 332.8 | 251.9 | 244.3 | 78.9 | +4.0 | 246.4 | 20.7 (6 %) | 53.1 | 14.9 |
| verify 32 sliding | 46 | 318.0 | 318.5 | 319.2 | 217.1 | 211.3 | 96.6 | +3.4 | 207.8 | 28.6 (9 %) | 51.8 | 29.8 |
| verify 32 full | 16 | 481.6 | 484.6 | 485.2 | 355.0 | 349.8 | 122.5 | +3.5 | 345.8 | 28.3 (6 %) | 77.9 | 29.6 |

Units µs. Σ floor + Σ idle + Σ gap = span (± ≤ 1.1 µs, see §1). Σ floor (4.43 TB/s) is np2b's asymptotic floor without the launch term; span − that = np2b's "lost" in the new code. Tier 1 is defined in §4, tier 2 in §5. **Exact ladder (DERIVED):** span = floors excl. glue + tier 1 + tier 2 + rest, where the glue kernels' own launch-like floors (0.7–3.8 µs) are inside tier 1 (a glue node's price is its whole incr minus the edge that survives its removal).

Sessions differ: stack8b vs v2bw4 spans at T ≥ 16 (identical code except TG/FINPF in the tiny MoE builds) differ by -3.1…+1.2 µs, so treat ±1 µs as session noise. At T ≤ 8 stack8b is 1.7–4.5 µs faster than v2bw4 (O1 + rw8 + TG/FINPF; stack HANDOFF spans 0601: o1c alone −2.6 d1s, −2.3 d1f, −2.2 v1s). The judge column is the board file v2bw4 on the judge GPU, vs the v2bw4 nsys span: d1s -7 %, d1f -4 %, d16s -1 %, d16f -7 %, d32s -10 %, d32f -5 %, v1s +8 %, v1f +16 %, v16s +0 %, v16f -1 %, v32s +0 %, v32f +0 % (v1 is higher on the judge because its routing draw touches more experts: its profile shows `moe_fused` 74 µs at v1 sliding vs 50 µs here; d1/d32 are lower on the judge).

## 3. Per-shape tables (stack8b trace; floors from the measured curve)

Columns: MB = DRAM MB (ncu, np2b §9); rate = interpolated lone-kernel TB/s at that size, with the two probe points that bracket it (MB: TB/s from bw_probe); floor = lone-kernel µs for those bytes; tensor = FLOPs/989 TFLOP/s (shown when ≥ 1 µs; the floor is the max of the two); start/dur/end from the trace; idle = dur − floor; gap = start − previous end; X = incr − floor.

### decode 1 sliding (T = 1, weight 46): span 75.25 µs stack8b / 79.63 v2bw4 / judge 74.4

| kernel | MB | GFLOP | rate TB/s [probe pts] | floor µs | tensor µs | start | dur | end | incr | idle = dur−floor | gap | X = incr−floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 qkv (96×1) | 28.5 | 0.04 | 3.79 [16: 3.50 .. 28.5: 3.79] | 7.52 | - | 0.00 | 9.94 | 9.94 | 9.94 | +2.42 | - | +2.42 |
| K2 attn (32×1) | 0.6 | 0.01 | 0.84 (launch-bound) | 0.69 | - | 9.47 | 5.81 | 15.34 | 5.41 | +5.12 | -0.50 | +4.72 |
| K3 o-proj (256×1) | 12.6 | 0.02 | 3.37 [12.6: 3.37 .. 16: 3.50] | 3.75 | - | 12.91 | 7.55 | 20.58 | 5.23 | +3.80 | -2.27 | +1.48 |
| K5 pooler+router (128×1) | 60.9 | 0.08 | 4.10 [48: 3.99 .. 61: 4.10] | 14.86 | - | 19.02 | 18.82 | 37.66 | 17.09 | +3.95 | -1.58 | +2.23 |
| K7 moe_fused (132×1) | 87.4 | 0.30 | 4.18 [87: 4.18 .. 128: 4.27] | 20.91 | - | 37.22 | 28.72 | 66.56 | 28.90 | +7.81 | -0.42 | +7.99 |
| K8 unpooler (128×1) | 6.3 | 0.01 | 2.93 [4: 2.72 .. 8: 3.01] | 2.16 | - | 65.63 | 4.70 | 70.35 | 3.79 | +2.54 | -0.93 | +1.63 |
| K9 _boundary2 (1×1) | 0.1 | 0.00 | 0.15 (launch-bound) | 0.66 | - | 70.21 | 5.10 | 75.25 | 4.90 | +4.45 | -0.16 | +4.24 |

- **Total (DERIVED):** Σ floor 50.55 + Σ idle 30.09 + Σ gap -5.97 = 74.67 µs vs measured span 75.25 (residual +0.58). Σ floor + Σ X = 75.25.
- **Ladder (DERIVED, defs in §4–5):** floors excl. glue 49.9 | qkv cold start 2.4 | tier 1 handoff-type 10.2 | tier 2 attention chain + MoE structure 11.4 | tier 3 GEMM inefficiency 0.9 | surviving glue edge 0.5.
- v2bw4 trace of the same shape: span 79.63 (stack8b is 4.4 µs faster) with `_boundary1` (4.77 µs incr) still present.

### decode 1 full (T = 1, weight 16): span 80.85 µs stack8b / 85.34 v2bw4 / judge 81.6

| kernel | MB | GFLOP | rate TB/s [probe pts] | floor µs | tensor µs | start | dur | end | incr | idle = dur−floor | gap | X = incr−floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 qkv (96×1) | 28.5 | 0.04 | 3.79 [16: 3.50 .. 28.5: 3.79] | 7.52 | - | 0.00 | 9.92 | 9.92 | 9.92 | +2.40 | - | +2.40 |
| K2 attn (252×1) | 20.9 | 0.33 | 3.65 [16: 3.50 .. 28.5: 3.79] | 5.73 | - | 9.50 | 11.38 | 20.99 | 11.07 | +5.65 | -0.43 | +5.35 |
| K3 o-proj (256×1) | 12.6 | 0.02 | 3.37 [12.6: 3.37 .. 16: 3.50] | 3.75 | - | 18.35 | 7.73 | 26.08 | 5.09 | +3.98 | -2.64 | +1.34 |
| K5 pooler+router (128×1) | 60.8 | 0.08 | 4.10 [48: 3.99 .. 61: 4.10] | 14.84 | - | 24.56 | 18.99 | 43.79 | 17.71 | +4.15 | -1.55 | +2.87 |
| K7 moe_fused (132×1) | 87.4 | 0.30 | 4.18 [87: 4.18 .. 128: 4.27] | 20.91 | - | 43.39 | 29.06 | 72.43 | 28.64 | +8.15 | -0.37 | +7.73 |
| K8 unpooler (128×1) | 6.3 | 0.01 | 2.93 [4: 2.72 .. 8: 3.01] | 2.16 | - | 71.60 | 4.62 | 76.11 | 3.68 | +2.46 | -0.91 | +1.52 |
| K9 _boundary2 (1×1) | 0.1 | 0.00 | 0.15 (launch-bound) | 0.66 | - | 75.87 | 4.98 | 80.85 | 4.74 | +4.32 | -0.27 | +4.08 |

- **Total (DERIVED):** Σ floor 55.56 + Σ idle 31.11 + Σ gap -6.05 = 80.62 µs vs measured span 80.85 (residual +0.22). Σ floor + Σ X = 80.85.
- **Ladder (DERIVED, defs in §4–5):** floors excl. glue 54.9 | qkv cold start 2.4 | tier 1 handoff-type 9.9 | tier 2 attention chain + MoE structure 11.8 | tier 3 GEMM inefficiency 1.4 | surviving glue edge 0.5.
- v2bw4 trace of the same shape: span 85.34 (stack8b is 4.5 µs faster) with `_boundary1` (4.85 µs incr) still present.

### decode 16 sliding (T = 16, weight 46): span 138.78 µs stack8b / 137.63 v2bw4 / judge 135.7

| kernel | MB | GFLOP | rate TB/s [probe pts] | floor µs | tensor µs | start | dur | end | incr | idle = dur−floor | gap | X = incr−floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 qkv (96×1) | 28.8 | 0.60 | 3.80 [28.5: 3.79 .. 32: 3.86] | 7.58 | - | 0.00 | 10.13 | 10.13 | 10.13 | +2.55 | - | +2.55 |
| K2 attn (16×16) | 8.7 | 0.13 | 3.08 [8: 3.01 .. 12.6: 3.37] | 2.82 | - | 9.55 | 8.58 | 18.06 | 7.94 | +5.75 | -0.62 | +5.11 |
| K3 o-proj (256×1) | 12.7 | 0.27 | 3.37 [12.6: 3.37 .. 16: 3.50] | 3.76 | - | 15.76 | 6.48 | 22.26 | 4.19 | +2.72 | -2.32 | +0.43 |
| K4 _boundary1 (16×1) | 0.8 | 0.00 | 1.05 [0.5: 0.76 .. 1: 1.16] | 0.79 | - | 21.66 | 5.18 | 26.88 | 4.62 | +4.39 | -0.43 | +3.83 |
| K5 pooler+router (128×1) | 61.2 | 1.21 | 4.10 [61: 4.10 .. 64: 4.12] | 14.94 | 1.2 | 24.61 | 21.74 | 46.82 | 19.94 | +6.81 | -2.32 | +5.00 |
| K7 moe_fused (132×1) | 250.5 | 2.32 | 4.33 [172: 4.27 .. 256: 4.33] | 57.89 | 2.3 | 46.43 | 73.84 | 120.19 | 73.38 | +15.95 | -0.38 | +15.48 |
| K8 unpooler (256×1) | 52.6 | 1.07 | 4.03 [48: 3.99 .. 61: 4.10] | 13.05 | 1.1 | 118.98 | 14.98 | 133.82 | 13.63 | +1.93 | -1.15 | +0.58 |
| K9 _boundary2 (16×1) | 0.8 | 0.00 | 1.06 [0.5: 0.76 .. 1: 1.16] | 0.80 | - | 133.60 | 5.15 | 138.78 | 4.96 | +4.35 | -0.22 | +4.16 |

- **Total (DERIVED):** Σ floor 101.63 + Σ idle 44.45 + Σ gap -7.57 = 138.51 µs vs measured span 138.78 (residual +0.27). Σ floor + Σ X = 138.78.
- **Ladder (DERIVED, defs in §4–5):** floors excl. glue 100.0 | qkv cold start 2.6 | tier 1 handoff-type 9.3 | tier 2 attention chain + MoE structure 19.3 | tier 3 GEMM inefficiency 5.0 | surviving glue edge 2.6.

### decode 16 full (T = 16, weight 16): span 229.34 µs stack8b / 228.24 v2bw4 / judge 212.4

| kernel | MB | GFLOP | rate TB/s [probe pts] | floor µs | tensor µs | start | dur | end | incr | idle = dur−floor | gap | X = incr−floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 qkv (96×1) | 28.7 | 0.60 | 3.80 [28.5: 3.79 .. 32: 3.86] | 7.57 | - | 0.00 | 9.95 | 9.95 | 9.95 | +2.38 | - | +2.38 |
| K2 attn (264×1) | 335.7 | 5.25 | 4.37 [256: 4.33 .. 347: 4.38] | 76.77 | 5.3 | 9.49 | 89.09 | 98.66 | 88.70 | +12.32 | -0.54 | +11.94 |
| K3 o-proj (256×1) | 12.7 | 0.27 | 3.37 [12.6: 3.37 .. 16: 3.50] | 3.76 | - | 95.84 | 6.64 | 102.59 | 3.94 | +2.88 | -2.80 | +0.18 |
| K4 _boundary1 (16×1) | 0.8 | 0.00 | 1.05 [0.5: 0.76 .. 1: 1.16] | 0.79 | - | 102.13 | 5.30 | 107.50 | 4.91 | +4.50 | -0.38 | +4.12 |
| K5 pooler+router (128×1) | 61.0 | 1.21 | 4.10 [61: 4.10 .. 64: 4.12] | 14.89 | 1.2 | 105.10 | 21.87 | 127.14 | 19.63 | +6.99 | -2.37 | +4.75 |
| K7 moe_fused (132×1) | 285.6 | 2.72 | 4.35 [256: 4.33 .. 347: 4.38] | 65.66 | 2.8 | 126.75 | 84.11 | 210.85 | 83.71 | +18.45 | -0.45 | +18.05 |
| K8 unpooler (256×1) | 52.5 | 1.07 | 4.03 [48: 3.99 .. 61: 4.10] | 13.02 | 1.1 | 209.55 | 15.12 | 224.46 | 13.62 | +2.10 | -1.28 | +0.60 |
| K9 _boundary2 (16×1) | 0.8 | 0.00 | 1.06 [0.5: 0.76 .. 1: 1.16] | 0.80 | - | 224.18 | 5.12 | 229.34 | 4.88 | +4.32 | -0.24 | +4.08 |

- **Total (DERIVED):** Σ floor 183.26 + Σ idle 53.94 + Σ gap -8.11 = 229.09 µs vs measured span 229.34 (residual +0.26). Σ floor + Σ X = 229.34.
- **Ladder (DERIVED, defs in §4–5):** floors excl. glue 181.7 | qkv cold start 2.4 | tier 1 handoff-type 9.3 | tier 2 attention chain + MoE structure 28.7 | tier 3 GEMM inefficiency 4.7 | surviving glue edge 2.6.

### decode 32 sliding (T = 32, weight 46): span 176.08 µs stack8b / 176.90 v2bw4 / judge 158.5

| kernel | MB | GFLOP | rate TB/s [probe pts] | floor µs | tensor µs | start | dur | end | incr | idle = dur−floor | gap | X = incr−floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 qkv (96×1) | 29.0 | 1.21 | 3.80 [28.5: 3.79 .. 32: 3.86] | 7.63 | 1.2 | 0.00 | 11.54 | 11.54 | 11.54 | +3.90 | - | +3.90 |
| K2 attn (8×32) | 17.4 | 0.27 | 3.55 [16: 3.50 .. 28.5: 3.79] | 4.90 | - | 11.17 | 10.32 | 21.55 | 10.02 | +5.42 | -0.35 | +5.12 |
| K3 o-proj (256×1) | 12.7 | 0.54 | 3.37 [12.6: 3.37 .. 16: 3.50] | 3.77 | - | 19.71 | 6.58 | 26.32 | 4.77 | +2.81 | -1.92 | +1.00 |
| K4 _boundary1 (32×1) | 1.6 | 0.00 | 1.62 [1: 1.16 .. 2: 1.84] | 1.00 | - | 25.90 | 5.10 | 30.98 | 4.66 | +4.10 | -0.37 | +3.65 |
| K5 pooler+router (128×1) | 53.0 | 2.15 | 4.04 [48: 3.99 .. 61: 4.10] | 13.13 | 2.2 | 28.72 | 16.72 | 45.44 | 14.46 | +3.59 | -2.27 | +1.34 |
| K5b router (96×1) | 8.9 | 0.27 | 3.11 [8: 3.01 .. 12.6: 3.37] | 2.88 | - | 44.77 | 5.68 | 50.45 | 5.01 | +2.80 | -0.69 | +2.13 |
| K6 route (32×1) | 0.3 | 0.00 | 0.49 (launch-bound) | 0.66 | - | 49.78 | 4.62 | 54.45 | 4.00 | +3.97 | -0.69 | +3.34 |
| K7 moe_fused (132×1) | 346.9 | 4.93 | 4.38 [256: 4.33 .. 347: 4.38] | 79.25 | 5.0 | 54.03 | 103.57 | 157.73 | 103.28 | +24.32 | -0.42 | +24.03 |
| K8 unpooler (128×1) | 52.8 | 2.15 | 4.04 [48: 3.99 .. 61: 4.10] | 13.08 | 2.2 | 152.90 | 18.77 | 171.55 | 13.82 | +5.68 | -4.75 | +0.74 |
| K9 _boundary2 (32×1) | 1.6 | 0.00 | 1.63 [1: 1.16 .. 2: 1.84] | 1.01 | - | 170.94 | 5.12 | 176.08 | 4.53 | +4.11 | -0.58 | +3.52 |

- **Total (DERIVED):** Σ floor 127.30 + Σ idle 60.72 + Σ gap -12.08 = 175.93 µs vs measured span 176.08 (residual +0.15). Σ floor + Σ X = 176.08.
- **Ladder (DERIVED, defs in §4–5):** floors excl. glue 124.6 | qkv cold start 3.9 | tier 1 handoff-type 14.8 | tier 2 attention chain + MoE structure 28.1 | tier 3 GEMM inefficiency 2.0 | surviving glue edge 2.6.

### decode 32 full (T = 32, weight 16): span 321.20 µs stack8b / 320.93 v2bw4 / judge 306.2

| kernel | MB | GFLOP | rate TB/s [probe pts] | floor µs | tensor µs | start | dur | end | incr | idle = dur−floor | gap | X = incr−floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 qkv (96×1) | 29.0 | 1.21 | 3.80 [28.5: 3.79 .. 32: 3.86] | 7.64 | 1.2 | 0.00 | 11.18 | 11.18 | 11.18 | +3.55 | - | +3.55 |
| K2 attn (264×1) | 671.8 | 10.53 | 4.42 [660: 4.41 .. 1024: 4.45] | 152.12 | 10.6 | 10.74 | 170.06 | 180.94 | 169.76 | +17.95 | -0.48 | +17.64 |
| K3 o-proj (256×1) | 12.7 | 0.54 | 3.37 [12.6: 3.37 .. 16: 3.50] | 3.77 | - | 178.18 | 6.90 | 185.12 | 4.18 | +3.13 | -2.82 | +0.41 |
| K4 _boundary1 (32×1) | 1.6 | 0.00 | 1.62 [1: 1.16 .. 2: 1.84] | 1.00 | - | 184.67 | 5.15 | 189.82 | 4.70 | +4.15 | -0.34 | +3.70 |
| K5 pooler+router (128×1) | 53.1 | 2.15 | 4.04 [48: 3.99 .. 61: 4.10] | 13.16 | 2.2 | 187.65 | 16.61 | 204.43 | 14.61 | +3.45 | -2.24 | +1.45 |
| K5b router (96×1) | 8.9 | 0.27 | 3.11 [8: 3.01 .. 12.6: 3.37] | 2.88 | - | 203.78 | 5.70 | 209.47 | 5.04 | +2.82 | -0.66 | +2.16 |
| K6 route (32×1) | 0.3 | 0.00 | 0.49 (launch-bound) | 0.66 | - | 208.70 | 4.67 | 213.41 | 3.94 | +4.02 | -0.67 | +3.28 |
| K7 moe_fused (132×1) | 289.9 | 4.73 | 4.35 [256: 4.33 .. 347: 4.38] | 66.61 | 4.8 | 212.93 | 89.94 | 302.88 | 89.47 | +23.32 | -0.48 | +22.86 |
| K8 unpooler (128×1) | 52.9 | 2.15 | 4.04 [48: 3.99 .. 61: 4.10] | 13.10 | 2.2 | 298.19 | 18.22 | 316.56 | 13.68 | +5.12 | -4.59 | +0.58 |
| K9 _boundary2 (32×1) | 1.6 | 0.00 | 1.63 [1: 1.16 .. 2: 1.84] | 1.01 | - | 316.06 | 5.12 | 321.20 | 4.64 | +4.11 | -0.58 | +3.63 |

- **Total (DERIVED):** Σ floor 261.94 + Σ idle 71.61 + Σ gap -12.93 = 320.63 µs vs measured span 321.20 (residual +0.58). Σ floor + Σ X = 321.20.
- **Ladder (DERIVED, defs in §4–5):** floors excl. glue 259.3 | qkv cold start 3.5 | tier 1 handoff-type 14.1 | tier 2 attention chain + MoE structure 39.5 | tier 3 GEMM inefficiency 2.1 | surviving glue edge 2.6.

### verify 1 sliding (T = 8, weight 46): span 101.04 µs stack8b / 102.94 v2bw4 / judge 111.0

| kernel | MB | GFLOP | rate TB/s [probe pts] | floor µs | tensor µs | start | dur | end | incr | idle = dur−floor | gap | X = incr−floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 qkv (96×1) | 28.6 | 0.30 | 3.79 [28.5: 3.79 .. 32: 3.86] | 7.55 | - | 0.00 | 9.89 | 9.89 | 9.89 | +2.34 | - | +2.34 |
| K2 attn (33×1) | 0.6 | 0.07 | 0.90 [0.5: 0.76 .. 1: 1.16] | 0.71 | - | 9.44 | 8.67 | 18.18 | 8.29 | +7.96 | -0.43 | +7.57 |
| K3 o-proj (256×1) | 12.6 | 0.13 | 3.37 [12.6: 3.37 .. 16: 3.50] | 3.75 | - | 14.48 | 8.90 | 23.39 | 5.22 | +5.14 | -3.68 | +1.46 |
| K5 pooler+router (128×1) | 61.2 | 0.60 | 4.10 [61: 4.10 .. 64: 4.12] | 14.93 | - | 22.26 | 20.10 | 42.42 | 19.02 | +5.17 | -1.18 | +4.09 |
| K7 moe_fused (132×1) | 172.3 | 1.21 | 4.27 [172: 4.27 .. 256: 4.33] | 40.32 | 1.2 | 42.11 | 50.10 | 92.26 | 49.84 | +9.78 | -0.29 | +9.52 |
| K8 unpooler (128×1) | 6.4 | 0.07 | 2.93 [4: 2.72 .. 8: 3.01] | 2.18 | - | 91.22 | 4.90 | 96.18 | 3.92 | +2.72 | -1.02 | +1.74 |
| K9 _boundary2 (8×1) | 0.3 | 0.00 | 0.52 (launch-bound) | 0.66 | - | 95.87 | 5.22 | 101.04 | 4.86 | +4.56 | -0.34 | +4.21 |

- **Total (DERIVED):** Σ floor 70.10 + Σ idle 37.66 + Σ gap -6.93 = 100.83 µs vs measured span 101.04 (residual +0.21). Σ floor + Σ X = 101.04.
- **Ladder (DERIVED, defs in §4–5):** floors excl. glue 69.4 | qkv cold start 2.3 | tier 1 handoff-type 10.1 | tier 2 attention chain + MoE structure 15.8 | tier 3 GEMM inefficiency 2.8 | surviving glue edge 0.5.
- v2bw4 trace of the same shape: span 102.94 (stack8b is 1.9 µs faster) with `_boundary1` (4.86 µs incr) still present.

### verify 1 full (T = 8, weight 16): span 101.57 µs stack8b / 103.25 v2bw4 / judge 120.2

| kernel | MB | GFLOP | rate TB/s [probe pts] | floor µs | tensor µs | start | dur | end | incr | idle = dur−floor | gap | X = incr−floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 qkv (96×1) | 28.6 | 0.30 | 3.79 [28.5: 3.79 .. 32: 3.86] | 7.55 | - | 0.00 | 10.00 | 10.00 | 10.00 | +2.45 | - | +2.45 |
| K2 attn (252×1) | 21.1 | 2.62 | 3.65 [16: 3.50 .. 28.5: 3.79] | 5.79 | 2.6 | 9.50 | 15.28 | 25.09 | 15.09 | +9.49 | -0.51 | +9.30 |
| K3 o-proj (256×1) | 12.6 | 0.13 | 3.37 [12.6: 3.37 .. 16: 3.50] | 3.75 | - | 22.02 | 8.27 | 30.48 | 5.39 | +4.52 | -2.88 | +1.64 |
| K5 pooler+router (128×1) | 61.0 | 0.60 | 4.10 [48: 3.99 .. 61: 4.10] | 14.88 | - | 29.17 | 20.53 | 49.81 | 19.33 | +5.65 | -1.42 | +4.45 |
| K7 moe_fused (132×1) | 143.9 | 1.41 | 4.27 [128: 4.27 .. 172: 4.27] | 33.72 | 1.4 | 49.55 | 43.55 | 93.17 | 43.36 | +9.84 | -0.26 | +9.64 |
| K8 unpooler (128×1) | 6.4 | 0.07 | 2.93 [4: 2.72 .. 8: 3.01] | 2.18 | - | 92.03 | 4.74 | 96.74 | 3.57 | +2.56 | -1.20 | +1.39 |
| K9 _boundary2 (8×1) | 0.3 | 0.00 | 0.52 (launch-bound) | 0.66 | - | 96.40 | 5.15 | 101.57 | 4.83 | +4.50 | -0.30 | +4.18 |

- **Total (DERIVED):** Σ floor 68.52 + Σ idle 39.00 + Σ gap -6.61 = 100.91 µs vs measured span 101.57 (residual +0.66). Σ floor + Σ X = 101.57.
- **Ladder (DERIVED, defs in §4–5):** floors excl. glue 67.9 | qkv cold start 2.5 | tier 1 handoff-type 10.0 | tier 2 attention chain + MoE structure 17.6 | tier 3 GEMM inefficiency 3.1 | surviving glue edge 0.5.
- v2bw4 trace of the same shape: span 103.25 (stack8b is 1.7 µs faster) with `_boundary1` (4.85 µs incr) still present.

### verify 16 sliding (T = 128, weight 46): span 247.52 µs stack8b / 247.14 v2bw4 / judge 248.0

| kernel | MB | GFLOP | rate TB/s [probe pts] | floor µs | tensor µs | start | dur | end | incr | idle = dur−floor | gap | X = incr−floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 qkv (108×1) | 41.5 | 4.83 | 3.95 [32: 3.86 .. 48: 3.99] | 10.52 | 4.9 | 0.00 | 13.90 | 13.90 | 13.90 | +3.39 | - | +3.39 |
| K2 attn (8×16) | 9.7 | 1.07 | 3.17 [8: 3.01 .. 12.6: 3.37] | 3.06 | 1.1 | 14.40 | 11.58 | 25.98 | 12.08 | +8.53 | +0.45 | +9.02 |
| K3 o-proj (128×1) | 17.1 | 2.15 | 3.53 [16: 3.50 .. 28.5: 3.79] | 4.82 | 2.2 | 26.78 | 6.88 | 33.73 | 7.74 | +2.06 | +0.80 | +2.92 |
| K4 _boundary1 (128×1) | 6.3 | 0.00 | 2.93 [4: 2.72 .. 8: 3.01] | 2.16 | - | 34.18 | 5.41 | 39.63 | 5.90 | +3.24 | +0.45 | +3.74 |
| K5 pooler+router (2×58) | 80.1 | 9.66 | 4.16 [64: 4.12 .. 87: 4.18] | 19.23 | 9.8 | 40.05 | 24.72 | 65.09 | 25.46 | +5.49 | +0.42 | +6.22 |
| K6 route (128×1) | 2.4 | 0.00 | 2.06 [2: 1.84 .. 4: 2.72] | 1.16 | - | 65.39 | 5.09 | 70.48 | 5.39 | +3.93 | +0.32 | +4.23 |
| K7 moe_fused (132×1) | 520.1 | 17.21 | 4.42 [520: 4.42 .. 660: 4.41] | 117.55 | 17.4 | 70.91 | 148.29 | 219.39 | 148.91 | +30.74 | +0.38 | +31.37 |
| K8 unpooler (2×64) | 70.7 | 8.59 | 4.14 [64: 4.12 .. 87: 4.18] | 17.08 | 8.7 | 220.08 | 21.10 | 241.39 | 22.00 | +4.03 | +0.72 | +4.92 |
| K9 _boundary2 (128×1) | 6.4 | 0.00 | 2.93 [4: 2.72 .. 8: 3.01] | 2.17 | - | 241.71 | 5.76 | 247.52 | 6.13 | +3.59 | +0.29 | +3.96 |

- **Total (DERIVED):** Σ floor 177.75 + Σ idle 64.98 + Σ gap +3.90 = 246.64 µs vs measured span 247.52 (residual +0.88). Σ floor + Σ X = 247.52.
- **Ladder (DERIVED, defs in §4–5):** floors excl. glue 172.3 | qkv cold start 3.4 | tier 1 handoff-type 20.4 | tier 2 attention chain + MoE structure 39.4 | tier 3 GEMM inefficiency 12.1 | surviving glue edge 0.0.

### verify 16 full (T = 128, weight 16): span 335.19 µs stack8b / 336.19 v2bw4 / judge 332.8

| kernel | MB | GFLOP | rate TB/s [probe pts] | floor µs | tensor µs | start | dur | end | incr | idle = dur−floor | gap | X = incr−floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 qkv (108×1) | 41.5 | 4.83 | 3.95 [32: 3.86 .. 48: 3.99] | 10.52 | 4.9 | 0.00 | 13.95 | 13.95 | 13.95 | +3.43 | - | +3.43 |
| K2 attn (264×1) | 337.8 | 41.94 | 4.37 [256: 4.33 .. 347: 4.38] | 77.24 | 42.4 | 14.42 | 101.63 | 116.29 | 102.34 | +24.40 | +0.42 | +25.10 |
| K3 o-proj (128×1) | 17.1 | 2.15 | 3.53 [16: 3.50 .. 28.5: 3.79] | 4.82 | 2.2 | 117.02 | 7.12 | 124.08 | 7.79 | +2.30 | +0.58 | +2.97 |
| K4 _boundary1 (128×1) | 6.3 | 0.00 | 2.93 [4: 2.72 .. 8: 3.01] | 2.16 | - | 124.59 | 5.50 | 130.11 | 6.03 | +3.34 | +0.45 | +3.87 |
| K5 pooler+router (2×58) | 80.1 | 9.66 | 4.16 [64: 4.12 .. 87: 4.18] | 19.23 | 9.8 | 130.53 | 24.21 | 154.91 | 24.80 | +4.98 | +0.43 | +5.57 |
| K6 route (128×1) | 2.4 | 0.00 | 2.06 [2: 1.84 .. 4: 2.72] | 1.16 | - | 155.20 | 5.14 | 160.34 | 5.42 | +3.97 | +0.29 | +4.26 |
| K7 moe_fused (132×1) | 520.1 | 18.72 | 4.42 [520: 4.42 .. 660: 4.41] | 117.54 | 18.9 | 160.74 | 146.40 | 306.91 | 146.58 | +28.86 | +0.42 | +29.03 |
| K8 unpooler (2×64) | 70.6 | 8.59 | 4.14 [64: 4.12 .. 87: 4.18] | 17.07 | 8.7 | 307.75 | 21.04 | 328.90 | 21.98 | +3.97 | +0.70 | +4.92 |
| K9 _boundary2 (128×1) | 6.4 | 0.00 | 2.93 [4: 2.72 .. 8: 3.01] | 2.17 | - | 329.22 | 5.86 | 335.19 | 6.29 | +3.69 | +0.32 | +4.12 |

- **Total (DERIVED):** Σ floor 251.92 + Σ idle 78.93 + Σ gap +3.97 = 334.82 µs vs measured span 335.19 (residual +0.37). Σ floor + Σ X = 335.19.
- **Ladder (DERIVED, defs in §4–5):** floors excl. glue 246.4 | qkv cold start 3.4 | tier 1 handoff-type 20.7 | tier 2 attention chain + MoE structure 53.1 | tier 3 GEMM inefficiency 11.5 | surviving glue edge 0.0.

### verify 32 sliding (T = 256, weight 46): span 318.05 µs stack8b / 318.48 v2bw4 / judge 319.2

| kernel | MB | GFLOP | rate TB/s [probe pts] | floor µs | tensor µs | start | dur | end | incr | idle = dur−floor | gap | X = incr−floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 qkv (1×128) | 44.2 | 9.66 | 3.97 [32: 3.86 .. 48: 3.99] | 11.14 | 9.8 | 0.00 | 18.08 | 18.08 | 18.08 | +6.94 | - | +6.94 |
| K2 attn (4×32) | 19.4 | 2.15 | 3.61 [16: 3.50 .. 28.5: 3.79] | 5.37 | 2.2 | 18.51 | 14.90 | 33.41 | 15.33 | +9.53 | +0.32 | +9.96 |
| K3 o-proj (128×1) | 17.3 | 4.29 | 3.54 [16: 3.50 .. 28.5: 3.79] | 4.89 | 4.3 | 33.86 | 8.98 | 42.80 | 9.39 | +4.09 | +0.45 | +4.51 |
| K4 _boundary1 (256×1) | 12.8 | 0.00 | 3.38 [12.6: 3.37 .. 16: 3.50] | 3.80 | - | 43.17 | 9.62 | 53.01 | 10.21 | +5.81 | +0.38 | +6.41 |
| K5 pooler+router (1×128) | 82.2 | 19.33 | 4.17 [64: 4.12 .. 87: 4.18] | 19.71 | 19.5 | 53.46 | 30.85 | 84.69 | 31.68 | +11.14 | +0.45 | +11.97 |
| K6 route (256×1) | 4.7 | 0.00 | 2.80 [4: 2.72 .. 8: 3.01] | 1.69 | - | 84.96 | 6.37 | 91.31 | 6.62 | +4.68 | +0.22 | +4.93 |
| K7 moe_fused (132×1) | 659.4 | 33.02 | 4.41 [520: 4.42 .. 660: 4.41] | 149.36 | 33.4 | 91.70 | 191.60 | 283.54 | 192.22 | +42.24 | +0.42 | +42.86 |
| K8 unpooler (1×128) | 71.4 | 17.18 | 4.14 [64: 4.12 .. 87: 4.18] | 17.37 | 17.4 | 284.35 | 24.93 | 309.31 | 25.78 | +7.56 | +0.74 | +8.41 |
| K9 _boundary2 (256×1) | 12.7 | 0.00 | 3.37 [12.6: 3.37 .. 16: 3.50] | 3.76 | - | 309.57 | 8.38 | 318.05 | 8.74 | +4.63 | +0.26 | +4.98 |

- **Total (DERIVED):** Σ floor 217.09 + Σ idle 96.61 + Σ gap +3.42 = 317.12 µs vs measured span 318.05 (residual +0.93). Σ floor + Σ X = 318.05.
- **Ladder (DERIVED, defs in §4–5):** floors excl. glue 207.8 | qkv cold start 6.9 | tier 1 handoff-type 28.6 | tier 2 attention chain + MoE structure 51.8 | tier 3 GEMM inefficiency 22.9 | surviving glue edge 0.0.

### verify 32 full (T = 256, weight 16): span 481.57 µs stack8b / 484.62 v2bw4 / judge 485.2

| kernel | MB | GFLOP | rate TB/s [probe pts] | floor µs | tensor µs | start | dur | end | incr | idle = dur−floor | gap | X = incr−floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 qkv (1×128) | 44.0 | 9.66 | 3.97 [32: 3.86 .. 48: 3.99] | 11.11 | 9.8 | 0.00 | 18.35 | 18.35 | 18.35 | +7.25 | - | +7.25 |
| K2 attn (264×1) | 667.0 | 83.12 | 4.42 [660: 4.41 .. 1024: 4.45] | 151.06 | 84.0 | 18.69 | 187.34 | 205.97 | 187.62 | +36.28 | +0.29 | +36.55 |
| K3 o-proj (128×1) | 17.3 | 4.29 | 3.54 [16: 3.50 .. 28.5: 3.79] | 4.89 | 4.3 | 206.51 | 8.69 | 215.25 | 9.28 | +3.80 | +0.56 | +4.39 |
| K4 _boundary1 (256×1) | 12.7 | 0.00 | 3.37 [12.6: 3.37 .. 16: 3.50] | 3.76 | - | 215.71 | 9.44 | 225.15 | 9.90 | +5.68 | +0.45 | +6.15 |
| K5 pooler+router (1×128) | 81.9 | 19.33 | 4.17 [64: 4.12 .. 87: 4.18] | 19.66 | 19.5 | 225.58 | 30.61 | 256.11 | 30.96 | +10.95 | +0.45 | +11.30 |
| K6 route (256×1) | 4.7 | 0.00 | 2.80 [4: 2.72 .. 8: 3.01] | 1.69 | - | 256.40 | 6.43 | 262.80 | 6.69 | +4.74 | +0.29 | +5.00 |
| K7 moe_fused (132×1) | 625.9 | 32.11 | 4.42 [520: 4.42 .. 660: 4.41] | 141.72 | 32.5 | 263.28 | 183.31 | 446.83 | 184.03 | +41.59 | +0.42 | +42.31 |
| K8 unpooler (1×128) | 71.6 | 17.18 | 4.14 [64: 4.12 .. 87: 4.18] | 17.37 | 17.4 | 447.54 | 24.88 | 472.88 | 26.05 | +7.51 | +0.70 | +8.68 |
| K9 _boundary2 (256×1) | 12.7 | 0.00 | 3.37 [12.6: 3.37 .. 16: 3.50] | 3.76 | - | 473.12 | 8.48 | 481.57 | 8.69 | +4.72 | +0.26 | +4.93 |

- **Total (DERIVED):** Σ floor 355.01 + Σ idle 122.52 + Σ gap +3.49 = 481.03 µs vs measured span 481.57 (residual +0.54). Σ floor + Σ X = 481.57.
- **Ladder (DERIVED, defs in §4–5):** floors excl. glue 345.8 | qkv cold start 7.2 | tier 1 handoff-type 28.3 | tier 2 attention chain + MoE structure 77.9 | tier 3 GEMM inefficiency 22.4 | surviving glue edge 0.0.

## 4. Per-boundary table (the pricing input for 2–3-kernel partitions)

**Boundaries.** Today's kernels are K1 qkv, K2 attention, K3 o-proj, K4 `_boundary1`, K5 pooler+router (fused `sk2f`), K5b router (only at T = 32, separate), K6 `_route`/`_route_split`, K7 `moe_fused`, K8 unpooler, K9 `_boundary2`. The sequence depends on T (trace-verified, stack8b):

| T | kernel sequence in the graph | boundaries |
|---|---|---|
| 1, 8 (decode 1 / verify 1) | K1 K2 K3 **K5** K7 K8 K9 (O1 deletes K4; rw8 puts the routing into K5) | K1\|K2, K2\|K3, **K3\|K5**, **K5\|K7**, K7\|K8, K8\|K9 (6) |
| 16 (decode 16) | K1 K2 K3 K4 K5 K7 K8 K9 (routing inside K5 through RR) | K1\|K2, K2\|K3, K3\|K4, K4\|K5, **K5\|K7**, K7\|K8, K8\|K9 (7) |
| 32 (decode 32) | K1 K2 K3 K4 K5 K5b K6 K7 K8 K9 | K1\|K2, K2\|K3, K3\|K4, K4\|K5, K5\|K5b, K5b\|K6, K6\|K7, K7\|K8, K8\|K9 (9) |
| 128, 256 (verify 16 / 32; plain launches, no PDL) | K1 K2 K3 K4 K5 K6 K7 K8 K9 (K5 = one cuBLAS GEMM over pooler+router) | K1\|K2 … K8\|K9 (8) |

**What each producer does at its trigger (SOURCE, ROOFLINE_np2b §11; np2c line numbers, same design in v2bw4):** sk2 kernels (K1, K3, K5, K8) trigger `launch_dependents` after their main loop, before the epilogue stores; the attention kernel at the end of its tile loop, before merge/finalize; the Triton glue kernels (K4, K6, K9) at **entry**; the MoE after phases A/B, before its grid barrier and final combine. The MoE takes every SM's shared memory, so K8's CTAs only become resident as K7 CTAs exit. Consequence: the nsys gap K7→K8 is set by how early MoE CTAs without final work exit, not by the trigger.

**Price columns (all per call, µs; DERIVED from the trace unless stated):**
- *gap*, *lead* (= start(next) − start(prev)), *PDL overlap* (= max(0, −gap)): MEASURED trace. *Producer tail*: not observable in nsys; the lower bound is the overlap (the consumer cannot start before the trigger). For the MoE producer the tail after its last phase-B tile is MEASURED (0252, np2b §4): barrier wait + final combine of the last CTA; the part not hidden by K8's early start is *exposed tail* = tail − overlap.
- *X* = consumer incr − consumer floor (ceiling of what removing this edge could return, if the consumer's own work were free to sit anywhere).
- **V (tier-1 price)** = handoff-type cost removable at **zero fused-work cost**: glue consumers (K4, K6/K5b→K6, K9): incr − the edge that survives node removal (class constants from np2b §3: resid b1 2.12 µs, route 0.01, b2 0.49 at T ≤ 32; 0 at T ≥ 128, plain launches); sk2/GEMM consumers: min(X, 1.5 µs) at T ≤ 32 (PDL), min(X, 1.0 µs) at T ≥ 128 [ESTIMATE; basis: an empty glue node costs 2.6 µs = two edges in np2b §3, D-MEGA lab 1.0 µs/edge, plain gaps +0.3…+0.9 µs measured]; attention consumer: min(X, 1.0 µs) [np2b §10: sliding attention is within 0.1–1.2 µs of its lone-kernel fit]; MoE consumer: min(X, 0.3 µs) [D-RF-NP2RR-P4: MoE enters 0.29–0.35 µs after the producer's last CTA]; edges out of a glue node: 0 (priced in the node). The remainder of X is tier 2 (attention, MoE) or tier 3 (GEMMs).
- **Pl (glue input edges only)** = launch/handoff part if the glue chain itself stays (removal − work-skipped, np2b §3 class mids): b1 0.45, route 1.05, b2 1.45 µs at T ≤ 32; 1.1 / 1.65 / 1.65 at T ≥ 128. np2b states the boundary alone is worth 0.7–1.1 % per glue kernel.
- **Score of the cell** = exact geomean gain from saving V on that one shape only (weights and judge base times from §1); the cells of a row add up to about the row total (the geomean is mildly convex).

### 4a. Tier-1 price V per boundary and shape (µs) and the score of removing that boundary in every shape where it exists

| boundary | d1s | d1f | d16s | d16f | d32s | d32f | v1s | v1f | v16s | v16f | v32s | v32f | score % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1\|K2 qkv→attn | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | **0.67** |
| K2\|K3 attn→o | 1.5 | 1.3 | 0.4 | 0.2 | 1.0 | 0.4 | 1.5 | 1.5 | 1.0 | 1.0 | 1.0 | 1.0 | **0.76** |
| K3\|K4 o→b1 | - | - | 2.5 | 2.8 | 2.5 | 2.6 | - | - | 5.9 | 6.0 | 10.2 | 9.9 | **1.35** |
| K4\|K5 b1→pr | - | - | 0.0 | 0.0 | 0.0 | 0.0 | - | - | 0.0 | 0.0 | 0.0 | 0.0 | **0.00** |
| K3\|K5 o→pr (T≤8: K4 deleted by O1) | 1.5 | 1.5 | - | - | - | - | 1.5 | 1.5 | - | - | - | - | **0.55** |
| K5\|K5b pr→rt2 (T=32) | - | - | - | - | 1.5 | 1.5 | - | - | - | - | - | - | **0.13** |
| K5b\|K6 rt2→route (T=32) | - | - | - | - | 4.0 | 3.9 | - | - | - | - | - | - | **0.34** |
| K5\|K6 pr→route (T≥128) | - | - | - | - | - | - | - | - | 5.4 | 5.4 | 6.6 | 6.7 | **0.65** |
| K5\|K7 pr→moe (T≤16: routing inside K5) | 0.3 | 0.3 | 0.3 | 0.3 | - | - | 0.3 | 0.3 | - | - | - | - | **0.14** |
| K6\|K7 route→moe (T≥32) | - | - | - | - | 0.0 | 0.0 | - | - | 0.0 | 0.0 | 0.0 | 0.0 | **0.00** |
| K7\|K8 moe→un | 1.5 | 1.5 | 0.6 | 0.6 | 0.7 | 0.6 | 1.5 | 1.4 | 1.0 | 1.0 | 1.0 | 1.0 | **0.78** |
| K8\|K9 un→b2 | 4.4 | 4.2 | 4.5 | 4.4 | 4.0 | 4.2 | 4.4 | 4.3 | 6.1 | 6.3 | 8.7 | 8.7 | **3.32** |

Σ of the rows = 8.69 % (the tier-1 total is 9.34 %: the log-ratio is convex when a load loses 10–20 % of its time, so rows under-add by about 7 %; price a partition from the µs or with the exact partition table in §6). Glue nodes: K4 is priced on K3\|K4, K6 on K5(b)\|K6, K9 on K8\|K9; the node's output edge carries 0.

### 4b. Measured gap, PDL overlap and exposed producer tail per boundary (µs, MEASURED trace; stack8b)

| boundary | d1s | d1f | d16s | d16f | d32s | d32f | v1s | v1f | v16s | v16f | v32s | v32f |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1\|K2 qkv→attn | -0.46 | -0.42 | -0.58 | -0.46 | -0.37 | -0.45 | -0.45 | -0.50 | +0.50 | +0.46 | +0.43 | +0.34 |
| K2\|K3 attn→o | -2.43 | -2.64 | -2.30 | -2.82 | -1.84 | -2.77 | -3.70 | -3.07 | +0.80 | +0.74 | +0.45 | +0.54 |
| K3\|K4 o→b1 | - | - | -0.59 | -0.46 | -0.42 | -0.45 | - | - | +0.45 | +0.51 | +0.37 | +0.46 |
| K4\|K5 b1→pr | - | - | -2.27 | -2.40 | -2.26 | -2.18 | - | - | +0.42 | +0.42 | +0.45 | +0.43 |
| K3\|K5 o→pr (T≤8: K4 deleted by O1) | -1.55 | -1.52 | - | - | - | - | -1.14 | -1.31 | - | - | - | - |
| K5\|K5b pr→rt2 (T=32) | - | - | - | - | -0.67 | -0.66 | - | - | - | - | - | - |
| K5b\|K6 rt2→route (T=32) | - | - | - | - | -0.67 | -0.77 | - | - | - | - | - | - |
| K5\|K6 pr→route (T≥128) | - | - | - | - | - | - | - | - | +0.30 | +0.29 | +0.27 | +0.29 |
| K5\|K7 pr→moe (T≤16: routing inside K5) | -0.45 | -0.40 | -0.38 | -0.38 | - | - | -0.30 | -0.26 | - | - | - | - |
| K6\|K7 route→moe (T≥32) | - | - | - | - | -0.42 | -0.48 | - | - | +0.43 | +0.40 | +0.38 | +0.48 |
| K7\|K8 moe→un | -0.93 | -0.83 | -1.22 | -1.30 | -4.83 | -4.69 | -1.04 | -1.14 | +0.69 | +0.83 | +0.82 | +0.70 |
| K8\|K9 un→b2 | -0.14 | -0.24 | -0.22 | -0.29 | -0.61 | -0.50 | -0.30 | -0.34 | +0.32 | +0.32 | +0.26 | +0.24 |

Negative = the consumer starts before the producer ends (PDL). Positive (T ≥ 128) = plain launch gap (0.2–0.8 µs per edge). At T ≤ 32 the PDL overlap sums to d1s 6.0, d1f 6.0, d16s 7.6, d16f 8.1, d32s 12.1, d32f 12.9, v1s 6.9, v1f 6.6 µs; at T = 128/256 the positive gaps sum to v16s 3.9, v16f 4.0, v32s 3.4, v32f 3.5 µs.

**MoE producer tail (K7→K8), MEASURED 0252 / np2b §4 (np2b-era MoE; the c1b/TG builds differ slightly):** barrier wait + final combine (last CTA) = *tail*; K8's early start hides part of it.

| shape | barrier wait | final combine median / last CTA | tail = barrier + last | K8 start before K7 end (overlap) | gap K7→K8 | exposed tail = tail − overlap (DERIVED) | K8 incr |
|---|---|---|---|---|---|---|---|
| decode 1 sliding | 0.8 | 0.2 / 2.1 | 2.9 | 0.93 | -0.93 | 2.0 | 3.79 |
| decode 1 full | 0.8 | 0.2 / 2.2 | 3.0 | 0.83 | -0.83 | 2.2 | 3.68 |
| decode 16 sliding | 1.1 | 0.3 / 0.9 | 2.0 | 1.22 | -1.22 | 0.8 | 13.63 |
| decode 16 full | 1.0 | 0.4 / 1.0 | 2.0 | 1.30 | -1.30 | 0.7 | 13.62 |
| decode 32 sliding | 0.8 | 1.2 / 5.3 | 6.1 | 4.83 | -4.83 | 1.3 | 13.82 |
| decode 32 full | 0.8 | 1.0 / 5.4 | 6.2 | 4.69 | -4.69 | 1.5 | 13.68 |
| verify 1 sliding | 1.0 | 0.4 / 0.9 | 1.9 | 1.04 | -1.04 | 0.9 | 3.92 |
| verify 1 full | 1.0 | 0.4 / 1.3 | 2.3 | 1.14 | -1.14 | 1.2 | 3.57 |
| verify 16 sliding | 1.0 | 4.0 / 4.9 | 5.9 | 0.00 | +0.69 | 5.9 | 22.00 |
| verify 16 full | 1.0 | 4.5 / 5.0 | 6.0 | 0.00 | +0.83 | 6.0 | 21.98 |
| verify 32 sliding | 0.9 | 6.5 / 8.1 | 9.0 | 0.00 | +0.82 | 9.0 | 25.78 |
| verify 32 full | 0.8 | 6.3 / 7.9 | 8.7 | 0.00 | +0.70 | 8.7 | 26.05 |

The exposed tail is 0.7–2.2 µs at T ≤ 16 and 1.3–1.5 µs at T = 32; at T = 128/256 it is 5.9–9.0 µs because K8 is a plain launch and cannot start until the MoE ends (final combine 4.0–6.5 µs median, 4.9–8.1 µs last CTA; ROOFLINE_np2b §4). A persistent design that starts the unpooler's weight stream on SMs that finished phase B could in principle hide most of that at T ≥ 128, but this is inside the MoE (tier 2), not a launch gap, and the PDL-at-T ≥ 128 probe (job 0314) measured noise (−0.10 / −0.04 / +0.09 %).

### 4c. Detail per boundary (one table per boundary, rows = shapes)

#### K1\|K2 qkv→attn

| shape | gap | lead | PDL overlap | producer tail | producer dur | consumer dur | consumer incr | consumer floor | X | V (tier 1) | Pl (glue chain stays) | rest of X | score % (this cell) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 1 sliding | -0.46 | 9.47 | 0.46 | ≥ 0.46 | 9.94 | 5.81 | 5.41 | 0.69 | +4.72 | 1.00 | - | 3.72 | 0.163 |
| decode 1 full | -0.42 | 9.50 | 0.42 | ≥ 0.42 | 9.92 | 11.38 | 11.07 | 5.73 | +5.35 | 1.00 | - | 4.35 | 0.057 |
| decode 16 sliding | -0.58 | 9.55 | 0.58 | ≥ 0.58 | 10.13 | 8.58 | 7.94 | 2.82 | +5.11 | 1.00 | - | 4.11 | 0.080 |
| decode 16 full | -0.46 | 9.49 | 0.46 | ≥ 0.46 | 9.95 | 89.09 | 88.70 | 76.77 | +11.94 | 1.00 | - | 10.94 | 0.028 |
| decode 32 sliding | -0.37 | 11.17 | 0.37 | ≥ 0.37 | 11.54 | 10.32 | 10.02 | 4.90 | +5.12 | 1.00 | - | 4.12 | 0.063 |
| decode 32 full | -0.45 | 10.74 | 0.45 | ≥ 0.45 | 11.18 | 170.06 | 169.76 | 152.12 | +17.64 | 1.00 | - | 16.64 | 0.022 |
| verify 1 sliding | -0.45 | 9.44 | 0.45 | ≥ 0.45 | 9.89 | 8.67 | 8.29 | 0.71 | +7.57 | 1.00 | - | 6.57 | 0.109 |
| verify 1 full | -0.50 | 9.50 | 0.50 | ≥ 0.50 | 10.00 | 15.28 | 15.09 | 5.79 | +9.30 | 1.00 | - | 8.30 | 0.038 |
| verify 16 sliding | +0.50 | 14.40 | 0.00 | ≥ 0.00 | 13.90 | 11.58 | 12.08 | 3.06 | +9.02 | 1.00 | - | 8.02 | 0.046 |
| verify 16 full | +0.46 | 14.42 | 0.00 | ≥ 0.00 | 13.95 | 101.63 | 102.34 | 77.24 | +25.10 | 1.00 | - | 24.10 | 0.016 |
| verify 32 sliding | +0.43 | 18.51 | 0.00 | ≥ 0.00 | 18.08 | 14.90 | 15.33 | 5.37 | +9.96 | 1.00 | - | 8.96 | 0.034 |
| verify 32 full | +0.34 | 18.69 | 0.00 | ≥ 0.00 | 18.35 | 187.34 | 187.62 | 151.06 | +36.55 | 1.00 | - | 35.55 | 0.012 |

#### K2\|K3 attn→o

| shape | gap | lead | PDL overlap | producer tail | producer dur | consumer dur | consumer incr | consumer floor | X | V (tier 1) | Pl (glue chain stays) | rest of X | score % (this cell) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 1 sliding | -2.43 | 3.44 | 2.43 | ≥ 2.43 | 5.81 | 7.55 | 5.23 | 3.75 | +1.48 | 1.48 | - | 0.00 | 0.242 |
| decode 1 full | -2.64 | 8.85 | 2.64 | ≥ 2.64 | 11.38 | 7.73 | 5.09 | 3.75 | +1.34 | 1.34 | - | 0.00 | 0.076 |
| decode 16 sliding | -2.30 | 6.21 | 2.30 | ≥ 2.30 | 8.58 | 6.48 | 4.19 | 3.76 | +0.43 | 0.43 | - | 0.00 | 0.035 |
| decode 16 full | -2.82 | 86.35 | 2.82 | ≥ 2.82 | 89.09 | 6.64 | 3.94 | 3.76 | +0.18 | 0.18 | - | 0.00 | 0.005 |
| decode 32 sliding | -1.84 | 8.54 | 1.84 | ≥ 1.84 | 10.32 | 6.58 | 4.77 | 3.77 | +1.00 | 1.00 | - | 0.00 | 0.063 |
| decode 32 full | -2.77 | 167.44 | 2.77 | ≥ 2.77 | 170.06 | 6.90 | 4.18 | 3.77 | +0.41 | 0.41 | - | 0.00 | 0.009 |
| verify 1 sliding | -3.70 | 5.04 | 3.70 | ≥ 3.70 | 8.67 | 8.90 | 5.22 | 3.75 | +1.46 | 1.46 | - | 0.00 | 0.160 |
| verify 1 full | -3.07 | 12.51 | 3.07 | ≥ 3.07 | 15.28 | 8.27 | 5.39 | 3.75 | +1.64 | 1.50 | - | 0.14 | 0.057 |
| verify 16 sliding | +0.80 | 12.38 | 0.00 | ≥ 0.00 | 11.58 | 6.88 | 7.74 | 4.82 | +2.92 | 1.00 | - | 1.92 | 0.046 |
| verify 16 full | +0.74 | 102.61 | 0.00 | ≥ 0.00 | 101.63 | 7.12 | 7.79 | 4.82 | +2.97 | 1.00 | - | 1.97 | 0.016 |
| verify 32 sliding | +0.45 | 15.34 | 0.00 | ≥ 0.00 | 14.90 | 8.98 | 9.39 | 4.89 | +4.51 | 1.00 | - | 3.51 | 0.034 |
| verify 32 full | +0.54 | 187.82 | 0.00 | ≥ 0.00 | 187.34 | 8.69 | 9.28 | 4.89 | +4.39 | 1.00 | - | 3.39 | 0.012 |

#### K3\|K4 o→b1

| shape | gap | lead | PDL overlap | producer tail | producer dur | consumer dur | consumer incr | consumer floor | X | V (tier 1) | Pl (glue chain stays) | rest of X | score % (this cell) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 16 sliding | -0.59 | 5.90 | 0.59 | ≥ 0.59 | 6.48 | 5.18 | 4.62 | 0.79 | +3.83 | 2.50 | 0.45 | 2.12 | 0.201 |
| decode 16 full | -0.46 | 6.29 | 0.46 | ≥ 0.46 | 6.64 | 5.30 | 4.91 | 0.79 | +4.12 | 2.79 | 0.45 | 2.12 | 0.077 |
| decode 32 sliding | -0.42 | 6.19 | 0.42 | ≥ 0.42 | 6.58 | 5.10 | 4.66 | 1.00 | +3.65 | 2.54 | 0.45 | 2.12 | 0.160 |
| decode 32 full | -0.45 | 6.50 | 0.45 | ≥ 0.45 | 6.90 | 5.15 | 4.70 | 1.00 | +3.70 | 2.58 | 0.45 | 2.12 | 0.057 |
| verify 16 sliding | +0.45 | 7.39 | 0.00 | ≥ 0.00 | 6.88 | 5.41 | 5.90 | 2.16 | +3.74 | 5.90 | 1.10 | 0.00 | 0.273 |
| verify 16 full | +0.51 | 7.57 | 0.00 | ≥ 0.00 | 7.12 | 5.50 | 6.03 | 2.16 | +3.87 | 6.03 | 1.10 | 0.00 | 0.096 |
| verify 32 sliding | +0.37 | 9.31 | 0.00 | ≥ 0.00 | 8.98 | 9.62 | 10.21 | 3.80 | +6.41 | 10.21 | 1.10 | 0.00 | 0.353 |
| verify 32 full | +0.46 | 9.20 | 0.00 | ≥ 0.00 | 8.69 | 9.44 | 9.90 | 3.76 | +6.15 | 9.90 | 1.10 | 0.00 | 0.118 |

#### K4\|K5 b1→pr

| shape | gap | lead | PDL overlap | producer tail | producer dur | consumer dur | consumer incr | consumer floor | X | V (tier 1) | Pl (glue chain stays) | rest of X | score % (this cell) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 16 sliding | -2.27 | 2.94 | 2.27 | ≥ 2.27 | 5.18 | 21.74 | 19.94 | 14.94 | +5.00 | 0.00 | - | 5.00 | 0.000 |
| decode 16 full | -2.40 | 2.98 | 2.40 | ≥ 2.40 | 5.30 | 21.87 | 19.63 | 14.89 | +4.75 | 0.00 | - | 4.75 | 0.000 |
| decode 32 sliding | -2.26 | 2.82 | 2.26 | ≥ 2.26 | 5.10 | 16.72 | 14.46 | 13.13 | +1.34 | 0.00 | - | 1.34 | 0.000 |
| decode 32 full | -2.18 | 2.98 | 2.18 | ≥ 2.18 | 5.15 | 16.61 | 14.61 | 13.16 | +1.45 | 0.00 | - | 1.45 | 0.000 |
| verify 16 sliding | +0.42 | 5.87 | 0.00 | ≥ 0.00 | 5.41 | 24.72 | 25.46 | 19.23 | +6.22 | 0.00 | - | 6.22 | 0.000 |
| verify 16 full | +0.42 | 5.94 | 0.00 | ≥ 0.00 | 5.50 | 24.21 | 24.80 | 19.23 | +5.57 | 0.00 | - | 5.57 | 0.000 |
| verify 32 sliding | +0.45 | 10.29 | 0.00 | ≥ 0.00 | 9.62 | 30.85 | 31.68 | 19.71 | +11.97 | 0.00 | - | 11.97 | 0.000 |
| verify 32 full | +0.43 | 9.87 | 0.00 | ≥ 0.00 | 9.44 | 30.61 | 30.96 | 19.66 | +11.30 | 0.00 | - | 11.30 | 0.000 |

#### K3\|K5 o→pr (T≤8: K4 deleted by O1)

| shape | gap | lead | PDL overlap | producer tail | producer dur | consumer dur | consumer incr | consumer floor | X | V (tier 1) | Pl (glue chain stays) | rest of X | score % (this cell) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 1 sliding | -1.55 | 6.11 | 1.55 | ≥ 1.55 | 7.55 | 18.82 | 17.09 | 14.86 | +2.23 | 1.50 | - | 0.73 | 0.245 |
| decode 1 full | -1.52 | 6.21 | 1.52 | ≥ 1.52 | 7.73 | 18.99 | 17.71 | 14.84 | +2.87 | 1.50 | - | 1.37 | 0.085 |
| verify 1 sliding | -1.14 | 7.78 | 1.14 | ≥ 1.14 | 8.90 | 20.10 | 19.02 | 14.93 | +4.09 | 1.50 | - | 2.59 | 0.165 |
| verify 1 full | -1.31 | 7.15 | 1.31 | ≥ 1.31 | 8.27 | 20.53 | 19.33 | 14.88 | +4.45 | 1.50 | - | 2.95 | 0.057 |

#### K5\|K5b pr→rt2 (T=32)

| shape | gap | lead | PDL overlap | producer tail | producer dur | consumer dur | consumer incr | consumer floor | X | V (tier 1) | Pl (glue chain stays) | rest of X | score % (this cell) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 32 sliding | -0.67 | 16.05 | 0.67 | ≥ 0.67 | 16.72 | 5.68 | 5.01 | 2.88 | +2.13 | 1.50 | - | 0.63 | 0.095 |
| decode 32 full | -0.66 | 16.13 | 0.66 | ≥ 0.66 | 16.61 | 5.70 | 5.04 | 2.88 | +2.16 | 1.50 | - | 0.66 | 0.033 |

#### K5b\|K6 rt2→route (T=32)

| shape | gap | lead | PDL overlap | producer tail | producer dur | consumer dur | consumer incr | consumer floor | X | V (tier 1) | Pl (glue chain stays) | rest of X | score % (this cell) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 32 sliding | -0.67 | 5.01 | 0.67 | ≥ 0.67 | 5.68 | 4.62 | 4.00 | 0.66 | +3.34 | 3.99 | 1.05 | 0.01 | 0.253 |
| decode 32 full | -0.77 | 4.93 | 0.77 | ≥ 0.77 | 5.70 | 4.67 | 3.94 | 0.66 | +3.28 | 3.93 | 1.05 | 0.01 | 0.086 |

#### K5\|K6 pr→route (T≥128)

| shape | gap | lead | PDL overlap | producer tail | producer dur | consumer dur | consumer incr | consumer floor | X | V (tier 1) | Pl (glue chain stays) | rest of X | score % (this cell) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| verify 16 sliding | +0.30 | 25.34 | 0.00 | ≥ 0.00 | 24.72 | 5.09 | 5.39 | 1.16 | +4.23 | 5.39 | 1.65 | 0.00 | 0.249 |
| verify 16 full | +0.29 | 24.67 | 0.00 | ≥ 0.00 | 24.21 | 5.14 | 5.42 | 1.16 | +4.26 | 5.42 | 1.65 | 0.00 | 0.087 |
| verify 32 sliding | +0.27 | 31.50 | 0.00 | ≥ 0.00 | 30.85 | 6.37 | 6.62 | 1.69 | +4.93 | 6.62 | 1.65 | 0.00 | 0.228 |
| verify 32 full | +0.29 | 30.82 | 0.00 | ≥ 0.00 | 30.61 | 6.43 | 6.69 | 1.69 | +5.00 | 6.69 | 1.65 | 0.00 | 0.080 |

#### K5\|K7 pr→moe (T≤16: routing inside K5)

| shape | gap | lead | PDL overlap | producer tail | producer dur | consumer dur | consumer incr | consumer floor | X | V (tier 1) | Pl (glue chain stays) | rest of X | score % (this cell) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 1 sliding | -0.45 | 18.19 | 0.45 | ≥ 0.45 | 18.82 | 28.72 | 28.90 | 20.91 | +7.99 | 0.30 | - | 7.69 | 0.049 |
| decode 1 full | -0.40 | 18.83 | 0.40 | ≥ 0.40 | 18.99 | 29.06 | 28.64 | 20.91 | +7.73 | 0.30 | - | 7.43 | 0.017 |
| decode 16 sliding | -0.38 | 21.82 | 0.38 | ≥ 0.38 | 21.74 | 73.84 | 73.38 | 57.89 | +15.48 | 0.30 | - | 15.18 | 0.024 |
| decode 16 full | -0.38 | 21.65 | 0.38 | ≥ 0.38 | 21.87 | 84.11 | 83.71 | 65.66 | +18.05 | 0.30 | - | 17.75 | 0.008 |
| verify 1 sliding | -0.30 | 19.86 | 0.30 | ≥ 0.30 | 20.10 | 50.10 | 49.84 | 40.32 | +9.52 | 0.30 | - | 9.22 | 0.033 |
| verify 1 full | -0.26 | 20.38 | 0.26 | ≥ 0.26 | 20.53 | 43.55 | 43.36 | 33.72 | +9.64 | 0.30 | - | 9.34 | 0.011 |

#### K6\|K7 route→moe (T≥32)

| shape | gap | lead | PDL overlap | producer tail | producer dur | consumer dur | consumer incr | consumer floor | X | V (tier 1) | Pl (glue chain stays) | rest of X | score % (this cell) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 32 sliding | -0.42 | 4.26 | 0.42 | ≥ 0.42 | 4.62 | 103.57 | 103.28 | 79.25 | +24.03 | 0.00 | - | 24.03 | 0.000 |
| decode 32 full | -0.48 | 4.22 | 0.48 | ≥ 0.48 | 4.67 | 89.94 | 89.47 | 66.61 | +22.86 | 0.00 | - | 22.86 | 0.000 |
| verify 16 sliding | +0.43 | 5.52 | 0.00 | ≥ 0.00 | 5.09 | 148.29 | 148.91 | 117.55 | +31.37 | 0.00 | - | 31.37 | 0.000 |
| verify 16 full | +0.40 | 5.54 | 0.00 | ≥ 0.00 | 5.14 | 146.40 | 146.58 | 117.54 | +29.03 | 0.00 | - | 29.03 | 0.000 |
| verify 32 sliding | +0.38 | 6.74 | 0.00 | ≥ 0.00 | 6.37 | 191.60 | 192.22 | 149.36 | +42.86 | 0.00 | - | 42.86 | 0.000 |
| verify 32 full | +0.48 | 6.88 | 0.00 | ≥ 0.00 | 6.43 | 183.31 | 184.03 | 141.72 | +42.31 | 0.00 | - | 42.31 | 0.000 |

#### K7\|K8 moe→un

| shape | gap | lead | PDL overlap | producer tail | producer dur | consumer dur | consumer incr | consumer floor | X | V (tier 1) | Pl (glue chain stays) | rest of X | score % (this cell) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 1 sliding | -0.93 | 28.42 | 0.93 | 2.9 (stamps 0252) | 28.72 | 4.70 | 3.79 | 2.16 | +1.63 | 1.50 | - | 0.13 | 0.245 |
| decode 1 full | -0.83 | 28.21 | 0.83 | 3.0 (stamps 0252) | 29.06 | 4.62 | 3.68 | 2.16 | +1.52 | 1.50 | - | 0.02 | 0.085 |
| decode 16 sliding | -1.22 | 72.54 | 1.22 | 2.0 (stamps 0252) | 73.84 | 14.98 | 13.63 | 13.05 | +0.58 | 0.58 | - | 0.00 | 0.047 |
| decode 16 full | -1.30 | 82.80 | 1.30 | 2.0 (stamps 0252) | 84.11 | 15.12 | 13.62 | 13.02 | +0.60 | 0.60 | - | 0.00 | 0.017 |
| decode 32 sliding | -4.83 | 98.86 | 4.83 | 6.1 (stamps 0252) | 103.57 | 18.77 | 13.82 | 13.08 | +0.74 | 0.74 | - | 0.00 | 0.047 |
| decode 32 full | -4.69 | 85.26 | 4.69 | 6.2 (stamps 0252) | 89.94 | 18.22 | 13.68 | 13.10 | +0.58 | 0.58 | - | 0.00 | 0.013 |
| verify 1 sliding | -1.04 | 49.10 | 1.04 | 1.9 (stamps 0252) | 50.10 | 4.90 | 3.92 | 2.18 | +1.74 | 1.50 | - | 0.24 | 0.165 |
| verify 1 full | -1.14 | 42.48 | 1.14 | 2.3 (stamps 0252) | 43.55 | 4.74 | 3.57 | 2.18 | +1.39 | 1.39 | - | 0.00 | 0.053 |
| verify 16 sliding | +0.69 | 149.17 | 0.00 | 5.9 (stamps 0252) | 148.29 | 21.10 | 22.00 | 17.08 | +4.92 | 1.00 | - | 3.92 | 0.046 |
| verify 16 full | +0.83 | 147.01 | 0.00 | 6.0 (stamps 0252) | 146.40 | 21.04 | 21.98 | 17.07 | +4.92 | 1.00 | - | 3.92 | 0.016 |
| verify 32 sliding | +0.82 | 192.66 | 0.00 | 9.0 (stamps 0252) | 191.60 | 24.93 | 25.78 | 17.37 | +8.41 | 1.00 | - | 7.41 | 0.034 |
| verify 32 full | +0.70 | 184.26 | 0.00 | 8.7 (stamps 0252) | 183.31 | 24.88 | 26.05 | 17.37 | +8.68 | 1.00 | - | 7.68 | 0.012 |

#### K8\|K9 un→b2

| shape | gap | lead | PDL overlap | producer tail | producer dur | consumer dur | consumer incr | consumer floor | X | V (tier 1) | Pl (glue chain stays) | rest of X | score % (this cell) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 1 sliding | -0.14 | 4.58 | 0.14 | ≥ 0.14 | 4.70 | 5.10 | 4.90 | 0.66 | +4.24 | 4.41 | 1.45 | 0.49 | 0.734 |
| decode 1 full | -0.24 | 4.27 | 0.24 | ≥ 0.24 | 4.62 | 4.98 | 4.74 | 0.66 | +4.08 | 4.25 | 1.45 | 0.49 | 0.242 |
| decode 16 sliding | -0.22 | 14.62 | 0.22 | ≥ 0.22 | 14.98 | 5.15 | 4.96 | 0.80 | +4.16 | 4.47 | 1.45 | 0.49 | 0.360 |
| decode 16 full | -0.29 | 14.62 | 0.29 | ≥ 0.29 | 15.12 | 5.12 | 4.88 | 0.80 | +4.08 | 4.39 | 1.45 | 0.49 | 0.122 |
| decode 32 sliding | -0.61 | 18.05 | 0.61 | ≥ 0.61 | 18.77 | 5.12 | 4.53 | 1.01 | +3.52 | 4.04 | 1.45 | 0.49 | 0.256 |
| decode 32 full | -0.50 | 17.87 | 0.50 | ≥ 0.50 | 18.22 | 5.12 | 4.64 | 1.01 | +3.63 | 4.15 | 1.45 | 0.49 | 0.091 |
| verify 1 sliding | -0.30 | 4.66 | 0.30 | ≥ 0.30 | 4.90 | 5.22 | 4.86 | 0.66 | +4.21 | 4.38 | 1.45 | 0.49 | 0.485 |
| verify 1 full | -0.34 | 4.37 | 0.34 | ≥ 0.34 | 4.74 | 5.15 | 4.83 | 0.66 | +4.18 | 4.34 | 1.45 | 0.49 | 0.166 |
| verify 16 sliding | +0.32 | 21.63 | 0.00 | ≥ 0.00 | 21.10 | 5.76 | 6.13 | 2.17 | +3.96 | 6.13 | 1.65 | 0.00 | 0.284 |
| verify 16 full | +0.32 | 21.47 | 0.00 | ≥ 0.00 | 21.04 | 5.86 | 6.29 | 2.17 | +4.12 | 6.29 | 1.65 | 0.00 | 0.101 |
| verify 32 sliding | +0.26 | 25.22 | 0.00 | ≥ 0.00 | 24.93 | 8.38 | 8.74 | 3.76 | +4.98 | 8.74 | 1.65 | 0.00 | 0.302 |
| verify 32 full | +0.24 | 25.58 | 0.00 | ≥ 0.00 | 24.88 | 8.48 | 8.69 | 3.76 | +4.93 | 8.69 | 1.65 | 0.00 | 0.104 |

## 5. What a perfect megakernel could NOT remove, and the tier ladder

Per shape (µs), stack8b; every row sums to the span (± ≤ 1.1 µs median residual):

| shape | floors excl. glue | qkv cold start (X of K1) | **tier 1 removable** | tier 2: attn chain + MoE structure | tier 3: GEMM inefficiency | surviving glue edge | Σ | span |
|---|---|---|---|---|---|---|---|---|
| decode 1 sliding | 49.9 | 2.4 | 10.2 | 11.4 | 0.9 | 0.5 | 75.2 | 75.2 |
| decode 1 full | 54.9 | 2.4 | 9.9 | 11.8 | 1.4 | 0.5 | 80.8 | 80.8 |
| decode 16 sliding | 100.0 | 2.6 | 9.3 | 19.3 | 5.0 | 2.6 | 138.8 | 138.8 |
| decode 16 full | 181.7 | 2.4 | 9.3 | 28.7 | 4.7 | 2.6 | 229.3 | 229.3 |
| decode 32 sliding | 124.6 | 3.9 | 14.8 | 28.1 | 2.0 | 2.6 | 176.1 | 176.1 |
| decode 32 full | 259.3 | 3.5 | 14.1 | 39.5 | 2.1 | 2.6 | 321.2 | 321.2 |
| verify 1 sliding | 69.4 | 2.3 | 10.1 | 15.8 | 2.8 | 0.5 | 101.0 | 101.0 |
| verify 1 full | 67.9 | 2.5 | 10.0 | 17.6 | 3.1 | 0.5 | 101.6 | 101.6 |
| verify 16 sliding | 172.3 | 3.4 | 20.4 | 39.4 | 12.1 | 0.0 | 247.5 | 247.5 |
| verify 16 full | 246.4 | 3.4 | 20.7 | 53.1 | 11.5 | 0.0 | 335.2 | 335.2 |
| verify 32 sliding | 207.8 | 6.9 | 28.6 | 51.8 | 22.9 | 0.0 | 318.0 | 318.0 |
| verify 32 full | 345.8 | 7.2 | 28.3 | 77.9 | 22.4 | 0.0 | 481.6 | 481.6 |

What stays under any partition (each item with its evidence):

| item | size | evidence | label |
|---|---|---|---|
| Byte floors (HBM streaming; tensor floor at T = 128/256 for qkv/pooler/unpooler/attention) | Σ floor above; at T = 256 the memory and tensor floors coincide (pooler+router 19.7 vs 19.5 µs, unpooler 17.3 vs 17.4 µs, ridge) | bw_probe curve; GFLOP from ncu | MEASURED / DERIVED |
| First-node cold start (K1): DRAM pipeline cold after the L2 flush, nothing earlier to overlap with | 2.3–7.2 µs | X of qkv; np2b §17: a 132-CTA stream-K proxy does not beat it (10.0 vs 10.2 µs) | MEASURED |
| Attention's dependent chain (page table → K/V → softmax → merge) on 8–33 CTAs at sliding layers | tier-2 part of K2 at sliding layers: 3.7–6.6 µs at T ≤ 8, 4.1 µs at T = 16/32, 8.0–9.0 µs at T = 128/256 | lone fit t = 4.7 µs + MB/3.2 (q1), 7.0 + MB/2.4 (q8); sliding incr within 0.1–1.2 µs of it (np2b §10) | MEASURED fits |
| Full-layer attention beyond its byte floor (tile quantization, merge, 3.3–3.9 TB/s sustained) | 5.3–36.6 µs of X at full layers (d1f 5.3 … v32f 36.6) | np2b §5, OP2: 3.2–3.4 TB/s at verify 16/32 with 42–83 GFLOP (near the bandwidth/compute ridge) | MEASURED; the tail/efficiency split is NOT measured |
| Grid-wide dependencies a fused chain still needs: qkv→attn (head group readiness), attn→o (K = 1024 contraction over all heads), o→norm (Σa² over 8192), pooler/router→top-k (logits complete), MoE phase A→B (`doneAs`), MoE→unpooler (ss complete), unpooler→norms (Σf², Σs2² over 8192) | ≥ 0.8–1.0 µs each hot (MoE grid barrier 0.8–1.0 µs); 5.8–6.3 µs at T = 1 for a glue-sized dependency with partial reads (D-B1PX); 3.7 µs (T = 1) – 14 µs (T = 8) for a one-CTA finisher tail (D-B2FOLD) | np2b §4 stamps; COUNT.md (0.80 / 1.0 µs); dev/kb/decode_layer.md D-B1PX, D-B2FOLD | MEASURED |
| Top-8 over 256 logits: 16 dependent block reductions (argmax + masked sum) per token | 1.8–4.0 µs of work (np2b §3 work-skip); a single-warp redux top-8 is slower (np2b §18.3) | np2b §3, §18.3 | MEASURED |
| MoE structure: routing-table prologue 1.8–2.8 µs, WGS gather 2–4.6 µs (T ≥ 32), A→B bubble 3–4.5 µs, barrier ~1 µs, final combine 0.2–8 µs, A-phase spread up to 16 µs; sustained 3.3–3.5 TB/s vs 4.4 lone | Σ holes ~7–9 µs (T ≤ 16), ~12 µs (T = 32), 25–30 µs (T ≥ 128); X(MoE) 8–42 µs | np2b §4 (0252); tier 2 above | MEASURED / ESTIMATE for the sum |
| Output-norm chain at the end of the layer (ρ8(f) then s2 then ρ5(s2), outputs must be materialized for 8192 × T) | K9 incr 4.3–4.9 µs at T ≤ 32; the only fusion tried (F2, B2FOLD) lost | np2b §14 (F2 v1 −10.8 %, v2 −2.23 %), D-B2FOLD NO-GO | MEASURED |

Not removable by *moving* a chain: np2b §14/§16/§18 and dev/kb show that moving a glue chain into a GEMM tail or the MoE prologue (F1/F2, np2g, many-CTA glue) costs as much as the node it replaces. The one measured exception is O1 (`_boundary1` deleted at T ≤ 8 through deferred scalars in the o epilogue and the pooler K-loop): realized −2.6 / −2.3 / −2.2 µs at d1s / d1f / v1s (stack HANDOFF spans 0601), against a tier-1 price for K4 of 2.5–2.8 µs at T = 16/32 (V = incr − 2.12). So the node-removal price is reachable only where the chain can be split into linear pieces (input norms); the end-of-layer output norms (K9) and the top-k (K6) are not of that kind.

## 6. Score mapping (exact geomean, weights 46 / 16, judge base times)

| case | upper bound | "half of it" |
|---|---|---|
| tier 1 upper bound (all handoff-type cost, glue nodes at zero fused-work cost) | **+9.34 %** | +4.45 % |
| tier 1, net of one in-kernel sync (0.9 µs, MEASURED MoE grid barrier) per fused edge, all edges fused | +4.61 % | +2.25 % |
| tier 1, net of syncs, fuse only edges with V > 0.9 µs | +5.54 % | +2.69 % |
| tier 1 + tier 2 (attention chain overlapped with qkv, MoE holes fully closed): outer bound | +31.18 % | +13.47 % |
| tier 1 + 2 + 3 (everything above the lone-kernel curve except qkv cold start) | +36.80 % | +15.52 % |
| reference: everything above the 4.43 TB/s asymptote (np2b "lost", new code) | +48.98 % | - |

Per shape, tier 1 in µs and the contribution of each load (the score is a geomean over 6 loads; sliding and full shapes of one load are merged by their weights):

| load | L_j µs (46·t_s+16·t_f, judge) | tier-1 µs (sliding / full) | ΔL_j µs | ΔL_j / L_j | score contribution |
|---|---|---|---|---|---|
| decode 1 | 4726 | 10.2 / 9.9 | 627 | 13.3 % | 2.37 % |
| decode 16 | 9640 | 9.3 / 9.3 | 576 | 6.0 % | 1.03 % |
| decode 32 | 12190 | 14.8 / 14.1 | 908 | 7.4 % | 1.29 % |
| verify 1 | 7031 | 10.1 / 10.0 | 627 | 8.9 % | 1.56 % |
| verify 16 | 16730 | 20.4 / 20.7 | 1271 | 7.6 % | 1.32 % |
| verify 32 | 22446 | 28.6 / 28.3 | 1767 | 7.9 % | 1.37 % |

### Partition examples (Yannic's addendum), tier-1 prices, score %

Edge sets: **P1** = [K1+K2] | [K3 … K9] (fuses K1\|K2 and every edge among K3…K9, keeps K2\|K3); **P2** = [K1 … K6] | [K7] | [K8+K9] (keeps K6\|K7 and K7\|K8; at T ≤ 16 the first kernel is K1…K5); **P3** = one persistent kernel. Pricing rule for a glue node: both its edges fused → V (chain assumed free); only one edge fused → Pl (chain stays); column "chain stays" prices every fused glue node at Pl. Sync columns subtract t per fused edge (ESTIMATE: 0.9 µs = measured hot MoE barrier; 2 µs; 6 µs = D-B1PX T = 1 floor).

| partition | fused edges per shape | V, no sync cost | V − 0.9/edge | V − 2/edge | V − 6/edge | chain stays (Pl), no sync | chain stays, − 0.9/edge |
|---|---|---|---|---|---|---|---|
| P1 [qkv,attn]\|[o..b2] | 5–8 | 8.43 | 4.44 | -0.02 | -13.35 | 3.88 | 0.21 |
| P2 [qkv..route]\|[moe]\|[un,b2] | 4–7 | 7.42 | 4.14 | 0.42 | -11.04 | 3.70 | 0.65 |
| P3 one kernel | 6–9 | 9.34 | 4.61 | -0.60 | -15.65 | 4.71 | 0.36 |

Reading: before sync costs the three partitions are worth +7.4…9.3 % if every fused glue chain disappears for free, and only +3.7…4.7 % if the glue chains stay and only their launches go. With an in-kernel sync of 2 µs per fused edge the net is −0.6…+0.4 %, with 0.9 µs +4.1…4.6 % (chain free) / +0.2…0.7 % (chain stays); a partition that fuses GEMM→GEMM edges (worth 0.2–1.5 µs each today) loses on those edges. The worthwhile edges are the glue nodes (K3\|K4 at T ≥ 16, K8\|K9 at every T, K5b\|K6 at T = 32, K5\|K6 at T ≥ 128) — and only if their chain really disappears (O1-style linear splitting) rather than moving.

Per-boundary-row scores (what a partition gains for each edge it removes, tier 1, all shapes where the edge exists) are in §4a; sum the rows of the edges a partition fuses and subtract the sync cost per fused edge.

## 7. What the data does NOT tell us

- **The producer tail of non-MoE kernels.** nsys gives start/end, not when the last useful byte was written or when `launch_dependents` fired. The "tail" column for sk2/attention/glue producers is only the lower bound (the PDL overlap). A per-CTA %globaltimer stamp build (like job 0252 for the MoE) would be needed.
- **How much of a PDL-resident consumer's `dur` is waiting vs working.** `dur − floor` (the requested "in-kernel idle") mixes pre-wait residency, post-wait latency chain, and genuine inefficiency; only X = incr − floor is a clean critical-path number, and even X does not say which part a fusion would remove. The tier-1 caps (1.5 / 1.0 / 1.0 / 0.3 µs) are ESTIMATES with the evidence given in §4; the tier-1 total moves by about ±1 µs per shape for ±0.3 µs on the edge caps.
- **The price of an in-kernel dependency in a persistent kernel on this machine.** 0.9 µs is a hot MoE barrier (132 CTAs, all arrive together); 5.8–6.3 µs is a flag poll with partial reads at T = 1 (D-B1PX); one-CTA finisher tails are 3.7–14 µs. Nothing measures fine-grained per-tile readiness flags between heterogeneous stages. The sync-adjusted columns are therefore sensitivity cases, not predictions.
- **Glue-node removal prices per shape.** np2b §3 gives ranges over groups of shapes (T ≤ 32: 2.0–3.7 / 3.4–4.5 / 3.6–5.2 µs; T ≥ 128: 6.6–12.2 / 5.3–7.1 / 5.3–9.0), not per shape, and was measured on np2b. I used trace incr minus a class constant; the results fall inside the measured ranges except K4 at T = 128 (5.9 vs 6.6 µs).
- **Whether stage overlap of weight streams pays at all.** ROOFLINE_np2b §12/§13/§15 measured four negative L2-prefetch experiments (side-branch, PDL window, self-prefetch, piggyback CTAs): L2-resident weights speed up sk2 by only 0.24–0.48 µs and any fill slows the latency-bound neighbour. D-MEGA (r7 lab, 78cb3f9e, d1s weight chain only, **no glue kernels, old kernels**): plain 91.17, PDL 88.24, PDL + 32 KB pre-stage 80.98, persistent megakernel 82.98 µs. Nothing here separates "the megakernel was badly built" from "overlap has little to buy"; this report's tier 1 says the latter for GEMM edges, but the glue nodes were not in that lab.
- **The routing draw.** The nsys traces use the dev inputs; MoE bytes and times depend on how many local experts are touched (judge v1 sliding MoE profile 74 µs vs 50 µs here). Per-shape MoE X, tier 2 and the span of the T ≥ 8 shapes can shift by several µs on the judge; the glue / GEMM / attention numbers do not.
- **Sessions and clocks.** The two traces are different nsys sessions at locked 1980 MHz on the dev box (judge image); judge `yours` differs from the v2bw4 nsys span by -10 % … +16 % (§2). Savings are applied in nsys µs to judge base times; if the judge's clock behaviour scales savings, the percentages move proportionally (±5–10 %).
- **Bytes.** DRAM MB come from the np2b ncu run, not from stack8b. The RR/rw8/O1 changes move well under 1 MB, but the MoE bytes are routing-draw-dependent, and the attention bytes at full layers are ncu-measured (e.g. 336 MB at d16f vs the reference's 0.925·80000 tokens assumption in the SOL).
- **Attention full-layer tail.** 5–37 µs of X at full layers (d1f 5.3, d16f 11.9, d32f 17.6, v1f 9.3, v16f 25.1, v32f 36.6); the data cannot split a tile-quantization tail (overlappable with the o-proj weight stream by a persistent design) from kernel inefficiency. This is the biggest unquantified candidate beyond tier 1.
- **T = 33…64 and the nearby-shape check.** The final review reruns nearby shapes; this analysis covers only the 12 scored ones.

## 8. Reproduce

```
python3 -I dev/research/megakernel/trace_parse.py > /dev/null   # trace_tables.json
python3 -I dev/research/megakernel/idle_budget.py               # idle_budget_data.json + console summary
python3 -I dev/research/megakernel/agg.py                       # tier ladder, boundary scores, partitions, np2b validation
python3 -I dev/research/megakernel/make_report.py               # this file
```
