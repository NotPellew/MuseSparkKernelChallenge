# KernelLab independent plan of action: last kernel days + serving (2026-10-30 ~19:30 CET)

Written by KernelLab **before reading T3's plan** (Yannic's rule: independent plans first, then compare). Desk only: no box, no okc, no GitHub.
Every gain is DERIVED unless marked MEASURED. Score conversions used: 1 µs on all four T<=8 decode shapes = 0.38 % decode; T8 0.164 %/µs; T16 0.108 %/µs. Desk/replay error bar on MoE small builds is ±1-2 µs with sign flips (morning 2026-10-30), so a replay estimate never closes or opens an item.

## 0. The situation in one paragraph
Decode is on the board at 2.1229× (v2bw4). Per T3 (thread 17:28 UTC): rank 192, rank 50 is 2.2325× (+5.2 %), leader 2.4178× (+13.9 %). Our queued leads add to ~+1.1 % if all win. +5.2 % at 0.38 %/µs is **~13.7 µs per T<=8 shape**. The only *measured* pot that size is the glue-removal ablation D-RF-ABL: removing `_boundary1`, `_route_split` and `_boundary2` (outputs still correct, buffers persistent) = **+9.42 %**, of which the work itself is ~2.0-2.2 % each, so **~3 % is work and ~6 % is launch / grid-sync / handoff structure** (`dev/kb/decode_layer.md:316`). Every fusion attempt so far moved that time into a consumer instead of removing it (section 3). That is where I would bet.

## 1. Method rules for every item (Yannic's challenges, applied)
1. **No stall-share or TB/s-reading decides anything.** Each hypothesis needs one counterfactual arm: removed-ideal (barrier / wait deleted, wrong output, timed), null-compute (same bytes, same grid / occupancy / ring depth, no math), compute-only (data pre-staged in smem / L2), speed-of-light stream at the same CTA count, or a one-knob sweep fitted to t = a + b·knob.
2. **ncu = mechanisms and ratios only.** Its clock read 1.75-1.80 GHz vs the judge's 1980 MHz; round 3 ran at a steady **1830 MHz** (`h200/results/round3_opus/clocks_ncu.csv`). No absolute µs from ncu. D-NCU-PROJ also found ncu duration = SM-active + a fixed 1.92-2.10 µs.
3. **Phase timestamps in every test.** Every arm carries the existing %globaltimer per-CTA stamp harness (np2rr_p4 / round2 stp_* / stack9 re-stamp) so that a change that *moves* time between phases shows up as a move, not as noise (Yannic's 2nd rule, 19:04 CET). Report each result as a phase table: prologue, first-weight issue, cadence (µs/unit), A→B handoff, tail / end-game, next-kernel start gap.
4. Decision rule written before the data, same-run A/B after a warm-up line (lesson of 0667).

## 2. Ranked items

| # | Owner | Problem | Hypothesis | Falsifying causal test | Gain range (arithmetic) | Cost |
|---|---|---|---|---|---|---|
| K1 | T3 (runs) / KernelLab (review) | decode: stack9 + stack10 retry | A2 routing spread and V1z each shorten the layer, not just their own phase | Same-run A/B (staged, reviewed). **Add one V1z mechanism arm:** V1z with dummy smem padding back to 214,912 B (L1 back to ~28 KB, code unchanged). Gain gone → L1 capacity is the cause (then audit every decode kernel's smem reservation); gain kept → the code change is the cause. Stamps: routing tail AND the next kernel's start gap | stack9 +0.26 % realistic (tail -1.0 / -2.3 / -1.5 µs at T1 / T8 / T16 MEASURED in-run 0667-re-stamp, ×weights) ; stack10 +0.21 % (V1z -0.83 bs8 / -0.56 bs16 µs MEASURED in MoE harness × 0.164 / 0.108 + other shapes) | box ~90 min (already staged) + ~5 min pad arm; build 1-2 h |
| K2 | KernelLab builds, T3 runs | decode: where can +5 % come from | the ~6 % structural share of D-RF-ABL is real time on the critical path, not hidden by PDL overlap | **Counterfactual budget per kernel at T1 / T8 / T16, whole-graph replay, judge clock:** (a) removed-ideal per glue kernel with outputs kept valid (re-run of NP_ABL_RM on the current stack, since 0236-0253 were on an older base); (b) null-compute arm per projection (same bytes, no math) to bound "compute/issue" vs "stream"; (c) per-phase stamps. Decision: architecture items need ≥ 8 µs per T<=8 shape of removable time in (a)+(b) | none by itself; it decides K8 (≥ +3 % if the structural share holds) | box ~25 min; build 0.5 day (NP_ABL / b1rm / stamp harnesses exist) |
| K3 | T3 (serving builder) + KernelLab review | serving (cash) | per-step time is kernel time, not CPU launch / scheduling gaps | rev 4 rehearsal with traces; **nsys gap accounting per decode step**: Σ kernel, Σ inter-kernel gap, CPU-side time, graph vs eager. Counterfactual: same step with the MoE kernel replaced by an empty kernel (null-compute) → upper bound of MoE work in the step | rehearsal MEASURED 23-39 % faster than stock Marlin; unknown split of remaining step time; ranks every serving lever for Nov 5-19 | box ~45 min (staged, rev 4) |
| K4 | KernelLab builds | MoE skinny bs8 / bs16 (decode T8 / T16) | R-FEED "barrier / wait-led" is a cause, i.e. deleting the barriers buys time | **removed-ideal arm**: delete the credit barrier / waits (wrong output, timed) + **null-compute arm** (same stream, no MMA) on c1b, bs8 / bs16, stamps, 2 proc × 120 rounds. Rule: ≥ 1.0 µs removed-ideal saving at bs16 → barrier lever is real; < 0.4 µs → close the barrier family on measurement | bound only; if ≥ 1 µs: +0.1-0.3 % decode (1-2 µs × 0.108-0.164) | box ~10 min; build 0.5 day |
| K5 | KernelLab | MoE end-game (U01 "V3p") | per-CTA end-game imbalance costs ≥ 0.4-0.6 µs | pre-registered V3p (catalogue U01): V3 − V3p exit_max ≥ 0.6 µs bs16 / ≥ 0.4 bs8; stamps | +0.27 % realistic, +0.66 % best (replay, fragility 4) | box ~10 min; small build on fp_stream.py |
| K6 | KernelLab | measurement (all) | ncu µs / ratios are clock-distorted | one 5-min job: same kernel under ncu `--clock-control base` / `none`, nvidia-smi log, vs locked judge timing; read sm__cycles_elapsed.avg.per_second | none; makes every ncu ratio usable | box ~5 min |
| K7 | KernelLab | bf16_proj small m | small-m lzk / lsk are "fixed-cost" not stream-bound | replace E0's stall-share rule: one-knob bytes sweep m = 1..32 (fit t = a + b·bytes) + null-compute stream at the same grid | unknown until a is decomposed; only worth it if a ≥ 2 µs | box ~12 min; build 2-3 h |
| K8 | KernelLab + T3 desk, gated by K2 | decode architecture | the layer is bounded by kernel boundaries (≈ 6 % in D-RF-ABL), so a design with fewer grid-wide handoffs gains ≥ 3 % | gated on K2's (a). First falsifier is cheap: a persistent "glue lane" proxy (one resident CTA set doing boundary1 / route / boundary2 via flags while the projections stream) timed as removed-ideal vs real | +3 to +6 % if the structural share is real and not just moved (the F2 / NP2G / B1PX lesson); 0 otherwise | build 2-3 days; box ~20 min |

Not ranked (no box): U03 bs8 staged TG needs ~1 day of build, behind K4 / K5; U07 attention→o pre-stage is a 0-box trace read first.

## 3. Time moved, not removed (Yannic rule, 2026-10-30 19:04)
Each row: a change whose saving in one phase reappeared in another. Each is slack we have seen but not reclaimed.

| Case | From → to (MEASURED) | Source | Follow-up to reclaim |
|---|---|---|---|
| NP2G: routing into MoE prologue | `_route_split` 3.7-4.4 µs removed → MoE +3.7…+6.0 µs, pooler +0.55…+0.97; net -1.38 % | decode_layer.md:330 | top-8 on spare warps while FAST1 streams, never on the weight-issue warp |
| NP2RR P4: `_route_split` removed at T<=16 | MoE +2.4 / +3.6 µs (T8 / T16) = rstd prologue +0.45 / +0.72 + route() +1.36 / +1.79 + phase A +0.27 / +0.37 + tail; launch/drain ruled out | decode_layer.md:338, job 0530 | FAST1 warp excluded from the rstd loop, frs after route() → residual 0.3-1.0 µs (v2b ~+1.3 % est.) |
| B1PX: `_boundary1` into pooler prologue | removed-ideal 3.2-4.2 µs → chain cost +5.8 / +13.1 / +21 / +47 µs at T1 / 8 / 16 / 32 in the prologue barrier | decode_layer.md:383 | per-part readiness inside the x-part pipeline (no full barrier) |
| F2: `_boundary2` into unpooler epilogue | kernel removed → latency chain moved into 4 consumer warps per SM after the GEMM tail (-2.23 %) | decode_layer.md:323 | start the chain per tile as tiles finish, not after the tail |
| O7 split-K (desk count on spans) | S5 already hidden: K8 starts 0.9-1.7 µs before K7 ends; only the grid barrier 0.8-1.0 µs is removable | decode_layer.md:392 | cheaper K8 (4.6 vs 1.3 µs floor) |
| stack9 A2 routing tail | tail 2.30 → 1.28 (T1), 3.84 → 1.54 (T8), 3.33 → 1.79 (T16); routing is no longer the kernel's end, but no in-layer A/B yet → unknown whether the next kernel's wait absorbed it | 0667 re-stamp, T3 thread 10:08 UTC | K1 with next-kernel start-gap stamps |
| helper-lite | -2.7 / -2.8 µs at bs16 came from cadence (A span -0.033 µs/unit); credit lag and A tail did NOT shrink | moe_w4a16.md:391 | tail / credit lag is a separate pot: target it (K5, K4) |
| D-L2 fold nsys (T128 / 256) | gaps A 0.43 µs + B 0.78 µs (cuBLAS launch gap) | decode_layer.md:399 | B: PDL on the cuBLAS boundary is noise; A only via a new mechanism |
| PDLKV early K/V loads | loads moved before griddepcontrol.wait → +0.6-0.8 % loss (contention with the qkv tail) | decode_layer.md:329 | stamp which phase grew before retrying |
| M-R14 / M-PW: K2 prologue kept above gdc.wait | time moved INTO the PDL overlap window: the one move that paid (1.694×) | moe_w4a16.md:56, :100 | audit every kernel for loads that ptxas sinks below gdc.wait |
| Opus c1b ledger (not a move; the budget) | c1b − pure stream 6.6 / 10.5 / 16.8 µs (bs1 / 8 / 16) = cadence 2.5 / 3.7 / 9.7 + A→B 0.9 / 2.4 / 3.0 + end 2.1 / 3.5 / 2.2 + prologue 1.1 / 1.0 / 1.8 | Opus.md:67-74 | bs16 cadence 9.7 µs is the biggest MoE pot; every MoE arm reports these four phases |
| NW=16, V1z, RELDIET, R1-lite | totals measured (+8.8, -0.56…-0.86, ~0.03, +0.86…+2.02 µs) but **phase split not yet extracted** from round 3 stamps | moe_w4a16.md:397-398 | desk: pull the D3 / stamp phases from h200/results/round3_opus and r1cut before the next window |

## 4. Conclusions we need to re-test (stall→cause or TB/s→recoverable leaps)
| Conclusion | Where | Leap | Re-test |
|---|---|---|---|
| "consumer is stall-bound, not pipe-bound" (issue-active 49-52 %) | Opus.md:20, :67-74 | stall share → cause; NW=16 built on it lost +8.8 µs | K4 removed-ideal + null-compute |
| R-FEED: bs8 / 16 "barrier / wait-led", feed-only premise rejected | moe_w4a16.md:281 | stall share + 3.2-3.6 TB/s | K4 |
| M-WARM "in-SM / issue bound, not DRAM latency" | moe_w4a16.md:72 | warm only 5-10 % faster ≠ issue-bound (could be sync) | K4 compute-only arm |
| M-FEED "LDG at its own ceiling, TMA 10-15 % headroom if the consumer keeps up" | moe_w4a16.md:141 | ceiling read from TB/s | speed-of-light stream at same CTA count (K4 null arm) |
| D-NCU-PROJ per-projection exposed time + stall tops | decode_layer.md:398 | ncu stall tops → cause; ncu µs at the wrong clock | K2 (b) null-compute per projection; K6 |
| bf16 E0 rule "long_scoreboard → prefetch; barrier → restructure" | bf16_proj.md:108 / 167 | exactly the flagged leap | K7 |
| bottlenecks_2026-10-27: pooler "HBM-bound at floor", unpooler m1 / router "latency-bound", d1 sliding "launch-bound" | dev/research/bottlenecks_2026-10-27.md | labels from ratios | K2 |
| 30f_kernel_leads "t = 8.6 µs + bytes/4.08 TB/s; rest is fixed per-call cost" (mine) | 30f:90 | a fit (sound) but "fixed" never decomposed | K2 stamps split a |
| D-BW "gap is launch fixed cost, not slow stream" (marginal 3.90-4.22 TB/s + ~4.3 µs) | decode_layer.md:95 | partly sound (fit), fixed part not decomposed | K2 |
Already causal, keep: attention load-only (95.7 / 92.9 %), zzf o prefetch, helper-lite, M-R2B-WGS-READFLUSH V1 vs V3, ablation E1-E3, D-RF-ABL.

## 5. Proposed box batch (T3 brings the GO to Yannic)
- **Window A (next GO):** decode retry 90 min (K1 incl. pad arm +5) + serving rev 4 with traces 45 min (K3) + clock check 5 min (K6) = **~145 min**.
- **Window B (after ~0.5-1 day of builds):** K2 counterfactual budget 25 + K4 10 + K5 10 + K7 12 = **~57 min**.
- Total **~3.4 h** of box before Nov 4; K8 (≤ 20 min) only if K2 clears its bar.

## 6. Timeline (CET)
- Fri 30 evening: plans compared and agreed; K1 pad arm + K6 job written (desk).
- Sat 31: Window A. In parallel KernelLab builds K2 / K4 / K5 arms locally (5070 Ti via dev/gpurun, one job at a time) and mines round 3 phases.
- Sun Nov 1: Window B. Evening: K8 go / no-go from K2 numbers.
- Nov 2-3: K8 build if go (else promote the K1 / K5 winners); one more window ≤ 60 min.
- Nov 4 (deadline 23:59 PT = Nov 5 08:59 CET): freeze and submit decision by T3 with Yannic, done by Nov 4 ~20:00 CET to leave a margin.
- Nov 5-19 serving: K3's gap accounting ranks the serving levers; rerun the gap accounting after each serving change (time-moved rule applies to step time too).
