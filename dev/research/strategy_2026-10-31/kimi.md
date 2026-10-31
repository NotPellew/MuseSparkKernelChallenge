# Kimi blind strategy: decode top-50 push by Nov 4

## 0. Decision

- **M:** The board is 2.1229x; rank 50 is 2.246x, rank 25 is 2.3009x, rank 100 is 2.2198x (`BRIEF.md:8-16`). The exact top-50 gap is `100 * (2.246 / 2.1229 - 1) = 5.7987%`.
- **M:** No single lever below has a defensible +5.8% expected gain. The largest causal *ceiling*, WGS MoE at +6.04%, assumes recovering all structure/math/final time in a standalone probe and is not an in-layer forecast.
- **C:** Best expected rank is **around 50** (plausible 50-100): bank stack10, then land WGS-MoE plus one of skinny-MoE/attention. Landing all three is the rank-25-50 stretch case, not the forecast.
- **Priority:** (1) WGS MoE engine, (2) skinny-MoE consumer redesign, (3) attention load/merge redesign. Glue is a gated fourth bet, not a reason to delay the first three.

## 1. Evidence, definitions, and score math

- **M:** Board gaps use v2bw4's judge profile `J = problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.72eeacf87bc548ee.json`. Structural evidence uses stack10's FT-1 and Window-B tables; stack10 is not the board.
- **M:** `R_l = 46*baseline_sliding + 16*baseline_full`, `L_l = 46*our_sliding + 16*our_full`, and `S = (prod_l R_l/L_l)^(1/6)` (`problems/decode_layer/TASK.md:37-54`).
- **M:** At the board operating point, the first-order value of removing `d` us from one shape is `100 * d * w / (6*L_l)`. The exact one-shape value is `100 * ((L_l/(L_l-d))^(1/6) - 1)`. Tables use the first-order form; final scenarios recompute multiplicatively.
- **M:** Example decode-1: `L = 46*73.146866 + 16*81.209062 = 4664.101 us`; sliding factor `100*46/(6*4664.101) = 0.16438 %/us`, full factor `100*16/(6*4664.101) = 0.05717 %/us`. One microsecond off every one of the 12 shapes sums to **0.66645%**. Sub-agent A's 0.686% is at stack10's operating point, not this one (`ideas2_3_T3_subA_opus_2026-10-31.md:274-277`).
- **M:** Leader-implied shape time is `baseline_ns / leader_speedup`; 2.246 is the rank-50 cutoff and 2.4178 is rank 1. These are uniform-speedup implications, **not measured leader kernels** (same caveat in `GROKBOT_answer_2026-10-29q_leader_gap.md:15-16,100`).
- **M:** `actual floor` uses the FT-1 routing draw. Achievable floor below is aggregate-byte, not a promise: `A = (floor_actual_us*4.8) / bw_curve(floor_actual_us*4.8)`, log-interpolating the measured stream curve (`tt_stream.json:3-105`). For the five Window-B shapes this reproduces `decode_stack10_shape_totals.csv:2-6`. The routing is one judge-case input, so held-out routing can move the floor.
- **M:** FT-1 ran at a steady 1830 MHz; absolute lab microseconds are not asserted to be judge-clock microseconds (`dev/kb/infra.md:402-405`). The board table itself uses judge medians.

## 2. The gap, per shape and load

**All numbers in the next two tables are M**, arithmetic from the cited rows. `gap = ours - implied`, so negative means already faster than that uniform implication. `score gap` is the linearized conversion above, not an exact rank prediction. `J:92` etc. identifies the benchmark JSON row; `F:27` etc. is `h200/results/ft1/decode/ft1_decode.csv`.

| shape | ours us | achievable floor us | excess us | top-50 implied us | gap us | rank-1 implied us | gap us | %/us | score gap % | source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| d1s | 73.15 | 45.59 | 27.55 | 76.46 | -3.31 | 71.03 | +2.12 | 0.16438 | -0.54 | J:92, F:27 |
| d1f | 81.21 | 56.42 | 24.79 | 81.53 | -0.32 | 75.74 | +5.47 | 0.05717 | -0.02 | J:395, F:75 |
| d16s | 135.54 | 110.82 | 24.72 | 118.23 | +17.31 | 109.83 | +25.71 | 0.07932 | +1.37 | J:658, F:123 |
| d16f | 214.39 | 158.39 | 56.00 | 194.78 | +19.61 | 180.94 | +33.45 | 0.02759 | +0.54 | J:801, F:173 |
| d32s | 160.39 | 112.88 | 47.51 | 117.45 | +42.94 | 109.10 | +51.28 | 0.06266 | +2.69 | J:944, F:228 |
| d32f | 303.58 | 244.79 | 58.79 | 282.86 | +20.72 | 262.77 | +40.82 | 0.02180 | +0.45 | J:1087, F:288 |
| v1s | 110.92 | 77.26 | 33.66 | 115.88 | -4.96 | 107.65 | +3.28 | 0.10949 | -0.54 | J:1230, F:343 |
| v1f | 118.74 | 94.24 | 24.50 | 122.04 | -3.30 | 113.37 | +5.37 | 0.03808 | -0.13 | J:1373, F:391 |
| v16s | 251.02 | 164.40 | 86.62 | 234.16 | +16.86 | 217.52 | +33.50 | 0.04534 | +0.76 | J:1517, F:446 |
| v16f | 335.08 | 217.22 | 117.86 | 311.02 | +24.06 | 288.92 | +46.16 | 0.01577 | +0.38 | J:1661, F:510 |
| v32s | 328.30 | 193.99 | 134.31 | 327.69 | +0.61 | 304.41 | +23.89 | 0.03327 | +0.02 | J:1805, F:574 |
| v32f | 496.22 | 326.06 | 170.16 | 485.23 | +11.00 | 450.75 | +45.47 | 0.01157 | +0.13 | J:1949, F:638 |

| load | our weighted L us | current load speedup | top-50 weighted us | weighted gap us | both-shape %/us | linearized score gap % |
|---|---:|---:|---:|---:|---:|---:|
| decode 1 | 4664.10 | 2.3219x | 4821.64 | -157.54 | 0.22155 | -0.56 |
| decode 16 | 9665.20 | 1.9881x | 8555.18 | +1110.02 | 0.10691 | +1.91 |
| decode 32 | 12235.06 | 1.8226x | 9928.51 | +2306.56 | 0.08446 | +3.14 |
| verify 1 | 7002.27 | 2.3361x | 7283.19 | -280.92 | 0.14757 | -0.67 |
| verify 16 | 16908.15 | 2.0918x | 15747.68 | +1160.47 | 0.06111 | +1.14 |
| verify 32 | 23041.35 | 2.2261x | 22837.57 | +203.78 | 0.04485 | +0.15 |

- **M:** Decode 32 is the largest top-50 deficit, then decode 16 and verify 16. Do not slow the strong decode-1/verify-1 loads merely to match a uniform per-shape model.
- **M:** The linearized shape gaps sum to 5.1158%, not 5.7987%. That is expected: the changes are finite and the leader's true shape distribution is unknown. Exact evaluation of replacing every shape by its top-50-implied time gives every load 2.246x and the global 5.7987% above.
- **M:** Component-scale context agrees with this ranking: replacing our components with the leader's standalone components assigned about 60% of the gap to MoE, 18% attention, 20% BF16 (`GROKBOT_answer_2026-10-29q_leader_gap.md:4-7,43-50`).

## 3. Structural levers

All claimed score gains are **C**, conditional on the falsifier. Effort is engineer-days **C**; all timings cited as evidence are **M** at the named rows. Claimed score conversions use the board both-shape factors: T1 0.22155, T8 0.14757, T16 0.10691, T32 0.08446, T128 0.06111, T256 0.04485 %/us.

| # | lever | measured pot / causal ceiling | claimed decode gain | effort / risk |
|---|---|---|---|---|
| 1 | WGS MoE: shared-stage consumer + feed + final | `25.3*0.08446 + 27.8*0.06111 + 49.2*0.04485 = 6.042%` upper bound | +1.8-3.0% (recover 30-50%) | 2-3 d, high |
| 2 | Skinny MoE: K1-class consumer-path redesign | `5.98*0.22155 + 8.26*0.14757 + 9.39*0.10691 = 3.548%` upper bound | +1.5-2.0% (recover 42-56%) | 2-3 d, high |
| 3 | Attention: new paged load scheduler + merge | full-to-4.053 model 2.518% + sliding model 0.850% = 3.367% model ceiling | +1.5-2.0% | 2-4 d, very high |
| 4 | Glue: per-tile readiness + multi-CTA finish | Window-B nominal score pot 2.9855%; all-12 FT-1 nominal pot 5.3534% | +1.5-2.0%, only after a hard handoff gate | 2-3 d, very high |

### 1. WGS MoE engine (T32/T128/T256)

- **Physics / measured us:** read-only-flush V1-V3 is 25.3 / 27.8 / 49.2 us at bs32/128/256; pure streams reach 4.28-4.34 TB/s. Exposed math is 9.9 / 10.4 / 14.3-16.4 us, final 4.1 / 4.0 / 7.5-9.6 us, structure 11.4 / 13.1 / 23.4-24.8 us (`dev/kb/moe_w4a16.md:392`). These components overlap; do not add them.
- **In-layer confirmation:** actual-routing nominal excess is 31.674 / 29.146 us at d32s/d32f, 37.832 / 36.444 at v16s/v16f, 69.007 / 66.064 at v32s/v32f (`ft1_decode.csv:255,315,476,540,604,668`).
- **Earlier failures:** r21-FSK's loads-only win was returned by split-K consumer and combine costs; re-read reorder lost even when DRAM fell; single-owner B lost; C2 spilled; FFPI was noise (`moe_w4a16.md:198,360,378-382`).
- **Different now:** the read-only-flush causal split exists, current in-layer routing/floors confirm the pot, and SASS counts 15.4 vector ops/NVFP4 word. The untested A2 is two warpgroups sharing one weight stage to cut dequant/re-reads, paired with a no-split-K TMA feed and a fused final—not another reorder (`moe_w4a16.md:403`).
- **Cheapest falsifier:** box 25 min, current stack10, read-only flush V1/V2/V2f/V3 + stamps at d32s/v16s/v32s. Build A2 only if V1-V3 >=15 us at two token counts and exposed math >=8 us at T>=128. If bytes-only is within 1 us of full, stop the compute redesign and test byte reduction instead.
- **Legality:** identical NVFP4 codes/scales and BF16 activations; lossless prepare repack only; same routes and every expert; graph-safe, shape-only dispatch (`TASK.md:100-105`).

### 2. Skinny-MoE consumer path (T1/T8/T16)

- **Physics / measured us:** structure V2f-V3 is 5.98 / 8.26 / 9.39 us at bs1/8/16; consumer wait-on-weights is only 6.5/7.6/7.7%, so this is an SM consumer problem, not a missing-prefetch problem (`moe_w4a16.md:384`). Helper-lite shortened cadence by 2.70-2.80 us at bs16 but did not fix credit lag/tail (`:391`).
- **In-layer confirmation:** MoE excess is 10.332/10.977 at d1s/d1f, 14.728/16.596 at v1s/v1f, 19.274/16.488 at d16s/d16f (`ft1_decode.csv:46,94,145,195,362,410`).
- **Earlier failures:** async slot release K2 lost 1.57% aggregate; NW=16, TG, R1-lite and one-atomic end-game all lost or missed their gates. Helper arithmetic/MIO was not the main cause (`moe_w4a16.md:386,397-402`).
- **Different now:** the K1 premise is causally met but a K1-class consumer redesign remains untried: separate compute and epilogue roles while preserving the successful weight feed; do not repeat warp-count or helper-diet tweaks.
- **Cheapest falsifier:** box 15 min, compute-only and dependency-removed arms plus stamps on current stack10 at T1/8/16. Go only with >=2 us exposed consumer time at T16 and <50% of the saving reappearing downstream; stop below 1 us.
- **Legality:** same math, routing, precision, and fresh per-call tables; no caching of `data`, no host synchronization (`TASK.md:100-103`).

### 3. Attention load path + merge

- **Physics / measured us:** current full-attention effective rates and savings to the measured 4.053 TB/s paged-KV ceiling are: d16f 3.402 TB/s, save 14.32 us; d32f 3.559, save 20.75; v16f 2.951, save 27.94; v32f 3.113, save 45.18 (`ft1_decode.csv:191,310,538,666`; ceiling `dev/kb/attention_decode.md:200`). Small-full shapes add model headroom but are latency-bound.
- **Measured causal decomposition:** q8-full load-only takes 95.7/92.9% of time; merge/finalize is 8.18/8.30 us and the slowest-CTA tail about 10 us (`attention_decode.md:187,203`). Sliding model target `4.7 us + MB/3.2 TB/s` gives 0.850% score headroom across six shapes; it is a model, not an achieved arm.
- **Earlier failures:** deeper stages, larger grids, prefetch, W0, ping-pong, merge-free clusters, dynamic scheduling, and last-CTA/tree variants lost or missed their gates (`attention_decode.md:191-210`; decode `D-RF-PDLKV`).
- **Different now:** FT-1 localizes a large q1-d32f gap as well as q8-v16/v32; a production-occupancy split-grid LDG scheduler and a nonserial merge can attack both. FP8 PV already exists in public vjeux (`muse_decode_layer.py:210-227`), so more FP8 flags are not the new lever.
- **Cheapest falsifier:** box 15-20 min, same-page bytes-only + no-finalize + per-tile stamps at d32f/v32f. Go only if finalize/tail >=8 us or the bytes-only path is below 4.053 TB/s with a concrete schedule fix; otherwise close.
- **Legality:** attend every key in the full context/2048 window; no sparse/top-k attention; KV stays FP8 and only the already-allowed Q/P paths retain their precision (`TASK.md:103-104`).

### 4. Glue, conditional only

- **Physics / measured us:** stack10 glue totals 42.865 us nominal / 36.674 us above achievable floor over five Window-B shapes, a 2.9855% nominal score pot (`decode_stack10_agent.csv:14`). All-12 FT-1 excess converts to 5.3534% (`ft1_decode.csv` role rows). This is latency/grid handoff, not byte floor.
- **Earlier failures:** F1/F2 moved time to consumers; B1PX paid a full barrier; GFF2/B2FOLD serialized output on one CTA; megakernel and partitions did not clear their build gates (`decode_layer.md:323-324,343-345,383,395-397`).
- **Different now:** only per-part readiness without a full barrier plus a multi-CTA final finish counts as new. O1 proves one boundary can disappear at T<=8, but is not evidence that the same mechanism scales to T16/32.
- **Cheapest falsifier:** box 10-15 min, persistent-output kernel-removed ideal at T16/32 and a per-tile handoff proxy. Hard gate: handoff <0.6 us and ideal >=8 us at T32. Otherwise stop; R2 already measured 0.768 us in-kernel versus 0.512 us PDL (`decode_layer.md:397`).
- **Legality:** workspaces are completely rewritten each call and never replay cached outputs; cooperative/fallback paths are shape-gated and graph-safe (`TASK.md:100-105`; `AGENTS.md:26-34`).

## 4. Four-day execution plan

All box durations and outcomes below are **C**. Every window starts with a warm load, per-side `[path]` gates, A/A, balanced order, and separate nsys; every MoE A/B includes judge + synthetic routing seeds. T3 delegates builders/reviewers; box starts still need Yannic's GO (`agents_team_rules...v4.md:13-19,29-37`).

| day | parallel desk/build | box window and decision | submission rule |
|---|---|---|---|
| Oct 31 | Finish current K=30/d32 work; prepare WGS, skinny, attention causal arms and local preflight. Idea-2 H1 is a rider only. | Use the already-running rerun; no new broad sweep. | Promote stack10/10o only when both switch states, K=30/path gates, 12-shape A/B, check, and two reviews satisfy D1. |
| Nov 1 | Three owners: WGS, skinny, attention. Glue owner waits for its gate. | **W1, 120 min:** WGS 25 + skinny 15 + attention 20 + glue 15 + idea-2 oracle 25 + warmup/buffers. Kill failed lanes immediately. | Submit no unproven architecture. Bank any already-D1-compliant small win. |
| Nov 2 | Build only surviving levers; WGS shared-stage prototype, skinny K1, attention scheduler/merge. | **W2, 90 min:** prototype A/B and touched-shape nsys, 45 min per strongest two lanes; 12-shape screen for the survivor. | One exact-md5 check per D1-ready candidate; no renamed re-rolls. |
| Nov 3 | Integration on latest promoted base; nearby shapes, both prepare states, soaks/sanitizers, two vendor reviews. | **W3, 120 min:** 6-12-block A/B, routing-seed matrix, final causal ledger, gate/soak for winners. | Submit each compliant winner immediately; do not hold it hostage to the full stack. |
| Nov 4 | Freeze features; only correctness/regression fixes. | **W4, 45-60 min:** final confirmation of exact files, no exploratory tuning. | Last planned freeze about 20:00 CET, leaving margin before 23:59 PT. If D1 fails, keep the prior board file. |

### Score/rank scenarios

- **C:** Central in-flight base (not banked): `2.1229 * 1.0175 * 1.004 * 1.00075 = 2.1703x`, using stack10 +1.75%, ideas 2/3 +0.4%, and the dead-code fix +0.075%. Residual to rank 50: `2.246/2.1703 - 1 = 3.49%`.
- **C:** WGS only at +2.0%: `2.1703*1.02 = 2.2137x`, around the rank-100 neighborhood.
- **C:** WGS + skinny at +2.0%/+1.5%: `2.1703*1.02*1.015 = 2.2469x`, approximately rank 50.
- **C:** Add attention at +1.5%: `2.2469*1.015 = 2.2806x`, between rank 25 and 50. This requires three high-risk lanes to land in four days and is the stretch case.
- **M:** Judge intervals are at least +/-1.5% and cross-run decode noise is about 1%; sub-band gains must be established by paired lab A/B, not single judge draws (`TASK.md:94-96`; `dev/kb/infra.md:11-20`).

## 5. STOP doing

1. **Blind ranking/reasoning passes without a new causal arm.** D3 already decided this; the current blind list has zero confirmed causes (`D-BLIND-DECODE`, `decode_layer.md:409`).
2. **QKV/o/unpooler/router sub-percent sweeps.** QKSW/QKSK closed the qkv SM-count hypothesis; the d32 router's total nominal pot is only 0.266%, and item-3 top-k folding is already implemented (`decode_layer.md:331-333,410`; `ft1_decode.csv:254,314`).
3. **Prefetch, side streams, PDL extension, and L2-residency bets.** D-PFA/PF1/PF2/PP, PDLKV, PDLX, and gate side-streams are closed; cold L2 makes cross-call residency impossible (`decode_layer.md:97-101,321-329`).
4. **Full megakernels, last-CTA glue folds, MoE re-read reorder/multicast, NW=16/TG/K2-async, and one-atomic end-game pools.** Each has a measured loss or missed gate (`decode_layer.md:395-397`; `moe_w4a16.md:360,395-402`).
5. **Dedicated scale-compression or BF16-entropy builds before a bytes-only gate.** Five-bit MoE scales save 4.17% bytes but remain disputed, and six-bit was already dropped for the current kernel; large-T BF16 codec prototypes missed their bandwidth gates (`moe_w4a16.md:151,200,272`; `bf16_proj.md:180-181`).
6. **Nearby-only tuning, standalone-board work without a same-week decode port, prefill, or serving before this deadline.** Idea 3 is approximately zero on scored shapes; the overall board follows decode-step speedup (`ideas2_3_T3_subA_opus_2026-10-31.md:279-285`; root `TASK.md:128`).
7. **Judge-draw shopping and long uncued windows.** No same-code re-rolls, no new box start without a causal question, warm-up/path gates, and a pre-registered kill rule (`agents_team_rules...v4.md:9-19,29-37`).
