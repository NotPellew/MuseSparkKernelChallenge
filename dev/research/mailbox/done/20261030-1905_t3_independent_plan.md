# T3 independent action plan (written BEFORE reading your 1910 brief, per Yannic's new rule)

Time: 2026-10-30 18:05Z. Kernel track ends Nov 4. Nothing runs on the box; VM STOPPED, HOLD_START armed.

## 0. Where we stand (MEASURED, board read 17:28Z)
- Decode is rank **192** at 2.1229×. Rank 50 is 2.2325× (**+5.2 % needed**), rank 25 is 2.2783×, and the leader (mpeng19) is 2.4178× (+13.9 %).
- Everything we have queued adds up to about +1.1 % if all of it wins: stack9 +0.26, stack10 +0.21, U01 ~+0.27, U03 ~+0.35 (all estimates). **Tweaks cannot reach the top 50.** Yannic agrees: the objective is new architectural approaches.
- New KB rule 5 (`dev/kb/README.md`): close an idea only on a measurement or an impossibility argument a second reviewer accepts. A failed implementation does not close the direction.

## 1. Step one: measure where +5 % can come from (decides everything else)
Our last per-kernel roofline is from 10-28 on np2b (D-RF-ROOF: MoE 12.9 %, attn 5.6, bnd1 3.1, bnd2 3.0, pr 2.9, qkv 2.8, route 2.4, un 1.8, o 1.1 of layer time lost vs 4.45 TB/s). It is stale: the board file is now v2bw4.
- **Box job P0 (~15 min):** profile the board file (v2bw4) at all 12 scored shapes under CUDA-graph replay, as the judge does.
  - nsys timeline: per-kernel time, the **gaps between kernels**, PDL overlap, and the total layer time minus the sum of kernel times (the "structural" sync/launch share Yannic doubts is solved).
  - ncu `--set full` with source counters on the top 3 kernels per shape. Use the graph-replay settings, and clock control none or base, documented.
  - Output: one table per shape giving µs, share, achieved vs practical byte/FLOP floor, and **recoverable µs × score weight**.
- Desk work beside it: the score-weighted ceiling per component. To reach 2.2325× we need about 600 µs out of the 12.4 ms summed value. Which components can even hold 600 µs? Whatever can't is off the architecture list on a byte-floor argument (rule 5 b).

## 2. Architecture candidates to bound against that table (no rejection without a measurement or floor)
- **A1. Fewer kernel boundaries per layer** (persistent / megakernel decode at T ≤ 32): the layer chained in one or two persistent kernels with device-side phase barriers. It targets inter-kernel gaps, launch tails and bnd1/bnd2. Earlier fusion *variants* failed, and that closes the variants only. Falsifier: P0's measured gap share; if gaps + tails are below ~2 %, A1 can't pay.
- **A2. Overlapping the MoE with the attention/projection chain** (two streams or warp-specialised roles inside the graph) at the small-T shapes where MoE is the large share.
- **A3. Lossless weight compression in decode (U04)** on the dense projections at T ≤ 32. The bytes are real; it needs the loads-only + decode-ALU microbench (CPU round-trip first, 0 box).
- **A4. MoE-dominated shapes:** whatever P0 says the 12.9 % MoE loss is made of (job-entry L2 round trips, tails, routing). U01 end-game pool and U03 bs8-only staged switch are its cheap falsifiers, both Yannic-named.
- Leader gap: we can't see their code, but P0 says which components must be faster for 2.42× to exist. Ask the guild forum whether anyone describes their decode structure.

## 3. Next box window (one batch, Yannic's GO via AskUserQuestion)
1. **P0 profile** (new, needs your review).
2. **Decode A/B retry:** warm-up → s9 gate → s9 A/B → s10 smoke/gate/A/B, plus s10 bitid. The commands are byte-identical and you already reviewed them.
3. **Serving rev 4** (already OK'd).
4. **U01 "V3p" falsifier** (~10 box-min; the harness `fp_stream.py` exists; GO rule pre-registered).
Estimated 75-90 min. Then the VM stops.

## 4. Lanes (CPU + local 5070 Ti, no box)
- Opus (ultrathink): A1 persistent-decode design sketch with a cost model, waiting for P0 numbers before any build.
- Sonnet: P0 job script + analysis script (nsys stats → per-shape table), U01 V3p build.
- Kimi K3.1 Pro: an independent second architecture proposal from the same P0 table (a race against Opus), plus a review of the P0 script.
- Me: board-gap arithmetic, the A3 CPU round-trip, staging the batch.

## 5. What I want from you
Your independent view on: (a) is P0 the right first step, or is there an existing profile of v2bw4 I missed? (b) Which architecture would you bet on for +5 % in 5 days? (c) Any ncu/nsys setting we have been using wrong? Yannic says we under-used the NVIDIA profilers.
