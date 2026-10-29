# MoE round 2: design (Opus #1, 2026-10-29, desk; written before reading design_kimi.md)

Target: the measured c1b overhead above a pure stream of the same bytes (KB M-FEED-PROBE, box 0637).
Labels: **MEASURED** (job given), **SOURCE** (read from c1b 832a2eae), **ESTIMATE** (my arithmetic / judgement).
Judge MoE times for the score: bs1 25.6, bs8 68.4, bs16 99.8, bs32 125.5, bs128 182.6, bs256 222.5 us (29u s3).
Decode: stack8b %-per-us (NEXT_LEVERS): d1 0.164 + 0.053, v1 0.122 + 0.042, d16 0.089 + 0.019, d32 0.070 + 0.013,
v16 0.050 + 0.013, v32 0.039 + 0.009 (sliding + full).

## Summary

- **Structure at bs1-16 (5.7-9.0 us) is four MEASURED pieces:**
  - the A->B readiness wait, the largest: 2.5 / 3.8 / 3.1 us at bs1 / 8 / 16;
  - the B-end spread: 1.2 / 2.7 / 3.0;
  - the grid barrier: 1.0;
  - a prologue difference of ~1 us (ESTIMATE).
  The epilogue / flags remainder is small (0.3-1.9, by difference).
- **Most of what touches those pieces is already KB-dead:**
  - TG (bs8 / 16), M-CHUNK, tiny readiness, M-RINGNS, FAST1=3, one-warp route, WGS pre-issue, fitted costs;
  - static B-spread rebalance (M-HOLES-BCUT), L1b, FFPI.
- **What survives:**
  - C1 fills the A->B DRAM bubble with the CTA's own next B units through an L2 prefetch issued at the readiness spin
    (no ring, order, protocol or barrier change);
  - C2 makes the WGS final single-pass, using shared-memory sum-of-squares partials in the B epilogue;
  - C3 is a cheap, uncertain WGS ring rebalance against the exposed math.
- **Build order: C1, then C2.** C3 only after a measurement.
  - **Update 16:2xZ (section 4):**
    - C1 built (helper placement, codegen-twin OFF control);
    - C2 REJECTED at its gate probe (WGS spills);
    - Kimi's K2 added as a define-only arm;
    - the stamp probe is the batch's first line and gates C1.

## 1. Where "structure" goes at bs1-16

**MEASURED inputs:**
- feed probe 0637 (V2f-V3 = 5.7 / 7.6 / 8.6-9.0 us);
- my c1b stamp job 0564 (judge seeds, same 256 MB `add_` flush as the probe);
- the constant lane's 0285 phases (hard5, DBG).

In the skinny builds 0564's stamps are write-only (`STX`, not the read-before-write `STX1`):
- `first_b` (`STX(4)`) sits after the `doneA` readiness spin (c1b skinny_ring_ws: `doneA` wait, then `load_x_regs`, then
  `mbar_wait`), so `first_b - a_done` is the readiness wait. **SOURCE + MEASURED**.

| piece | bs1 (TINY) | bs8 (TINY2) | bs16 (MID) | label | in V3? |
|---|---|---|---|---|---|
| prologue: start -> first weight landed | 4.0 | 3.9 | 4.4 | MEASURED 0564 (route ends 2.2-2.7 us, hidden behind the FAST1 pre-issue) | V3 issues NS units at entry after one load: ESTIMATE ~3; **difference ~1** |
| A->B readiness wait (median CTA) | **2.5** | **3.8** | **3.1** | MEASURED 0564 | none (V3 streams B straight after A) |
| B-end spread (max - median) | 1.2 | 2.7 | 3.0 | MEASURED 0564 | V3 has its own, smaller spread (not stamped) |
| grid barrier (last B done -> pass) | 1.06 | 1.01 | 0.96 | MEASURED 0564 | none |
| consumer / epilogue / flags remainder | ~0.7 | ~0.3 | ~1.9 | ESTIMATE, by difference (V2f stream 3.52 vs V3 3.80 TB/s at bs16) | — |
| **sum vs V2f-V3** | ~5.5-6 vs 5.7 | ~7.5 vs 7.6 | ~8.5-9 vs 8.6-9.0 | | |

The final (V2-V2f = 0.5 / 0.8 / 1.1 us) and the math (V1-V2 = 0.8 / 1.2 / 0) are small at bs1-16.

**The A->B wait is a DRAM bubble.**
- The WS helper issues B-unit weights without any readiness gate; it waits only for a free ring slot (SOURCE, `ws_helper`).
- So at the boundary every CTA's 3-slot ring holds landed B units while its consumers spin on `doneA`, and DRAM idles
  for that CTA.
- np2b's PM samples show DRAM at 0-15 % for 3-4.5 us there (MEASURED, ROOFLINE_np2b §4).
- The wait itself is the job's slowest A owner plus the `doneA` credit latency: A-end spread max - med is 2.66 / 2.59 /
  3.19 us (0564).

**Cheapest stamp probe, only if a split is disputed (not run):**
- Write-only stamps in V2f (`first_w`, `a_done`, `first_b` after readiness, `b_done`, barrier arrive / pass) and in V3
  (first unit landed, last A-unit landed, last unit landed), per CTA.
- Plus a stamp / no-stamp A/A on both, a read-only flush, the judge seeds, bs1 / 8 / 16.
- One ~5 min box job. It would measure V3's own prologue and end spread, the two ESTIMATE rows above.

## 2. Candidates (at most three, plus the WGS one)

### C1: B-entry L2 prefetch during the readiness wait (skinny builds TINY / TINY2 / MID; bs1-16 and decode T <= 16)

- **What.** When a CTA's consumer reaches its first B unit of a job and the job is not yet ready, lane 0 of warp 0 first
  issues `cp.async.bulk.prefetch.L2` for this CTA's next K B units after the ones already in the ring (K = 3-4,
  36,864 B each). The addresses are the same as `ws_issue` will use (`p.wBu + blk * UNIT_BYTES`). It then spins on
  `doneA` as today. After readiness the helper's TMAs for those units hit L2.
- **Why it can pay.** The bubble is DRAM-idle (above). K = 3 per CTA is 14 MB (~3.8 us of DRAM at 3.7 TB/s), which fills
  a 2.5-3.8 us bubble with bytes this CTA needs next. In the MoE a DRAM byte costs ~0.3 us/MB at bs256 (the split
  re-read: 7.41 us per 25 MB, MEASURED 0572).
- **What it does not touch.** The ring depth, the A phase, unit order, the readiness protocol, the barrier, the final.
  The change is a few instructions in the cold B-entry path.

| | bs1 | bs8 | bs16 |
|---|---|---|---|
| ESTIMATE realistic (best) | -0.7 (-1.5) | -0.9 (-2.0) | -0.8 (-1.5) |

- **Gain:**
  - MoE: realistic **+0.8 %**, best +1.8 %.
  - Decode (d1 / v1 / d16 run the same builds): realistic **+0.4 %**, best +0.8 %.
- **KB risk:**
  - M-RINGNS (deeper ring everywhere, REAL LOSS): differs, since the A-phase depth is unchanged and the extra bytes go
    only into a measured idle window.
  - The L2-prefetch family (decode KB D-RF-PF1 / PF2 / PP, jobs 0284 / 0293 / 0374-0375, REAL LOSS; "an L2 hit saves
    0.02-0.03 us/MB"): those were cross-kernel or PDL-window prefetches of the *next* kernel's weights while other work
    streamed. C1 prefetches the same CTA's next bytes into a DRAM-idle window of its own kernel.
  - Skinny-build fragility: TG, tiny readiness, FAST1=3 and route1 all lost ~1 % at bs8 / 16. Gate: preflight must
    show the skinny main loop SASS unchanged outside the B-entry block.
- **Kill rule:** standalone A/B vs c1b, judge + default + extra seeds plus an A/A. Needs a REAL WIN at bs1 / 8 / 16 with
  no Holm-significant loss.

### C2: WGS single-pass final (sum-of-squares partials in the B epilogue through shared memory)

- **What.** In the WGS B epilogue (`wgs_epi_tile`, PB = true, WGSFINSS path), each thread already holds its y values.
  - It adds `y0^2 + y1^2` per token into a per-warpgroup shared array (`red.shared.add.f32`, one float per token of the
    unit's job).
  - After the warpgroup's existing named barrier, one thread per token does one global `atomicAdd(ss[route])`.
  - The final then becomes FINCOL-style single-pass: ss and y loaded in one round, no CTA-wide reduction, no second sync.
- **Target.** MEASURED V2-V2f = 4.3 / 4.1-4.4 / 8.4-8.5 us at bs32 / 128 / 256; 2.5-3.0 us per token round (0564 / 0589).
  The skinny single-pass final costs 0.6-1.0 us per item (MEASURED).
  - FFPI (removing only the second L2 read) was NOISE, so the cost is the 2-pass reduce / sync chain, which this removes.
- **ESTIMATE:** -2.0 / -2.0 / -4.0 us at bs32 / 128 / 256.
  - MoE **+0.75 %**.
  - Decode **+0.3 %** (v16 / v32 only; at T=32 the final is already hidden behind the unpooler's early start, MEASURED
    D-L1-O7SPLITK).
- **KB risk:**
  - FINSS0 (upstream's shuffle + atomic ss in the epilogue spilled 40 / 108 B): this variant keeps no shuffle state
    (shared atomics only).
  - FINC (any WGS edit perturbs the 96-register main loop: REAL LOSS 0.5-1.8 %): gate on preflight showing the main-loop
    SASS byte-identical outside the B epilogue + final, 0 spills, war <= 3.
  - The epilogue sits inside the stage loop, which makes it riskier than C1.

### C3: WGS ring rebalance against the exposed math (weights 3 -> 4 slots, x 3 -> 2)

- **What.** Define-level. WGS_NS becomes a define (4) and OKC_WGSNX = 2: +36 KB of weights, -32 KB of x, smem-neutral
  (+4 KB).
- **Target.** V1-V2 = 7.5-10.5 us at bs32-256. The stage loop is already software-pipelined (`wg_wait<1>`, `af[ci & 1]`,
  weight slot freed once the codes are in registers: SOURCE), so the exposure is consumer-rate jitter: dequant ALU ~60 %
  busy (M-B256-PROBE: alu +10 us, mma +5.5 us at bs256).
  - One more weight slot decouples the stream from it; x is L2-resident and usually small (bs32 jobs <= 16 tokens use
    8 KB of a 32 KB slot).
- **ESTIMATE:** 0..-3 us at bs32-256 (MoE 0..+0.9 %, decode 0..+0.4 %). **Speculative.**
- **KB risk:**
  - x-gated WGS start (EG / ES NOISE): fewer x slots may expose x latency;
  - the skinny analogue M-RINGNS lost.
- **Plan:** a define-only A/B after C1 / C2, or not at all if the stamp probe shows the math exposure is not stream-coupled.

### Structure at WGS (bs32-256, V2f-V3 = 10-19 us): no new candidate

- It is the x-gated start (route + gather + join before the first weight issue, 4.5-9 us; the x-path change is closed by
  the orchestrator).
- Plus the B spread (static-geometry rebalance closed, M-HOLES-BCUT; single-owner B loses, M-MEGA-B-SINGLEOWNER).
- Plus WGS pre-issue (REAL LOSS, constant lane 0294).

## 3. Build plan (local only; box lines #HOLD, KernelLab reviews the list first)

1. **C1:** generator `problems/moe_w4a16/round2/make_c1pf.py` on c1b 832a2eae, macro `OKC_BPF` (default 1 in the
   generated file, skinny builds only).
   - Gates: preflight vs c1b (skinny SASS diff confined to the B-entry block, 0 spills, war <= base; WGS / fallback
     identical); localwarm; the local sm_120 correctness check (unitready/local_check.py style).
2. **C2:** generator `make_c2fin.py`, macro `OKC_SSE`.
   - Same gates, plus the WGS main loop byte-identical outside the B epilogue + final (holes/sass_diff.py).
   - The WGS path has no sm_120 run: correctness comes from the box smoke.
3. **Box lines (#HOLD, '+' chained, read-only flush in the harness):**
   - a throwaway warm-up;
   - smoke (local_check --h200);
   - A/B vs c1b (fixedcost/jobs.sh ab: judge + default + extra seeds, 8 blocks + A/A).
   - Watch with batch_watch.sh.

## 4. Reconciliation with design_kimi.md (2026-10-29 ~16:10Z; read after this file's sections 1-3 were written)

### 4.1 The A->B wait: one quantity, two references (C1's premise stands)
0564 judge rows, MEASURED (`holes/results/stx_c1b_0564.log`), us from the earliest CTA start:

| bs | med a_done | max a_done | med first_b | mine: med first_b - med a_done | Kimi: med first_b - max a_done | A-finish spread: max - med a_done |
|---|---|---|---|---|---|---|
| 1 | 21.12 | 23.776 | 23.648 | 2.53 | -0.13 | 2.66 |
| 8 | 28.032 | 30.624 | 31.872 | 3.84 | +1.25 | 2.59 |
| 16 | 75.632 | 78.816 | 78.752 | 3.12 | -0.06 | 3.18 |

- Mine = Kimi's + the A-finish spread, exactly. Both say: the median CTA ends its own phase A, then idles about
  2.5-3.8 us until it can start B, which happens about when the slowest A owner finishes (B starts right after the LAST A).
- During that time the median CTA's ring holds its first OKC_NS B units, issued during A, so the CTA's weight stream
  idles: C1's premise stands.
- **Correction to the section 1 table:** the "A->B readiness wait (median CTA), MEASURED" row is a DIFFERENCE OF MEDIANS
  (DERIVED from MEASURED stamps), not a per-CTA wait.
- **New caveat (bs1 only):** in 0564's TINY build (OKC_UR), the OKC_DEBUG TG stamps write `dbg[G*8 + 4c + 0..3]`. That
  overlaps make_stx's `dbg[G*8 + 16c' + k]` slots k = 0..7 of CTAs 0..32, first_b included. So about a quarter of bs1's
  first_b values may be another CTA's B-entry stamp. bs8 / bs16 are clean.
- The round-2 stamp probe (`problems/moe_w4a16/round2`) has its own dbg layout and no OKC_DEBUG. It measures per CTA:
  - the readiness spin itself, summed over the CTA's B-job entries (the C1 gate);
  - own A end -> first B landed;
  - Kimi's "first B after the last A";
  - the A-finish spread;
  - the helper's doneA credit lag.

### 4.2 Kimi's confound (V2 / V2f consume 44 KiB/unit of smem traffic, V3 2 KiB)
- **Agreed:** V2f-V3 is not all sync.
- The extra consumer / red / helper work per unit is hidden under the stream while the ring is the bottleneck:
  - ESTIMATE ~0.15-0.3 us of smem + sync per unit;
  - vs ~1.3 us of DRAM per 36 KB unit at a CTA's 1/132 share of 3.7 TB/s.
- It is exposed only at each phase's tail: the last unit's consumer work + the helper epilogue + the doneA credit.
- ESTIMATE ~0.3-0.5 us per tail, so ~0.6-1.0 us of V2f-V3 at bs1-16. That is most of my "consumer / epilogue / flags
  remainder" row (~0.7 / 0.3 / 1.9), and none of my "prologue ~1 us" row: the first weight lands before any consumer read.
  The prologue row stays an ESTIMATE.
- It does reach the A->B wait through one path: the slowest A owner's tail (its last unit + helper epilogue + credit).
  That is plausibly Kimi's +1.25 us at bs8.
- The stamp probe now measures this directly (MEASURED on the box, pre-registered reading):
  - consumer A tail (`a_done - last A unit landed`) and B tail;
  - the helper's credit lag (`helper's last A epilogue - consumer a_done`);
  - warp 0's time blocked on weight arrival per phase (`mw_a`, `mw_b`) vs the phase span. A fraction >= 0.7 means
    stream-bound: consumer work hidden except at the tails.

### 4.3 Kimi's candidates
- **K2 (define-only `OKC_WSB=0, OKC_WSRF=1`, WSBL's tail off with it):** added to the batch as `cand_k2.py`.
  - Its feature-OFF control is c1b itself: no device-code edit, so the A/A anchor is the control.
- **K1 (4 compute + 4 epilogue warps):**
  - **My view:** build it after C1 only if the stamp probe shows the consumer / helper path exposed: credit lag +
    A tail >= ~1 us at bs8 / 16, or a weight-wait fraction < ~0.5.
  - **For:** NW 16 -> 8 already won in these builds (Oct 26 bf16 WSB, +2.5 %), and the red / helper halving is real.
  - **Against:** 4 compute warps halve the latency hiding of dequant + MMA (V1-V2 math is 0.8 / 1.2 / 0 us today, with
    8 warps); NCH = 16 adds ~64 registers; the per-segment doneA completion counter is new sync code (review + soak).
  - New today (MEASURED, preflight + SASS): any source edit reschedules these builds' hot loops, so K1's A/B must
    carry its own codegen control.
  - Kimi's falsifier (a 4C/4E V2f arm) needs most of K1 built first. The stamp probe is the cheaper first falsifier
    and is already the batch's first line.
- **PIPE4 vs C2:**
  - **PIPE4** (KB M-B256-PIPE4, NOT BUILT): Kimi ESTIMATE +0.07-0.35 % MoE; KB "<= +0.15 % on the scored shapes,
    nearby-shape protection". It needs main-loop edits (GS = 1 alone took war 3 -> 24). High risk for little scored gain.
  - **C2** targets the measured 4.1-8.5 us final at bs32-256, but only if its gate holds (section 4.4).
  - **Neither PIPE4 nor a failed C2 goes in this batch.**

### 4.4 Kimi's objection to final-pass variants: upheld by measurement, C2 DROPPED
- **My argument was:** C2 differs from FINSS0 (shared atomics, no shuffle state).
- **The gate probe** (`round2/tmpexp/c2probe.py`, preflight vs c1b 2026-10-29 ~16:15Z) adds only C2's epilogue half: one
  `atomicAdd` into shared memory per token, in `wgs_epi_tile`'s PB / WGSFINSS path. No warpgroup flush, no global
  atomics, no final change.
- **MEASURED:** the 96-register WGS kernel goes from 0 spills to **260 spill stores / 708 spill loads**, instructions
  23568 -> 28487 (+20.9 %), war 3 -> 11.
- This is worse than FINSS0 (40 / 108). C2's full version adds more on top. The WGS epilogue sits inside the stage loop
  and has no register room: any sum-of-squares work there spills.
- C2 is not built and not in the batch. KB row M-R2-C2.
- **The general lesson** (the C1 builds, MEASURED): in these kernels ptxas reschedules the hot loops for any source edit,
  even a changed constant. So "main-loop SASS unchanged outside the edited block" holds only for edits after the loops
  (FFPI). Every in-loop or between-loop candidate needs a codegen twin as its A/B control.

### 4.5 What C1 became (build notes, MEASURED preflight + SASS, judge nvcc 13.0)

| version | placement | regs | instr (tiny) | hot loops vs c1b (HMMA-loop opcode ratio) |
|---|---|---|---|---|
| v1 | readiness-gated prefetch at each B-job entry, inside the B loop (as designed) | +1 / +2 | +351 | 0.49-0.83: whole-kernel reschedule |
| v2 | one call between run_phase A and B (tid 0) | -1..+2 | +198 | 0.56-0.83 |
| noinline | v2 as a `__noinline__` call | +12..16 | n/a | rejected (registers) |
| **final** | the WS helper warp, after its last phase-A epilogue (doneA credited), ONE contiguous `cp.async.bulk.prefetch.L2` of K = 3 units (same job and segment) | **0** | **+42 (tiny), +36 (tiny2), +34 (mid)** | 0.89-1.0 (tiny phase A loop byte-identical) |

- The OFF control is the same code with K = 0 + `p.zero` (opaque), so its codegen twins ON's.
- ON vs OFF still differ in hot-loop order (ratio 0.82-1.0): ptxas noise, which the A/B's OFF arm samples.
- Final C1: preflight PASS; 0 spills; war = c1b's (2 / 9 / 10); WGS / fallback byte-identical; local sm_120 reference
  checks OK.
- **Design change vs section 2:** the prefetch is unconditional, once, at the CTA's A->B boundary. A readiness check
  would add an L2 round trip on the ready path. It covers the first B job only, where the measured bubble sits.

### 4.6 How idle is HBM during the A->B wait? (KernelLab 29zm ask; desk, 2026-10-29 ~16:45Z)
`hbm_idle_0564.py`: 0564 kept only per-replay medians / maxima over CTAs, so the A-end distribution is MODELED.
- Inputs: MEASURED 0564 medians / maxima, judge seed; bs8 / 16 clean, bs1 partly contaminated (section 4.1).
- Assumptions (ESTIMATE):
  - A-end times are normal over 132 CTAs, sigma = (max - median) / 2.53;
  - a CTA's HBM demand ends L = 1.0-1.5 us after its own A end (its ring's last B unit is issued then);
  - per-CTA rate 70-110 GB/s once few CTAs stream (Little's law: 3 x 36 KB in flight at ~1 us);
  - peak 3.8 TB/s (V3, MEASURED).
- Window: the median CTA's own idle time, [median A end + L, median first B].

| bs (judge seed) | window (us) | CTAs still streaming A in the window (mean share) | HBM busy from them (mean) | idle HBM time = C1's free room (us) |
|---|---|---|---|---|
| 1 (contaminated) | 1.0-1.5 | 25-32 % | 60-93 % | 0.07-0.62 |
| 8 | 2.3-2.8 | 14-17 % | 34-55 % | 1.08-1.87 |
| 16 | 1.6-2.1 | 23-27 % | 53-83 % | 0.28-0.99 |

- **Same picture at the vj_ab seed** (`hbm_idle_0564.py` prints both).
- **HBM is far from idle during the wait:**
  - About a seventh to a third of the CTAs are still streaming their last A units.
  - Each streams faster than at full load: lower latency, same 3 units in flight. So they keep HBM 34-93 % busy.
  - This is the opposite of what section 1 assumed from np2b's PM samples ("DRAM 0-15 % for 3-4.5 us"): those were
    decode np2b, a different kernel generation and a coarse sampler.
- **C1's prefetch is 14.6 MB = 3.8 us of HBM**, which only bs8's window can partly absorb for free. Everything beyond the
  idle room competes with the straggler CTAs' A traffic, and those stragglers' A ends gate readiness.
- **Expected gain, revised:**
  - The time saved is bounded by the idle HBM time: <= 0.07-0.62 / 1.08-1.87 / 0.28-0.99 us at bs1 / 8 / 16.
  - That is MoE <= +0.36..+1.04 % and decode <= +0.06..+0.34 % (d1 / v1 / d16). Section 2 had +0.8 % realistic and
    +1.8 % best, decode +0.4 %.
  - These are upper bounds before the contention cost. **C1 is mainly a bs8 lever; at bs1 / 16 a REAL LOSS is plausible**
    (the prefetch delays the stragglers).
- **Not changed (the batch is staged and reviewed):** the gate, K = 3, and the batch.
- **How the A/B result will be read:**
  - A bs1 / bs16 loss with a bs8 win reads as this contention.
  - The fix would be a smaller K, or a prefetch issued only once most CTAs are done: a later A/B, not this batch.
- **Measuring it on the box:** the per-CTA overlap could be measured directly if stp_run.py saved its per-CTA stamp
  arrays. Today it saves only summaries; adding that would be a 2-line change and a new md5: the orchestrator's call.
- **Update ~16:40Z (orchestrator GO):** stp_run.py now saves per-CTA stamps and measures this directly on the box.
  - Per CTA: the CTAs still streaming A / demanding A during its wait, and its idle-HBM time from C1's issue point
    (`idle_c1`).
  - The C1 gate is tightened: GO also needs idle_c1 >= 1.0 us at >= 2 of bs 1 / 8 / 16 (README).
  - The kernels are unchanged: stp_c1b.py stays bd1ed7c1.
