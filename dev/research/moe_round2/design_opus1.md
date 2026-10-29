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

## 5. K1 plan from the round-2 stamps (desk, 2026-10-29 ~18:05Z; box 0640 data, no build)

Labels as before. Data:
- **MEASURED:** h200/results/round2_opus1/stp_h200_p1/p2.json + stp_cta_*.npz (per CTA, 150 replays x 2 processes,
  read-only flush, judge seeds).
- **SOURCE / SASS:** c1b's judge-nvcc preflight dumps (TINY / TINY2 / MID, the per-unit HMMA loop windows and the WS
  helper loop).

### 5.1 Where the consumer time per unit goes
Per CTA, per unit, medians over CTAs and replays; both processes agree to 0.01 us:

| us per unit | bs1 | bs8 | bs16 | label |
|---|---|---|---|---|
| pure stream V3: A-unit landing cadence | 1.071 | 1.081 | 1.055 | MEASURED |
| no-math V2fs: landing cadence | 1.047 | 1.067-1.081 | 1.060 | MEASURED (= the stream) |
| V2fs consumer busy (span - weight wait) | 0.57 | 0.51 | 0.50 | MEASURED |
| c1b + stamps V1s: landing cadence | 1.210 | 1.209 | 1.186 | MEASURED |
| V1s consumer busy | 1.12 | 1.10 | 1.09 | MEASURED |
| V1s weight wait per unit | 0.08 | 0.09 | 0.09 | MEASURED |
| stamp cost per unit (V1s - V1n end to end / units) | 0.06 | 0.05 | 0.045 | MEASURED / DERIVED |

**The stream is not the limit; the consumer is.**
- c1b's per-unit cadence is ~1.15 us without the stamps, vs the stream's 1.06-1.08: consumer-bound by ~8 %.
- That is the math exposure V1n - V2f - final ~ 0 / ~1.1 / ~6.2 us at bs1 / 8 / 16 (MEASURED V1n - V2f 0.54 / 1.9-2.1 /
  7.35, minus the final 0.5 / 0.8 / 1.1). bs16 has 87 units per CTA, so 0.08 us per unit adds up there.

**Per unit, per compute warp (SASS: the HMMA loop windows):** 727-794 instructions.
- 32 HMMA, 32-33 LDS (codes + scales).
- Dequant / scale bit ops (LOP3 / SHF / PRMT / LEA) ~290.
- 128 HMUL2 (the bf16 scale multiply).
- IMAD / IADD / ISETP / SEL 130-210; moves 13-54; sync / branch 19-34.
- Per 32-bit code word that is KB M-DQ9's "9 dequant + 2 scale + 4 HMUL2 + ~5 overhead". **L13 is the searched
  family's floor (M-DQ9: 0 layouts under 9 ops); dequant + scale is ~75 % of the issue slots.**

**Issue load per sub-partition (SOURCE + SASS, ESTIMATE):**
- 9 warps, round-robin over the 4 SMSPs. SMSP 0 holds compute warps 0 and 4, the WS helper (warp 8), and tid 0's
  per-unit TMA refill (ws_issue).
- The helper's loop body is 362-489 static instructions (both branches), so ~200-300 issued per unit.
- SMSP 0: ~2 x 760 + ~250 ~ 1750 issue slots per unit, vs ~1520 on SMSPs 1-3 (+~15 %).
- 1750 slots at 1.83 GHz = 0.96 us of pure issue; the measured busy is 1.09-1.12 (IPC ~0.87 on that SMSP). Every unit
  ends in the WSB CTA_SYNC, so the slowest SMSP sets the cadence.
- **Hypothesis H-SMSP0:** the +~12 % cadence over the stream is SMSP 0's extra helper + refill issue. Consistent with:
  - the measured excess (+12 % cadence vs +15 % issue);
  - the stamp cost: 2 globaltimer reads on warp 0 per unit cost 0.045-0.06 us per unit end to end, so warp 0 is on
    the critical path.
  - Not proven.

**What the rest is:** V2fs's 0.5 us per unit is the no-math consumer's pace. That is the helper's per-unit epilogue
time throttling it through the 4-buffer red handshake (ESTIMATE). It is NOT the binding path in V1, where the consumer
needs 1.1.

### 5.2 What a consumer-path change can recover (upper bounds)
- **Steady state:** cadence 1.15 -> 1.07 (the stream) saves at most the math exposure ~0 / ~1.1-1.3 / ~6.2 us
  (bs1 / 8 / 16).
- **Tails:** the A tail 1.06-1.12 and B tail 1.18-1.31 us shrink in proportion to the per-unit time (~0.1 each).
- **What it cannot touch:**
  - the doneA credit lag 0.9-1.4 us (helper epilogue + __threadfence before the atomic);
  - the barrier 0.42;
  - the A-finish spread;
  - V2f - V3's no-math structure (6.0 / 8.3 / 9.4), apart from the tails.

### 5.3 K1 (Kimi: 4 compute + 4 epilogue warps) vs K1L (8 compute + 4 helpers)
- **K1** keeps the issue work per SMSP (4 warps x ~1520 = 8 x ~760). It balances the helper load (~1560 per SMSP), but
  leaves ONE compute warp per SMSP.
  - It loses the second warp's latency hiding (today IPC ~0.87 with 2-3 warps).
  - It doubles `x0` (NCH 16: +64 registers, Kimi's 206-208).
  - It needs new scale-word indexing in the skinny loop: the code assumes 8 chunks per warp, or the NW = 16 special case.
  - ESTIMATE: anywhere from a loss (single-warp IPC ~0.75 -> ~2080 cycles per unit, slower than today) to K1L's gain.
- **K1L keeps c1b's compute layout** (NW = 8, NCH 8, 142 registers, WSB CTA_SYNC: K2 showed async release loses).
  - It adds 3 helper warps (12 warps, 384 threads: register cap 168 > 142). Helper h runs units q = h (mod 4), which
    is exactly the red buffer bb = q % NRB it already owns (NRB = 4), so the handshake per buffer is unchanged.
  - SMSP load becomes ~1520 + ~65 per SMSP: the same balance as K1 with both compute warps kept.
  - New protocol piece (also needed by K1): the A-segment doneA credit. With 4 helpers, the one finishing a segment's
    last epilogue credits, after a per-segment shared counter. Each helper does `__threadfence()` then a shared
    atomicAdd; the last one reads, fences, then does the global credit. TG (TINY) has 2 segments.
  - The skinny loop's text is unchanged, but ptxas reorders it on any edit (section 4.5): the A/B needs its own
    control (below).

| ESTIMATE (if H-SMSP0 holds) | bs1 | bs8 | bs16 | MoE | decode |
|---|---|---|---|---|---|
| K1L realistic (half the gap) | -0.1 | -0.5 | -3.0 | +0.70 % | +0.36 % |
| K1L / K1 best (stream-bound) | -0.3 | -1.2 | -6.2 | +1.57 % | +0.78 % |
| K1 plausible loss (IPC) | +0.5 | +1.0 | +4.0 | -1.2 % | -0.6 % |

Decode uses %/us: d1 + v1 run TINY, d16 runs MID. If H-SMSP0 is false (the extra cadence is latency, not issue),
K1L ~0.

**KB check:**
- Unlike FAST1 = 3 / route1 (the prologue / route), NACC (accumulators), UWARP, TG / tiny readiness, M-RINGNS, K2
  (release protocol, REAL LOSS) and NW 16 -> 8 (Oct 26, adopted), K1L touches only the epilogue distribution.
- No row tests extra helper warps. FINSS0 / FINC are the WGS final: unrelated.

### 5.4 Risks
- **Registers:** K1L 142 (cap 168 at 384 threads): OK. K1 206-208 (cap 255 at 256 threads): OK on paper; ptxas decides.
- **WGS / fallback:** untouched (OKC_WS skinny builds only): gate byte-identical.
- **war:** the per-buffer red handshake is unchanged. The new credit counter adds shared atomics and fences, not new
  async-proxy releases. Gate: war <= c1b's 2 / 9 / 10.
- **Codegen (section 4.5):** any edit reorders the skinny HMMA loops.
  - K1L's control: the same file with the 3 extra helpers disabled at run time (`p.zero`: the extra helpers exit, and
    helper 0 runs every q).
  - That twin differs in launch shape, so pair it with the plain c1b A/B.
- **Correctness:** a new cross-warp credit protocol. TG has 2 segments, MID SPLIT jobs, WSBL's last units stay with the
  compute warps.
  - Gates: local_check (TINY / TINY2 / MID + edge routings); its KB infra blind spot (it checks only the 3rd
    launch), so add a back-to-back changing-input soak; compute-sanitizer racecheck / synccheck (the s8d san job pattern).
- **Cooperative launch:** 12 warps x 1 CTA / SM, smem unchanged: still 132 co-resident (check in preflight).

### 5.5 Effort and gates
- **K1L:** ~half a day.
  - Code: the helper loop stride + the credit counter + NTL 288 -> 384.
  - Gates: preflight (0 spills, regs <= 168, war <= base, WGS / fallback identical), local_check + soak + san, two
    different-vendor reviews, then a box smoke + A/B vs c1b (+ A/A, + its p.zero twin).
- **K1:** ~1-1.5 days. NW = 4 support in the skinny loop (scales for 16 chunks, x0), the same credit protocol, the
  same gates, plus a register / IPC risk.
- **Recommendation:** falsify H-SMSP0 first; build K1L only on a pass; K1 only if K1L passes and per-warp issue is
  still the limit.

### 5.6 Cheapest falsifier (one ~5 min box job, no candidate build)
1. **ncu on c1b's skinny moe_fused** at bs8 / bs16 (judge seeds): `smsp__inst_executed` .max / .avg / .min and
   `smsp__issue_active` .max / .avg.
   - Pre-registered: H-SMSP0 holds if inst max / avg >= 1.08 AND issue_active max / avg >= 1.08 at both shapes.
2. **A "helper-lite" timing arm** in the stamp harness: stp_c1b + OKC_HLITE (the helper keeps every handshake, credit
   and the B-phase ss atomics, but skips the SILU / norm math and the y / inter stores). Measurement only; wrong
   output.
   - Pre-registered: GO for K1L if the V1 per-unit cadence drops >= 0.05 us (end to end >= 3 us at bs16) vs V1n.
   - If it doesn't move, the helper's issue load is not on the critical path, and K1 / K1L close.
- Cost: one make_stp-style generator flag (~10 lines) + an ncu line on the existing h200/ncu.sh path; ~5 min of box.

### 5.7 Round 2b: the falsifier as built (2026-10-29 ~18:32Z; orchestrator + KernelLab 29zo)
- **Files:** round2/make_hl.py -> hl_c1b.py, with OKC_HLITE (helper-lite) and OKC_HHEAVY (helper-heavy, optional arm);
  round2/r2b_run.py (modes hl / wgs / --decide); round2/jobs_r2b.sh (hl / ncu / wgs).
- **Helper-lite as compiled:** sm_90a SASS, MEASURED from the local judge-image build. Per kernel: -176 static
  instructions (TINY2: LDS -9, MUFU -4, FADD -46, SHFL -12); STG / RED / HMMA unchanged; regs 145 / 149 / 153 =
  base; 0 spills.
  - That is ~25-30 % of the helper's executed work per unit (the index math, handshakes, stores and atomics stay by
    design, so the doneA fences keep their cost).
  - Under H-SMSP0 that predicts only ~2-3 us at bs16 and ~0.7-1 at bs8: **the -3.0 us bar may give a false FAIL.**
- **Helper-heavy (`R2B_HEAVY=1`):** OKC_HHEAVY=12, +8 x 12 xorshift-multiply steps per unit (static +260-300, IMAD
  +120-135); regs unchanged, 0 spills; output correct.
  - Under H-SMSP0 its +~240 issue slots per unit on SMSP 0 should cost ~+0.1-0.2 us per unit (bs16 +9-17 us).
  - If the helper is off the critical path, ~0. Part of the re-registered rule (below).
- **Rule, RE-REGISTERED 2026-10-29 ~18:35Z (orchestrator) BEFORE any data** (KernelLab reviews it with the batch).
  It replaces the -3.0 us helper-lite bar, a likely false FAIL. Per hl process (>= 2), bs8 values = bs16 x 29 / 87
  units per CTA:
  - (a) ncu smsp__issue_active max / avg >= 1.08 at bs8 AND bs16 (smsp__inst_executed and warps per sub-partition
    reported alongside);
  - (b) helper-heavy (V1hh, now ON by default) ADDS: V1hh - V1n >= +4.5 us at bs16 (half the 9-17 us predicted lower
    bound) and >= +1.5 us at bs8;
  - (c) helper-lite CUTS: V1h - V1n <= -1.0 us at bs16 and <= -0.35 us at bs8.
  - **PASS** = (a), (b) and (c) in every process: build K1L.
  - **FAIL** = (a) fails, or the helper-heavy add is < +1.5 us at bs16 in every process (the helper is off the critical
    path): K1 and K1L close.
  - **INCONCLUSIVE** = anything else, including missing data: no build; report.
  - Implemented in round2/r2b_run.py decide(). Tested on synthetic inputs: PASS / FAIL (a) / FAIL (heavy) /
    INCONCLUSIVE.
- **AMENDMENT 2026-10-29 ~18:45Z (KernelLab 29zp), still BEFORE the first data:**
  - (a) now gates on the INTRA-SM excess = (smsp__issue_active max / avg) / (sm__inst_executed max / avg) >= 1.08 at
    bs8 AND bs16. The smsp max / avg rollups are GPU-wide over 528 sub-partitions, so an inter-SM imbalance would pass
    them without any SMSP-0 hot spot, and a real hot spot could hide.
    - The ncu line adds sm__inst_executed and sm__cycles_active (max / avg); it retries once without the optional
      sm__cycles_active if a metric is rejected. A missing SM-level ratio -> INCONCLUSIVE.
    - The raw smsp ratios, the SM-level ratios, intra_inst and warps per sub-partition are reported.
  - (b) is INVALID (so not PASS) if V1hh's ptxas STACK / LOCAL exceed V1n's: a spill-driven slowdown must not pass.
    Every arm's registers / stack / local are logged (cuobjdump -res-usage of the built module).
  - (c) also reports whether each process's V1h - V1n IQR lies entirely below 0 (info, not gated).
  - Re-tested on synthetic inputs: PASS; an inter-SM-only imbalance (smsp 1.12, SM 1.12) -> FAIL (a); heavy off -> FAIL;
    in between -> INCONCLUSIVE; a spilling heavy arm -> INCONCLUSIVE ((b) INVALID).
- **ncu:** `--cache-control none --clock-control none` (KernelLab 29zo), eager kernel_fn via h200/profile_one.py
  (scored index 3 = bs8, 1 = bs16).
  - Also reports smsp__warps_launched max / avg: 3 / 2.25 confirms the 9 warps -> 3 on one sub-partition.
  - The ncu kernel duration is cross-checked against the hl job's event-timed V1n medians; > 15 % is flagged, not gated.
- **WGS rider:** my own harness (r2b_run.py wgs) on KernelLab's committed fp_c1b.py 75e58aaf / fp_stream.py 97e6ea4a,
  md5-asserted; no fp_run.py.
  - V1 c1b, V2, V2f, V3 at bs32 / 128 / 256, read-only flush, 2 processes x 120 rounds.
  - Not runnable locally (WGS is sm_90a-only); its builds are localwarmed.

## 6. Round 2b results and the next hypothesis (desk, 2026-10-29 ~19:20Z; box jobs 0651-0653)
Data:
- **MEASURED:** h200/results/round2b_opus1/ (hl_h200_p1 / p2, ncu_summary, wgs_h200_p1 / p2, k1l_falsifier.txt).
- **SASS:** the sm_90a builds of the same r2h modules (local judge image).

### 6.1 Verdict under the registered rule: K1L_FALSIFIER FAIL ((b) failed)
| | bs1 | bs8 | bs16 | label |
|---|---|---|---|---|
| (a) intra-SM issue excess (smsp issue max/avg / sm inst max/avg) | - | 1.142 | 1.143 | MEASURED (smsp 1.19 / 1.17, SM 1.04 / 1.02; warps per SMSP max 3, avg 2.25) |
| (b) helper-heavy V1hh - V1n (+240 ALU issue slots / unit) | -0.03 / -0.05 | +0.08 / +0.03 | +0.53 / +0.43 | MEASURED p1 / p2, IQRs include 0 |
| (c) helper-lite V1h - V1n | -0.32 / -0.22 | -0.94 / -0.64 | -2.80 / -2.70 | MEASURED p1 / p2; bs16 IQR entirely < 0 |
| helper-lite with stamps V1hs - V1s | -0.38 / -0.42 | -0.98 / -1.07 | -3.14 / -3.23 | MEASURED (independent codegen pair) |
| xcheck ncu vs events | | +7 % | -5 % | within 15 % |

- Registers: 145 / 149 / 153 (stamps 154). STACK and LOCAL are 0 in every arm, so no spill artifact.
- The sub-partition placement is confirmed (3 warps on one SMSP, +14 % issue there). But extra ALU issue on it barely
  matters.
- **H-SMSP0 (issue contention) is REFUTED;** K1L as motivated in section 5 is closed by the registered rule.

### 6.2 What helper-lite actually shortens (stamps, per CTA, medians)
- **The orchestrator's latency-chain reading is REFUTED by the stamps:**
  - The doneA credit lag does not move: 0.864 -> 0.864 / 0.896 us at bs16; +0.07..+0.10 at bs1 / bs8.
  - Neither does the consumer A tail (1.12 -> 1.10-1.12).
- **The cut is in the per-unit cadence of both phases:**
  - A span -1.89 / -2.03 us at bs16 (58 A units: -0.033 us/unit), -1.07 / -0.99 at bs8 (19: -0.054), -0.42 / -0.38
    at bs1 (12: -0.033).
  - B span -0.58 / -0.56 at bs16 (29 units: -0.02).
  - So the effect scales with the units per CTA, as a throughput effect does.
- **Codegen artifact?** Helper-lite and helper-heavy both reorder the skinny HMMA loops by about the same amount (same
  lengths, opcode ratio 0.93-0.97 vs V1n; section 4.5's "any edit reorders").
  - But helper-lite's cut replicates across two independent codegen pairs (V1h / V1n and V1hs / V1s).
  - A third reordering (heavy) moved only +0.4-0.5 us.
  - So codegen noise here is <= ~0.5 us at bs16, and the -2.7 us is real (MEASURED, both processes, IQR < 0).
- **What separates the two arms is the TYPE of helper instruction, not the count:**
  - Helper-lite removed ~60-75 executed instructions per unit: 8 LDS.128 (the 8 partials from S.red), 6 SHFL (B-phase
    sum of squares), 4 MUFU (SiLU), ~40 FADD / FMUL.
  - Helper-heavy added ~240 IMAD / LOP3 / SHF (ALU / FMA pipes only).
  - FMA-pipe contention is ruled out too (heavy's IMADs are FMA-pipe).
  - The candidates left are the MIO-class ops on SMSP 0: LDS / SHFL through the MIO queue, and MUFU (XU).
- **Shared-memory bandwidth per SM is not the limit:** ~44 KB per unit (36 KB codes + 4 KB partials written + 4 KB
  read by the helper) at 1.15 us = 38 GB/s, ~16 % of 234 GB/s. ESTIMATE.

### 6.3 H-HMIO (hypothesis, not proven)
- The WS helper's MIO-class instructions (LDS of the partials, SHFL, MUFU) share SMSP 0's MIO queue with compute warps
  0 and 4.
- They delay those warps' code-word LDS. The per-unit CTA_SYNC then makes every warp wait for them.
- ESTIMATE of the mechanism's size: ~0.02-0.05 us per unit = helper-lite's cut.

**Pre-registered falsifier (desk-ready; needs ~5 box minutes; nothing built yet).** Two dormant arms on hl_c1b +
ncu stall reasons.
- **HMIO arm:** +16 extra LDS.128 of S.red per unit on the helper, results into the opaque p.zero sink (same SMSP,
  MIO only).
- **ncu:** smsp__average_warp_latency_issue_stalled_{mio_throttle, short_scoreboard} max / avg, intra-SM excess as
  in (a).
- **H-HMIO holds** if HMIO adds >= +1.5 us at bs16 and >= +0.5 us at bs8 (both processes), AND the ncu mio_throttle +
  short_scoreboard intra-SM excess is >= 1.2 at bs16.
- **FAIL** if HMIO adds < +0.5 us at bs16: the helper's MIO ops are not the lever; K1 / K1L stay closed.

### 6.4 If H-HMIO holds: K1L, re-motivated
- K1L as in section 5.3: 8 compute warps + 4 helpers, helper h runs units q = h (mod 4).
- It spreads the helper's MIO ops over the 4 SMSPs, so SMSP 0's share drops from 1 to 1/4.

| ESTIMATE (from helper-lite, MEASURED, which removed ~all helper MIO ops) | bs1 | bs8 | bs16 | MoE | decode |
|---|---|---|---|---|---|
| K1L realistic (3/4 of helper-lite) | -0.20 | -0.59 | -2.06 | +0.63 % | +0.30 % |
| K1L best (= helper-lite) | -0.27 | -0.79 | -2.75 | +0.84 % | +0.40 % |
| 2-helper variant (1/2) | -0.14 | -0.40 | -1.38 | +0.42 % | +0.20 % |

- **Risks unchanged from section 5.4:**
  - the new per-segment doneA credit counter;
  - 12 warps (registers 153 <= 168);
  - codegen noise (<= ~0.5 us at bs16, MEASURED above).
- **Cheaper alternative worth a desk look first:** make the helper's reduction MIO-lighter in place, e.g. read the
  8 partials as 4 x LDS.128 of pre-paired sums: compute warps 2w / 2w+1 add pairwise through one smem round. That
  moves MIO work onto the compute warps; ESTIMATE ~half of K1L's gain at a fraction of the effort.

### 6.5 WGS rider: read-only-flush structure at bs32 / 128 / 256 (MEASURED, both processes agree within 0.3 us except bs256's noisy final)
| | bs32 | bs128 | bs256 |
|---|---|---|---|
| V1 c1b / V3 pure stream (us) | 117.6-118.0 / 92.4-92.5 | 165.0-165.2 / 136.9-137.1 | 206.0-206.1 / 156.4-157.1 |
| V3 effective stream (TB/s) | 4.28 | 4.34 | 4.33 |
| math V1 - V2 | 9.8-9.9 | 10.2-10.5 | 14.3-16.4 |
| final V2 - V2f | 4.0-4.2 | 3.8-4.2 | 7.5-9.6 (IQR wide) |
| structure V2f - V3 | 11.4-11.5 | 13.1-13.2 | 23.4-24.8 |
| total V1 - V3 | 25.1-25.4 | 27.7-27.8 | 49.1-49.2 |
| same, write flush (0637) | 22.2 | 24.8 | 37.8 |

- **The write flush hid ~3 / 3 / 11 us of c1b's gap at the WGS shapes.** Its dirty write-back slowed the pure stream
  (V3 -12.7 / -14.7 / -13.4 us with the read-only flush) more than c1b (V1 -9.5 / -11.3 / -1.4).
- The biggest piece at bs256 is structure, 23-25 us. KB (section 1): x-gated start, B spread, WGS pre-issue; the x path
  is closed by the orchestrator, B rebalance closed.
- Next is the exposed math, 14-16 us at bs256: PIPE4 territory, KB M-B256-PIPE4, ESTIMATE <= +0.15 % on the scored
  shapes.
- No new WGS candidate from this. The numbers replace 0637's WGS absolutes for any WGS sizing (judge-like flush).

### 6.6 Round 2c: the H-HMIO falsifier as built (desk + local, 2026-10-29 ~19:45Z; orchestrator + KernelLab 29zt)
- **Files:** round2/make_mio.py -> mio_c1b.py (from hl_c1b.py 48d2dbad; prefix okc_moe_w4a16_r2m_), r2c_run.py
  (mio / --decide), jobs_r2c.sh (mio / ncu), warm_r2c.py (PC-only localwarm).
- **Arms** (bs 1 / 8 / 16, read-only flush, judge seeds, 2 processes x 120 rounds):
  - V1n (= c1b);
  - V1m: OKC_HMIO=16, +16 LDS.128 per unit on the helper, from its own partial buffer, before it frees the buffer;
  - V1f: OKC_HFMA=48, the matched-latency NON-MIO control, a dependent FFMA chain seeded by the clock so it cannot be
    hoisted;
  - V1h: helper-lite replication.
- **Build checks (sm_90a SASS, MEASURED):**
  - V1m +16 LDS.128; V1f +48 FFMA; V1h -8 LDS.128. Registers 145 / 149 / 153 in every arm; 0 STACK / LOCAL.
  - Two fixes on the way, both verified in SASS:
    - a plain `ld.shared` of the same slots was CSE'd by ptxas against the helper's own reads, hence
      `ld.volatile.shared`;
    - the unseeded FFMA chain was hoisted above the first clock read (1-4 cycles measured).
- **Latency match:** both arms log the helper's cycles inside the block per unit. Local sm_120: HMIO 189-192 vs FMA
  210.8 cycles, so the control is ~10 % LONGER (conservative for PASS). On the box, the HMIO in-run value also
  carries the MIO contention itself.
- **SM clock:** the job tries `nvidia-smi -lgc 1980,1980`, prints the result, clocks and throttle reasons, and logs
  min / median / max SM MHz sampled every 0.5 s.
- **Rule, PRE-REGISTERED ~19:35Z (orchestrator + KernelLab 29zt) before any data:**
  - **PASS** needs all of:
    - V1m - V1f >= +1.0 us at bs16 AND >= +0.33 us at bs8 (29 / 87), in every process (>= 2);
    - the ncu stall imbalance at bs16 >= 1.2. That is max over {mio_throttle, short_scoreboard} of
      (smsp__warps_issue_stalled_<r> max / avg) / (sm__inst_executed max / avg), intra-SM as in round 2b's (a);
    - V1m / V1f do not spill more than V1n.
  - **FAIL:** V1m - V1f < +0.5 us at bs16 in every process. K1 / K1L stay closed.
  - **INCONCLUSIVE:** otherwise, including missing data.
  - Tested on synthetic inputs: PASS / FAIL / INCONCLUSIVE (stall 1.1) / INCONCLUSIVE (spill).
- **Section 6.4's in-place variant ("the helper reads pre-paired sums"): DESK COUNT -> RETRACTED (KernelLab 29zt asked
  for this count).**
  - **Added:** each odd compute warp (SMSPs 1 / 3), after the per-unit CTA_SYNC, does 1 LDS.128 (its partner's
    partial, ~30 cycles of latency), 4 FADD, 1 STS.128, a __syncwarp and an mbarrier arrive (the helper then waits on
    4 arrivals).
    - That is ~60-70 cycles on those warps' per-unit path. The next CTA_SYNC waits for them: ESTIMATE +0.033-0.038 us
      per unit.
  - **Removed:** 4 of the helper's 8 LDS.128 from SMSP 0, ~16 of its ~42 MIO-cycles (LDS.128 4, SHFL 1, MUFU ~1 each),
    so ~38 % of helper-lite's -0.032 us per unit = ~ -0.012 us per unit (ESTIMATE, IF H-HMIO holds).
  - **Net:** ~ +0.02 us per unit, a LOSS (bs16 ~ +1.8 us). Any pre-reduction on the compute warps lands on the per-unit
    critical path.
  - **If H-HMIO passes, the first build is K1L** (sections 5.3 / 5.5): extra helper warps add no compute-warp work.
    Desk design only; no compile yet (~half a day of build + gates).
