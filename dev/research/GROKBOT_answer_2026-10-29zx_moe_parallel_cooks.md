# GROKBOT answer 2026-10-29zx: MoE "parallel cooks" / tail study on c1b (CPU-only)

Base: problems/moe_w4a16/unitready/cand_push_c1b.py (md5 832a2eae…). Data: h200/results/round2_opus1/stp_h200_p{1,2}.json, stp_cta_h200_p{1,2}.npz (V1s arm, 150 replays x 132 CTAs, 1830 MHz).
Scripts (scratch, not in repo): /tmp/zw/tail.py, /tmp/zw/fit.py, /tmp/zw/sim.py. No box run, no okc, no commits, no source edits.
Every number with "ESTIMATE" is a desk number; the rest is read from the stamp files.

## Bottom line
- The tail / "cooks waiting on each other" effect is **real but medium-sized**: total exposed waiting + imbalance is ~0.9 / 3.3 / 3.9 us (bs1/8/16, ESTIMATE from stamps), and the **recoverable** part with cheap static changes is ~0.4-0.8 / 0.6-1.0 / 0.9-1.6 us (ESTIMATE), i.e. **~+0.5-0.8% MoE score**, ~+0.15-0.25% decode. Same order as K1L (+0.63% MoE) and complementary to it.
- The lateness is **structural, not noise**: per-CTA deviations correlate 1.00 between replays. Two causes found: (1) the A and B muldiv cuts round up on the **same** CTAs, (2) some jobs are ~2-4% more expensive per unit and the cut ignores that.
- **Splitting the MoE into 2-3 kernels is not competitive** (ESTIMATE −1.5 to −2.5 us at every bs): a fresh kernel pays the 2.4 us ramp measured in the pure-stream arm, and the hot loop gets no occupancy/ILP gain (its registers are x-in-registers + accumulators, not fused epilogue state; NW=16 already lost).

## 1. c1b work split (what each cook does)
- Persistent cooperative kernel, grid = 132 = 1 CTA per SM (all 132 SMs, no 2nd wave). 9 warps: 8 compute + 1 WS helper (warp 8).
- Unit = (job of <=16 tokens) x (16 output rows) x full K=4096 = 32 KB codes + 4 KB scales, TMA-streamed into a 3-slot smem ring.
- Inside a unit the 8 compute warps **split K** (512 K each = 8 chunks of 64); x lives in registers. Per chunk: LDS uint4 -> dq4 -> HMUL2 scale -> mma m16n8k16 (tokens on N). NACC=4 independent accumulators -> each dependency chain is 8 HMMA deep, 32 HMMA/warp/unit. No split-K across CTAs, no stream-K.
- End of unit: each warp writes a float4 partial into S.red[bb] (4 buffers), fence + CTA_SYNC; helper sums 8 partials and does the epilogue (SiLU, norm, stores, atomics). WSBL=2: the last 1-2 **B** units' epilogue runs on compute warps instead (not done for A).
- Phase A (W13): 512 units/job. Phase B (W2): 256 units/job; each B job spins on doneA[j] (ld_acquire + nanosleep(64)). Then grid barrier + final.
- Assignment: static contiguous ranges, S.wsr = muldiv_g(n, c, G) separately for A and for B (TINY/bs1: two TG segments). No dynamic handout in the WS path.
- Per unit: 727-794 SASS/warp, ~75% dequant+scale; SMSP0 (warps 0,4,8) ~1750 issue slots = 0.96 us vs measured 1.09-1.12 us/unit -> near issue-bound at 2-3 warps/SMSP.

## 2. Where the time goes (V1s medians, us; bs1 / bs8 / bs16)
Kernel above pure stream: V1n − V3 = 6.6 / 10.6 / 16.8 us.

| bucket | bs1 | bs8 | bs16 | source |
|---|---|---|---|---|
| (a) tail imbalance: B-done/arrive max−median | 0.90 | 2.09-2.30 | 2.46-2.56 | stamps |
| (a) A-spread part of the B readiness wait (spin − credit lag) | ~0 | ~1.0 | ~1.3 | stamps, ESTIMATE split |
| (a) total | **~0.9** | **~3.2** | **~3.8** | ESTIMATE |
| (b) steady-state math exposure (V1n−V2f−final) | ~0 | 1.1 | 6.2 | design_opus1 §5.1 |
| (b) of which helper MIO (helper-lite cut) | 0.3 | 0.8 | 2.75 | §6, T3's K1/K1L lane |
| (b) phase drains above no-math arm (a_tail+b_tail − V2fs tails) | 1.1 | 1.2 | 0.9 | stamps |
| (b) A->B credit chain (last A compute -> helper epi -> doneA -> poll) | 1.38 | 1.01 | 0.90 | stamps (credit_lag) |
| (c) fusion prologue above pure stream (V2fs−V3s) | 0.86 | 1.26 | 1.66 | stamps |
| (c) fresh-kernel ramp to first weight landed (V3 first_a) | 2.4 | 2.4 | 2.4 | stamps, present in every kernel |
| (c) barrier | 0.42 | 0.42 | 0.42 | stamps |
| (c) outside-kernel launch/event overhead (V1s − exit_max) | ~3.8 | ~3.8 | ~3.8 | stamps, same for all arms |

Math notes:
- Routing itself is cheap (topk_ids scan). "routed" = 2.4-2.9 us is mostly launch skew/ramp: V3 has no routing and still lands its first weight at 2.4 us.
- (b) in-warp latency chain: at IPC ~0.87 with 75% of issue slots doing dequant, more ILP/accumulators cannot remove instructions. The steady-state ceiling is the stream cadence (1.07 us/unit vs ~1.15), so the whole in-warp lever is the 0/1.1/6.2 us exposure, and K1/K1L already targets its biggest named piece. I propose nothing new there.

### Why the same CTAs are late (new)
- Correlation of per-CTA deviation between alternating replays: 1.00 (bs16: 0.99). Structural max−median (B done): 0.22 / 1.96 / 2.47 us.
- **Coinciding round-ups.** Total units per CTA today: bs8 = {28: 40, 29: 40, **30: 52**}; bs16 = {87: 108, 88: 12, **89: 12**}. Every CTA that gets an extra A unit also gets an extra B unit, because both cuts use floor(n*c/G) with nB = nA/2. The integer optimum is bs8: 12 CTAs at 30, bs16: max 88.
- **Uneven job cost.** Measured us/unit per job: bs8 job 1 = 1.200 (A) / 1.228 (B) vs ~1.178 for the others, and its CTAs end +1.7 us later. bs16 jobs 1 and 13: +0.012-0.015 us/unit, ending +1.2-1.4 us later. The worst CTAs (bs8: 32-45; bs16: 120, 10, 123, ...) are exactly these jobs and the coinciding round-ups.
- Linear fit of last-A per CTA ~ nA + jobs touched: R² 0.68 (bs8), 0.64 (bs16). About +1.14-1.24 us per extra A unit and +0.44-0.77 us per extra job crossed. A model with per-job unit cost + 0.5 us per job switch correlates 0.73 / 0.82 with the measured per-CTA B-done.

## 3. Ranked changes

### R1. Cost-aware complementary cut (static, on device) — best ratio of gain to risk
- **What:** keep contiguous ranges, but (i) cut B so each CTA's A+B total is balanced: B extras go to CTAs without an A extra; (ii) cut by cumulative modeled cost (per-job weight, e.g. from token count/tile shape, + a job-switch penalty) instead of raw unit count. This is still integer math on counts that are already on device after routing.
- **CPU sim (/tmp/zw/sim.py, measured per-job costs):** modeled work max−mean goes 1.76 -> 1.29 at bs8 and 2.78 -> 1.68 at bs16. Max drop 0.48 / 1.09 us. bs1 (TG, 18 = ceil(17.45)) gains little.
- **Gain ESTIMATE:** 0-0.2 / 0.3-0.5 / 0.6-1.1 us. The model ignores readiness waits; the B-wait coupling could add or absorb some.
- **Score ESTIMATE:** about +0.25-0.35% MoE (judge times 25.6/68.4/99.8, (1/6)·Σ Δt/t), about +0.08-0.13% decode (mostly d16).
- **vs K1:** orthogonal. K1 cuts per-unit cost; R1 cuts spread. Gains add almost linearly. After K1 the job-cost weights must be re-measured.
- **Legality:** no prepare change; no host sync; graph-capturable (depends only on device counts).
- **Falsifier / stop rule:**
  - CPU first: recompute the sim on p2 data. If the predicted max drop is < 0.3 us at bs16, stop.
  - Box (needs Yannic's GO, KernelLab job-list review): one arm R1 vs c1b, 2 processes, stamps on. Kill if bs8+bs16 together gain < 0.5 us in either process, or if any shape regresses > 0.3 us. Also kill if the stamps show total-unit max not dropping to 30 (bs8) / 88 (bs16).

### R2. WSBL-A: last A unit's epilogue on compute warps (shorten the credit chain)
- **What:** do for phase A what WSBL=2 already does for B. The last 1-2 A units of each CTA are epilogued by compute warps 0-1, which release doneA directly instead of going through the helper queue. Optional add-on: tight poll (no nanosleep) for the first ~1 us of the doneA spin.
- **Prior:** WSBL on B was +2.5% (bs1) / +3.5% at adoption (Oct 26). credit_lag today is 1.38 / 1.01 / 0.90 us and sits fully on the serial A->B path.
- **Gain ESTIMATE:** 0.3-0.6 / 0.2-0.5 / 0.2-0.5 us. **Score ESTIMATE:** ~+0.3-0.45% MoE, ~+0.1% decode (bs1 has the largest relative share).
- **vs K1:** overlaps partly. K1L makes the helper lighter, so its credit also gets faster. Run R2 on top of the K1 winner, not against c1b alone, and expect less than additive.
- **Legality:** same proxy fence + release ordering as WSBL-B; no new sync class.
- **Falsifier / stop rule:** credit_lag stamp must fall by >= 0.3 us and first_b − a_done by >= 0.2 us. If credit_lag drops but end time doesn't move (A spread dominates), stop and fold into R1. Kill on any regression > 0.3 us.

### R3. Split MoE into 2-3 kernels (the overfusion question) — NOT competitive, ranked last
- **W13 | W2 as two graph launches.**
  - Removes: own A->B wait 1.0 / 2.75 / 2.86 us (credit + spin + spread).
  - Adds:
    - kernel 1 runs to its slowest CTA (A-end spread 0.45 / 1.65 / 2.26);
    - launch handoff 0.6-1.0 (ze/D-MEGA);
    - fresh ramp to first landed weight 2.4 (V3 first_a);
    - losing the 3 B units already prefetched in the ring.
  - ESTIMATE net −2.5 / −2.0 / −2.4 us.
  - With PDL, only the launch part hides: a 2nd CTA can't co-reside, because c1b smem (~3x36 KB ring + red) leaves no room for a second resident CTA. Still about −1.5 to −2 us.
- **Route/gather as its own kernel.** Best case it saves the fusion prologue 0.86 / 1.26 / 1.66 us, but it pays launch + ramp >= 3 us. ESTIMATE −1.5 to −2 us.
- **The occupancy/ILP argument doesn't hold here.**
  - The hot loop is issue-bound, not latency-bound.
  - Its 142-153 regs are x-in-registers (64) + accumulators, which a split kernel keeps.
  - The helper/epilogue state is in warp 8, not in compute warps.
  - NW=16 (more warps) already lost (Oct 26). M-I1 rejected 2 CTA/SM.
  - KB analogues D-MEGA, TG bs8/16, fsk also lost.
- **Score:** about −0.6% to −1% MoE.
- **Falsifier, only if Yannic wants it settled:** a 2-launch lab arm from the existing V-arm machinery (V3-style W2-only kernel after the A part). Stop if it is >= 1 us worse at bs8 in one process.

### Considered and dropped
- Stream-K on the remainder units (split one unit's K over 2 CTAs with an L2 fixup): <= 0.2-0.5 us after R1, minus the fixup; KB M-SK says neutral.
- Job-major interleaved A order (each CTA does every job, so jobs finish staggered and B never waits): costs J−1 extra x loads per CTA at ~0.4-0.8 us each, so it is a net loss (same mechanism as the TG/M-CHUNK losses).

## 4. Combined
R1 + R2 on top of K1L: ESTIMATE ~0.4-0.8 / 0.6-1.0 / 0.9-1.6 us beyond K1L, i.e. ~+0.5-0.8% MoE.

Caveat on the score conversion: the harness bs8 (47 us) is far from the judge bs8 (68.4 us), so it's unclear the gains carry over 1:1 to the judge.
