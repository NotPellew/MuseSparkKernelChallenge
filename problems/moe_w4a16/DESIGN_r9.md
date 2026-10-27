# moe_w4a16: DESIGN r9, the judged plan (2026-10-25 ~00:40 UTC, design judge, no checks used)

Inputs: DESIGN_r9_roofline.md ("RF", PX design, 1.995x predicted) and DESIGN_r9_prior-art.md ("PA", XP-flow design, 2.10x
predicted), NOTES.md rounds 1-11, every r15 lab log (r15/profiles/*), profiles/cand_r8a_lab.a4e2cc35 / cand_r10a_lab.d5f97824 /
cand_r12b_lab.8b9b4b39 / cand_tune3.304f643c logs, the board profile cand_r15_f1.4faa57f1, dev/h200_lab/RESULTS.md,
the board source cand_r15_f1.py. Score arithmetic: `r9judge/predict_r9.py` (CPU only).
Board: cand_r15_f1.py 1.741x (bs1 34.32 | bs16 114.28 | bs32 142.37 | bs8 82.28 | bs128 257.42 | bs256 356.05 us).

## 0. Decision

1. **Both designs agree on the targets** and both are right about them: verify sizes (bs128/256) hold ~47% of the log-gap
   and are compute-bound (bs256 K1: full 222.7 / compute-only 206.4 / weights-only 139.7 us); the K1->K2 boundary and the
   weight-stream rate are the other two levers.
2. **Both designs over-predict, for the same reason:** their gains come from an instruction-count model with
   realization 0.65-1.0. Three measurements cut against it (section 1): U2 (-5% loop instructions -> 0 or slower on d1
   kernels), a4both (-24.5% modelled -> -5% K1), and **r8 A, which already timed the S1/XP-NMAX32 kernel shape on the
   H200** (KS1 x RB1 x adaptive <=32 tokens x 2 CTAs/SM: bs128 K1 187.5 vs 183.4 us for r2n2, i.e. +2.2% *slower*;
   bs256 K2 KS2 x RB1 x a4: 145.0 vs 126.0, +15%). Neither design cites r8 A.
3. **Chosen design = "R1 + PDL dataflow + measured verify engine":**
   - **S3-lite dataflow (first, all buckets):** keep the 3 kernels. K1 publishes per-expert ready counters
     (release); K2 replaces `griddepcontrol.wait` with a per-task acquire-poll on its expert's counter; K3 resets the
     counters. K1 already triggers `launch_dependents` at its start (cand_r15_f1.py:1176), so K2 CTAs already sit on
     the SM slots freed in K1's tail, idle in `griddepcontrol.wait`. That tail is long at verify sizes (bs256 K1:
     first-10% CTA end 214-225 us, last 238-266 us; CTAs with 11 and 12 tasks end at the same time -> per-CTA speed
     variance, not task count). Deadlock-free without any co-residency assumption.
   - **Verify wide passes = a response-surface sweep of existing template shapes first** (zero new kernel code),
     with an occupancy control and compute-/weights-only probes, then **one** new engine chosen by ncu stall data:
     RS-wgmma (RF S4 / PA S5) if the loop is MMA/dependency-bound, the PA XP x-path (CTA ring, JIT B fragments,
     hot-first) if it is barrier/LDS/x-bound.
   - **Persistent PX (RF) is deferred**, not first: C3's grid-barrier mega-kernel lost 2-19 us, the same tail overlap is
     available through PDL + counters, and both PX and XP-flow ignore a measured cost (R2-B: a per-task fence stalls on
     the in-flight ring loads). PX comes back only if S3-lite works and nsys shows K2 start-up still exposed at decode.
4. **Predicted (judged, central [low, high]):** S3-lite 1.784 [1.755, 1.832] -> + wide sweep 1.798 -> + chosen engine
   1.827 -> + PX 1.855 [1.755, 2.057]. The high end equals RF's central; PA's 2.10 needs realizations that r8 A/C5/U2
   contradict. Leader-level (2.52) additionally needs the weight stream at ~4.0 TB/s on every shape (upside U: tested
   by a rider microbench and by rental ncu; not in the prediction).
5. **Check plan for 10-25 (<= 8, leave 2):** LA (dense lab: S3-lite + wide sweep + riders) -> FA (exact freeze) ->
   LB (engine chosen by LA probes / rental ncu) -> FB -> optional LC/FC (PX or engine refinement) -> 2 reserve.

## 1. Claim audit (predicted numbers vs measurements)

| # | claim (source) | measurement | verdict |
|---|---|---|---|
| a | S1 dequant-once W<=8 gives bs128 225.7 / bs256 285.7 us, 1.846x (RF 2.5, r = 0.65) | r8 A a4e2cc35: k1r1a4d1m2 bs128 K1 187.5 vs 183.4 (+2.2%), K2 107.2 vs 107.7, FULL both 284.4 vs 276.7 (+2.8%); bs256 K2 k2r1a4s2m2 145.0 vs 126.0 (+15%). C5 bacfd5e7 a4both (RB2, 1 CTA/SM) K1 -11.0, K2 -4.5, FULL -4.76 mean / -9.63 median = realization ~0.25 | **struck as central**; r8 A predates the xs x ring (r11), so the shape is re-tested, central bs256 -12, bs128 -3 us |
| b | S1 bs256 258 / bs128 213 us, 1.90x; NMAX64 compute 201 -> 126 us (PA 3.8) | same as (a); PA's own probe: RB1 x 64 tokens spills 88 B at the 128-reg cap | **struck** |
| c | W=8 task ~110 registers at 2 CTAs/SM (RF 2.3) | PA local sm_90 probe (r9pa_tools/compile_probe.py): RB1xW8 88 B spill; RB1xW4 128 regs 0 spill (38 KB SASS); RB2xW4 160 B spill | **struck**; W8 needs the JIT-B-fragment x path or wgmma (B from smem) |
| d | "each GEMM kernel costs ~6 us, fusion recovers most of K2's": S2 bs1 -5, bs8/16/32 -4 us (RF 1.3, 2.5) | 6 us = intercept of a full-kernel fit at small B (bs1/8/16) vs a weights-only fit at large B (bs16/32/256): different ranges. C4 03c70295: FULL - (K1 + K2 - 4.86) = +0.27 bs1, -0.97 bs8, -1.66 bs16, -1.48 bs32 (PDL already hides K3 + ~1.5 us). Stream-K K2 (tail balancing) on the H200, r12 C4 8b9b4b39: bs1 18.7 vs 17.6, bs8 38.1 vs 35.2, bs16 45.1 vs 45.2, bs32 62.1 vs 60.0 -> decode tails cost little. C3 304f643c grid-barrier mega: 41.5/102.8/136.6/186.5 vs 39.4/93.0/122.9/168.0 | **downgraded** to -0.5..-4 us at decode (central -1.5 S3-lite, -1..-2 more for PX) |
| e | per-task `fence.acq_rel` + `red.release` by thread 0 is cheap (RF 2.2, PA 3.5) | NOTES R2-B (local): a per-task fence stalls on the warp's in-flight ring loads | **unverified risk R-rel**; probe it before building (LA rider) |
| f | S2 lean loop 21.6 -> 18 instr/q-word = +2-4% geo (PA 4) | U2, r14 C1 4f7226a6: -1.4 MOV/HMMA (~5% loop instr) on d1 kernels = +0.2..+1.4 us K-alone, +0.8..+3.1 FULL; compute side runs ~0.55-0.6 IPC/SMSP (latency, not issue) | **struck**; only after ncu says issue-bound |
| g | S4 SSQ + BF16 z one-pass K3 = +1-2% geo (PA 3.6) | 1 us/shape everywhere = +1.1% geo at most; K3 is already ~hidden (row d); BF16 z adds a rounding step | **rejected** (<= +0.5%) |
| h | S3 dataflow verify -8/-10 us (PA 3.8) | C1 d5f97824 tail lab: bs256 K1 end10 -> last CTA 41 / 47 / 24 us windows (3 seeds), bs128 25 / 19 / 18 us; K1 triggers at start, K2 already resident in the tail | **kept**, central -12 bs256, -6 bs128 |
| i | stream deficit 38% of the log-gap; ours 3.5 TB/s marginal vs lab 4.2-4.4 (RF 1.2-1.3) | weights-only fits K1 -1.5 + B/3.52, K2 1.7 + B/3.44 (RF budget.py) vs lab ab35bbb3 Triton 4.2-4.4 TB/s marginal; compression lab 18233e6c register-direct 50 MB stream 4.01 TB/s; TMA/cp.async/IL/IL2/LH/L2-prefetch all refuted | **kept as upside U**; size uncertain, mechanism unknown |
| j | all six at 3.7 TB/s = 2.518x; leader ~ 4.0 TB/s + 5 us (RF 1.1, PA 1) | arithmetic | kept |
| k | bs8/16/32 co-bound, full = 1.11-1.13 x max(compute, weights) (PA 1) | C4 / r15 C2: bs16 K1 74.5 vs 67.0 / 66.0; bs32 K1 100.9 vs 89.4 / 85.4 | kept |
| l | graph node ~1 us, PDL partial-grid overlap 1.2-4.5 us (RF 1.3) | ab35bbb3 | kept |

## 2. The chosen design

### 2.1 S3-lite: PDL dataflow with per-expert ready counters (all buckets, nearby included)

Graph stays `K1 (no PDL attr; launch_dependents at start) -> K2 (PDL) -> K3 (PDL)`; one new int32 buffer `rdy[32]`
(local experts), zeroed once in prepare(), returned to zero by every call.

- **K1, flag REL** (task bodies unchanged): after a task's inter stores, the end-of-task `__syncthreads()` (add one where
  the KS1 epilogue has none), then thread 0 releases `red.release.gpu.global.add.u32 rdy[e], 1`.
  Two placements, both A/B'd:
  - REL1: immediately after that barrier.
  - REL2: deferred to the next task's first super-step, right after warp 0's ring-stage and x-ring waits and before
    its next prefetch issue (nothing of thread 0 in flight then except stores), plus once at kernel end.
  Correctness relies on the PTX model: `bar.sync` then a cumulative gpu-scope release, the CUTLASS semaphore pattern.
- **K2, flag POLL:** `griddepcontrol.wait` is not executed. Per task:
  - issue the first weight-ring stage(s): weights only, the PW rule;
  - thread 0 spins on `ld.acquire.gpu.u32 rdy[e] >= need[e]` (asm volatile, "memory" clobber, `__nanosleep` 32-64 ns
    backoff). `need[e]` = number of K1 tasks of expert e, computed by K2's own build_routing from K1's tiling
    (RBG, RB, NT8/adapt), which is passed in GemmArgs;
  - `__syncthreads()`, then inter via today's loads (ca / xs cp.async; legal after acquire + bar.sync).
  - **Cross-task x prefetch** (xs ring / XD issuing the next task's first inter chunk during the current task) must
    poll the next task's counter first. A/B: poll-before-prefetch vs no cross-task x prefetch in POLL mode.
- **K3:** after its `griddepcontrol.wait` (K2 complete => every counter reached need[e] => every K1 release done),
  block 0 zeroes `rdy[]`. The next call's K1 has no PDL attribute (cand_r15_f1.py:2147), so it starts after K3.
- **Deadlock-free by construction:** K2 launches only after every K1 CTA has executed `launch_dependents` (it is at
  K1's start), so all K1 CTAs are resident or done. K1 never waits. No SM-count or co-residency assumption, which
  keeps it upstreamable as a drop-in for SGLang's PDL MoE chain. Local debug build: bounded spin plus a trap.
- **Order:** K1 and K2 task lists are both expert-major, so low K2 blockIdx (the first CTAs launched into freed slots)
  get the experts that finish first. Hot-first (descending n_e) is an A/B axis for both lists.
- **Rules:** no state derived from data survives a call (the counters are scratch); fresh inputs; graph-capturable;
  nothing stored wider than given.
- **Lesson-2 audit (sm_90 SASS):** POLL K2 has no inter LDG/LDGSTS above the spin-loop exit of the same task; K3 y
  loads below ACQBULK; REL K1's release is after the inter STGs.
- **Predicted:** bs256 -4..-20 us (central -12), bs128 -2..-10 (-6), decode -0.5..-4 (-1.5). Alone: 1.784x.

### 2.2 Verify wide passes (bs128/256, nearby 192-1024)

**Step 1, in LA (existing template, no new kernel code):**
- K1/K2 shapes:
  - board `k2r2n2d1m2xs`;
  - occupancy control `k2r2n2d1m1xs` (the same kernel at 1 CTA/SM; separates C5's occupancy loss from its dequant
    gain);
  - C5's `a4both` (`k2r2a4d1m1xs`);
  - `k1r1a4d1m2xs` and `k2r1a4d1m2xs` (r8 A's shape, now with the xs ring: 32-token passes at 2 CTAs/SM);
  - `k1r1a8d1m2xs` (88 B spill; informative only).
- Gates: `-Xptxas -v` on sm_90, 0 spill except the informative entry; SASS <= 64 KB.
- Probes on board, control, a4both and the best RB1 entry at bs256 (K1 and K2): full / compute-only (PR 131072) /
  weights-only (PR3). Realization = (board compute - variant compute) / (modelled cut x board compute), computed
  against the m1 control as well.
- Adopt at a bucket only if FULL is better by >= 3% in mean and median and nearby bs 192/384/600 are not slower.

**Step 2, LB: one engine, chosen by ncu (section 4, N1/N3) or, without a rental, by LA's probe ratios:**

| evidence on the bs256 K1 loop | engine | what it is |
|---|---|---|
| stalls on the HMMA accumulator / dequant chain (`wait`, `short_scoreboard`, `math_pipe_throttle`), tensor pipe busy | **RS-wgmma** (RF 2.4) | warpgroup = 4 warps x 16 rows (KS1 x RBG8 x RB1 = 2 warpgroups); `wgmma.mma_async.m64n(8W)k16.f32.bf16.bf16`, A = the dequant registers (the m16n8k16 A fragment = the per-warp RS layout), B = the CTA x ring in the K-major canonical layout (no swizzle first, 128B swizzle as A/B), A double-buffered, `wait_group 1`; W in {4, 8} (accumulators 4W regs) |
| stalls on `barrier` / `mio_throttle` / LDS, or x-ring `long_scoreboard` | **XP x path** (PA 3.2-3.4) | KS1 CTA-wide x ring, per-thread fixed (row, 16 B chunk) cp.async gather, B fragments loaded just in time per k16 (keeps W8 <= 128 regs), hot-first LPT pass order, semi-static width switch |
| neither, or LA realization < 0.25 at 2 CTAs/SM | **stop** | keep the board verify kernels; S3-lite carries verify |

- sm_90a only for wgmma. The in-prepare self-test compares against the mma.sync path, and a failure sends the bucket
  to the board entry. The bf16 track already runs hand-written wgmma correctly on the judge via load_inline (bf16 r5).
- Predicted: step 1 0..-45 us at bs256 (central -12) and 0..-15 at bs128 (-3); engine 0..-45 / 0..-20 (central -20
  / -8).

### 2.3 Riders in LA (cheap, decisive)

- **R-rel:** K1-alone with REL1 / REL2 vs none at bs1/16/256 (no consumer). Go if REL2 costs <= 1% K1-alone.
- **U stream microbench:** a flat grid-264 read of exactly the touched experts' packed W13 codes and scales (as
  stored), LDG.128 plain vs .nc, 32/64 KB in flight per SM, vs the PR3 weights-only probe at the bs16-K1 and bs256-K1
  byte counts.
  - If flat reaches >= 4.1 TB/s on our buffers, our access pattern loses ~15% and U gets its own stage.
  - If flat is at ~3.5 TB/s, the deficit is not ours to fix.
- **bs1 K2 KS8 x RB2** (C5: -0.75 mean / -1.6 median FULL), as a paired entry.
- **MOE_TIM timelines** at bs256 / bs16 (lab build only): K2 task start vs K1 CTA end, which shows the S3-lite overlap
  directly.

## 3. Staged build order and check budget (2026-10-25: <= 8 MoE checks, keep 2 for the orchestrator)

| order | check | content | decides | predicted (judged) |
|---|---|---|---|---|
| 0 | local, no check | build S3-lite (REL/POLL/reset) + LA entries; gate: eager + graph all scored/test/nearby sizes; forced-slow-producer test (`__nanosleep` injected into K1 tasks); 100+ judge-like replays (fresh inputs, cold L2, ref check each) at bs 1..1100 incl. 128-skewed and duplicate experts; racecheck/synccheck 0 on every new kernel; sm_90 SASS audit (2.1); ptxas regs/spills | builds | - |
| 1 | **LA** lab (timed = board R1, a re-sample) | in-prepare paired order-alternated A/B (3 judge-like routings x 8 rounds, graph, cold L2) per bucket incl. nearby 4/12/24/48/96/192/384/600: S3-lite {REL1, REL2} x {prefetch-poll, no-xprefetch} x {expert-major, hot-first}; wide sweep 2.2 step 1 with probes; riders 2.3 | adopt S3-lite per bucket (>= 1.5% decode / >= 3% verify, mean and median); wide adoption; R-rel; U; engine choice if no rental | S3-lite 1.784 [1.755, 1.832]; + wide 1.798 |
| 2 | **FA** exact freeze | board table + adopted LA entries, lab code stripped (freeze_r15 pattern), board path = per-bucket fallback | submit candidate for Yannic | = LA |
| 3 | **LB** lab | the engine picked in 2.2 step 2 at 128/256 (+512/1024), A/B vs FA; + PX-lite of S3-lite (K1+K2 persistent with the same counters) only if LA shows decode start-up exposed | engine adoption | + engine 1.827 [1.755, 1.98] |
| 4 | **FB** exact freeze | | submit candidate | |
| 5-6 | LC / FC (optional) | PX persistent (RF 2.1-2.3, static RR with co-residency verified in prepare, else dynamic queue) at decode, or engine refinement (W8, swizzle, hot-first) | | + PX 1.855 [1.755, 2.057] |
| - | 2 reserve | re-sample the final candidate (judge noise +-3% per run) | | |

Every stage keeps the board path per bucket. A self-test or build failure routes that bucket to its board R1 entry,
never to a generic path (lesson 6). Write the hypothesis in NOTES.md before each launch, and keep only one check in
flight.

## 4. H200 rental (ncu/nsys; h200/ncu.sh; shape index 0..5 = bs1/16/32/8/128/256), in priority order

| # | min | what | metrics / output | decides |
|---|---|---|---|---|
| N1 | 12 | board cand_r15_f1.py: K1+K2 at idx 5 (bs256), K1 at idx 1 (bs16), K1+K2 at idx 0 (bs1); graph mode, `--clock none` after `nvidia-smi -lgc 1980` | warp-stall breakdown (`smsp__average_warp_latency_issue_stalled_{long_scoreboard,short_scoreboard,barrier,membar,wait,math_pipe_throttle,mio_throttle,lg_throttle,no_instruction,not_selected}`), `smsp__issue_active`, `smsp__inst_executed`, `sm__pipe_{tensor_op_hmma,alu,fma}_cycles_active`, `l1tex__data_bank_conflicts_pipe_lsu_mem_shared`, `dram__throughput`, `lts__t_sector_hit_rate`, achieved occupancy; full set with per-SASS-line stall sampling on bs256 K1 | verify engine (2.2 step 2); whether the decode compute side is issue- or latency-bound |
| N2 | 8 | weights-only probe (PR3 build, r15 C2 lab file) at bs16 K1 and bs256 K1 vs the U flat-stream kernel at the same bytes | `dram__throughput`, `dram__sectors_read`, `lts__t_requests_srcunit_tex`, `lts__average_t_sectors_per_request`, `l1tex__m_xbar2l1tex_read_bytes`, long_scoreboard share | the U mechanism (why 3.5 vs 4.2 TB/s) |
| N3 | 8 | `a4both`, `k2r2n2d1m1xs` (occupancy control) and `k1r1a4d1m2xs` at bs256 K1 | same as N1 | why dequant-once realizes ~0.25; occupancy vs barrier vs LDS |
| N4 | 10 | large-bs correctness of every entry that exceeds the local 99 KB smem (a4both = r15_f2, wide entries, 512 bucket) | judge_replica, 100 replays at bs 64/128/257/384/600/1100 + 128-skewed | a gate local cannot run |
| N5 | 10 | RS-wgmma microkernel (only if written by then): m64n{32,64}k16 fed by our L11 dequant of random NVFP4 tiles vs the mma.sync path; W=4/8 task-loop timing | correctness, us/task | LB engine go/no-go |
| N6 | 5 | R-rel microbench: per-task `fence.acq_rel.gpu` + `red.release` with ring loads in flight (REL1 vs REL2); the SASS the fence lowers to (MEMBAR.*) | ns per release | S3-lite / PX feasibility |
| N7 | 5 | nsys of the FULL graph at bs1 and bs256 (board, then S3-lite build) | K1 last-CTA end -> K2 first inter load -> K3 | the boundary bubble; PX need |

## 5. Rejected or deferred

| idea | status | measured reason |
|---|---|---|
| Persistent PX / moe_flow first (RF S2, PA S3) | deferred to LC | C3 grid-barrier mega lost 2-19 us; S3-lite gets the verify tail overlap without co-residency; decode boundary worth ~1-3 us (row 1d) |
| PX-lite with one grid-wide completion counter (RF S0a) | rejected | that is a software grid barrier, the C3 family; S3-lite measures the actual mechanism |
| Instruction diet / lean loop (PA S2, RF S5) | gated on N1 | U2 null or negative on d1 kernels; IPC ~0.55-0.6/SMSP |
| SSQ partials + BF16 z, one-pass K3 (PA S4) | rejected | K3 already hidden (FULL - (K1 + K2 - 4.86) = -1.7..+0.3 us); <= +0.5% geo; extra rounding |
| K2 split-K slices with partial y (RF bucket 1, S2 slices) | rejected | stream-K/hybrid on the H200: ties or loses at bs1-32 (r12 C4) |
| Dynamic task queue | deferred | r13: state spilled, +1..+7% K1 locally; revisit only if N1/N3 shows per-CTA variance not fixed by S3-lite |
| Fixed 32-token tiles | rejected | C5: bs128 K1 +67.9, bs256 K1 +37.3 us |
| RB2 x W4 or W8 at 2 CTAs/SM with today's x path | rejected | 160 B / 88 B spill (PA probe) |
| TMA/bulk rings (BK, PT), cp.async S4/S8/CX rings, L2 prefetch (own / next GEMM / PL2), .L2::256B, evict hints, IL/IL2 layouts, BO order, 16-warp CTAs, 32 warps/SM, KS8 x RB2 at bs16/32 | rejected | r15 C1/C2, r14 C2-C5, r8 A, C4 f9f17633, r15 C3/C5 (all slower or neutral) |
| Last-arriver fused combine, grid-barrier mega-kernel | rejected | C5 c59ef1f5, C3 304f643c |
| Code/scale entropy coding | rejected | codes ~uniform (<= 6%), held-out weights may not compress |
| FP16/FP8 activations, MXFP4 conversion | rejected | rules (BF16 stays BF16, NVFP4 stays NVFP4) / lossy |

## 6. Riskiest assumptions and kill criteria

1. **R-rel:** REL2 costs <= 1% of K1-alone time. Kill: both placements > 1% at bs16 and bs256 -> S3-lite and PX shelved;
   verify tail handled only by the engine and hot-first order.
2. **The S3-lite tail fill works:** K2 starts in freed slots and finds ready experts, so >= 50% of the K1 end spread is
   recovered at bs256. Kill: FULL gain < 1.5% at bs256 and < 1% at decode in LA, or any replay mismatch in the
   forced-slow-producer test.
3. **The wide passes realize >= 0.4 at 2 CTAs/SM with the xs ring** (against them: r8 A +2.2% at bs128; C5 ~0.25).
   Kill: LA compute-only ratio (RB1 a4 m2 / board) at bs256 > 0.92, or FULL < 3% -> no wide adoption; the engine stage
   only on N1/N3 evidence.
4. **RS-wgmma correctness on our fragments** (H200-only): N5 or an in-prepare self-test; any mismatch -> mma.sync body.
