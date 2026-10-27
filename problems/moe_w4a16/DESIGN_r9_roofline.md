# moe_w4a16: DESIGN r9, roofline budget and one design (2026-10-24/25, design agent, no checks used)

Board 1.741x (cand_r15_f1.py, run 4faa57f1). Leader 2.523, #50 2.048, #100 1.903. Every number below is either
**[M]** measured (judge run / in-prepare lab / local SASS, with its source) or **[D]** derived from [M] numbers by stated
arithmetic. Anything else is marked **[A]** (assumption) and is listed in section 4 if the design depends on it.
Scripts that reproduce every table: `problems/moe_w4a16/r9roof/` (budget.py, predict.py, route_stats.py, sass_loops.py;
pure arithmetic / CPU, run via dev/gpurun with OKC_NOLOCK=1).

## 0. Summary

1. The score is the geometric mean of 6 per-shape speedups, so per-shape gaps count in log space. Against bytes/3.7 TB/s, the
   remaining log-gap is bs256 29% | bs1 25% | bs128 18% | bs8 11% | bs16 10% | bs32 7%. **All six at 3.7 TB/s = 2.518x, i.e.
   the leader (2.523) runs every shape at about 3.7 TB/s effective, all overheads included.**
2. Against a 4.3 TB/s floor, the gap splits into three nearly equal measured parts. **Memory-side stream deficit 38%:** our
   weights-only stream runs at 3.5 TB/s marginal; the lab measured 4.2-4.4. **Per-kernel constants 36%:** each GEMM kernel
   costs about 6 µs + bytes/3.45 TB/s, and K1 and K2 both pay it. **Compute excess 29%:** almost all of it is at
   bs128/256, where dequant is repeated for every 16-token tile.
3. Removing each part alone would give 2.10x (stream), 2.07x (constants) or 2.01x (compute).
4. **Design (one structure): PX, a persistent "expert-stream" kernel.**
   - It merges K1 (W13 + SwiGLU) and K2 (W2) into one launch.
   - Per (expert, inter k-slice) release/acquire counters replace the K1→K2 kernel boundary, so there are no grid barriers.
   - Verify sizes use width-adaptive dequant-once tasks: each weight tile is dequantized once for up to 64 tokens.
   - The wide-task engine is mma.sync first, then a Machete-style RS-wgmma (A = our dequantized fragments in registers).
   - K3 stays a separate PDL kernel. It also sums slice partials and resets the counters.
5. **Predicted: central 1.995x, range [1.92, 2.05]** (about #50). Per shape (µs): bs1 29.3 | bs16 110.3 | bs32 138.4 |
   bs8 78.3 | bs128 222.7 | bs256 238.5.
6. The design does not reach the leader. Leader-level also needs the weight stream at about 4.1 TB/s (+20%), and no
   mechanism we have tested so far does that. It is listed as the upside item U with its own cheap test.
7. **Staged plan:**
   - S1: verify W≤8 dequant-once in today's K1/K2.
   - S2: PX at bs1/8/16/32.
   - S3: PX at verify.
   - S4: RS-wgmma for wide tasks.
   - Each stage is one lab check (an in-prepare paired A/B against the board kernels) plus one exact-file check.
   - The board path stays the per-bucket fallback.
   - S0 probes ride along in S1's check.
8. **Riskiest assumptions:**
   - R1: dequant-once keeps 16 warps/SM and realizes ≥50% of its instruction cut. a4both realized about 25% at 8 warps/SM.
   - R2: fusion recovers most of K2's ~6 µs constant. A grid-barrier mega-kernel lost in C3.
   - R3: RS-wgmma works on our fragments and makes bs256 memory-bound. This can only be tested on an H200.
   - The cheapest tests are the S0/S1 lab check and a 20-minute rental block.

## 1. Where the time goes

### 1.1 Per-shape table [M] times, [D] floors

B = touched-weight bytes per call. These are the judge's own means, recovered from the task's sol column as
`B = (4.8·sol − bs·16 KB)·4/3`. They agree with 40 local seeds of reference.generate_input: 2.52/11.68/15.53/8.15/22.30/24.40
experts.

| shape | SGLang µs | ours µs (4faa57f1) | ours x | sol (task) | B MB | floor @4.3 TB/s (lab max) | floor @3.7 TB/s | ours / floor3.7 | share of log-gap (vs 3.7) | score if only this shape hit floor3.7 |
|---|---|---|---|---|---|---|---|---|---|---|
| bs1 | 77.74 | 34.32 | 2.265 | 11.42 | 73.1 | 17.0 | 19.7 | 1.74 | **25.0%** | 1.909 |
| bs16 | 188.64 | 114.28 | 1.651 | 52.52 | 335.8 | 78.1 | 90.8 | 1.26 | 10.4% | 1.809 |
| bs32 | 197.38 | 142.37 | 1.386 | 70.76 | 452.2 | 105.2 | 122.2 | 1.16 | 6.9% | 1.786 |
| bs8 | 141.44 | 82.28 | 1.719 | 37.32 | 238.7 | 55.5 | 64.5 | 1.28 | 11.0% | 1.813 |
| bs128 | 459.42 | 257.42 | 1.785 | 101.34 | 645.8 | 150.2 | 174.5 | 1.47 | 17.6% | 1.858 |
| bs256 | 623.90 | 356.05 | 1.752 | 108.94 | 691.6 | 160.8 | 186.9 | 1.90 | **29.1%** | 1.939 |

- All shapes at the 3.7 floor: **2.518x**. At 4.3: 2.926x. At 4.3 + 3 µs per shape: 2.774x.
- The geometric-mean time is 127.1 µs today. The targets are 108.0 µs (#50) and 87.7 µs (leader).
- Uniform scaling to the leader is physically impossible: bs32 would need 98.3 µs, i.e. 4.6 TB/s.

### 1.2 Budget per shape: what every µs is [D from M]

Method:
- Start from the in-prepare R1 numbers (net of the 4.9 µs graph fixed cost). Sources: r15 C4 03c70295 and C5 bacfd5e7
  (FULL and K-alone at bs1-32), r14 C2 d4c3ae0d (bs256 compute-only), r15 C2/C3 15b994d9 / d696de23 (weights-only probes).
- Scale each shape to the judged time by judge/in-prepare (0.97-1.09; it differs because the synthetic routing does).
- Stream deficit = weights-only probe − bytes/4.3. Constants = 2 × 6 µs (fit below).
- Compute excess = (full − weights-only) − constants. K3+PDL = FULL − K1 − K2.
- bs1/8/128 have no probes, so their weights-only time is bytes/3.55 (K1) or /3.3 (K2), taken from the probe fits.

| shape | floor @4.3 | stream deficit | per-kernel constants | compute excess | K3 + PDL overlap | judged | log-gap split (stream / const / compute) |
|---|---|---|---|---|---|---|---|
| bs1 | 16.7 | 4.0 | 13.0 | 0.3 | +0.3 | 34.3 | 0.165 / **0.533** / 0.011 |
| bs16 | 82.4 | 19.3 | 12.9 | 1.2 | −1.4 | 114.3 | 0.198 / 0.132 / 0.012 |
| bs32 | 96.2 | 22.7 | 11.7 | 13.5 | −1.8 | 142.4 | 0.192 / 0.099 / 0.115 |
| bs8 | 55.9 | 13.5 | 12.2 | 1.4 | −0.7 | 82.3 | 0.198 / 0.179 / 0.020 |
| bs128 | 169.0 | 40.5 | 11.7 | 42.3 | −6.1 | 257.4 | 0.193 / 0.056 / 0.201 |
| bs256 | 180.0 | 42.8 | 13.0 | **125.8** | −5.5 | 356.1 | 0.166 / 0.050 / **0.487** |

Totals over the six shapes: **stream 37.9%, constants 35.8%, compute 28.9%, PDL −2.6%**. Score if each part alone were
removed: 2.096 / 2.074 / 2.005.

### 1.3 Anchors behind the budget

**Two linear fits** (least squares on in-prepare R1 / probe numbers, net µs; `budget.py`):

| what | fit | points |
|---|---|---|
| K1 full kernel | **5.8 µs + B / 3.47 TB/s** | bs1, bs8, bs16 |
| K2 full kernel | **6.5 µs + B / 3.39 TB/s** | bs1, bs8, bs16 |
| K1 weights-only probe | −1.5 µs + B / 3.52 TB/s | bs16, bs32, bs256 |
| K2 weights-only probe | 1.7 µs + B / 3.44 TB/s | bs16, bs32 |

- At decode, a byte costs the same in the full kernel as in the pure weight stream. So compute hides at the margin.
- What the full kernels add is a constant of about 6 µs per kernel: start (routing, first-load latency) plus drain (last
  super-steps' compute, split-K epilogue, tail).
- FULL ≈ K1 + K2 − 0..6 µs: PDL hides little of it [M: FULL vs K-alone in C4/C5].

**Compute side** [M, local SASS of the board file, sm_90, `sass_loops.py`]:
- The bs16 K1 inner loop (`moe_gemm<8,4,2,1,2049,1,2>`) has **798 static instructions per k256 super-step × RB2 =
  32 HMMA → 24.9 instructions per 16×16 weight tile**:

  | part | instructions per tile |
  |---|---|
  | dequant | 11.6 (LOP3 6.3, IMAD.SHL 3.8, SHF 1.5) |
  | scale HMUL2 | 4.0 |
  | HMMA | 1 |
  | ring MOVs | 1.4 |
  | memory ops | 1.7 |
  | address/loop | about 5 |

- The ALU pipe carries 11.1 per tile, i.e. 22 of the 25 issue cycles at 16 lanes/clk.
- Calibration: compute-only bs16 K1 = 62.1 µs for 220 MB, i.e. 0.282 µs/MB at 24.9 instructions per tile.
  - That is 2.35 IPC/SM (59% of issue) with the ALU pipe 52% busy. **No pipe is saturated**, so the limit is
    latency/sync, and only ncu can name it.
  - The model holds within 8%: bs32 K1 84.4 predicted vs 84.5 measured; bs256 K1 218.6 vs 201.5.

**Verify routing** [M, `route_stats.py`, 40 seeds]:

| | experts | pairs | max tokens/expert | Σceil(n/16) | Σceil(n/64) | Σceil(n/8) |
|---|---|---|---|---|---|---|
| bs256 | 24.4 | 396 | 118 (up to 256) | 38.8 (1.59 dequant passes per expert) | 25.9 (1.06) | 61.4 |
| bs128 | 22.3 | 207 | 65 (up to 128) | 28.1 (1.26) | 22.8 (1.02) | 38.3 |

- Today's verify kernels use fixed 16-token tiles (NT8=2), so they dequantize every weight 1.59x (bs256) or 1.26x (bs128).
- With tile overhead counted: 40.5 instructions per weight tile at bs256 (32.1 at bs128) vs 24.9 at decode. That is the
  125.8 / 42.3 µs compute excess.

**a4both** [M, C5 bacfd5e7]: adaptive 32-token tiles, RB2, 1 CTA/SM, 223-239 registers. The instruction model predicts
−24.5% compute. Measured: K1 −11.0 µs (−5%), K2 −4.5, FULL −4.8 (median −9.6) at bs256. **Realization about 0.25 at
8 warps/SM.** Occupancy is the suspect.

**Memory side** [M]:
- Lab ab35bbb3: DRAM read reaches 4.2-4.4 TB/s marginal (Triton, grid 264, ≥32 KB in flight/SM), with a size-ramp
  intercept of about 1.8 µs.
- Our weights-only stream: 3.5 TB/s. The register ring has about 74 KB/SM in flight, so depth is not obviously the limit.
- Approaches that did not help:
  - TMA BK/PT rings: weights-only *slower*, 66→74.5 µs (r15 C1/C2).
  - cp.async S4/S8 rings: loads-only slower (r14 C5).
  - IL/IL2 contiguous layouts: neutral (r14 C3).
  - L2 prefetch, .L2::256B, evict hints: worse or neutral.

**Graph/PDL** [M, ab35bbb3]: about 1 µs per extra node (0.63 with an early PDL trigger). PDL overlap of partial-grid
kernels costs 1.2-4.5 µs vs 10.4 µs plain.

### 1.4 What a leader-level score requires [D]

A consistent leader-like profile streams every shape at about 4.1 TB/s with one ~5 µs constant and compute hidden:
bs1 22.8 | bs16 86.9 | bs32 115.3 | bs8 63.2 | bs128 168.8 | bs256 180.4 → **2.54x**. That needs three things:

| | what | which part of the gap |
|---|---|---|
| (i) | one constant per call instead of two | constants |
| (ii) | verify memory-bound (dequant once) | compute excess |
| (iii) | a weight stream at about 4.1 TB/s | stream deficit |

**The design below delivers (i) and (ii)**, which is anchored. (iii) is the upside item U: the gap is measured, but we do
not yet know the mechanism.

## 2. The design: PX, a persistent expert-stream kernel

### 2.1 Graph and launch

```
graph: [PX  W13+SwiGLU and W2, one persistent launch] --PDL--> [K3' norm + weighted combine (+ slice sum, counter reset)]
```

- **PX**:
  - Grid = 132 SMs × 2 CTAs = 264 persistent CTAs, 256 threads (8 warps), `__launch_bounds__(256, 2)` (≤128 registers).
  - Up to 110 KB of shared memory per CTA.
  - No PDL predecessor: it reads only graph inputs and weights.
  - It calls `griddepcontrol.launch_dependents` after it has claimed its last phase-1 task, so K3' CTAs get scheduled
    during PX's tail.
- **K3'**: today's `moe_combine<true>` (BF16 norm weight, duplicate-expert crediting, y read with volatile
  `ld.global.cg` only after `griddepcontrol.wait`, lesson 2), plus:
  - (a) it sums S2 partial y buffers when S2 > 1;
  - (b) after its wait, block 0 zeroes the 32×4 slice counters and the queue head (prepare() zeroes them once).
  - No state derived from data survives a call; the counters are scratch that every call returns to zero.
- **Nodes:** 2 instead of 3. K2's launch, its routing prologue and its first-load latency disappear, along with K1's drain.

### 2.2 Work decomposition

- **Prologue:** `build_routing` as today, run in every CTA. The adaptive width rule is extended to 8 n8-tiles:
  `w = c≤8 ? 1 : c≤16 ? 2 : c≤32 ? 4 : 8`.
  - A token chunk is at most 8w tokens: 64 at W=8, so the hot bs256 expert (118 tokens on average, up to 256) takes 2-4
    chunks.
  - Two deterministic task lists, identical in every CTA, built from smem.
- **Phase-1 task** = (expert e, W13 row group rg, token chunk tc).
  - Body = today's K1 task body: register weight ring, xs x ring, split-K smem reduce, SwiGLU, inter bf16 store.
  - Then: `__syncthreads`; thread 0 does `fence.acq_rel.gpu` and `red.release.gpu.global.add.u32 done13[e][slice(rg)]`.
  - Row block b produces inter columns [8b, 8b+8), so a row group lies inside one inter k-slice.
- **Phase-2 task** = (expert e, W2 row group rg2, inter k-slice j, chunk tc).
  1. Issue the first weight-ring stage. This uses weights only, never K1 output (the PW rule).
  2. Thread 0 spins on `ld.acquire.gpu.u32 done13[e][j]` until it equals expected(e, j). The spin is asm volatile with a
     memory clobber and a `__nanosleep(64)` backoff.
  3. `__syncthreads`.
  4. Inter rows go into the xs ring by `cp.async.cg`: L2 only, never .nc (lesson 2).
  5. Store y directly if S2 = 1, else `y_part[j]`. No atomics and no zeroing.
  - This is CUTLASS's semaphore pattern: one thread acquires, then the CTA barrier, then plain loads.
- **Order:** slice-major in both lists, so slice 0 of every expert finishes first and phase-2 work is ready when it is
  claimed.
  - Default claim is dynamic: `atomicAdd` on a queue head. The next id is fetched one task ahead into smem, which hides
    the ~1 µs atomic, and the state lives in smem, not registers (r13's dynamic version spilled).
  - Phase-1 tasks never wait, and a phase-2 task's producers were all claimed earlier by running CTAs. So it is
    **deadlock-free without assuming co-residency** (upstream-friendly).
  - A/B alternative: static round-robin (today's order: phase-1 list, then phase-2 list). It is used only if prepare
    verifies co-residency (occupancy × SM count ≥ grid).

### 2.3 Tiles per bucket (initial; each is an A/B axis)

| bucket | phase-1 tile (W13) | phase-2 tile (W2) | S2 slices | W set | registers / CTAs per SM |
|---|---|---|---|---|---|
| 1 | board K1: KS8×RBG1×RB2, xs (32 rows) | KS2×RBG4×RB1, 64 rows × 1024 K | 4 | {1} | ≤128 / 2 |
| 8 | board K1: KS4×RBG2×RB2, xs | board K2 KS4×RB2 caxs, cg inter | 2 | {1} | ≤128 / 2 |
| 16 | board K1: KS4×RBG2×RB2, xs | board K2: KS2×RBG4×RB2, xs, cg inter | 1 (A/B 2) | {1} | ≤128 / 2 |
| 32 | board K1: KS2×RBG4×RB2, xs | board K2: KS2×RBG4×RB2, xs, cg inter | 1 | {1} (adaptive at bs32 measured no gain, F2 C5) | ≤128 / 2 |
| 128, 256 | **KS1×RBG8×RB1, 128 rows, W∈{1,2,4,8}** (A/B: KS2×RBG4×RB1; RB2 W≤4 with cp.async weight ring) | same shape on W2 (128 rows), inter rows of the chunk's pairs | 1 | {1,2,4,8} (A/B {1,8}, {1,2,8}) | about 110 estimated / 2 |

Verify task body (dequant-once), per warp per k16:
- Dequantize the A fragment once: same 11-op exact dequant (layout L11, denormal trick, HMUL2 scale, fp32 global scale in
  the epilogue).
- `ldmatrix.x4` covers two n8 B-fragments from the xs ring.
- Then W HMMAs reuse the same A registers. Accumulators take 4W registers (32 at W=8).
- The register weight ring is RB1 × 2 stages × 18 registers.
- The xs ring is 2 slots × W × 4 KB, i.e. 64 KB at W=8. With KS1 all 8 warps share one ring.

Instruction model (`predict.py`): 40.5 → 28.2 instructions per weight tile at bs256 (−30%) and 32.1 → 26.1 at bs128 (−19%).
That is 1.06 dequant passes instead of 1.59, plus HMMA and ldmatrix at 1.5 per n8-tile.

### 2.4 Wide-task engine, final form (S4): RS-wgmma

- `wgmma.mma_async.m64n(8W)k16.f32.bf16.bf16` with **A from registers**. Per warp the A register layout of m64nNk16 is
  identical to the mma.m16n8k16 A fragment (rows 16·warp + g / g+8, k pairs 2t / 2t+8), so the dequant output feeds it
  unchanged. B is the xs-ring tile in smem (K-major, no-swizzle core matrices; a 128B swizzle is an A/B axis).
- A registers are double-buffered: `wgmma.commit_group`; `wgmma.wait_group 1` before a buffer is overwritten.
- Accumulator layout = the mma C layout repeated per n8, so the SwiGLU/y epilogue carries over.
- The MMA issue per weight tile drops to about 0.1 and B-fragment LDS disappears: about 23 instructions per tile at any W.
- This is the Machete design (vLLM's Hopper mixed-input GEMM): quantized weights as the RS A operand, activations as B in
  smem.
- sm_90a only. The bf16 track has wgmma (SS) running correctly on the judge via load_inline (bf16 r5).

### 2.5 Predictions per stage [D] (`predict.py`)

How each stage is modelled:

| stage | model |
|---|---|
| S1 | compute side × (1 − cut·r), r = realization 0.65 central [0.40, 0.90], floored at memory-bound 1.05·weights-only + 6 µs per kernel |
| S2 | −5 µs at bs1 [−3, −7], −4 µs at bs8/16/32 [−2, −5]: K2's constant minus about 1-2 µs of new sync cost |
| S3 | −3 µs at verify [−1, −5] |
| S4 | verify memory-bound at 1.05 [1.02, 1.10] × weights-only + 6 µs per kernel |

| stage | bs1 | bs16 | bs32 | bs8 | bs128 | bs256 | score central [low, high] |
|---|---|---|---|---|---|---|---|
| board | 34.3 | 114.3 | 142.4 | 82.3 | 257.4 | 356.1 | 1.741 |
| S1 verify W≤8 (mma.sync) | = | = | = | = | 225.7 | 285.7 | **1.846** [1.803, 1.877] |
| + S2 PX at decode | 29.3 | 110.3 | 138.4 | 78.3 | 225.7 | 285.7 | **1.932** [1.848, 1.997] |
| + S3 PX at verify | 29.3 | 110.3 | 138.4 | 78.3 | 222.7 | 282.7 | 1.940 [1.851, 2.011] |
| + S4 RS-wgmma wide tasks | 29.3 | 110.3 | 138.4 | 78.3 | 222.7 | 238.5 | **1.995** [1.920, 2.054] |
| (if S5/U lands: decode −3%) | 28.4 | 107.0 | 134.2 | 75.9 | 222.7 | 238.5 | 2.036 [1.920, 2.126] |

- S4 helps only bs256: S1 already brings bs128 near the memory bound.
- Upside U (stream at 4.1 TB/s on top of all stages) would add about ×1.15-1.20. That is the remaining distance to the
  leader.

## 3. Staged build plan

Every stage follows the same rules:
- **Judge-checkable** with one lab check: an in-prepare paired A/B against the board kernels, FULL graph replays, cold L2
  (flush buffer > 60 MB), 3 synthetic seeds × 8 order-alternated rounds, judge-like routing.
- **Frozen** into a separate file without tuning code, then one exact-file check.
- **Board path kept** for every bucket the stage does not win, and a per-bucket self-test failure routes that bucket to
  the board path (lesson 6).
- Local gate before any check:
  - eager + graph at all scored, test and nearby sizes;
  - ≥100 judge-like replays per risky shape (fresh inputs, cold L2, reference check every replay);
  - duplicate experts;
  - compute-sanitizer racecheck/synccheck 0;
  - the sm_90 SASS audit: no predecessor-output load above ACQBULK or above the PX acquire spin; no .nc on inter or y.
- Pin winners to `h200/candidates/moe_w4a16/round9/` with a NOTE.md.

**S0 — probes. They ride on S1's lab check, no separate check.**
- (a) **PX-lite**: one persistent launch runs the board K1 task loop, a grid-wide completion counter, then the board K2
  task loop in the same CTAs (grid 264, registers = max of the two, minb 2). Paired against board FULL at buckets
  1/8/16/32. It measures how much of K2's ~6 µs constant fusion can recover, and it is a lower bound for S2. This is about
  80 lines over existing `phase_start`/`phase_loop`. It is not the C3 mega-kernel: the bodies are today's tuned R1
  kernels and there is no second barrier.
- (b) **Stream microbench** for U, weights only, at bs16 K1 bytes. Compare the board weights-only probe with:
  - plain `ld.global.v4` (no .nc / CONSTANT path);
  - a 2-stage-ahead register ring (DSS2, compute stripped);
  - per-warp contiguous 8 KB chunks;
  - the scale stream folded next to the codes.
  Question: does any pattern stream our packed weights at ≥4.0 TB/s?
- Decides: S2's go/no-go (PX-lite ≥2 µs FULL win at bs1/8/16) and whether U has a cheap lever.

**S1 — verify dequant-once W≤8 in today's 3-kernel structure** (buckets 128, 256; nearby 512/1024 A/B'd, kept if not worse)
- Build:
  - ADAPT width rule to 8; task body instantiations W ∈ {1,2,4,8}.
  - KS1×RBG8×RB1, minb 2; the xs ring sized for W.
  - Variants: (a) RB1 W≤8 register ring, (b) RB2 W≤4 cp.async weight ring, (c) KS2×RBG4×RB1.
  - ptxas -v on sm_90: ≤128 registers and 0 spills, or the variant is dropped. SASS ≤ 64 KB, or W ∈ {1,8} only.
- Local: correctness at forced W up to bs 64 (72 KB smem fits the local 99 KB limit at 1 CTA/SM), racecheck, graph
  replays. Configs above 99 KB are covered by the in-prepare self-test, plus `r15/ab_forcebs.py` on the rental.
- Judge A/B: FULL, K-alone and compute-only probes (the probe ratio measures R1's realization directly), plus the S0 probes.
- Adopt per bucket if FULL is better by ≥3% in both mean and median. Predicted bs128 −20..−37 µs, bs256 −43..−97 µs →
  1.80-1.88x.
- Checks: 1 lab + 1 exact.

**S2 — PX at decode buckets 1/8/16/32**
- Build: the PX kernel (2.1-2.3) with phase bodies = board K1/K2 shapes. K3' gets the slice sum and the counter reset.
- Axes: dynamic vs static claim; S2 ∈ {1, 2, 4}; cg inter via the xs ring vs ld.cg.
- Local (sm_120 runs all of it: mma.sync, cp.async, atomics; the grid adapts to the local SM count):
  - a forced-slow-producer test (`__nanosleep` injected into phase-1 tasks) to exercise the spin path;
  - a co-residency-violation test for the dynamic queue (grid > resident capacity), which must still finish;
  - 100+ judge-like replays at bs 1..64.
- SASS audit: no inter LDG/LDGSTS before the acquire loop exits.
- Judge A/B: PX vs board FULL vs PX-lite at 1/8/16/32. Adopt per bucket at ≥1.5% FULL.
- Predicted bs1 −3..−7, bs8/16/32 −2..−5 µs → +2.5..+6.5% geo.
- Checks: 1-2 lab + 1 exact.

**S3 — PX at verify buckets** (S1 task bodies inside PX)
- Judge A/B against the S1 table. Predicted −1..−5 µs per verify shape (+0.2..+1%).
- Checks: 1 lab + 1 exact (they can be merged with S2's exact check if both are ready).

**S4 — RS-wgmma engine for W ≥ 4 tasks** (sm_90a; the mma.sync S3 body stays in the file as the fallback)
- Prerequisite: a 20-minute rental block, which is R3's test.
- Judge A/B against S3 at 128/256 (+512/1024). An in-prepare self-test compares against the fp32 path; on failure the
  bucket goes to S3/board.
- Predicted bs256 −30..−60 µs (+3..+5% geo); bs128 ≈ 0.
- Checks: 1-2 lab + 1 exact.

**S5 / U — memory-side stream** (only if S0(b) or rental ncu names a ≥4.0 TB/s pattern) and a decode instruction diet
(only if ncu says the decode compute side is issue-bound; U2's −5% instructions did *not* pay, r14 C1).

Check budget: S1 (+S0) 2, S2 2-3, S3 1, S4 2-3 → 7-9 checks over about 2 days. That fits 10-25's 8 plus the following day.

## 4. The three riskiest assumptions and the cheapest test for each

**R1 (S1, about +6% of the predicted gain): dequant-once wide tasks stay at 16 warps/SM and realize ≥50% of the instruction
cut.**
- The ≥50% follows from the realization range used in 2.5 (0.40-0.90).
- Counter-evidence: a4both realized about 25% at 8 warps/SM. The model also mispredicted U2 (−5% instructions, no gain).
- If false, S1 gives ≤ −15 µs at bs256 and S1+S2 land near 1.85x.
- **Cheapest test:** ptxas -v of the W=8 RB1 body for sm_90 (free, local: registers ≤128, no spills). Then S1's single lab
  check: its compute-only probe ratio (new / board at bs256 K1) is the realization number, read directly.
- If realization < 0.4: skip to S4, which keeps the MMA issue off the warp's critical path.

**R2 (S2, about +4.5%): fusing K1 and K2 recovers most of K2's ~6 µs constant, and the acquire/cg-inter/partials cost
< 1.5 µs.**
- Counter-evidence: C3's cooperative mega-kernel (grid barriers, older bodies), best variant vs best 3-kernel FULL in the
  same run (304f643c, graph µs): bs1 41.5 vs 39.4 (+2.1), bs8 102.8 vs 93.0 (+9.8), bs16 136.6 vs 122.9 (+13.7),
  bs32 186.5 vs 168.0 (+18.5). Stream-K balancing of K2's last wave gained about 0 (r12 C4).
- The constant could also be per-task work rather than boundary cost. In that case fusion does not remove it.
- **Cheapest test:** the PX-lite probe (S0a) in S1's check, about 80 lines, no new task body. ≥2 µs FULL win at bs1/8/16 →
  build S2 (slice dataflow can only add overlap). A loss → compare its registers/smem/occupancy to the separate kernels
  before writing PX.

**R3 (S4, about +3%): RS-wgmma fed by our in-register dequant is correct with our fragment layout and makes bs256
memory-bound (≈1.05 × weights-only + 6 µs).**
- It is H200-only: the local sm_120 has no wgmma. The register-lifetime rules for async wgmma (wait_group before the A
  registers are reused) and the B descriptor layout of the xs ring are new.
- **Cheapest test:** 20 minutes on the rental:
  - (a) a standalone RS-wgmma microkernel m64n{8,16,32,64}k16 fed by our dequant of random NVFP4 tiles, checked against
    the mma.sync path;
  - (b) ncu of board bs256 K1 and of a4both: sm__inst_executed_pipe_tensor, issue-active, stall reasons. This tells
    whether verify is issue-bound (wgmma helps) or latency/tensor-bound;
  - (c) a W=8 task-loop timing, wgmma vs mma.sync.
- Without the rental: one judge lab check with the RS-wgmma variant behind an in-prepare self-test.

**Upside U (not in the predictions; 38% of the log-gap): why our weight stream stops at 3.5 TB/s marginal when the lab
reaches 4.2-4.4.**
- Ruled out by measurement: depth via cp.async/TMA, contiguous layouts, L2 prefetch.
- Open: the .nc/CONSTANT LSU path, the separate 256 B scale stream, per-task epilogue barriers, DRAM channel or partition
  balance.
- **Cheapest test:** S0(b) in S1's check, or rental ncu of the weights-only probe vs the Triton stream: dram__throughput,
  lts__t_sectors_srcunit_tex_op_read, l1tex__m_xbar2l1tex_read_bytes, long_scoreboard stalls.

## 5. Rejected or deprioritized (measured reason)

| idea | status | measured reason |
|---|---|---|
| TMA/bulk weight rings (BK per-warp, PT producer warp + 18 KB IL2 stages) | rejected | slower everywhere, weights-only included (r15 C1 fd2bb6de, C2 15b994d9) |
| Deeper cp.async rings at bs ≤ 32 | rejected | −5..−10% (r8 A); loads-only slower than the register ring (r14 C5) |
| Own-weight L2 prefetch, K1→W2 L2 prefetch, PL2 before the wait, .L2::256B, evict hints | rejected | +3..+13% or neutral (C4 f9f17633, r14 C2) |
| Grid-barrier mega-kernel | rejected | lost 2-19 µs at bs1-32 (C3 304f643c). Last-arriver fused combine: far slower (C5 c59ef1f5) |
| Stream-K / hybrid stream-K K2 | rejected | ≤0.5% (r12 C4); balance alone does not pay |
| IL/IL2 layouts, blocked task order, 16-warp CTAs, KS8×RB2 at bs16/32 | rejected | neutral or worse (r14 C3, r15 C2/C3/C5) |
| Lossless code/scale entropy coding | rejected | codes are near-uniform (about 6% at best); the decode is ALU work on an already latency-bound loop; held-out weights may not compress |
| FP16/FP8 activation paths | rejected | violate "BF16 stays BF16" or are not exact |
