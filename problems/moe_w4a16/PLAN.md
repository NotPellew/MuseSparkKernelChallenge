# muse_moe_w4a16: plan (PLAN stage, 0 of 4 checks used)

## Numbers that drive everything
- One expert = W13 (8192x4096 E2M1, 16 MiB, plus 2 MiB E4M3 scales) + W2 (4096x4096, 8 MiB, plus 1 MiB) = **28.31 MB**.
  Every scored shape is HBM-bound on the weights of the local experts it touches.
- Routing stats from 20 seeds of reference.generate_input (ep8/busiest), in `/tmp/moe_plan_scripts/route_stats.py`:

| shape | pairs | distinct experts | max tok/expert | SGL block_m | SGL blocks | weights read once | @4.3 TB/s |
|---|---|---|---|---|---|---|---|
| bs1   | 2.6   | 2.60  | 1     | 8  | 2.6  | 73.6 MB  | 17.1 µs |
| bs8   | 13.6  | 8.80  | 3.7   | 8  | 8.8  | 249 MB   | 57.9 µs |
| bs16  | 24.4  | 11.85 | 6.6   | 8  | 12.2 | 336 MB   | 78.0 µs |
| bs32  | 46.9  | 15.65 | 13.4  | 16 | 15.9 | 443 MB   | 103 µs |
| bs128 | 182.9 | 23.10 | 47.9  | 48 | 23.6 | 654 MB   | 152 µs |
| bs256 | 385.2 | 24.15 | 122.5 | 64 | 25.8 | 684 MB   | 159 µs |

  The tests include bs128 skewed: 3.8 distinct experts, 304 pairs, a hot expert with about 117 tokens.
- **Leaderboard calibration.** `value x speedup / 60` gives SGLang's geo-mean per-shape time, **about 224 µs** (5782 x 2.3259 / 60).
  The practical ideal (weights once at 4.3 TB/s, plus about 3 µs) has a geo-mean of about 80 µs, so the ceiling is about 2.8x.
  The leader's 2.33x means a geo-mean of about 96 µs, roughly 83% of ideal. A 3-kernel design at 85% bandwidth lands at about 95 µs, which is about 2.35x.

## SGLang baseline (baseline.py at a55ab7d), kernel sequence
1. `expert_map[local_ids]`: one index kernel.
2. moe_align_block_size with 257 buckets (EP adds the -1 bucket). For numel <= 64 (bs1, bs8) it is a single-CTA Triton `moe_align_small_numel` (its own comment says about 4 µs). Otherwise it is the CUDA `moe_align_block_size_kernel` plus `count_and_sort_expert_tokens_kernel` (2 kernels).
3. Marlin `moe_wna16_marlin_gemm` W13. This is a persistent grid of SMs x (up to 4). Work is striped over (moe_block, n_tile, k_tile) with an FP32 global reduce through locks. It re-reads an expert's full weights for every moe block of that expert. Dequant uses the bit trick `(q&0x80008000)|((q&0x70007000)>>6)`, and the global scale is folded into **bf16** (x2^119).
4. `silu_and_mul` (JIT, filtered by expert id).
5. Marlin W2.
6. `fused_post_expert_norm_weighted_sum`. **For tokens < 32 this is an eager torch path of about 14 kernels** (ge, zeros, where, float, float, mul, pow, mean, add, rsqrt, mul, mul, sum, to) over [bs,8,4096] fp32. From bs 32 up it is one Triton kernel.
- BLOCK_SIZE_M heuristic bug under EP: it uses `bs*8/32`, as if every route were local. So bs128 gets block 48 (1133 padded rows for 183 pairs, 6.2x waste) and bs256 gets block 64 (1651 rows for 385 pairs, 4.3x).
- Kernel counts: bs1 19, bs8 19, bs16 20, bs32 7, bs128 7, bs256 7.

Estimated composition. This is bottom-up and then scaled x1.39 to the 224 µs geo-mean; the in-prepare breakdown in check 1 will replace it:

| shape | small kernels | Marlin GEMMs | total (est.) |
|---|---|---|---|
| bs1   | 17 x ~2 µs = 34 (eager post-norm about 28) | 26-45 (about 2-3 TB/s plus stripe/lock overhead) | ~60-80 µs |
| bs8   | ~34 | 85-130 | ~120-165 µs |
| bs16  | ~36 | 110-170 | ~150-205 µs |
| bs32  | ~12 | 145-210 | ~160-225 µs |
| bs128 | ~12 | 230-370 (compute-bound: 114 GFLOP padded) | ~240-380 µs |
| bs256 | ~13 | 350-560 (166 GFLOP padded) | ~360-570 µs |

## Design v1: 3 CUDA kernels (load_inline, mma.sync m16n8k16; identical code on sm_90a and local sm_120a)
- **prepare (lossless repack, same bytes).**
  - Local experts 0-31. W13 row-blocks of 16 MMA rows = 8 gate + 8 up rows of the same features, so SwiGLU fuses in registers (c0,c1 hold gate, c2,c3 hold up).
  - The K axis is permuted inside each 32-chunk. Lane (g,tig) then owns physical k = 32c+8tig+[0..8), so the activation B-fragment is one 16-byte load per k32 per n8 token tile, with no shuffles. A lane's 8 elements stay inside one 16-element scale group.
  - Each lane's 8 codes per MMA step are packed into one 32-bit word in Marlin's nibble order. A 16-byte load covers 4 MMA steps, and a warp-load is 512 contiguous bytes. Layout is [expert][rowblock][k64][lane][16B].
  - Scales: per (rowblock, g, tig/2) one stream of 2 bytes per k32 (rows g and g+8). 4 KB per rowblock, the original size.
  - Global scales stay fp32 and are applied in the epilogue. Note Marlin rounds them to bf16; we do not.
- **Dequant (exact).**
  - Code to bf16 with the denormal trick (v x 2^-126).
  - Scale to bf16x2 {S,S} with S = sf x 2^118. The fast path is PRMT + IMAD (normal or zero scales; prepare zeroes the codes where sf = 0). A generic path (cvt.e4m3x2 to f16x2 to f32 to bf16) covers subnormal scales.
  - HMUL2 gives v·sf·2^-8, which is exact (at most 6 significant bits, normal range). The epilogue multiplies by gs x 2^8.
  - A brute-force search showed no rotation or shift tiling exists that would get this to 1 op per register (`/tmp/moe_plan_scripts/tiling*.py`). So the cost is about 3 ops per bf16x2; making the right shift an IMAD.HI moves it to the FMA pipe, about 1.0 ALU op per element.
  - ALU budget at 4.3 TB/s is about 29 elements/clk/SM. That puts the ALU pipe at roughly 55-75% busy, so the dequant has to stay lean.
- **K1: route + gemm1 + SwiGLU.**
  - Persistent grid, about SMs x 2 CTAs x 8 warps. Each CTA scans topk_ids into smem (counts via smem atomics, prefix sum, compact pair lists; order is irrelevant to the result).
  - The unit is one warp: (active expert, 16-row block, token tile of 8 or 16 tokens) over the full K. That is 512 units per expert-tile at 36 KB each.
  - Unit order is (expert, rb, tt) with tt fastest. Warp rank r = warp_in_cta·G + cta gets the contiguous unit range [rU/W, (r+1)U/W). This is SM-interleaved, so it balances even when U < W, and a hot expert's token tiles reuse the same 36 KB from L2 back to back.
  - Weights are LDG.128 straight to registers (nc, L1::no_allocate, L2 evict_first), prefetched D steps ahead. X rows come through L1. Fused epilogue: silu(g)·u to bf16 inter[t*8+s].
  - K1 also writes the routing table for K2 and K3, and zeroes the y rows when K2 uses a K split.
- **K2: gemm2.** Same engine over W2 (256 row-blocks per expert). B is the inter rows. Output is fp32 y (store, or red.global.add.v4 when KSPLIT2 > 1).
- **K3: combine.** Grid of bs CTAs. z = y·(1+w), the per-slot ssq computed in-CTA, then out = Σ g·z·rsqrt(mean z² + 1e-8) in bf16. Rows with no local slot get zeros.
- **Precision.** fp32 accumulation, inter in bf16 (as SGLang), y in fp32. The expected error is about 3e-3, against a tolerance of 1.5e-2.
- **Graph safety.** Static grids that depend on bs and config only. Device-side branching on routing is fine. No host syncs.
- **Fallbacks, picked in prepare.**
  - An in-prepare self-test runs K1-K3 against a torch fp32 dequant reference on synthetic routing.
  - If nvcc, the self-test, or an unsupported config/bs fails, use "Marlin-plus" when sglang imports: SGLang Marlin GEMMs, plus our fused route kernel, plus our fused post-norm/combine, with an EP-aware block_m.
  - Otherwise use the torch path, which is correct but slow.

## Ranked wins (biggest expected geo-mean gain first)
1. **W1, the fused 3-kernel W4A16 grouped GEMV-MMA pipeline above.**
   - It removes about 12-17 tiny kernels at bs ≤ 16, the align/index kernels, block-padding waste and per-block weight re-reads.
   - It streams each touched expert once at about 85% of 4.3 TB/s.
   - Expected 1.0 to about 2.0-2.35x geo. Per shape, against the calibrated baseline: bs1 about 3x, bs8/16 about 2.1-2.3x, bs32 about 1.8x, bs128 about 2.0x, bs256 about 2.6x.
   - Correctness is testable locally; performance needs Hopper.
2. **W2, launch and tail removal.**
   - Option A is PDL chaining K1 to K2 to K3, with K2 issuing its first W2 loads before griddepcontrol.wait.
   - Option B is one persistent megakernel with per-expert dataflow counters (gemm2 units wait on that expert's gemm1 count, combine waits on all gemm2) and self-resetting counters. It needs all CTAs co-resident, with the grid sized from occupancy.
   - Saves about 3-5 µs per call: bs1 +15-20%, bs8/16 +4-6%, the rest about 2%. Geo +5-7%.
   - Correctness is local; the gain needs Hopper.
3. **W3, per-shape config sweep plus a lean dequant.**
   - Sweep prefetch depth D, warps per CTA, CTAs per SM, token-tile cap 8 or 16, and KSPLIT2 from 1 to 4.
   - Dequant variants: SHF vs IMAD.HI, and the PRMT+IMAD scale conversion.
   - +5-15% where ALU- or latency-bound, likely bs8-32 and bs1's K2. Needs Hopper.
4. **W4, a hot-expert path for bs128/256** (and the skewed test).
   - Options: RB=2 register blocking, so 32 rows per warp share the B loads and L1 traffic halves; cost-weighted unit split (an L2-hit re-read unit costs less than a DRAM unit); or NT=4 with X staged in smem plus ldmatrix.
   - +5-12% on bs128/256, about +2-4% geo. Needs Hopper.
5. **W5, Marlin-plus insurance and upstream patch.**
   - Use the Triton post-norm for all token counts (or our fused kernel), an EP-aware BLOCK_SIZE_M (divide by the global expert count), and a fused expert_map plus align.
   - About 1.3-1.5x on its own. It is the fallback and a trivially upstreamable SGLang fix.

## Check plan (cap 4; the queue takes 30-50 min; each check batches per-shape-separable items)
- **C1, breadth and calibration.** This is W1 with W3's sweep running inside prepare (TUNE=True), plus diagnostics.
  - prepare: repack, compile (print each kernel's regs and spills via cudaFuncGetAttributes), self-test errors.
  - Calibration: empty graph, plus pure-read graphs of 74, 250 and 684 MB, to get the real peak under cold L2.
  - SGLang breakdown per scored bs, if sglang imports: (index+align), Marlin g1, silu, Marlin g2, post-norm and total, each as its own graph.
  - Marlin-plus candidates with block_m 8 and 16.
  - Our K1, K2, K3 config grid on 3 synthetic routings per bs (a Student-t popularity clone, ep8 busiest). Cold L2 before each replay (512 MB read), median of 15.
  - Pick per-bs winners. Keep the printed table under 12 KB.
  - What it tells us: judge speedup per shape, bandwidth efficiency per kernel per shape, the SGLang composition, and the best configs.
- **C2, fusion and hot path.** Freeze C1's winners as defaults. Add W2 (PDL chain AND megakernel, both swept per bs) and W4 (RB=2, cost-weighted split) as sweep alternatives. The sweep picks per bs, so each feature's effect is separable per shape in the printed table.
- **C3, freeze.** TUNE=False with the C2 table (like dev/cand_v2_fixed.py), so it is clean and fast to run. Confirms judge numbers and CI. This candidate becomes submission.py (after backing up submission_starter.py).
- **C4, reserve.** Either a fix if C3 regresses or fails a test, or one final independent micro-opt batch from the C2 table.
- **Gate for every check.** Locally: harness_local `--shapes all --seeds 3` all PASS; nvcc -arch=sm_90a compiles without spills; the kernel_fn graph captures; prepare stays under 200 s on a cold cache.

## Local workflow (correctness only; always `flock /tmp/okc_gpu.lock`, under 5 min)
- `harness_local.py <cand> --shapes tests|scored|nearby|all --seeds N`. It builds 32-expert weights (about 0.9 GB instead of 7.2 GB) and checks with reference.check_implementation.
- Dequant unit test: all 256 bytes x all 256 scale bytes against nvfp4.dequantize, which must match exactly.
- K1 and K2 against a torch fp32 per-expert reference at bs {1, 4, 16, 33, 128 skewed, 257, 512}.
- Compile env: `CUDA_HOME=/usr/local/cuda-13.4`, `-arch=sm_120a` locally, and `-arch=sm_90a` as a compile-only check.

## H200 battery: `problems/moe_w4a16/h200_battery.py` (standalone; for the one rented hour, only if checks stall)
- Runs the same `sweep()` function as prepare, with full 256-expert weights from reference.generate_weights.
- Correctness on tests, scored and nearby shapes.
- Judge-like paired timing of the candidate against baseline.py's kernel_fn (graph replay, cold L2, alternating order). This gives speedups without spending checks.
- ncu: K1, K2 and the megakernel at bs1/16/256 (dram throughput, alu/fma pipe use, issue stalls: long_scoreboard and lg_throttle, l1tex throughput, regs and spills).
- nsys of the SGLang baseline per shape.
- Exactness of the bf16 subnormal HMUL2 trick on sm_90.
- PDL-in-graph behaviour.
- Experiments: wgmma (A from registers) hot-expert path, TMA bulk weight loads, L2 prefetch of W2 during the K1 tail.

## Risks
- nvcc/ninja on the judge: SGLang itself JIT-compiles Marlin there, so likely fine. If not, fall back to Marlin-plus.
- ALU-bound dequant on H200: sweep the variants, and the battery's ncu will show it.
- Imbalance at bs256 with the hot expert: W4.
- Megakernel deadlock if CTAs are not co-resident: size the grid from occupancy, and keep the 3-kernel path in the sweep.
- Compile time with many template variants: keep it to 3-4 instantiations per kernel.
