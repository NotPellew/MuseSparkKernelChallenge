# muse_moe: NVFP4 (W4A16) routed experts for Muse Spark, EP8 rank (32 of 256 experts), Hopper

Upstream-packaging of our MoE kernels from the Open Kernel Challenge "Muse Spark Open" (`muse_moe_w4a16`). Source of truth is the
board file `problems/moe_w4a16/cand_r18_fb.py` (md5 `4b2445a9862b8419286579a73a1b12b5`; check `e5a844c557104e52`: **1.900x**; scored run
`388ba81ab5f941aa`: **1.912x** [1.883, 1.940] over SGLang's Marlin MoE path, 5/5 tests; SGLang commit
`a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f`). This directory is **not a submission**: it holds the kernels of that file with the lab variants and
dead code removed, a small Python module (repack at load, one entry point, a readable dispatch table, a fallback hook), tests, and the evidence
that the cleaned kernels are the kernels that were measured.

**Status (2026-10-27).** 14 GEMM kernels (K1/K2 instances) + the combine kernel (K3) in one header. **All 15 sm_90 kernels are byte-identical (SASS text and
128-bit encodings) to the kernels the judge ran** (`load_inline` builds and plain `nvcc` builds; the board targets **sm_90, not sm_90a**). Locally
(RTX 5070 Ti, sm_120): 199 cases pass (`test_correctness.py --set all`: the 5 judge tests, 6 scored shapes, dispatch boundaries, adversarial routings, every kernel pair forced, bs 1100 / 2049 chunked, a subnormal-scale bank, fallback / error path, two streams), 470 fresh-input graph replays, worst relative L2 error 2.65e-03 (limit 1.5e-2); output of 94/94 same-kernel shapes bit-identical to the board file's kernels (second input draw 94/94); DFL poison test 0 poisoned in 1350 + 1350 runs, controls poisoned 1347/1350 and 1290/1350; sanitizers clean. **Nothing here has been executed on an sm_90 GPU** (the judge ran the board file, whose SASS this package reproduces;
the host launchers and Python glue are new and ran on sm_120 only). Read sections 6 and 7 before relying on a number.

## 1. Contents

```
README.md                         this file
csrc/
  moe_w4a16.cuh                   device code: K1/K2 (gemm_kernel), K3 (combine_kernel), routing, DFL release/acquire; torch-free
  moe_w4a16_ext.cu                the 14 instantiations (VARIANTS), smem sizes, launchers (k1 / k2 / k3), pybind module
muse_moe/
  dispatch.py                     the per-batch-size dispatch table as data + bucket_of(): pure python (CPU-testable)
  ops.py                          MoeWeights (repack once), Workspace (DFL counters), MuseMoE (plan, launch K1 -> K2 -> K3, fall back)
  repack.py                       lossless NVFP4 re-layout (POS13) and the scale-format check
  build.py                        load_inline build of csrc/ with the board file's flags (sm_90 on H100/H200)
  fallback.py                     SGLang's Marlin path (port of baseline.py) for everything the table does not cover
tests/
  test_correctness.py             reference.check_implementation: judge tests, scored shapes, dispatch boundaries, adversarial routings,
                                  every kernel pair forced, subnormal-scale bank, fallback + L1 error path, two streams (L2); eager + fresh-input graph replays
  test_identity.py                bit-identity of repack and outputs vs the board file's module (imported and prepared as the judge does)
  test_dispatch_vs_board.py       CPU: bucket_of == the board's _pick for bs 1..8192 and TABLE == the board's DEFAULTS
  test_repack.py                  the repack is a lossless permutation; dequant13 decodes it exactly (independent numpy inverse)
  test_dfl_poison.py, run_poison.sh   slow-producer NaN-poison test of the DFL protocol + NOPOLL / NOBAR negative controls
  sanitizer_driver.py, run_sanitizer.sh, san_control.cu   compute-sanitizer memcheck / synccheck / racecheck + positive controls
  common.py                       32-expert bank, routings, check wrappers, variant parsing (the only place that imports reference.py)
  run_all.sh                      runs everything above and writes evidence/
tools/
  extract_board_sources.py        the exact CUDA source the judge compiled (ast; the board file is not executed)
  sass_compare.py, run_sass_compare.sh, pairs_moe.txt   per-kernel SASS comparison (load_inline and plain nvcc builds), 15 pairs
  dfl_sass_check.py               static check of the release / acquire / PDL ordering in the SASS (CFG dataflow)
  regs_vs_judge.py                registers / stack of every kernel vs the judge's "[regs]" line
  prebuild.py, build_and_dump.py  CPU-only cross-build + resource usage; per-kernel SASS line counts of one source
evidence/                         raw outputs of the runs quoted below
```

Only `tests/` import the problem's `reference.py` / `checks.py`; the package never does.

Quick start (`w13` uint8 `[E, 8192, 2048]`, `w13_sf` e4m3 `[E, 8192, 256]`, `w13_gs` fp32 `[E]`, `w2` uint8 `[E, 4096, 2048]`, `w2_sf` e4m3 `[E, 4096, 256]`,
`w2_gs` fp32 `[E]`, `post_norm_w` bf16 `[4096]`, E <= 32 local experts):

```python
from muse_moe import MoeWeights, MuseMoE, Workspace
w = MoeWeights.from_nvfp4(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w, local_start=0)   # repack once, at load time
ws = Workspace(device)                                   # 32 release counters: one per STREAM (all layers on the stream share it)
moe = MuseMoE(w, fallback=sglang_marlin_path, workspace=ws)     # fallback: muse_moe.fallback.SglangMarlinFallback(...) or SGLang's own path
                                                         # JIT-builds csrc/ (once per process), warms the host-side queries
out = moe(hidden_states, topk_ids, topk_weights)         # bf16 [bs, 4096]; CUDA-graph capturable
```

## Deviations from the board file

**Device code: none in what executes.** The 15 shipped kernels have SASS identical to the board build's (section 6). The source differs by removed lab variants and dead code, template parameters that were constant
(the board packed `XR`, `PW`, `DFL` and the weight-ring flavour into one `dss` integer), names, comments, and the `MOE_TEST_*` hooks / `MOE_ARG_PDL` / `MOE_ARG_DFLOW` macros (compiled out / expanding to the fields).
**Host side (all of it new code):**

1. **L1 - zero the counters in the error path** (reviews r17fe / r18fb "L1", Kimi r18 "Low"; the board's `_validate_table` except branch left K1's releases behind): `MuseMoE._chain` catches an exception between K1 and K3, synchronises and
   zeroes the workspace counters, re-raises (`Workspace.reset`; skipped while a graph is being captured). Tested, with a negative control showing the counters stay dirty without it (`test_correctness.py --set fallback`).
2. **L2 - one counter buffer per stream / instance** (reviews "L2"): the 32 release counters live in a `Workspace` that the caller creates per stream and passes to every `MuseMoE` on that stream (default: one private to the instance);
   the board kept one buffer in the module state. Tested with two streams (`--set streams`).
3. `dflow` is passed as 1 (the board passed 17 = "dataflow + lazy flush"); the shipped kernels only test it against zero. Outputs are bit-identical (`test_identity.py`).
4. Non-DFL kernels (bs 1, portable, generic-scale) get no counter buffer and K3 no reset request; the board passed the all-zero buffer in the generic-scale case. No effect on outputs.
5. No `prepare()` machinery. The board's `prepare` built the extension, self-tested every bucket against an FP32 torch path, graph-validated every bucket and fell back (DF-off table -> `fallback3` -> Marlin -> torch) on failure.
   Here the tests do that offline; at run time a failed build or an unsupported input goes to `fallback`, and `MuseMoE(dataflow=False)` is the manual kill switch for the DFL protocol (the same kernels with the flag off; the board's DF-off table
   `DEFAULTS_BOARD`, 11 more kernels, is not shipped). A K1 launch with the programmatic attribute is not offered.
6. `MoeWeights.from_nvfp4` takes the local experts' tensors in checkpoint layout and any `local_start` (the board sliced experts [0, 32) out of the full 256-expert bank).

## 2. What the kernels do, and why they are faster than SGLang's Marlin path

### 2.1 The baseline and the contract

SGLang's Muse Spark expert path (`MuseSpark1xFp4Experts._forward_marlin`, see `problems/moe_w4a16/baseline.py`) runs, after the pre-expert norm:
`moe_align_block_size` (sort the (token, expert) pairs by expert into blocks of 8..64) -> `moe_wna16_marlin_gemm` (W13, FP32 reduce) -> `silu_and_mul`
over `[pairs, 8192]` -> `moe_wna16_marlin_gemm` (W2) -> Triton `fused_post_expert_norm_weighted_sum`. One call here replaces all of it:

```
for each (token t, slot s) with expert e = ids[t, s] local:                                 # at most 32 of the 256 experts
    h = x[t] @ dequant(W13[e])^T          # [gate | up], 8192 rows;  dequant: NVFP4 e2m1 * E4M3 block scale (16) * FP32 tensor scale
    inter = silu(h[:4096]) * h[4096:]     # rounded to BF16, like SGLang's cache2
    y = inter @ dequant(W2[e])^T          # 4096 rows, FP32 accumulation, y kept in FP32
out[t] = sum over t's distinct local experts of  topk_weight * rmsnorm((1 + w) * y)   (bf16; tokens without a local expert: zeros)
```

Precision (the task's rules: NVFP4 weights stay NVFP4, activations BF16 wherever SGLang keeps BF16): weights are the checkpoint's 4-bit codes
(re-ordered, never widened), `inter` is BF16 as in SGLang, `y` and every accumulation are FP32, the norm weight stays BF16 with `1 + w` formed in FP32,
the output is BF16. Local relative L2 error against the FP32 reference is about 2.5e-3 (limit 1.5e-2).

### 2.2 K1 and K2: grouped GEMMs with in-kernel routing (`csrc/moe_w4a16.cuh`)

K1 (W13 + SwiGLU) and K2 (W2) are one kernel template (`gemm_kernel`, GATED = K1). Decode-sized MoE is a weight-streaming problem (a touched expert is 18.9 MB of
W13 + 9.4 MB of W2, 11.7 touched experts at bs 16) that is also close to compute-bound for the dequant at bs >= 32, so the design tries to keep HBM busy with
the fewest instructions per weight word:

* **Routing inside every CTA.** Each CTA reads `topk_ids` (<= 8K ints), builds per-expert token lists, a prefix sum and the task list in shared memory
  (`build_routing`, deterministic, identical in all CTAs). No separate align kernel, no sorted-id / block-expert buffers, no host sync, nothing padded to
  a block size. A *task* = (expert, tile of up to 8 x NT8 tokens, group of 16-row weight blocks); the persistent grid (132 SMs x 1-3 CTAs per SM) strides over tasks.
* **Weights go HBM -> registers -> tensor cores.** 8 warps per CTA, each warp owns RB 16-row blocks of a K slice (KS slices per CTA, reduced through shared memory).
  16-byte `ld.global.nc.L1::no_allocate` loads, one k256 super-step ahead in a register ring (DSS = 1); the pre-ordered fragment layout makes each lane's 16 bytes the
  A-fragment words of four consecutive k16 MMAs. The activations (the B operand, <= 32 tokens) are staged through a two-slot shared-memory ring (`cp.async`).
  `mma.sync.m16n8k16` bf16, FP32 accumulate. Shared-memory weight rings (cp.async, TMA, a producer warp), interleaved layouts and L2-hint / L2-prefetch variants were all tried and refuted (cp.async rings lost 5-10% at bs <= 32; NOTES r8 A, r14 C5, `DESIGN_r9.md` row i).
* **Cheap dequant (POS13, `dequant13`).** The repack places the 4-bit codes so that four BF16 fragment registers come from 9 integer instructions per 8 codes
  (the previous layout needed 11, Marlin's FP4 converter 14 per 8 codes - our reading of Marlin's `dequant.h`, `DESIGN_r9_prior-art.md`); the E4M3 block scale is
  built with one PRMT + IMAD and applied with HMUL2. Measured on the judge: -2.0% at bs 16 / 32, -3.2% at bs 128 (r18c).
* **Tile width follows the expert's load** (`ADAPT`): an expert with <= 8 routed tokens runs an 8-token tile, with 9-16 a 16-token tile ("a2"), with 17+ up to 32 tokens ("a4").
  Weights are dequantised once per tile, so hot experts at verify sizes are not re-dequantised per 8 tokens ("dequant-once"). The a4 K1 uses 221 registers (1 CTA/SM).
* **SwiGLU fused in K1's epilogue.** W13 rows are interleaved in 16-row blocks (8 gate rows + the matching 8 up rows), so one thread holds both accumulators of a pair
  and writes only `inter` (BF16, `[pairs, 4096]`) - SGLang writes `[pairs, 8192]` and runs a separate `silu_and_mul`.

### 2.3 K3: combine (`combine_kernel`)

One CTA per token (512 threads x 8 elements): loads the token's <= 8 `y` rows (FP32), applies `(1 + w)`, RMSNorm per slot (eps 1e-8), weights by the routing weight
(a local expert repeated in a token's slots has one `y` row; its gate weights are summed) and writes BF16. It is PDL-launched behind K2 and issues all `y` loads right after
`griddepcontrol.wait` (an early version let the compiler hoist them above the wait: round 8, root cause of a ~1.0x check; hence the `asm volatile` loads).

### 2.4 The DFL dataflow (K1 releases, K2 acquire-polls, K3 resets)

Three kernels PDL-chained (K1 without PDL, K2 and K3 with). Plain PDL lets K2 *start* in K1's tail but K2 then waits (`griddepcontrol.wait`) for ALL of K1. At verify sizes
K1's tail is long (the last K1 CTA ends 24-47 us after the first 10% of the CTAs at bs 256, 18-25 us at bs 128: `DESIGN_r9.md` row h), at decode sizes K2's first weight fetch is exposed. DFL replaces the wait by per-expert counters:

* **Release (K1).** Each CTA keeps, in shared memory, how many of its tasks belong to each expert. In its last FL tasks (FL = 2, or 3 from bs 65) it runs
  `__syncthreads(); warp 0: fence.acq_rel.gpu; red.relaxed.gpu.add rdy[e] += n_e` for the tasks finished so far ("lazy flush"): one fence per flush instead of one per task, and every
  task is released exactly once (flush 0 releases tasks 0..t_first, flush k releases task t_first + k). `rdy[e]` ends at exactly the number of K1 tasks of expert e.
* **Acquire (K2).** K2 never executes `griddepcontrol.wait`. Before it first reads the `inter` rows of a task, every lane polls `rdy[e]` (`ld.acquire.gpu`, `nanosleep`
  spin, acquire) until it equals the K1 task count of e, which K2 recomputes from its own routing and K1's tiling (`k1_need`). K2 reads `inter` only through `cp.async` after that acquire
  (the acquire's `CCTL.IVALL` drops stale L1 lines); the weights are independent of K1 and are fetched before the poll.
* **Reset (K3).** K3's first CTA zeroes `rdy` after its own `griddepcontrol.wait`, i.e. after K2 completed. The next call's K1 is not PDL-launched, so it starts after K3.
* **Forward progress.** K1 executes `griddepcontrol.launch_dependents` as its first instruction (before any early return) and waits on nothing. A dependent grid launches only after every CTA
  of the primary grid has executed the trigger or exited, so all K1 CTAs are resident or done before the first K2 CTA exists; K2 CTAs only wait for CTAs that are already running. This
  holds at any occupancy and needs no co-residency assumption. A polling CTA only ever waits for CTAs of its own chain, so chains on different streams cannot deadlock each other.
* **Counter contract.** `rdy` is zero between calls. An aborted chain (exception between K1 and K3) leaves K1's releases behind: `MuseMoE` synchronises and zeroes the counters in that
  case (**L1**). One counter buffer serves one stream: **L2**, a `Workspace` per stream.
* Measured effect: in the in-prepare paired lab (r17d, graph replay, cold L2, same K1/K2 kernels) plain PDL -> DFL2 is 112.3 -> 111.5 us at bs 16 and 146.4 -> 143.3 us at bs 32; on the judge
  the step r15_f1 (plain PDL) -> r17_fe (DFL at buckets 8-128, DFL + the dequant-once K1 at 256 / 512) was 1.741x -> 1.779x scored, by shape +2.5% at bs 16 / 32, +3.5% at bs 128, +4-7% at bs 256
  (`PRESUBMIT_opus_r17fe.md` section 7; NOTES "bs16 / bs32 time budget" and "Round 10").

### 2.5 Per-shape results (judge, H200; `problems/moe_w4a16/profiles/cand_r18_fb.388ba81ab5f941aa.txt`)

Times are per step in microseconds with the judge's fixed graph-replay cost (about 4 us) already subtracted from both sides; "floor" is the task's bound (weights at 4.8 TB/s or
math at 989 TFLOP/s, whichever is longer, counting the experts touched at 75% of the mean distinct experts of the judge's routing). All six loads have weight 60 and count equally in the geometric mean.

| load | shape | SGLang (Marlin) | ours | speedup | floor | ours / floor | SGLang / floor |
|---|---|---:|---:|---:|---:|---:|---:|
| decode 1 | bs 1 | 79.76 | 34.57 | **2.307x** | 11.42 | 3.03 | 6.98 |
| decode 16 | bs 16 | 186.58 | 102.97 | **1.812x** | 52.52 | 1.96 | 3.55 |
| decode 32 | bs 32 | 213.44 | 137.98 | **1.547x** | 70.76 | 1.95 | 3.02 |
| verify 1 | bs 8 | 150.32 | 79.15 | **1.899x** | 37.32 | 2.12 | 4.03 |
| verify 16 | bs 128 | 458.94 | 217.50 | **2.110x** | 101.34 | 2.15 | 4.53 |
| verify 32 | bs 256 | 625.41 | 332.15 | **1.883x** | 108.94 | 3.05 | 5.74 |
| geometric mean | | | | **1.912x** [1.883, 1.940] | | | |

Where the time goes (judge profile, GPU time per kernel; K2 and K3 overlap their predecessors through PDL / DFL, so the rows add up to more than the total):
bs 1: K1 22.8, K2 13.2, K3 4.3 (busy 38.4); bs 16: 76.4 / 44.3 / 12.5 (123.2); bs 32: 84.0 / 44.6 / 11.9 (131.3); bs 8: 34.8 / 21.5 / 9.4 (58.8);
bs 128: 155.3 / 92.3 / 30.5 (251.2); bs 256: 198.0 / 105.4 / 18.8 (309.2). At bs 16 the weights-only probe of K1 streams at 3.56 TB/s; the
DRAM floor at 3.6 TB/s plus launch costs is about 96.8 / 128 us at bs 16 / 32 against 102.96 / 135.05 measured in check e5a844c5 (102.97 / 137.98 in the scored run; gap about 6%), i.e. the decode shapes are close to what this kernel structure can do;
the shapes with the most left (bs 1: launch/latency bound; bs 256: compute-bound dequant, 3.05x the floor) are listed in section 7.

## 3. Requirements

* **GPU / toolchain:** Hopper (sm_90): tuned and measured on an H200 (132 SMs, 227 KB dynamic shared memory per block, HBM3e). The build is `-gencode=arch=compute_90,code=sm_90`
  (no sm_90a feature is used: `mma.sync`, `cp.async`, `griddepcontrol`, `red`/`fence` with gpu scope). nvcc 13.x, `-std=c++20`; the register and stack counts the judge printed for its build (`[regs]` line of the scored run) equal those of the local nvcc 13.4
  build for all 14 GEMM kernels (`evidence/regs_vs_judge.txt`). The code also compiles for other architectures (sm_120 is what the tests ran on) but is not tuned for them.
* **Model:** hidden width H = 4096 and expert width I = 4096 (both GEMMs have K = 4096; W13 has 2I = 8192 rows, gate rows first, W2 has 4096 rows), top-k = 8, 256 routed experts, **at most 32 local
  experts per rank** (EP8 = 32; `lcount` lanes of a warp are used for the per-expert scan), contiguous global ids `[local_start, local_start + E)`. `topk_ids` int (global ids; non-local, negative
  and duplicated ids within a token are handled), `topk_weights` fp32, `hidden_states` bf16 `[bs, 4096]`, any bs >= 0 (bs > 1024 runs as 1024-token chunks).
* **Weights:** NVFP4 exactly as the checkpoint / `nvfp4.py`: uint8 with two E2M1 codes per byte (low nibble first), E4M3 block scale per 16 values, FP32 tensor scale per expert
  (shared by gate and up, as SGLang's Marlin path), `post_norm_w` bf16 applied as `1 + w`. Block-scale bytes outside {0, positive normal E4M3} (subnormals, negative, NaN) are detected at repack and
  routed to the generic-scale kernels (`k1_genscale` / `k2_genscale`), which are correct for any byte (tested) but were never timed.
* **Memory:** the repacked bank is the same size as the checkpoint's local experts (~28 MB per expert: 16.8 + 8.4 MB codes, 3.1 MB scales). Per call: `inter` bf16 + `y` fp32 + `out` =
  `bs * 8 * 4096 * 6 + bs * 8192` bytes (torch allocator, graph-safe). Dynamic shared memory per CTA: 80 KB (a2 kernels) to 129 KB (a4 K1) at bs 1024; the host falls back to the portable pair if a
  table entry does not fit the device (never on H100/H200).

## 4. Dispatch rules and their measured basis (`muse_moe/dispatch.py`)

`bucket_of(bs)` = the log-nearest of {1, 4, 8, 16, 32, 128, 256, 512, 1024}, ties to the smaller (bs 1-2 -> 1, 3-5 -> 4, 6-11 -> 8, 12-22 -> 16, 23-64 -> 32, 65-181 -> 128, 182-362 -> 256,
363-724 -> 512, >= 725 -> 1024). `tests/test_dispatch_vs_board.py` shows it equals the board's `_pick` for bs 1..8192 and that the table below equals the board's `DEFAULTS`.
Variant names: `ks` = K-slices per CTA, `rb` = 16-row blocks per warp, `nt1` = 8-token tiles, `a2` / `a4` = adaptive tiles of up to 16 / 32 tokens, `dfl` = dataflow build.

| bs | K1 | K2 | CTAs/SM K1 / K2 | dataflow | measured basis |
|---|---|---|---|---|---|
| 1-2 | `k1_ks8_rb2_nt1` | `k2_ks4_rb1_nt1` | 2 / 3 | plain PDL | Scored bs 1: 2.307x (34.6 us). C3 sweep winners (K1 KS8, K2 KS4 RB1 at 3 CTAs/SM). DFL was adopted for bucket 8 and up (r17 labs), bs 1 keeps the plain-PDL pair. A KS8xRB2 K2 measured faster in prepare (-0.5..-0.8 us, four times) and **slower on the judge** (+2.4 us, twice; its 264-CTA grid needs two waves): refuted. |
| 3-5 | `k1_ks4_rb2_nt1_dfl` | `k2_ks4_rb2_nt1_dfl` | 2 / 2 | DFL, FL 2 | The previous bucket-8 entry. r18b H11: at bs 4 it ties the newer bs-8 entry (62.77 vs 63.09 us); interpolated for bs 3, 5. |
| 6-11 | `k1_ks2_rb2_nt1_dfl` | `k2_ks4_rb2_nt1_dfl` | 2 / 2 | DFL, FL 2 | Scored bs 8: 1.899x. K1 KS2 beat KS4 by 1.0 and 1.4 us (mean of paired FULL, two labs: r17f, r18a); at bs 11 the new entry beats the old by 1.1 us. |
| 12-22 | `k1_ks4_rb2_nt1_dfl` | `k2_ks2_rb2_nt1_dfl` | 2 / 2 | DFL, FL 2 | Scored bs 16: 1.812x. Refuted alternatives: K2 KS4 (+2.5 us), K1 a2 at KS4 (+6.6), K2 at 1 CTA/SM (+20.8), K1 RB1 at 3 CTAs/SM (+7.6..+9.9). |
| 23-64 | `k1_ks2_rb2_a2_dfl` | `k2_ks2_rb2_a2_dfl` | 2 / 2 | DFL, FL 2 | Scored bs 32: 1.547x. Adaptive 16-token tiles: -3.9 / -4.7 us (-2.6%) at bs 32, -9.4 / -7.7 at bs 48, -8.4 / -5.6 at bs 64, tie at bs 24 (r18a). FL1 loses (+2.2 / +4.3 us), FL3 = FL2 within 0.6 us. |
| 65-181 | `k1_ks2_rb2_a2_dfl` | `k2_ks2_rb2_a2_dfl` | 2 / 2 | DFL, FL 3 | Scored bs 128: 2.110x. a2 + FL3: -16.9 / -17.2 us (-6.6%) at bs 128 (mean / median; again -17.8 / -18.3), -17.7 at bs 96, -13.7 at bs 160 (r17f, r18a). The a4 K1 loses here (+4.5 us at bs 128, +3.5 at bs 96). |
| 182-1024 (and chunks) | `k1_ks2_rb2_a4_dfl` | `k2_ks2_rb2_nt2_dfl` | 1 / 2 | DFL, FL 3 | Scored bs 256: 1.883x. The dequant-once K1 (a4) + DFL3 vs the previous per-bucket configs: -11.7 / -10.4 us at bs 256, -7.4 / -5.6 at 192, -22.0 at 384, -38.3 / -38.8 (-7%) at 512, -36.1 at 600, -58.6 / -60.4 (-8% / -6.3%) at 800 / 1024 (again -65 / -67). An a2 K2 behind it ties (< 1% at 192-256). |
| fallbacks | `k1_portable` / `k1_genscale` | `k2_portable` / `k2_genscale` | 3 / 3 | none | `portable`: fits any shared-memory size (x in registers); used if a table entry does not fit the device (this card above bs 34 for the a4 K1). `genscale`: any E4M3 scale byte. Neither is timed or tuned. |

Which sizes were actually timed on the H200: the six scored shapes (1, 8, 16, 32, 128, 256) and, in labs, 4, 11-12, 24, 48, 64, 96, 160, 192, 300, 384, 512, 600, 800, 1024 (NOTES r17f / r18a-d); the judge's tests (4, 33, 128 skewed, 257) ran there as
correctness checks. Everything else takes the nearest bucket's entry (interpolated). No nearby shape is known to lose to SGLang; the one regression r17_fe showed against its predecessor (bs 48, +1.1-1.3 us) was reversed by the 16-token tiles of r18 (-9.4 us at bs 48).

## 5. Correctness evidence

**For the kernels as they ran on the H200 (the board file; every timed judge call is checked against the reference):**
* Judge: 5/5 tests and the 6 scored shapes pass in check `e5a844c5` and in the scored run `388ba81a` (no fallback line in the prepare log: every bucket ran its table entry).
* Reviews of the board file, each CLEAN (`problems/moe_w4a16/PRESUBMIT_opus_r17fe.md`, `PRESUBMIT_opus_r18fb.md`, `dev/research/kimi_presubmit_moe_r17_fe.md`, `kimi_presubmit_moe_r18_fb.md`):
  POS13 repack lossless on all 64 real matrices (201,326,592 words, 0 fragment mismatches; scales recovered exactly); DFL release counts exact in 8,166 + 3,448 modelled task distributions;
  release / acquire order verified in the sm_90 SASS of every DFL kernel (path-sensitive for K2); slow-producer poison: 0 poisoned in Kimi's 294 runs and in Opus' runs (26 sizes x 5 normal routings, plus skewed, hot1, all8 and dup routings),
  NOPOLL control 25/25 poisoned (both reviewers), NOBAR control 20/20 (Opus) and 25/25 (Kimi); fresh-input cold-L2 graph replays with `reference.check_implementation` on every one and zero counters after each
  (Opus 1,356, Kimi 484); racecheck / synccheck / memcheck clean, with positive controls.

**What this package adds (all outputs in `evidence/`, run on the local RTX 5070 Ti = sm_120):**
* **Correctness against the reference** - `tests/test_correctness.py --set all` (`evidence/test_correctness_all.log`): **199 cases pass (0 failures)**; each shape is checked with `reference.check_implementation` (the judge's check:
  relative L2 <= 1.5% overall, <= 5x per row, no NaN/Inf; the no-local routing must be exactly zero) eagerly, then captured once in a CUDA graph and **replayed on fresh draws of the input after a cold-L2 read** (470 reference-checked graph replays in the log; counters required zero after every call).
  Sets: the 5 judge tests; the 6 scored shapes; one size on each side of every dispatch boundary (bs 2-1024, normal + skewed); adversarial routings (one hot expert, 4 hot, all 8 tokens on experts 0-7, one local pair, no local pair, duplicated expert) at bs 1 / 8 / 33 / 129 / 257;
  bs 1100 and 2049 (1024-token chunks + tail); **every kernel pair of the package forced** onto sizes where it fits the card (84 forced runs; 12 skipped because the a4 pair does not fit the card's shared memory above bs 34 - judge-only);
  a bank with random subnormal / negative / any-exponent block scales (the repack detects it, the generic-scale kernels reproduce the reference; **negative control:** the fast-scale kernels on that bank produce NaN/Inf and fail the check);
  the `dataflow=False` switch; the fallback plumbing; the L1 error path (counters zero after an aborted chain, **negative control:** they stay dirty without the reset); two streams with a Workspace each.
  Worst eager error 2.65e-03 relative L2 (worst row 2.88e-03); a second run with another seed and 5 replays per shape (`test_correctness_seed99.log`): 54 passed, 0 failed, 270 replays.
  On this card the dispatch for bs >= 182 runs the **portable** pair (the a4 K1 does not fit 101,376 B of shared memory above bs 34); each line of the log names the pair that ran.
* **Bit-identity with the board file** - `tests/test_identity.py --set all` (`evidence/test_identity_all.log`): the board module is imported and `prepare()`d exactly as the judge does on the same weights; (1) the repacked codes, scales and tensor scales are **bit-identical** (6/6 tensors) and `sf_fast`, `nrb`, `norm_w` equal;
  (2) on identical copies of each input, **94 / 94 shapes whose kernels are the same (all of them: 0 shapes took different kernels) give bit-identical outputs** (scored shapes, judge tests, boundaries, adversarial routings; locally both sides substitute the same fallback3 / portable kernels where the a4 pair does not fit);
  a second input draw (`test_identity_seed4242.log`): 94 / 94.
* **Repack** - `tests/test_repack.py` (`evidence/test_repack.log`): on random code bytes with random block scales (1/7 zero) for a gated (W13-like) and a plain (W2-like) matrix of full width: storage is exactly the input bytes (4 bits per code, nothing widened), every code is read back through POS13 and an independent numpy inverse of the fragment permutation
  and equals the input, and `dequant13` (re-implemented in 32-bit integer arithmetic) yields for every code a BF16 equal to the E2M1 value times 2^-126 (incl. the subnormal codes 1 and 9 and the signed zero 8).
* **Dispatch** - `tests/test_dispatch_vs_board.py`: bucket_of == the board's `_pick` for bs 1..8192, TABLE == the board's DEFAULTS (kernels, CTAs per SM, dataflow, flush window), fallback3 / generic-scale == PORTABLE / GENSCALE; `test_dispatch_vs_board: PASS`.
* **DFL slow-producer poison test** - `tests/test_dfl_poison.py`, `run_poison.sh` (`evidence/poison_*.log`; each mode is its own build with a test macro): `inter` is filled with NaN, K1 (DFL) then K2 (PDL, DFL) run **without K3**, and every y row of a local pair must be NaN-free and the release counters must equal exactly the K1 task count per expert
  (tiles x row-block groups, computed independently from the routing). 27 sizes (bs 3-181) x 5 routings (normal, skewed, hot1, all8, dup) x 5 repetitions, plus the a4 pair forced onto bs <= 34 (1350 runs per mode):
  **`slow`** (every 5th K1 CTA sleeps 40 us per task): **0 poisoned, 0 count mismatches / 1350**; **`slowstores`** (non-zero warps of every 3rd K1 CTA store 80 us late): **0 poisoned, 0 mismatches / 1350**;
  **negative control `nopoll`** (K2's acquire poll removed): **1347 / 1350 runs poisoned** (1350 / 1350 in an earlier run: the control is timing dependent); **negative control `nobar`** (the flush's CTA barrier removed): **1290 / 1350 poisoned**. The controls show the test can see the failures the protocol prevents.
* **Sanitizers** (`tests/run_sanitizer.sh`, `evidence/sanitizer_*.log`; sm_120 build): memcheck `ERROR SUMMARY: 0 errors`, synccheck `ERROR SUMMARY: 0 errors`, racecheck `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)` on bs 1 / 4 / 8 / 17 hot1 / 32 / 33 skewed / 64 all8 / 65 / 129 / 257 (memcheck, synccheck) and bs 1 / 4 / 8 / 16 / 32 / 33 skewed (racecheck); the forced a4 pair at bs 8 / 24 / 33:
  memcheck `ERROR SUMMARY: 0 errors`, synccheck `ERROR SUMMARY: 0 errors`, racecheck `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`. **Positive controls:** racecheck on the real kernels (CTA 3 only) with the x-ring barrier removed (`-DMOE_TEST_NO_XRING_BARRIER`) reports `RACECHECK SUMMARY: 8 hazards displayed (16 errors, 0 warnings)` while the unmodified build reports `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`;
  the tiny-kernel controls fire: synccheck reports "Barrier error detected. Divergent thread(s) in warp" (`ERROR SUMMARY: 28 errors were not printed. Use --print-limit option to adjust the number of printed errors`), memcheck "Invalid __global__ write of size 4 bytes" (`ERROR SUMMARY: 157 errors were not printed. Use --print-limit option to adjust the number of printed errors`), racecheck `RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)`.
* **Static ordering check on the sm_90 SASS** (`tools/dfl_sass_check.py`, `evidence/dfl_sass_check.txt`): K1: on every path to the release `REDG`, the last inter `STG` is followed by `BAR.SYNC 0` then `MEMBAR.ALL.GPU` (all 5 DFL K1s); K2 (in the two launch modes with the flags forced to constants): dataflow on -> every `LDGSTS` of `inter` is
  after `LDG.E.STRONG.GPU` + `CCTL.IVALL` and the build contains no `griddepcontrol.wait`; dataflow off -> after `ACQBULK`; K3: all 16 y loads and the counter reset are after `ACQBULK`. Result: `OVERALL: ALL ORDERED`.
* **Registers / stack** (`tools/regs_vs_judge.py`): 14/14 gemm kernels have the judge's register and stack counts

## 6. SASS identity: the cleaned kernels are the measured kernels

Method (`tools/sass_compare.py`, `tools/run_sass_compare.sh`): the source the judge compiled is extracted from the board file byte-exact by `ast` (`tools/extract_board_sources.py`; the file's
`build_source(VARIANTS, MVARIANTS, FEATURES)` output: 25 GEMM variants + 2 combine variants, all optional features compiled out, no mega kernel; it reproduces the build hash `d543598aca1c` and the SHA256 `f95c3609...e535` that Kimi's r18 review recorded for the same file, `evidence/board_extract.txt`). The board builds for `torch.cuda.get_device_capability()`
= (9, 0) -> **`-gencode=arch=compute_90,code=sm_90`** (not sm_90a; the judge log says `arch=sm_90`), `-O3 -std=c++20 --expt-relaxed-constexpr -lineinfo`. Both sides are built with `load_inline` and these
flags (and, independently, with plain `nvcc -cubin`), nvcc 13.4, disassembled with `cuobjdump -sass` and compared kernel by kernel (instruction text **and** 128-bit encodings: "strict").

| board kernel `moe_gemm<8, ks, rb, nt8, dss, gated, minb, sfgen, adapt>` | package kernel `gemm_kernel<KS, RB, NT8, DSS, GATED, MINB, SFGEN, ADAPT, XR, PW, DFL>` | SASS lines | load_inline | plain nvcc |
|---|---|---:|---|---|
| `moe_gemm<8, 8, 2, 1, 2049, true, 2, false, false>` | `gemm_kernel<8, 2, 1, 1, true, 2, false, false, 2, false, false>` | 2176 / 2176 | **identical (strict)** | **identical (strict)** |
| `moe_gemm<8, 4, 2, 1, 67110913, true, 2, false, false>` | `gemm_kernel<4, 2, 1, 1, true, 2, false, false, 2, false, true>` | 2376 / 2376 | **identical (strict)** | **identical (strict)** |
| `moe_gemm<8, 2, 2, 1, 67110913, true, 2, false, false>` | `gemm_kernel<2, 2, 1, 1, true, 2, false, false, 2, false, true>` | 2344 / 2344 | **identical (strict)** | **identical (strict)** |
| `moe_gemm<8, 2, 2, 2, 67110913, true, 2, false, true>` | `gemm_kernel<2, 2, 2, 1, true, 2, false, true, 2, false, true>` | 3688 / 3688 | **identical (strict)** | **identical (strict)** |
| `moe_gemm<8, 2, 2, 4, 67110913, true, 1, false, true>` | `gemm_kernel<2, 2, 4, 1, true, 1, false, true, 2, false, true>` | 5448 / 5448 | **identical (strict)** | **identical (strict)** |
| `moe_gemm<8, 4, 1, 1, 1, true, 3, false, false>` | `gemm_kernel<4, 1, 1, 1, true, 3, false, false, 0, false, false>` | 1720 / 1720 | **identical (strict)** | **identical (strict)** |
| `moe_gemm<8, 2, 1, 2, 2, true, 2, true, false>` | `gemm_kernel<2, 1, 2, 2, true, 2, true, false, 0, false, false>` | 2528 / 2528 | **identical (strict)** | **identical (strict)** |
| `moe_gemm<8, 4, 1, 1, 18945, false, 3, false, false>` | `gemm_kernel<4, 1, 1, 1, false, 3, false, false, 2, true, false>` | 1712 / 1712 | **identical (strict)** | **identical (strict)** |
| `moe_gemm<8, 4, 2, 1, 67127809, false, 2, false, false>` | `gemm_kernel<4, 2, 1, 1, false, 2, false, false, 2, true, true>` | 2200 / 2200 | **identical (strict)** | **identical (strict)** |
| `moe_gemm<8, 2, 2, 1, 67127809, false, 2, false, false>` | `gemm_kernel<2, 2, 1, 1, false, 2, false, false, 2, true, true>` | 2160 / 2160 | **identical (strict)** | **identical (strict)** |
| `moe_gemm<8, 2, 2, 2, 67127809, false, 2, false, true>` | `gemm_kernel<2, 2, 2, 1, false, 2, false, true, 2, true, true>` | 3408 / 3408 | **identical (strict)** | **identical (strict)** |
| `moe_gemm<8, 2, 2, 2, 67127809, false, 2, false, false>` | `gemm_kernel<2, 2, 2, 1, false, 2, false, false, 2, true, true>` | 2424 / 2424 | **identical (strict)** | **identical (strict)** |
| `moe_gemm<8, 4, 1, 1, 513, false, 3, false, false>` | `gemm_kernel<4, 1, 1, 1, false, 3, false, false, 0, false, false>` | 1608 / 1608 | **identical (strict)** | **identical (strict)** |
| `moe_gemm<8, 2, 1, 2, 514, false, 2, true, false>` | `gemm_kernel<2, 1, 2, 2, false, 2, true, false, 0, false, false>` | 2376 / 2376 | **identical (strict)** | **identical (strict)** |
| `moe_combine<true>` | `combine_kernel` | 872 / 872 | **identical (strict)** | **identical (strict)** |

**15 of 15 kernel pairs are byte-identical in the `load_inline` build and 15 of 15 in the plain `nvcc -cubin` build (instruction text and encodings).** Raw outputs: `evidence/sass_loadinline.txt`, `evidence/sass_nvcc.txt`; resource usage of the package built for sm_90:
`evidence/res_usage_sm90.txt` (a4 K1 221 registers / no stack, a2 kernels 128 / 16 B, bucket-1 and fallback kernels 79-128; `evidence/regs_vs_judge.txt`: the judge's own `[regs]` line has the same registers and stack for all 14 GEMM kernels; that is consistent with, not a proof of, the judge's toolchain generating the same code as the local nvcc 13.4 - the judge's binary itself was not available, only the source it compiled and its resource usage).

Every difference between the board source and the package source, and what it does to the SASS:

| change | effect on the SASS |
|---|---|
| lab variants and dead code removed (compile-time dead: false `if constexpr` branches, `MOE_PF/EVF/W2PF/XPF/FUSE/TIM` features the board's FEATURES table switched off, the cp.async / TMA / producer-warp / interleaved-layout paths, the mega kernel, the SSQ epilogue, the fused combine, the old `dequant`, unshipped template instances) | none: that code was not in the binary |
| constant template parameters folded (`NW`, `CPA`, `LH`, `PR`, `U2`, `XD`, `XSEL`, `XLD`, `DFC` -> `DFL`; `task_body` returns void instead of a constant -1; K3 loses its always-true `PDLWAIT` parameter) | none (names only); `moe_combine<false>` and the 11 non-shipped board variants are simply not built |
| `MOE_TEST_*` hooks, `MOE_ARG_PDL` / `MOE_ARG_DFLOW` macros | none when undefined (the comparison above is made with them in the source) |
| host side: **L1** (zero the counters on an aborted chain), **L2** (a Workspace per stream), `dflow` = 1, K1 launched without the PDL option | **none**: host code, no kernel code involved |
| comments, names, file layout | none |

How strictness was kept: only compile-time-dead code was removed, live statements were not touched, and `GemmArgs` keeps the **byte layout** of the measured build. That is not cosmetic. Two experiments on the final sources (`tools/sass_experiments.py`; outputs `evidence/sass_experiment_A.txt` and `evidence/sass_experiment_B.txt`):
(a) shrinking the parameter block (dropping the 14 `unused_*` members): all 14 GEMM kernels changed (line counts moved by up to 40 SASS lines, e.g. 2376 -> 2352, 1720 -> 1752, 1608 -> 1640; three kernels kept their length but changed), because ptxas schedules differently; (b) dropping the K2 L2-warm-up block (`a.pfd`, never enabled by the table):
the 7 K1 kernels stayed identical, all 7 K2 kernels got 40-56 SASS lines shorter (1712 -> 1672, 2200 -> 2144, 2160 -> 2104, 3408 -> 3352, 2424 -> 2368, 1608 -> 1568, 2376 -> 2336). Both clean-ups would produce kernels that were not timed, so neither was applied; section 8 lists them as optional follow-ups for an H200 session.
The `MOE_TEST_FORCE_*` builds used by the ordering check are different binaries by construction (flags folded to constants) and are used only for the audit.

## 7. What is still unmeasured or unproven

* **No run of this package on an sm_90 GPU.** The 15 kernels are byte-identical (SASS) to the ones the judge ran, but the launchers (`csrc/moe_w4a16_ext.cu`), the occupancy-based grid sizing,
  the shared-memory opt-in, and the Python glue (`ops.py`, `dispatch.py`, `repack.py`, `build.py`) have only run on sm_120. The poison and sanitizer runs are sm_120 builds of the same source (the SASS differs per architecture; the ordering contract is checked statically on the sm_90 binary, section 5).
  A first H200 session should run `tests/test_correctness.py`, `tests/test_identity.py`, `tests/run_poison.sh` and `tests/run_sanitizer.sh` unchanged.
* **What stays judge-only on this card: the dispatch for bs >= 182.** The dequant-once K1 (`k1_ks2_rb2_a4_dfl`) needs 101,360 B of dynamic shared memory at bs 34 and 101,392 B at bs 35 (the sm_120 limit is
  101,376 B), 107,456 B at bs 256, 114,624 B at bs 512 and 128,960 B at bs 1024 (H200: 227 KB). So locally every call with bs >= 182 (and every 1024-token chunk) runs the **portable** pair, which the logs print per shape;
  the a4 pair ran locally only when forced onto bs <= 34 (correctness, replays, poison, all three sanitizers). At bs >= 35 it has run only on the judge: scored bs 256, test bs 257, the prepare self-tests at bs 257 / 489 / 1001
  and graph validations at 256 / 512 / 1024 of the board file. No poison test or sanitizer run of the a4 pair at its real sizes exists (review item I5); that, plus `test_identity.py` at bs >= 182, is the first thing for an H200 session.
  The a2 pair (bs 23-181, at most 79.8 KB at bs 1024) and every kernel below it run natively here.
* **No timing of this package.** Every speed in this README is the board file's judge number; the package adds no work inside the kernels, but the Python glue (three `torch.empty` per call, `.to()/.contiguous()` no-ops, `torch.cat`
  for bs > 1024) is unmeasured on the H200 (the board file's `kernel_fn` does the same allocations and conversions).
* **Not timed on the judge at all:** the generic-scale kernels (`k*_genscale`), the portable pair, `MuseMoE(dataflow=False)` (the DFL kernels with the run-time flag off; the board's DF-off table used other kernels and is not shipped).
* **Interpolated sizes:** every bs not listed in section 4 as measured takes the nearest bucket (bs 2, 3, 5, 6-7, 9-10, 13-15, 17-22, 25-31, 33-47, 49-63, 65-95, 97-127, 129-159, 161-181, ...).
  The bucket boundaries are the log-nearest rule, not measured crossovers.
* **Routings.** The judge's `reference.generate_input` (Student-t popularity, busiest-rank rotation; a "skewed" test) is what was timed. Real router traces, other EP imbalance and held-out seeds are unmeasured; adversarial routings
  (one hot expert, 4 hot, all 8 on experts 0-7, one local pair, no local pair, duplicated expert) are checked for correctness only.
* **Other GPUs / SM counts:** everything was tuned on one H200 (132 SMs, HBM3e 4.8 TB/s). H100 SXM (132 SMs, ~3.35 TB/s) should run the same binaries; its optimum (CTAs/SM, tile widths) is unmeasured. Grids are sized
  `num_SMs x min(requested CTAs/SM, occupancy)`.
* **SGLang integration:** not built or run (no SGLang in the development image, nothing was downloaded). `fallback.py` is a transcription of `baseline.py`'s imports and calls, untested here.
* **Multi-GPU processes:** `cudaFuncSetAttribute` (shared-memory opt-in) is applied for the device that is current when `MuseMoE` is constructed; the C++ launchers have no device guard. Untested with more than one GPU in a process.
* **Full-model effect:** only one layer step is measured, with the judge's per-replay overhead (about 4 us) subtracted; K1 is never PDL-launched, so it cannot overlap a preceding kernel of the model graph.

## 8. Known limitations

* **Fixed geometry:** H = I = 4096, top-k = 8, at most 32 local experts, 8 warps per CTA, `bs <= 1024` per launch (larger batches are split in 1024-token chunks, each with its own table entry; each chunk is a separate K1-K2-K3 chain), token slots stored as `uint16`.
* **Tuned constants** (CTAs per SM, tile widths, k-slice splits, flush windows) come from judge sweeps on one H200; see section 4.
* **Buffers:** `inter` (BF16) and `y` (FP32) are `[bs * 8, 4096]`: 201 MB at a 1024-token chunk. Allocated with the torch allocator on every call (graph-safe: they live in the capture's pool); a production integration would pass preallocated buffers.
* **One `Workspace` per concurrently running stream (L2).** Sharing one between chains that are in flight at the same time can corrupt results or hang a polling K2 (one chain's K3 zeroes the counters another chain's K2 is waiting on); there is no runtime guard.
  Chains launched one after the other on the same stream (or on different streams with proper event ordering) may share it. Tested: two streams, two workspaces, 40 concurrent iterations per shape, bit-identical to serial runs.
* **Launch contract:** K1, K2, K3 must be launched back to back on one stream; K2 and K3 with the programmatic-stream-serialization attribute, K1 without. K1 must not be PDL-launched (its routing reads `ids` before the kernel's PDL wait).
* **L1 only repairs eager failures:** if a launch fails between K1 and K3 while a CUDA graph is being captured, nothing ran and the capture is unusable anyway; if a replayed graph dies mid-chain the CUDA context is gone.
* **Kept for SASS identity (runtime-dead in the shipped table):** the parameter block `GemmArgs` still has the board build's byte layout, with 14 `unused_*` members (shrinking it changed the SASS of all 14 GEMM kernels, measured: line counts moved by up to 40 lines); the K2 L2-warm-up (`a.pfd`, off in every table entry; removing it shortens all 7 K2 kernels by 40-56 SASS lines, measured); the PDL wait of a PDL-launched K1; a 288-byte shared-memory scratch area. A cleanup that accepts re-measuring on an H200 could drop them.
* **`wait_ready` (review I1):** ptxas drops the trailing `ld.acquire` and keeps its `CCTL.IVALL`; the ordering holds (checked in the SASS of the identical binary) but a textbook `while (ld_acquire(p) < need)` loop would read better. Not adopted: it changes the SASS that was measured.
* **K2 reads `inter` through L1-allocating `cp.async.ca` (review I2):** safe because each such read follows that thread's acquire (`CCTL.IVALL`). If an L1 prefetch of `inter` were ever added under DFL, the argument breaks.
* **Determinism:** outputs are bit-reproducible for a given input and plan; they differ bitwise between plans (k-slice reduction order), within the tolerance.
* **Test hooks:** `MOE_TEST_*` macros (slow producer, slow stores, no-poll, no-flush-barrier, no x-ring barrier, forced `pdl` / `dflow` constants) exist for `tests/` and `tools/` only; they are undefined in every shipped build, and the SASS comparison is made with the hooks present in the source.

## 9. Plugging it into SGLang

What the development image gives us (read from `baseline.py` only; SGLang itself is not installed here and nothing was downloaded): the step to replace is `MuseSpark1xFp4Experts._forward_marlin` of SGLang commit
`a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f`, from the end of the pre-expert norm to the (not included) expert all-reduce. Today it calls

| step | import in `baseline.py` |
|---|---|
| sort pairs by expert, pad to blocks | `sglang.srt.layers.moe.fused_moe_triton.moe_align_block_size` (bs 1 without EP: `sglang.kernels.ops.moe.moe_align_single_token`) |
| W13 and W2 GEMMs, FP32 reduce | `sglang.kernels.ops.moe.moe_wna16_marlin.moe_wna16_marlin_gemm` (`b_q_type = sgl_kernel.scalar_type.scalar_types.float4_e2m1f`), workspace from `sglang.srt.layers.quantization.marlin_utils.marlin_make_workspace` |
| SwiGLU | `sglang.kernels.ops.activation.activation.silu_and_mul` |
| post-expert RMSNorm x weight, sum over slots | `sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton.fused_post_expert_norm_weighted_sum` |
| weight re-layout at load | `sglang.srt.layers.quantization.marlin_utils_fp4.prepare_moe_nvfp4_layer_for_marlin` |

One `MuseMoE.__call__` takes the same inputs (`hidden_states` bf16 `[M, 4096]`, `topk_ids` global expert ids `[M, 8]`, `topk_weights` fp32 `[M, 8]`, the layer's local-expert weights, `post_norm_w`) and returns the bf16 `[M, 4096]`
that `fused_post_expert_norm_weighted_sum` returns today. Suggested wiring:

1. **Weights.** Where `prepare_moe_nvfp4_layer_for_marlin(layer)` runs, also (or instead) run `MoeWeights.from_nvfp4(layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_scale_2, layer.w2_weight, layer.w2_weight_scale,
   layer.w2_weight_scale_2, post_norm_w, local_start=<first local expert id>)` on the checkpoint-layout tensors - before Marlin's prepare overwrites them in place (they are the ones `baseline.py::_marlin_layer` feeds Marlin: uint8 codes, e4m3 scales, per-expert FP32 tensor scale). The repack is lossless and the bank is the same size
   as the checkpoint's; keeping the Marlin copy next to it doubles the expert memory (about 0.9 GB per layer at 32 experts), so for Muse Spark's shapes (every bs from 1 up is covered) the Marlin copy is only worth keeping as a development kill switch.
2. **Workspace and graph capture.** Create one `Workspace(device)` per stream that runs MoE layers (two for two-batch-overlap) and share it between the layers of that stream; build every `MuseMoE(..., workspace=ws)` before CUDA-graph capture (the JIT build takes about
   26 s locally for 15 kernels, the judge's 25-variant build took 55 s; or precompile `csrc/` into `sgl-kernel`: `moe_w4a16.cuh` is torch-free device code, only `moe_w4a16_ext.cu` has the torch launcher and pybind module). The constructor pre-computes every host-side query
   (`warm()`), so capture issues none. Routing choices depend on `bs` and the layer's shapes only: capture-safe, fixed per captured graph.
3. **Call site.** Replace the align / GEMM / SwiGLU / GEMM / norm-sum chain by `moe(hidden_states, topk_ids, topk_weights)`; `fallback=` should be the existing code path (it takes the same three inputs). Everything outside the table's support (other widths, > 32 local experts, non-bf16
   activations) takes it automatically; `MuseMoE(..., dataflow=False)` is the kill switch for the DFL protocol.
4. **Not covered here, to be decided by the backend owner:** how `local_start` / the EP rank is exposed to the layer; whether SGLang's two-batch-overlap or speculative-verify paths launch MoE layers from several streams (-> one Workspace each); the routed scaling factor and the
   shared expert (outside this call); preallocated `inter` / `y` / `out` buffers for the graph runner; whether `topk_weights` arrive normalised (this code applies them as given, like `baseline.py`).

## 10. Reproducing

```bash
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge            # repo root; CUDA_HOME=/usr/local/cuda-13.4
PY=.venv-judge/bin/python
P=dev/upstream/moe_w4a16
# CPU only: SASS identity (nvcc + cuobjdump), the dispatch table vs the board, register counts vs the judge's log
OKC_NOLOCK=1 dev/gpurun $P/tools/run_sass_compare.sh
OKC_NOLOCK=1 dev/gpurun $PY -I $P/tests/test_dispatch_vs_board.py
# GPU tests (local card = sm_120; every job goes through dev/gpurun: 8 GB cap, GPU lock)
dev/gpurun $PY -I $P/tests/test_repack.py
dev/gpurun $PY -I $P/tests/test_correctness.py --set all            # --set tests|scored|boundary|adversarial|chunked|forced|fallback|streams
dev/gpurun $PY -I $P/tests/test_identity.py --set all               # imports + prepares the board file (about 30 s)
$P/tests/run_poison.sh                                              # slow, slowstores, nopoll, nobar (each its own build)
$P/tests/run_sanitizer.sh all                                       # memcheck, synccheck, racecheck + positive controls
$P/tests/run_all.sh                                                 # all of the above into evidence/
```
On an H200 the same commands run the shipped sm_90 build; `test_correctness.py` and `test_identity.py` are then also the first execution of the
host glue on sm_90, and the a4 pair (bs >= 182) runs for real instead of the portable stand-in.
