# muse_attn: gated FP8 paged attention for decode and speculative verify (Muse Spark, TP8, Hopper)

Upstream-packaging of our attention kernels from the Open Kernel Challenge "Muse Spark Open"
(`muse_attention_decode`). Source of truth is the board file `problems/attention_decode/cand_r10_frozen_e.py`
(check `5ac71a4903ea4d8e`: **2.102x** over SGLang's FA3 path, 16/16 tests; scored run `89cbcc512f12446b`: **2.089x**
[2.058, 2.121]; SGLang commit `a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f`). This directory is **not a submission**: it
contains the kernels with all lab variants, diagnostics and dead code removed, a small Python module, tests, and the
evidence that the cleaned kernels are the kernels that were measured.

**Status (2026-10-26).** 15 kernels in 5 CUDA files. **14 of the 15 sm_90a kernels are byte-identical (SASS text and encodings) to the kernels the judge ran** (checked with `load_inline` builds and with plain
`nvcc -arch=sm_90a -cubin`); the one exception, `wv9::wv_merge`, lost a dead branch on request and is unmeasured on the H200. Locally (RTX 5070 Ti, sm_120, emulation build for the wgmma kernels): 63/63 shapes
pass the judge's check eagerly and under CUDA-graph replay on fresh inputs, 44/44 same-kernel shapes are bit-identical to the challenge file, sanitizers are clean, the routing table equals the challenge file's. **Nothing
here has been executed on an sm_90a GPU** (the judge never ran this package, only the challenge file whose SASS it reproduces); read section 7 before relying on a number.

## 1. Contents

```
README.md                    this file
csrc/
  wv9.cu                     verify kernel (warp-specialised FP8 wgmma) + static-split merge + launcher
  wv9_merge.cuh              merge_t / merge_tu: one-warp-per-row split merges (static and token-uniform split)
  wv_verify_b1.cu            verify kernel for sliding layers at batch 1 (WGMMA, fused prologue) + its merge
  sl_sliding.cu              one-launch cluster/DSMEM kernel: sliding decode+verify, full-layer decode at batch 1
  c1_decode.cu               full-layer decode kernel (last-arriver split merge)
muse_attn/
  routing.py                 choose_route(): the routing table as one small pure function (CPU-testable)
  ops.py                     one entry point per kernel family + MuseAttention (route, run, fall back)
  pre_kernel.py              Triton pre-kernel of the wv9 route (RMSNorm/RoPE/E4M3 of q, new K/V rows -> cache)
  build.py                   torch.utils.cpp_extension.load_inline build of csrc/*.cu (sm_90a; emulation elsewhere)
  fallback.py                SGLang's FA3 path (port of baseline.py) for everything the table does not cover
tests/
  test_correctness.py        reference.check_implementation on the 16 judge tests, the 12 scored shapes and 35 route shapes (eager + fresh-input graph replays)
  test_identity.py           bit-identity of the outputs and new K/V rows vs the board file's kernels
  test_launchers.py          every entry point at split counts / chunks / cluster sizes the route table never picks
  test_routing_vs_board.py   CPU: choose_route == the board's _choice on 44,064 tp8 shape combinations
  sanitizer_driver.py, run_sanitizer.sh   compute-sanitizer memcheck / synccheck / racecheck (+ sync-load build, positive control)
  common.py                  shape lists, input cloning/refill, the reference stand-in for the fallback (imports reference.py)
tools/
  sass_compare.py            builds two sets of sources like the judge (sm_90a) and diffs the SASS per kernel (load_inline or plain nvcc)
  run_sass_compare.sh, pairs_*.txt, extract_board_sources.py   the four comparisons of section 6 (board strings extracted by ast)
  sass_opcode_diff.py        how different a non-identical pair is (opcode histogram, registers)
  pdl_check.py               static check of the PDL contract in the SASS (loads before/after griddepcontrol.wait)
  prebuild.py                CPU-only pre-build of the package / the board's modules (any arch, e.g. --arch 90 cross-build)
evidence/                    raw outputs of the runs quoted below
```

Only `tests/` import the problem's `reference.py` / `checks.py`; the package never does.

Quick start (inputs = the problem's `Inputs` dict: `qkv`, `positions`, `cache_loc`, `seq_lens`, `page_table`, `k_cache`, `v_cache`, `k_scale`, `v_scale`, `config`):

```python
from muse_attn import MuseAttention, choose_route
attn = MuseAttention(fallback=existing_sglang_path)   # builds csrc/*.cu once (load_inline); owns per-device state
out = attn(data)                                      # bf16 [B, L, 1024]; also stores the step's new K/V rows into the cache
route = attn.route_for(data)                          # C1 / SL / WV / WV9 / FA3 - a pure function of config + page-table shape
```

One entry point per kernel family (`muse_attn.ops`): `decode_c1` (full-layer decode), `sliding_sl` (sliding decode/verify, full decode at B1), `verify_wv_b1` (sliding verify at B1),
`verify_wv9` (verify blocks: pre-kernel + `wv9_kernel` + `merge_t` / `merge_tu` / `wv_merge`).

## 2. What the kernels do, and why they are faster than SGLang's FA3 path

### 2.1 The baseline and the contract

SGLang's Muse Spark attention (`MuseSpark1xAttention.gated_attention`, see `problems/attention_decode/baseline.py`) runs, per
layer and step: `FusedQKNorm` (Triton; RMSNorm of q and k, interleaved RoPE on sliding layers) -> `store_cache`
(k, v cast to E4M3 and stored at the step's cache rows) -> `q.to(float8_e4m3fn)` -> `flash_attn_with_kvcache`
(sgl_kernel FA3, paged, causal, window 2047 on sliding layers) -> `rms_norm_gate` (RMSNorm x sigmoid(gate)).
That is five-plus launches and two properties that hurt on these shapes:

* **FA3 gathers each kv head's 64 bytes separately.** The cache row of a token is `[2 kv heads x 64] fp8` = one 128-byte row.
  Measured on the judge (our NOTES, "Check 1" calibration, in-sweep times incl. ~4.8 us graph overhead): gather ceiling on the full-layer
  B32 pool 3.69 TB/s for 128-byte rows vs 2.29 TB/s for 64-byte rows; FA3 alone at full-layer decode B32 379 us (1.73 TB/s), SGLang's whole
  step ~388-393 us, i.e. 7-13 us per call went to the small kernels around FA3. All our kernels read each token's 128-byte K row and V row once for both kv heads.
* **Launch/latency chain.** On the 46x-weighted sliding layers the work is 2048 keys (about 0.5 MB per request), so the time is
  the chain of launches and dependent global round trips (seq -> page table -> K/V -> merge). Our sliding kernels do
  prologue, attention, split merge and epilogue in one launch (SL: thread-block cluster + DSMEM merge) or two (WV9: pre-kernel + main
  kernel with a PDL-launched merge).

What every kernel here computes (one call = one layer step), for `qkv = [q 16x64 | k 2x64 | v 2x64 | gate 16x64]` per token:

```
q = rmsnorm(q); k = rmsnorm(k); sliding layers: interleaved RoPE (theta 5e5) on both; q rounded to E4M3, THEN x5.473 (folded into the softmax scale)
cache[cache_loc] = fp8(k / k_scale), fp8(v / v_scale)               # new K/V rows, written by the step
a = softmax(5.473 q_e4m3 . K^T / 8) V    over [window start, own position] (sliding, 2048) or [0, own position]; causal in the block
out = rmsnorm(a * v_scale) * sigmoid(gate)  -> bf16 [B, L, 1024]
```

Precision (the rules: q may be rounded to E4M3 as FA3 does, no coarser; KV stays FP8; BF16 wherever SGLang keeps BF16): `c1` and `wv` compute QK with q rounded to E4M3, `sl` keeps q in
f16 after the norm (finer than E4M3); `wv9` computes both products in E4M3 (P is rounded to E4M3 after a 2^8 offset, exactly like FA3's FP8 PV path, with the row sum taken from the unrounded FP32 P), `c1`/`sl`/`wv`
keep P in f16 (V e4m3 -> f16 is exact). Softmax statistics, split partials and merges are FP32, the output is bf16.

### 2.2 `wv9` - verify blocks (q_len 2..8): `csrc/wv9.cu`, `csrc/wv9_merge.cuh`, `muse_attn/pre_kernel.py`

Serves full-layer verify at B1..B32 and sliding-layer verify at B16..B40: five of the six scored verify shapes (all but sliding B1). A call is **three kernels**: the Triton pre-kernel, `wv9_kernel` (the attention), and a merge kernel that is
launched right behind it with programmatic dependent launch (PDL).

* **pre-kernel** (`pre_kernel.py`, one program per token): RMSNorm of q and k, interleaved RoPE (sliding), q -> E4M3
  `q8[tokens,16,64]`, k/v -> E4M3 cache rows at `cache_loc`. Every scalar input is loaded together with the token's rows (one DRAM trip) and the RoPE partner comes from a
  reshape/split of the loaded rows: 4.8 -> 3.1 us at sliding B32 (judge profiles), bit-identical output to the two-load version.
* **`wv9_kernel`** - one CTA per SM (384 threads, 157-215 KB smem), CTA = (split, request); grid `(nsplit, B)` or, for the
  token-uniform split, `(G, 1)`:
  * WG0 warps 0 and 3 are **loaders**: page-table entries of tile k+2 are loaded while tile k is issued, one shuffle broadcasts
    a page entry per key row, `cp.async` 16-byte copies of whole 128-byte K and V rows into a swizzled ring (zero-filled past
    the end of the request), `cp.async.mbarrier.arrive.noinc` per lane;
  * WG0 warps 1-2 are **V transposers**: FP8 wgmma needs V K-major, so they turn the raw V tile into V^T per kv head
    (prmt byte transpose, keys permuted into the PV A-fragment order) and publish it with `fence.proxy.async`;
  * WG1/WG2 are **consumers**, one per kv head, M = 64 rows = 8 block tokens x 8 query heads: `S = Q K^T` (wgmma m64nBNk32
    e4m3, both operands in smem), FP32 online softmax with exp2, P -> E4M3 (x 2^8, as FA3), `O += P V` (wgmma e4m3, P from
    registers, V^T from smem). OVL mode is FA3's intra-warpgroup overlap: QK(k) and PV(k-1) in flight together, softmax(k)
    hides behind PV(k-1).
  * one mbarrier triple per ring stage (landed / full / empty, counts 64 / 64 / 320), `setmaxnreg` 56/224 (TU 64/216) from
    the 168-register launch bound, all barrier/parity/WAR arguments are written out in the file header.
  * three shipped configurations: **cfg 0** BN64 x 6 stages OVL (full B1, 132 splits; sliding B16-40), **cfg 1** BN128 x 4 SYNC
    (full B2-4), **cfg 2** BN128 x 4 OVL with the **token-uniform (TU) split**.
* **Token-uniform split (cfg 2).** All requests' key tiles are concatenated and cut into G = 132 equal ranges, so a CTA may
  hold the tail of one request and the head of the next ("segments"). One warp computes the tile prefix sums and the partial
  slot ranges from the step's fresh lengths (shuffle scans, no host involvement, graph-safe); the merge recomputes the same
  ranges from the same inputs. A static split (8 / 4 splits per request) is perfect for the scored agentic lengths
  (+-7.5%) but loses 1.3-1.5x to FA3 when lengths are skewed (mixed batches: the longest request sets the time while most SMs idle);
  TU is 1.9-2.8x faster than static there, and 1.02-1.05x faster at the scored shapes (judge lab 67d1cefb).
* **merge kernels.** The main kernels hold the whole register file (168 x 384), so the old one-CTA-per-row merge (B*L*16 CTAs)
  ran 2-4 waves of mostly idle CTAs after it (~11 / ~20 us tail at full v16 / v32). `merge_t` / `merge_tu` use **one warp per
  output row** (B*L*2 CTAs = one wave), all partial loads in flight, RMSNorm by warp shuffles: the tail is ~3 us (judge lab 41c942ba:
  x1.08 / x1.09 at full v16 / v32). `merge_t` (<= 8 static splits) is used by the sliding routes, `merge_tu` by TU,
  `wv_merge` (the original, up to 192 splits) by full B1-4. PDL contract: the merge reads only inputs before
  `griddepcontrol.wait` (gate row, v_scale, seq) and the partials with `ld.global.cg` asm volatile after it
  (`tools/pdl_check.py` verifies this in the SASS); `wv9_forward()` launches both back to back so nothing can be enqueued in between.

### 2.3 `wv` - sliding-layer verify at batch 1: `csrc/wv_verify_b1.cu`

The round-4 WGMMA kernel (sliding verify B1 is 1 of the 12 scored shapes, weight 46): a batch-1 sliding verify attends one 2048-key
window, i.e. 33 tiles of 64 keys, so latency decides. The kernel has **no pre-kernel** (the prologue normalises, RoPEs and
quantises q and the new K/V rows, stores the new rows, and patches them into the landed smem tile), cuts the window over **33 CTAs with one 64-key tile
each** so all tiles stream in parallel, loads the first page-table entries in one batch, and runs 2 CTAs/SM with two warpgroups
(one per kv head, M = 64 rows = 8 tokens x 8 heads): `S = QK^T` as wgmma e4m3, V converted to f16 and transposed into V^T,
`O += PV` as wgmma f16 left in flight under the next tile's issue (`DEFER`). The merge (`wv_merge`) is a PDL-launched second
kernel. Judge: 6.0 us kernel + 2.6 us merge, 10.1 us per call vs SGLang 23.2 us. At B16/B32 this kernel loses to `wv9`
(it needs ~2.2 us per 64-key iteration), so it is routed only at batch 1.

### 2.4 `sl` - sliding windows and full-layer decode at B1: `csrc/sl_sliding.cu`

Sliding-window steps read only ~0.5 MB per request (2048 keys x 256 B), so what matters is the dependent chain, not bandwidth. `sl` does the **whole step in one kernel
launch with no global workspace and no atomics**: a request is cut over the NS CTAs of one **thread-block cluster** (NS 6..16; grid `(NS, B)`), every K/V tile of a CTA is issued with `cp.async`
at once (one DRAM round trip for the whole window, then the math runs out of shared memory), the new tokens are normalised / RoPE'd / quantised, stored to the cache and written into
the same smem tile (attended through the exact bytes stored), and the per-CTA partials are merged **through distributed shared memory** (a pull merge behind a cluster barrier, or a push merge with
`st.async` + mbarrier at B16/B32), the final RMSNorm x sigmoid(gate) is written by the cluster. 8 warps = (kv head, quarter) with `mma.sync` f16 QK (q stays f16 after the norm, finer than E4M3) and PV;
a 16-warp, 1-CTA/SM variant serves verify at 9..16 requests. Full-layer decode at batch 1 (80K keys) splits the range over 132 clusters of 2 CTAs and adds a small PDL-launched
`sl_merge` that combines the cluster partials (judge: kernel 10.5 us + merge 2.5 us vs SGLang 31.5 us). Judge sliding decode: 7.2 / 9.6 / 13.5 us at B1 / 16 / 32 vs SGLang 20.9 / 27.2 / 32.1 us.
Cluster sizes are chosen by co-residency: with 2 CTAs/SM only 30 clusters of 8, 32 of 7, 39 of 6 fit 132 SMs, which is why B32 uses 7 and B16 uses 6 (`sl_clusters()` asks the driver).

### 2.5 `c1` - full-layer decode: `csrc/c1_decode.cu`

Full-layer decode is HBM-bound (256 cache bytes per token; B16: 327 MB, B32: 655 MB at ~80K context); C1 streams it at 3.3-3.7 TB/s
(judge kernel times 99.1 / 176.1 us vs SGLang's whole step 202.6 / 388.3 us). One launch, one kernel: norm, RoPE, the new-token cache update,
split-K attention, the split merge and the output stage. CTA = (split, request) with **both kv heads in one CTA**, so a token costs one
128-byte K row and one V row (FA3 gathers 64 bytes per head). 4 warps, each streaming its own token sub-range through a **private
cp.async ring** (3 stages of 32 tokens, no CTA barrier in the loop, `__syncwarp` only), `mma.sync` m16n8k32 e4m3 for QK with a
block-diagonal q (rows 0-7 = kv head 0, rows 8-15 = kv head 1: one 128-wide contraction gives both heads), `mma.sync` f16 for PV with a column
permutation so a thread's V bytes are contiguous (no transpose; 4 lds + 4 prmt + 8 cvt per 16 tokens x 32 dims). Split merge without a second
kernel: partials to a workspace, the **last-arriving CTA** of a group of `gs` splits merges the group (self-resetting counters, no memset, graph-safe), the last group
merger merges the groups and runs the epilogue. Tuned: chunk 5120 tokens / group 32 at B16 and B32 (<= 17 splits per request, one merge level,
2 CTAs/SM = a wave of 264 CTAs). Two instances: 3 ring stages on H100/H200, 2 stages for ~99 KB-smem parts (local tests only).


### 2.6 Per-shape results (judge, H200)

Times are the judge's per-shape medians in us (graph replay, cold L2, fixed replay overhead subtracted); `speedup` is the
paired-ratio median. Floor = the problem's bound (4.8 TB/s or 989 TFLOP/s, whichever is longer): for the sliding shapes it is
tiny because only 2048 keys are read, and our time there is dominated by launch/latency (4-8 us), not by bandwidth.
The first columns are the check `5ac71a49` (the file as frozen); the last column is the scored run `89cbcc51` of the same file. Kernel times are the
GPU times of the judge profile of `5ac71a49` (PDL-overlapped kernels' times include the wait for their predecessor); kernel names are the challenge file's
instantiations (`<64, 6, 2, 1, 0>` = BN64, 6 stages, 2 loaders, OVL, static = cfg 0 here; `<128, 4, 2, 1, 32>` = cfg 2, TU; `_pre_kernel_r` is `muse_attn/pre_kernel.py`; section 6 maps the names).

| load (weight sliding 46 / full 16) | shape | SGLang us | ours us | speedup (paired) | floor us | ours / floor | kernels in our call (GPU us, judge profile) | scored run 89cbcc51: SGLang / ours / speedup |
|---|---|---:|---:|---:|---:|---:|---|---|
| decode 1 | sliding B1 | 20.9 | 7.2 | 2.91x | 0.1 | 64.6x | sl::sl_kernel<false, 8, 0> 6.2 | 21.2 / 7.5 / 2.83x |
| decode 1 | full B1 | 31.5 | 17.3 | 1.81x | 4.3 | 4.1x | sl::sl_kernel<false, 8, 0> 10.5; sl::sl_merge 2.5 | 31.0 / 17.4 / 1.78x |
| decode 16 | sliding B16 | 27.2 | 9.6 | 2.82x | 1.6 | 5.8x | sl::sl_kernel<false, 8, 0> 7.6 | 27.1 / 9.5 / 2.86x |
| decode 16 | full B16 | 202.6 | 91.5 | 2.22x | 63.2 | 1.4x | c1::dec_kernel<4, 3, false> 99.1 | 201.2 / 91.5 / 2.20x |
| decode 32 | sliding B32 | 32.1 | 13.5 | 2.37x | 3.3 | 4.1x | sl::sl_kernel<false, 8, 0> 11.4 | 31.8 / 13.6 / 2.34x |
| decode 32 | full B32 | 388.3 | 179.8 | 2.16x | 126.4 | 1.4x | c1::dec_kernel<4, 3, false> 176.1 | 386.8 / 179.5 / 2.15x |
| verify 1 | sliding B1 | 23.2 | 10.1 | 2.29x | 0.1 | 81.3x | wv::wv_kernel<true, true> 6.0; wv::wv_merge 2.6 | 23.4 / 10.3 / 2.27x |
| verify 1 | full B1 | 36.6 | 18.4 | 1.99x | 4.3 | 4.3x | wv9::wv9_kernel<64, 6, 2, 1, 0> 12.3; wv9::wv_merge 5.3; _pre_kernel_r 1.2 | 35.9 / 18.2 / 1.97x |
| verify 16 | sliding B16 | 29.5 | 15.7 | 1.88x | 1.9 | 8.4x | wv9::wv9_kernel<64, 6, 2, 1, 0> 8.1; _pre_kernel_r 3.0; wv9t::merge_t<8> 2.3 | 29.7 / 15.7 / 1.89x |
| verify 16 | full B16 | 207.0 | 119.7 | 1.73x | 63.4 | 1.9x | wv9::wv9_kernel<128, 4, 2, 1, 32> 113.3; wv9t::merge_tu<8> 10.0; _pre_kernel_r 1.7 | 206.0 / 119.3 / 1.73x |
| verify 32 | sliding B32 | 35.0 | 19.1 | 1.83x | 3.7 | 5.1x | wv9::wv9_kernel<64, 6, 2, 1, 0> 11.7; _pre_kernel_r 3.1; wv9t::merge_t<4> 2.4 | 35.1 / 19.1 / 1.84x |
| verify 32 | full B32 | 392.9 | 220.1 | 1.79x | 126.8 | 1.7x | wv9::wv9_kernel<128, 4, 2, 1, 32> 215.9; wv9t::merge_tu<8> 10.3; _pre_kernel_r 1.8 | 392.6 / 220.3 / 1.78x |

Per-load speedups (a load = 46 x sliding + 16 x full of its shape; the score is the geometric mean over the six loads):
decode 1 2.41x, decode 16 2.36x, decode 32 2.20x, verify 1 2.18x, verify 16 1.77x, verify 32 1.79x -> **2.102x** (scored run: 2.089x).
Reproduced exactly from the table above: geomean of (sum of weight x SGLang time) / (sum of weight x our time) per load.
The shapes with the largest remaining gap to the floor, and why: full-layer decode at B16/B32 runs at 69-70% of the
floor (C1 moves 3.3 / 3.7 TB/s of K/V against a measured 3.7 TB/s gather ceiling for 128-byte rows), full-layer verify at 53-58% (
`wv9` is balanced at ~2.4-2.5k cycles per 128-key tile across loader, transposer and consumers, so no single-role fix pays);
the B1 shapes (sliding d1/v1, full d1/v1: 7.2 / 10.1 / 17.3 / 18.4 us) are latency-bound chains; closing them needs a
different (one-node) design, not tuning (NOTES "ROUND 10 STAGE A HANDOFF", gap list).

## 3. Requirements

| | |
|---|---|
| GPU | **Hopper sm_90a (H100 / H200)** for the shipped build: `wv9` and `wv` use wgmma (FP8 e4m3, SS and RS), `setmaxnreg`, `cp.async.mbarrier.arrive.noinc`, `fence.proxy.async`; `wv9`, `wv`, `sl` use PDL (`griddepcontrol`); `sl` uses thread-block clusters + DSMEM (cluster size up to 16 = non-portable). `c1` is plain `mma.sync` + `cp.async`. All timings are H200 (132 SMs, 4.8 TB/s floor); the split counts in the table assume 132 SMs. |
| shared memory | `wv9` 156,840 / 205,944 / 214,792 B per CTA (1 CTA/SM, needs the 227 KB opt-in), `wv` 107,520 B (2 CTAs/SM), `c1` 108,560 B (2 stages: 75,792 B), `sl` up to the opt-in limit (sized by the caller; `sl_clusters()` says whether a cluster can be co-scheduled). |
| toolchain | built and SASS-checked with nvcc 13.4 (`CUDA_HOME=/usr/local/cuda-13.4`), torch 2.14.1+cu130, Triton 3.8.0 (C++20 as torch requires). Not tried with other versions. |
| head layout | **Hq = 16, Hkv = 2, head_dim = 64** (TP8 of Muse Spark; GQA group 8, hard-wired: M = 64 = 8 tokens x 8 heads for wgmma). dp heads (128 / 16) go to the fallback. |
| KV cache | **FP8 E4M3**, K and V each `[pages, page_size, 2, 64]` contiguous: one 128-byte row per token holding both kv heads; per-tensor fp32 scales `k_scale`, `v_scale` (key = e4m3 x k_scale), applied (tested at 1 and 1/64). Fewer than 2^31 rows (`c1`). |
| page size | any power of two for `wv9`, `wv`, `sl` (tested 1, 16, 64); any size >= 1 for `c1`. Others -> fallback. |
| q_len | `c1`: 1; `sl`: 1..8; `wv`: 1..8 (routed at 2..8); `wv9`: 1..8 (routed at 2..8). More than 8 -> fallback. Block tokens are causal inside the block. |
| batch | `wv9` token-uniform split: B <= 32 (one warp scans the requests); static splits: any B, up to 192 splits per request (`wv_merge`), <= 8 for `merge_t`; `sl` verify: routed up to B 40, decode: any; `wv9` sliding verify: B 16..40. B > 32 full-layer verify and B > 40 sliding verify -> fallback. |
| window | 0 (full) or <= 4096 (Muse: 2048, with RoPE theta 5e5). Full layers have no RoPE. |
| inputs | `qkv` bf16 `[B*L, >= 2304]` = q 16x64 | k 2x64 | v 2x64 | gate 16x64 (unit column stride, 16-byte aligned rows, stride multiple of 8), `positions`, `cache_loc` (int64, flat row of each new token), `seq_lens` (int32, cached tokens; the block starts at that position), int32 page table `[B, max_pages]` whose width x page_size covers `seq_len + q_len` (the kernels size their grids from it), the cache pools. `cache_loc` must be the page-table row of position `seq_len + j` (the `wv9` kernel reads the new tokens' K/V back through the page table after the pre-kernel stored them; the fused kernels attend them from smem). FA3's `scheduler_metadata` is ignored. |
| graph capture | no host syncs, no value-dependent branching; routing depends on the config dict and the page-table shape. Build `MuseAttention` and run one eager call per shape before capture (kernel attributes, cluster-occupancy queries, per-device state). |

## 4. Routing and its measured basis (`muse_attn/routing.py`)

`choose_route(cfg, max_tok, caps)` is a pure function; `tests/test_routing_vs_board.py` shows it equals the challenge file's
`_choice` (judge view: sm_90a, FA3 present, every build served) on 44,064 tp8 shape combinations (B 1..64 around every
threshold, q_len 1..8, pages 1/3/16/64, windows 0/2048/4096, page-table capacities around the span guard). Rules, in order:

1. **Tuned table**, if page = 1 and the attended span (page-table capacity, capped at the window) is within 0.8..1.25 x the span
   tuned at (sliding 2048; full 83,000):

| (layer, B, L) | route | measured basis (judge medians; "in-sweep" times include ~4.8 us of graph overhead) |
|---|---|---|
| sliding, 1, 1 | `sl` NS 16, pull merge | R3-1 `2e0dda1d`: judge 6.41 us vs 10.15 us for the K1 Triton route it replaced; push merge rejected on the judge (R4-6 `1c880d5c`) |
| sliding, 16, 1 | `sl` NS 6, push | R4-1 `b3dde664` in-sweep 13.18 (NS 4 13.54); co-residency: 39 clusters of 6 on 132 SMs |
| sliding, 32, 1 | `sl` NS 7, push | in-sweep 17.31 (NS 6 17.41, NS 8 19.84): 32 clusters of 7 are exactly co-resident |
| full, 1, 1 | `sl` NS 2 x 132 clusters + `sl_merge` | R4-2 `a653b762`: judge 15.86 us; in-sweep 19.55 vs K1 22.78 (both incl. ~4.8 us graph overhead); final 17.3 us (check `5ac71a49`) vs SGLang 31.5 |
| full, 16 / 32, 1 | `c1` chunk 5120, gs 32 | check 2 `ae957740`: 95.6 / 185.4 us (2.10x / 2.07x); F-e 91.5 / 179.8 |
| sliding, 1, 8 | `wv` 33 splits | R4-4 `5e8f950e` in-sweep 13.89 vs SL 15.9; R4-5 `4f8f5336` judge 10.56 vs SL 12.6; F-e 10.1 vs SGLang 23.2 |
| full, 1, 8 | `wv9` cfg 0, 132 splits (+ `wv_merge`) | R9 F2 `c94d30f8` 18.10 vs wv 22.0; R10-2 `41c942ba` x1.55-1.58 vs hybrid FA3 off-guard |
| full, 16 / 32, 8 | `wv9` cfg 2 (TU, G = 132) + `merge_tu` | R10-4 `67d1cefb` TU vs static x1.021 / x1.046; F-e judge 119.7 / 220.1 vs the h128 FA3 route 161.5 / 297.4 (x1.35) |
| sliding, 16 / 32, 8 | `wv9` cfg 0 (8 / 4 splits) + `merge_t` + `_pre_kernel_r` | R10-5 `ff0698ab` B16 x1.072 vs `sl` n6/w16, B32 x1.29; F-e judge 15.7 / 19.1 vs 17.0 / 26.0 for the SL routes (cand_r9_frozen_b) |

2. sliding verify with 16 <= B <= 40: `wv9` cfg 0, `128 // B` splits (B24 x1.38, B32 x1.29, B40 x1.78 vs `sl`; B16 x1.05-1.08 also at q_len 4, page 16 + kv 1/64,
   ctx 3K; **B8 only x1.025, so B < 16 stays on `sl`**) - labs `41c942ba`, `ff0698ab`.
3. other sliding shapes: `sl` (decode any batch, verify B <= 40) with `heuristic_sl` cluster sizes (16 / 8 / 6 / 7; co-residency argument above); verify B 9..16 on the 16-warp variant.
4. full-layer verify (any page-table span): B1 `wv9` cfg 0 / 132 splits; B2..4 cfg 1 (BN128 SYNC, `128 // B` splits: static beats TU there, R10-4: B4 x1.50 vs x1.37, B2 x1.49 vs x1.11 over FA3 hybrid);
   B5..32 cfg 2 (TU: x1.35 B8, x1.40 B24, mixed lengths x1.7-3.9, q_len 4 x1.33, page 64 + kv x1.19, ctx 50K x1.32 vs the FA3 h128 route).
5. other verify (full B > 32, sliding B > 40, non-power-of-two pages, window > 4096, q_len > 8) and dp heads: **fallback to SGLang's FA3 path**.
6. other decode: `c1` with `heuristic_c1` (full layers: fewest waves of 2 CTAs/SM at ~5K-key chunks; sliding decode that `sl` cannot take: one CTA per SM).

Interpolated, not measured on the H200 (Opus review r10e m1): full verify B3 and B5..7, sliding verify B17..23, 25..31, 33..39, and TU at contexts < 3K; every
neighbour on both sides is 1.05-1.5x faster than the challenge's earlier routes and local replays/poison tests cover correctness.

## 5. Correctness evidence

**What exists for the kernels as they ran on the H200 (the challenge file; every timed judge call is checked against the reference):**

* Judge: 16/16 tests and the 12 scored shapes pass, in check `5ac71a49` and in the scored run `89cbcc51` (each timed call is reference-checked).
* H200 labs: ~4,500 reference-checked replays of the r9/r10 routes, 0 bad (`wv9`, TU, `merge_t`, `merge_tu`, sliding routes; PRESUBMIT_opus_r10e).
* Opus pre-submit review r9b (`PRESUBMIT_opus_r9b.md`): `wv9` read in full (barrier counts 64/64/320, parity cannot alias, release by all consumers and
  transposers, proxy fences, V^T WAR, SYNC/OVL waits); sm_90a SASS 168 regs / 0 spills, no access to in-flight wgmma registers (linear scan, 0 hits);
  1,212 judge-like replays (capture once, fresh inputs, 256 MB L2 flush, `reference.check_implementation` per replay) on 12 `wv9` shapes, 0 bad.
* Opus pre-submit review r10e (`PRESUBMIT_opus_r10e.md`, verdict CLEAN): `merge_t` / `merge_tu` and the TU paths read in full; PDL contract verified in
  sm_90a SASS; TU slot coverage proven three ways (CPU model of the device integer formulas, 60,000 random cases, 0 bad; NaN-poisoned workspaces on the GPU,
  132 shapes, 0 bad; sanitizer); 38 shapes / 1,178 judge-like replays, 0 bad; capture-first 4/4. Sanitizer (local emulation build): memcheck 0, synccheck 0,
  racecheck 0 (cp.async build with `--racecheck-memcpy-async no`, and the `-DWV9_SYNC_LOAD` build), positive control fires (2 hazards).
* Kimi review r10e (`dev/research/kimi_presubmit_attention_r10e.md`, CLEAN): 20,056 TU geometries + 1,120 static geometries enumerated (exact-once tile coverage,
  exact-once slot writes, `ns + batch` bound); 61 judge-like cases / 183 graph replays, 0 failures (worst error/bound 0.645); memcheck/synccheck/racecheck 0 on `merge_t`, `merge_tu`.
* Earlier kernels: `sl` racecheck found the cp.async/new-token store hazard in round 3 (fixed by the `__syncthreads`; racecheck 0 / memcheck 0 / synccheck 0 on the
  shipped routes, round-4 fix stage); `wv` verified by self-check on the H200 (error 0.0019 vs the FP8-query FP32 reference) and 35 emulation cases;
  `c1` judge-checked in every file since check 2 (`ae957740`).

**What this package adds (all outputs in `evidence/`, run on the local RTX 5070 Ti = sm_120; wgmma / setmaxnreg kernels run as the mma.sync emulation build):**

* **Correctness against the reference** - `tests/test_correctness.py --set all` (`evidence/test_correctness_all.log`): **63 / 63 shapes pass `reference.check_implementation`**
  (the judge's check: FP8-query-aware tolerance, per-row bound, new-cache-entry check, NaN/Inf): the 16 judge tests, the 12 scored shapes and 35 route/nearby shapes chosen to touch every
  kernel instance and launch variant (`wv9` cfg 0/1/2 static and TU incl. T < G empty CTAs, `merge_t<4>` / `<8>`, `merge_tu`, `wv_merge`, `wv`, `sl` decode / verify / 16-warp / push / 132-cluster full layer,
  `c1` with the heuristic chunks; pages 1 / 16 / 64; kv_scale 1 and 1/64; fixed / agentic / mixed length spreads; normal / soft / coherent / edges keys; contexts 10 .. 1,048,576).
  57 of the 63 run our kernels: each is checked eagerly and then captured once in a CUDA graph and **replayed on 3 fresh draws of the input** (171 reference-checked graph replays), all pass. A second run with another seed and 5 replays per shape (`test_correctness_seed99.log`: 63/63, 285 graph replays) also passes.
  Worst eager error / bound 0.70 (the judge's own test "batch 2, ctx 100000, full, q_len 8"), worst row 0.22 of its 5x bound. The other 6 shapes (dp heads, full verify B33, sliding verify B41, ...) take
  the `fa3` route and run a stand-in (the reference math), which only checks the plumbing.
* **Bit-identity with the challenge file's kernels** - `tests/test_identity.py --set all` (`evidence/test_identity_all.log`): the same input is run through the board file's `kernel_fn` and through `MuseAttention`:
  **44 / 44 shapes whose route uses the same kernel family produce bit-identical output and bit-identical new K/V cache rows** (all of `c1`, `sl`, `wv`, `wv9` incl. the TU, static and `wv_merge` routes; the second input draw `test_identity_seed4242.log` is 44/44 again). The 2 remaining
  shapes are routed to the fallback here and to the board's local C1-verify kernel there (different algorithms; relative difference 4e-3, both within the reference tolerance).
* **Launchers beyond the routed configurations** - `tests/test_launchers.py` (`evidence/test_launchers.log`): 55 / 55 pass (2 more do not fit the card's shared memory): `wv9` static splits 1..192 at
  both static configs (merge selection `merge_t<4>` / `<8>` up to 8 splits, `wv_merge` above), token-uniform G = 1..192 and B = 1 / 32, `wv` 1..192 splits, `c1` chunk / group sizes, `sl` cluster sizes 1..8,
  multi-cluster full layers, push and 16-warp variants - so the entry points are general, not only correct at the tuned configurations.
* **Routing** - `tests/test_routing_vs_board.py` (`evidence/routing_vs_board.txt`): 0 differences with the board's `_choice` on 44,064 tp8 shape combinations (windows 0 / 2048 / 4096).
* **Sanitizers** (`tests/run_sanitizer.sh`, 12 shapes covering every instance that fits the card; `evidence/sanitizer_*.log`; emulation build): **memcheck 0 errors, synccheck 0 errors, racecheck 0 hazards**
  (cp.async build, `--racecheck-memcpy-async no`), racecheck 0 hazards on the `-DWV9_SYNC_LOAD` build (synchronous copies + plain mbarrier arrive, so the cp.async ring's ordering is checkable); the **positive control**
  (async-copy tracking on, one TU shape) reports 3-4 hazards (the count varies between runs) in `wv9_kernel` (the known cp.async.mbarrier class), i.e. the filter is live. These sanitizer runs repeat the reviews' runs on the cleaned sources.
* **Static PDL check on sm_90a SASS** (`tools/pdl_check.py`, `evidence/pdl_check.txt`): every merge kernel (`merge_t<4/8>`, `merge_tu<8>`, `wv9::wv_merge`, `wv::wv_merge`, `sl::sl_merge`) issues only plain input loads before
  `griddepcontrol.wait` and all partial loads (`LDG.E[.128].STRONG.GPU`) after it; none of the primary kernels (`wv9_kernel`, `wv_kernel`, `sl_kernel`, `dec_kernel`) contains a wait.
* **The whole package cross-builds for sm_90a** (`tools/prebuild.py --arch 90`, no emulation flags): 15 kernels, `evidence/res_usage_sm90a.txt` (`wv9_kernel` 168 registers, 0 spills; `sl_kernel` 125-128; `c1` 156-157 + 32-byte stack frame).

What those local runs do **not** cover: see section 7 (sm_90a execution, wgmma / `setmaxnreg` / real `cp.async.mbarrier` under a sanitizer; `sl` clusters of 16 CTAs, which the local card cannot launch - `sl_clusters()` returns 0 and the geometry
falls back to 8 CTAs, which is what the tests above ran - and the 16-warp `sl` kernel, which ran at 8 CTAs per cluster).

## 6. SASS identity: the cleaned kernels are the measured kernels

Method (`tools/sass_compare.py`, `tools/run_sass_compare.sh`): the board file's CUDA strings are extracted byte-exact by `ast`
(`tools/extract_board_sources.py`); both sides are compiled with `torch.utils.cpp_extension.load_inline`, `-O3
-gencode=arch=compute_90a,code=sm_90a`, nvcc 13.4 (no sm_90a GPU is needed to build), disassembled with `cuobjdump -sass`, and compared kernel by kernel
(instruction text and 128-bit encodings; "strict" = both identical). Template parameters that were fixed in every shipped instance were folded, so the mangled names differ; `tools/pairs_*.txt` maps them.

| file | board kernel | cleaned kernel | SASS lines (board / clean) | load_inline build | plain `nvcc -arch=sm_90a -cubin` |
|---|---|---|---:|---|---|
| wv9.cu / wv9_merge.cuh | `wv9::wv9_kernel<64, 6, 2, 1, 0>(wv9::Params)` | `wv9::wv9_kernel<64, 6, 1, false>(wv9::Params)` | 2056 / 2056 | **identical (strict)** | **identical (strict)** |
| wv9.cu / wv9_merge.cuh | `wv9::wv9_kernel<128, 4, 2, 0, 0>(wv9::Params)` | `wv9::wv9_kernel<128, 4, 0, false>(wv9::Params)` | 2440 / 2440 | **identical (strict)** | **identical (strict)** |
| wv9.cu / wv9_merge.cuh | `wv9::wv9_kernel<128, 4, 2, 1, 32>(wv9::Params)` | `wv9::wv9_kernel<128, 4, 1, true>(wv9::Params)` | 3632 / 3632 | **identical (strict)** | **identical (strict)** |
| wv9.cu / wv9_merge.cuh | `wv9::wv_merge(wv9::Params)` | `wv9::wv_merge(wv9::Params)` | 864 / 616 | **DIFFERENT** | **DIFFERENT** |
| wv9.cu / wv9_merge.cuh | `wv9t::merge_t<4>(wv9t::MParams)` | `wv9t::merge_t<4>(wv9t::MParams)` | 288 / 288 | **identical (strict)** | **identical (strict)** |
| wv9.cu / wv9_merge.cuh | `wv9t::merge_t<8>(wv9t::MParams)` | `wv9t::merge_t<8>(wv9t::MParams)` | 384 / 384 | **identical (strict)** | **identical (strict)** |
| wv9.cu / wv9_merge.cuh | `wv9t::merge_tu<8>(wv9t::MParams)` | `wv9t::merge_tu<8>(wv9t::MParams)` | 720 / 720 | **identical (strict)** | **identical (strict)** |
| c1_decode.cu | `c1::dec_kernel<4, 3, false>(c1::Params)` | `c1::dec_kernel<3>(c1::Params)` | 6640 / 6640 | **identical (strict)** | **identical (strict)** |
| c1_decode.cu | `c1::dec_kernel<4, 2, false>(c1::Params)` | `c1::dec_kernel<2>(c1::Params)` | 6288 / 6288 | **identical (strict)** | **identical (strict)** |
| sl_sliding.cu | `sl::sl_kernel<false, 8, 0>(sl::Params)` | `sl::sl_kernel<false, 8>(sl::Params)` | 2272 / 2272 | **identical (strict)** | **identical (strict)** |
| sl_sliding.cu | `sl::sl_kernel<true, 8, 0>(sl::Params)` | `sl::sl_kernel<true, 8>(sl::Params)` | 3096 / 3096 | **identical (strict)** | **identical (strict)** |
| sl_sliding.cu | `sl::sl_kernel<true, 16, 1>(sl::Params)` | `sl::sl_kernel<true, 16>(sl::Params)` | 3104 / 3104 | **identical (strict)** | **identical (strict)** |
| sl_sliding.cu | `sl::sl_merge(sl::Params, int)` | `sl::sl_merge(sl::Params, int)` | 680 / 680 | **identical (strict)** | **identical (strict)** |
| wv_verify_b1.cu | `wv::wv_kernel<true, true>(wv::Params)` | `wv::wv_kernel(wv::Params)` | 1928 / 1928 | **identical (strict)** | **identical (strict)** |
| wv_verify_b1.cu | `wv::wv_merge(wv::Params)` | `wv::wv_merge(wv::Params)` | 608 / 608 | **identical (strict)** | **identical (strict)** |

**14 of 15 shipped kernel pairs are byte-identical (instruction text and encodings); the one exception is `wv9::wv_merge`, see below.** Raw outputs: `evidence/sass_*.txt`, `evidence/sass_nvcc_*.txt`; resource usage of the whole package built for sm_90a: `evidence/res_usage_sm90a.txt` (all 15 kernels, no spills; `c1` has a 32-byte stack frame for sincosf's slow path, as the board).

How strictness was kept: only compile-time-dead code was removed (false `if constexpr` branches, PROF/STAMP/FUSE/LOADONLY paths, unreferenced helpers, unshipped template
instances and launcher branches), live statements were not touched, and every `Params` struct keeps the **byte layout** of the validated build. That last point is not cosmetic: with
the parameter block shrunk, ptxas schedules the `wv9` prologue differently and no kernel stays identical (measured: 2008 vs 2056 SASS lines, labels included, for the BN64 kernel); with the layout kept,
all three main kernels are byte-identical. The `reserved_*` members are never read; a few side-effecting residues of removed variants (the unused `qfull` mbarrier init in `wv9_kernel`, the
`p.L` runtime member of `c1`) are kept for the same reason and marked in the source. **The only intentional exception is `wv9::wv_merge`**: its dead `tu_bn` branch (the review's
M5: `merge_tu` replaced it for TU) is removed as requested, so its SASS is 616 lines instead of 864; the PDL check on the new SASS passes (2 gate loads before `griddepcontrol.wait`, 18
`LDG.STRONG.GPU` after), and its outputs are bit-identical to the board's in the identity test (the full-layer verify B1-B4 routes use it), but **its speed on the H200 is not measured** (it serves full-layer verify at B1-4; 5.3 us of
the 18.4 us B1 shape). `evidence/wv_merge_difference.txt` (tools/sass_opcode_diff.py): same registers (80), stack (0) and smem (11,264 B); the opcodes that differ are the integer-division, shuffle-scan, address and branch instructions of the removed block;
every floating-point instruction (FADD x30, FFMA x102, FMUL x51, MUFU.EX2 x18), the `LDG.STRONG.GPU` loads, `STG`, `LDS`/`STS`, the barrier and `ACQBULK` have the same counts.

## 7. What is still unmeasured or unproven

* **No run of the cleaned package on an sm_90a GPU.** Its kernels are byte-identical in SASS to the ones the judge ran (6 of 7 `wv9` kernels, all `c1` / `sl` / `wv` kernels), the
  host launchers and the Python glue are new and were exercised only on sm_120 (emulation build for `wv9` / `wv`; native for `c1` / `sl`).
  A first H200 session should run `tests/test_correctness.py` and `tests/test_identity.py` unchanged.
* **`wv9::wv_merge` (full-layer verify at B1-4) is not SASS-identical** (dead branch removed): same registers (80), same smem (11,264 B), same FP/memory instruction counts,
  PDL check clean, outputs bit-identical locally; speed on the H200 unmeasured (expected within noise: 5.3 us of the 18.4 us B1 shape).
* **compute-sanitizer on the real sm_90a path** (QGMMA, `setmaxnreg`, ST 4/6 rings, BN128 TU, real `cp.async.mbarrier` completion): never run (the judge forbids processes; no H200
  session happened). Local sanitizers cover the emulation build, which shares every non-MMA line (roles, mbarriers, cp.async ring, transposer, masks, merges) but runs mma.sync,
  BN64/ST3 for TU and 1 stage for BN128 SYNC. Also local-only or not at all: `sl` clusters of more than 8 CTAs (non-portable; the local card cannot launch them, `sl_clusters()` returns 0, so the geometry
  falls back to 8 CTAs - the B1 sliding decode route NS 16 and verify B <= 4 ran as NS 8), the 16-warp `sl` verify kernel at its shipped NS 6 (ran at NS 8; smem), the `sl` push merge in verify,
  `c1` with 3 stages (the card fits 2). Their device code is SASS-identical to the code the judge ran.
* **Interpolated routes** (no H200 measurement at that exact batch size): full verify B3, B5-7; sliding verify B17-23, B25-31, B33-39; TU at contexts below 3K tokens.
* **Other GPUs / SM counts**: everything was tuned on one H200 (132 SMs, HBM3e 4.8 TB/s). H100 SXM (also 132 SMs, ~3.35 TB/s) should run the same binaries; its optimum for chunk /
  split counts is unmeasured. Parts with a different SM count need `NUM_SMS` and the `128 // B` split rules revisited.
* **Contexts far from 80K**: the table is guarded to 0.8-1.25 x the tuned span; outside it the heuristics apply (measured on the judge only for the 16 tests, which are correctness
  checks, not timings). Verify at contexts 16K-120K was measured in the r10 labs; decode far from 80K was not re-tuned.
* **SGLang integration**: not built or run (no SGLang in the development image). `muse_attn/fallback.py` is a transcription of `baseline.py`'s imports and calls, untested here.
* **Full-model effect**: only the attention step is measured, with the judge's per-graph replay overhead (about 4 us) subtracted; real decode graphs contain many layers and the per-layer launch cost differs.

## 8. Known limitations

* Fixed head layout (16 / 2 / 64), q_len <= 8, window <= 4096, power-of-two pages for the wgmma/cluster kernels; tuned for Muse Spark's two layer types (2048-token sliding window with RoPE, full attention without).
* Split counts and cluster sizes are constants tuned for 132 SMs; the token-uniform split uses G = 132 CTAs.
* `wv9` token-uniform split handles B <= 32 requests (segment table of 32 per CTA, one warp scans the lengths); larger batches use the fallback.
* Outputs and workspaces (`out`, `q8`, partials `ws` / `wsl`, `c1`'s workspaces) are allocated with the torch allocator on every call (graph-safe, they live in the capture's pool); a production
  integration would pass preallocated buffers.
* The `static bool` kernel-attribute guards in the launchers are per process, not per device (a process driving several GPUs would need per-device guards); the launchers have no `CUDAGuard`.
* `c1` needs a persistent zero-initialised counter buffer (`MuseAttention` owns one per device); it must not be shared by launches that can overlap in time, and an aborted launch leaves it dirty.
* Page-table capacity bounds the work: the grids are sized from `page_table.shape[1] * page_size`, so a request longer than that silently loses its tail (the launchers cannot check lengths without a sync).
* `cache_loc` must not alias a cached row of any request of the batch (the fused kernels do not order their cache stores against other CTAs' loads).
* The emulation build (`-DWV_EMU`) needs sm_90+ PTX features and is far slower than the real wgmma path; it exists for local testing, not for shipping.
* Static splits lose to FA3 when the batch's lengths are heavily skewed (the longest request sets the time while the others' SMs idle). The static routes in use are the sliding-window ones (every
  request attends <= 2048 keys, so lengths do not matter), full-layer verify B2-4 (x1.29 over FA3 even on mixed lengths at B4, R10-4) and B1; everything in between uses the token-uniform split.

## 9. Plugging it into SGLang

What the image gives us (read from `baseline.py` only; SGLang itself is not installed here and nothing was downloaded): the step to replace is
`MuseSpark1xAttention.gated_attention` of SGLang commit `a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f`, which today runs

| step | import in `baseline.py` |
|---|---|
| q/k RMSNorm (+ RoPE on sliding layers) | `sglang.kernels.ops.muse_spark_v12.fused_qk_norm.FusedQKNorm` |
| E4M3 store of the new k/v | `sglang.kernels.ops.kvcache.kvcache.store_cache` |
| q -> E4M3, paged attention | `sgl_kernel.flash_attn.flash_attn_with_kvcache` (FA3; `get_scheduler_metadata` of the same module builds the per-step schedule that the problem passes in) |
| output norm x sigmoid(gate) | `sglang.kernels.ops.muse_spark_v12.norm_gate.rms_norm_gate` |

One call to `MuseAttention` replaces all four steps for the shapes the route table covers: it takes the fused `qkv` projection output (including the gate), the step's `positions`,
`cache_loc`, `seq_lens` (= `cache_seqlens - q_len`) and `page_table`, the K/V pools and scales, and returns the bf16 attention output **after** the final norm x gate (so the
`rms_norm_gate` call is skipped on that path too). Everything else (`routing.choose_route` returns `FA3`) stays on the existing code, which is why `fallback.py` can be replaced by
"return to the current branch" in the backend. Suggested wiring:

1. construct `MuseAttention(fallback=<existing path>)` once per process and device, before CUDA-graph capture (it JIT-builds the extension: 21 s for all four sources locally, the judge's two corresponding modules took 49 s + 38 s; or
   precompile `csrc/*.cu` into `sgl-kernel`: each file is self-contained device code plus a ~100-line torch launcher at its end, nothing else depends on torch);
2. call `attn(data)` where the FusedQKNorm -> store_cache -> FA3 -> rms_norm_gate chain is called now; routing only looks at `config` and the page-table *shape*, so it is capture-safe and the choice is fixed per captured graph;
3. the verify path (`q_len` 2..8, the speculative recipe) and the decode path (`q_len` 1) are separate graphs in SGLang, which matches the route table's keys;
4. `scheduler_metadata` is not needed by any of these kernels; layers served by them can skip building it.

Open questions for the backend owner (not answerable from this image): which backend class owns `gated_attention`'s attention call and how it hands over the pools and page table; whether SGLang's
speculative verify block is always `q_len` 8 or can be shorter (the kernels accept 1..8); preallocated-workspace plumbing for the CUDA-graph runner.

## 10. Reproducing

```bash
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge            # repo root; CUDA_HOME=/usr/local/cuda-13.4
PY=.venv-judge/bin/python
# SASS identity (CPU only: nvcc + cuobjdump; sm_90a cross-compile)
OKC_NOLOCK=1 dev/gpurun dev/upstream/attention_decode/tools/run_sass_compare.sh
OKC_NOLOCK=1 dev/gpurun $PY dev/upstream/attention_decode/tools/pdl_check.py dev/upstream/attention_decode/csrc/{c1_decode,sl_sliding,wv_verify_b1,wv9}.cu --include dev/upstream/attention_decode/csrc
# routing table vs the challenge file (CPU only)
OKC_NOLOCK=1 dev/gpurun $PY dev/upstream/attention_decode/tests/test_routing_vs_board.py
# pre-build (CPU only) then the GPU tests (local card = sm_120, emulation build for wv9 / wv)
OKC_NOLOCK=1 dev/gpurun $PY dev/upstream/attention_decode/tools/prebuild.py --arch 120 --board
dev/gpurun $PY dev/upstream/attention_decode/tests/test_correctness.py --set all
dev/gpurun $PY dev/upstream/attention_decode/tests/test_identity.py --set all
dev/gpurun dev/upstream/attention_decode/tests/run_sanitizer.sh memcheck      # synccheck, racecheck, racecheck-syncload
```
On an H200 the same commands run the shipped sm_90a build (no emulation flags are added there).

