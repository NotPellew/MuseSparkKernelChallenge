# Research: H200 GQA decode / 8-token verify over paged FP8 KV

Team NotPellew — independent research report for `muse_attention_decode`

## Bottom line

**[I] The fastest low-risk next experiment is already present but unmeasured on H200: `cand_r2a.py`'s FA3 “hdim-128” path.** View the two 64-dimensional KV heads as one 128-dimensional KV head, use block-diagonal FP8 Q, and let FA3 gather one 128-byte K row and one 128-byte V row per token. It is source-compatible with page 1 and causal `L=8`. My best estimate is **1.65–1.70× overall**, up from 1.469×, if it is used only where it wins.

**[I] That is not enough for 2.3×.** The main follow-on should be a custom verify kernel with two independent `M=64` consumer warpgroups per request (one per KV head), a producer warpgroup sharing 128-byte K/V gathers, native Hopper WGMMA, and overlapped QK / softmax / PV. Unlike the FA3-128 trick, this does not double nominal QK/PV work. A plausible midpoint scenario is about **2.0× overall** with the current decode kernels.

**[I] Reaching 2.3× also requires a small-shape latency campaign.** The 46×-weighted sliding layers and the B1 full layers must lose several microseconds each through fewer/ cheaper split reductions, compact kernels, and fewer launches. A concrete target envelope below reaches 2.40× on paper; it is a requirement envelope, not a performance promise.

**[V] No other examined in-image package is a general drop-in for the scored shapes.** FlashInfer XQA rejects page 1; HPC-Ops requires head dim 128, page 64, and `L<=4`; TileLang has components but no dense paged-FP8 GQA verify kernel matching this task. FlashInfer FA2 can cover the math but has host-planning and conversion/launch disadvantages.

### Evidence notation and measurement boundary

- **[V]** = verified by reading the cited source or the repository's recorded H200 result.
- **[I]** = inference, derived estimate, or recommendation; not measured in this research.
- All new timing ranges and score projections below are **[I]**. In compatibility tables, support/constraint statements are **[V]** and verdict/performance entries are **[I]**. I did **not** run `okc`, submit jobs, or benchmark the H200. I did not execute or build downloaded source. The local GPU is SM120 and is not a substitute for these H200 estimates.

Primary baseline: judge run `ae957740b3a744d3`, 1.468997×, recorded in `problems/attention_decode/profiles/cand_c1.ae957740b3a744d3.txt:1-23`. The 64-byte versus 128-byte gather calibration and C1 results are in `problems/attention_decode/NOTES.md:82-88,116-126` and the H200 lab facts are in `dev/h200_lab/RESULTS.md:9-20`.

## Shape abbreviations and current timings

All times are judge microseconds from the brief. `S` = sliding, `F` = full, `D` = decode `L=1`, `V` = verify `L=8`.

| Shape | Current | Shape | Current |
|---|---:|---|---:|
| SD1 | 10.6 | SV1 | 19.4 |
| FD1 | 18.8 | FV1 | 29.8 |
| SD16 | 14.8 | SV16 | 24.0 |
| FD16 | 95.6 | FV16 | 197.3 |
| SD32 | 17.3 | SV32 | 29.7 |
| FD32 | 185.4 | FV32 | 381.9 |

**[V] The full-decode kernel is not the main remaining weakness.** C1 achieves about 3.36/3.46 TB/s on FD16/FD32 against the measured 3.75 TB/s 128-byte gather-only ceiling (`NOTES.md:116-123`). The weak spots are verify, especially FV16/FV32, and small-shape latency.

---

# A. In-image, callable now

## 1. FA3 hdim-128 two-KV-head view — do this first

**Difficulty: low.** The implementation already exists in `problems/attention_decode/cand_r2a.py`: `_pre_kernel(..., Q128)` at lines 1769-1803, `_run_h128` at lines 1918-1946, and the split sweep at lines 2314-2319. It needs H200 measurement and per-shape selection, not a new kernel.

### What is verified

**[V] The algebra is exact in exact arithmetic.** For KV group 0, form `[q_h, 0]`; for group 1, `[0, q_h]`. A 128-dimensional dot product then touches only the intended 64-dimensional K half. The same holds for V; the post-kernel selects the appropriate output half. FP8 zero is exact. Keep the existing explicit softmax scale `5.473/8`: the mathematical head dimension is still 64, so no `1/sqrt(128)` substitution is wanted. Local implementation: `cand_r2a.py:1771-1798,1806-1820,1893-1946`.

**[V] FA3 supports the required API and page sizes.** `flash_attn_with_kvcache` accepts FP8 Q/K/V, GQA, bottom-right causal masks, `num_splits`, `pack_gqa`, and arbitrary page sizes including 1:

- API and page-size contract: [`flash_attn_interface.py:953-987,1007-1035`](https://github.com/sgl-project/sgl-attn/blob/f89bc230/hopper/flash_attn_interface.py#L953-L1035).
- FP8 head-dim 128 dispatch: [`flash_api.cpp:320-343`](https://github.com/sgl-project/sgl-attn/blob/f89bc230/hopper/flash_api.cpp#L320-L343).
- PackGQA is forced for non-TMA paged KV and for split KV: [`run_mha_fwd` / `get_pack_gqa`, `flash_api.cpp:351-368,410-423`](https://github.com/sgl-project/sgl-attn/blob/f89bc230/hopper/flash_api.cpp#L351-L423).

**[V] The memory path really changes from 64-byte rows to 128-byte rows.** `PagedKVManager` chooses 16-byte `cp.async` operations and a 128-byte row transaction when the row byte width permits (`kBlockKGmem`), then computes paged pointers and gathers K/V: [`paged_kv.h:29-49,68-77,133-153,207-280`](https://github.com/sgl-project/sgl-attn/blob/f89bc230/hopper/paged_kv.h#L29-L77). Page 1 uses this non-TMA path; TMA paged KV requires page-size divisibility by `kBlockN` and is also disabled for local attention: [`get_pagedkv_tma`, `flash_api.cpp:399-408`](https://github.com/sgl-project/sgl-attn/blob/f89bc230/hopper/flash_api.cpp#L399-L408).

**[V] The tile change is material, not just a view cast.** For FP8 on Hopper:

- Current D64 verify has `L*GQA = 8*8 = 64`, so `use_one_mma_wg` is true and the tile is `M64 x N128`.
- The D128 view has `L*GQA = 8*16 = 128`, so it uses two MMA warpgroups and a paged `M128 x N160` tile.
- Both use two K/V stages.

Sources: [`use_one_mma_wg`, `heuristics.h:10-15`](https://github.com/sgl-project/sgl-attn/blob/f89bc230/hopper/heuristics.h#L10-L15); [`tile_size_fwd_sm90`, `tile_size.h:49-68`](https://github.com/sgl-project/sgl-attn/blob/f89bc230/hopper/tile_size.h#L49-L68); [`kStages`, `flash_fwd_launch_template.h:41-59`](https://github.com/sgl-project/sgl-attn/blob/f89bc230/hopper/flash_fwd_launch_template.h#L41-L59).

**[V] Existing scheduler metadata cannot be reused for this view.** It was built for D64/Hkv=2; D128/Hkv=1 changes tiles and splits. Passing `None`, as `_run_h128` does, is correct and retains the prepare launch. `num_splits` and `pack_gqa` are exposed at `flash_attn_interface.py:979-982`; dynamic split selection is in [`flash_prepare_scheduler.cu:140-160`](https://github.com/sgl-project/sgl-attn/blob/f89bc230/hopper/flash_prepare_scheduler.cu#L140-L160).

### Why it can win—and why not automatically 2×

**[V] Measured gather ceilings:** 2.29 TB/s for 64-byte rows and 3.69–3.75 TB/s for 128-byte rows; current full-verify FA3 runs around 1.64–1.71 TB/s (`NOTES.md:82-88`; `profiles/cand_c1.ae957740b3a744d3.log:11,15`).

**[I] If the D128 view sustains 70–90% of the 128-byte gather ceiling, FV32's main kernel should move from 372 μs toward roughly 190–265 μs before pre/post/merge overheads.** This motivates the 230–280 μs end-to-end range below. Larger N tiles and two consumer warpgroups can also improve overlap.

**[I] The cost is 2× nominal QK and PV FLOPs.** Original work per token across two KV heads is `2 * M64 * D64` for each GEMM direction; the block-diagonal view performs `M128 * D128`, twice as much. The number of exponentials is unchanged (`2*64*N = 128*N` in both cases). FP8 WGMMA makes the extra FLOPs potentially hideable behind memory, but this is why the custom dual-D64-warpgroup design in section B is still needed.

### Expected per-shape result

**[I] Time ranges are end-to-end estimates, not additive with the later custom verify path.**

| Shape | Current → expected | Expected saving / ratio | Reason |
|---|---:|---:|---|
| SV1 | 19.4 → 16–19 | 0.4–3.4 μs; 1.02–1.21× | N160 gives fewer tiles; launch/combine overhead remains |
| FV1 | 29.8 → 24–28 | 1.8–5.8 μs; 1.06–1.24× | Better gather and split schedule; B1 remains latency-heavy |
| SV16 | 24.0 → 20–23 | 1–4 μs; 1.04–1.20× | Same memory bytes, better row width, more compute |
| FV16 | 197.3 → 120–150 | 47–77 μs; 1.32–1.64× | Main-kernel gather/overlap is the large win |
| SV32 | 29.7 → 24–28 | 1.7–5.7 μs; 1.06–1.24× | Extra FLOPs limit the gain on a small layer |
| FV32 | 381.9 → 230–280 | 102–152 μs; 1.36–1.66× | Move from 64-B/1.71 TB/s behavior toward 128-B gather behavior |

**[I] Decode shapes:** keep C1/K1. SD1/SD16/SD32 are unaffected; FD16/FD32 should not be replaced because C1 is already at 90–92% of the 128-byte gather ceiling. FD1 is worth a sweep but has an uncertain −2 to +4 μs outcome; do not count it as a win.

**[I] Weighted result:** with FV1/FV16/FV32 = 25/130/240 μs, the six-load geometric mean is **1.653×**. Adding SV1/SV16/SV32 = 17/21/26 μs gives **1.700×**. These are calculations from the actual 46:16 weights, not expected judge CIs.

### Implementation / experiment order

1. **[I]** Sweep the existing `_run_h128` against the current hybrid on all six verify shapes; retain the incumbent per shape. Start with `num_splits` targeting about 128 CTAs: B1 128, B16 8, B32 4, then sweep ±2×. Do not reuse D64 scheduler metadata.
2. **[I]** Test page 1 and page 64, `kv_scale=1/64`, window edges, and nearby `q_len`/batch shapes. Check the selected output half and the new K/V cache entries independently.
3. **[I]** Profile the FA3 main kernel separately. If FV32 remains above about 280 μs, stop tuning the view and implement section B rather than inferring a memory problem from end-to-end time alone.

## 2. FlashInfer XQA — useful only for page-64 full-verify comparison

**Difficulty: medium; scored-shape gain: zero.** This is not a scored candidate, but it is the closest in-image native Hopper reference for the custom verify design.

### Callable entry points and constraints

**[V]** `flashinfer.decode.xqa_batch_decode_with_kv_cache` is declared at `flashinfer/decode.py:3773-3794` ([source](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/decode.py#L3773-L3794)); the lower-level `flashinfer.xqa.xqa` is at `flashinfer/xqa.py:188-213` ([source](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/xqa.py#L188-L213)).

- **[V] Page size must be 16/32/64/128**, so page 1 and page-64-only score relevance are settled by [`gen_xqa_module`, `jit/xqa.py:53-104`](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/jit/xqa.py#L53-L104).
- **[V] Q is BF16/FP16, not FP8**, although the Hopper FP8 path converts it internally. Output can be BF16 (`jit/xqa.py:64-80`; `xqa.py:368-375`).
- **[V] `L=8` needs a bit-packed draft mask.** For linear causal verify, row `j` must expose draft columns `0..j`; `mask[b,j,0]=(1<<(j+1))-1`, `mask[b,j,1]=0` in this case. API layout: [`xqa.py:282-300`](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/xqa.py#L282-L300).
- **[V] Full `L=8`, GQA 8 uses the Hopper FP8 WGMMA path**, with 64 Q rows per CTA. Sliding-window verify, ragged Q, sinks, or `L*GQA<=32` force the generic kernel: [`xqa.py:302-307,386-429`](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/xqa.py#L302-L429).
- **[V] Split partials use scratch/semaphores and an in-kernel final reduction**, not a separate combine launch. FlashInfer's split heuristic is in `csrc/xqa/mha_sm90.cu`, `computeNbSubSeqPerSeqHopperF8MHA` and launcher ([source](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/csrc/xqa/mha_sm90.cu#L3528-L3537)).

**[I] Expected performance:** every scored shape gets **0 μs gain** because page 1 is rejected. On nearby page-64 full verify, XQA is worth benchmarking as a design reference; a 0–20% change relative to FA3 is plausible but unsupported by measurement. Sliding verify is unlikely to benefit because it uses the generic path. It still needs the task's fused pre/post work and does not share both KV heads in one 128-byte CTA gather.

### Upstream TRT-LLM distinction and warning

**[V] Upstream QGMMA XQA supports page 8/16/32/64/128, head dims 16–256, and GQA groups up to 32**, but not page 1: [`supportConfigQGMMA`, `kernelUtils.cpp:104-145`](https://github.com/NVIDIA/TensorRT-LLM/blob/4ccdca1e8492444848a6dfb29f38913354f45a32/cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/decoderXQAImplJIT/kernelUtils.cpp#L104-L145).

**[V] Current upstream deliberately falls back to HMMA for linear multi-query spec-dec verify**, saying native-FP8 QK caused legitimate-token rejection: [`CompileEngine::compile`, `compileEngine.cpp:55-64`](https://github.com/NVIDIA/TensorRT-LLM/blob/4ccdca1e8492444848a6dfb29f38913354f45a32/cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/decoderXQAImplJIT/compileEngine.cpp#L55-L64). This does not invalidate FA3 numerics on the judge, but it does invalidate any assumption that native FP8 is universally accuracy-free on verify.

**[V] Published XQA numbers are end-to-end, not attention-kernel evidence:** Llama-70B H200 throughput 1,227→2,941 tok/s/GPU (2.4×) on one GPU and 13,232→25,300 (1.9×) on eight GPUs, ISL 128/OSL 2048/FP8 (`docs/source/blogs/XQA-kernel.md:16-25`, [source](https://github.com/NVIDIA/TensorRT-LLM/blob/4ccdca1e8492444848a6dfb29f38913354f45a32/docs/source/blogs/XQA-kernel.md#L16-L25)). They predate the current Hopper JIT implementation and must not be mapped to FV32.

## 3. Other in-image routes: compatibility and verdict

| Route | Source-verified support | Verdict and expected scored gain |
|---|---|---|
| FlashInfer FA2 `BatchDecodeWithPagedKVCacheWrapper` / paged prefill | BF16/FP16 Q + FP8 KV, page 1, packed GQA, `L=8`, causal/window exist. `plan` synchronizes/copies to host (`decode.py:1461,1498-1526,1610-1646`; [source](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/decode.py#L1461-L1526)). FP8 KV converts to 16-bit for `mma.sync`. | Correctness fallback only. Fresh-input CUDA-graph planning is an integration blocker; separate merge and pre/post launches. **Expected no win.** |
| FlashInfer holistic `BatchAttention` | Page 1 and GQA-packed full causal attention; split reduction is inside a cooperative kernel. No sliding-window argument; `plan` synchronizes (`attention/_core.py:94-112,184-187`; [source](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/attention/_core.py#L94-L187)). | Full-context experiment only, behind FA3-128/custom. **0 μs expected.** |
| FlashInfer FA3 paged prefill | Native FP8 D64 exists in templates but AOT excludes it (`aot.py:233-235`), and scheduling is per Q head rather than PackGQA, rereading KV once per Q head. | Up to 8× the necessary KV traffic and no stock D64 binary. **Reject.** |
| FlashInfer `trtllm-gen` | `TllmGenFmhaRunner` requires SM100/103/107 (`fmhaRunner.cuh:32-54`). | **Not available on H200.** |
| HPC-Ops `hpc.attention_decode_fp8` | Native SM90 FP8 WGMMA and split-K exist, but binding requires Q FP8, D128, page 64, GQA 4/8, `mtp<=3` (therefore `L<=4`): [`attention_decode_fp8_entry`, `entry.cc:569-616`](https://github.com/Tencent/hpc-ops/blob/ab1a402724635507037426068f6cddc3d30dc0a8/src/attention/entry.cc#L569-L616). No sliding-window argument or new-KV store. | **Zero scored shapes supported.** D64/page-1/L8 all rejected. |
| TileLang 0.1.12 examples | GQA decode is contiguous FP16 L=1; paged MLA is FP16 Hkv=1; experimental FP8 MLA converts KV to FP16; causal/window masks exist separately ([GQA decode](https://github.com/tile-ai/tilelang/blob/2d63708c8ad57196051c4636a1167c5453c73a48/examples/flash_decoding/example_gqa_decode.py#L48-L75), [FP8 MLA](https://github.com/tile-ai/tilelang/blob/2d63708c8ad57196051c4636a1167c5453c73a48/examples/deepseek_mla/experimental/example_mla_decode_kv_fp8.py#L10-L88)). | No dense paged-FP8 GQA verify callable now. **New kernel required.** |
| SGLang Triton `decode_attention_fwd` | Page-1 FP8 dot and GQA split-K are present at `decode_attention.py:512-768`; Q is `[B,H,D]` (L=1) and stage 2 is separate (`:905-1044`). | Does not implement verify or the fused task. Useful prior art only. |

**[V] HPC-Ops has an additional page-1 structural blocker:** its dynamic/static implementations allocate shared memory for the whole per-request page table. At ~80K page-1 entries that is ~320 KB before K/V/Q buffers, above the measured 227 KB H200 opt-in limit. Removing only the public page-size assert would therefore not suffice ([dynamic launcher, `smallm_fp8_qpertoken_perhead_kvpertensor_dim128_dynamic.cu:119-124`](https://github.com/Tencent/hpc-ops/blob/ab1a402724635507037426068f6cddc3d30dc0a8/src/attention/decode/sm90/dynamic/smallm_fp8_qpertoken_perhead_kvpertensor_dim128_dynamic.cu#L119-L124); [static launcher, `smallm_fp8_qpertoken_perhead_kvpertensor_dim128_static.cu:139-144`](https://github.com/Tencent/hpc-ops/blob/ab1a402724635507037426068f6cddc3d30dc0a8/src/attention/decode/sm90/static/smallm_fp8_qpertoken_perhead_kvpertensor_dim128_static.cu#L139-L144); H200 limit in `dev/h200_lab/RESULTS.md:9`).

**[V] HPC-Ops remains useful source material for WGMMA:** its split-K kernel uses native `SM90_64x{8,16,24,32}x32_F32E4M3E4M3` atoms, scales P by 256, converts P to FP8, permutes P/V, and performs SV WGMMA (`smallm_fp8...dynamic_splitk_kernels.cuh:312-407`, [source](https://github.com/Tencent/hpc-ops/blob/ab1a402724635507037426068f6cddc3d30dc0a8/src/attention/decode/sm90/dynamic/smallm_fp8_qpertoken_perhead_kvpertensor_dim128_dynamic_splitk_kernels.cuh#L312-L407)). It still calls hardware `exp2` per score, so it does not solve MUFU pressure.

---

# B. Best public techniques, ranked by expected scored value

## 4. Custom dual-D64-warpgroup WGMMA verify kernel

**Difficulty: high, but this is the most promising fundamental verify design.**

### Geometry to implement

**[I] Use one CTA per `(request, KV split)`, containing three warpgroups:**

1. **Producer:** gather both KV heads as one 128-byte K row and one 128-byte V row per token with `cp.async.cg`, double/triple buffered. Retain C1's page-1 row lookup and swizzle (`cand_c1.py:405-417,451-515,676-689`).
2. **Consumer WG0:** KV head 0, with `M = L*8 = 64` rows for `L=8`.
3. **Consumer WG1:** KV head 1, another independent M64 problem.

This shares memory traffic without the hdim-128 block diagonal's wasted FLOPs. It also gives a natural ping-pong schedule: while one consumer handles softmax/PV, the other can issue QK, and each consumer can pipeline its own next QK.

**[V] The exact M64 mapping is established public prior art.** TRT-LLM defines `Q_HEADS_PER_CTA=64`, `inputTokensPerCta=64/headGrpSize`, and 64-token KV tiles (`mha_sm90.cu:25-27,72-102`), so ratio 8 gives eight draft tokens × eight Q heads. Output uses `idxToken=idxHead/headGrpSize` (`:1814-1824`). Sources: [`mha_sm90.cu:25-102`](https://github.com/NVIDIA/TensorRT-LLM/blob/4ccdca1e8492444848a6dfb29f38913354f45a32/cpp/kernels/xqa/mha_sm90.cu#L25-L102) and [`:1804-1824`](https://github.com/NVIDIA/TensorRT-LLM/blob/4ccdca1e8492444848a6dfb29f38913354f45a32/cpp/kernels/xqa/mha_sm90.cu#L1804-L1824). FA4's `pack_gqa_layout` independently folds Q heads into the M dimension ([`pack_gqa.py:15-40,195-200`](https://github.com/Dao-AILab/flash-attention/blob/10b74d98fb26113b014b33d947c8bbe4e83fbf7a/flash_attn/cute/pack_gqa.py#L15-L40)).

### Pipeline and instruction choices

**[V] TRT-LLM already identifies the key missing overlap:** its QK loop commits then waits immediately, with a TODO to use two accumulators and overlap GMMA with softmax (`mha_sm90.cu:973-980`, [source](https://github.com/NVIDIA/TensorRT-LLM/blob/4ccdca1e8492444848a6dfb29f38913354f45a32/cpp/kernels/xqa/mha_sm90.cu#L973-L980)). Its shared buffers are double-buffered K/V/X (`:143-190`), and the last CTA performs the multi-block reduction through an atomic semaphore (`:1702-1743`).

**[I] Implement that TODO in the new kernel.** Start with N64 and two QK accumulators. One M64×N64 FP32 score tile costs 32 registers/thread across a 128-thread warpgroup; two cost 64. The M64×D64 output accumulator costs another 32. This leaves a plausible but tight budget for softmax/addressing at roughly 160–192 registers/thread. N128 doubles score storage and should be a later variant, not the initial correctness target.

**[I] Start with FA3-compatible FP8 Q/K and P/V WGMMA**, because stock FA3 already passes the judge with FP8 Q and FP8 P. Preserve FP32 score accumulation, online max/sum, and final normalization. If edge/coherent tests expose error, fall back selectively to BF16 QK or BF16 P/PV rather than abandoning the M64 design. The upstream TRT warning in section A2 is a reason to test, not a reason to emulate SM90 `mma.sync` FP8.

**[V] FA3's native internals provide working patterns:** FP8 requires register-source PV (`MmaPV_is_RS`) and row-major V needs a transpose/pipeline (`mainloop_fwd_sm90_tma_gmma_ws.hpp:86-94`; `flash_fwd_kernel_sm90.h:297-299`). P is computed with `Max_offset=8` and converted to FP8 before PV (`flash_fwd_kernel_sm90.h:451-459`; `mainloop...:1354-1363`). These are better starting points than C1's SM90 `mma.sync.e4m3`, whose conversion behavior is documented in `NOTES.md:121-126`.

**[I] Use a one-wave starting split, then tune.** With both KV heads in one CTA, B1=128, B16=8, B32=4 splits yields about 128 CTAs. Use enough K/V stages for at least 32 KB in flight per SM; the H200 lab found either ≥264 CTAs at 16 KB or ≥32 KB/SM is needed for 4.2+ TB/s contiguous reads (`RESULTS.md:15-16`). A compute-heavy 12-warp CTA can justify fewer CTAs than decode if its producer pipeline is deep enough.

**[I] Keep C1's fused pre/post and last-CTA combine**, not FA3's prepare + combine + post launches. The existing self-resetting tree and RMSNorm/sigmoid epilogue are at `cand_c1.py:691-813`. For small verify, reduce splits instead of paying a large FP32 partial round trip.

### Expected gains and floor reasoning

**[V] FV32 needs about 84 GFLOP and 328M `exp2`; FV16 needs half that (`PLAN.md:13-15`).** At 16 MUFU ops/clock/SM these are about 85 and 42 μs. The BF16 MMA times are also about 85 and 42 μs at 989 TFLOP/s; native FP8 roughly halves those compute bounds. C1 decode demonstrates 95.6/185.4 μs for essentially the same KV gather.

**[I] Therefore FV16/FV32 ≈100/190 μs requires near-complete gather/MMA/softmax overlap; 140/240 μs is a more forgiving first target.** Merely replacing an MMA instruction without fixing the pipeline will not reach the goal.

| Shape | Current → expected | Saving | Against the floor |
|---|---:|---:|---|
| SV1 | 19.4 → 10–14 | 5.4–9.4 μs | Tiny memory floor; removes prepare/combine/post chain |
| FV1 | 29.8 → 16–22 | 7.8–13.8 μs | 4.3 μs SOL is not realistically reachable with paged random rows and split merge |
| SV16 | 24.0 → 10–15 | 9–14 μs | 1.9 μs floor; target is latency/occupancy, not FLOPs |
| FV16 | 197.3 → 100–140 | 57–97 μs | 63.4 μs SOL; 95.6 μs decode gather plus 4–44 μs imperfect overlap |
| SV32 | 29.7 → 12–18 | 11.7–17.7 μs | 3.7 μs floor; fewer split partials and launches |
| FV32 | 381.9 → 190–240 | 142–192 μs | 126.8 μs SOL; 185.4 μs decode gather plus 5–55 μs overlap loss |

**[I] All decode shapes:** no direct change; use the new kernel only if it beats C1 in a separate sweep. The midpoint verify scenario SV/FV = (10,18), (12,110), (14,200) μs gives **2.009× overall** with current decode. This is not additive with section A1; choose the fastest implementation per shape.

## 5. Minimal-latency design for sliding and B1 shapes

**Difficulty: medium–high; necessary for 2.3×.**

### What the profiles say

**[V] Hybrid verify still pays several independent kernels.** On SV1, FA3 main=8.0 μs, pre=3.8, prepare=1.8, combine=3.8, post=1.1; on SV32, main=15.1, pre=4.7, prepare=1.8, combine=4.1, post=1.8 (`profiles/cand_c1.ae957740b3a744d3.txt:55-63,97-106`). FV1 pays main=16.5 and combine=7.7 (`:66-75`).

**[V] A graph node costs about 1 μs; PDL can reduce but not eliminate dependencies.** H200 lab: ~0.96 μs per extra tiny node, 0.63 μs with early PDL at larger grids; a real partial-grid kernel can overlap almost completely with PDL (`RESULTS.md:11-14`). Instruction fetch adds ~2 μs at 32 KB SASS (`:18-20`).

**[I] The B1 sliding split workspace is a first-class target.** K1's winning B1 sliding config uses 32-token chunks (`cand_c1.py:2202-2208`), hence about 64 splits over 2047 cached tokens. Each split stores an M16×64 FP32 output plus LSE, about 4 KB, so roughly 256 KB of partial output is written and reread against only ~0.5 MB of K/V. This derived estimate explains why simply adding splits loses even when it improves occupancy.

### Concrete changes

1. **[I] Use C1-style independent warp streams for small shapes.** Split within a CTA first, merge warp partials in shared memory, then use far fewer cross-CTA partials. C1 already implements this organization at `cand_c1.py:815-968`. Tune B1 around 16 CTAs × 4 warps rather than 64 CTAs, but retain K1 as a fallback until H200 proves the tradeoff.
2. **[I] Keep split-0 new-K/V handling in smem and issue page-table/K/V loads before query math.** Current code already has the right building blocks (`_new_tile`, `PEEL`, and gate prefetch at `cand_c1.py:162-243`). Do not reintroduce a cache write followed by a global cache read.
3. **[I] Reduce combine size before optimizing its inner loop.** Fewer splits, more in-CTA streams, and direct `nsp==1` finalization save more than another merge micro-optimization. The existing direct path is `cand_c1.py:254-255` / `finish` at `:763-769`.
4. **[I] Build compact sliding/full specializations.** Remove unused verify/masked paths from the hot decode binary and check SASS size and instruction cache behavior; a 2 μs fetch penalty is material at a 5–10 μs target.
5. **[I] Use PDL only as a fallback optimization for the remaining hybrid.** Add `launch_pdl=True`, wait before consuming predecessor output, and trigger dependents only after required stores. SGLang's `FusedQKNorm` shows PDL and optional fused KV store/FP8 Q at `fused_qk_norm.py:31-59,175-188,322-370` ([source](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/ops/muse_spark_v12/fused_qk_norm.py#L31-L59)). FA3 launches its combine with PDL (`flash_api.cpp:1211-1228`). Expect about 0.5–2 μs/call, not a 9 μs fix.

### Expected per-shape gains

**[I] These are targets for the combined small-shape work, not additive with section B's verify estimates.**

| Shape | Current → target | Saving | Main lever |
|---|---:|---:|---|
| SD1 | 10.6 → 5–8 | 2.6–5.6 μs | Fewer partials, one compact kernel |
| FD1 | 18.8 → 10–14 | 4.8–8.8 μs | More in-flight loads, cheaper split combine |
| SD16 | 14.8 → 7–11 | 3.8–7.8 μs | In-CTA split and smaller grid/workspace |
| SD32 | 17.3 → 8–12 | 5.3–9.3 μs | Same; 3.3 μs memory floor is not the binding issue |
| SV1 | 19.4 → 8–12 | 7.4–11.4 μs | Replace five kernels; reduce split count |
| FV1 | 29.8 → 14–20 | 9.8–15.8 μs | Custom M64 plus direct combine/post |
| SV16 | 24.0 → 9–14 | 10–15 μs | Replace five kernels and shrink partial traffic |
| SV32 | 29.7 → 11–16 | 13.7–18.7 μs | Same; keep enough CTAs to hide paged latency |

**[I] FD16/FD32 are not in this table because their main lever is not launch latency; their realistic residual gain is only 3–8% (section B7).**

## 6. Softmax instruction work: polynomial exp2, conditional rescale, larger tiles

**Difficulty: medium; apply after the WGMMA pipeline works.**

### 6a. Scalar polynomial exp2 on FMA units

**[V] FA4's algorithm is publicly available and scalar-portable.** It clamps to −127, performs round-down magic-number range reduction with `2^23+2^22`, evaluates a polynomial on `[0,1)`, then constructs the exponent with a shift and integer add: [`evaluate_polynomial`, `add_round_down`, `combine_int_frac_ex2`, `ex2_emulation`, `utils.py:720-798`](https://github.com/Dao-AILab/flash-attention/blob/10b74d98fb26113b014b33d947c8bbe4e83fbf7a/flash_attn/cute/utils.py#L720-L798).

Cubic coefficients, evaluated as `((p3*f+p2)*f+p1)*f+p0` (`utils.py:28-46`):

```text
p0 = 1.0
p1 = 0.695146143436431884765625
p2 = 0.227564394474029541015625
p3 = 0.077119089663028717041015625
```

**[V] Accuracy and performance boundaries are explicit in the paper/source:** cubic maximum FP32 relative error is 8.8e-5, and after BF16 rounding it matches hardware within 1 ULP on 99% of sampled inputs; degree 5 closes to within 2× hardware error. FA4 offloads only 10–25% of entries because full emulation increases registers, traffic, and latency ([FA4 paper §3.1.3](https://arxiv.org/html/2603.05451v1#S3.SS1.SSS3)). Selection per fragment is in [`SoftmaxSm100.apply_exp2_convert`, `softmax.py:420-462`](https://github.com/Dao-AILab/flash-attention/blob/10b74d98fb26113b014b33d947c8bbe4e83fbf7a/flash_attn/cute/softmax.py#L420-L462).

**[V] Do not copy the packed implementation to H200.** `add/sub/mul/fma.f32x2` require SM100+, per NVIDIA's PTX ISA ([`add`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-add), [`fma`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-fma)). Stock FA4 SM90 uses generic hardware-exp2 softmax, not this emulation (`flash_fwd_sm90.py:1090-1096`; `softmax.py:186-250`). The scalar `add.rm.ftz.f32` + scalar FMA version is portable to SM90.

**[I] Start by emulating 1/16 or 1/8 of scores, interleaved with MUFU and WGMMA; sweep 10%, 25%, and off.** At FV32, ideal MUFU-only savings are approximately 8 μs at 10% and 20 μs at 25%; FV16 saves half. If gather fully hides MUFU, actual gain is zero. If instruction issue or registers worsen, it can be negative. Expect **0–10 μs FV16, 0–20 μs FV32, <1 μs on sliding and all decode shapes**. Validate peaked/edge/coherent rows despite the task's generous tolerance.

**[V] Published FA4 performance is not an H200 verify prediction:** up to 1,613 TFLOP/s and 1.1–1.3× over cuDNN on B200 BF16 ([FA4 paper, abstract/evaluation](https://arxiv.org/html/2603.05451v1)). One FP8 tuning comment reports +3.4–5.5% for causal HD128 on B200 but 0.94× for non-causal with the same aggressive setting (`flash_fwd_sm100.py:116-122`, [source](https://github.com/Dao-AILab/flash-attention/blob/10b74d98fb26113b014b33d947c8bbe4e83fbf7a/flash_attn/cute/flash_fwd_sm100.py#L116-L122)). Tune locally rather than copying a ratio.

### 6b. Conditional output rescaling—smaller opportunity here than it first appears

**[V] FA4 keeps the old max when `(old_max-new_max)*log2e >= -8`, so output rescale is 1; otherwise it accepts the new max and rescales.** The implementation is [`SoftmaxSm100.update_row_max_from_local`, `softmax.py:340-360`](https://github.com/Dao-AILab/flash-attention/blob/10b74d98fb26113b014b33d947c8bbe4e83fbf7a/flash_attn/cute/softmax.py#L340-L360). It is algebraically equivalent after final normalization, but not bit-exact in finite precision.

**[V] FP8 cannot copy the 16-bit setting.** FA4 uses `max_offset=8` for FP8 and `rescale_threshold=8` only for 16-bit, asserting `max_offset+threshold < log2(dtype_max)` to avoid P saturation (`flash_fwd_sm100.py:2425-2445`, [source](https://github.com/Dao-AILab/flash-attention/blob/10b74d98fb26113b014b33d947c8bbe4e83fbf7a/flash_attn/cute/flash_fwd_sm100.py#L2425-L2445)). With E4M3 P, offset 8 + threshold 8 is invalid. Alternatives are 16-bit P with a safe offset, or E4M3 with offset 0 and careful underflow validation.

**[V] C3 already skips rescaling when `alpha==1`**, which is a no-op exactly (`cand_c3.py:656-671,810-825`). For long random-ordered contexts, record maxima become rare, so much of the straightforward benefit is already captured.

**[I] Threshold 2/4/8 should therefore be an ablation, not a headline gain.** Expect **0–5 μs on full verify and approximately zero on decode/sliding**. It is more relevant if modifying stock FA3, which rescales every tile (`hopper/softmax.h:104-126,186-195`). Test threshold 0 against every edge distribution before accepting it.

### 6c. Larger N tiles

**[I] Moving N64→N128 halves per-tile max/shuffle/rescale boundaries but does not reduce the 328M exponentials.** It can save roughly 5–15 μs on full verify and a few percent on small verify, but it can also double QK register storage and reduce occupancy. Implement only after N64/double-buffer correctness. FA3-128's N160 is an immediate natural experiment in this direction.

### 6d. Do not use FlashDecoding++ unified max as the primary design

**[V] Any finite shift is algebraically valid, but FlashDecoding++ chooses a model-statistical shift and recomputes with synchronized softmax if a score leaves the accepted interval.** It disables the technique for OPT-6.7B's wide range ([paper §3](https://arxiv.org/html/2311.01282v4#S3)). Arbitrary FP8-derived QK scores do not supply a universal safe range.

**[V] Published numbers are modest and workload-specific:** 1.18× prefill and 1.14× decode attention; the synchronized update accounted for 18.8% in one A100/Llama2-7B/1024-context profile ([MLSys paper](https://proceedings.mlsys.org/paper_files/paper/2024/file/5321b1dabcd2be188d796c21b733e8c7-Paper-Conference.pdf); [arxiv §2.3](https://arxiv.org/html/2311.01282v4#S2.SS3)). They do not justify an unsafe fixed-max substitution here.

**[I] Verdict:** ordinary FlashDecoding split-KV + LSE merge is correct and useful; fixed unified-max is not recommended for held-out arbitrary inputs. Its best-case gain in this task is bounded by the rescale work already skipped by C3 and is not worth the correctness/fallback complexity.

## 7. Gather depth, split balance, and remaining full-decode gains

**Difficulty: low–medium; useful but not the route to 2.3× alone.**

**[V] The big layout win is already implemented:** C1 gathers both KV heads as 128-byte K/V rows and reaches 3.36–3.46 TB/s. The remaining gather-only margin is about 8–12%, not 2× (`NOTES.md:96-123`). H200 cold-L2 reads need ≥264 CTAs or ≥32 KB in flight/SM for 4.2+ TB/s (`RESULTS.md:15-16`).

**[I] Expected remaining full-decode results:**

- FD16: 95.6 → **88–93 μs** (3–8%) from split/wave and producer fine tuning.
- FD32: 185.4 → **172–180 μs** (3–8%) from the same.
- FD1: 18.8 → **10–14 μs** (26–47%) only if the latency chain and split merge improve; this belongs to section B5, not bandwidth tuning.

**[I] Agentic ±7.5% spread is much less valuable than published LPT examples suggest.** Expect 1–3% on FD16/FD32, not 7–14%. Use a device-side persistent schedule or longest-first assignment computed from `seq_lens`; do not branch on input values on the host. Keep per-request split merging in a fixed order for reproducibility. Nearby `spread=mixed` cases can benefit more and are worth robustness testing.

**[V] Published scheduling evidence:** FA4 reports 4–8% for MHA and 7–14% for MQA8 on H200/head-dim 128 with LPT ([FA4 paper §3.3](https://arxiv.org/html/2603.05451v1#S3.SS3)). Different head dim, distribution, and kernel make those upper evidence, not estimates for this task.

**[V] Ordinary FlashDecoding remains the correct split pattern:** split K/V, store LSE per split, and reduce with LSE-weighted rescaling ([Stanford Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)). Its advertised A100 results—up to 8× end-to-end and up to 50× attention over FA2—are batch-1/head-dim-128 results, not evidence for H200 FV32.

---

# C. What a 2.3× plan actually requires

**[I] I used the task's exact scoring rule: each load time is `46*sliding + 16*full`, followed by a geometric mean over six loads.** Results from the measured starting table:

| Scenario | Estimated overall |
|---|---:|
| Current | 1.468× |
| FA3-128, optimistic full verify only (25/130/240 μs) | 1.653× |
| FA3-128 plus optimistic sliding verify (17/21/26 μs) | 1.700× |
| Custom verify midpoint (10/18, 12/110, 14/200 μs), current decode | 2.009× |
| Full target envelope below | 2.395× |

The following envelope is **not a forecast**; it is a concrete performance budget that shows why all three workstreams are necessary. It has only about **4.1% aggregate timing headroom** over 2.3×, not 4.1% slack independently for every entry.

| Load | Sliding current → envelope | Full current → envelope | Resulting load speedup |
|---|---:|---:|---:|
| D1 | 10.6 → 6 | 18.8 → 12 | 3.115× |
| D16 | 14.8 → 8 | 95.6 → 90 | 2.461× |
| D32 | 17.3 → 10 | 185.4 → 175 | 2.324× |
| V1 | 19.4 → 8 | 29.8 → 16 | 2.601× |
| V16 | 24.0 → 10 | 197.3 → 115 | 2.003× |
| V32 | 29.7 → 12 | 381.9 → 205 | 2.035× |

**[I] Recommended execution order:**

1. **Measure existing FA3-128 now.** It is cheap, callable, and could immediately establish 120–150/230–280 μs full-verify fallbacks.
2. **Build the dual-D64-warpgroup WGMMA verify kernel.** Target first 140/240 μs, then 100–115/190–205 μs through double QK accumulators and producer depth. Use FA3-128 as the fallback wherever the custom kernel loses.
3. **Run the small-shape campaign independently.** It has the largest weighted leverage after full verify: reduce split workspace and kernel count before micro-tuning attention math.
4. **Add polynomial exp2 and larger N tiles only after profiling the new pipeline.** Conditional rescaling is a small ablation because C3 already skips `alpha==1`; unified max is not recommended.
5. **Freeze per shape and test nearby shapes.** Preserve C1 for full decode, K1 where it wins small decode, and FA3/hybrid fallbacks for unsupported DP/page/verify cases. Page-64 XQA is a comparison vehicle, not a scored solution.

## Final assessment

**[I] There is a credible route beyond 2.3×, but not a credible single library call that gets there.** FA3-128 is the best immediate experiment; custom M64 WGMMA is the best architectural answer for verify; small-shape split/launch latency is the other mandatory half. Full-decode 128-byte gathering is already close enough to its measured ceiling that further large gains there should not be assumed.

**[V] The strongest negative result is equally important:** do not spend the limited H200 budget integrating HPC-Ops, TileLang examples, FlashInfer trtllm-gen, or FlashInfer XQA for the scored page-1 shapes. Their source constraints rule them out before timing.
