# muse_attention_decode: in-image kernels and techniques for H200 (research, Opus)

Brief: dev/research/BRIEF_attention.md. Written 2026-10-23. I read the brief's repo files read-only. The sources are the exact package versions of the judge image: sglang-kernel 0.4.9 wheel, sgl-flash-attn f89bc230, flashinfer-python 0.7.0.post1 sdist, hpc-ops ab1a402, SGLang a55ab7d5, tilelang v0.1.12. They are downloaded under /tmp/opus_attention_src and only read.

Tags:
- **[V]**: verified from source. File and line are given.
- **[V-sass]**: verified by compiling a small probe locally with nvcc 13.4 for sm_90a under dev/gpurun, CPU only, and reading the SASS. The judge image has CUDA 13.0, so this is assumed to transfer.
- **[I]**: inferred or estimated.

Every per-shape estimate is [I] unless it says otherwise.

## 0. Bottom line

1. **Only FA3 (sgl_kernel 0.4.9) can be called today on our exact case.** The case is SM90, page 1, FP8 E4M3 KV, GQA 8:1, hdim 64, L=8 causal, with fresh lengths on every replay. Every other in-image attention kernel fails at least one hard constraint, checked in source:
   - FlashInfer XQA: page 16–128 only.
   - FlashInfer decode/prefill wrappers: host-side `plan()`, and a reused plan corrupts on fresh lengths.
   - trtllm-gen, cute-dsl, prims-ts: SM100.
   - HPC-Ops: hdim 128 only, page 32/64, q_len ≤ 4.
   - FA4 CuTe: FP8 on SM100 only.
   - cuDNN: BF16 only.

   What is usable from the other packages is **building blocks**: CuTe headers, XQA's raw wgmma wrappers, FlashInfer's FP8 V-transposer, and TileLang's warp-specialized gather template.
2. **Biggest cheap win: FA3 with the two KV heads viewed as one 128-dim head ("hyb128") for verify on full layers.** It is already plan item 1 in NOTES; I confirm from source that it is legal and compiled.
   - FA3 then gathers 128 B rows instead of 64 B per head. The team measured 3.69 vs 2.29 TB/s for those row sizes.
   - About 80 KB is in flight per SM.
   - The cost is 2× MMA (zeros). That is affordable: 168 GFLOP of FP8 at B32 is 85 µs at peak, against about 190 µs of memory time.
   - Expect v16-full 197 → 110–130 µs and v32-full 382 → 215–260 µs, about +13–16% geomean (1.47 → about 1.68×).
3. **The ≥2.3× target needs the sliding shapes.**
   - Each µs saved on d1-sliding is worth about 0.97% geomean, and on v1-sliding about 0.56%. On v32-full it is only 0.036% (§1).
   - Sliding verify still runs the 3–5-launch FA3 hybrid (19–30 µs). Sliding decode spends about 9 µs of kernel time on 0.5–17 MB.
4. **New finding (verified locally): our C1 kernels are huge.** `dec_kernel` is 94–100 KB of SASS and `ver_kernel` is 124–125 KB (§5). The lab measured instruction fetch at +2 µs for 32 KB and +31 µs for 128 KB of straight-line code on a cold launch. Every judge replay is cold (the L2 is flushed). A "SASS diet" for the sliding specializations is therefore a prime suspect for several µs per call. It is cheap to test.
5. **The end-state kernel is a native warp-specialized verify kernel.** It is the XQA `SPEC_DEC` design: 8 tokens × 8 heads = M 64 per KV head, one consumer warpgroup per KV head sharing one 128 B-row K/V tile, FP8 QK wgmma, FP8 PV after an in-smem V transpose (or F16 PV), and a cp.async producer warpgroup. Add a cluster/DSMEM combine for the sliding and B=1 shapes. Together with the sliding latency work this projects to about **2.3–2.5×** (§4).
6. **Low value or not applicable on Hopper (checked):**
   - Packed `ex2.approx.f16x2`: SASS shows 2 scalar MUFU per pair, so no throughput gain.
   - FA4 polynomial exp2: MUFU is not the bottleneck if the kernel overlaps; about 78 µs of MUFU vs about 190 µs of memory at v32-full.
   - `cp.async.bulk` per 128 B row: about 8 issue slots per row vs 1 per 4 rows for cp.async.
   - FlashDecoding++ unified max: unsafe with FP8/FP16 P.
   - L2 persistence windows: would defeat the cold-L2 rule. Don't.

## 1. Where the score is (marginal value per µs, current state)

Load times (ours, µs per step) from check 2:

| load | ours | SGLang |
|---|---|---|
| d1 | 788 | 1458 |
| d16 | 2210 | 4450 |
| d32 | 3762 | 7576 |
| v1 | 1369 | 1623 |
| v16 | 4261 | 4606 |
| v32 | 7477 | 7799 |

The geomean gain from saving 1 µs on a shape is about weight / load / 6:

| shape | %/µs | shape | %/µs | shape | %/µs |
|---|---|---|---|---|---|
| d1 sliding | **0.97** | d16 sliding | 0.35 | d32 sliding | 0.20 |
| d1 full | 0.34 | d16 full | 0.12 | d32 full | 0.071 |
| v1 sliding | **0.56** | v16 sliding | 0.18 | v32 sliding | 0.10 |
| v1 full | 0.20 | v16 full | 0.063 | v32 full | 0.036 |

So 5 µs off d1-sliding (about 4.9%) is worth as much as 135 µs off v32-full. Both kinds of work matter. The sliding work is cheaper per percent.

## 2. In-image candidates: what the code actually allows

### 2.1 FA3: `sgl_kernel.flash_attn.flash_attn_with_kvcache` (sglang-kernel 0.4.9; sgl-flash-attn f89bc230): USABLE

- **Version link [V].** SGLang a55ab7d5 `python/sglang/kernels/aot/CMakeLists.txt` L83–89 fetches `sgl-attn/archive/f89bc230…`. L430–434 globs every `flash_fwd_hdim[0-9]*_e4m3*_sm90.cu`. L457–461 define FLASHATTENTION_VARLEN_ONLY and DISABLE_BACKWARD/DROPOUT/UNEVEN_K.
- **Wrapper [V].** The wheel's `sgl_kernel/flash_attn.py` L36 `flash_attn_with_kvcache(...)` exposes:
  - `num_splits` (L63)
  - `pack_gqa` (L64)
  - `scheduler_metadata` (L62)
  - `out=` (L72, preallocated output)
  - `k`/`v`/`rotary_cos/sin` (append-KV), `q/k/v_descale`, `sm_margin`, `sinks`, `return_softmax_lse`

  It calls `torch.ops.sgl_kernel.fwd.default` (L230). `get_scheduler_metadata` is at L364.
- **Page 1 forces the non-TMA path [V].** `hopper/flash_api.cpp` `get_pagedkv_tma` L399–407 requires `page_size % kBlockN == 0`. The gathers are then cp.async: `paged_kv.h` L43 uses `SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>`.
  - The row width is `kBlockKGmem` = 64 B for hdim64 FP8 and 128 B for hdim128 FP8 (`paged_kv.h` L36–37).
  - The K/V tensors are sliced per KV head: `mK_paged(_, _, bidh, _)` at L117. So today each (token, head) is a separate 64 B gather.
- **PackGQA is forced, so `pack_gqa` is a no-op here [V].** `flash_api.cpp` L361: `PackGQA = PackGQA_ || Arch < 90 || PagedKVNonTMA || Split`.
- **Tile sizes, FP8 (`tile_size.h` L10 ff.) [V]:**

  | hdim | path | tile (kBlockM × kBlockN) | source |
  |---|---|---|---|
  | 64 | one MMA warpgroup | 64 × 128 | L52 |
  | 128 | one MMA warpgroup | 64 × 96 | L60 |
  | 128 | two warpgroups, paged non-TMA | 128 × 160 | L62 |

  The one-warpgroup path is used when `seqlen_q·h/h_k ≤ 64` and `d ∈ {64, 128}` (`heuristics.h` L10–15).
- **Pipeline [V].** `kStages = 2` on SM90 (`flash_fwd_launch_template.h` L48).
- **FP8 V handling [V].** FP8 V is transposed in smem by the producer warpgroup: `mainloop_fwd_sm90_tma_gmma_ws.hpp` L59 `Transpose_V = Is_FP8 && !V_colmajor`, L128 producer = one warpgroup, L941 `transpose_V(...)`.
- **P scaling [V].** FA3 FP8 scales P by 2^8 (`Max_offset = 8`) to use the e4m3 range: `flash_fwd_kernel_sm90.h` L459, `softmax.h` L64–79 and L169–178.
- **Split count [V].** Splits come from a host heuristic on static shapes (`get_num_splits` L426–460, `num_splits_heuristic` in `heuristics.h` L33). They are refined on the device by `prepare_varlen_num_blocks`, so they are graph-safe. `num_splits` ≤ 256 (L1091–1092).
- **hyb128 is compiled [V].** `instantiations/flash_fwd_hdim128_e4m3_paged_split_sm90.cu` instantiates `run_mha_fwd_<90, e4m3, 128, 128, Split=true, PagedKVNonTMA=true, Softcap=false, PackGQA=true>`. The non-split paged variant also exists.

**hyb128 specifics [V shapes / I performance].**
- View `k_cache`/`v_cache` `[P, page, 2, 64]` as `[P, page, 1, 128]`. Feed FP8 q `[T, 16, 128]` with q heads 0–7 = `[q_h, 0]` and q heads 8–15 = `[0, q_h]` (e4m3 0x00 is an exact zero).
- Take output dims 0–63 for heads 0–7 and dims 64–127 for heads 8–15.
- Scores and softmax rows are bit-for-bit the same math. PV yields both heads' values, and half is discarded.
- At verify, M = 8·16 = 128, so FA3 runs two MMA warpgroups on a 128 × 160 tile with 2 stages. In flight that is 2 × 160 × 256 B = 80 KB per CTA at about 1 CTA/SM, above the lab's ≥32 KB/SM needed for 4.2+ TB/s.
- The exp count is unchanged (every row is real). MMA doubles: B32 is 168 GFLOP FP8, about 85 µs at the 1979 TF peak, below about 180–220 µs of memory time.
- At decode, M = 16 gives the one-warpgroup 64 × 96 tile. That is no better than C1 decode at 3.4 TB/s.

### 2.2 FlashInfer 0.7.0.post1: NOT callable for our case; useful headers

- **XQA (`flashinfer.xqa`, `trtllm_batch_decode_with_kv_cache` on SM90).** Page size is restricted to {16, 32, 64, 128}:
  - [V] `flashinfer/jit/xqa.py` L82 `if page_size not in [16, 32, 64, 128]: raise`.
  - [V] `xqa.py` L257 docstring.
  - [V] On SM90, `trtllm_batch_decode_with_kv_cache` with `backend="auto"` routes to "xqa" (`decode.py` L3486–3487).

  Page 1 would need our own JIT build with `-DTOKENS_PER_PAGE=1`. The SM90 kernel would then issue one TMA box per token per head (`mha_sm90.cu` L1715–1723, `tensorMap.cpp` L83–89 box `{partElems, 1, min(tokensPerPage, ...)}`). That means 64 B TMA ops, which I expect to be TMA-issue-bound [I]. Not recommended.
- **`BatchDecodeWithPagedKVCacheWrapper` / `BatchPrefillWithPagedKVCacheWrapper` (fa2/fa3).** These support page 1, FP8 KV and hdim 64 (`utils.py` L435–487), but `plan()` copies the lengths to the host:
  - [V] `decode.py` L1225–1230 and L1610–1611 (`indptr.to("cpu")`, `seq_lens.cpu()`).
  - [V] `prefill.py` L2212–2221.

  That is a host sync, so it is illegal inside `kernel_fn`. A plan captured once cannot be reused for fresh lengths. The kernels compute `chunk_end = min(..., kv_len); chunk_size = chunk_end - chunk_start` in uint32 (`include/flashinfer/attention/decode.cuh` L432–438, `prefill.cuh` L3113–3118). A plan built for longer lengths therefore underflows, and one built for shorter lengths drops keys. `fixed_split_size` does not change this (`decode.py` L1206–1211) [V].
- **trtllm-gen, cute-dsl, prims-ts [V].** SM100+ (`decode.py` L909–920).
- **cuDNN decode [V].** BF16 only (`cudnn/decode.py` L44, L106).
- **cuTile [I].** cuda.tile, not shown to be in the image and Blackwell-oriented. It is also behind the same plan wrapper.
- **Reusable, in the image [V] (wheel listing):**
  - CuTe/CUTLASS C++ headers at `flashinfer/data/cutlass/include` (`flashinfer/jit/env.py` L375–377, `CUTLASS_INCLUDE_DIRS`). For example `cute/arch/mma_sm90_desc.hpp` and `cute/atom/mma_traits_sm90_gmma.hpp`. `load_inline` can include them.
  - XQA sources at `flashinfer/data/csrc/xqa/`. `gmma.cuh` has `MatDesc`, `makeMatDesc`, `mma_async_shmA/regA` for e4m3/f16/bf16 with transA/B, and fence/commit/wait. `gmma_impl.cuh` holds 204 generated wgmma wrappers.
  - FlashInfer's Hopper FP8 FA3 headers, including the FP8 V transposer `SmemTransposeFP8_64x64` (`include/flashinfer/attention/hopper/quantization/kernel_traits.cuh` L98). It is ldmatrix.trans b16 + `__byte_perm` 0x6420/0x7531 + stmatrix. There is also a cp.async "sparse" paged mainloop (`hopper/sparse_mainloop.cuh` L55, `quantization/mainloop_sparse_load.cuh`).
- **XQA's design for exactly our verify case [V]** (`csrc/xqa/mha_sm90.cu`):
  - `SPEC_DEC && !SWAP_AB` gives `ctaNbQHeads = 64`, `inputTokensPerCta = 64/headGrpSize = 8` (L26, L71–74). That is 8 tokens × 8 heads = one M=64 GMMA.
  - It uses one GMMA warpgroup for QK, one for PV and 4 I/O warps (L66–104).
  - The FP8 V tile is transposed in smem per tile by the PV warpgroup (L984–991, `transposeVTile`).
  - P is scaled to the e4m3 max before conversion (L905–906, descaled at L965).
  - For decode it swaps A/B so that tokens are M and the 8 heads are N (no waste) (L48–50, L428–434).
  - The SWAP_AB spec-dec path is only used for `q_len·group ≤ 32` (`jit/xqa.py` L36–39). That is not us (64).

### 2.3 HPC-Ops (hpc 0.0.1.dev0+gab1a402): NOT usable

- `src/attention/decode/decode.cc` L23/L53 handles only `num_dim_qk == 128` [V].
- `.../sm90/dynamic/smallm_fp8_qpertoken_perhead_kvpertensor_dim128_dynamic.cu` [V]:
  - L214 requires `block_size ∈ {32, 64}` (TMA over pages).
  - L222–228 requires `heads_per_group ∈ {4, 8}`.
  - L249–257 dispatches only `num_seq_q ≤ 4` (L=8 has no kernel).
- Prefill-with-kvcache FP8 is also block 32/64 only (`prefill/warp_spec_with_kvcache_fp8_dim128.cu` L204–217) [V].
- SGLang's own wrapper says the same: `srt/layers/attention/hpc_ops_backend.py` L19–20 (hdim 128, page 64), L63–65 [V].
- hyb128 would make the group 16, which is also rejected.
- One idea worth taking: a device-side task map (`assign_task.cu` L42 ff.). It bins (kv_head, request, KV-tile) work into per-CTA lists from live lengths, so it is graph-safe [V].

### 2.4 FA4 CuTe (SGLang-vendored `kernels/ops/attention/flash_attn/cute`; pyproject pins `flash-attn-4>=4.0.0b18`): NOT usable

- `interface.py` L696–698 asserts `arch // 10 == 10`: "FP8 is only supported on SM100 ... for FA4 CuTe" [V].
- The sm90 FA4 path is BF16/FP16 only. An FP8 cache would need a dequantized copy.
- The pip `flash-attn-4` package is the same upstream code [I].
- Its exp2 emulation code is still useful as a reference (§3, R7).

### 2.5 TileLang 0.1.12: no ready kernel; one good template

- `examples/flash_decoding/example_gqa_decode.py` is fp16, non-paged and uses static lengths (L50–123) [V]. It is not usable.
- `examples/deepseek_v32/sparse_mla_fwd_pipelined.py` (v0.1.12) is a hand warp-specialized token-gather attention kernel for Hopper [V]:
  - 384 threads.
  - 2 consumer warpgroups with `T.set_max_nreg(240/168)`.
  - A producer warpgroup with `T.set_max_nreg(80)` that issues `T.ptx_cp_async` per gathered row, 8 threads per row.
  - mbarrier completion via `T.cp_async_barrier_noinc` (L250–295).
  - Double-buffered K, `T.gemm` for QK/PV.

  This is the pattern our verify kernel needs. TileLang is a viable authoring route.
- Risks [I]: TileLang JIT compile time inside the 15-minute judge budget, FP8 `T.gemm` with MN-major FP8 V (use F16 PV), and unknown codegen for the indexed gather.

### 2.6 Others in the image: not applicable

- **SGLang Triton decode** (`kernels/ops/attention/decode_attention.py` `_fwd_grouped_kernel_stage1`, BLOCK_H 16) [V]. It is a Triton pointer-gather kernel like our K1, in two launches. It will not beat C1.
- **SGLang Helion megakernels** (`muse_spark_v12/helion_megakernels/attention_verify_megakernel.py`) [V]. TP4, page 128, Blackwell trtllm-gen replacement. It confirms our fused design but is not runnable here, and helion is not shown to be in the image [I].
- **FlashMLA** (sgl_kernel `flashmla_ops`): MLA only [I].
- **deep_gemm 0.2.1+muse**: GEMM and MQA-logits only, no softmax·V. I did not check it in depth [I].

## 3. Ranked steps (in-image-callable first)

### R1. FA3 hyb128 for verify on full layers (and try verify sliding B16/B32): in-image now, low effort

- **What.** The hybrid path stays: pre-kernel → FA3 → post-kernel. Change three things:
  1. The pre-kernel writes FP8 q as `[T, 16, 128]` block-diagonal (`[q_h, 0]` for h < 8, `[0, q_h]` for h ≥ 8).
  2. Call `flash_attn_with_kvcache(q8, k_cache.view(-1, page, 1, 128), v_cache.view(-1, page, 1, 128), page_table, cache_seqlens, cu_seqlens_q, max_seqlen_q=L, softmax_scale=sm_scale*5.473, causal=True, window_size=..., num_splits=S, out=buf[T, 16, 128])`. With kv_scale ≠ 1, pass `k_descale`/`v_descale` with shape (B, 1).
  3. The post-kernel reads `out[t, h, 64*(h//8) : +64]` and applies RMSNorm × sigmoid(gate).
- **Sweep.** S ∈ {0, 4, 6, 8} at B16/B32 and {32, 64, 96, 128} at B1. With M = 128 there is one m-block per request, so the heuristic gives about 8 splits at B16 and 4 at B32 (`heuristics.h` L33 ff.) [V logic].
- **Why it helps.** It gathers 128 B rows: 3.69 TB/s vs 2.29 TB/s for 64 B rows, measured in check 1 [V repo NOTES]. It also doubles the bytes in flight.
- **Expected [I]:**

  | shape | now (µs) | expected (µs) |
  |---|---|---|
  | v32 full | 381.9 | 215–260 (memory-bound at 2.5–3.0 TB/s; FA3's producer does page table, cp.async and the FP8 V transpose) |
  | v16 full | 197.3 | 110–130 |
  | v1 full | 29.8 | 20–25 |
  | v16 / v32 sliding | | −0 to −3 µs (try in the same sweep) |

  Geomean about 1.47 → 1.66–1.72×. Floors (63.4 / 126.8 µs) are still about 1.8× away.
- **Risk.** Low. Production FA3 FP8 hdim128 paged kernels, exact math. It is also correct at page 64 (view and non-TMA path), so the tests are unaffected. Keep hyb only for tp8 (Hkv = 2).
- **Difficulty.** Low: about half a day plus one sweep check.

### R2. Sliding shapes: cut the latency chain and the SASS: measure first, then diet

- **Facts:**
  - [V-sass] C1 `dec_kernel<4,3>` is 6016 instructions (94 KB), `dec_kernel<4,4>` 99.6 KB, `ver_kernel<3/4>` 124–125 KB. The decode main loop body is about 13 KB.
  - [V] lab (dev/h200_lab/RESULTS.md, ca88fb48): instruction fetch costs +0 µs at 8 KB, +2 µs at 32 KB and +31 µs at 128 KB of straight-line SASS on first launch. Judge replays start with a flushed L2.
  - Sliding-decode kernel time is about 9 µs for 0.5 MB (K1 at d1 is 8.7 µs GPU).
  - K1 (Triton) beats C1 by about 4 µs at B1 sliding in-sweep, which is consistent with a code-size effect [I].
- **Steps:**
  1. Run `cuobjdump -sass | wc` on every kernel that serves a scored shape, including K1's Triton cubin.
  2. Do a lab A/B: the same kernel with +32 KB of executed straight-line padding, to calibrate the judge's per-KB cost.
  3. Build sliding-only specializations: template on L, ROPE, PAGE1 and SCALED, `#pragma unroll 1` on tile loops, and no page-64 / kv_scale / dp code. Target ≤ 16–24 KB executed.
  4. Use exactly 3 dependent DRAM trips:
     - First instructions: issue `seq_lens[b]`, q and gate loads together.
     - Then one coalesced vector load of the CTA's page-table slice (≤ 1 KB).
     - Then issue all K/V cp.async for the CTA's ≤ 256 tokens at once (≤ 64 KB smem). q RMSNorm, RoPE and FP8 run while these are in flight.
  5. Add `globaltimer` stamps per phase (already NOTES plan item 4).
- **Expected [I]:**

  | shape | now (µs) | expected (µs) | geomean gain |
  |---|---|---|---|
  | d1 sliding | 10.6 | 5.5–7 | about +4–5% |
  | d16 sliding | 14.8 | 8–10 | +2% |
  | d32 sliding | 17.3 | 10–12 | +1.2% |
  | d1 full | 18.8 | 11–13 | +2% |

  The floors (0.1–3.3 µs) are not reachable. The irreducible cost is about 3 DRAM round trips (about 0.7 µs each, cold), plus the combine and the epilogue store, which totals about 4 µs.
- **Difficulty.** Low to medium. Mostly restructuring code that already exists.

### R3. Native fused verify kernel (wgmma, warp-specialized), replacing the hybrid on all 6 verify shapes

- **Blueprint.** It follows XQA `SPEC_DEC` (§2.2) and FA3's RS-PV mainloop, using the 128 B row layout we already use.
  - **CTA.** (request, split). 3 warpgroups.
  - **Producer warpgroup** (setmaxnreg about 56):
    - Reads the page table with coalesced LDGs.
    - Issues `cp.async.cg` of 16 B × 8 lanes per 128 B row for K and V (both heads) into canonical SW128 K-major tiles `[N = 64|128 tokens, 128 B]`.
    - Uses 3–4 stages (K + V = 48–128 KB).
    - Signals completion with `cp.async.mbarrier.arrive.noinc` per stage (the TileLang template).
    - Transposes V into V^T (FlashInfer `SmemTransposeFP8_64x64`, or FA3 `transpose_V`).
  - **Consumer warpgroup h ∈ {0, 1}, one per KV head** (setmaxnreg about 232):
    - Q tile 64 × 64 FP8: 8 tokens × 8 heads, written in the prologue after RMSNorm/RoPE.
    - S = 2 × wgmma m64nNk32 e4m3. The B descriptor start sits at byte offsets {0, 32} (head 0) or {64, 96} (head 1) inside the shared SW128 K tile. This is how CUTLASS steps k-blocks inside a 128 B swizzle atom [I, high confidence; FA3 hdim128 FP8 does the same 4 k-steps over one tile].
    - Online softmax with Max_offset 8 (FA3) or the P×448 (XQA) scaling.
    - PV as an RS wgmma: A = P in FP8 registers (accumulator→A-fragment layout, FA3 `MmaPV_is_RS`), B = V^T rows [64h, 64h + 64).
    - Alternative: F16 PV, with V converted to F16 (`F2FP.F16.E4M3.UNPACK_B`, [V-sass] 1 instruction per 2 elements). Then the B tile is MN-major via the transpose bit, which 16-bit wgmma allows and FP8 does not.
  - **Masks.** Causal only in the new-token tile; per-row window start on sliding layers.
  - **New tokens.** The last split stores and attends them, as C1 does now.
  - **Epilogue.** Combine (R4 for sliding/B1; tree for full B16/B32), then RMSNorm × sigmoid(gate) → bf16.
- **Why wgmma is required [V-sass].** On sm_90a, `mma.sync.m16n8k32.e4m3` compiles to 12 `F2FP.F16.E4M3.UNPACK_B` + 2 `HMMA.16816` per instruction. Hopper has no native FP8 mma.sync, which is exactly the C1 `ver_kernel` issue-bound finding.
- **Budget at v32 full [I]:**

  | resource | time |
  |---|---|
  | memory, 655 MB at 3.4–3.6 TB/s | 182–193 µs |
  | MUFU, 328 M exp at 16/clk/SM | about 78 µs |
  | FP32 softmax work | about 34 µs |
  | MMA, 84 GFLOP at FP8/F16 rates | 42–63 µs |

  Everything except memory overlaps under warp specialization, so the kernel is memory-bound.
- **Expected [I]:**

  | shape | now (µs) | expected (µs) |
  |---|---|---|
  | v32 full | 382 | 190–210 |
  | v16 full | 197 | 100–110 |
  | v1 full | 29.8 | 12–15 |
  | v1 sliding | 19.4 | 6–8 |
  | v16 sliding | 24.0 | 8–10 |
  | v32 sliding | 29.7 | 10–13 |

  Over R1 this adds about +12–16% geomean. Most of it comes from the sliding verify shapes and v1: v1 alone goes from 1.19 to about 2.9 on the load.
- **Sources.** As listed in §2.2, §2.5 and §2.1. In-image includes: `flashinfer/data/csrc/xqa/gmma.cuh` (descriptors and wgmma wrappers) or CuTe headers (`flashinfer/data/cutlass/include`).
- **Difficulty.** High: wgmma descriptors and swizzle, mbarriers, setmaxnreg, register-layout conversion for RS PV. Build it in steps:
  1. Synchronous wgmma, no specialization.
  2. Then the producer warpgroup.
  3. Then stage depth.

  Check against sm_90a SASS for HGMMA and no spills at every step.

### R4. On-chip split combine with thread-block clusters (DSMEM) for sliding and B=1 shapes

- **What.** Make the S splits of one request a cluster (`__cluster_dims__(S,1,1)`, S ≤ 8 portable).
  - Each CTA keeps its (m, l, O) partial in smem.
  - After `cluster.sync()` it does a reduce-scatter: CTA r merges rows [rR/S, (r+1)R/S) from its peers via `cluster.map_shared_rank`, then applies norm-gate and stores.
  - No global workspace, atomics or self-resetting counters.
  - At verify, R = 128 rows × 64 dims × 4 B = 32 KB per partial. A single last-CTA merge of 16 partials would be 512 KB through L2, which is slow, so the scatter matters most here.
- **Published numbers [V paper, Fig. 5 of arXiv 2508.18850 (ClusterFusion, NeurIPS'25), H100]:**
  - DSMEM SM-to-SM latency is about 190 cycles at cluster 2 vs > 470 cycles for global memory.
  - Bandwidth is 3.3 TB/s at cluster 2 and 2.9 TB/s at cluster 16.
  - Active SMs drop to about 120 at cluster 4/8 and about 112 at 16. That is fine for latency shapes but avoid it on full B16/B32.
- **Expected [I].** −1 to −2 µs per sliding call and B=1 call. Larger at verify, where the merged volume is 8× the decode volume. About +3–5% geomean, overlapping with R2/R3.
- **Difficulty.** Medium. Clusters launch fine with `<<<>>>` under `__cluster_dims__` and are graph-capturable [I, standard CUDA 12 feature].

### R5. (Only while the hybrid survives) build FA3's `scheduler_metadata` in our pre-kernel

- **What.** FA3 accepts precomputed metadata and then skips `prepare_varlen_num_blocks`:
  - `flash_api.cpp` L1001–1020: layout `[num_splits_dynamic | num_m_blocks | varlen_batch_idx | num_nheads_in_l2 | semaphore]` with `b_rounded = round4(B)`.
  - `sgl_kernel/flash_attn.py` L364 for the API.

  Replicating `flash_prepare_scheduler.cu` in our pre-kernel removes one dependent launch.
- **Expected [I].** −1 to −3 µs per hybrid call, under 1% geomean.
- **Risk.** Medium, because the format must match exactly. Skip it if R3 lands.

### R6. Full-layer decode balance and depth (C1 is already at 3.36–3.46 TB/s vs a 3.69–3.75 TB/s gather ceiling)

- **Token-uniform splits.** Use stream-K / LeanAttention-style splits: each CTA gets T_total/G tokens across request boundaries, with at most 2 partials. Alternatively an LPT task map computed in-kernel (the HPC-Ops idea).
- **Deeper in flight.** Raise from 3 to 4–6 stages, or 2 CTAs/SM. Try LDG.128 vs cp.async.
- **Expected [I].** d16 full / d32 full −3 to −8 µs, d1 full is covered by R2. About +1%.
- **Published reference.** LeanAttention reports 1.73× average vs FlashDecoding (MLSys'25). That gain comes from few-head imbalance; ours will be much smaller.
- **Difficulty.** Low to medium.

### R7. Softmax and numerics trims (only if a profile shows compute-bound)

- **Conditional rescale (FA4).** Rescale O only when the row max grows. This is exact and saves about 32 FMUL per thread per tile. Small gain.
- **Exp2 polynomial emulation (FA4).** [V] `flash_attn/cute/utils.py` L703–720 `ex2_emulation`: deg-3 poly, fmax, add.rm, 2 sub, 3 FMA, shl, add, about 9 ops. Used in `softmax.py` L231–268 on a fraction of elements.
  - Hopper has no packed f32x2 FMA [I], so each emulated exp costs about 7 FP32-pipe ops. That gives about 18 exp/clk/SM vs 16 for MUFU.
  - Useful only if MUFU is on the critical path. By the R3 budget it is not (78 vs about 190 µs).
- **Packed f16x2 exp [V-sass].** `ex2.approx.f16x2` and `ex2.approx.ftz.bf16x2` compile to 2× `MUFU.EX2.F16/BF16` + `PRMT` on sm_90a (also on sm_100a with nvcc 13.4). There is no throughput gain. This matches the NVIDIA forum report; the packed `MUFU.EX2.F16x2` is cuDNN cc 10.7 only.

### Rejected (with reason)

- **XQA at page 1 via our own JIT build.** One TMA op per 64 B row per head [I slow]. It also needs patching an unsupported config.
- **FlashInfer plan reuse.** uint32 chunk underflow or dropped keys on fresh lengths [V].
- **`cp.async.bulk` (TMA 1D) per 128 B row [V-sass].** The SASS is an ELECT loop of about 8 instructions per row with `UBLKCP` on uniform registers. cp.async LDGSTS is 1 instruction per 4 rows.
- **FlashDecoding++ unified max.** With an FP8/FP16 P, a static max (bound |q|·|k|/8 ≈ 43.8) underflows P for typical rows (P = e^(s−43.8), with s around 20). It is viable only with BF16 P and saves little. Unsafe for the "normal" tests.
- **L2 persisting access window or set-aside to survive the judge's flush.** This violates the cold-L2 intent (gaming). Do not do it.

## 4. Projection (µs, judge-style; [I])

| shape | SGLang | ours now | after R1 | after R1–R4 (mid) | floor |
|---|---|---|---|---|---|
| d1 sliding | 20.8 | 10.6 | 10.6 | 6 | 0.1 |
| d1 full | 31.3 | 18.8 | 18.8 | 12 | 4.3 |
| d16 sliding | 27.0 | 14.8 | 14.8 | 9 | 1.6 |
| d16 full | 200.5 | 95.6 | 95.6 | 92 | 63.2 |
| d32 sliding | 31.4 | 17.3 | 17.3 | 11 | 3.3 |
| d32 full | 383.2 | 185.4 | 185.4 | 180 | 126.4 |
| v1 sliding | 22.8 | 19.4 | 19.4 | 7 | 0.1 |
| v1 full | 35.9 | 29.8 | 22 | 14 | 4.3 |
| v16 sliding | 28.9 | 24.0 | 24.0 | 9 | 1.9 |
| v16 full | 204.8 | 197.3 | 120 | 105 | 63.4 |
| v32 sliding | 34.0 | 29.7 | 29.7 | 12 | 3.7 |
| v32 full | 389.7 | 381.9 | 235 | 200 | 126.8 |
| **geomean** | 1.00 | **1.47** | **≈1.68** | **≈2.46** | |

Load speedups for the R1–R4 column:

| d1 | d16 | d32 | v1 | v16 | v32 |
|---|---|---|---|---|---|
| 3.11 | 2.36 | 2.24 | 2.97 | 2.20 | 2.08 |

A conservative variant gives about 2.0×. It assumes sliding stays at 8/11/14 µs for decode and 12/15/18 µs for verify, with v1/v16/v32 full at 20/115/225 µs. **Reaching ≥2.3× therefore requires R3 (verify sliding) plus R2/R4. R1 alone tops out at about 1.7×.**

## 5. What I verified locally (CPU-only compiles under dev/gpurun, OKC_NOLOCK=1)

All probes are nvcc 13.4, `-arch=sm_90a`. Probe sources are in /tmp/opus_scripts/sass.

| probe | SASS on sm_90a |
|---|---|
| `ex2.approx.f16x2` / `ex2.approx.ftz.bf16x2` | `MUFU.EX2.F16` ×2 + `PRMT` (no packed MUFU) |
| `ex2.approx.ftz.f32` | `MUFU.EX2` |
| `cvt.rn.f16x2.e4m3x2` | `F2FP.F16.E4M3.UNPACK_B` (1 instr / 2 elements) |
| `cvt.rn.satfinite.e4m3x2.f32` | `F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C` |
| `mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32` | 12× `F2FP.F16.E4M3.UNPACK_B` + 2× `HMMA.16816.F32` (emulated) |
| per-lane `cp.async.bulk ... 128 B` | `ELECT` loop with `R2UR` ×3 + `UBLKCP.S.G` per row |

C1 (`problems/attention_decode/c1_dev/c1.cu` + `inst.cu`, `-O3`, copied to /tmp):

| kernel | registers | spills | SASS |
|---|---|---|---|
| `dec_kernel<4,3>` | 164 | 0 | 6016 instr (94.0 KB) |
| `dec_kernel<4,4>` | 162 | 0 | 99.6 KB |
| `ver_kernel<3>` / `ver_kernel<4>` | 128 | 8 B spill | 124.4 / 125.4 KB |

## Sources (all read at the exact versions above)

- **FA3 (sgl-flash-attn @ f89bc2306632d1ec5f97b014dded4254f5b4a907):** https://github.com/sgl-project/sgl-flash-attn/tree/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper
  - `flash_api.cpp`: L355–367, L399–460, L776–786, L1001–1020, L1091
  - `tile_size.h` L10–62
  - `heuristics.h` L10–60
  - `flash_fwd_launch_template.h` L41–48, L226
  - `paged_kv.h` L36–43, L117
  - `mainloop_fwd_sm90_tma_gmma_ws.hpp` L59, L128, L941
  - `flash_fwd_kernel_sm90.h` L459
  - `softmax.h` L64–79, L169–178
  - `instantiations/flash_fwd_hdim128_e4m3_paged_split_sm90.cu`
  - FA4: `flash_attn/cute/utils.py` L703–746, `flash_attn/cute/softmax.py` L231–268
- **sglang-kernel 0.4.9** (https://pypi.org/project/sglang-kernel/0.4.9/, x86_64 wheel): `sgl_kernel/flash_attn.py` L36–72, L230, L364.
- **SGLang @ a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f:**
  - https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/aot/CMakeLists.txt (L83–89, L430–461)
  - `docker/muse_spark/muse-spark.Dockerfile` (flashinfer 0.7.0.post1 + jit-cache, cutlass-dsl 4.8.0, quack 0.6.5, sglang-kernel 0.4.9)
  - `python/sglang/srt/layers/attention/hpc_ops_backend.py` L1–28, L63–65
  - `python/sglang/kernels/ops/attention/flash_attn/cute/interface.py` L696–698
  - `python/sglang/kernels/ops/attention/decode_attention.py`
  - `python/sglang/kernels/ops/muse_spark_v12/helion_megakernels/attention_verify_megakernel.py`
- **FlashInfer 0.7.0.post1** (https://pypi.org/project/flashinfer-python/0.7.0.post1/, sdist + wheel listing):
  - `flashinfer/xqa.py` L257, L387–431
  - `flashinfer/jit/xqa.py` L36–39, L82–86
  - `flashinfer/decode.py` L909–920, L1206–1230, L1610–1611, L3486–3487
  - `flashinfer/prefill.py` L2212–2221
  - `flashinfer/utils.py` L435–487
  - `flashinfer/jit/env.py` L371–377
  - `flashinfer/cudnn/decode.py`
  - `include/flashinfer/attention/decode.cuh` L428–438
  - `include/flashinfer/attention/hopper/quantization/kernel_traits.cuh` L90–160
  - `include/flashinfer/attention/hopper/sparse_mainloop.cuh` L55
  - `csrc/xqa/mha_sm90.cu`: L26, L46–104, L425–447, L905–906, L960–991, L1708–1732
  - `csrc/xqa/gmma.cuh`
  - `csrc/xqa/tensorMap.cpp` L77–89
- **HPC-Ops @ ab1a402724635507037426068f6cddc3d30dc0a8:** https://github.com/Tencent/hpc-ops/tree/ab1a402724635507037426068f6cddc3d30dc0a8/src/attention
  - `decode/decode.cc`
  - `decode/sm90/dynamic/smallm_fp8_qpertoken_perhead_kvpertensor_dim128_dynamic.cu` L209–257
  - `decode/assign_task.cu` L42 ff.
  - `prefill/warp_spec_with_kvcache_fp8_dim128.cu` L198–217
- **TileLang v0.1.12:** https://github.com/tile-ai/tilelang/blob/v0.1.12/examples/deepseek_v32/sparse_mla_fwd_pipelined.py (L80–295) and `examples/flash_decoding/example_gqa_decode.py`.
- **Papers, forums and PRs:**
  - [ClusterFusion (arXiv 2508.18850)](https://arxiv.org/pdf/2508.18850), §2.3, Fig. 5 (DSMEM latency, bandwidth and active SMs on H100)
  - [FlashAttention-3 NeurIPS'24 slides](https://neurips.cc/media/neurips-2024/Slides/93328.pdf) (MUFU 16 ops/clk/SM; 3.9 TFLOPS special functions vs 989 TFLOPS matmul)
  - [flash-attention issue #1225](https://github.com/Dao-AILab/flash-attention/issues/1225)
  - [NVIDIA forum: ex2.approx.f16x2 lowering](https://forums.developer.nvidia.com/t/how-to-use-the-ex2-approx-f16x2-instruction/304825)
  - [cuDNN-frontend PR #1424 (MUFU.EX2.F16x2 on cc 10.7)](https://github.com/NVIDIA/cudnn-frontend/pull/1424)
  - [FlashAttention-4 (Colfax)](https://research.colfax-intl.com/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-asymmetric-hardware-scaling/)
  - [LeanAttention (MLSys'25)](https://proceedings.mlsys.org/paper_files/paper/2025/hash/16ec6494e9b5a4138de7238761d715b4-Abstract-Conference.html)
  - [TRT-LLM XQA blog](https://nvidia.github.io/TensorRT-LLM/0.21.0rc1/blogs/XQA-kernel.html) (end-to-end numbers only, no kernel bandwidth)
- **Repo:**
  - `problems/attention_decode/{TASK.md, reference.py, baseline.py, NOTES.md, PLAN.md, cand_c1.py, cand_c1_frozen.py, c1_dev/c1.cu}`
  - `dev/h200_lab/RESULTS.md` (graph costs, DRAM in-flight needs, instruction-fetch cost)
