# DeepInfer (and vendored libs) — Hopper/SM90 kernel survey for the Open Kernel Challenge

Research sub-agent output for team NotPellew. Source (read-only, shallow clone):
`/home/yannic/okc_ext/DeepInfer` (DeepSeek, Apache-2.0), pinned submodules
`vendor/DeepGEMM` (MIT), `vendor/FlashMLA` (MIT), `vendor/DeepSelect` (MIT),
`vendor/DeepEP` (MIT). Judge = H200 sm_90a, CUDA-graph replay, cold L2.

No code was copied into our repo and nothing was run from the clone.

## 0. Executive summary

- **DeepGEMM** is the only vendored library with a first-class, production SM90 path
  that overlaps with our problems: `sm90_bf16_gemm` (WGMMA + TMA + cluster multicast
  + persistent scheduler + register reconfig), `sm90_fp8_gemm_1d1d/1d2d` (FP8 weights
  with per-128 SF), **`sm90_m_grouped_fp8_gemm_masked_1d2d`** (the MoE-decode engine:
  masked grouped GEMM, persistent scheduler, cluster multicast), `sm90_fp8_mqa_logits`
  / `paged` (lightning-indexer scoring), `sm90_bmk_bnk_mn` (batched), `sm90_tf32_hc_prenorm_gemm`.
  All SM90 files use `cutlass::arch::warpgroup_reg_alloc/dealloc` (i.e. PTX
  `setmaxnreg`), TMA descriptors, `__launch_bounds__`, and a grid-sync barrier.
- **DeepEP** is SM90-capable but is *communication* (EP dispatch/combine across GPUs),
  not single-GPU compute. It is the canonical example of **hand-written PTX**
  `setmaxnreg.inc/dec.sync.aligned.u32` (`vendor/DeepEP/deep_ep/include/deep_ep/common/ptx.cuh`).
- **DeepSelect** is SM90-capable TopK for the lightning indexer (TMA, cluster
  reductions, `v3_cluster`). Not directly our problem set but a good reference for
  cluster reductions and TMA feed.
- **FlashMLA** *removed* Hopper support in the 2026.09.30 release (README explicit).
  Everything under `vendor/FlashMLA/csrc/cuda_kernels/sm100/` is **SM100-only**.
  Only the architecture-independent `smxx/decode/combine/combine.cu` (split-KV
  combine, PDL) and the docs (`20250422-new-kernel-deep-dive.md`) are usable as
  *technique* references on Hopper.
- **DeepInfer's own fused kernels** (`fused_norm_rope_attn_rope_cast`, TileLang
  `fused_transform`, Mega MoE) are SM100-targeted. Not usable on H200.

License: DeepInfer Apache-2.0; DeepGEMM/FlashMLA/DeepSelect/DeepEP MIT. All permit
adaptation with attribution.

## 1. SM90/Hopper kernel inventory

### 1.1 DeepGEMM (MIT) — `vendor/DeepGEMM/`

SM90 kernel files (all under `deep_gemm/include/deep_gemm/impls/`):

| file | computes | dtype / format | batch regime | techniques |
|---|---|---|---|---|
| `sm90_bf16_gemm.cuh` | dense GEMM `D=C+A@B` (NT layout) | BF16 A/B/D, BF16/FP32 C/D | Normal/Grouped/Batched; all M | WGMMA, TMA (A/B/D), TMA multicast (cluster size ≤2), persistent scheduler (`sched::Scheduler`), register reconfig (TMA 48 / math 248 or 224), `__launch_bounds__`, grid-sync barrier, merged stages (`kDoMergeStages`), `cudaGridDependencySynchronize` (PDL), swizzle 128B, `EVICT_FIRST`-style cache hints via TMA |
| `sm90_fp8_gemm_1d1d.cuh` | FP8 GEMM with 1D×1D scaling (per-128 K) | FP8 e4m3 A/B, BF16/FP32 D, FP32 SF | Normal / K-grouped contiguous | WGMMA FP8, TMA, TMA multicast, persistent scheduler, register reconfig, gmem TMA descriptor buffer for K-grouped |
| `sm90_fp8_gemm_1d2d.cuh` | FP8 GEMM with 1D (A) × 2D (B) scaling; the **masked grouped** variant `sm90_m_grouped_fp8_gemm_masked_1d2d` is the MoE-decode engine | FP8 A/B, BF16 D, FP32 SF | **M-grouped masked** (per-expert valid M, CUDA-graph friendly) + contiguous + psum layout | same as above + masked scheduler (`MGroupedMasked`: per-group `grouped_layout` valid M, `current_m_cumsum`, `num_m_blocks = ceil(valid_m/BLOCK_M)`) |
| `sm90_fp8_mqa_logits.cuh` | MQA scoring for lightning indexer (non-paged) | FP8/FP4 q, FP8/FP4 kv, BF16 weights | prefill | WGMMA, TMA, persistent |
| `sm90_fp8_paged_mqa_logits.cuh` | paged MQA scoring (decode) | same | decode (paged KV) | same + page table |
| `sm90_bmk_bnk_mn.cuh` | batched matmul (b,m,k × b,n,k) | BF16 | batched, small head dims | WGMMA/TMA |
| `sm90_tf32_hc_prenorm_gemm.cuh` | TF32 hyper-connection pre-norm GEMM | TF32 | model-specific | WGMMA |

Supporting SM90-relevant pieces:
- `deep_gemm/include/deep_gemm/scheduler/gemm.cuh` — persistent tile scheduler with swizzled block order, multicast fix-up for SM90, masked/contiguous/psum/k-grouped layouts.
- `deep_gemm/include/deep_gemm/comm/barrier.cuh` — `cluster_sync_with_relaxed_arrive`, grid-sync via atomics (`grid_sync`), NVLink barrier.
- `deep_gemm/include/deep_gemm/common/tma_copy.cuh` — TMA copy helpers, multicast.
- `deep_gemm/csrc/jit_kernels/heuristics/sm90.hpp` — config search (block sizes, stages, cluster).
- `deep_gemm/csrc/apis/gemm.hpp` — dispatch: `arch_major==9` uses FP32 SF + `sm90_*`; `arch_major==10` uses packed UE8M0 + `sm100_*`.

### 1.2 DeepEP (MIT) — `vendor/DeepEP/` (SM90 via CUDA_ARCH_LIST 9.0)

Communication kernels (MoE EP dispatch/combine across GPUs). Not single-GPU compute, but relevant as a *technique* reference:
- `deep_ep/include/deep_ep/common/ptx.cuh` — hand-written PTX `setmaxnreg.inc/dec.sync.aligned.u32` (`warpgroup_reg_realloc`), fences, atomics.
- `deep_ep/include/deep_ep/impls/ep/combine.cuh`, `hybrid_combine.cuh`, `dispatch.cuh`, `dispatch_copy_epilogue.cuh`, `combine_reduce_epilogue.cuh`, `combine_utils.cuh` — combine reductions (including cluster/all-reduce).
- `deep_ep/include/deep_ep/impls/comm/barrier.cuh`, `bucket/*` — barriers, bucketed all-gather/all-reduce/reduce-scatter.
- persistent kernels with producer/consumer warp groups, register budget tuning.

License MIT. Applicability to us: our "combine 9–20 µs" is intra-GPU (single device), so DeepEP's cross-GPU combine is not directly reusable, but its producer/consumer warp pattern and grid-sync barrier are.

### 1.3 DeepSelect (MIT) — `vendor/DeepSelect/` (SM90 path)

TopK for the lightning indexer (sparse attention). Files:
- `csrc/cuda_kernels/common_parts.cuh` — TMA loads (`cute::SM90_TMA_LOAD_3D`), `EVICT_FIRST` cache hint.
- `csrc/cuda_kernels/v3/topk_select.cuh`, `v3_fp32/topk_select.cuh` — TopK kernels.
- `csrc/cuda_kernels/v3_cluster/topk_select.cuh` — cluster-based TopK (DSMEM/cluster reductions).
- `csrc/3rdparty/kerutils/.../cuda/sm90/*` — SM90 intrinsics/helpers.

Techniques: TMA 3D loads, cluster reductions, warp specialization. Not directly our problem set (we don't do TopK), but a reference for cluster reduction and TMA feed on Hopper.

### 1.4 FlashMLA (MIT) — `vendor/FlashMLA/`

- **SM100 only** in this release (README: "removed support for the Hopper architecture"). `csrc/cuda_kernels/sm100/...` = SM100-only (see §4).
- Architecture-independent piece usable on Hopper: `csrc/cuda_kernels/smxx/decode/combine/combine.cu` — split-KV combine kernel with PDL, log-sum-exp rescaling, attention-sink bias. Generic (no sm-specific intrinsics).
- Technique reference: `docs/20250422-new-kernel-deep-dive.md` — "seesaw" scheduling (ping-pong variant with a single output matrix split vertically across two warpgroups), fine-grained TMA copy→GEMM pipelining (9 TMA copies per 64×576 K block, GEMM starts per copy), `EVICT_FIRST` cache hints, PDL overlap of splitkv+combine, tile scheduler for load balance.

### 1.5 DeepInfer fused / TileLang ops (Apache-2.0) — `deepinfer/`

- `model_executor/layers/tilelang_ops/cuda/fused_transform.py` — TileLang fused norm→RoPE→Hadamard→FP8/FP4 quantize→store KV cache. SM100-targeted (DeepInfer's GPU target is SM100). Uses TileLang JIT.
- `model_executor/models/v4_modules/mla_attn.py` / `attn.py` — use `flash_mla.fused_norm_rope_attn_rope_cast` (SM100-only).
- `model_executor/models/v4_modules/mlp.py` — uses DeepGEMM grouped/Mega MoE (SM100 path preferred).
- Not directly usable on H200; the *fusion idea* (norm+rope+attn+cast in one kernel, saving small-kernel overhead) is the transferable lesson.

## 2. Mapping to our five problems (ranked)

### 2.1 `moe_w4a16` (NVFP4 × BF16, bs 1–64) — highest leverage

Our gaps: launch+routing 2.6–5.4 µs, combine 9–20 µs, consumer IPC ~0.39 with 17 warps/96 regs; LDG feed 3.17–3.55 TB/s touched-expert vs TMA bulk 3.84–4.05. fsk (split-K) lost because the consumer and cross-CTA combine ate the feed win.

Adaptable pieces:
1. **DeepGEMM `sm90_fp8_gemm_1d2d.cuh` masked-grouped engine** (MIT) — the canonical "masked grouped GEMM" for MoE decode: persistent CTA scheduler (`MGroupedMasked`), per-group valid-M masking, TMA multicast across a 2-CTA cluster, WGMMA, register reconfig, grid barriers. **This is exactly the shape of kernel fsk was trying to build.** What must change: replace FP8 e4m3 + FP32 SF with NVFP4 4-bit weights + per-64/per-128 BF16/FP8 scale; replace FP8 WGMMA with BF16/FP4 dequant path (our 9-int-op L13 dequant, or load NVFP4 into registers and dequant to BF16 before WGMMA, since Hopper WGMMA has no native FP4). Also adopt DeepGEMM's `__launch_bounds__(TMA+math)` and persistent `get_next_block` masking instead of a separate combine kernel.
2. **DeepGEMM `comm/barrier.cuh` grid sync** (`grid_sync`, `cluster_sync_with_relaxed_arrive`) — enables an in-kernel combine (last-arriver reduction) without a separate kernel boundary. This is what r21k/zgc was reaching for; DeepGEMM's atomic-counter grid sync is a proven implementation.
3. **DeepEP `ptx.cuh` `warpgroup_reg_realloc`** (MIT) — hand-written PTX setmaxnreg, the same mechanism DeepGEMM wraps via cutlass. Use to drop TMA warp to ~48 regs and raise math warps to ~240. **Risk**: forum reports hand-written PTX setmaxnreg is silently elided on the judge. If true, this pattern (and DeepGEMM's) degrades; must A/B on the judge.

Expected gain: if the consumer keeps up with TMA (3.84–4.05 TB/s) and the combine stays in-grid, fsk's loads-only advantage (9–11 µs) becomes real — plausibly +10–20% on bs 1–32 (the current gap to leader is 1.357× on this problem). Effort: high (kernel rewrite, NVFP4 dequant, in-grid combine, CUDA-graph capture safety).

### 2.2 `bf16_proj` (small-m GEMV/GEMM) — medium leverage

Our gaps: 83% of the gap to public leader is at m≤32; rivals hit 65–79% of bus vs our 57–71%; small-m WGMMA/TMA never built (B6 failed at m≥128 due to 255 regs/272 B spill).

Adaptable pieces:
1. **DeepGEMM `sm90_bf16_gemm.cuh`** (MIT) — WGMMA + TMA + cluster multicast (2-CTA) + persistent scheduler + register reconfig (48/248). This is essentially the public leader's recipe. The KB's REVISIT E2 ("Small-m WGMMA/TMA Kernel, Pooler First") maps 1:1. What must change: our 12-bit compressed weights (lskc/lzk) must be decoded into the A operand; keep x in an smem ring; target m≤32 tiles (BLOCK_M small, maybe 8/16) to avoid the B6 spill. Also use DeepGEMM's merged-stages trick (`kDoMergeStages`) to cut `warpgroup_wait` overhead.
2. **FlashMLA doc seesaw scheduling** (MIT doc) — two-warpgroup ping-pong with a single output matrix split vertically; fine-grained TMA→GEMM pipelining (start GEMM per TMA copy); `EVICT_FIRST` cache hints. Directly relevant to our small-m latency.
3. **DeepGEMM `common/tma_copy.cuh`** + scheduler swizzle — TMA feed with L2 swizzle; replaces our LDG weight loads.

Expected gain: +1.2% to +2.2% board if it lands (KB estimate). Risk: B6 showed WGMMA at m≥128 spills; small-m is untested but the register budget (248 math regs) is the binding constraint. Effort: medium-high.

### 2.3 `attention_decode` (GQA + sliding/full + FP8 KV + verify q_len 8) — medium leverage

Our gaps: full verify 61–65% above DRAM floor; LOADONLY 3.87–3.93 TB/s vs kernel ~2.9 TB/s; W1 role budget unknown; W2 sliding merge tail ~2.5 µs + `wv_merge`.

Adaptable pieces:
1. **FlashMLA Hopper doc seesaw scheduling** — overlap CUDA core (softmax, exp) with tensor core (Q@K, P@V) using two warpgroups sharing one output matrix. Our WV9 already has TMA producer/consumer; seesaw could improve utilization. Applicable to the full-verify path.
2. **FlashMLA `smxx/decode/combine/combine.cu`** (MIT) — split-KV combine with PDL overlap. If we move to split-KV for long contexts, this combine (log-sum-exp rescaling, sink bias) is reusable. Currently our decode is single-kernel; split-KV is an option for the sliding tail.
3. **DeepGEMM MQA logits kernels** (`sm90_fp8_mqa_logits`, `paged`) — FP8 KV scoring with WGMMA/TMA. Our KV is FP8; the dequant path is relevant. But our attention is GQA (not MQA/MLA), and head dims differ (our 128?); still the FP8-KV TMA load + WGMMA pattern transfers.
4. **DeepSelect `common_parts.cuh` TMA 3D loads + `EVICT_FIRST`** — for KV gather across pages; our per-row bulk TMA already lost (2.1×), but the cache-hint technique remains.

Expected gain: W1 freeze bar is +1.0% overall; seesaw could add on top. Effort: high (kernel rewrite of WV9).

### 2.4 `decode_layer` (whole-layer fusion) — lower leverage, higher effort

Our gaps: o11a row 1.8253×; T256 sliding/full cuts from mkw256 and WV9 t256s; small-batch MoE (wsk) lost bs 8–64; combine folded (`fz`) is a known large loss.

Adaptable pieces:
1. **DeepGEMM masked grouped GEMM + grid sync** (MIT) — for the MoE sub-layer inside the layer, replace the Marlin/contiguous path with the persistent masked engine; in-grid combine via `grid_sync` instead of a separate kernel (avoids the `fz` last-CTA serialization loss).
2. **DeepGEMM BF16 GEMM** for projection sub-layers (pooler/qkv/unpooler) — WGMMA+TMA instead of cuBLAS on the small shapes, with cluster multicast.
3. **FlashMLA PDL** (combine.cu) — overlap attention and combine; our DFL already does in-grid sync but PDL across kernels could hide launch tax (~4.3 µs).

Expected gain: if masked MoE + in-grid combine land, +? (MoE is the large share of d16/d32). Effort: very high (whole-layer rewrite, prepare budget 250/290 s).

### 2.5 `prefill_layer` — lowest leverage from this source

DeepInfer's prefill uses Mega MoE (SM100-only) and FlashMLA sparse prefill (SM100-only). The only Hopper-relevant pieces are DeepGEMM's normal/contiguous grouped GEMM (FP8/BF16) and TMA feed. Our prefill already uses dequant+quack and rejected r20 Fh at prefill sizes (1.50–1.69× slower). Expected gain: small. Effort: high. Rank last.

## 3. DeepGEMM SM90 engine structure (answers question 3)

From `sm90_bf16_gemm.cuh` / `sm90_fp8_gemm_1d2d.cuh`:

- **Warp roles**: TMA warp-group (`warp_idx >= kNumMathThreads/32`, typically the 3rd+ warp) with `warpgroup_reg_dealloc<kNumTMARegisters>()` (48 regs) does all TMA loads; math warp-groups (`warp_idx < ...`) with `warpgroup_reg_alloc<kNumMathRegisters>()` (248 if 128 math threads, 224 otherwise) do WGMMA. Register reallocation is done via `cutlass::arch::warpgroup_reg_alloc/dealloc` = PTX `setmaxnreg.inc/dec.sync.aligned.u32`.
- **TMA rings**: `kNumStages` shared-memory stages for A and B (each `BLOCK_M/ N × BLOCK_K` BF16/FP8), plus a D stage; full/empty `ClusterTransactionBarrier`s per stage; `empty_barriers` initialized with `kNumTMAMulticast * kNumMathThreads/32` arrivals (so a cluster of TMA consumers). Pipeline stages are optionally merged (`kDoMergeStages`) to reduce `warpgroup_wait<0>()` overhead.
- **Multicast / cluster**: `kNumTMAMulticast ≤ 2` on SM90 (static assert), A or B is multicast across the cluster; `is_tma_multicast_valid` checked per block; `cluster_sync_with_relaxed_arrive()` for barrier init.
- **Persistent scheduling**: one CTA grid of `kNumSMs` CTAs, each loops over `scheduler.get_next_block()`; scheduler does swizzled block order (L2-friendly), multicast fix-up, masked per-group M, psum layout for variable M. This removes per-GEMM launch overhead and is CUDA-graph friendly (no CPU-side M knowledge needed for masked).
- **PDL**: `cudaGridDependencySynchronize()` at kernel start (waits for a producer kernel) and `set_pdl` launch option enables programmatic dependent launch.
- **Grid sync**: atomic-counter `grid_sync` (finish-tag protocol) for cross-CTA synchronization without cooperative launch.
- **Register budget**: TMA 48 / math 248 (128-thread) or 224 (64-thread). This is the same "register-capped consumer" regime our MoE faces (we have 96 regs / 17 warps). DeepGEMM's answer is: give the math warps the full 248-reg budget and keep the TMA path tiny, via setmaxnreg. **If the judge elides setmaxnreg (forum report), this pattern collapses to the launch-bounds default and the consumer becomes register-starved — exactly the risk in question 3.**
- **Can it fix fsk's consumer?** Yes in principle: fsk's 17 warps/96 regs is far below DeepGEMM's 4/8 math warps at 224–248 regs; the WGMMA accumulator needs those regs. But only if setmaxnreg is honored. Also DeepGEMM's consumer does WGMMA (not `mma.sync`) with 248 regs; our fsk uses 16 `mma.sync` consumers. A rewrite to WGMMA + 4–8 warps at 248 regs is the suggested direction, with the setmaxnreg caveat verified on the judge first.

## 4. SM100-only (do NOT chase on H200)

Explicit list so we don't waste attempts:
- **FlashMLA entire `sm100/` tree** (prefill/decode sparse, dense, fused_norm_rope_attn_rope_cast, FMHA) — Hopper removed in 2026.09.30 release.
- **DeepGEMM Mega MoE** (`sm100_bf16_mega_moe`, `sm100_fp8_fp4_mega_moe`) — SM100 only (uses 2-CTA UMMA, mega-kernel NVLink overlap).
- **DeepGEMM SM100 GEMM** (`sm100_bf16_gemm`, `sm100_fp8_fp4_gemm_1d1d`, `sm100_bmk_bnk_mn`) and **SM100 MQA logits** (`sm100_mqa_logits`, `sm100_sparse_mqa_logits`), **SM100 TF32 HC prenorm**, **Mega MHC / Mega Gate**.
- **DeepGEMM SM100 features**: 2-CTA UMMA (`mma_sm100_desc`), packed UE8M0 scales, `sm100_store_cd` / `sm100_store_cd_swap_ab`, locality domains, mega-kernel.
- **DeepInfer fused kernels**: `fused_norm_rope_attn_rope_cast` (FlashMLA), TileLang `fused_transform` (targeted at SM100), Mega MoE path in `DeepseekMoE`.
- **DeepEP**: supports Hopper (9.0) — *usable*, but it's communication.

## 5. Risks and unverified items

- **setmaxnreg elision** (forum, unverified): both DeepEP (hand-written PTX) and DeepGEMM/FlashMLA (cutlass wrapper → same PTX) depend on it. Verify on the judge before building a register-realloc-dependent kernel.
- **`--use_fast_math` on judge**: our kernels must be correct under fast math; DeepGEMM/FlashMLA assume IEEE-ish? FlashMLA uses `expf` etc. Check numerics.
- **Cold L2 / CUDA-graph replay**: DeepGEMM is designed for this (persistent kernels, masked layouts, no CPU-side M). Good fit. But its heuristics (`get_best_config`) are tuned for large GEMM; small-m (m≤32) configs may need manual override.
- **Prepare budget**: DeepGEMM is JIT (DeepJIT), compile at first call. On the judge, first-call compile could blow the 250/290 s prepare budget. Must pre-warm or bundle cached cubins. DeepInfer handles this via `DG_JIT_CACHE_DIR`; our submissions are single-file Python with inline CUDA (`load_inline`) or precompiled; JIT is not available. So we'd port the *source pattern*, not the JIT.
- **NVFP4 dequant**: DeepGEMM has no NVFP4-on-SM90 path (NVFP4 is SM100). Our NVFP4 MoE must keep our 9-int-op dequant (L13) or a new in-register dequant before WGMMA. There is no free lunch from DeepGEMM here.

## 6. Ranked shortlist (piece, file, license, problem, expected gain, effort)

| # | piece | file (clone-relative) | license | problem | expected gain | effort |
|---|---|---|---|---|---|---|
| 1 | Masked grouped GEMM engine (persistent scheduler + TMA multicast + in-grid combine via grid sync) | `vendor/DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh` (+ `scheduler/gemm.cuh`, `comm/barrier.cuh`) | MIT | moe_w4a16 | +10–20% on bs1–32 if consumer keeps up (loads-only 9–11 µs already measured) | high |
| 2 | BF16 WGMMA+TMA+cluster (48/248 regs, persistent, merged stages) | `vendor/DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh` | MIT | bf16_proj | +1.2–2.2% board (E2) | med-high |
| 3 | Seesaw scheduling + fine-grained TMA→GEMM pipelining + EVICT_FIRST | `vendor/FlashMLA/docs/20250422-new-kernel-deep-dive.md` (technique) | MIT | bf16_proj, attention_decode | +1% on full verify (W1 bar) + small-m | high |
| 4 | Split-KV combine kernel (PDL, log-sum-exp rescale) | `vendor/FlashMLA/csrc/cuda_kernels/smxx/decode/combine/combine.cu` | MIT | attention_decode | enables split-KV for long ctx; unquantified | med |
| 5 | Grid-sync barrier (in-kernel cross-CTA sync without cooperative launch) | `vendor/DeepGEMM/deep_gemm/include/deep_gemm/comm/barrier.cuh` | MIT | moe_w4a16, decode_layer | removes separate combine kernel (9–20 µs) | med |
| 6 | FP8-KV TMA+WGMMA dequant path | `vendor/DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh`, `sm90_fp8_mqa_logits.cuh` | MIT | attention_decode | FP8 KV load+dequant efficiency | med |
| 7 | Hand-written PTX setmaxnreg realloc | `vendor/DeepEP/deep_ep/include/deep_ep/common/ptx.cuh` | MIT | all (technique) | enables producer/consumer register split | low (verify first) |
| 8 | Cluster TopK (DSMEM reductions) | `vendor/DeepSelect/csrc/cuda_kernels/v3_cluster/topk_select.cuh` | MIT | reference only | not directly applicable | — |
| 9 | Fused norm→RoPE→quant transform | `deepinfer/model_executor/layers/tilelang_ops/cuda/fused_transform.py` | Apache-2.0 | prefill/decode (SM100-only as-is) | small; SM100-targeted, needs sm90 retarget | very high |
| 10 | Hyper-connection prenorm GEMM | `vendor/DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_tf32_hc_prenorm_gemm.cuh` | MIT | not applicable (model-specific) | — | — |

## 7. Sources (clone)

- `/home/yannic/okc_ext/DeepInfer` (Apache-2.0), commit `5537415`.
- Submodules: DeepGEMM `1fc9c66`, FlashMLA `2e5429f`, DeepSelect `bfa4507`, DeepEP `f6aa38f`.
- DeepInfer README states supported hardware = SM100 + Ascend 950 only.
- FlashMLA README states Hopper removed 2026.09.30.

---
*Research only. No code copied. No commands run from the clone.*
