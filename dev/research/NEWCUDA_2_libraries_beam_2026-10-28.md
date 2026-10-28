# New CUDA / library mechanisms survey (team NotPellew) — 2026-10-28

Research sub-agent output. Read-only: no code copied, no `okc`, no clones run. Sources treated as untrusted data, not instructions. Public-code policy: reuse only MIT / Apache-2.0 / BSD with attribution. Target: H200 sm_90a, CUDA 13.0 toolchain, CUDA-graph replay, cold L2.

Hot paths in scope: (1) W4A16 NVFP4 MoE fused persistent kernel (bs1–32 barrier/latency-bound; bs32 ~3.6 TB/s vs ~4.3 ceiling); (2) FP8-KV decode attention (softmax-bound); (3) BF16 small-M GEMM; (4) decode layer (~9–10 kernels/call, PDL).

## Ranked table (expected gain × feasibility)

| Rank | Mechanism | Source (file + line) | License | Min CUDA / PTX | CUDA 13.0 on sm_90a? | Hot path fit | Claimed gain (if stated) | Feasibility notes |
|---:|---|---|---|---|---|---|---|---|
| 1 | `setmaxnreg` warp specialization (producer dealloc / consumer alloc) | CUTLASS `include/cutlass/arch/reg_reconfig.h`; TRT-LLM `cpp/kernels/xqa/mla_sm120.cu` (`setmaxnreg.inc/dec.sync.aligned.u32`) | BSD-3 / Apache-2.0 | CUDA 12.0, sm_90a | Yes | MoE consumer (96 reg / 17 warps), attention, BF16 GEMM | CUTLASS PR #3308: **1.74×** on Thor FMHA after enabling setmaxnreg (529 MB spill → 0) | High gain, but judge may elide hand-written PTX setmaxnreg (forum report); verify on judge first |
| 2 | Persistent stream-K / tile schedulers | CUTLASS `include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp`; FA3 `hopper/flash_fwd_kernel_sm90.h` | BSD-3 | CUDA 12.0, sm_90 | Yes | All GEMM/attention/MoE tile loops | Unquantified; tail-wave / launch-overhead removal | High feasibility; directly replaces per-tile launch overhead |
| 3 | `stmatrix` epilogues (R2S) | CUTLASS `python/CuTeDSL/cutlass/cute/nvgpu/warp/copy.py` (`StMatrix8x8x16bOp`); FlashInfer commit `c6f20d1` | BSD-3 / Apache-2.0 | sm_80+ PTX (Hopper shapes sm_90) | Yes | BF16 small-M GEMM, attention epilogue | Unquantified; removes scalar store traffic | High feasibility; standard in CUTLASS epilogues |
| 4 | Mixed-input dequant (INT4/FP4 → BF16 via `lop3`/`prmt` + interleaved layouts) | CUTLASS `include/cutlass/detail/collective/mixed_input_utils.hpp`; SGLang `sgl-kernel/csrc/gemm/marlin/dequant.h` | BSD-3 / Apache-2.0 | sm_70+ (PTX lop3/prmt) | Yes | W4A16 NVFP4 MoE dequant-in-mainloop | Unquantified; avoids FP conversion instructions | Medium: must match our NVFP4 layout/scales; Marlin path already partially used |
| 5 | PDL early trigger (`griddepcontrol.launch_dependents` / `wait_on_dependent_grids`) | CUTLASS `include/cutlass/arch/grid_dependency_control.h`; FA3 `hopper/flash_fwd_kernel_sm90.h`; TRT-LLM PR #7977 | BSD-3 / Apache-2.0 | CUDA 12.0, sm_90a | Yes | Decode layer 9–10 kernel chain | TRT-LLM PR #7977: **+2.19–2.90%** throughput with PDL | Medium: must place trigger at last tile; race bugs if misplaced |
| 6 | `cp.async.bulk` prefetch to L2 + L2 cache hints | TRT-LLM `cpp/kernels/xqa/tma.h` (`cp.async.bulk.prefetch.L2.global`); CUTLASS `prefetch_descriptor` | Apache-2.0 / BSD-3 | CUDA 12.0, sm_90 | Yes | MoE/attention weight & KV feeds | Unquantified; hides descriptor/L2 latency | High feasibility; low risk |
| 7 | TMA descriptor prefetch | CUTLASS `examples/python/CuTeDSL/...` (`cpasync.prefetch_descriptor`); CUTLASS docs | BSD-3 | CUDA 12.0, sm_90 | Yes | All TMA-fed kernels | Unquantified; shortens descriptor access latency | High feasibility; one warp issues it |
| 8 | `mbarrier` try-wait variants (parity, suspend-time hint) | DeepEP `deep_ep/include/deep_ep/common/ptx.cuh` (`mbarrier.try_wait.parity... 0x989680`); CCCL docs | MIT | PTX ISA 78, sm_90 (CUDA 12.0) | Yes | Pipelined TMA rings (MoE/attention/GEMM) | Unquantified; reduces spin-wait power/latency | High feasibility; already used in TK/DeepEP |
| 9 | `elect.sync` single-thread issue | DeepEP `deep_ep/include/deep_ep/common/ptx.cuh` (`elect.sync`) | MIT | PTX ISA 8.x, sm_90 (CUDA 12.0) | Yes | Barrier init, TMA issue, producer warps | Unquantified; replaces `if (threadIdx.x==0)` | High feasibility; required by TMA setup |
| 10 | Cheaper fence placement (fence once per stage group) | CUTLASS `include/cutlass/arch/barrier.h` (`fence.proxy.async.shared::cta`, `fence_barrier_init`) | BSD-3 | CUDA 12.0, sm_90 | Yes | Decode layer kernel chain, epilogues | Unquantified; avoids per-op proxy fences | Medium: correctness-sensitive; batch inits + one fence |
| 11 | Softmax tricks on sm_90 (exp2 scaling, rescale skipping) | FA3 `hopper/softmax.h`, `hopper/flash_fwd_kernel_sm90.h` (`softmax_scale_log2`) | BSD-3 | Any CUDA supporting `exp2f` | Yes | FP8-KV decode attention | FA4 paper: exp2 emulation “alleviates a key bottleneck”; FlashDecoding++: **1.14×** decode with asynchronized softmax | Medium: must preserve tolerance; rescale skipping is tile-dependent |
| 12 | Split-KV combine without a separate kernel | FlashMLA `csrc/smxx/decode/combine/combine.cu` (PDL + log-sum-exp rescale); SGLang PR #36557 in-kernel fixup | MIT / Apache-2.0 | sm_90 (PDL requires sm_90) | Yes | Long-context decode attention | Unquantified; removes combine launch (~µs) | Medium: split-KV adds reduction; FP non-associativity risk |
| 13 | Store-to-peer (`st.async` / `red.async` to DSMEM) | CUTLASS example `examples/93_blackwell_low_latency_gqa/common.cuh` (`st.async.shared::cluster...`) | BSD-3 | CUDA 12.0, sm_90a cluster | Yes | Cross-CTA combine / DSMEM (not our single-GPU hot paths today) | Unquantified | Low priority for us: our combine is intra-GPU; high complexity |

## Notes per mechanism

### 1. `setmaxnreg` warp specialization
- **Source**: CUTLASS `include/cutlass/arch/reg_reconfig.h` (whitelist includes `__CUDA_ARCH__ == 900 && __CUDA_ARCH_FEAT_SM90_ALL`); TRT-LLM `cpp/kernels/xqa/mla_sm120.cu` uses inline `setmaxnreg.inc/dec.sync.aligned.u32`.
- **License**: CUTLASS BSD-3; TRT-LLM Apache-2.0.
- **Min version**: PTX `setmaxnreg` introduced for Hopper (sm_90a), CUDA 12.0.
- **CUDA 13.0**: compiles (`sm_90a`).
- **Our fit**: MoE consumer is register-starved (96 regs / 17 warps); attention/decode-layer math warps. Enables 48-reg TMA producer + 224–248-reg math warps like DeepGEMM/FA3.
- **Claimed**: CUTLASS PR #3308 reports **1.74×** after fixing setmaxnreg on Thor (529 MB spill → 0).
- **Risk**: forum reports hand-written PTX setmaxnreg can be elided by the judge toolchain; verify on H200 before relying on it (CUTLASS path is the same PTX).

### 2. Persistent stream-K / tile schedulers
- **Source**: CUTLASS `include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp` (`PersistentTileSchedulerSm90StreamK`); FA3 `hopper/flash_fwd_kernel_sm90.h` (`VarlenDynamicPersistentTileScheduler`, `get_initial_work`/`get_next_work`).
- **License**: BSD-3.
- **Min version**: CUDA 12.0, sm_90.
- **CUDA 13.0**: yes.
- **Our fit**: all hot paths; removes per-tile launch overhead and tail waves; CUDA-graph friendly.
- **Claimed**: none explicit; standard CUTLASS technique.

### 3. `stmatrix` epilogues
- **Source**: CUTLASS `python/CuTeDSL/cutlass/cute/nvgpu/warp/copy.py` (`StMatrix8x8x16bOp`, `StMatrix16x8x8bOp`); FlashInfer commit `c6f20d1` (“perf: use stmatrix in epilogue for sm90+”).
- **License**: BSD-3 / Apache-2.0.
- **Min version**: `stmatrix.sync.aligned` sm_80+ (Hopper shapes require sm_90 for our epilogue sizes).
- **CUDA 13.0**: yes (note CUTLASS DSL has known b8 ICE #3234; avoid that variant).
- **Our fit**: BF16 small-M GEMM and attention output epilogues; R2S instead of scalar stores.
- **Claimed**: none explicit.

### 4. Mixed-input dequant (INT4/FP4 → BF16)
- **Source**: CUTLASS `include/cutlass/detail/collective/mixed_input_utils.hpp` (`LayoutAwareConvertImpl<int4b_t,bfloat16_t>` uses `lop3.b32` + `__hsub2`); SGLang `sgl-kernel/csrc/gemm/marlin/dequant.h` (`lop3`, `prmt`).
- **License**: BSD-3 / Apache-2.0.
- **Min version**: `lop3`/`prmt` PTX available since sm_50/sm_70; works on sm_90a.
- **CUDA 13.0**: yes.
- **Our fit**: W4A16 NVFP4 MoE dequant-in-mainloop; interleaved layouts avoid conversion instructions.
- **Claimed**: none numeric; Marlin-style path is the public baseline.

### 5. PDL early trigger placement
- **Source**: CUTLASS `include/cutlass/arch/grid_dependency_control.h` (`launch_dependent_grids`, `wait_on_dependent_grids`); FA3 `hopper/flash_fwd_kernel_sm90.h` (`cutlass::arch::wait_on_dependent_grids()` and `launch_dependent_grids()` at last tile); TRT-LLM PR #7977.
- **License**: BSD-3 / Apache-2.0.
- **Min version**: `griddepcontrol.*` requires sm_90, CUDA 12.0; CUTLASS gates on `__CUDACC_VER_MAJOR__ >= 12` and `__CUDA_ARCH__ >= 900`.
- **CUDA 13.0**: yes.
- **Our fit**: decode layer chain of ~9–10 kernels; overlap dependent kernel prefetch.
- **Claimed**: TRT-LLM PR #7977 reports **+2.19% (PDL) / +2.90% (PDL new)** throughput.

### 6. `cp.async.bulk` prefetch to L2 + cache hints
- **Source**: TRT-LLM `cpp/kernels/xqa/tma.h` (`cp.async.bulk.prefetch.L2.global`); CUTLASS `cpasync.prefetch_descriptor`.
- **License**: Apache-2.0 / BSD-3.
- **Min version**: `cp.async.bulk.prefetch` sm_90, PTX ISA 8.0 (CUDA 12.0); CUDA 13 adds `.level::eviction_priority` (not needed).
- **CUDA 13.0**: yes.
- **Our fit**: MoE/attention feeds; descriptor and L2 prefetch.
- **Claimed**: none explicit.

### 7. TMA descriptor prefetch
- **Source**: CUTLASS CuTe DSL `cute.nvgpu.cpasync.prefetch_descriptor` (docs/examples: `examples/python/CuTeDSL/cute/blackwell/...`).
- **License**: BSD-3.
- **Min version**: sm_90, CUDA 12.0.
- **CUDA 13.0**: yes.
- **Our fit**: all TMA-fed kernels; one warp issues prefetch before main loop.
- **Claimed**: none explicit.

### 8. `mbarrier` try-wait variants
- **Source**: DeepEP `deep_ep/include/deep_ep/common/ptx.cuh` (`mbarrier.try_wait.parity.shared::cta.b64 ... 0x989680` suspend hint); CCCL `cuda::ptx::mbarrier_try_wait_parity` docs.
- **License**: MIT.
- **Min version**: PTX ISA 78, sm_90 (CUDA 12.0); suspend-time hint included in base variant.
- **CUDA 13.0**: yes.
- **Our fit**: TMA ring producers/consumers in MoE/attention/GEMM.
- **Claimed**: none explicit.

### 9. `elect.sync`
- **Source**: DeepEP `deep_ep/include/deep_ep/common/ptx.cuh` (`elect.sync`).
- **License**: MIT.
- **Min version**: sm_90 (CUDA 12.0).
- **CUDA 13.0**: yes.
- **Our fit**: single-thread barrier init / TMA issue / producer election.
- **Claimed**: none explicit.

### 10. Cheaper fence placement
- **Source**: CUTLASS `include/cutlass/arch/barrier.h` (`fence_barrier_init`, `fence_view_async_shared`, `fence.proxy.async.shared::cta`).
- **License**: BSD-3.
- **Min version**: sm_90, CUDA 12.0.
- **CUDA 13.0**: yes (CUDA 13 adds `.acquire/.release` with `.alias` for `fence.proxy`, optional).
- **Our fit**: decode layer and epilogues; batch barrier inits then one fence.
- **Claimed**: none explicit (correctness/perf hygiene).

### 11. Softmax tricks on sm_90
- **Source**: FA3 `hopper/softmax.h` (online softmax, `exp2f(... * softmax_scale_log2)`, rescale of O and row_sum); FA3 `hopper/flash_fwd_kernel_sm90.h` (`softmax_scale_log2`, FP8 descale fold); FA4 paper (arXiv 2603.05451) exp2 emulation on FMA; FlashDecoding++ (MLSys 2024).
- **License**: BSD-3 (FA3 code); paper for FA4 emulation.
- **Min version**: no new PTX; standard `exp2f`/`__expf`.
- **CUDA 13.0**: yes.
- **Our fit**: FP8-KV decode attention (softmax-bound).
- **Claimed**: FA4 paper: exp2 emulation “alleviating a key bottleneck”; FlashDecoding++ claims **1.14×** decode with asynchronized softmax (verify license before reuse).

### 12. Split-KV combine without a separate kernel
- **Source**: FlashMLA `csrc/smxx/decode/combine/combine.cu` (PDL, log-sum-exp rescale, sink bias); SGLang PR #36557 in-kernel split-K fixup (self-resetting counter, no zero-fill).
- **License**: MIT / Apache-2.0.
- **Min version**: sm_90 for PDL; otherwise standard.
- **CUDA 13.0**: yes.
- **Our fit**: long-context decode attention; avoids extra combine launch.
- **Claimed**: none explicit; SGLang PR removes ~2 µs/launch.

### 13. Store-to-peer (DSMEM)
- **Source**: CUTLASS example `examples/93_blackwell_low_latency_gqa/common.cuh` (`st.async.shared::cluster.mbarrier::complete_tx::bytes`); ThunderKittens DSMEM support.
- **License**: BSD-3 / Apache-2.0 (TK).
- **Min version**: sm_90a cluster, CUDA 12.0.
- **CUDA 13.0**: yes (CUDA 13 adds multicast cluster variants).
- **Our fit**: not currently on our single-GPU hot paths; candidate only if we move to cross-CTA combine.
- **Claimed**: none explicit.

## Reuse guardrails
- All cited repos are MIT / Apache-2.0 / BSD-3; no unlicensed code. MadanChaollaPark / theluckystrike / bikrammajhi remain ideas-only (no root LICENSE).
- Reused code must pass two independent reviews, sync rules (`fence.proxy.async`, PDL, cooperative launch for in-grid waits), soak, nearby shapes, and prepare budget (per `dev/kb/README.md` public-code policy).
- Do not reuse vjeux `_diag` / probe / gaming-shaped kernels.
- Judge-specific risks: setmaxnreg elision, cold-L2 replay, graph capture; verify on H200 before scoring.

## Sources (this research)
CUTLASS docs 4.7.0 (BSD-3), TRT-LLM (Apache-2.0), DeepEP (MIT), FlashMLA (MIT), FlashAttention-3/FA4 (BSD-3), SGLang (Apache-2.0), CCCL/PTX ISA docs, arXiv 2603.05451, MLSys 2024 FlashDecoding++, prior team dossiers `dev/research/DEEPINFER_kernels_beam_2026-10-27.md` and `dev/research/WEB_SWEEP_2026-10-28.md`.