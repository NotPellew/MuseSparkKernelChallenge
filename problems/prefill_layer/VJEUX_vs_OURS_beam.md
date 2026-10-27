# VJEUX (`muse_prefill_layer.py`, v116s, job c0a1e9ad649345c5, 1.798x) vs ours (`cand_r10_f5.py`, 1.4986x) — static comparison

**Read-only source:** `/home/yannic/okc_ext/okc-2026/muse_prefill_layer.py` (git `3fa2f6b`). **Ours:** `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f5.py`. No code copied.

## 1. TL;DR

- vjeux is a full decoder-layer pipeline: **cuBLAS dense GEMMs** (qkv/o/pooler/unpooler/router), **FA3 FP8 attention**, fused Triton kernels for norms/RoPE/cache store/routing/combine, and a **Hopper grouped expert GEMM** with **NVFP4 weights dequantized in registers** as the wgmma A operand (BF16 activations from smem, fused SiLU*up epilogue).
- Ours (`cand_r10_f5`) also uses cuBLAS + FA3 + fused Triton, but MoE is **dequant scratch (BF16) + quack grouped GEMM** for hot experts and fused K1/K2 (mma.sync, in-register e2m1) for cold experts. vjeux instead keeps a **single grouped WGMMA kernel** with in-register NVFP4 dequant for all experts.
- vjeux's ~0.30x edge is estimated to come mainly from (a) the **unified grouped WGMMA MoE** avoiding the dequant scratch + gather/copy overhead, (b) a **persistent work queue** with PDL overlap, and (c) custom attention variants selectable by prepare-time tuning.
- Risk items: atomic counters in the persistent MoE queue, `fence.proxy.async` placement around bulk loads, in-grid waits, and DIAG flags.

## 2. Kernels per call

- **vjeux:** roughly 10-14 kernels per `kernel_fn`:
  - `qk_prep_kernel` or CUDA `qk_prep` (norm/RoPE/FP8 store)
  - attention: FA3 (`flash_attn_with_kvcache`) by default, or custom `attn_fwd_kernel`/`attn_fwd_sk_kernel` + `attn_prep_kernel`/`attn_prep2_kernel` + `attn_combine_kernel` when `_attn_variant` selects a custom variant (prepare-tuned)
  - `_norm_gate_kernel` (Triton)
  - cuBLAS GEMMs: qkv, o, pooler, unpooler, router (5)
  - boundary kernels (CUDA `boundary_kernel`/`boundary2_kernel` or Triton)
  - routing: `moe_route_kernel` (Triton/CUDA)
  - MoE: `moe_gather_kernel`/`moe_plan_kernel` + `moe_gemm_kernel` / `moe_gemm_persistent` / `moe_fused_persistent` (mode-dependent)
  - `moe_combine_kernel` (unless CIT fuses combine into the tail)
- **Ours:** ~18 kernels (per KB) including dequant scratch, quack GEMMs, Marlin fallback, etc. vjeux's count is lower due to fusing gather+plan and combine-in-tail.

## 3. Load path

- **vjeux:** 
  - Attention custom path: `cp.async.bulk` (TMA) into 4-stage ring (`ASTAGES=4`), `cp.async.bulk.prefetch.L2` for weights, `fence.proxy.async.shared::cta`.
  - MoE: `cp.async.cg.shared.global` (16-byte) in the per-tile kernel; `cp.async.bulk` in persistent/fused kernels; L2 prefetch of weight blocks.
  - Boundary: direct loads.
- **Ours:** Triton loads + cp.async in fused K1/K2; quack uses its own TMA/cp.async gather; dequant scratch is a separate pass.

## 4. MMA

- **vjeux:** WGMMA `m64nNk16`/`m64nNk32` FP32 accumulators with BF16/FP8 operands:
  - Attention: FP8 wgmma (`wgmma_fp8_ss_n128`, etc.) with P in E4M3.
  - MoE: `wgmma_rs<N>` (RS mode: A in registers, B in shared mem) with N = 32/64/96/128/160/192/224/256. Weights are dequantized to BF16 in registers (A fragment) and activations are BF16 from smem (B descriptor). Fused SiLU*up epilogue.
  - Also `mma.sync` m16n8k16 for fine-width MoE tiles (MOE_MMA32, etc.) when beneficial.
- **Ours:** quack uses CuTe-DSL grouped GEMM (WGMMA internally); fused K1/K2 use `mma.sync` m16n8k16 with in-register e2m1 decode. Our MoE tensor-core path is less unified.

## 5. Warp roles

- **vjeux MoE:** producer warpgroup (40 regs via `setmaxnreg.dec`) issues `cp.async.bulk` into smem; 2 consumer warpgroups (232 regs via `setmaxnreg.inc`) run wgmma. PDL (`pdl_enter`) overlaps successor launches. `MOE_CONS_FIRST` controls ordering.
- **Attention:** 1 producer warp + 2 consumer warpgroups (128 threads each) for `attn_fwd_kernel`.
- **Ours:** fused K1/K2 use warp-specialized producer/consumer too (per KB), but hot path delegates to quack (its own warp roles).

## 6. Split-K / split-KV and merge

- **vjeux attention:** custom split-K via `attn_fwd_sk_kernel` + `attn_combine_sk_kernel`/`attn_combine2_kernel` for sliding; FA3 handles full attention. No split-K in MoE GEMM; instead a **persistent work queue** (`atomicAdd(counter,1)` items) over expert tiles.
- **Ours:** custom attention routes use split-KV (WV9); MoE uses quack grouped GEMM (which may use split-K internally) plus per-expert tile scheduling. Our hot path dequant + quack avoids persistent queue complexity.

## 7. Grouped MoE GEMM and NVFP4 dequant placement

- **vjeux:** single fused grouped GEMM kernel (`moe_fused_persistent`) with:
  - In-register NVFP4 (e2m1) dequant to BF16 as the wgmma A operand.
  - BF16 activations from shared memory (B descriptor).
  - Fused SiLU*up epilogue.
  - Persistent work queue over tiles; PDL overlap; `moe_plan_kernel`/`moe_gather_kernel` (or fused gather+plan) produce tile list.
  - Scale factors (`w13_gs`, `w2_gs`) applied per expert.
- **Ours:** split by expert route count:
  - Hot experts (>128 routes): dequant scratch to BF16 + quack grouped GEMM (GEMM1 fused SwiGLU, GEMM2 plain).
  - Cold experts: fused K1/K2 with in-register e2m1 decode (mma.sync).
  - Marlin fallback for T=753 no-entry.
  - This split was measured to beat Marlin but loses to a unified in-register dequant + WGMMA approach on throughput.

## 8. FA3 / cuBLAS use

- **vjeux:** cuBLAS for all dense GEMMs (qkv, o, pooler, unpooler, router). FA3 for attention by default (`_attention`); custom attention variants selectable by prepare tuning. Our code also uses cuBLAS + FA3.
- **Difference:** vjeux's prepare step (`_tune_attn`) can switch to custom attention variants; ours uses `_choice` tables + WV9/SL/h128 routes.

## 9. PDL and graph structure

- **vjeux:** `OKC_PDL=1` in this build for MoE; PDL enter/wait/trigger macros. Kernels launch with `launch_pdl=True` when `TRITON_PDL`. PDL overlaps gather/plan with GEMM. Graph capture: `kernel_fn` allocates temporaries per call; no host syncs.
- **Ours:** TRITON_PDL in some kernels; many allocations per call. Both graph-safe.

## 10. Prepare-time tuning and nearby-shape robustness

- **vjeux:** `prepare(weights)` builds state; `_tune_attn` graph-replays attention variants and picks best per class (slide/full_long/full_batch/full_short). `_tune_lt` for cuBLASLt. MoE config constants (`MOE_MODE_SMALL/LARGE`, `MOE_ORDER_*`) are frozen. No runtime timing in `kernel_fn`.
- **Ours:** extensive prepare-time tuning and frozen tables; f5 is the active row. Our noise rule (N>=3 checks) reflects high variance.

## 11. Risk patterns to check (H200 tonight)

1. **Atomic-then-zero workspaces:** vjeux uses `atomicAdd(done,1)` counters in MoE persistent queue and `zb` work counters; `moe_fused_persistent` spins (`while atomicAdd(done+tile,0) < NT`). If a tile's producer never completes, hang. Check with racecheck and repeated runs.
2. **Missing `fence.proxy.async`:** MoE uses `fence.proxy.async.global` around bulk loads (lines 2298, 2370). Verify every cp.async.bulk → wgmma handoff has `fence.proxy.async.shared::cta` (attention path does at 5290, 5669). Search compiled SASS.
3. **In-grid waits without cooperative launch:** `moe_fused_persistent` and `moe_gemm_persistent` spin on global counters; grid must be resident. `__launch_bounds__` and persistent mode assume full occupancy. Check for deadlocks on small T.
4. **DIAG flags:** many `MOE_*` macros (MOE_SYNCWARP_RELEASE=0, MOE_FINE_MASK=6, etc.) and `ATTN_*` flags. Ensure timing-only/experimental flags (e.g. MOE_TRI=0, MOE_MMA32=0) stay at their committed values; changing them can produce wrong results or C7512 serialization.

## 12. Where vjeux's lead likely comes from (estimates)

- **MoE grouped GEMM:** estimated +20–30% from unified in-register NVFP4 dequant + WGMMA (no dequant scratch, no gather/copy, no Marlin split). This is the biggest single chunk.
- **Attention:** estimated +5–10% from custom attention variants selected by prepare tuning vs FA3 default.
- **Boundary/norm fusion:** estimated +3–5% from fused boundary kernels and reduced kernel count.
- **PDL overlap:** estimated +2–4% from gather/plan/GEMM overlap.

## 13. Measurements tonight's H200 run should take

Trace these kernel names:
- `moe_fused_persistent`, `moe_gemm_persistent`, `moe_gemm_kernel`, `moe_gather_kernel`, `moe_plan_kernel`, `moe_route_kernel`, `moe_combine_kernel`
- `attn_fwd_kernel`, `attn_fwd_sk_kernel`, `attn_prep_kernel`, `attn_prep2_kernel`, `kv_gather_kernel`, `attn_combine_kernel`, `attn_combine_sk_kernel`, `attn_combine2_kernel`
- `qk_prep_kernel` / CUDA `qk_prep`
- `boundary_kernel`, `boundary2_kernel`
- cuBLAS GEMM kernels (names from cuBLAS)
ncu metrics: tensor-core utilization, DRAM throughput, L2 hit rate, global memory atomics count, spin-wait time, `fence.proxy.async` count, occupancy.

## 14. Extras that could stack on a rebase (ours)

From our KB measured wins:
- KPS2 MoE dispatch (201 regs, 0 spills, 169 KB smem) — already in f5.
- Hot-expert dequant as persistent kernel (135→108 us at T=753).
- Pre-gathered A for quack GEMM1 (175→152 us incl. copy).
- Quack GEMM2 tile tuning (94.7→74.2 us).
- Cold K1/K2 on second stream.
- Boundary epilogue fusion (P2) + t1-full QKV split-K (P5) are open.
- P4 NCU probe of 16K grouped GEMM throughput.