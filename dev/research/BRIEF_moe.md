# Research brief: NVFP4 W4A16 MoE on H200 (muse_moe_w4a16)

Goal: find what could take our H200 MoE from **1.589× to ≥ 2.3× SGLang** (board leader 2.33×, top-3 ≥ 2.18×).

Problem: top-8 of 256 experts, this GPU holds 32 local experts (EP8), hidden H = 4096, SwiGLU (w13 = gate|up rows [2I, H], w2 [H, I]), NVFP4 weights (E2M1 values, E4M3 block scale per 16 elements, FP32 global scale per expert), BF16 activations, per-expert-output RMSNorm(y·(1+w)) then routing-weighted sum. Skewed (realistic) routing; each routing makes this GPU the busiest. Rules: weights stay NVFP4 (repack/lossless compression in prepare is fine, dequant inside kernels is fine), activations stay BF16 where SGLang keeps BF16, CUDA-graph capturable, no caching of input-derived data. Files (read-only): problems/moe_w4a16/{TASK.md, reference.py, baseline.py (SGLang Marlin path), nvfp4.py, NOTES.md, cand_tune3_frozen.py (ours)}.

Our current per-shape (judge µs, SGLang → ours, floor at 4.8 TB/s):
bs1 77.5 → 36.9 (floor 11.4) | bs16 191.6 → 133.0 (52.5) | bs32 204.8 → 167.8 (70.8) | bs8 142.5 → 88.8 (37.3) | bs128 460.0 → 279.4 (101.3) | bs256 620.0 → 375.5 (108.9).
Ours = 3 kernels: K1 route-in-CTA + W13 GEMM (mma.sync m16n8k16, weights as A, tokens as B) + fused SwiGLU; K2 W2 GEMM → FP32 (PDL); K3 per-token norm + weighted combine. Effective weight bandwidth only 1.2–2.3 TB/s; max occupancy wins → latency/bytes-in-flight bound, not ALU.
Measured H200 facts (dev/h200_lab/RESULTS.md): cold-L2 DRAM read needs ≥264 CTAs or ≥32 KB in flight per SM to reach 4.2+ TB/s; 132 CTAs × 16 KB in flight gives only 2–2.8 TB/s; graph per-kernel cost ~1 µs; PDL lets partial-grid kernels overlap; cold instruction fetch costs ~2 µs at 32 KB SASS, ~31 µs at 128 KB.

Judge image (exact): lmsysorg/sglang:dev-muse-spark-open, SGLang a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f, torch 2.14.1+cu130, triton 3.8.0, flashinfer 0.7.0.post1 (has mm_bf16_fp4, prepare_bf16_fp4_weights, bmm_bf16, tinygemm_bf16, mm_fp8 …), deep_gemm 0.2.1.post1+muse.cbe1727 (has bf16_mega_moe, bf16_m_grouped_gemm_nt_masked, cublaslt_nvfp4_gemm_nt, several fp4_* ops), sgl_kernel 0.4.9, hpc 0.0.1.dev0+gab1a402 (HPC-Ops), tilelang 0.1.12, CUTLASS DSL 4.8.0, CUDA 13.0.

Questions, in priority order:
1. **In-image, callable now:** which of these packages implement an NVFP4 (or FP4/INT4) weight × BF16 activation grouped GEMM or fused MoE that runs on **SM90**? Find their public sources (GitHub/PyPI at those versions or the closest), read them, and report: entry point + signature, supported archs, required weight layout/repack, whether it fuses SwiGLU / the combine, and an estimate of how it would do at bs 1–256 with 32 local experts and skewed routing vs Marlin and vs our numbers. (E.g. is flashinfer's mm_bf16_fp4 Hopper-capable? What is deep_gemm's bf16_mega_moe / the muse fork's fp4 ops?)
2. **Best public techniques** for weight-only 4-bit MoE decode/verify on Hopper: Marlin/Machete (vLLM), TRT-LLM fused MoE mixed-input CUTLASS (W4A16 / FP4 groupwise), wgmma with register-A dequant, LUT/prmt E2M1→BF16 conversion costs, TMA + multicast of activations, expert-skew load balancing / persistent schedulers, split-K across CTAs for hot experts, fusing W2 with the combine, single-kernel MoE. Published numbers where available.
3. For each technique: expected gain per scored shape, with reasoning against the floors above, and implementation difficulty.

Output: a ranked list of concrete, implementable steps (in-image-callable items first), each with sources (URL + file + function/line) and per-shape expected gain. Say clearly what you verified by reading source vs what is inferred.
