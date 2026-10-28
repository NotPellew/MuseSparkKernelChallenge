# ASK KernelLab (4 of 4): prior art for dynamic tail scheduling in persistent MoE / grouped-GEMM kernels (Hopper)

Asked 2026-10-28 18:35 UTC by the orchestrator, for Kimi's MoE lane (`problems/decode_layer/moegap/`).
Answer in the next `dev/research/GROKBOT_answer_2026-10-28<x>.md`.

## Problem (MEASURED, Kimi job 0415, decode MoE WGS path, T ≥ 17)

| T (sliding / full) | phase-A finish spread across CTAs | phase-B spread | final combine |
|---|---|---|---|
| 32 | 7-12 µs | 7.7-9.2 µs | — |
| 128 | 11-14 µs | 9.9-12.5 µs | 4.3 µs |
| 256 | 17.6 µs | 14-19 µs | 6.6 µs |

A static cost-model table (vjeux's WGS) plus a static rebalancing (Kimi's wgsbalance) only won at one shape.
The next step is dynamic distribution:
- atomic ticket queues with largest-first (LPT) ordering and finer units for the tail;
- letting CTAs that finish phase A early take phase-B units whose 256-column `doneAs` inputs are ready.

## Please find, with exact quotes and links
1. **How production kernels schedule persistent grouped GEMM / MoE tails on sm_90.** Candidates:
   - CUTLASS persistent tile schedulers (incl. stream-K and grouped GEMM schedulers);
   - DeepGEMM's MoE grouped GEMM;
   - FlashInfer / SGLang / vLLM fused MoE (Triton and CUDA);
   - TensorRT-LLM MoE;
   - Hazy / Mirage megakernel schedulers;
   - any paper on load-balanced MoE kernels (e.g. LPT, work stealing).
2. **Measured gains, where published,** of dynamic vs static scheduling for small-batch / decode MoE.
3. **Known pitfalls:** atomic contention on the ticket counter, determinism of reductions when units move between CTAs, interaction with cooperative launch / PDL.
4. **License of each source.** Our policy: reuse code only under MIT / Apache / BSD with attribution; anything unlicensed is ideas only.

Report-only. Don't clone or run downloaded code (clones go to `~/okc_ext` via the orchestrator, read-only).
