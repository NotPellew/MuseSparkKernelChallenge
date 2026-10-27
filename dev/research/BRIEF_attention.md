# Research brief: GQA decode / 8-token verify attention over a paged FP8 cache on H200 (muse_attention_decode)

Goal: find what could take our H200 attention from **1.47× to ≥ 2.3× SGLang** (board leader 2.37×, top-3 ≥ 2.10×).

Problem: per GPU 16 query heads, 2 KV heads (GQA 8:1), head dim 64, QK-norm (q scaled by 5.473), RoPE on sliding layers, FP8 E4M3 KV cache (scale 1 in scored cases), page size 1 in scored cases (64 in tests), store the new K/V into the cache, softmax(q·Kᵀ/8)·V over the 2,048-token sliding window or the whole ~80K context (full layers), causal inside an 8-token verify block, then RMSNorm(a)·sigmoid(gate). Queries may be rounded to FP8 E4M3, nothing coarser; must attend every key (no sparsity/skipping). SGLang baseline: FusedQKNorm Triton, k/v→FP8 cast + store_cache, q→FP8, FA3 flash_attn_with_kvcache (+ prepare + combine), rms_norm_gate (9 launches). Files (read-only): problems/attention_decode/{TASK.md, reference.py, baseline.py, NOTES.md, PLAN.md, cand_c1.py (ours)}.

Per-shape (judge µs, SGLang → ours, floor at 4.8 TB/s); weights: sliding ×46, full ×16 per load:
decode B1 sliding 20.8 → 10.6 (0.1) | B1 full 31.3 → 18.8 (4.3) | B16 sliding 27.0 → 14.8 (1.6) | B16 full 200.5 → 95.6 (63.2) | B32 sliding 31.4 → 17.3 (3.3) | B32 full 383.2 → 185.4 (126.4)
verify(L=8) B1 sliding 22.8 → 19.4 (0.1) | B1 full 35.9 → 29.8 (4.3) | B16 sliding 28.9 → 24.0 (1.9) | B16 full 204.8 → 197.3 (63.4) | B32 sliding 34.0 → 29.7 (3.7) | B32 full 389.7 → 381.9 (126.8)
Ours: one fused Triton kernel (norm + RoPE + FP8 store + split-KV GQA attention + in-kernel last-CTA combine + norm-gate epilogue) on decode; verify shapes are weak (full B16/B32 at parity: 84 GFLOP and 328M exp2 at B32 — MUFU/compute-heavy), sliding shapes pay ~9 µs of kernel time for tiny work (latency chain).
Measured H200 facts (dev/h200_lab/RESULTS.md): graph per-kernel cost ~1 µs; PDL overlap; cold-L2 DRAM needs ≥264 CTAs or ≥32 KB in flight per SM for 4.2+ TB/s; instruction fetch ~2 µs at 32 KB SASS; hardware counters unavailable.

Judge image (exact): lmsysorg/sglang:dev-muse-spark-open, SGLang a55ab7d5, torch 2.14.1+cu130, triton 3.8.0, FA3 (sgl-attn f89bc230), flashinfer 0.7.0.post1, sgl_kernel 0.4.9, hpc 0.0.1.dev0+gab1a402 (HPC-Ops; exposes attention-decode functions, e.g. names starting assign_attention_dec…), tilelang 0.1.12, CUTLASS DSL 4.8.0, deep_gemm 0.2.1.post1+muse, CUDA 13.0.

Questions, in priority order:
1. **In-image, callable now:** which attention kernels in these packages support SM90 + paged FP8 E4M3 KV + GQA 8:1 + head dim 64 + multi-token (L=8 causal) queries — e.g. flashinfer's decode/prefill/XQA paths, HPC-Ops attention decode, FA3 options (num_splits, pack_gqa, scheduler metadata), tilelang examples? Read their sources; report entry points, constraints (page size 1!), and expected per-shape performance vs ours.
2. **Best public techniques:** TRT-LLM XQA (GQA decode with FP8 KV, spec-decode multi-token variants, Hopper wgmma/TMA), FlashDecoding / FlashDecoding++, FA3 FP8 internals, FA4-style ideas portable to Hopper (polynomial exp2 on FMA units to offload MUFU, conditional rescaling), mapping L=8 × 8 q-heads per KV head onto wgmma M=64, page-size-1 gather efficiency (128 B rows covering both KV heads, cp.async depth), split-KV balancing for agentic length spread, minimal-latency single-kernel designs for the tiny sliding shapes. Published numbers where available.
3. For each technique: expected gain per scored shape, reasoning against the floors, and implementation difficulty.

Output: a ranked list of concrete, implementable steps (in-image-callable items first), each with sources (URL + file + function/line) and per-shape expected gain. Say clearly what you verified by reading source vs what is inferred.
