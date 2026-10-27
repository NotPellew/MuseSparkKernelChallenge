# prefill_layer round 6 (prefill agent, 2026-10-24 16:25-23:00 UTC)

Folder: `h200/candidates/prefill_layer/round6/` (pinned copies; sources in `problems/prefill_layer/`, generator
`problems/prefill_layer/r6/mk_r6.py`). Base: `cand_r4_f4.py` (scored 15f2918c2d424fad, 1.284x).

## What changed
The muse_moe_w4a16 track's fused NVFP4 kernels (cand_r14_fm.py: K1 route-in-CTA + W13 GEMM on mma.sync with in-register
e2m1 decode + SwiGLU, K2 W2 GEMM -> FP32 per route, K3 post-expert-norm weighted sum; CUDA source verbatim, + one K2
instantiation with 32-token adaptive tiles) are built in prefill's prepare (load_inline, ~43 s on the judge) on a
lossless repack of the same NVFP4 bytes. New MoE choices:
- `("fu", cfg)`: every local route through K1/K2/K3 (cfg = one of the MoE track's per-bs configs, or "auto" by T).
- `("hf", thr, q1, q2, cfg[, fu_max_t[, ov]])`: experts with > thr routes this call -> dequant + quack (as round 4's
  "hy"); the cold experts -> K1/K2 instead of SGLang Marlin; one weighted sum. T <= fu_max_t -> all fused ("auto").
  ov > 0: the cold K1/K2 run on a second stream with ov SMs' worth of CTAs beside the hot path.

## Results (filled in as checks return)
- R6-1 662f60206fcf4003 (cand_r6_lab.py, timed hf128 b1024 at 753/3012): **1.296x [1.276, 1.316]**; t1 1.114/1.104 (was
  1.02). LAB: MoE alone T=753 hf128 509-516 us vs Marlin 699; T=3012 hf128 1202-1222 vs hy128 1372; T=300 fu auto 257 vs
  Marlin 339 vs hf 422. In-layer (skew 0.2): 1x753 hf128 936 vs Marlin 1056; 4x753 hf128 2299 vs hy128 2437.
- **R6-2 91172fa75fba410b (cand_r6_f1.py = 05_cand_r6_f1.py, frozen): 1.351x [1.331, 1.372], 5/5 -> submit candidate.**
  t1 1.200/1.109, t4 1.423/1.260, ft 1.593/1.587/1.468/1.372. Table: 753 hf128 cold b256 (all-fused below 513 tokens),
  3012 hf128 cold b1024, 16384 qk (unchanged).
- R6-3 03f0b3e2f1bc4c0d (cand_r6_lab2.py, timed f1 + ov66): 1.302x [1.241, 1.326]. LAB: ov132 (cold K1/K2 on a second
  stream, full grid) -3% MoE alone / -1.5..-2.7% in-layer at 753, neutral at 3012; ov66/ov44 lose; 64-token tiles (NT8=8,
  255 regs + spills) lose; thr 96/192 ~ 128.
- **R6-4 9f1d82a361104f4a (cand_r6_f2.py = 06_cand_r6_f2.py, frozen): 1.318x [1.298, 1.338], 5/5 -> recommended submit
  candidate.** = f1 + ov132 at 753 + "hf" at 16384 with graph-safe compaction of the cold routes' tokens (<= 4096 rows) +
  occupancy precompute. 16K MoE kernels -306..-642 us vs R6-2 (dequant 754 -> 395, quack G1 -400); ft 1.613/1.653/1.485/
  1.378. t1/t4 vary +-5% between runs from the judge's per-run router draw alone (identical 3012 path: t4 1.423 vs 1.349).

## H200 test suggestions
- Paired f1 vs f2 at fixed routing (same router seed) on shapes 0, 2, 5: settles the ov132 question (LAB says -2%).
- 05_cand_r6_f1.py vs cand_r4_f4.py on shapes 0 (t1 sliding) and 2 (t4 sliding), paired; nsys the MoE section: the cold
  K1 at T=753 was 240 us in R6-1's profile (judge routing has ~400 cold routes, ~0.55 us/route on mma.sync).
- ncu on moe_gemm<8,1,2,4,1,true,1,false,true> at T=753 cold routing: issue-bound vs memory? (MoE track: bs256 compute-bound.)
- Overlap (ov) of the cold K1/K2 with the hot dequant: check with nsys whether the CTAs actually interleave.
