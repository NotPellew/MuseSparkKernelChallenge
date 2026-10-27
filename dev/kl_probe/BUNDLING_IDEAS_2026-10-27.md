# Bundling / read-once ideas for MoE W4A16 (2026-10-27, KernelLab)

Context: each selected expert's weights are already read from HBM exactly once per call.
K1 (gate/up) and K2 (down) read *different* matrices, so packing them together saves no bytes.
Every weight byte must arrive at least once; gains come from fewer bytes, fewer round trips, or more reuse.

## 1. Keep intermediates on chip (fuse K1 -> K2)
- Today K1 writes its output to HBM and K2 reads it back.
- Fusing K1 and K2 so each CTA keeps its slice in SMEM or L2 saves that round trip plus one graph node (~1 us).
- Weights don't shrink, but at bs1 (fixed-cost dominated) this is a real gain.
- To check: does K1's output already stay resident in L2 between K1 and K2?

## 2. Fewer bits per weight, losslessly
- Same idea as the 12-bit compressed weights in bf16_proj.
- For 4-bit codes: a lossless entropy code (shorter codes for common values) might reach ~3-3.5 bits/weight
  if the code distribution is skewed -> up to ~10-20% fewer bytes.
- Cost: unpacking gets much more expensive (variable-length decode on the critical path).
- Must be bit-exact; repack in prepare() only.
- To check: histogram of the 4-bit code values across all experts (entropy in bits/weight).
- STATUS (checked 2026-10-27): NOT tried for MoE. Lossless compression was only done for BF16 weights
  (dev/compress/czk.cu, 12 bits/weight, exact per okc lab cz_check4 on qkv_gate/o/pooler/unpooler).
  MoE code only uses lossless *permutations* of the same NVFP4 bytes (e.g. r18 L13 nibble layout, 9-op dequant).
  No code-value histogram or entropy coding of the 4-bit codes exists yet -> still open.

## 3. Reuse each weight for more tokens
- Each weight byte read can serve every token in the batch for free (why speculative verify is cheap per token).
- Within one call this is already done.
- STATUS (checked 2026-10-27, cand_r19_fc.py): ALREADY DONE and tuned.
  - Routing groups tokens per expert; each expert's weights are read once for all its tokens.
  - r18 adaptive tiles: experts with <=8 tokens use 8-token tiles, >8 tokens use 16-token tiles
    (one read + one dequant per 16 tokens).
  - Buckets 256/512/1024: separate "dequant-once" K1 that reuses each unpacked weight for all tokens.
  - Combine sums each token's distinct local experts (no repeated work).
  - Limit: reuse is capped by how many tokens the router sends to the same expert. At bs1 ~1 token/expert,
    so nothing to share. Cross-call/cross-layer reuse is not allowed (each call must stand alone).
  - At bs256 the kernel turns compute-bound (probe: 222 us full vs 140 us loads-only), so more reuse there
    needs faster MMA/compute, not fewer bytes.

## What does NOT work
- Merging two layers' matrices into one: only valid with no nonlinearity in between; gate/up -> act -> down always has one.
- Shared low-rank structure across experts: lossy, not allowed.

## Where each idea pays off (checked against https://openkernelchallenge.dev/llms.txt rules, 2026-10-27)

Key rules:
- Kernel boards carry NO prizes; all $100K is on the serving board (Nov 5-19).
- Top 50 on the overall kernel board (at kernel close, Nov 5 08:59 CET) get serving-queue PRIORITY.
  Serving = 1 scored run/day, whole 8xH200 node, up to 90 min -> priority matters. We are #162.
- Final kernel positions = medians of several reruns, incl. held-out data; reruns on nearby shapes too
  (much slower on nearby shapes -> closer look).
- Lossless compression explicitly allowed ("NVFP4 stays NVFP4 ... or smaller, losslessly").
- Serving patch: only python/sglang source files + JSON configs; sgl-kernel binaries NOT rebuilt
  -> kernels must ship as load_inline / Triton (like now). TTFT must stay <= 2x stock SGLang.

| Idea | Kernel board now | Serving later | Notes |
|---|---|---|---|
| Even persistent MoE schedule | Yes (bs1-8, decode_layer too) | Yes, strongest | Configs were tuned on synthetic routings; routing-independent balance protects held-out reruns and real traffic |
| TMA producer pipeline (bs>=16) | Small | Big (real concurrency + spec-verify blocks) | Only build if one H200 TMA stream probe beats 3.6 TB/s |
| Fuse K1->K2 / L2 prefetch at bs1-4 | Yes | Yes (serving decode also uses CUDA graphs) | Keep general fallback for nearby shapes |
| Entropy-coded 4-bit weights | Maybe | Uncertain | Kernel problems use random synthetic weights; serving uses real Muse Spark weights -> measure real code histogram first; needs fallback |
| Weight reuse across tokens | Already done | Matters more (more tokens per expert) | Nothing new to build |
| bf16 one-kernel router / small-layer fusions | Yes (rank -> top 50) | Ports easily into the patch | |

Recommendation: next 9 days on the even MoE schedule -> moves decode_layer (drives overall rank, toward top 50)
and is the work reused in serving.
