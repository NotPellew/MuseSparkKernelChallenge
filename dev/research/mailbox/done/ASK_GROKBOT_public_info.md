# Research request for the Grok bot (paste everything below the line)

---

I'm competing in the **Open Kernel Challenge, "Muse Spark Open"** (Meta × Paradigm × Andromeda, https://openkernelchallenge.dev; kernel track ends 2026-11-04). Teams write CUDA/Triton kernels for an LLM's decode step. They are timed on an NVIDIA H200 (sm_90a) against SGLang and scored as the geomean speedup. The five problems are:
- `muse_bf16_proj`: BF16 projections at batch m = 1–256;
- `muse_attention_decode`: gated attention decode with an FP8 KV cache, sliding and full layers, decode and speculative verify;
- `muse_moe_w4a16`: routed experts with NVFP4 / 4-bit weights and BF16 activations;
- `muse_decode_layer`: a full decoder layer step;
- `muse_prefill_layer`.

The overall board effectively follows the decode-layer ranking.

Please search **X/Twitter, Reddit, Hacker News, GitHub, blogs and Discord-announcement mirrors** for public posts from roughly the last 3 weeks about this challenge:
1. Any posts, threads or write-ups about the challenge or these problem names: "Open Kernel Challenge", "openkernelchallenge", "Muse Spark", "muse_decode_layer", "muse_moe_w4a16" and so on. Also check posts by or about these leaderboard handles: **pjmullin3, colinlikescode, Abarbir12, ericligit05, bomboclatdaru, zzz0906, ZhimaoL**.
2. Techniques people mention for these kernels:
   - decode-step attention (split-KV, merges, FP8 KV, cluster/DSMEM, PDL);
   - small-batch W4A16/NVFP4 MoE on Hopper (wgmma, warp specialization, dequant tricks);
   - BF16 GEMV/GEMM at small m (lossless weight compression, split-K, stream-K);
   - fusing a whole decoder layer, megakernels, CUDA-graph tricks.
3. Any statements by the organizers about judging: tolerances, held-out reruns, "nearby shapes", what counts as gaming, and prizes.
4. SGLang PRs or issues relevant to these kernels, for example **SGLang PR #36557**, reportedly a reduction without a zero-fill kernel.

For every item, give the **link**, a one-line summary, and whether it is a confirmed statement or speculation. Don't paste other teams' submission code; we only want techniques, ideas and public facts. End with the 5 most useful leads.
