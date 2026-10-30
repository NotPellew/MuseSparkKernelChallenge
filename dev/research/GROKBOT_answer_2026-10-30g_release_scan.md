# GROKBOT answer 2026-10-30g: release scan for new kernel leads

Asked (pt231u): "See if anyone released anything that gives us a lead on what to work on next for the kernel optimizations. If you find anything, kick it off with T3. Otherwise, wait for me to be back home."

**Verdict: no concrete, legal, measurable lead. T3 was NOT contacted.**
(The PC was also offline during the scan, so t3_queue / t3 thread send were unreachable anyway. This file was written on the Grok box at /workspace/out/ and needs copying into dev/research/.)

Window scanned: about Oct 14 to Oct 30, 2026. Our rows: bf16 hybrid 1.5011, decode np2b 2.0813 (#86), attention hard3 2.5645, MoE hard5 2.3197 (#93), prefill hard2b 1.8086 (#29).

## What I scanned
- **Competitor code:**
  - ruwwww/open-kernel-challenge (created Oct 29; it has no LICENSE, so ideas only, no code).
  - vjeux/okc-2026 HEAD f35a41e ("v2: dead-code removal").
  - bigboateng operatorstack, Aravind-11, theluckystrike (empty until after Nov 4), and the thethings.ai bf16 guide.
- **Contest site, llms.txt and rules:** the bf16 leader is naklecha at 1.65x, and the top 10 sit at 1.59 to 1.65.
- **X:** I searched for OKC and problem-name posts since Oct 20, about 25 posts. There are only rank brags and no technical writeups. cheese_cakee_9 promises a blog post later. A new #muse-open-kernel-challenge channel opened in the SGLang Slack (justinwangx, Oct 29), which I can't read.
- **Upstream commits and releases:**
  - FlashInfer: v0.7.3rc1 and main.
  - DeepGEMM.
  - FlashAttention: fa4 beta36 and beta37, plus the CuTe SM90 commits.
  - CUTLASS 4.8.1.
  - TileLang main.
  - ThunderKittens: nothing new.
  - vllm humming: v0.1.18.
  - Triton 3.9.0.
  - Mirage.
  - SGLang v0.5.22.
  - vLLM v0.32.0.
  - TRT-LLM 1.4.0rc2.
  - Liger 0.8.5.

## Candidates and verdicts
| # | Candidate | Source | Verdict | Why |
|---|---|---|---|---|
| 1 | NyoomFloat12, a lossless 12-bit BF16 format with decode fused into the GEMV (Dao/Fu/Together, NeurIPS'26, released Oct 29) | https://x.com/__sylvie_l__/status/2115615368513527888 , https://x.com/realDanFu/status/2115853247013683308 | **already have** | It's legal under the rules ("compress them losslessly"). But vjeux's bf16_proj and decode_layer, which our files are based on, already use the same scheme: a low byte (exp bit0 + 7 mantissa) plus a 4-bit code (sign + 3-bit exponent window, EXPONENT_WINDOW=8) is 12 bits per weight, with an escape table and decode8 SWAR into registers (`muse_bf16_proj.py` L12-24 and L183; `bfp_COMPRESS={qkv_gate,o,pooler,unpooler}` in decode). That's the same information content and ratio as NF12, which drops 4 exponent bits. lurker670291 replied to Dan Fu that they did this "a few days back for open kernel challenge". |
| 2 | ruwwww attention = vjeux v2, byte-identical, scored 2.6032 | https://github.com/ruwwww/open-kernel-challenge | **already have (noise)** | That's +1.5 % vs our hard3 2.5645, and its own CI is [2.564, 2.657], which includes our score. vjeux's identical resubmits varied from −1.1 % to +0.4 %. The f35a41e diff vs 5f9f7c7 bakes the switches into constexpr ("the taken path is the only path"); it's a refactor, not a new algorithm. The only open question is whether our hardening costs about 1 %. Checking that needs an H200 A/B, and sm_90a-only code can't run on the 5070 Ti. That's Yannic's call. |
| 3 | ruwwww MoE = vjeux v2, 2.3370 | same | **already have (noise)** | +0.7 % vs hard5, inside the noise band. |
| 4 | ruwwww prefill LT_PIN (14 pinned cuBLASLt descriptors, BND_RECOMPUTE off) | same | **not a lead** | It scored 1.7950 (check 1.8180) vs our 1.8086. At best it removes tuner variance, with no gain shown. |
| 5 | ruwwww decode PIN_PICK | same | **not a lead** | 2.0751, below our 2.0813. |
| 6 | ruwwww bf16 (pinned cuBLASLt + WGMMA clusters) | same | **not a lead** | 1.5056, about the same as our 1.5011. |
| 7 | FlashInfer QSA, FP8/BF16 caches for SM80-SM90 (#7794) | https://github.com/flashinfer-ai/flashinfer/pull/7794 | **illegal** | It's sparse paged attention (`qsa_sparse_paged_attention`). |
| 8 | FlashInfer cake_fmha one-stage FP8 paged context (#7954) | https://github.com/flashinfer-ai/flashinfer/pull/7954 | **not applicable** | B200/GB300 only, FP8 Q/K/V with FP8 output, prefill. The general idea of skipping an empty second q-stage at small q is already covered by our per-L plans. |
| 9 | FlashInfer cake_vsa_sm90 Sage-FP8 | flashinfer v0.7.3rc1 | **illegal** | Sparse / low-precision attention. |
| 10 | FlashInfer cake_mega_moe SM90 BF16 EP, moe_finalize_allreduce (#7905) | flashinfer v0.7.3rc1 | **not applicable** | Multi-GPU EP and all-reduce serving paths. |
| 11 | Mirage static megakernel compiler + MoE example (#786, Oct 22) | https://github.com/mirage-project/mirage/pull/786 | **not applicable** | It's checked on CPU only, the MoE example is TP8 Kimi, and megakernel for decode was already refuted for us. |
| 12 | humming MoE eviction threshold (#153) and heuristics (#155) | https://github.com/vllm-project/humming/pull/153 | **not applicable** | SM120/121 only; the Humming port is closed. |
| 13 | FA CuTe SM90 TMA K/V bounding by seqlen_k (767386d8, 10b74d98) | https://github.com/Dao-AILab/flash-attention/commit/767386d8 | **not applicable** | A correctness fix for varlen. We don't use FA's kernels. |
| 14 | TileLang TMA cache-hint fix (8ab967ff), WS producer restriction | tile-ai/tilelang | **not applicable** | Compiler fixes. We don't use TileLang. |
| 15 | DeepGEMM mega_mhc graph-barrier fix, FP8 epilogues, sparse MQA | deepseek-ai/DeepGEMM | **not applicable / illegal** | SM100, FP8, sparse. |
| 16 | vLLM size-gated PDL silu_and_mul_nvfp4_quant | vllm 8b10bda5 | **illegal** | FP4 activations. PDL in MoE is closed anyway. |
| 17 | Triton 3.9.0 | triton-lang/triton | **not applicable** | The judge runs triton 3.8.0. |

## Recommendation
Nothing new to start. Wait for Yannic, per pt231u. The only thing worth a decision is optional: a single H200 A/B of plain vjeux v2 attention vs hard3, to measure whether our hardening costs about 1 %. That needs Yannic's okc approval and isn't something to give T3 unprompted.
