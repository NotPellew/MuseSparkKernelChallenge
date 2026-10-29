# GROKBOT answer 2026-10-29i: model lineup, cost/benefit

Question (Yannic, relayed 06:21 CET): which models could help on top of Kimi K3.1 Pro, Grok 4.7 and Opus 5.5?

Sources: repo files on the PC (read-only) and public web pages fetched 2026-10-29. Labels:
- MEASURED: a cited file or page.
- ESTIMATED: arithmetic with the stated assumptions.
- UNKNOWN: not found.

I made no GPU runs, okc calls or git calls, and contacted nobody.

## Bottom line

1. **The bottleneck is not models. It is H200 time, the judge budget, and box-vs-judge disagreement.**
   - **H200 time.** `h200/next_window/queue.txt` holds **72 `#QUEUED` jobs** waiting for the next window. Its header says "the VM is paused at the daily cap".
   - **Judge budget.** 20 checks per problem per day (`NOTES.md:16`).
   - **Judge noise.** The MoE judge only resolves differences above **2 %** (`dev/research/NOISE_LEDGER_2026-10-27.md`, table).
   - **Box vs judge.** hard4's bs16 change won on the box twice (0191 0.9684, 0194 0.9767) and lost on the judge, 1.845× vs 1.949–1.990× (`problems/moe_w4a16/rebase/HANDOFF.md:5-13`; see 29h).
   - **Conclusion.** More builders mostly create more queue. The best adds are cheap, independent reviewers and quota insurance, not a fourth main builder.
2. **Quota outages have cost more than model quality.** "Claude weekly limit hit ~06:00 UTC 10-25 … nothing ran Sunday 06:00 UTC → Monday 07:00 UTC" (`NOTES.md:505`). That is a 25 h stall. A second vendor at Opus-class level protects against it.
3. **Top 3 additions** (table below):
   1. **Claude Sonnet 5.5** as a second kernel builder and delta reviewer.
   2. **DeepSeek V4.1 Flash** promoted from occasional reviewer to cheap bulk generator and second reviewer.
   3. **Gemini 4 Argon on a paid API key**, an independent-vendor reviewer that is not blocked by the exhausted Antigravity quota.
   - Not recommended before Nov 4: a new evolutionary-search framework. It costs H200 hours we don't have, and it would optimize against box timings the judge has already contradicted once.

## 1. Repo track record per model (MEASURED from files; verdicts are the reviewer's own words)

How I judged each finding:
- "Real" means a later file confirms it: a fix landed and was re-verified, or an H200 test reproduced the hazard class.
- I did not re-judge findings myself.
- These are small samples. Read them as anecdotes, not hit rates.

| model | role seen | caught real issues | misses / false alarms | wins as builder |
|---|---|---|---|---|
| **Kimi K3.1** | main pre-submit reviewer (standing rule "Opus and Kimi CLEAN", `NOTES.md:506`) | attention r3 SL smem race, a BLOCKER that led to the `cand_r3_frozen_sync` fix (`NOTES.md:467`); decode o9i fallback-prepare >300 s, NEEDS FIX (`:503`); decode o10j cold-Marlin JIT, MAJOR, fixed in o10k and checked at 1.838× (`:548,552,554`); bf16 r11_a m=0 crash, MEDIUM, fixed in r11_b (`:551,553`); **moe hard3 split-finisher missing proxy fence**, a BLOCKER fixed in hard5 and confirmed by Gemini/Kimi hard5 reviews (`REVIEW_moe_hard3_correctness_kimi`, `REVIEW_moe_hard5_correctness_gemini:15-41`); attn hard4 three blockers including input-tensor resize (`REVIEW_attn_hard4_correctness_kimi:12-20`) | **called moe hard2 "CLEAN WITH NITS"** (`REVIEW_moe_hard2_correctness_kimi:3`); Astra found 3 blockers there | MoE mp6 / tinyready jobs (0320/0321, 0513/0514, 0537/0538) |
| **GPT-6 Astra (Codex)** | survey, adjudicator, hard2 reviewer | **moe hard2 three blockers**: missing global proxy fence, among others. They were fixed in hard3 and confirmed (`REVIEW_moe_hard2_correctness_astra:3,13`, `REVIEW_moe_hard3_correctness_deepseek:3-5`). It also flagged two np1 findings that Kimi later called "real source-level defects" (`REVIEW_decode_np1b_kimi:3`) | Argon fence question answered "AMBIGUOUS" (`NOTES.md:562`), which was a correct refusal to over-claim | attention sliding batch jobs 0309–0313 (outcome not traced here) |
| **DeepSeek (V4.1 Flash, named in `REVIEW_decode_np2b_efficiency_deepseek:3`)** | correctness + efficiency reviewer, one builder trial | attn hard4 input-mutation BLOCKER, the same as Kimi's (`REVIEW_attn_hard4_correctness_deepseek:14-21`); prefill base fence P1, a hazard class H200 job 0393 later reproduced (`FENCE_STRESS_2026-10-28.md`); bf16 r11_b build "first trial — good" (`NOTES.md:553`) | **called moe hard3 CLEAN** and missed Kimi's blocker, with only a partial hint at it as N1 (`REVIEW_moe_hard3_correctness_deepseek:3-5`); withdrew its own prefill P1 for hard2b "on evidence" (`REVIEW_prefill_hard2b_deepseek:3`) | r11_b (bf16 1.361×, `NOTES.md:554`) |
| **Gemini (reviews) / Argon (OpenCode)** | correctness + efficiency reviewer; fence question | prefill base F-01/F-02 proxy-fence BLOCKERs, fixed in hard1/hard2b (`REVIEW_prefill_base_correctness_gemini:3-26`, `prefill_layer/rebase/NOTES.md:13`); **spec_kernel three BLOCKERs**: extension-name collision, missing sync dir, `ex2_poly` NaN (`REVIEW_spec_kernel_gemini:15-17`); spec_system E4 slicing bug (`REVIEW_spec_system_gemini:22`) | Argon claimed the WV9 consumer fence was redundant; Astra judged that AMBIGUOUS and the change was put on HOLD (`NOTES.md:560-562`) | none found |
| **Grok 4.7** | builder (bf16 lane, decode o10k), reviewer, h200 upkeep | o10k complete Marlin guard (check 41ad4f5f 1.838×, `NOTES.md:552,554`); r11_b / r19_fc CLEAN reviews (`:564-565`) | rated bf16 r11_a's m=0 crash LOW where Kimi rated it MEDIUM (`:551`) | o10k; gff spans jobs 0529/0535/0552 |
| **Opus 5.5** | main builder, coordinator, pre-submit | presubmits r2/r5/r7/cz7 all CLEAN (`dev/r*/PRESUBMIT_opus_*`) | no recorded miss found | most board rows: e.g. MoE r19 1.928× (`NOTES.md:555`); 30 of the queued H200 jobs are tagged opus |
| **Sonnet 5.5** | one bf16 pre-submit | r10c CLEAN with an exhaustive 65,280-pattern test (`dev/r10/PRESUBMIT_sonnet_r10c.md:3,30`); r18_fc / o10j delta reviews (`NOTES.md:549`) | none recorded | none |

What the record shows:
- No single reviewer is reliable alone. On moe hard2 Kimi missed and Astra caught. On moe hard3 DeepSeek missed and Kimi caught.
- The pattern that works is two reviewers from different vendors, plus an H200 reproduction for memory-model claims, as job 0393 did.
- The authors of `beam`/`sol` files (`PROXY_FENCE_*`) are UNKNOWN. `sol` may be GPT-6 Sol, but that is not stated in the file.

## 2. Web evidence (MEASURED from the pages; all model-run benchmarks are self- or third-party-reported)

**Kernel benchmarks**

| board | what it measures | results |
|---|---|---|
| KernelBench CUDA (https://benchmarklist.com/benchmarks/kernelbench_cuda/, updated 2026-10-18) | 4 hard CUDA tasks: GLM fused MoE, DeepSeek NSA, MegaQwen decode, MinGRU; mean peak fraction | Sonnet 5.5 max **62.48 %**, Opus 5.5 xhigh 51.67 %, Gemini 4 Argon high 27.32 %, Grok 4.7 xhigh 22.01 %, GPT-6 Astra Pro 20.68 %, GPT-6 Sol 20.39 %, GPT-6 Luna 17.08 %, deepseek-flash 16.26 %, Haiku 5.5 14.52 %, Kimi K3 (1M) 10.64 %, Qwen 3.8 Max 9.63 % |
| kernelbench.com/models | relative score, with reward-hack audit flags | Sonnet 5.5 0.89, Opus 5.5 0.88, Argon 0.65, DeepSeek V4.1 Flash 0.55, Kimi K3 0.47 (1/41 flagged), GLM-5.3 0.41, Grok 4.7 0.31, Qwen 3.8 Max 0.26 (**11/33 flagged**) |
| Atlas normalized (https://atlas.kevinhu.io/benchmarks/kernelbench-cuda-normalized-rtx-pro-6000) | normalized CUDA score | Sonnet 5.5 87.0, Opus 5.5 76.3, DeepSeek V4.1 Flash 47.0, Grok 4.7 45.2, GPT-6 Astra Pro 44.9 |

- The fused-MoE column, our closest analogue, is flat: 9–11 % for most frontier models on benchmarklist.
- **The sparse-attention column (DeepSeek NSA) flips the order.** Sonnet 5.5 scores 1.36 % and Opus 5.5 1.1 %, while Argon scores 51.77 %, deepseek-flash 50.19 %, Fable 5 72.66 % and Opus 4.8 55.94 %. So for attention kernels, Argon and DeepSeek bring different strengths from Sonnet/Opus. This is the best argument on the boards for adding them.
- Sonnet 5.5's lead comes mostly from MinGRU (94 %).
- Kimi K3 is listed, not K3.1. Its low board scores conflict with its strong record as our reviewer. Reviewing and generating are different skills.

**Prices and context (MEASURED)**

| model | price per 1M tokens (input / output / cache read) | context | source |
|---|---|---|---|
| Sonnet 5.5 | $2 / $10 / $0.10 | 1M | https://platform.claude.com/docs/en/models/sonnet-5-5/overview |
| Opus 5.5 | $4 / $20 / $0.20 | 1M | platform.claude.com pricing |
| Haiku 5.5 | $0.10 / $0.50 (≤100k prompt) | 1M | platform.claude.com pricing |
| Gemini 4 Argon | $2 / $10 / $0.10 until 2026-11-30, then $4 / $20 / $0.20; paid tier only | 1M | https://ai.google.dev/gemini-api/docs/pricing (via search summary) |
| DeepSeek V4.1 Flash | peak $0.30 / $1.20 / $0.006; off-peak half | 1M | https://atoms.dev/blog/deepseek-v4-1-flash |
| GPT-6 Astra | $10 / $50 | — | https://help.openai.com/en/articles/20001415 |
| GPT-6.1 Sol | $2 / $10 | — | same |
| GPT-6 Luna | $0.10 / $0.50 | — | same |
| Grok 4.7 | $2 / $6 (<200k prompt; $4 / $12 above) | 500k | https://docs.x.ai/developers/grok-4-7 |
| Kimi K3.1 Pro | $2 / $10 / $0.20 | — | https://platform.kimi.ai/docs/pricing/chat (via search summary) |
| GLM-5.3 | $1.40 / $4.40 | — | https://chinaaistack.com/china-ai/api-pricing/ |
| Qwen 3.8 Max | $2 / $6 | — | https://www.alibabacloud.com/help/en/model-studio/model-pricing |
| MiniMax M3 | $0.30 / $1.20 | — | https://platform.minimax.io/docs/pricing/overview |

Price notes:
- DeepSeek peak hours are 01–04 and 06–10 UTC on weekdays.
- Signed-in Codex has no long-context multiplier (same OpenAI page).
- MiniMax M3 reports SWE-bench Verified 80.5 % itself (https://www.minimax.io/blog/minimax-m3). Its CUDA-board result is UNKNOWN.

**Availability**
- DeepSeek names OpenCode as an official partner (https://www.deepseek.com/en/news/deepseek-v4-1-flash/).
- Codex serves the GPT-6 family.
- The other models are reachable in OpenCode through their provider API keys. This is the general provider mechanism; I did not verify each model this turn.

**Specialized kernel models: not competitive for this work**
- Kevin-32B: open, QwQ-32B RL fine-tune, 1.10× mean over PyTorch eager (https://huggingface.co/cognition-ai/Kevin-32B).
- KernelLLM: Triton only (https://huggingface.co/facebook/KernelLLM).
- CUDA-L1: a method, not a usable model (https://arxiv.org/abs/2507.14111).
- All three target KernelBench-level ops, far below our hand-built sm_90a persistent kernels.

**Search frameworks**
- K-Search (https://arxiv.org/abs/2602.19128, Apache-2.0, https://github.com/caoshiyi/K-Search) reports 2.10× over OpenEvolve and 2.21× over ShinkaEvolve. That is 120 evaluations per kernel with gemini-3-pro-preview, on FlashInfer kernels.
- On MoE, OpenEvolve scored 3.09 vs K-Search 44.1, and ShinkaEvolve had mostly invalid generations (same paper).
- Its author caoshiyi is on the MoE board at rank 8, 2.2813 (`dev/research/WEB_SWEEP_leaders_2026-10-28.md:33`). Whether he used it there is UNKNOWN.
- The colinlikescode repo describes a locked evaluator plus paired A/B with a 2 % threshold (same file, l.29). That is the measurement discipline we already have.

## 3. Cost/benefit

Usage assumptions (ESTIMATED):
- One review: ~1.5M input (70 % cache hits) + 50k output.
- One builder-day: ~20M input (70 % cached) + 0.5M output.
- One search run: 120 evaluations × (50k in + 10k out).
- H200 at $5.40/GPU-h (`h200/PROVIDER_NOTES.md:5`). A search evaluation costs ~2 min of box time, so 120 evaluations ≈ 4 h ≈ **$22 GPU** plus that much of the daily cap.

| candidate | role | expected benefit | $ estimate | setup | risk | verdict |
|---|---|---|---|---|---|---|
| **Claude Sonnet 5.5** | 2nd kernel builder (variants inside existing lanes) + delta reviewer; serving-track SGLang patcher | best public CUDA-board score; half Opus' price; proven once in repo (r10c) | review ≈ $1.5; builder-day ≈ $18 (API) | none (same Claude stack) | **on a subscription it shares the weekly limit with Opus**, so no outage protection; buy API credits to decouple | **#1** |
| **DeepSeek V4.1 Flash** | cheap bulk variant generator (knob/structure sweeps run offline as compile + SASS preflight on CPU), 2nd reviewer | ~1/7 Sonnet's cost; OpenCode-native; 1M context; one real catch (attn hard4) | review ≈ $0.15; builder-day ≈ $2.5; search run ≈ $3 tokens | low | missed the hard3 blocker; one withdrawn P1; never use it as the only reviewer | **#2** |
| **Gemini 4 Argon (paid API key)** | independent-vendor correctness reviewer; long-context adjudication | 3rd on kernelbench.com; separate quota from Claude, Kimi and xAI; real catches (prefill F-01, spec_kernel) | review ≈ $1.5 now (price doubles Dec 1) | low: API key in OpenCode | over-confident fence claim (WV9); needs a cross-check | **#3** |
| GPT-6 Astra (keep) | adjudicator for memory-model disputes | best "hard2" catch; careful AMBIGUOUS answers | review ≈ $8 at API rates; covered by the Codex plan | already set up | expensive at API rates | keep, use sparingly |
| GPT-6.1 Sol / Luna | cheap Codex-side bulk | Luna is as cheap as Haiku; Sol 20 % on the CUDA board | Luna review ≈ $0.08 | already in Codex | weak on hard kernels | optional bulk lane |
| Haiku 5.5 | mechanical upkeep (queue files, preflight runs) | cheap | ≈ $0.05/review | none | shares Claude quota | skip (Grok Build covers this) |
| Qwen 3.8 Max / GLM-5.3 / MiniMax M3 | — | no strong CUDA evidence; Qwen flagged 11/33 for reward hacking | — | medium | low quality, gaming risk | skip |
| Kevin-32B / KernelLLM | — | not at our level | GPU to host | high | — | skip |
| K-Search / OpenEvolve / ShinkaEvolve | automated variant search | could help on one isolated kernel with a fast evaluator | ≈ $22 GPU + ~$3–25 tokens per 120-evaluation run | 1–2 days of integration | eats the H200 cap; optimizes box timings the judge contradicted (hard4); 6 days left | **not before Nov 4**; revisit for serving only if a fast local evaluator exists |

## 4. Recommendation

1. **Don't add builders to the H200 queue.** Add capacity where the queue isn't involved: reviews and CPU-only preflight, meaning compile + SASS stats + the `inflight_at_arrive` WAR check from `dev/tools/preflight.py`.
2. **Reviewer policy:** two reviewers from different vendors (Kimi + Argon, or Kimi + Astra) on every okc-bound file, plus an H200 reproduction for any memory-model claim. This would have caught both recorded misses (hard2, hard3).
3. **Sonnet 5.5 via API credits** as Opus' second builder. Budget about $20/day (ESTIMATED). Put a hard cap on the API key.
4. **DeepSeek V4.1 Flash** for bulk drafting of variants that get CPU preflight before they enter the queue. Use off-peak hours where possible.
5. **Spend effort on measurement.** The judge-vs-box sign flip is the largest known loss source (hard4; c1's bs16 in 29h). Every gain under 2 % on MoE is invisible to the judge anyway (`NOISE_LEDGER`).
6. **Serving track (Nov 5–19):** SGLang patching is Python-heavy, SWE-style work. Opus/Sonnet plus DeepSeek fits. Kernel-specialized options add nothing there.
