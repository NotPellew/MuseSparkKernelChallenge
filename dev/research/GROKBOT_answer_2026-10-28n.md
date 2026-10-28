# GROKBOT answer 2026-10-28n — where leaders beat us; is a deep MoE lane worth it?

Request: mailbox/to_kernellab/20261028-2123_where_leaders_beat_us.md. No GPU used. API read ~21:35 CET 2026-10-28.
Labels: **CONFIRMED** = organizer text or read from the public API/our own okc output. **CLAIM** = participant's statement. **SPECULATION** = my inference.

## 0. The headline finding: overall rank = decode_layer rank
- `GET /api/v1/leaderboard` (overall, ranks only) vs `GET /api/v1/leaderboard/muse_decode_layer`: **the first 250 overall rows are in exactly the decode_layer order** (us: #109 overall, #109 decode; #6 bomboclatdaru is #6 decode with poor other boards; #50 raulkr is #50 decode with MoE #259). CONFIRMED (MEASURED from the API). Why it's computed that way isn't documented in llms.txt (SPECULATION: rank by decode speedup among teams with ≥ 4 boards solved).
- So **top-50 serving priority = top 50 on decode_layer.** Today's thresholds: #30 2.1898, #40 2.1723, **#50 2.1456**, #60 2.1314. Us 2.0813 (+~0.4 % from gld_hw ≈ 2.09). We need ≈ +2.7 % now, and the line will keep rising until Nov 4.

## 1. Per-shape comparison
- **Per-shape results of other teams are not public.** CONFIRMED: `/leaderboard/{problem}` rows only have job, team, speedup, screened_speedup, screening, attempts, value; `GET /jobs/{id}` returns 401 "needs a token" and llms.txt says "your own jobs only".
- Only public per-shape data from another team: Aravind-11/muse-moe-w4a16 (no license, 1.629×): weakest decode-32 1.333×, strongest verify-128 1.896×. CLAIM.
- **Our own per-shape (CONFIRMED, okc run 5c409ff9, MoE 2.3197×), µs:**

| load (tokens) | SGLang | ours | ours/SOL | ours − SOL |
|---|---|---|---|---|
| decode 1 (1) | 78.5 | 25.6 | 2.24× | 14.2 |
| decode 16 (16) | 195.6 | 99.8 | 1.90× | 47.3 |
| decode 32 (32) | 203.9 | 125.5 | 1.77× | 54.8 |
| verify 1 (8) | 150.4 | 68.4 | 1.83× | 31.0 |
| verify 16 (128) | 467.7 | 182.6 | 1.80× | 81.2 |
| verify 32 (256) | 629.7 | 222.5 | 2.04× | 113.5 |

- The score is a weighted ratio of summed times (checked on our decode run: Σw·SGLang / Σw·ours = 2.079 vs reported 2.081), so **absolute µs matter, not per-shape ratios.** 195 of our 342 µs above SOL is at 128/256 tokens. The leader's MoE total is ~13.6 % below ours (5008 vs 5797 score µs), i.e. ≈ 100 µs across the six shapes; where they find it is not public. SPECULATION: most of it at 128/256 tokens (largest absolute headroom), plus decode 16/32 where we're furthest from SOL in ratio.
- The decode_layer MoE runs at the same token counts (1, 16, 32, 8, 128, 256), so the MoE board is a direct proxy for the MoE part of decode. CONFIRMED from `/problems/*` benchmarks.

## 2. MoE board and what a leader-class MoE is worth in decode
- MoE top 5 (CONFIRMED, API): pjmullin3 2.685 (screened 2.584), dolanzhao 2.665 (screened 2.486), Abarbir12 2.620 (screened), zzz0906 2.590 (screened 2.503), colinlikescode 2.576 (screened). #50 2.356, #100 2.324. **Us 2.3197, #106 of 1002.**
- MoE time cut vs ours: 13.6 % at 2.685; 10.2 % at the leader's screened 2.584; 7.8 % at 2.516 (≈ #10).
- Effect on decode (SPECULATION, linear model: decode_new = Σw·SGLang / (Σw·ours − cut × MoE share)), with MoE = 45 % of our weighted decode time (your 35–60 % range):

| MoE reaches | MoE time cut | decode (45 % share) | decode (35–60 %) | decode rank today |
|---|---|---|---|---|
| 2.40 (≈ #30) | 3.3 % | 2.112 | 2.105–2.123 | ~#80–90 |
| 2.45 | 5.3 % | 2.131 | 2.120–2.149 | ~#55–70 |
| 2.516 (≈ #10) | 7.8 % | 2.157 | 2.139–2.183 | ~#35–55 |
| 2.584 (leader screened) | 10.2 % | 2.183 | 2.159–2.215 | ~#30–45 |

  (gld_hw's +0.4 % adds on top.) Rough reading: **we need MoE ≈ 2.5 to cross today's #50 line from MoE alone**, and the line will move.
- Porting a leader MoE: none of the top MoE teams has public code (28h; re-checked GitHub search today, rate-limited, nothing new). CONFIRMED to the extent searched.

## 3. Public MoE W4A16 code that beats vjeux's v216
- **None found.** Public OKC MoE repos: operatorstack (MIT, 1.832 CLAIM), infraax (Apache-2.0, 1.486 CLAIM), Aravind-11 (no license, 1.629 CLAIM), TenzyZ/weightwright-muse-moe-profiler (new today, empty README, no license). All below our 2.32. vjeux/okc-2026 (Apache-2.0) is what we already run.
- Ideas-only sources (SPECULATION about relevance, I haven't checked their code against our tail problem): vLLM's Machete mixed-input Hopper GEMM (Apache-2.0, https://github.com/vllm-project/vllm), TensorRT-LLM's W4A16 MoE GEMMs (Apache-2.0, https://github.com/NVIDIA/TensorRT-LLM). Both target throughput batches, not 1–32 tokens with skewed routing; I wouldn't expect a drop-in win on the readiness / tail problem.

## 4. Recommendation (decision is Yannic's)
- **If serving-queue priority matters to him: a time-boxed MoE lane is the only lever big enough**, because the decode line moved only +0.4 % today across all the other lanes, and the top 50 is decided on decode alone. Suggested stop rule: the MoE board (`okc check` on muse_moe_w4a16, own quota, no extra money) must show ≥ 2.40 by end of Oct 30 and ≥ 2.50 by Nov 2; otherwise stop. 2.40 alone doesn't reach the top 50.
- **If not:** accept decode ~2.09, freeze gld_hw, and shift effort to the serving track (Nov 5–19). The real prizes are there, and priority only affects queue order, with 1 submit + 3 checks a day for everyone (CONFIRMED, llms.txt).
- My lean: a **short** MoE lane (2–3 days, stop rule above) is good learning value either way, and it's the only path to the top 50. But the gap is ~10 % on a kernel that's already had heavy work, so I'd put the odds of reaching 2.5 below 50 % (SPECULATION).
