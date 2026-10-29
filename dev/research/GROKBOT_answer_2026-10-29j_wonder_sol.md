# Muse Wonder Full vs GPT-6.1 Sol for the KernelLab lineup (2026-10-29j)

Question (Yannic, t88u): "What about Muse Wonder (full)? I could get access to that, or Sol 6.1?"
Current lineup: Kimi K3.1 Pro, Grok 4.7, Opus 5.5, Sonnet 5.5 (Claude sub), DeepSeek V4.1 Flash (OpenCode Go).
Context from 29i: the bottleneck is box time, judge-check budget, judge noise and box-judge mismatch, not model
capability. A new model is worth adding mainly for **cross-vendor review diversity**.
All facts below were read from web sources on 2026-10-29. Nothing here was measured by us.

## TL;DR

| | GPT-6.1 Sol ("Sol 6.1") | Muse Wonder Full |
|---|---|---|
| Vendor / release | OpenAI, released at DevDay (Sept/Oct 2026; Codex runs exist from 30 Sep) | Meta Superintelligence Labs, 12 Oct 2026 |
| Access | API $2/$10 per M tok (cached in $0.10); Codex + ChatGPT Work on Plus/Pro/Business/Enterprise/Edu; OpenCode via "Sign in with ChatGPT" | **Muse Code CLI subscription only**: Power $50/mo or Maximum $200/mo. No API, no per-token price. Sibling Muse Wonder (non-Full) is on the Meta API at $4/$20 and works in OpenCode |
| Context | 1.05M (API); 500k in Codex/Plus | 1M (1,048,576) |
| KernelBench CUDA (benchmarklist, 18 Oct) | 19.75% (rank 12), below Grok 4.7 at 22.0%. Fused MoE 9.41%, NSA 35.2%, MegaQwen decode 3.86% | **Not benchmarked.** Predecessor Muse Spark 1.3 scored 3.66% (rank 26) |
| General coding | DeepSWE 1.1 75.2% (OpenAI); AA Coding Agent Index above Astra, below Sonnet/Opus 5.5; AI Coding Daily 66.0/70 (#4), bug-finding 9.17/10, $0.23 per prompt | DeepSWE 1.1 79.0% (#1), SWE-Marathon 57.5% (#1), Terminal-Bench 4.0 57.1% (Opus 5.5 is 59.6–66.4 depending on source); AA Intelligence Index 56 (= Sonnet 5.5, Opus 5.5 is 58) |
| Speed / tokens | Fast and terse. VulcanBench: 6.3 min/task, 6.8k output tokens | Slow and verbose. VulcanBench: 27.2 min/task (4.3×), 10× output tokens, 3× calls, similar correctness |
| Role | **Reviewer** (2nd vendor). Builder only for quick narrow tasks | **Skip for now.** At most a one-month $50 trial as a reviewer |
| Verdict | Add it if Yannic already has a ChatGPT plan: cheapest real vendor diversity, strong bug-finding, fast | Not worth $50–200 before Nov 4: no kernel evidence, slow, locked to Muse Code CLI, trains on your data by default |

## GPT-6.1 Sol: details

- **What it is.** OpenAI's mid-tier model (GPT-6.1 Sol). It sits under GPT-6 Astra on price and about level with it on coding.
  - Five reasoning levels (low to max, medium is default); reasoning can't be switched off.
  - Knowledge cutoff 30 Apr 2026.
  - Proprietary weights.
- **Cost.**
  - API: $2 in / $10 out per M tokens, $0.10 cached, the same price band as Sonnet 5.5.
  - Artificial Analysis: $0.72 per index task, against $3.26 for Astra.
  - Subscription: available in Codex for ChatGPT Plus and higher. OpenCode can use the ChatGPT plan through "Sign in with ChatGPT". Usage counts against the shared Codex allowance, and OpenCode caps Sol at 500k input to match Codex.
  - Plan prices were not verified this turn.
- **Kernel evidence.**
  - KernelBench CUDA (benchmarklist, 18 Oct, mean peak fraction): 19.75%, rank 12. That is under Grok 4.7 (22.0%), Argon (27.3%), Opus 5.5 (51.7%) and Sonnet 5.5 (62.5%).
  - Per problem:

    | problem | score |
    |---|---|
    | GLM-5.2 fused MoE | 9.41%, the same as everyone else (9–11%) |
    | DeepSeek NSA | 35.2% |
    | MegaQwen decode | 3.86% |
    | MinGRU | 30.5% |

  - kernelbench.com normalized score: 0.29, against Grok 4.7 0.31, DeepSeek V4.1 Flash 0.55, Opus 5.5 0.88 and Sonnet 5.5 0.89. It passed 4/4 CUDA cells with clean audits, and none of its sessions were flagged for reward hacking.
  - Its MoE solution on kernelbench.com uses GPU routing, a grouped mma.sync GEMM with cp.async double buffering, fused SiLU and a T=1 GEMV path. That is a competent design but nothing beyond what we already have.
- **General coding evidence.**
  - DeepSWE 1.1: 75.2% at high, per OpenAI and Vellum. Sonnet 5.5 is 71.0% on the same chart.
  - AA Coding Agent Index (xhigh in Codex): beats Astra by 1 point at under 15% of its cost. Sonnet 5.5 and Opus 5.5 hold the top two spots.
  - AI Coding Daily (27 Oct): 66.0/70 at high (#4), with bug finding 9.17/10. Kimi K3.1 Pro (High) gets 7.71 and Grok 4.7 (High) 7.81 on that test.
- **Working style** (VulcanBench trace study). It reads and disassembles early, writes one big patch and checks it with one big randomized comparison. It used 21 of 23 tasks with disassembly.
- **Fit for us.**
  - It's a reviewer from a vendor we don't use yet. Kimi, Grok, Anthropic and DeepSeek are already in; OpenAI is not.
  - It's cheap and fast, with good bug-finding scores.
  - The 29i finding that GPT-6 Astra makes a good tie-breaker carries over at about 1/5 of the cost.
  - It shouldn't be a kernel builder. Its KernelBench score is at Grok 4.7's level, and our builders are Opus, Sonnet and Kimi.
  - Caveat: OpenAI routes flagged cybersecurity requests to a fallback model. Kernel work shouldn't trip this, but if reviews look oddly weak, this is one possible cause.

## Muse Wonder Full: details

- **What it is.** Meta's top model, a larger base than Muse Spark, trained at Prometheus. Released 12 Oct 2026 alongside Muse Wonder (1.0).
  - Meta pitches it at personal and professional agents (Active Memory, Active Focus) and long-running coding.
  - Proprietary: no weights. That's unlike Muse Glimmer (Apache 2.0) and Muse Spark Open, the model this contest serves.
- **Access and cost.**
  - Only in the Muse Code CLI, on the Power plan ($50/mo, 20× Everyday) or the Maximum plan ($200/mo, 80× Everyday).
  - Limits reset every 5 hours and weekly. Everyday is "10–50 prompts every 5 hours", so Power works out to roughly 200–1,000 prompts per 5 h. That's my arithmetic, not a Meta figure.
  - No API, so OpenCode can't drive Full. The subscription key only works in the Muse Code CLI, and extra API keys are billed pay-as-you-go.
  - **Data:** subscriptions default to Contributor mode, which lets Meta train on your prompts and code. Meta's terms forbid confidential content in that mode. Switch to Standard mode before use. Only future content is covered.
  - The non-Full Muse Wonder 1.0 is on the Meta API at $4/$20 (cached $0.20) and runs in OpenCode through the OpenAI adapter. Meta says it is "comparable" to Full, but it scores lower: AA index 52, Terminal-Bench 52.0. At Opus prices it doesn't beat Opus.
- **Kernel evidence: none found.**
  - It isn't on KernelBench CUDA. The Aggregate lists Muse Wonder Full as "no result here".
  - It isn't on the kernelbench.com roster.
  - Its predecessor Muse Spark 1.3 (ultra) scored 3.66% on KernelBench CUDA, rank 26 of 28+.
  - Reviews describe it as a general agent model. One review says it's fine for backend work and code audits and weaker on frontend, design and 3D. I found no CUDA-specific review.
- **General coding evidence** (from Meta's model card, max effort, mixed harnesses):

  | benchmark | Wonder Full | Opus 5.5 | GPT-6 Astra |
  |---|---|---|---|
  | DeepSWE 1.1 | 79.0 | 74.2 | 74.1 |
  | SWE-Marathon | 57.5 | 46.3 | 42.5 |
  | Terminal-Bench 4.0 | 57.1 | 59.6 | 59.1 |

  - ProgramBench: 59.0% (rank 15/42).
  - AA Intelligence Index: 56, tied with Sonnet 5.5. Opus 5.5 is 58 (third-party).
  - Meta's table mixes vendor-run, third-party and internal evaluations with different harnesses (VentureBeat flags this).
- **Working style** (VulcanBench, 23 hard tasks, Low effort):
  - 4.3× slower than Sol: 27.2 vs 6.3 min per task, median 17.4 vs 4.1.
  - 3× the model calls and 10× the output tokens.
  - It tests one narrow hypothesis per run. Fully solved 18/23 against Sol's 20/23.
  - Muse Code's harness adds reminders and overhead. With the reminder plugin off, the model ran no tests at all.
- **Fit for us.**
  - Its long-horizon persistence (SWE-Marathon) is real, but our work is short, measurement-gated iterations.
  - We're limited by box time, judge checks and noise, not by agent stamina.
  - Being slow and verbose costs wall-clock time in the review loop.
  - It needs a separate CLI, so it can't plug into our OpenCode lanes.
  - Its kernel skill is unknown, and its predecessor was weak.

## Contest rules / Meta angle

- The contest sponsor is **Paradigm**: "Paradigm Muse Spark Open Kernel Challenge", Comprehensive Rules v4.
  - Meta's role in the terms is limited to optional recruiting: emails are shared with Meta only with separate consent.
  - Eligibility excludes only Paradigm staff and affiliates.
- Neither the technical rules (openkernelchallenge.dev/rules) nor the terms PDF restrict which AI tools or agents may be used. The rules only say to withdraw reward-hacky runs with `okc withdraw`.
- So using a Meta model is allowed and creates no conflict that I found.
- There's no evidence that Wonder knows anything special about Muse Spark Open's kernels. Don't assume a "home advantage". SGLang's day-0 code and the model config are public anyway.
- Submissions are Apache 2.0, so Contributor-mode training on submitted kernels matters little. Unsubmitted work in progress and the notes are a different matter, so use Standard mode.

## Recommendation

1. **GPT-6.1 Sol: add as the second-vendor reviewer** if Yannic already has a ChatGPT plan. Codex CLI or OpenCode with ChatGPT sign-in, high/xhigh.
   - Use: the pre-okc-check review pair (Kimi + Sol) and the tie-breaker on disputed findings.
   - Not: a lead kernel builder.
   - Cost: $0 extra on an existing plan, otherwise about $0.2–1.5 per review via the API at $2/$10.
2. **Muse Wonder Full: skip before Nov 4.**
   - Revisit only for the serving track (Nov 5–19), where long-horizon SGLang patching might suit SWE-Marathon-style persistence. Even then, a one-month Power plan ($50) trial with Standard mode on, used as a reviewer on one known-answer diff first.
3. Skip Muse Wonder 1.0 via the API. It costs the same as Opus and scores lower.

## Gaps / not verified

- No KernelBench, CUDA or kernel numbers exist for Muse Wonder or Wonder Full.
- ChatGPT plan prices and Codex limits for Sol were not checked this turn. Yannic's exact subscriptions are also unknown.
- Sol's exact release date wasn't pinned down: "DevDay" per The Batch, and Codex runs dated 30 Sep 2026.
- Meta's Wonder benchmark table mixes harnesses. benchgap's "estimated" scores (e.g. SWE-bench Verified 96.8%) are model estimates, not measurements, and are excluded above.

## Sources

- Meta newsroom: https://about.fb.com/news/2026/10/introducing-muse-wonder-models/
- Meta dev blog (pricing, plans): https://dev.meta.ai/resources/blog/build-with-muse-wonder
- Meta model page: https://dev.meta.ai/models/muse-wonder
- Muse Code subscriptions / Contributor mode: https://dev.meta.ai/docs/muse-code/subscriptions
- Meta research blog: https://research.meta.ai/blog/muse-wonder
- Model card: https://research.meta.ai/static/muse-wonder-model-card
- VentureBeat (benchmark table, pricing, data modes): https://venturebeat.com/technology/metas-new-muse-wonder-and-muse-wonder-full-models-achieve-frontier-performance-but-only-the-weaker-one-is-available-via-api
- BenchmarkList Wonder Full: https://benchmarklist.com/models/meta-muse-wonder-full/
- OpenCode models.dev Muse Wonder 1.0: https://models.opencode.ai/models/meta/muse-wonder-1.0/
- VulcanBench Wonder Full vs Sol traces: https://vulcanbench.com/analysis/01-muse-wonder-full-vs-gpt-6-1-sol.html
- OpenAI GPT-6.1 Sol: https://openai.com/index/introducing-gpt-6-1-sol/
- Vellum benchmarks: https://www.vellum.ai/blog/gpt-6-1-sol-benchmarks-explained
- The Batch (specs, price, availability, AA results): https://www.deeplearning.ai/the-batch/sol-nearly-eclipses-astra
- AI Coding Daily leaderboard (27 Oct): https://aicodingdaily.com/leaderboard
- KernelBench CUDA (benchmarklist, 18 Oct): https://benchmarklist.com/benchmarks/kernelbench_cuda/
- The Aggregate KernelBench CUDA: https://theaggregate.ai/benchmark?slug=kernelbench-cuda
- kernelbench.com Sol / models: https://kernelbench.com/models/gpt-6.1-sol , https://kernelbench.com/models
- OpenAI help (ChatGPT plan in other apps): https://help.openai.com/en/articles/20001542-using-your-chatgpt-plan-in-other-apps-and-sites
- Contest rules / terms: https://openkernelchallenge.dev/rules , https://openkernelchallenge.dev/terms.pdf
