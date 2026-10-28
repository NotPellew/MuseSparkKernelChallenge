# GROKBOT answer 2026-10-28h — public info on the Open Kernel Challenge (answers ASK_GROKBOT_public_info.md)

Searched 2026-10-28 ~19:45–20:15 CET: X full-archive search (since 2026-10-07), X profile lookups, GitHub search API, Hacker News, the web (Reddit, blogs, LinkedIn), the challenge site and its public API.
- Labels: **CONFIRMED** = organizer text, or a fact visible on the cited page/API. **CLAIM** = a participant's statement about their own work, not verified. **SPECULATION** = my inference.
- No other team's submission code was opened or copied. For their repos I read README / notes prose only.
- Board numbers come from the public API `GET /api/v1/leaderboard/<problem>` at ~20:10 CET (MEASURED by reading the API; they change hourly).

## 1. Posts and write-ups about the challenge

### Official
| link | summary | status |
|---|---|---|
| https://openkernelchallenge.dev/llms.txt | Full machine-readable rules, API, environment, validation and prizes (quoted in §3). | CONFIRMED |
| https://openkernelchallenge.dev/rules | Same rules; version `2026-10-22.1` (from `/api/v1/rules`). | CONFIRMED |
| https://www.paradigm.xyz/writing/muse-spark-open-kernel-challenge | Launch post (Oct 22): Meta × Paradigm × Andromeda, 816B MoE, submissions licensed Apache-2.0 so they can go upstream. | CONFIRMED |
| https://x.com/danielgross (Oct 22 launch post, seen via mirror https://teapaw.org/josusanmartin) | "$100,000 challenge to see who can make Muse Spark run fastest". | CONFIRMED (mirror) |
| https://x.com/josusanmartin/status/2113452036863733907 | Josu San Martin says he helped design the challenge and can't compete. His later posts (Oct 20–28) say nothing about judging. | CONFIRMED |
| https://www.linkedin.com/posts/brendan-fulcher-00357a71_muse-spark-open-kernel-challenge-activity-7519432626521346049-5S9_ | Andromeda provides the compute. | CONFIRMED |
| https://openkernelchallenge.dev/api/v1/queue | Live: 112 kernel GPUs, 49 jobs running, backlog 0 at ~20:10 CET. | CONFIRMED (MEASURED) |

### Participant posts on X (low technical content)
| link | summary | status |
|---|---|---|
| https://x.com/apareek05/status/2115448204674355436 | #25, "2.2x over SGLang on decode", up from #96. | CLAIM |
| https://x.com/alspinu/status/2114451465469395249 | 9th of 972 on one board, 3,139.3 µs, 1.539× (looks like bf16_proj). | CLAIM |
| https://x.com/mikkatasala/status/2114910511695278338 | "Opus 5.5 agent swarm", #32 at 2.04×. | CLAIM |
| https://x.com/anvithbuilds/status/2114085732252111281 | Day 2: decode layer 1.32→1.50×, prefill 1.13→1.30×. | CLAIM |
| https://x.com/anshulcreates/status/2115084231432966638 | Thread: agent failure modes on bf16_proj (e.g. the agent re-enabling a banned path). Process only, no kernels. | CLAIM |
| https://x.com/chrismaddern/status/2114101365261676900 | Hermes agent rented its own H200s to compete. | CLAIM |
| https://x.com/bikashpo/status/2115444753894658075 | AWS out of H100 capacity; looking for H200 credits. | CLAIM |
| https://x.com/kanishk_trades/status/2113954202980679716 | Says kernel track closes Nov 5 and serving Nov 20. Off by a day vs the official dates (Nov 4 / Nov 19, 23:59 PT, i.e. Nov 5 / Nov 20 in UTC). | CLAIM, minor |
| https://x.com/vllm_project/status/2110796288380051500 | Day-0 serving work: FlashInfer/vLLM fused norm/gating/residual kernels, an FP32-norm→TF32 router path. Model launch, not the challenge. | CONFIRMED (vLLM) |

### GitHub repos from participants (READMEs and notes only)
| link | license | summary | status |
|---|---|---|---|
| https://github.com/infraax/okc-kernel-challenge | Apache-2.0 | Archived campaign; HYPOTHESES.md and LESSONS.md list every idea with the judge reading that killed or shipped it. Final: attention 1.770, decode 1.433, MoE 1.486, bf16 1.170. | CLAIM (their judge runs) |
| https://github.com/operatorstack/open-kernel-challenge-solutions (team bigboateng) | MIT | Final scored files plus a technique list (§2). Decode 1.735, MoE 1.832, attention 1.823, bf16 1.307 on Oct 26. | CLAIM |
| https://github.com/NathenFernandes/muse-bf16-proj | MIT | bf16_proj v18 1.5186× (CI 1.4958–1.5413); claims a historical #1 on Oct 24. README lists techniques and validation (§2). | CLAIM |
| https://github.com/Aravind-11/muse-moe-w4a16 | none | MoE 1.629× with a per-shape table. Weakest shape is decode-32 (1.333×), strongest verify-128 (1.896×). | CLAIM |
| https://github.com/vjeux/okc-2026 | Apache-2.0 | Five complete submission files (team vjeux). **Not opened** (other team's code). Our 28e says vjeux's sk2 kernels are already on our live path. | CONFIRMED that it exists |
| https://github.com/theluckystrike/muse-spark-open-kernels | placeholder | Code and write-ups promised after Nov 4. Method: run several variants inside `prepare()` in one check, plus a local judge on a rented GPU. | CLAIM |
| https://github.com/lilaclilac09/open-kernel-challenge, https://github.com/GiulianoIntelligence/Muse-FlashSpeed-Kernel, https://github.com/Reedo3/Muse_Attention_Decode | none | Starters and logs, nothing new. | — |
| https://github.com/msaroufim/openkernelchallenge-audit | not checked | Mark Saroufim (GPU MODE) shows the OKC judge closely follows GPU MODE reference-kernels / KernelBot: same Cantor-pairing seed mixing, exit code 112, the same 6 stats (`err = std/√runs`), `submission.py`, `generate_input` / `ref_kernel` / `check_implementation`. Notes that the rules don't promise to publish all submissions. The organizers acknowledge this lineage in the llms.txt Credits. | CONFIRMED (audit + credits) |

### Reddit / Hacker News / Discord mirrors
- HN: only the model launch thread, https://news.ycombinator.com/item?id=50107379 (921 points, nothing on kernels). No HN thread about the challenge found.
- Reddit: no challenge thread found via web search.
- Discord mirrors: none found. The SwarmHub bounty mirror (https://swarmhub.online) only restates the prize and dates.

### Leaderboard handles
Handles are GitHub logins (okc login uses GitHub). Board positions: MEASURED from the API; "screened" = the organizers' screening rerun value.

| handle | who (public profile) | board position | public posts about the challenge |
|---|---|---|---|
| pjmullin3 | GitHub "PJ", "uc berkeley data science. inference.", 0 public repos | #1 decode_layer 2.4029× (screened run 2.3744), #1 moe_w4a16 2.685, #1 attention 3.032 | none found. The X account PJMULLIN3 (8 posts) is probably someone else. |
| colinlikescode | GitHub "Colin", colin@colinsnyder.com, 8 repos | #1 bf16_proj 1.637; #2 decode 2.3797 (status: screened) | none found; no X account under this handle |
| Abarbir12 | not found on GitHub or X (renamed or deleted?) | not in the decode top 12 now | none |
| ericligit05 | GitHub: Pantheon Industries, LLM / robotics data; X @ericli_ | not in the decode top 12 now | none in his recent X posts |
| bomboclatdaru | GitHub "Daru", 0 repos | #6 decode 2.3104 (screening pending; screened 2.2376) | none |
| zzz0906 | Zhongzhu Zhou: GitHub bio says Senior Research Scientist @ Together AI, PhD USYD; X @ZhongzhuZhou (@zzz0906 is suspended) | #1 prefill 2.030; #8 decode 2.2872 (screened 2.2486) | none found |
| ZhimaoL | Zhimao Liu, cofounder logits.com / asksurf.ai, ex-Facebook/Google SWE | not checked per board | none found |

Current decode top 12 (MEASURED): pjmullin3 2.403, colinlikescode 2.380, abhishekgahlot2 2.347, mpeng19 2.343, mgpai22 2.324, bomboclatdaru 2.310, ntovas 2.300, zzz0906 2.287, PierreNowak 2.286, caoshiyi 2.281 (only 3 attempts), Aspect5 2.278, picsoulabs 2.269.
- The spread from #1 to #12 is 5.9 %; from #2 to #10 it is 4.1 %.

## 2. Techniques mentioned publicly
| technique | where | status |
|---|---|---|
| Fused split-KV attention in 2 launches (SGLang uses ~6) → 1.07×, then 1.48× after a profile-driven rebuild | infraax HYPOTHESES.md | CLAIM |
| Full-attention layers: treat the 2 KV heads as one 16-row wgmma problem → 1.484→1.689× | infraax | CLAIM |
| Verify at batch ≥16: BN=128 tiles / 3 stages / 4 warps → ×1.13–1.16 on the two weakest shapes | infraax | CLAIM |
| One fused FP8 E4M3 paged-attention kernel: QK-norm + RoPE + cache store + split-K + exact LSE merge + output norm; warp-specialised Gluon with cp.async, mbarrier rings and wgmma | operatorstack README | CLAIM |
| FA4-style exp2 split between MUFU and an FMA polynomial: −12 % / −21 %. The exp is only 7 % of the verify kernel and the FP8 convert 1–4 %. | infraax | CLAIM (negative) |
| NVFP4 decoded in registers via inline PTX and fed as the register A operand of the MMA. Tile-major, interleaved, gate/up-paired layouts built losslessly in `prepare()`. | operatorstack | CLAIM |
| Swap-AB weight streaming for small token counts, TMA from host-built descriptors | operatorstack | CLAIM |
| Split-K reduction inside a thread-block cluster through DSMEM, plus last-arriver reductions in a fixed order with release/acquire atomics (deterministic) | operatorstack | CLAIM |
| MoE: unified expert kernel at 3 CTAs/SM, staging activations once per CTA → +8–13 %; occupancy alone +1–3 % | infraax | CLAIM |
| Deeper cp.async ring in the MoE GEMM: −22 %. It costs residency (3→2 CTAs/SM). | infraax | CLAIM (negative) |
| Warp-specialised MoE GEMM (1 producer + 12 consumer warps): 0.82× of the plain kernel. Consumers top out at ≈2 TB/s; the ring alone runs at the old kernel's rate. | infraax | CLAIM (negative) |
| PDL with L2 prefetch of constant weights before `griddepcontrol.wait` | operatorstack (used); infraax: +2 µs light prefetch, −3.9 µs full prefetch from bandwidth congestion | CLAIM, mixed |
| Router and pooler side by side only if their smem lets them co-reside: the pooler's 147 KB/CTA blocked it; a 74 KB config gave 1.271→1.387 on decode_layer | infraax | CLAIM |
| bf16_proj: shape-specific WGMMA + TMA + cluster reductions; lossless BF16 packing with exact escape restoration for small m; pinned cuBLASLt algos for larger m; router as BF16 hi/lo | NathenFernandes README | CLAIM |
| Pinned cuBLASLt algorithms with bit-exact self-tests; launch-feature fallbacks resolved before graph capture | operatorstack | CLAIM |
| Tensor-core "WSTREAM" GEMV for BF16 projections: 0.2–2.5 TB/s vs 2.6–3.7 TB/s for SIMT GEMV | infraax | CLAIM (negative) |
| Triton GEMV configs for qkv_gate: ≤3 % vs cuBLAS over ~160 configs | infraax | CLAIM |
| Glue fusions in the layer (post-FFN norm into the unpooler, with or without a grid barrier): ≈0 | infraax | CLAIM (negative) |
| Single-launch megakernel: "slower, illegal or not buildable in the window" | infraax | CLAIM |
| Measurement-only check runs: time 10–40 variants inside the untimed `prepare()` so one check acts as a whole experiment | infraax, theluckystrike | CLAIM. Whether this is fully in the spirit of the rules is my SPECULATION; it uses check quota and doesn't touch timed calls. |
| Model-written Hopper performance predictions were off by 1.5–2×; predictions anchored on the judge's measured medians were within ~1 % | infraax LESSONS.md | CLAIM; matches our own experience |

No public posts found on stream-K for these shapes, or on a full-layer megakernel that works.

## 3. Organizer statements on judging (all CONFIRMED; source: https://openkernelchallenge.dev/llms.txt unless noted)
- **Nearby shapes:** "Final review reruns the top entries on the scored shapes and on nearby ones. Positions come from the scored shapes; an entry that's much slower on the nearby shapes gets a closer look."
- **Held-out reruns / medians:** "we'll read the top submissions ourselves and rerun them several times after the challenge ends (on held-out data too) … Final leaderboard positions will be based on the medians of these reruns. All leaderboard positions are provisional until that review is done."
- **Gaming:** "tamper with the timing or harness, do work outside the timed calls, cache or replay outputs, and compute at lower precision than the rules allow" → removal. Also: "submissions should follow the spirit of the challenge. We reserve the right to disqualify … at our discretion." `okc withdraw` exists for reward-hacky runs; the day's run is not refunded.
- **Precision rules:** weights stay NVFP4/BF16 (lossless compression OK). Router FP32 may run as a BF16 hi+lo pair with FP32 accumulation. Activations stay BF16. FP8 KV stays FP8. Queries may be rounded to FP8 E4M3, nothing coarser. No top-k, sparse or block-skipping attention; no skipping values by weight.
- **Graph capture:** no host sync; no allocations or control flow that depend on values; branching on shapes and `config` is fine.
- **Screening:** the leaderboard API has `screening` = screened / pending / under_review / final, and `screened_speedup` (it refers to docs/SCREENING.md; I couldn't fetch that page, it is a JS app).
- **Tolerances:** no numeric tolerance published beyond "checked against a reference on fresh inputs". The exact checks are in each problem's `checks.py` from `okc init`, which you already have.
- **Test vs scored inputs** (https://openkernelchallenge.dev/problems/muse_attention_decode): KV page size is 1 in scored cases and 64 in most tests; cache scales are 1 when scored and 1/64 in some tests. MoE routings follow skewed real-router popularity and make this GPU the busiest one.
- **Prizes:** "The kernel leaderboards carry no prizes." $100k goes to the serving track (1st $50k plus a signed H200, $30k, $10k, $3k, $2k, 6th–10th $1k). The top 50 on the overall kernel board at close get serving-queue priority. Kernel track: Oct 22 11:00 PT – Nov 4 23:59 PT. Serving: Nov 5 12:00 PT – Nov 19 23:59 PT, on SGLang a55ab7d5 with the DFlash drafter, 1 submit + 3 checks/day, TTFT ≤ 2× stock.
- **Limits:** 10 submits + 20 checks per problem per day, reset at 00:00 UTC (= 01:00 CET). API rate limit: 6/min per token, 10/min per account.
- **Judge lineage:** adapted from GPU MODE reference-kernels / kernelbot `eval.py`, under the "June 9 Researcher Reciprocity License", which is not MIT/Apache/BSD, so ideas only.

### Screening vs board, measured from the API (top 50 per board; rows that carry a `screened_speedup`)
Note that `screened_speedup` can come from a different run of the same team than the row's board run, so this is approximate.

| problem | n | median screened/board | min | max |
|---|---|---|---|---|
| decode_layer | 10 | 0.9859 | 0.9685 | 0.9957 |
| moe_w4a16 | 13 | 0.9763 | 0.9328 | 1.0000 |
| attention_decode | 10 | 0.9736 | 0.8644 | 0.9920 |
| bf16_proj | 6 | 0.9934 | 0.9870 | 0.9975 |
| prefill_layer | 8 | 0.9787 | 0.9032 | 0.9897 |

SPECULATION: board numbers at the top are probably best-of-attempts and run ~1.5 % high on decode_layer versus reruns. Example: the 2.403 vs 2.380 gap between #1 and #2 (1.0 %) is smaller than that drop. With final ranks set by rerun medians, low variance and robustness matter about as much as the last 1 %.

## 4. SGLang PRs / issues
| link | summary | status |
|---|---|---|
| https://github.com/sgl-project/sglang/pull/36557 | "MiniMax-M3: Triton split-K router GEMV with in-kernel split-K fixup" by zcnrex, opened 2026-08-26, **closed unmerged** 2026-09-08. Skinny router GEMV (`[M,K]` bf16 × `[N,K]`, N≈128, M≤64) as Triton split-K. **The last CTA to finish an (n-block, row-tile) reduces all SPLIT_K partials and resets its counter slot to 0 on the way out**, so the scratch stays reusable with no zero-init launch and no separate reduce launch. Per-M-bucket configs (BLOCK_K 512; BLOCK_M==1 path uses `tl.sum`, not `tl.dot`); falls back to torch.mm. Targets gfx950 (MI350X), where each extra launch costs ~2 µs. SGLang is Apache-2.0, so the code may be reused with attribution. | CONFIRMED (PR text). The perf numbers are CLAIM, and on AMD, not H200. |
| (no other relevant SGLang PRs searched in depth) | — | — |

## 5. Top 5 leads
1. **Nearby shapes and held-out reruns decide the final order, not the board.** Rules: rerun medians, nearby shapes, a "closer look" for entries that are much slower there. Tests already use page_size 64 and scale 1/64. Action: run our candidates through a CPU/GPU-free shape-generality review (page_size ≠ 1, scales ≠ 1, batch and ctx neighbours) before the last submits. Avoid fast paths that only hit the exact scored shapes. CONFIRMED rule; the action is my SPECULATION.
2. **The top of decode_layer sits inside rerun noise.** #1–#10 span 4.1 % from #2 (#1 is 1.0 % ahead of #2), and screened values average −1.4 % vs board (n=10, MEASURED). For final rank, a lower-variance kernel and a robust median count as much as a +0.5 % peak. This also supports reading A/B with abstat_v2's per-shape A/A.
3. **PR #36557's self-resetting last-CTA split-K fixup** (Apache-2.0). No zero-fill and no reduce launch. Directly applicable to the router/pooler GEMV and any split-K in bf16_proj, the MoE tail or decode_layer glue. It matches the "last-arriver, fixed-order, release/acquire" pattern bigboateng lists. Deterministic order also helps correctness reruns.
4. **bigboateng's technique list** (MIT, mid-board): NVFP4 register-A-operand decode, swap-AB small-m streaming, cluster/DSMEM split-K, PDL plus L2 weight prefetch before the wait. Mostly known to us; useful as a checklist for what mid-board teams already do. They are only at 1.73× on decode, so the leaders do something structurally different (infraax says the same).
5. **infraax's negative results** (Apache-2.0) save judge runs. Specifically:
   - Warp-specialised MoE rings did not beat a plain streaming kernel at these M.
   - The FA4 exp split loses.
   - Full L2 prefetch before PDL congests bandwidth.
   - Tensor-core GEMV loses to SIMT GEMV for bf16_proj.
   - Glue fusions ≈ 0.

   Their wins are worth checking against ours: router/pooler smem co-residency (+9 % on decode_layer), and BN128 verify tiles at b≥16.

Not found: any public post or write-up by pjmullin3, colinlikescode, bomboclatdaru, zzz0906, ZhimaoL, ericligit05 or Abarbir12 about their kernels, and no Discord mirrors.
