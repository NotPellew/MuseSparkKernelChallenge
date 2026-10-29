# X survey: @vikramcantsingh (Vikram Singh)

Date: 2026-10-29. Read-only. No follows, likes, replies, DMs, posts, GPU jobs, `okc` commands, or git writes. No code was downloaded or run.

Access: public posts via X search, thread fetch, and the public image CDN. Snapshot of his posts ends at 2026-10-29 05:52 UTC; replies on the main thread were read through 06:18 UTC. Nothing newer than that is in this note. GitHub metadata was read from the public API only.

## Who he appears to be

A **new competitor on the bf16 board**, not an organizer and not a public kernel researcher.

- X: [Vikram Singh @vikramcantsingh](https://x.com/vikramcantsingh), user id 1496677396002467840. Bio, verbatim: "ventures @galaxyhq, prev: president @pennblockchain, analyst @portalventures | opinions are my own." About 1.9k followers. Blue check.
- The screenshots are the logged-in OKC row **vikram14s** ("← you"). He is posting his own board position.
- [github.com/vikramcantsingh](https://github.com/vikramcantsingh) exists (created 2025-08-02) and has **0 public repos**.
- [github.com/vikram14s](https://github.com/vikram14s) is a different display name, "Vikramaditya Singh" (created 2019-12-22). Its seven public repos are crypto workshops and SDKs (Aleo, Hyperliquid, payments). None are CUDA, Triton, or OKC. The shared login string is not proof it is the same person. Do not treat that tree as his kernel source.
- Organizer posts in this window are Daniel Gross's launch and Justin Wang's harness replies. This account is not in that set.

A full-history keyword search for kernel / CUDA / Hopper / H100 / H200 / MoE / GEMM / wgmma / TMA / mbarrier / quantization / megakernel / Muse returned two hits: the 2026-10-29 OKC thread below, and a 2024 joke about restarting a Colab notebook kernel ([status/1780521033688027628](https://x.com/vikramcantsingh/status/1780521033688027628), 2024-04-17). No wgmma, TMA, mbarrier, PDL, cluster, megakernel, W4A16, NVFP4, or decode-attention posts.

## Ranked for decode-layer score

None of these is a kernel change. Expected effect on `muse_decode_layer` from everything he published: **none disclosed**.

### 1. Do not port anything from this account

No mechanism, no repo, no gist, no paper, no kernel listing. The only scored number is standalone `muse_bf16_proj`. That board does not set overall rank. He never posts a decode-layer, MoE, attention, or prefill row.

The bf16 number he does show, **1.572× / 3,073.9 µs**, sits inside the band this repo already mapped (top 20 about 1.55–1.64×; public MIT ceiling we have actually read is Nathen Fernandes v18 at 1.5186×). It does not tell us how the 1.637× leader is built, and it does not add an operand-ownership, glue, or fusion idea beyond `dev/research/ext_survey/MERGED_2026-10-29.md` items B2/B3.

**Stack:** none. **License:** nothing to reuse.

### 2. His #20 → #16 step is inside judge noise

Use this as a fresh public picture of the packed bf16 band, not as a target to chase.

| when (UTC) | post | row | time | speedup | attempts |
|---|---|---|---|---:|---:|
| 2026-10-29 01:32 | [2115617677582467083](https://x.com/vikramcantsingh/status/2115617677582467083) | #20 vikram14s | 3,080.7 µs | 1.568× | 5 |
| 2026-10-29 03:02 | [2115640348605080019](https://x.com/vikramcantsingh/status/2115640348605080019) | #16 vikram14s | 3,073.9 µs | 1.572× | 6 |

One extra attempt, **6.8 µs, 0.22%**. On the later shot, ranks 12–20 span 3,064.5–3,079.6 µs (**15 µs, 0.5%**). `TASK.md` says the judge's 95% interval is at least ±1.5%. Our bf16 gate is 1.0% and N≥2 (`dev/kb/README.md`). The rank swap is not a distinguishable kernel win.

The board is `muse_bf16_proj`. The shots show SGLang reference **4,830.8 µs** and #1 **colinlikescode 2,951.5 µs, 1.637×, 16 attempts**, which matches our recorded baseline and leader (`dev/r12/NOTES.md`, `dev/research/BF16_PUBLIC_RECIPE_2026-10-27.md`). 4,830.8 / 3,080.7 = 1.568 and 4,830.8 / 3,073.9 = 1.572, so the time and speedup columns agree. The problem title is cropped out of the images; the identity is from that match, not from a live `okc leaderboard` refetch (none was run).

**Stack:** judge methodology / noise, and only as a caution on the bf16 component. **CLAIMED vs checked:** the two rows are read off his screenshots. The live board was not re-queried.

### 3. "Verifiable loops" plus Modal's free credits explain the climb he claims, and explain nothing about the kernel

Quote, [status/2115640348605080019](https://x.com/vikramcantsingh/status/2115640348605080019), 2026-10-29 03:02 UTC:

> less than an hour since the last submission that got me to #20 → now #16
>
> was literally #994 on my first try 24 hours ago
>
> verifiable loops are all you need

Quote, [status/2115650273364611286](https://x.com/vikramcantsingh/status/2115650273364611286), 2026-10-29 03:41 UTC:

> s/o @modal for the free $30 in monthly compute, still haven't crossed the free limit yet

The attached Modal billing shot (cycle Oct 1–Oct 31 2026) shows ephemeral apps **$26.54**, usage breakdown **$26.42**, and **$26.33 in credits / $0 of $30 in charges**. He does not name the GPU, the SKU, the number of runs, or a harness. The $26 is October ephemeral spend, associated with the rank post only by the quote-tweet. It is compatible with a short local-verify loop and a handful of judged submits (the shot shows 6 attempts, not hundreds).

We already do that loop (`okc check`, paired ratios, the noise ledger). Nothing here is a new procedure.

**#994 is CLAIMED.** It is not in either screenshot. Six attempts is compatible with a short history and does not prove the start rank. "Less than an hour" is his description of the submit gap; the two posts are 90 minutes apart.

A reply asked him for a guide ([status/2115682617882480734](https://x.com/Fenil_TW/status/2115682617882480734)). As of 06:18 UTC he had not answered. His only later post is "since posting this:" with no further text and no media in the API ([status/2115683253285970220](https://x.com/vikramcantsingh/status/2115683253285970220), 05:52 UTC). Do not infer a rank past #16.

**Stack:** workflow only. **License:** no code.

### 4. Where 1.572× sits against our recorded bf16 numbers

Not a reason to change decode glue.

| source | speedup | time vs 4,830.8 µs baseline | status |
|---|---:|---:|---|
| vikram14s screenshot, 03:02 UTC | 1.572× | 3,073.9 µs | his post; not our measurement |
| colinlikescode, same shot | 1.637× | 2,951.5 µs | same; also our 2026-10-27 board note |
| our board row `9a6aabaa811e487f` | 1.3763× | 3,509.87 µs | scored 2026-10-27, `dev/kb/bf16_proj.md` |
| r13 hybrid lab / exact check | 1.5153× / 1.5286× | — | leading candidate, not the board row; MIT v18 hybrid |

He is ~4% behind the bf16 leader (122 µs) and ahead of our recorded board row. The gap from r13's exact check to his screenshot is on the order of a few percent on **this problem only**. Closing it still needs a mechanism, which this account does not provide. Decode-layer time is dominated by attention and MoE plus glue; a standalone projection rank does not move that geomean by itself.

**Stack:** sk2 / bf16 projections, as a scoreboard fact only.

## Full list

### A. The OKC posts (all of them)

1. [status/2115617677582467083](https://x.com/vikramcantsingh/status/2115617677582467083), 2026-10-29 01:32 UTC. Quote of Daniel Gross, 2026-10-22: "We're launching a $100,000 challenge to see who can make Muse Spark run fastest: https://openkernelchallenge.dev/". His text: "learned what a kernel is last night". Image is the #20 bf16 shot above (1,243 more rows under the visible 20, so on the order of 1,260 ranked). ~330 likes. **CLAIMED** autobiography. Screenshot row is checked against the image.

2. The #16 post in item 3 above. Image: 1,247 more rows. Same leader line. Attempts on his row went 5 → 6. Between the two shots, naklecha's attempt count went 5 → 6; the rest of the visible top is the same names. The board was live and the pack barely moved.

3. The Modal post in item 3 above.

4. "since posting this:" only. No mechanism, no new number in the text the API returned.

Replies on the thread add no technique from him. Lee Penkman pointed at his own already-surveyed repo (`lee101/openkernels`, Apache-2.0 in our license notes; his published bf16 is ~1.15×, far below 1.572×). Vikram did not endorse it. @sidcodes said "Yo I'm in this screenshot" and is not a visible top-20 name.

A one-character mark (S, P, or F) sits between name and time for many rows. vikram14s has none. Examples on the 03:02 shot: colinlikescode S, schrepa P, mishravikas F, olety P. `NOTES.md` says the leaderboard API carries `screening` values screened / pending / under_review for roughly the top 25. S and P match the first letters of screened and pending. **F is visible and not defined in that note.** This pass did not call the API. Do not treat his blank cell as a screening result.

Visible top of the 03:02 shot, for the record (read from the image, not re-fetched):

| # | name | mark | time | speedup | attempts |
|---:|---|---|---:|---:|---:|
| 1 | colinlikescode | S | 2,951.5 µs | 1.637× | 16 |
| 2 | tjiang-fair |  | 2,951.6 µs | 1.637× | 14 |
| 3 | jkbpvsc | S | 3,032.0 µs | 1.593× | 4 |
| 4 | naklecha | S | 3,036.6 µs | 1.591× | 6 |
| 5 | harshagundala | S | 3,038.4 µs | 1.590× | 6 |
| 6 | zzz0906 |  | 3,039.5 µs | 1.589× | 22 |
| 7 | sudodaksh | S | 3,039.6 µs | 1.589× | 19 |
| 8 | schrepa | P | 3,042.9 µs | 1.588× | 1 |
| 9 | mishravikas | F | 3,050.1 µs | 1.584× | 23 |
| 10 | pjmullin3 | S | 3,050.5 µs | 1.584× | 23 |
| 11 | olety | P | 3,053.5 µs | 1.582× | 44 |
| 12 | 0daycloud | S | 3,064.5 µs | 1.576× | 16 |
| 13 | ZhimaoL | P | 3,065.6 µs | 1.576× | 23 |
| 14 | CapCap | P | 3,071.3 µs | 1.573× | 7 |
| 15 | mdzor | P | 3,073.4 µs | 1.572× | 24 |
| 16 | vikram14s |  | 3,073.9 µs | 1.572× | 6 |

#1 and #2 are 0.1 µs apart at the same displayed 1.637×. That is the same noise point as item 2.

### B. July 2026 inference-economics article (not a kernel source)

[status/2082131671101354139](https://x.com/vikramcantsingh/status/2082131671101354139), 2026-07-28, links an X article. He reposted the thesis on 2026-10-24 and 2026-10-25 as "Inference providers = market makers". The body is a market-structure note (OpenRouter, GPU-hour futures, Galaxy portfolio companies). The only technical passage is a list of serving levers, all **CLAIMED**, with no code and no Hopper recipe:

> Quantization (FP8 → FP4/INT4): Decoding a token is memory-bandwidth-bound: every output token requires streaming the model's active weights from HBM. Quantization (using FP4 vs FP8) halves the bytes per weight and halves the bandwidth used. FP4 yields 1.8× over FP8 in production

He also claims, in the same piece: prefix-cache reuse "takes roughly 10× off the GPU bill"; speculative decoding; prefill/decode disaggregation "10–30%" and "up to 4.4× per GPU for large MoE models on rack-scale systems"; expert parallel across 32–144 GPUs with "1.5–2.5×" from load balancing. These are multi-GPU serving claims. The OKC kernel problems are one H200. FP4/INT4 requant of BF16 weights is outside our precision rules. **Ideas only, and mostly out of scope.** No license because there is no code.

### C. Absent, after search

- No posts on wgmma, TMA, mbarrier, PDL, clusters, megakernels, W4A16, NVFP4 dequant, decode attention, small-M GEMV, or CUDA graphs.
- No linked kernel repo, blog, paper, gist, or talk.
- No decode-layer rank. Overall rank is the decode_layer board; he has not shown one.
- Empty GitHub under the X login. The `vikram14s` GitHub user, if it is even him, has no kernel files. `hyperliquid-python-sdk` there is MIT and is a trading SDK, not usable for this stack.

## License

No kernel code was linked. Nothing to attribute. Public-code policy does not come into play. If a `vikram14s` kernel repo appears later, read its LICENSE before any reuse; this survey found none.
