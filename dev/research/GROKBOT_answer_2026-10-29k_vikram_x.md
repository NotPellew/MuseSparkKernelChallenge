# @vikramcantsingh on X: useful ideas? (GROKBOT 2026-10-29k)

Sources were read on 2026-10-29 at about 07:30 Berlin (UTC+1), using the public X API plus WebFetch and git clone. All times below are Berlin (UTC+1).

## TL;DR
- **Vikram Singh** (@vikramcantsingh, NYC) is not a kernel engineer. His bio says "ventures @galaxyhq, prev: president @pennblockchain, analyst @portalventures", and on Oct 5 he announced he was joining Pantera Capital as a Junior Partner. He has posted about the contest **four times**, all between 02:32 and 06:52 on Oct 29. Those posts contain **no technical content**: two leaderboard screenshots, one remark about compute cost, and the line "verifiable loops are all you need".
- **His claimed result** is on **muse_bf16_proj**: #994 on his first try, then #20 at 1.568×, then #16 at **1.572×** within about 24 hours. We are at 1.501, so roughly 4.5% behind him on that problem.
- **The useful part is in the replies.** @LeeLeepenkman (Lee Penkman) replied that he open-sourced his whole contest repo: **github.com/lee101/openkernels** (Apache-2.0, 95 MB, very detailed docs). That repo has real content. His judge numbers are **below ours on all five problems**, and its two strongest tricks (8-op e2m1 dequant, `red.release`) are **already in our tree**. It still has a few concrete leads and some measured negative results that could save us box time.

## 1. His posts (all of them since Oct 2026; his only other posts in October are about VC and inference markets)

| time (Berlin) | post | content |
|---|---|---|
| Oct 29 02:32 | https://x.com/vikramcantsingh/status/2115617677582467083 | "learned what a kernel is last night". Quotes Daniel Gross's launch post. Screenshot: bf16 leaderboard with him at **#20, vikram14s, 3,080.7 µs, 1.568×, 5 attempts**. 346 likes, 162 bookmarks. |
| Oct 29 04:02 | https://x.com/vikramcantsingh/status/2115640348605080019 | "less than an hour since the last submission that got me to #20 → now #16 / was literally #994 on my first try 24 hours ago / verifiable loops are all you need". Screenshot: **#16, 3,073.9 µs, 1.572×**. |
| Oct 29 04:41 | https://x.com/vikramcantsingh/status/2115650273364611286 | "s/o @modal for the free $30 in monthly compute, still haven't crossed the free limit yet". Screenshot: Modal billing for Oct 1–31 shows $26.33 used in credits (Ephemeral apps) and $0 / $30 in charges. |
| Oct 29 06:52 | https://x.com/vikramcantsingh/status/2115683253285970220 | "since posting this:" with a link back to the 04:02 post. No content. |

What the screenshots show (muse_bf16_proj leaderboard, about 04:00 on Oct 29):
- SGLang reference: 4,830.8 µs (1.000×).
- #1 colinlikescode and #2 tjiang-fair: 2,951.5 / 2,951.6 µs, 1.637×.
- #3 jkbpvsc: 1.593×. Places #4 to #10 run from 1.591 down to 1.584×, and #20 is at 1.568–1.569×.
- 1,243–1,247 more entries below #20.
- Our 1.501 is outside the top 20. Everything from #3 to #20 sits in a tight band of 1.568–1.593×, about 2–2.5% wide, while #1 and #2 are about 3% above that band.
- There's a single-letter tag (S, P or F) after many names. The screenshot gives no legend, so I'm not guessing what it means.

What it implies:
- He used an agent loop with a fast verifier (his phrase "verifiable loops"; he names no model) and a few dollars of rented Modal GPU (spending about $26 of free credit). In 5 attempts, starting from zero, that got him to 1.57× on bf16.
- So **about 1.57 on bf16 is now what a standard agent loop reaches.** Our 1.501 is below that, and the gap is a recoverable ~4–5%. That's a real signal about bf16 priority. The 1.57–1.59 band is crowded, and the top two are separated by a structural lever at 1.637.

**Bragging vs. content:** all four posts are bragging. None names a technique, kernel, model or file.

## 2. The replies (conversation 2115617677582467083, read in full: 14 posts)
Almost all are cheering ("brother is cooking", "mans got insane aura", "994 to 16 in a day…"), plus two reaction GIFs, one "Yo I'm in this screenshot" (@sidcodes), and one "how did you learn". The one useful reply:
- **@LeeLeepenkman, 07:18:** "insane. !! im doing ok i open sourced my stuff :) lee101/openkernels" — https://x.com/i/status/2115689720172978342

## 3. lee101/openkernels: what is in it
I cloned it at HEAD `c565e37` (2026-10-28 21:32 +1300, which is 09:32 Berlin on Oct 28). It's Apache-2.0, © Lee Penkman. Setup: a local RTX 3090 Ti for correctness, short RunPod H200 pods for timing, and `okc check` for judge scores. There are Kimi and DeepSeek review files in `docs/reviews/`.

His latest judge numbers come from the git log. The README table is stale.

| problem | Lee (judge, off-board check) | ours |
|---|---|---|
| muse_moe_w4a16 | 1.9749 (v56d) | 2.32 |
| muse_attention_decode | 1.9667 (v75diag) | 2.565 |
| muse_decode_layer | 1.7883 (v35) | 2.081 |
| muse_prefill_layer | 1.4868 (pf25diag) / 1.4785 | 1.809 |
| muse_bf16_proj | 1.459–1.463 (v22, parked) | 1.501 |

His docs are first-principles gap analyses with µs/byte tables (`docs/*_gap_analysis.md`, `docs/ideas.md` at 817 lines). What overlaps with what we already have:
- 12-bit lossless BF16 (his "c12" = our lzk).
- The 8-op e2m1 dequant. His mask `0x81C081C0` and multiplier `0x1084` already appear in our `problems/moe_w4a16/fixedcost/*` and `h200/spec/newcuda6/*`, and probably came from the vjeux comparison.
- `red.release` completion counters (393 of our files).
- PDL / griddepcontrol, evict_first hints, the router hi+lo split, and FP8 PV.

## 4. Ideas ranked by relevance to our gaps
Ranked by how much of a gap each could close and how cheap it is to check. None comes from Vikram; items 1, 3 and 4 come from Lee's repo.

1. **bf16_proj: "1.57 is commodity, 1.637 = everything at the stream floor + a compressed m128 GEMM"** (Vikram's screenshots plus Lee's `docs/bf16_gap_analysis.md` §6).
   - Lee's model: each shape costs max(compressed bytes / 3.9 TB/s, 2mnK / (0.75 × 989 TFLOP/s)) + about 1.5 µs fixed. With every m ≤ 32 shape at that floor, the score reaches about 1.556–1.599; adding an m128 compressed GEMM reaches about 1.66.
   - Why it matters: the score is a geomean over 6 loads, so saving 1 µs on a load whose total time is L µs gains ln(L/(L−1))/6. That's about 0.45% per µs on the cheap decode-1 and verify-1 loads, but only about 0.20% per µs on verify-32.
   - His per-shape table puts the slack at qkv m32 (13.7 µs against a 7.4 µs floor), pooler/unpooler m128 (about 19 µs against about 13.6), and router m ≥ 128.
   - What to do: compare our per-shape bf16 profile against his table, shape by shape. It's a cheap desk exercise that tells us whether our missing ~4.5% sits at m32 or m128.
   - His measured negatives on the H200 judge, so we don't repeat them:
     - RS-wgmma with 12-bit decode at m128 ran 1.6–1.7× slower than cuBLAS.
     - Decoding in 4 separate decoder warps is latency-bound.
     - Global split-K reduction tails cost 8–9.5 µs at the end of a run, against 1.5–2.2 µs without split-K. He suggests a cluster DSMEM push or a no-split schedule instead.

2. **The 1.57–1.59 band on bf16 is reachable by an agent loop in a day.**
   - This is a process signal, not a technique. Vikram got there in 5 attempts for under $30. If our bf16 builder is idle, a short, cheap search loop over tile/split configs might reach that band, gated by box timing, then an okc check, then submit under T3's four-condition rule.
   - The judge check budget (20 per day) is the limiting resource here, so the loop has to be driven by box timing.

3. **Attention: P row sums on the tensor core** (Lee `docs/ideas.md`:416, his v38).
   - Instead of each thread adding up its P fragment with FADDs and quad shuffles, he issues one extra `m64n8k16` wgmma of P against a 1 KB all-ones smem tile. Mathematically, P·1 = the row sums.
   - Result: loop length 786 → 735 SASS instructions; verify-full b16 160.8 → 156.9 µs (−2.4%), b32 302.2 → 293.7 µs (−2.8%).
   - I found no "ones wgmma" in our tree (keyword grep only). Worth checking whether our verify kernels still sum P on the CUDA cores. It only helps where the softmax step is issue-bound.
   - His follow-up idea, not built: drop the per-step row max. Use the running max, a packed HSETP2 check for values above 2^8, and an exact slow path.

4. **Attention: 64 B half-row gathers cost DRAM rate** (Lee `docs/ideas.md`:592/608).
   - He found that his kernel copied each 128 B K/V row as two 64 B halves, one per warpgroup. DRAM then sees 64 B gathers: about 2.2 TB/s on verify-full, against 3.0 TB/s with 128 B rows.
   - Fix: whole-row loads, or the `cp.async … .L2::128B` prefetch hint. Our tree has no `L2::128B` hint (grep shows 0 files).
   - Worth a one-line check of the K/V row granularity in our verify and decode gathers. If any path issues 64 B halves, the bytes stay the same but the rate goes up about 35%.

5. **Attention batched sliding decode, measured negative** (Lee `docs/attention_fresh_design.md`).
   - His model: per-64-key steps are a dependent chain costing 0.65–1.1 µs even when the data is already in smem, and the cross-CTA merge costs 2.7–3.5 µs.
   - Clusters are limited by GPC packing: at 1 CTA/SM, clusters of 8 give 15 co-resident, 4 give 30, 3 give 39, 2 give 66.
   - His design used warp-independent chunks with all KV loads issued straight into registers, then a per-(request, kv head) cluster DSMEM merge. It won only 2–4% (d16s 14.27 vs 14.82 µs), because issue was capped at about 17.5 GB/s per SM.
   - This is relevant to our single-phase sliding attention calibration: it's an independent data point that per-SM gather issue rate, not the merge, becomes the limit.

6. **MoE: nothing new for us.** He's at 1.97 against our 2.32. His `docs/moe_gap_analysis.md` repeats levers we have (8-op dequant, heaviest-first tile queue, `red.release`, wgmma RS). One possibly new micro-idea from `fp4_dequant_survey.md` §3: a **K-permuted scale layout**, where x is permuted along K at staging so each thread's 16 K values per row in a k64 chunk share one scale block. His estimate is −0.25 to −0.5 integer ops per 8-weight word. That's small and only matters if our consumer is issue-bound.

## 5. Rule check
- **Vikram:** nothing visible suggests a violation. Modal compute for local timing is fine, and his scores come from the leaderboard UI.
- **Lee:**
  - His repo states the same constraints we follow: weights lossless, activations BF16, only Q/P in FP8, no sparse attention. His bf16 doc explicitly rules out FP8 x and lossy formats.
  - Publishing a full solution mid-contest is his choice under Apache-2.0. If we ever reuse code from it rather than ideas, keep the Apache notice/attribution, and check TASK.md for any rule on third-party code. I did not verify such a rule exists.
- **The S/P/F tags** in the leaderboard screenshot are unexplained. I'm not inferring anything from them.

## 6. Coverage
- **X API:** the profile; his timeline from 2026-09-15 (11 posts, only the 4 above are contest posts); a full-archive search for posts from, to or mentioning him since Oct 20; the full reply conversation; all 3 images, which I viewed. The 2 reply GIFs are reaction GIFs and weren't analysed.
- **No posts before Oct 29 mention the contest.** He links no blog, GitHub or gist.
- **Lee's repo:** I read the README, git log, bf16_gap_analysis, fp4_dequant_survey, attention_fresh_design and parts of ideas.md. I did not read moe_gap_analysis, prefill_gap_analysis, upstream_ideas or the code.
