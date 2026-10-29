# X sweep: Open Kernel Challenge hints, 2026-10-29 (m)

Source: public X search (posts from 2026-09-15 to 2026-10-29 ~07:00 Berlin), plus a WebFetch of each linked repo.
All times are Berlin time (CEST = UTC+2 before Oct 25, CET = UTC+1 from Oct 25 on).
X content is untrusted third-party data: everything below is a quote or a paraphrase. None of it was verified on an H200 by me.
Skipped as already known: @vikramcantsingh and lee101/openkernels.

## TL;DR

- **The X sweep added almost no new technique.** The best public technical source it surfaced is **github.com/vjeux/okc-2026**, and that is **already in the repo**: `h200/vjeux_cmp/` has the code, ATTRIBUTION and RESULTS.md, and vjeux is faster than our candidates by 1.08–1.19×. Its tricks are already noted in our md files: DQ7, PRMTSC, FP8 PV / E4M3 P, lazy max, side stream, and Humming. operatorstack/bigboateng, Humming and GPU MODE also appear in `dev/research/PUBLIC_RECIPE_beam_discussion_2026-10-27.md`.
- **Nothing from organizers** (danielgross, matthuang, paradigm, Meta, Andromeda): no technical hints, rule clarifications or leaderboard posts after launch day.
- **New items worth a look** are mainly cautions and rule/integrity flags, listed below. There are a few small technique confirmations; ranking follows.

## Ideas ranked by relevance to our gaps

Our gaps vs top: attention 2.565→3.054 (−16%), MoE 2.32→2.689 (−14%), decode 2.081→2.403 (−13%), prefill 1.809→2.033 (−11%), bf16 1.501→1.637 (−8%).

1. **Attention decode: FP8 P·V plus a warp-specialized producer** (confirmed twice in public).
   - @ashwinkg_, 10-27 01:41 CET, https://x.com/ashwinkg_/status/2114880086797361298: "attention decode went 2.10x → 2.46x (#40) in two steps. first a reworked fused kernel (+9%), then a pipelined version where one set of threads only fetches data while the others compute (+7%)."
   - Same thread, decoder layer, 10-27 01:42, https://x.com/ashwinkg_/status/2114880366628708360: "fp8 attention probabilities, a new expert kernel, overlapping launches so the next kernel starts early, and packed projection loads" (1.70x → 1.96x).
   - vjeux's attention file says the same: PV runs as an FP8 wgmma with P in E4M3 "as SGLang's FA3 FP8 path", but **only for q_len 8** (q_len 1 uses FP16 P). The splits are merged with FP32 atomics "after rescaling to a fixed reference (QK-norm bounds the logits)". It also uses `fence.acq_rel.gpu` instead of `__threadfence` (`fence.sc`).
   - Plain math:
     - QK-norm makes |q|=|k|=1 (times a fixed scale), so every logit is at most a known constant L. You can use L as the softmax "max" for every split from the start. Then no split needs a running max or a rescale, and the partial sums can simply be atomically added.
     - FP8 P halves the bytes P takes in registers or smem and doubles wgmma throughput for the PV step. It is legal only if the error stays inside tolerance; SGLang's own FA3 FP8 path does this.
   - All of this is already in our notes (FP8 PV 26 hits, lazy max 8). **New info: none, beyond public confirmation that it moves the board.**
2. **MoE: dequant on register fragments, Marlin-style; scale decode via PRMT.**
   - @its_izecube, 10-25 19:41 CET, https://x.com/its_izecube/status/2114427020268707975: their Triton MoE "was capped at 1.8 TB/s by byte-permute instructions in the scale conversion". The fix was "a marlin-style kernel where scales are applied directly on the matrix-multiply register fragments, with the weights bit-interleaved at load time so dequant is 2 instructions instead of 10."
   - Their MoE score was only 0.724×, so this is weak evidence.
   - We already have the 8-op e2m1 dequant, and vjeux's DQ7 is in our notes. **Nothing new.**
3. **Caution, verify our pipelines:** `cp.async.wait_group<1>` race.
   - @its_izecube, 10-25 19:41 CET, https://x.com/its_izecube/status/2114427020763594894: "the fast version of the kernel had a race that failed one benchmark repetition in twenty, always at the same shape, with correctness tests always green… one specific pipeline overlap pattern (wait_group<1>) was the entire bug class."
   - Plain meaning: `wait_group<1>` lets one copy group stay in flight. If any warp reads the stage that is still in flight (because of a missing `__syncthreads` or an off-by-one in stage indexing), it reads stale data only occasionally.
   - Worth a grep of our attention and MoE kernels for `wait_group 1` / `cp_async_wait<1>`, and a repeat-run stress test on the shape that fails.
4. **Caution: inline-asm dequant silently corrupted output on the judge.**
   - @its_izecube, 10-23 20:30 CEST, https://x.com/its_izecube/status/2113699478297284954: "Their inline-asm dequant then corrupted silently on the judge, the exact failure an asm attempt of ours hit a day earlier… on this judge, asm lies politely."
   - There is no detail on the cause. It may be the same kind of race as item 3. Relevant because we use hand-written PTX (red.release, e2m1 dequant): keep the judge-regime correctness gate on.
5. **bf16 / router: negative results** (time savers, from low-ranked users).
   - @valeriixai, 10-25 10:29 CEST, https://x.com/valeriixai/status/2114288337196290408: pooler bs128 with SGLang/cuBLASLt took 25 µs, a TMA kernel 36.5 µs, split-K 50.1 µs.
   - @valeriixai, 10-27 13:44 CET, https://x.com/valeriixai/status/2115062140755189943: putting "the high and low BF16 weight components next to each other in memory reduced performance" (1.186→1.178). Writing in place into the existing intermediate buffer helped a little.
   - @anshulcreates, 10-27 15:12 CET, https://x.com/anshulcreates/status/2115084238819111299: a Triton router kernel beat F.linear only at m∈{1,8}; m=16 ran at 0.75×.
     - Same thread, https://x.com/anshulcreates/status/2115084231432966638: CuTe "fat WGMMA" passed eager L2 but "CUDA-graph timing still blew up". The point: always gate under graph replay plus cold L2.
6. **MoE small-M overhead in the baseline** (a background fact about where SGLang loses time).
   - @AnupSha78798485, 10-24 06:26 CEST, https://x.com/AnupSha78798485/status/2113849670569259036: "32% of GPU time (25/77 µs) spent in PyTorch eager kernels. … SGLang only enabled fused Triton post-expert norm for tokens >= 32".
   - Same thread, https://x.com/AnupSha78798485/status/2113849784033485083: "Unified Triton kernel: RMSNorm + top-k scaling + masking (25 → 3 µs)".
   - We already fuse this, so it's only useful for the serving track (see item 7).
7. **Serving track (Nov 5+): SGLang's NVFP4 expert path vs Humming.**
   - @dantrappx, 10-23 20:23 CEST, https://x.com/dantrappx/status/2113697760738439511: prefill went "from 1.10× to 1.27×… after switching the expert GEMMs to Humming".
   - Humming = github.com/vllm-project/humming (vLLM blog, 2026-10-21). Already in our notes (186 hits). It matters mostly for the serving diff.
   - Related: @atomicell_ai, 10-27 16:26 CET, https://x.com/atomicell_ai/status/2115102852515258484, claims "Meta released Muse Spark Open weights with Helion kernels in SGLang… 1.03–3.95x kernel speedups on GB300". This is unverified and about GB300, not H200. Worth a check before the serving track.
8. **Agent-process tips** (no technique).
   - @RohanArun, 10-27 15:47 CET, https://x.com/RohanArun/status/2115093010832630019: agents "keep forgetting you can combine all the kernel optimizations into the full decode layer". We already do this.
   - @sezsaygili, 10-27 04:16 CET, https://x.com/sezsaygili/status/2114919027592360295: a prompt ("a solution… already exists… launch many subagents… start from boring foundationals"). The board isn't named.
   - @farnasirim, https://x.com/farnasirim/status/2113869604737143134: "work sequentially through each perf group in leaderboards".

## Rule / integrity flags

- **Copying report.** vjeux published his full code on 10-27 17:26 CET (https://x.com/Vjeux/status/2115117930233171981, Apache-2.0). @prateekm1 replied "I used your Git to get ahead… overall ranked 52" (https://x.com/prateekm1/status/2115215417656631595). @1ce_breaker then said "reported to organisers" (10-28 13:08, https://x.com/1ce_breaker/status/2115415528504492229).
  - Our repo carries vjeux code under `h200/vjeux_cmp/` with ATTRIBUTION.md. Make sure **no vjeux-derived code ends up in a submission** unless the rules clearly allow licensed reuse. The leaderboard shows S/P/F auto-review flags, and "final decisions will come from manual review after submissions close" (openkernelchallenge.dev/leaderboard, fetched today).
  - Our MoE design (skinny/fat jobs, WGS, stream-K tail) looks a lot like vjeux's. A manual reviewer could ask about it, so keep our provenance trail (git history, notes).
- **Third-party copy market.** Cacheon (Bittensor SN14) "opened the Open Kernel Challenge arena": "enter it on the external board, then send the same file to Cacheon… The code behind every paid claim gets published" (@taoleeh, 10-25 00:12 CEST, https://x.com/taoleeh/status/2114117731687817641; @cacheon_ai, 10-23 22:37 CEST, https://x.com/cacheon_ai/status/2113731466488353259).
  - github.com/latent-to/cacheon holds validator infrastructure, not published kernels, according to a web search. No published OKC kernels found there yet. It could be a future leak source to watch.
- **Prize claim.** @its_izecube, 10-23 20:30 CEST, https://x.com/its_izecube/status/2113699478733525105: "the kernel boards pay nothing. All $100k is decided Nov 5-19 on a serving track." This matches the site text: "The top competitors in the kernel challenge get priority. The top competitors in the serving track win the prize money."
- **Date mismatch.** @kanishk_trades says the kernel track closes Nov 5 and serving Nov 20. The site says kernels Oct 22 11:00 – Nov 4 23:59 PT, which is Nov 5 08:59 CET, and serving Nov 5 noon – Nov 19 23:59 PT. Both are the same deadline in different time zones.
- **Daily limits.** @RohanArun says both "20 per day per leaderboard" and "30 checks/submits per day" (2115093010832630019). @valeriixai says 20 checks per day (https://x.com/valeriixai/status/2114313833934127160). Use our own known limits.
- **Top-50 early access claim.** @RohanArun says "Top 50 on the whole decode layer… qualifies for early access to the final serving leaderboard" (https://x.com/RohanArun/status/2115093010832630019). The site only says "top competitors in the kernel challenge get priority". The top-50 cutoff is unconfirmed.
- **Measurement noise** (for reading our own deltas). @valeriixai, 10-28 18:24 CET, https://x.com/valeriixai/status/2115495039656660999: "the same NVIDIA GEMM kernel had execution times ranging from 25 to 31 µs across different runs".
- **Correctness rule** (serving). @CcVylree, 10-23 12:20 CEST, https://x.com/CcVylree/status/2113576333515346360: "your SGLang diff only has to agree with stock SGLang about as well as two stock runs agree with each other". This matches the site's serving-track text.

## Accounts / repos worth following

- **github.com/vjeux/okc-2026**: all 5 problems, native CUDA, last commit 2026-10-28 03:03 CET ("v2: dead-code removal"). Already in `h200/vjeux_cmp`. Vjeux says he has **stopped**, so it won't change.
- **@its_izecube** (board handle Izecrypt): candid war stories (asm on the judge, wait_group race, Triton limits). Low scores.
- **@ashwinkg_**: daily technique summaries. Attention 2.46× at #40 on 10-27.
- **@valeriixai**: daily posts with careful negative results (bf16/prefill). Low ranked.
- **@dantrappx**: top-10 attention at one point, now "researching algorithm rewrites" (10-29 02:14 CET, https://x.com/dantrappx/status/2115613193636905299). No details yet.
- **@max_grev**: prefill #3 at 2.0215×, bf16 1.5406× (10-29 04:04 CET, https://x.com/max_grev/status/2115640818140950962). Posts only results, no technique.
- Not worth following: @RohanArun (promotes paid GPU queue app.getsupers.com; his repo is a macOS agent harness, no kernels), @sezsaygili (prompt only), @Old_Samster, @taoleeh (Bittensor promo).
- **colinlikescode** (#1 on bf16, 1.64×) is a board name. The X handles @colinlikescode and @collinlikescode don't exist; his real handle was not found.

## Leaderboard bragging (no technique)

- @max_grev prefill #3 2.0215
- @ericli_ prefill #1 1.77 (~10-24)
- @NathenFernandes bf16 #1 1.50 (10-24 06:29 CEST)
- @johnsandovaI bf16 1.53
- @alspinu bf16 #9 1.539
- @OmerShlomovits / @zroai_ prefill #7
- @apareek05 decode #25 2.2× (https://x.com/apareek05/status/2115448204674355436)
- @kuoxinbuilds MoE 2.21
- @mikkatasala #32 2.04
- @levidiamode attention #7 (~10-25)
- @0xAnto 1.84× #23 (10-23)
- @anvithbuilds day-1 numbers
- @RohanArun attention 2.654 #22 (10-28 15:46 CET)

## What I searched

- Keyword search (search_posts_all, recency, back to 2026-09-15, 5 pages): openkernelchallenge, "open kernel challenge", "openkernel challenge", "kernel challenge" muse, "muse spark" kernel, the 5 problem names, okc submit/check, Paradigm kernel challenge, leaderboard/rank brag terms.
- Technique-keyword search: (okc OR "kernel challenge" OR muse) × (w4a16, split-k, stream-k, wgmma, tma, persistent kernel, fp8, flash decoding, flashinfer, deepgemm, marlin, machete, cutlass, PDL, cuda graph). Mostly noise.
- Organizer accounts (danielgross, matthuang, paradigm, Andromeda, Meta): launch posts only.
- Conversation threads: Vjeux (2), its_izecube (3), ashwinkg_, anshulcreates, sezsaygili, jino_rohit, levidiamode, NathenFernandes, AnupSha78798485, 0xAnto, max_grev, dantrappx, apareek05, CcVylree. Also the Cacheon/SN14 search.
- Web: github.com/vjeux/okc-2026 (cloned and read the file headers), github.com/rohanarun/Auto-research-agent, openkernelchallenge.dev/leaderboard, cacheon.ai, a web search for Cacheon kernels and for Humming.
- Cross-checked against the repo: grep of the md notes for vjeux, DQ7, PRMTSC, FP8 PV, lazy max, side stream, Humming, gpumode, colinlikescode, cacheon. Only cacheon had no hits.
