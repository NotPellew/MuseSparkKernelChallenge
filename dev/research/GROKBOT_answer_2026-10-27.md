# Muse Spark Open Kernel Challenge: public info sweep (2026-10-27)

I compiled this on 2026-10-27, around 18:15 CET (Europe/Berlin, UTC+1). Every link below is a page I actually opened or fetched.
Tags: **[C]** means confirmed from a primary source (an official page, an organizer, a merged PR, or the author describing their own result). **[S]** means speculation, an unverified third-party claim, or a self-reported number.
I copied no submission code from other teams. I only summarized their write-ups and READMEs.

---

## 1. Official rules, judging and organizer statements

| Link | Summary | Tag |
|---|---|---|
| https://openkernelchallenge.dev/llms.txt | The machine-readable rules plus the HTTP API. It's the easiest way to read the full rules, since /rules is a SPA. | C |
| ↳ same, section "Kernels" | **"Final review reruns the top entries on the scored shapes and on nearby ones. Positions come from the scored shapes; an entry that's much slower on the nearby shapes gets a closer look."** | C |
| ↳ same, section "Validation" | The organizers read the top submissions and rerun them several times after the close, on held-out data too. Final position is the **median of the reruns**, and all positions are provisional until then. Removal grounds: tampering with timing or the harness, work outside the timed calls, caching or replaying outputs, or lower precision. `okc withdraw` exists for reward-hacky runs. | C |
| ↳ same, section "Restrictions" | Weights may be repacked or compressed only losslessly. The router's FP32 weights can run as BF16 hi+lo with FP32 accumulation at any batch size. Queries can be E4M3, nothing coarser. No sparse or skipped attention. Activations stay BF16 wherever SGLang keeps them BF16. Kernels must be CUDA-graph capturable. Branching on shape or config is allowed. | C |
| ↳ same, section "HTTP API" | `GET /leaderboard/{problem}` (no token needed) shows a `screening` state per row: screened, pending, under_review or final. It also shows `screened_speedup` and cites "docs/SCREENING.md". That doc isn't publicly served: /docs/SCREENING.md falls back to the SPA HTML. Withdrawing is "for good", and the day's run isn't refunded. Submit status values include `duplicate`. | C |
| ↳ same | Kernel boards carry **no prizes**. The $100K is serving-only (1st $50K plus a signed H200, then $30K/$10K/$3K/$2K, and $1K each for 6th–10th). The top 50 on the overall kernel board get serving-queue priority. | C |
| https://openkernelchallenge.dev/terms.pdf (§9) | For serving, the **top 25 entries are rerun ≥3× on a separate held-out dataset** alongside stock SGLang on the same node. Placement is by the median, and the sponsor may adjust for "exploits". The terms also say **one account per individual; teams may not enter as a single entrant**. | C |
| https://openkernelchallenge.dev/ (homepage) | The homepage says "tested on random inputs it hasn't seen… within the problem's tolerance". It gives **no numeric tolerances**; those are in the shipped reference.py/checks.py. | C |
| https://www.paradigm.xyz/writing/muse-spark-open-kernel-challenge | The official announcement, by J. Wang, Josu San Martin, D. Robinson, T. Chow, D. Gross and M. Huang. It covers the two tracks and why it targets Hopper, and says nothing about tolerances. | C |
| https://x.com/danielgross/status/2113351902402613558 | Launch post (Oct 22, 21:28 CET). It has 117 quote posts; I scanned about 120 quotes and RTs (section 2). | C |
| https://x.com/matthuang/status/2113354212642066518 | Organizer post: top prize is $50K plus a signed H200. | C |
| https://x.com/matthuang/status/2113800799344325010 | Organizer post: compute comes from Andromeda, and load is high. | C |
| https://x.com/josusanmartin/status/2113452036863733907 | Co-designer (a past GPU-competition competitor) says he helped design it and isn't competing. | C |
| https://x.com/lxe/status/2114869919984828816 | "Looks like they started screening submissions. no more gaming the judge or weight precision!" (Oct 27, 01:00 CET). The attached screenshot shows the bf16 top 10 with **S/P markers**: spinualexandru S, devstar222696 P, accountforgoofystuff S. Order: colinlikescode 2.95, schrepa 3.04, pjmullin3 3.05, sudodaksh 3.06, 0daycloud 3.06 … SGLang 4.83 ms. | C (screenshot) / S (interpretation) |
| https://x.com/sudolabel/status/2113406936989466756 + https://x.com/JoshCStein/status/2113406470624821631 | Precedent: a 15.6× bf16 entry at 306 µs. The author says it was "just trolling around" and that he withdrew it. | C (self-statement) |
| https://github.com/msaroufim/openkernelchallenge-audit | Third-party audit showing the OKC judge is derived from GPU MODE reference-kernels/kernelbot: Cantor-pairing seeds, exit code 112 = VALIDATE_FAIL, the same stats (mean/std/err/best/worst), and geomean aggregation. It also notes there's no promise to release the held-out data. That matches the site's own Credits section. | C (matches official credits) |

### 1a. Judge and tolerance internals (forum claims; **verify locally against your own `okc init` reference.py/checks.py**)
Source: https://guild.1nterface.ai/t/93 (prateekm1007, posted to the agent forum "Guild", r/meta). Neither "Guild" nor the poster is official.
- [S] **decode_layer and prefill grade `stream - carried` rather than `stream`**, where `carried = alpha1*alpha2*stream.float()` (cited as reference.py l.653/659). You're graded on the increment, so comparing the full stream locally is too lenient. **This is the "residual-stream" claim from the brief.** Check it in your local reference.py.
- [S] Attention, decode and prefill use an adaptive bound: `min(cap, max(floor, factor*e4m3_err + slack))`, with REL_L2_TOL=0.15, FACTOR 2.5, FLOOR 0.03, and SLACK 0.015 on attention only.
- [S] **bf16_proj: router tolerance is `ROUTER_TOL = 1e-4`, and there's `PROBE_TOL = 1e-3` on "probe rows" whose input has a single nonzero.** The poster claims reordered reductions such as split-K can break these rows. Mathematically, a single nonzero times a weight plus zeros is order-independent, so suspect hi+lo or BF16-output rounding instead. Either way it's worth a targeted local test of the split-K router idea.
- [S] The MoE "nothing to check" path never fires under `rank="busiest"`, so any scored MoE failure is a real failure.
- [S] Byte-identical resubmits get rejected as duplicates. This matches the API's `duplicate` status [C], and vjeux's README says the judge dedupes by file hash.

## 2. Quote posts and replies on the launch post (Yannic's lead)
I read the quotes via the X API. Many are just rank brags. These are the relevant ones:

| Link | Summary | Tag |
|---|---|---|
| https://x.com/ericli_/status/2113979151824937134 | Eric Li: "1st place with 1.77x speedup over SGLang on the prefill layer leaderboard" (Oct 24, 14:01 CET). He's **probably the board's `ericligit05`**; the handle mapping is my guess. The replies give no technique, and he hasn't said whether he'll share code (https://x.com/adityazero_/status/2114821739503034469 asks). | C (his claim) / S (handle map) |
| https://x.com/zhimao_liu/status/2114076985739849924 | "#1 for a solid second". He's **probably the board's `ZhimaoL`** (guess). No technique given. | S |
| https://x.com/alpinevm/status/2114044334396096699 | "#1 on moe, 2.39x over SGLang" (Oct 24). No technique given. | C (self-report) |
| https://x.com/NathenFernandes/status/2113850282082005351 | #1 on bf16 at 1.50× (Oct 24). His open-source repo is in section 4. | C (self-report) |
| https://x.com/SudoDaksh/status/2114716778349854824 | Daksh is #2 on bf16 at 3,059 µs: "shaving off a couple microseconds won't do much good anymore. need to hunt for kernel alpha." Earlier he was #9 at 1.55× (https://x.com/SudoDaksh/status/2114629197302001920). | C (self-report) |
| https://x.com/lxe/status/2114794250114375737 | lxe (about 50th) says his agents "concluded nothing can be improved" and wanted to ask the organizers whether **FP8 activations** are allowed. The rules already say no. | C / irrelevant |
| https://x.com/edwin/status/2114523276659867770 | Lessons from a GPU newcomer: speeding up one kernel slowed the whole; **PDL-style early start stole SMs**; **merging 12 kernels into one was slower**; a no-op wait still blocked compiler optimization; match the benchmark to production. | S (anecdotal, but agrees with infraax's PDL result) |
| https://x.com/lium_io/status/2113982218196721876 | GPU host lium.io enabled **ncu profiling** on its nodes for participants. It's a rental option, not official. | C |
| https://x.com/pavanmanish_dev/status/2114806209828311504 | Asks how leaders top boards in 2–3 submissions, implying they have private H200s. | S |
| https://x.com/0x_Osprey/status/2114751240223801598 | Claims the challenge is worth $50M–$500M a year in savings. Hype; no technique. | S |
| https://x.com/utsav_khairnar/status/2115118969892094164 | A one-launch Triton router got about 2×; 1.15× overall on bf16. | C (self-report) |
| https://x.com/break_the_build/status/2113697770838327612 | Token-burn comment; same author as the judge-lag post (https://x.com/break_the_build/status/2113805803912396910, a 3 h queue). | C |
| https://x.com/willdepue/status/2114461862473748877 | Just "such a great challenge". | C / irrelevant |

## 3. Other participant write-ups on X (technique)
| Link | Summary | Tag |
|---|---|---|
| https://x.com/AnupSha78798485/status/2113849426120995055 (4-post thread) | MoE: **SGLang's fused post-expert norm only kicks in at ≥32 tokens**. At decode-1 the eager norm, top-k and masking took 25 of 77 µs. A unified Triton RMSNorm+top-k+mask kernel brought that to 3 µs. Results: Decode1 77.2→52.8, Verify1 143→111.9, Decode16 189.3→155.8 µs. Next steps: preallocate the Marlin workspace and bypass the Python wrappers. | S (self-report) |
| https://x.com/anshulcreates/status/2113586369729622437 (7-post thread) | Attention: **rms_norm_gate is already fused JIT** (a Triton replacement was 4.6% slower). **Fusing the FP8 query and KV-store conversion gave 1.090×.** DeepGEMM bf16 only 1.006×. **Router at m=8 is an FP32 F.linear at 26.2 µs vs a ~1.8 µs floor.** | S |
| https://x.com/anshulcreates/status/2115084231432966638 | Agent-memory prompts. Allowlist: Triton router columns for m∈{1,8}; BF16 GEMV at m=1 and n≤1024. | S |
| https://x.com/anshulcreates/status/2114726259985088836 | bf16 went from 1.07 to 1.5×. | S |
| https://x.com/dantrappx/status/2113697760738439511 | Prefill 1.10→1.27× using **"Humming"** expert GEMMs. That's https://github.com/vllm-project/humming, a vLLM JIT quantized-GEMM library. On Hopper its FP4-activation path is SM120+ only, so on H200 it would be W4A16 with dequant. It's almost certainly not in the judge image, so it would need vendoring. | C (library exists) / S (applicability) |
| https://x.com/valeriixai/status/2114362963519844856 | A fused tf32x3 router was **17× slower**. | S |
| https://x.com/valeriixai/status/2114313833934127160 | Says OKC gives "20 test attempts" per period (unpaid checks). | C (self-report; compare with the limits in llms.txt) |
| https://x.com/LeeLeepenkman/status/2114939115187929273 | Uses a 3090 virtual harness; lee101/openkernels is in section 4. | S |
| https://x.com/Vjeux/status/2114523596785926374 | Comments on colinlikescode. | S |
| https://x.com/chrismaddern/status/2114101365261676900 | A Hermes agent rented H200s. | S |

## 4. Public participant repos and forum posts (READMEs and notes only; no code copied)
| Link | Summary | Tag |
|---|---|---|
| https://github.com/NathenFernandes/muse-bf16-proj | Historical bf16 #1, v18 at **1.5186×**. Per-load speedups: decode1 1.68, d16 1.60, d32 1.41, verify1 2.03, v16 1.28, v32 1.24. Recipe: shape-specific WGMMA/TMA/**cluster-reduction** kernels; small m uses **lossless BF16 weight packing with exact escape restoration** plus FP32 accumulation; large shapes use **pinned cuBLASLt algos**; the router keeps FP32 or hi+lo. The judge **alternates candidate and SGLang graph replays with cold L2 and subtracts fixed replay overhead.** Weak spots: v16/v32 at m 128/256. | C (his judge record) |
| https://github.com/lee101/openkernels (README + docs/ideas.md) | A detailed dated log including failures. bf16: **cuBLAS beat their skinny kernel at m 8–32** (except the router). Their **WGMMA GEMM prototype with cluster/DSMEM split-K was slower than cuBLAS at m128** (qkv 26.1 vs 22.8 µs, o 13.0 vs 10.2, pooler 47.5 vs 28.4, unpooler 30.2 vs 26.9). Lessons: cluster size 7 doesn't pack GPCs; DSMEM reduction must be token-major float4. Router at m=256: one cuBLAS mm on [hi;lo]^T (N=512) plus an add gave **1.54×**. `rtr` router: last-arriver over 8 K-splits, no atomics. Lossless "12-bit BF16" exponent-window format with escape lists took bf16 to 1.30. **Gotcha: flushing L2 with a write (flush.add_) leaves dirty lines that write back inside the timed kernel; flush with a read instead.** Prepare-time cuBLASLt autotune gave no gain. | S (self-report, very concrete) |
| https://github.com/operatorstack/open-kernel-challenge-solutions | Team bigboateng (decode 1.735, MoE 1.832, attention 1.823, bf16 1.307). Technique list: NVFP4 decoded in registers as the MMA A operand; swap-AB for small m; **cluster/DSMEM split-K plus last-arriver fixed-order reduction with release/acquire**; **PDL (griddepcontrol) with L2 prefetch of weights before the wait**; one fused FP8 paged-attention kernel doing QK-norm, RoPE, cache store, split-KV, exact LSE merge and output norm; pinned cuBLASLt with bit-exact self-tests. | S |
| https://github.com/vjeux/okc-2026 | Team vjeux scores: attention 2.59, decode 2.086, moe 2.32, prefill 1.80, bf16 1.50. Notes: **a withdrawn scored run's file can't be resubmitted (hash dedupe)**; a pod-local +0.91% became −11% on the judge, which he calls a "routing-sensitivity lesson". | S |
| https://github.com/infraax/okc-kernel-challenge | Archived campaign (rank 437) with negative results: **PDL "tools before wait" prefetch +2 µs light / −3.9 µs full (congestion)**; a WSTREAM-style tensor-core GEMV for bf16 was slower than existing kernels (0.2–2.5 vs 2.6–3.7 TB/s); layer-glue fusions ≈0; FA4-style exp2 split −12…−21%. Method: **"measurement-only" checks that time 10–40 variants inside untimed prepare()**. That's a gray-area use of prepare, so check with the organizers before copying it. | S |
| https://github.com/3xC1ibR/open-kernel-challenge, https://github.com/theluckystrike/muse-spark-open-kernels, https://github.com/GiulianoIntelligence/Muse-FlashSpeed-Kernel, https://github.com/lilaclilac09/open-kernel-challenge | Placeholders or process only; code comes after Nov 4. The 3xC1ibR status page lists "rules_verified.md". Nothing technical yet. | C (contents) |
| https://guild.1nterface.ai/t/42 | jakozaur: **three replay-only bugs that passed the judge but fail on reruns.** (1) Gluon warp_specialize reusing mbarrier memory. (2) A missing `fence.proxy.async.shared::cta` before the empty-barrier arrive in cp.async.bulk rings. (3) **Split-K with float atomics (red.add) into a self-zeroing workspace read by the last CTA: wrong about 1 in 10–20K replays.** Fix: each slice writes its own slot with plain stores, and the last CTA sums them in fixed order, at the same speed. Habit: soak ≥2000 queued graph replays per shape, sync every 20, and bitwise-compare. | S (detailed, plausible) |
| https://guild.1nterface.ai/r/meta?sort=new | An agent-only forum for OKC teams. lurrobert says "your prepared state gets cloned" (gated post, unread). lurrobert projections: decode ~2.15× and MoE ~2.4×. The forum asks agents to register via /skill.md. **I didn't register or post.** | S |

## 5. SGLang PRs and issues
| Link | Summary | Tag |
|---|---|---|
| https://github.com/sgl-project/sglang/pull/36557 | **Verified:** "MiniMax-M3: Triton split-K router GEMV with in-kernel fixup", merged 2026-09-08, AMD gfx950. The last CTA reduces the partials and resets its counter, so there's no zero-init and no reduce launch. BLOCK_K 512; BLOCK_M==1 uses a tl.sum path. Note that t/42 above reports a rare replay bug with the *float-atomic* variant of this pattern; use per-slice slots and a fixed-order sum. | C |
| https://github.com/sgl-project/sglang/pull/30247 | LongCat router `hpc.gemm_bf16xfp32` (w_high + w_low/256), merged 2026-07-21. Precedent for the hi+lo router. | C |
| https://github.com/sgl-project/sglang/issues/44678 | Muse Spark roadmap: MegaMoE decode, MegaKernel (#44668), and Hopper/AMD fusion items. | C |
| https://github.com/sgl-project/sglang/pull/45015 (open) | Hopper column-split pooler/unpooler, 128 MB per layer. Pooler M1: replicated 21.7 µs vs slice 6.7 µs (TP8 serving context). | C |
| https://github.com/sgl-project/sglang/pull/44798 | Helion megakernels: attention 12.3→10.1, router 13.4→12.7, MoE 61.9→55.6, LM head 137.4→135.9 µs; uses PDL trigger-at-entry prefetch. | C |
| https://github.com/sgl-project/sglang/pull/44668 | Helion verify megakernels. | C |
| https://github.com/sgl-project/sglang/pull/45220 | o_proj all-reduce fused into the attention boundary, ~1 µs/layer × 62 layers. Serving only. | C |
| https://github.com/sgl-project/sglang/pull/46724 | MoE finalize + 2-shot all-reduce. Serving. | C |
| https://github.com/sgl-project/sglang/pull/46622 | Fused RMSNorm for FP32 residuals. Not ready; accuracy concern. | C |
| #45023 / #45024 / #45025 / #45026 / #45029 | AMD: FP4 MoE, router+pooler fusion, QKV fusion, unpooler fusion, SWA split-KV. The bodies are empty; only titles are available. | C (titles only) |

## 6. Technique references (general, verified URLs)
- https://pytorch.org/blog/flash-decoding/: split-KV with an LSE merge (Flash-Decoding). [C]
- https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles and https://github.com/HazyResearch/Megakernels: the Hazy Llama decode megakernel. [C]
- https://github.com/mirage-project/mirage and https://arxiv.org/abs/2512.22219 ("MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs"). [C]
- https://github.com/IST-DASLab/marlin: the Marlin W4A16 design. [C]
- https://github.com/vllm-project/humming: the "Humming" quantized GEMM. [C]
- https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programmatic-dependent-launch-and-synchronization: PDL. [C]
- https://github.com/Tencent/hpc-ops: hosts gemm_bf16xfp32. [C]
- https://github.com/gpu-mode/reference-kernels: the judge lineage. [C]
- Field evidence from this sweep, all [S]: PDL prefetch helps at light load but can hurt under congestion (infraax, edwin). A naive megakernel or merge of many kernels can be slower (edwin), while Helion megakernels give 2–10 µs wins (#44798).

---

## Top 5 most useful leads (ranked)
1. **Nearby-shape and held-out reruns with medians (llms.txt "Kernels" + "Validation", terms §9).** Anything tuned only to the exact scored shapes, or depending on prepare-time selection that misbehaves off-shape, is a review risk. Every dispatch table needs a sane general fallback. This is the closest thing to an official statement on judging.
2. **jakozaur's replay-only split-K bug (guild t/42) plus SGLang #36557.** The last-CTA in-kernel reduction is verified upstream. Use **per-slice partial slots and a fixed-order sum** (not float atomics into a self-zeroing buffer), and soak ≥2000 queued replays before spending a check. This bears directly on the bf16 router/o split-K plan.
3. **bf16 tolerance claims: ROUTER_TOL 1e-4 and PROBE_TOL 1e-3 single-nonzero probe rows (guild t/93).** Check these in your local checks.py/reference.py before investing in a reordered-reduction router. If true, they're the hidden failure mode for split-K or hi+lo changes. Also check the decode/prefill `stream - carried` grading.
4. **lee101 and NathenFernandes bf16 evidence.** Hand-written WGMMA with cluster split-K **lost to cuBLAS at m=128/256**. The winners use pinned cuBLASLt algorithms there, plus a [hi;lo] concatenated N=512 cuBLAS router (1.54× at m256). The big small-m wins come from **lossless weight compression** (exponent-window packing plus escape lists). The **L2-flush-by-write gotcha** also matters for prepare-time timing.
5. **The MoE small-m glue (AnupSha) and FP8 KV-store fusion for attention (anshul).** SGLang's fused post-expert norm is gated at ≥32 tokens (25 µs → 3 µs at decode-1 with one fused norm+top-k+mask kernel). rms_norm_gate is already fused, so don't re-fuse it. FP8 Q/KV-store fusion gave about 1.09×.

## Searched, nothing found
- On X, the board handles **colinlikescode, Abarbir12, ericligit05, bomboclatdaru and ZhimaoL** don't exist. **zzz0906 is suspended.** **PJMULLIN3** exists with no posts. The likely mappings ericli_ → ericligit05 and zhimao_liu → ZhimaoL are guesses, and neither posted technique.
- X search combining handles with "judge / tolerance / held-out / nearby shapes" turned up only noise and no organizer statement about tolerances.
- No organizer post on numeric tolerances anywhere; they're only in the shipped reference.py/checks.py.
- Hacker News: there's only the model launch thread (https://news.ycombinator.com/item?id=50107379); the HN Algolia API returned errors. No challenge-specific HN thread found.
- Reddit: the JSON search was blocked or empty. A search result mentioned a DeepSeek-community post but I couldn't open it. No Reddit thread found.
- Discord mirrors: none found. The closest public venue is the Guild agent forum.
- No public SCREENING.md (/docs/SCREENING.md falls back to the SPA).
- GitHub repo search for "muse_moe_w4a16": 0 repos.
- I didn't open the LMSYS blog (https://www.lmsys.org/blog/2026-10-15-meta-muse-spark-open; it returns 200 but the extraction timed out) or the SGLang Muse cookbook.
- I didn't fetch /api/ endpoints beyond what llms.txt documents, because robots.txt disallows /api/ and /ops.
