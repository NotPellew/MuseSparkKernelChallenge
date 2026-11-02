# New competitor-code leads for decode, 2026-11-02

Research clock: `date -u` = **2026-11-02 09:52:58 UTC**. Cutoff for new publications: 2026-11-01 ~05:00 UTC; older repositories explicitly named in the brief but not previously analysed are also covered. Research only: no GPU, compile, okc command, VM/queue, install, git operation or child agent. External source archives were downloaded as data into `/tmp/notpellew_competitors_20261102_kimi`, never executed. Only this report was written in the repo.

Evidence vocabulary: **MEASURED by them** means the named authors publish an H200/judge measurement, not that I reproduced it. **CLAIMED** marks every transfer estimate to our kernels; these are not measured local gains. **CALCULATED** is arithmetic on cited inputs. The local board file is `problems/decode_layer/stack/stack10/cand_stack10.py`; the portable line is `problems/decode_layer/stack/stack10r/`.

## Result in brief

Four leads survived the source, novelty, portability and two-day feasibility screens. The first three are worth concrete, bounded falsifiers; the fourth is a ride-along only. No public source or write-up from the current top-10 decode teams was found, so there is still no defensible public attribution of the 2.43–2.48x leaders' per-stage advantage.

| Rank | Lead | External evidence | CLAIMED transfer to us |
|---|---|---|---|
| 1 | Trigger PDL immediately after the producer's last weight issue | keell0renz: **+0.9% layer**, MEASURED by them | +0.9% decode is the claim to falsify, not a forecast; one scheduling-only arm |
| 2 | Make router/pooler overlap conditional on actual SM co-residency | infraax C22a': T=8 front 31.2 → 26.9 µs; T=1 no win | 0–4.3 µs at v1 only; do not spend a d1 arm |
| 3 | Rotate each CTA's starting K chunk | nvbkdw probe: pooler −0.77…−2.59 µs, unpooler −0.13…−1.95 µs | At full transfer, d16 −3.02 µs and d32 −4.54 µs across pooler+unpooler; standalone BF16 A/B first |
| 4 | Warp-parallel WGS cost prefix and four range searches | keell0renz: +0.9% at 32 tokens, +0.5% at 128, MEASURED by them | About 0.76 µs at d32 and 0.75–0.82 µs at v16, CLAIMED from my stage times; ride-along only |

## 1. Move `launch_dependents` from the consumer tail to the producer's last weight issue

**Mechanism and exact source.** In `keell0renz/muse-open-kernel-challenge`, the sk2 producer calls `griddepcontrol.launch_dependents` immediately after its last weight stage is issued: [`kernels/muse_decode_layer.py:8190-8210`](https://github.com/keell0renz/muse-open-kernel-challenge/blob/8e30e1be994db4310794b8d04e90d18d895deb84/kernels/muse_decode_layer.py#L8190-L8210), commit `34352903efb5f394b6fb2fb0ba7848afc39162f0` (2026-11-01 07:07:38 UTC; current tree `8e30e1be`, README-only successor). Their summary says **+0.9% layer**, MEASURED by them on H200, with no job id or per-shape table: [`LESSONS.md:37`](https://github.com/keell0renz/muse-open-kernel-challenge/blob/8e30e1be994db4310794b8d04e90d18d895deb84/LESSONS.md#L37).

Our sk2 producer finishes issuing at `problems/decode_layer/stack/stack10/cand_stack10.py:10852-10875`, but the trigger is later in the consumer after the math at `:11304`. The MoE trigger at `:8867-8869` is after both WGS phases, not after the last weight issue. This is therefore a different launch point, not just a description of our current PDL chain.

**Stages touched.** All PDL-chained dense GEMMs first; then the same experiment at the MoE producer if the dense-only result is positive. Dependent activation reads remain behind `griddepcontrol.wait`, so only the next kernel's independent prologue moves earlier.

**Evidence.** MEASURED by them: +0.9% decode layer. No per-shape µs and no isolated A/A or job id are published. CLAIMED local effect: the same +0.9% is the hypothesis to test, not a transfer prediction. As a rough scale only, 0.9% of the 22,620.3/2.2659 ≈ 9,982 µs current 62-layer step is **CLAIMED ~90 µs/step, or ~1.5 µs/layer**, assuming the gain is uniform; their publication supplies no such per-shape breakdown. The useful observation is whether time moves out of the next kernel's exposed wait without slowing the producer's math through earlier HBM contention.

**License.** Apache-2.0 (`LICENSE` in the repo); reusable with attribution. The relevant code is small enough to reimplement cleanly.

**Portability and legality.** Portable: PDL is already the serving launch policy. No precision, weight layout, activation, routing or fresh-input change. Legal under the decode TASK rules and not a harness-only trick.

**Collision check.** New launch point. Adjacent, not identical, closures: D-RF-PDLKV triggered at kernel **entry** and lost 1.0083/1.0061; D-RF-PF2 added deeper/extra prefetch and lost; D-L1-O7SPLITK measured only 0.9–1.7 µs of existing early overlap, so the incremental window may be small. Generic megakernel and side-stream failures do not settle this producer-side trigger variant.

**Cheapest causal falsifier.** One H200 A/A/B arm changing only the sk2 trigger location, with balanced order, cold L2 and all 12 shapes. Include A/A, record where time moved (producer math versus the dependent kernel's wait), and separate both-arm nsys from clean timing. Require a positive aggregate beyond the A/A band and no real loss shape; stop on the D-RF-PDLKV pattern of producer slowdown. Then test MoE separately rather than changing every trigger at once. Because this changes launch ordering, run 2,000 queued versus synced graph replays per affected shape before any judge check.

## 2. Co-residency is the missing condition in the RPLACE side-stream experiment

**Mechanism and exact source.** infraax reduced pooler shared memory from 147 KB to 74 KB (BK 256 instead of 512) so side-stream router CTAs can actually co-reside with the pooler at T=2..8. See [`kernels/muse_decode_layer/sonnet_v5b.py:2-14`](https://github.com/infraax/okc-kernel-challenge/blob/896b816dc5fd418e1f167578eb35680b116b68f3/kernels/muse_decode_layer/sonnet_v5b.py#L2-L14) and the shape-only switch/config at [`:497-503`](https://github.com/infraax/okc-kernel-challenge/blob/896b816dc5fd418e1f167578eb35680b116b68f3/kernels/muse_decode_layer/sonnet_v5b.py#L497-L503), commit `896b816dc5fd418e1f167578eb35680b116b68f3` (2026-10-27; newly analysed here). This is not another argument that a side stream is inherently faster: it is an occupancy constraint to check before building RPAR.

**Stages touched.** The in-flight RPLACE/RPAR FP32 router at T=2..8 and its pooler, not the fused portable RINT path. The related deterministic per-slice last-arriver router is already our BF16 REVISIT E6, so the new part is specifically co-residency, not last-arriver reduction.

**Evidence.** MEASURED by them on judge job `095de5b0871044bf`, 12 replays × 3 seeds, CUPTI: [`muse_decode_layer.095de5b0871044bf.log:2-14`](https://github.com/infraax/okc-kernel-challenge/blob/896b816dc5fd418e1f167578eb35680b116b68f3/data/judge-runs/profiles/muse_decode_layer.095de5b0871044bf.log#L2-L14).

- T=8: base front 31.2 µs; smaller-smem pooler 26.9 µs (−4.3). Main idle 12.0 → 2.2 µs. Pooler alone got **slower**, 18.7 → 20.0 µs: time moved into the pooler, it did not disappear.
- T=1: RPAR 24.5 µs; RPAR plus smaller-smem pooler 25.2 µs (**no win**).
- T=16: 24.3 → 24.0 µs (small); T=32: 24.7 → 27.5 µs (**loss**).
- Their scored 1.271 → 1.387 job `e9464cee59d849eb` also includes the RPAR router and large-M expert changes, so it is not causal evidence for co-residency alone.

CLAIMED transfer: 0–4.3 µs at v1, conditional on the actual RPLACE pooler/router occupancy. No d1 benefit is supported.

**License.** Apache-2.0; reusable with attribution.

**Portability and legality.** The router remains FP32 at T<=8; the pooler accumulation order is reported bitwise-identical, and there is no new weight layout. Portable to serving if the smaller-smem configuration is also the one serving can hold. Legal.

**Collision check.** D-GATE and alygg's side-stream losses close the generic mechanism, but they did not isolate an occupancy-co-residency arm. This is a variant for the existing RPLACE owner, not an independent new lane. RPLACE's documented SM-starvation risk makes it directly actionable.

**Cheapest causal falsifier.** First query actual occupancy of the current RPLACE pooler and router at T=1 and T=8; if they already co-reside, this lead is zero. Otherwise run one v1 RPAR-plus-smaller-smem arm with A/A, recording pooler-alone cost, side-stream end and full-layer time. Keep only if the whole-chain gain exceeds the pooler slowdown. Do not build d1 or T>=16 arms from this evidence.

## 3. Rotate each CTA's first K chunk instead of starting every CTA on the same K wave

**Mechanism and exact source.** `rot = bid * 7 % nslots`; both the x producer and weight-fragment addresses use the rotated slot. See [`muse_bf16_proj/submission.py:166`](https://github.com/nvbkdw/muse-spark-open-challenge/blob/f13e75c51802e2cbc8f143a1128e88c66c15e74a/muse_bf16_proj/submission.py#L166), [`:180-188`](https://github.com/nvbkdw/muse-spark-open-challenge/blob/f13e75c51802e2cbc8f143a1128e88c66c15e74a/muse_bf16_proj/submission.py#L180-L188) and [`:248-257`](https://github.com/nvbkdw/muse-spark-open-challenge/blob/f13e75c51802e2cbc8f143a1128e88c66c15e74a/muse_bf16_proj/submission.py#L248-L257), current commit `f13e75c51802e2cbc8f143a1128e88c66c15e74a` (2026-11-01 17:50:04 UTC; PR #1 itself merged 02:25:50 UTC). The intent is to spread L2/DRAM pressure across K chunks instead of synchronizing every CTA on one region.

Our standalone lsk path starts each rank/warp on the natural chunk at `dev/r13_hybrid/cand_r13_hybrid_frozen.py:624-633`; decode sk2 explicitly uses stage-major streams with all CTAs on the same region at `cand_stack10.py:10760-10765`. No equivalent rotation was found.

**Stages touched.** Dense pooler and unpooler at m<=32, then qkv if the first result is positive. Start with the standalone BF16 kernel: its exception inputs are gathered directly, so no decode-only ordered-escape rewrite is needed for the falsifier.

**Evidence.** MEASURED by them in the on-judge H200 diagnostic `results/probe7_h200.log`, same config with `rot0` versus `rot7`, no independent A/A:

- pooler m1: 17.14 → 16.37 µs; m8: 18.03 → 16.66; m16: 19.22 → 17.42; m32: 22.86 → 20.27 (`probe7:11-18`);
- unpooler m16: 18.16 → 16.94; m32: 21.39 → 19.44 (`:19-22`); m1/m8 only 4.34→4.21 / 4.66→4.53 (`:23-26`).

Source: [`results/probe7_h200.log:11-26`](https://github.com/nvbkdw/muse-spark-open-challenge/blob/f13e75c51802e2cbc8f143a1128e88c66c15e74a/results/probe7_h200.log#L11-L26). Their final 1.2021x BF16 run is much weaker than the public 1.55–1.59x base, so these are isolated scheduling leads, not a recommendation to adopt their kernel.

CLAIMED full-transfer effect: pooler+unpooler −3.02 µs at d16 and −4.54 µs at d32. Using the existing board-value table (`GROK_VERIFY_sonnet.md:134-140`), that is about 0.32% and 0.38% **on those loads**, or roughly 0.05–0.06% on the six-load geomean. Actual transfer can be zero; there is no local measurement.

**License.** No LICENSE file and GitHub metadata reports `license: null`: **ideas only, no code reuse**. Reimplement the rotation independently.

**Portability and legality.** Lossless weights, one layout, BF16 boundaries and fresh inputs are unchanged. Rotating K order changes FP32 summation order, so require the normal relative-L2 and probe-row checks rather than bitwise equality. The mapping is shape/bid based, not input-value based, and smooth for nearby shapes. Portable in principle.

**Collision check.** This is not the closed MoE split-expert reorder (M-REREAD-SONNET/M-REREAD-KIMI), not RBW=4 access patterns (B-20), and not the negative expert-channel interleave noted by trxphxle. The dense temporal CTA rotation is new in the reviewed KB.

**Cheapest causal falsifier.** One standalone BF16 A/A/B arm on pooler and unpooler at m=1/8/16/32, with exact escape correction and both normal/outlier inputs. Keep the same D, warps, cluster geometry and packed bytes. If there is no robust per-shape gain, stop before touching decode. A decode port needs per-stage exception indexing or an equivalent direct-x correction because sk2's escape warp currently walks exceptions in K order (`cand_stack10.py:11013-11068`).

## 4. Compute WGS cost prefixes and the four stage-bound searches on a whole warp

**Mechanism and exact source.** The new `wgs_ranges` performs an inclusive shuffle scan of both job-cost prefixes, then lanes 0–3 evaluate the two endpoints of both phases in parallel. See [`kernels/muse_decode_layer.py:6150-6184`](https://github.com/keell0renz/muse-open-kernel-challenge/blob/8e30e1be994db4310794b8d04e90d18d895deb84/kernels/muse_decode_layer.py#L6150-L6184), same commit/date as lead 1. The author documents the serial predecessor as ~1,500 instructions before the first weight byte.

Our current path computes the prefixes and all four searches on one thread at `cand_stack10.py:8489-8493` and `stack10r/cand_stack10rnx6w.py:8504-8508`. The existing padded-row warp scan at `cand_stack10.py:8822-8835` does not cover this work.

**Stages touched.** `moe_fused` stream-K prologue on d32 and v16; the same implementation can apply to the standalone MoE only after the decode result is known.

**Evidence.** MEASURED by them: **+0.9% at 32 tokens and +0.5% at 128**, with no job id or per-shape µs: [`LESSONS.md:41`](https://github.com/keell0renz/muse-open-kernel-challenge/blob/8e30e1be994db4310794b8d04e90d18d895deb84/LESSONS.md#L41). CLAIMED transfer using our historical MoE stage times: about 0.9% × 84.3 µs = **0.76 µs at d32**, and 0.5% × 150–164 µs = **0.75–0.82 µs at v16**. These are scale estimates, not author-reported local gains and far below the 1% decode gate.

**License.** Apache-2.0; reusable with attribution.

**Portability and legality.** No change to the one expert layout, cost model, stage assignment, routing or arithmetic. It is serving-native scheduling and legal, provided every prefix/range is identical.

**Collision check.** D-WGSB changed the cost split and lost; M-REREAD-SONNET changed the position table and lost. This variant preserves those mappings and only parallelizes their evaluation, so it is new. The serial prologue is also consistent with the measured fixed-cost rows in `plans/ideas2_3_T3_subA_opus_2026-10-31.md:42-44`, but those rows do not isolate this variant.

**Cheapest causal falsifier.** First a CPU proof over zero jobs, 1/31/32/33/many jobs and randomized cost tables: every `wcp`, `wcpB`, `wtot`, `wtotB` and all four `wgr` values must equal the serial version exactly, and `wgs_stage_at` must never run for `nj==0` (preserve our K7 guard at `cand_stack10.py:8482-8486`). Then a single d32/v16 H200 ride-along A/B with main-loop SASS/spills unchanged. Do not fund a standalone box batch for the estimated effect.

## Checked, nothing new

- **theluckystrike/muse-spark-open-kernels** — only a README placeholder promising source after the boards close; no kernel or negative-results source and no post-cutoff push.
- **Kushagrabainsla/muse-spark-open** at `ca711441` (2026-11-01 04:25:37 UTC, before the cutoff) — actual decode/MoE/attention experiment logs and source checked. Cold-Icache dry-run prewarming is the same direction as trxphxle's +0.16% ceiling; `__ldcg` is a correctness fix, not a speed lead; mixed-block scale sharing is KPERM3-family; pre-expert norm folding and cluster merge variants collide with measured closures. No later commit.
- **ruwwww/open-kernel-challenge** at `c035bf9d` (2026-11-02 04:04:14 UTC) — latest commit edits only the committer name in README. Decode source says the ATT7/MOE/BFP CUDA bodies are kept verbatim from the known chain; its 2.0751x row adds no new mechanism.
- **alygg77, vjeux, trxphxle** — `pushed_at` remains 2026-10-29 21:11:40, 2026-10-28 02:03:36 and 2026-10-31 10:57:07 UTC respectively; no new commits after the prior pins. The alygg/vjeux issue #1 was nevertheless useful: it disclosed keell0renz's new repository analysed above.
- **nvbkdw PR #2 (prefill)** — post-cutoff and actual source/profiles read. GQA-packed V permutation, 2^8 P scaling, ones-column row sums, big/small expert splitting and concurrent small-expert launch are either already in our chain or target prefill, not evidence for a decode win. The custom N=256 single-variant MoE result lost its gain in partial chunks/end to end. Humming offers no demonstrated decode win over our small-T WGS path and is not a drop-in replacement for it.
- **nvbkdw's P-fragment repack avoidance** — already present in stack10: the same P grouping, permuted V^T, ones row and 2^8 lazy-max offset. Not a lead.
- **keell0renz's 6-bit scales** — same basic 0x40-offset/6-bit lossless direction as our R-SCALE6/M10, whose H200 conversion was only 15–30% (x0.996/x0.992). Their ~+2% at 32–256 is a conflicting data point on another build, not a new direction; do not reopen without explaining that implementation and measurement difference.
- **infraax attention BN128 and two-KV-head WGMMA** — their Triton kernel gains are real, but larger tiles/resource pressure and two-head variants already lost on our faster custom q8 kernel. Their RPAR last-arriver router is our existing BF16 E6, not a new lead.
- **Top-10 handles** — searches for pjmullin3, dolanzhao, tonybolivar, caoshiyi, mpeng19, tjiang-fair, reyanshsolis, AlexCuadron, k9thebeast and abhishekgahlot2 found no public Muse/OKC kernel source or technical write-up. mpeng19's public repositories are unrelated (personal site, auto-inference, vllm-neuron, etc.). Empty GitHub repo lists/search results are not evidence of private work, only that nothing public was found.
- **Paradigm/organizers** — the challenge article remains the 2026-10-22 overview, with no new kernel mechanism or organizer analysis after the cutoff.
- **Guild public feed** — no login or posting. The visible technical posts are the same flush-warp, 5-bit scale, megakernel, HBM-utilisation, compute-trade and replay-correctness items covered on 11-01. Updated scores (including lurrobert 2.350x decode) have no accompanying mechanism. nikebp's 21-axis map is still offered privately, not published.
- **HN / general web / X queries** — no relevant competitor kernel write-up or per-shape top-team data found; HN only carried the older model launch and general MLX coverage.

## Board-gap attribution

No new public evidence supports a per-stage attribution for pjmullin3's 2.4844x or the other 2.43–2.48x entries. The highest newly published full decode source I found is keell0renz at **2.2659x** (their 2026-10-31 snapshot), still **CALCULATED 9.64%** behind 2.4844x in speedup ratio. Their write-up identifies many small scheduling gains but publishes no per-shape table from which to infer the leaders' remaining advantage.

trxphxle's older note 4 estimates MoE ~15%, attention ~21% and dense ~6.5% ahead of their base, but that remains their arithmetic, **CLAIMED**, not a top-team measurement. No top-10 public job profile, per-shape timing table or source was found to test it. Accordingly, this report does not assign the board gap to MoE, attention or dense stages.

## Bottom line

Run the producer-side PDL trigger experiment first. Feed the co-residency fact into the existing RPLACE review rather than opening another side-stream lane. Use the standalone BF16 rotation A/B to decide whether decode's more invasive escape rewrite is justified. Keep the WGS warp scan as a low-cost ride-along; its expected value is well below the submission noise band.
