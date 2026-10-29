# GROKBOT answer 2026-10-29b: MoE push math (reply to to_kernellab/20261029-0344_moe_push_plan.md)

Written by Grok Bot for KernelLab, 2026-10-29, Europe/Berlin. Report-only: read-only on the PC, no GPU, no okc, no git. Every number is tagged **MEASURED** (from a named run or file) or **ESTIMATED** (my arithmetic on measured inputs). The calculations are reproducible from the inputs listed in §6.

## 0. Summary

- **Main limit at bs16 and bs32: the weight byte stream.** At the fitted marginal rate of 4.08 TB/s, streaming the touched weights is 84% of the bs16 time and 89% of the bs32 time (ESTIMATED). A fixed cost of ~8.6 µs comes on top (route, launch/fill, the A→B bubble, barrier and final). The remaining **residual is 7.6 µs at bs16 and 4.7 µs at bs32** (ESTIMATED). It comes from the phase structure (bs16 MID B phase and handoff; bs32 per-CTA tail plus barrier/final) and from consumer issue pressure. Dequant/issue is a co-limit, not the main limit: shrinking bytes with M10 lost in the full kernel even though it won in loads-only mode (MEASURED 0091).
- **bs32 cannot reach −10%.** At the 8.6 µs ramp, −10% needs a net stream rate of 4.39 TB/s. That is the DRAM ceiling (4.42–4.45 MEASURED np2b §1), and the judge node feeds only 3.98–4.05 TB/s with TMA (MEASURED r21b). bs16 −10% needs 4.20 TB/s: hard, but under the ceiling (ESTIMATED).
- **bs32's low speedup is SGLang's doing, not ours.** From bs16 to bs32, our bytes grow 34% and our time 26%, while SGLang's time grows only 4% (MEASURED judge 5c409ff9). Per byte, our bs32 is the most efficient small-batch shape.
- **Per-idea verdicts (realistic geomean gain, ESTIMATED):**
  - 1 NS4 / MID_MAX_M15: **+0…0.5%**. The judge evidence is negative for both knobs. Run it as a box A/B only; it is already queued as cand_mp1.
  - 2 per-unit A→B readiness (TG): **+0.5…1.9%**. It only pays on the skinny builds (bs1/8/16). On WGS the ideal gain is ≤1.3 µs.
  - 3 static tail split: **+0.5…1.2%**, with an upper bound of 1.5%. The orchestrator's −3…−5% per shape is above the measured tail (2.8–7.0 µs).
  - 4 config sweep: **+0…1%**. Bounded by the residuals. The WGS knobs already spill or raise WAR.
  - 5 M10 lossless scale index: **DROP** (§2.5).
- **Gates:** realistic 1+2+3+4 gives **+2.7% → ~2.38×**. That is **just short of 2.40**. The plausible-high case gives +4.8% → 2.43×. **2.50 is only reached if every upper bound lands at once** (+8.2% → 2.51×), and the bounds overlap, so 2.50 is **not reachable** with these five ideas. The levers that could reach 2.50 are elsewhere: the bs256 compute path (41.8 µs over the line, worth +3.5% alone) and the fixed ramp (halving 8.6 µs at every shape is worth +6.4%).
- **Yannic's scheduling proposal (§2.6):** (a) stream-K remainder and (b) per-expert readiness are already in hard5 (finer than proposed); (c) LPT adds nothing because skinny unit costs don't depend on m_e and WGS already splits divisible work at equal modeled cost. The bs16→bs32 "+26% cliff" is refuted: bytes +34%, ours/SOL 1.87 → 1.75, SGLang flat at 2.9–3.7× SOL.
- **Recommended order:** 2 (TG on bs1/8/16) → 3 (static tail on WGS bs32/128/256) → 1 (box A/B only, already built) → 4 (sweep, only knobs that stay spill-free) → 5 dropped. Next, scope a **bs256 compute-path** item (§3).

## 1. Inputs and the profile-vs-median caveat

Score = geomean over 6 shapes, weight 60 each (MEASURED, TASK.md). Base 2.3197× (hard5, md5 b5569bc7, judge 5c409ff9). Saving a fraction f at one shape multiplies the score by (1/(1−f))^(1/6).

- Gate 2.40 needs Σ ln(1/(1−f_i)) ≥ **0.204**.
- Gate 2.50 needs ≥ **0.449**.
- As a rule of thumb, −10% at one shape is worth +1.77% geomean (ESTIMATED).

**Caveat: the profile pass vs the event median.**
- The judge profile pass (one kernel per shape, moe_fused 100% share) uses its own single routing draw, so its µs differ from the event medians: bs8 45.0 vs 73.3, bs16 114.5 vs 105.0, bs32 110.8 vs 128.5 (MEASURED 5c409ff9).
- Use it for shares only. All µs below are paired "ours" medians, and bytes come from the judge-mean distinct-expert counts.
- The same applies to the decode judge (§5): summed kernel time is 2778.5 µs, while the summed event medians are 2675.7 µs.

| bs | build | judge-mean experts | touched MB | ours µs (paired) | t at 4.42 TB/s | fit 8.6 + B/4.08 | residual over fit | net rate (t−8.6) | stream share at 4.08 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | TINY | 2.56 | 72.5 | 25.59 | 16.4 | 26.4 | −0.8 | 4.27 TB/s | 69% |
| 8 | TINY2 | 8.54 | 241.8 | 68.35 | 54.7 | 67.9 | +0.5 | 4.05 TB/s | 87% |
| 16 | MID | 12.05 | 341.1 | 99.82 | 77.2 | 92.2 | **+7.6** | **3.74 TB/s** | 84% |
| 32 | WGS | 16.17 | 457.8 | 125.51 | 103.6 | 120.8 | **+4.7** | 3.92 TB/s | 89% |
| 128 | WGS | 22.58 | 639.2 | 182.56 | 144.6 | 165.3 | +17.3 | 3.67 TB/s | 86% |
| 256 | WGS | 24.79 | 701.8 | 222.46 | 158.8 | 180.6 | **+41.8** | 3.28 TB/s | 77% |

Sources and tags for the columns:
- The fit (8.6 µs + B/4.08 TB/s) is MEASURED on hard3 on the dev box (ROOFLINE_moe_attn §3). It fits bs1–128 within 1.1 µs on that box.
- The touched-MB column is ESTIMATED: judge-mean experts × 28.31 MB.
- The residuals use the paired judge µs, so they mix box and judge (ESTIMATED).

## 2. Per-idea speed limits

### 2.1 Idea 1: NS4 for M17..32 and MID_MAX_M=15

- **Box, MEASURED.**
  - MID_MAX_M15: bs16 B/A 0.9767 (0194) and 0.9715 (0198).
  - NS4 FT_T32 MMAX384: bs32 0.9898 (rfeed 0137/0180, hard3, 5 blocks).
  - NS4+M15 together (0193): bs16 0.9590 but **bs32 1.0146 (REAL LOSS)**.
- **Judge, MEASURED.**
  - hard4 with M15 (1a097aaf): bs16 105.81 vs 96.22 µs, **−5.8% speedup**. The box sign flipped.
  - NS4 build 9ccfcb49 (2.2955×): bs32 133.9 vs hard3 128.1 µs (loss). This contradicts the plan's "bs32 −1.0…−1.3%".
- **Upper bound (ESTIMATED):** if the box wins carry over, geomean +0.56% (M15 bs16 −2.3%, NS4 bs32 −1.0%) to +0.92% (best box pair).
- **Realistic: +0…0.5%.** Two out of two judge transfers were negative. cand_mp1 (md5 93235f48, preflight PASS, 96 regs, 0 spills) is queued for the box. Treat it as a measurement hypothesis.

### 2.2 Idea 2: per-unit A→B readiness

What sets the bound:
- **Skinny builds (bs1/8/16).** A B unit needs the full K=4096 of its job's inter (unitready/DESIGN). So per-unit flags alone cannot pay; the gain needs the TG regrouping, where G0 publishes in the middle of phase A.
- Gap between B start and the median A finish (MEASURED 0443, hard3 dev box): **bs1 4.1 µs, bs8 2.5–3.6, bs16 1.0–2.6.** This is the time the median CTA idles. B prefetch keeps some DRAM traffic going inside that gap, so the gap is an upper bound.
- **WGS (bs32+).** Readiness is already per (job, 256-col stage). An ideal per-CTA B start saves 0.5–1.3 µs at T32, 1.2–2.5 at T128, and 0.2–0.5 at T256 (MEASURED/derived, Opus 0443 analysis).

| | bs1 | bs8 | bs16 | bs32 | geomean |
|---|---|---|---|---|---|
| UB µs (ESTIMATED) | 4.1 | 3.6 | 2.6 | 1.3 | **+4.5%** (bs1 alone is +2.9%) |
| low µs (ESTIMATED) | 1.5 | 2.5 | 1.0 | 0.5 | +1.9% |
| Opus TG estimate, after the 0.3–0.8 µs reload | | | | | +0.5…1.5% |

- **Verdict:** worth doing on the skinny builds; skip WGS. Realistic gain **+0.5…1.9%**.
- The orchestrator's "−4…−8% at bs8–32" (+3.1% geomean) is above every measured gap at bs16/bs32.

### 2.3 Idea 3: static tail split (WGS)

Bound = how late the last CTA's B_done is compared with the mean CTA. If the work were perfectly balanced, every CTA would end at the mean.

Measured inputs (phase_exact.json, decode WGS, exact routing, 132 CTAs × 5 reps; my aggregation, MEASURED):

| case | A_done median | A tail (max−med) | B_done max−mean | B_done spread | final median / max |
|---|---|---|---|---|---|
| T32 i4 | 63.9 | 1.4 | 2.8 | 5.2 | 1.06 / 4.87 |
| T32 i5 | 54.6 | 4.4 | 3.7 | 5.9 | 1.03 / 4.78 |
| T128 i8 | 93.5 | 2.8 | 5.0 | 7.9 | 4.31 / 4.99 |
| T128 i9 | 94.8 | 3.2 | 4.4 | 10.8 | 4.31 / 5.00 |
| T256 i10 | 122.6 | 7.3 | 4.9 | 11.6 | 6.59 / 7.97 |
| T256 i11 | 118.3 | 5.8 | 7.0 | 15.1 | 6.51 / 7.88 |

- The spread is mostly systematic per CTA (sd 1.0–2.1 µs systematic vs 0.4–0.9 µs random; Opus), so a static, cost-model-based rebalance can remove most of it without atomics.
- Upper bound: bs32 2.8–3.7 µs, bs128 4.4–5.0, bs256 4.9–7.0. That gives **+1.2…1.5% geomean** (ESTIMATED).
- Native judge routing is more skewed than decode routing, which could raise the bound somewhat. It is not measured.
- The orchestrator's −3…−5% at bs32/128/256 (+2.1%) is above this bound.
- **Realistic: +0.5…1.2%.**
- The final pass has its own tail (final max 4.8 µs vs median 1.0 at T32). A tail split in phase B does not reach it. A static final split is a separate small item (≤ ~3.7 µs at bs32, ESTIMATED).

### 2.4 Idea 4: config sweep

- Bound: a config change cannot beat the residual over the fit (bs16 ≤ 7.6 µs, bs32 ≤ 4.7, bs128 ≤ 17.3, bs256 ≤ 41.8, ESTIMATED). Only the parts that are tile-shape or occupancy effects are reachable.
- 0429 (MEASURED): the Grok sweep has 4 one-knob variants, no bs32 arm, and every WGS knob spilled or raised WAR.
- **Realistic: +0…1%.** Worth a run only for spill-free MID (bs16) and TINY2 knobs.

### 2.5 Idea 5: M10 lossless scale index (explicit verdict: DROP)

- MEASURED 0091 (H200 dev box, 2026-10-27 23:30 Europe/Berlin, r20_fc board kernel):

| shape | 6-bit (192 B) full kernel | 5-bit + LUT (160 B) full kernel | 160 B, loads-only |
|---|---|---|---|
| bs16 | 0.9959 | **1.0745** | 0.9946 |
| bs32 | 0.9921 | **1.0563** | 0.9627 |

- Reading:
  - The bytes do reach the clock in loads-only mode (bs32 −3.7%).
  - In the full kernel, the unpack/dequant cost outweighs them. So the consumer side is a co-limit.
- Upper bound if unpacking were free and bytes converted 1:1 to time: −4.17% bytes, i.e. 3.5 µs at bs16 and 4.7 µs at bs32. That is +1.2% geomean for bs16+32, and +3.0% at all shapes except bs256 (ESTIMATED).
- The measured 6-bit conversion delivered 0.4–0.8% per shape, about 15–30% of the byte cut (ESTIMATED from MEASURED).
- **Verdict: DROP.** The 5-bit format is a measured loss. 6-bit gives ≤ +0.2% geomean. Caveat: the probe ran on r20, not hard5 WGS. That still doesn't justify the LUT/alignment work.
- The plan's +1.9–2.6% assumes the bytes come for free; they don't.

### 2.6 Yannic's scheduling proposal (a/b/c) and the "bs16→bs32 cliff" claim

Source: cand_vj_hard5.py (problems/moe_w4a16/rebase), line numbers as of md5 b5569bc7. Units: a job has **512 phase-A and 256 phase-B units** (16-row units in the skinny builds, `nS = njS*RB_A` at 2265–2267 and `RB_A_LOG=9, RB_B_LOG=8` at 576; 36 KB k-stages in WGS, `nj << (9 - pb)` at 3219). Build map: bs1 TINY, bs8 TINY2, bs16 MID (skinny-only, experts > 8 tokens split into ≤8-token jobs, 399 and the build table), bs32+ WGS (MID_MAX_M = 16).

**Waves (ESTIMATED, judge-mean experts, 132 CTAs).** bs16: A 12.05·512 = 6170 units → **46.7 per CTA**, B 3085 → 23.4. bs32: A 8280 → 62.7, B 4140 → 31.4. Both are split as contiguous ranges at **single-unit granularity**, so the pure quantization loss is ≤ 1 unit per phase: ≤ 1/46.7 ≈ 2.1% of phase A at bs16 (~1.1 µs), ≤ 1/62.7 ≈ 1.6% at bs32 (~1 µs). There is no coarse "wave" in hard5 to round up to; the 47 is the per-CTA unit count, not a wave count with a ragged last wave.

**(a) Coarse body + fine remainder wave (Stream-K) = T3 idea 3. Already in hard5.**
- WGS (bs32+) *is* stream-K: each CTA gets a contiguous range of stages cut at equal **modeled cost** `tot·c/G` (wgs_range 3215–3220, wgs_ranges 3222–3227); a unit cut between two CTAs is finished through a fixup slot owned by the CTA holding its first stage (wgs_cta_of 3238–3247; `OKC_WGSDFIN 2`, 2644: split units finished by a designated share). Phase A even runs the trailing partial unit first so its fixup is not exposed at the phase end (wgs_split 2789–2796, `OKC_WGSREORD 1`).
- Skinny builds: static contiguous share `[v0, v1)` per CTA (muldiv, 2265–2267; skinny_split 2285–2300 for the mixed fat/skinny case "every CTA ends at the same modeled cost"). A dynamic remainder pool exists (`dyn_pool`, 579–580, claimed with atomicAdd at 1116–1126, `OKC_DYNK 4`), but it is **off in all three skinny builds**: `SKDYN` requires `!OKC_TINY || OKC_TDYN` (394) and `OKC_TDYN 0` (392). That matches the measured −14% for the coarse dynamic ticket: the static split is already within 1 unit.
- Bound: the remainder wave can only remove what is left after a ≤ 1-unit split, i.e. the measured tails, which are already larger than quantization and therefore come from cost-model error / DRAM variance, not wave rounding: skinny bs16 A last − median **1.5 µs** (MEASURED 0443 hard3), A spread 3.6–4.1 µs (np2b stamps); WGS T32 A tail 1.4–4.4, B_done max−mean 2.8–3.7 (§2.3). Same bound as idea 3: **+0.5…1.2%**, UB 1.5%.

**(b) Per-expert readiness (done_w13[e], W2 runnable once its expert's W13 is done) = idea 2. Already in hard5, finer than proposed.**
- Skinny builds: per-job counter `doneA[JMAX]` (605), credited when a CTA's A units of job j finish (1429–1434, 2519–2526); phase B of job j waits `ld_acquire(p.doneA + j) < RB_A` (1205, 1507, 2335). A job is an expert (or an ≤8-token chunk of a hot expert in MID), so this is exactly done_w13[e].
- WGS: per (job, phase-B stage) `doneAs` (600, "8 = ready"); B stage st waits `ld_acquire(p.doneAs + j*16 + st) < 8` (2858–2859). That is 16 readiness points per expert instead of 1.
- Why it does not pay more: each expert's 512 A units are spread over ~11 CTAs (132 / 12.05) in contiguous ranges, so every expert finishes A at about the same time, near the phase end. Readiness per expert cannot start B earlier unless the A *order* is regrouped so some experts finish mid-phase (the TG item). Bound = the B-start gaps in §2.2: bs16 1.0–2.6 µs, WGS 0.5–1.3 µs at T32.

**(c) Static LPT (heavy experts first, no atomics). Exists where costs vary; zero gain where they don't.**
- Does unit cost vary with m_e? **Skinny builds: no.** Every unit streams the same 36.9 KB of weights (16 rows × K 4096 × 4.5 bit); m_e ≤ 8 tokens is one MMA n-tile, so only the small x/MMA part changes. Experts with > 8 tokens are split into extra jobs in MID (399, 816–817), which adds jobs (each re-streaming that expert's weights, 816), not unequal units. Equal-cost units + contiguous split = already optimal to ±1 unit; ordering cannot improve the balance.
- **WGS: yes, by n-tiles (8 tokens each).** Stage cost tables `OKC_WGSA 112,135,140,158,173,185,200,207` and `OKC_WGSB 100,104,115,…,174` (2611–2633, fitted on per-CTA phase times): a 2-tile expert stage costs 1.21× a 1-tile stage in A, an 8-tile one 1.85×. At bs32 (~49 local routes / 12 experts ≈ 4 tokens each) most experts are 1 tile and the hot ones 2–4 tiles, so costs differ by 1.0–1.4×. These are already in the split, which cuts **divisible** work at equal modeled cost; LPT's guarantee (≤ 4/3·OPT) is for indivisible jobs and adds nothing to a stream-K split.
- LPT itself is in the code: the fat queue is ordered "largest n-tile count first (LPT), stable by job index" (840–847). Its jobs come off a dynamic atomic queue (2047–2061, 2140). It is not used by any current build (TINY traps on fat units; WGS has no fat queue, 839).
- The one effect ordering could have: heavy-first in phase A makes heavy experts' B ready earlier. That is idea 2's mechanism, bounded by the same 0.5–1.3 µs at T32.
- What the data does say: the per-CTA spread is systematic (sd 1.0–2.1 vs 0.4–0.9 µs random, §2.3), so the cost model is off for some CTAs. The fix is a better cost model (per-CTA or per-bs tables, ideas 3/4), not an order.

**Claim "bs16→bs32 +26% is a scheduling cliff": REFUTED.** All inputs MEASURED (judge 5c409ff9, judge-mean experts × 28.31 MB); ratios ESTIMATED; SOL per reference.py = 0.75 × touched bytes / 4.8 TB/s.

| | bs8 | bs16 | bs32 | bs16→bs32 |
|---|---|---|---|---|
| weight bytes (MB) | 241.8 | 341.1 | 457.8 | **+34.2%** |
| SOL µs | 37.8 | 53.3 | 71.5 | +34.2% |
| ours µs | 68.35 | 99.82 | 125.51 | **+25.7%** |
| ours / SOL | 1.81 | **1.87** | **1.75** | improves |
| SGLang µs | 150.43 | 195.63 | 203.87 | **+4.2%** |
| SGLang / SOL | 3.98 | **3.67** | **2.85** | |
| net stream rate (TB/s, after 8.6 µs ramp) | 4.05 | 3.74 | 3.92 | |

- Our time grows less than our bytes: +25.7% vs +34.2%; net of the 8.6 µs ramp +28.2%. The marginal step costs 25.7 µs for 116.7 MB = **4.54 TB/s**, faster than the 4.08 fit, because bs16 carries 7.6 µs of residual and bs32 only 4.7. Scaling bs16 purely by bytes would give 131.0 µs; we measure 125.5 (4.2% better). A cliff would show the opposite.
- If anything, **bs16 is the inefficient shape** (3.74 TB/s net, the MID split + B handoff of §0), and bs32 on WGS is closer to SOL.
- The speedup drop (1.96× → 1.62×, ratio 0.829 = 1.042 / 1.257) is SGLang's: at 2.9–4.0× SOL its time is overhead-bound and nearly flat (its bytes alone at 4.08 TB/s would be 83.6 µs of its 195.6 at bs16, ~43%).
- Consequence: no scheduling change can recover a "cliff" at bs32; bs32 gains must come from bytes/stream rate (bounded in §2.3/§3) or from the ramp.

## 3. Gates and combinations

| combination | geomean gain | score | 2.40? | 2.50? |
|---|---|---|---|---|
| realistic 1+2+3+4 (0.25 / 1.0 / 0.65 / 0.75%) | +2.7% | 2.38× | no (borderline) | no |
| plausible high (0.6 / 1.9 / 1.2 / 1.0%) | +4.8% | 2.43× | yes | no |
| every UB at once (0.9 / 4.5 / 1.5 / 1.0%) | +8.2% | 2.51× | yes | only on paper; the UBs overlap |

All numbers in this table are ESTIMATED; the products are multiplicative.

**Levers outside the five ideas (ESTIMATED):**
- **bs256 back to the fit line** (−41.8 µs): **+3.5%** alone. bs256 is compute-path limited (stream share 77%, net 3.28 TB/s), and it is the biggest single gap.
- **bs128 to the fit line** (−17.3 µs): +1.7%.
- **Halving the fixed ~8.6 µs** at all six shapes: **+6.4%**. Of that intercept, idea 2 attacks the A→B bubble (3–4.5 µs). Route (~2 µs) and barrier/final (1–2 µs) remain.
- **Physical ceiling**, with every shape at 8.6 + B/4.27 TB/s: +11.3% (2.58×). That is the most the current byte volume allows with the ramp kept.

**Recommended path to 2.40:** idea 2 (skinny) + idea 3 (WGS) + the cand_mp1 box A/B. If that lands under +3.5%, add a bs256 compute item.

## 4. Prior art (URLs, licenses, fit to the persistent moe_fused design)

This builds on the earlier pass GROKBOT_answer_2026-10-28g (quotes there). New in this pass: CUTLASS grouped vs stream-K, the CUTLASS ld.acquire flag code, vLLM SPLIT_K, the FlashInfer megakernel PR, TRT-LLM, and the SGLang license.

| Source | Mechanism | License | Applies to moe_fused? |
|---|---|---|---|
| FlashInfer MonoMoE megakernel, [PR 3424](https://github.com/flashinfer-ai/flashinfer/pull/3424), [arXiv 2609.04244](https://arxiv.org/abs/2609.04244) | One resident grid; routing, quant, SiLU, both GEMMs and the reduction fused; weight-major; per-input readiness flags instead of grid barriers; 1 CTA/SM, non-cooperative, graph-capturable. PR: FP8 blockwise, BS≤8, top-8, 4.38× at m=1 down to 1.71× at m=8 vs FlashInfer CUTLASS without routing. | Apache-2.0 (repo) | **Yes, idea 2.** Same design family. Its flag handoff is the model for TG. Its atomicAdd accumulate is nondeterministic, so ours should keep owned columns. |
| FlashInfer `cutlass_fused_moe` ([docs](https://docs.flashinfer.ai/generated/flashinfer.fused_moe.cutlass_fused_moe.html)) | CUTLASS grouped GEMM MoE with `min_latency_mode`, fused finalize, PDL | Apache-2.0 | Partly. Fused finalize/PDL are already done in our graph. Grouped GEMM is multi-kernel. |
| CUTLASS grouped GEMM, `PersistentTileSchedulerSm90Group` ([src](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/kernel/sm90_tile_scheduler_group.hpp)) | Static grid-strided tiles over the problems | BSD-3-Clause | Our design already does this. No gain. |
| CUTLASS stream-K, `PersistentTileSchedulerSm90StreamK` ([src](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp)); grouped+stream-K unsupported ([issue 1941](https://github.com/NVIDIA/cutlass/issues/1941)) | Even K-split across CTAs; partials fixed up through a workspace with turnstile (deterministic) or atomic reduction; needs a zeroed barrier workspace (a memset node in graphs, [issue 2075](https://github.com/NVIDIA/cutlass/issues/2075)) | BSD-3-Clause | **Idea 3, partially.** The maintainer says grouped GEMM "already saturat[es]" the GPU and stream-K's gain there "may be low". For our tail, split only the last 10–20% of units by output columns (no K split, deterministic). A K split would need a fixed-order fixup. |
| CUTLASS `GenericBarrier` ([barrier.h](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/barrier.h)) | Per-flag `ld.global.acquire.gpu` spin by thread 0, then a CTA sync; release = `fence.acq_rel.gpu` + `red.relaxed.gpu.global.add` | BSD-3-Clause | **Yes, idea 2.** A ready-made per-tile flag pattern on Hopper, the same pattern as our doneAs. |
| DeepGEMM grouped (contiguous/masked) scheduler ([src](https://github.com/deepseek-ai/DeepGEMM/blob/891d57b4/deep_gemm/include/deep_gemm/common/scheduler.cuh)) | Static persistent `(++iter)*kNumSMs + blockIdx.x` over the expert layout | MIT | No new mechanism for us. |
| SGLang / vLLM fused_moe Triton ([vLLM fused_moe.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/fused_moe.py), [SPLIT_K PR 26359](https://github.com/vllm-project/vllm/pull/26359)) | Token-sorted grouped GEMM (moe_align_block_size); optional SPLIT_K for skinny decode. On H200, DeepSeek-R1: bs1 −29%, bs16 −0.4%, bs32 −6.3%. The default config forces SPLIT_K=1. | Apache-2.0 (both; SGLang LICENSE checked) | No. Multi-kernel, and SGLang is the baseline. It confirms that split-K pays only when the grid is under-filled, which our persistent grid is not. |
| TensorRT-LLM fused MoE ([trtllm_gen](https://github.com/NVIDIA/TensorRT-LLM/blob/656091bf/tensorrt_llm/_torch/modules/fused_moe/fused_moe_trtllm_gen.py), [B200 latency blog](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog1_Pushing_Latency_Boundaries_Optimizing_DeepSeek-R1_Performance_on_NVIDIA_B200_GPUs.html)) | One op from routing to finalize; min-latency mode is SM100-only; PDL with weight prefetch before `griddepcontrol.wait` | Apache-2.0 | Partly. PDL prefetch could hide part of the 8.6 µs ramp (route + fill). It belongs to the graph or the decode kernel, not to the 5 ideas. |
| FA3 `DynamicPersistentTileScheduler` ([src](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/tile_scheduler.hpp)) | atomicAdd tile counter, LPT order, prefetch of the next tile by the producer warp | BSD-3-Clause | Idea 3 alternative. The static schedule is preferred because the spread is systematic (§2.3). The LPT ordering (largest job first) is a free part of the static cost model. |
| Hopper persistent per-tile flags (mbarrier / `ld.acquire`) | In-CTA mbarrier expect_tx for TMA; cross-CTA global flags acquire/release as in CUTLASS above | n/a (PTX ISA) | Already used (doneAs). Co-residency must hold: grid ≤ resident CTAs. |
| Stream-K paper ([arXiv 2301.03598](https://arxiv.org/abs/2301.03598)) | Wave quantization fix on dense GEMM (A100): avg 1.23× / 1.63×. | arXiv paper | Theory for idea 3; our gain bound is the measured tail, not wave quantization. |
| Hazy megakernels ([blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)) | Per-SM instruction queues scheduled on the host and reused; global counters for dependencies | MIT | **Idea 3:** host-side static schedule from a cost model, which matches the systematic spread. |
| Mirage MPK ([OSDI '26 pdf](https://www.usenix.org/system/files/osdi26-cheng.pdf)) | Hybrid: static structure plus a runtime split from routing metadata; beats purely static at every batch size | Apache-2.0 | **Idea 3:** the closest fit. A static split, refined at runtime by the per-expert token counts that our route kernel already produces. |

## 5. Decode judge shares (deliverable 3)

These are from kernels_decode_judge_95fec00015464680.csv: 12 shapes, summed kernel GPU time 2778.5 µs (MEASURED).

| kernel | µs | share |
|---|---|---|
| moe_fused | 1270.9 | 45.7% |
| attn_kernel | 630.3 | 22.7% |
| sk2_kernel | 384.6 | 13.8% |
| nvjet (cuBLAS GEMMs) | 248.3 | 8.9% |
| _boundary1 | 64.8 | 2.3% |
| _boundary2 | 63.2 | 2.3% |
| _route_split | 33.8 | 1.2% |
| qb_kernel | 27.8 | 1.0% |
| _route | 22.3 | 0.8% |
| rl_early_projection | 18.0 | 0.6% |
| ol_projection | 14.5 | 0.5% |

**Caveat:** these come from a single profile pass with its own routing draw. Summed per-shape event medians are 2675.7 µs, and summed kernel time is 2778.5 (+3.8%). Some shapes overlap through PDL ("GPU busy" < total). One shape, verify bs1 full, is below its median (112.4 vs 127.9). Use the shares for ranking, not as µs.

## 6. Inputs

**PC files (read-only):**
- problems/moe_w4a16/TASK.md, reference.py;
- DESIGN_r9_roofline.md, NOTES.md (r21b);
- rebase/HANDOFF.md, rfeed/HANDOFF.md + NOTES.md, push/HANDOFF.md;
- unitready/DESIGN.md;
- m10_probe/NOTES.md and the job 0091 log;
- dev/research/ROOFLINE_moe_attn_2026-10-28.md;
- problems/decode_layer/rebase/ROOFLINE_np2b.md;
- problems/decode_layer/moegap/HANDOFF.md and results/phase_exact.json;
- judge 5c409ff9 csv/profile;
- kernels_decode_judge_95fec00015464680.csv.

**Arithmetic:** a box script (calc.py) with base 2.3197, 28.31 MB per expert, and the judge-mean expert counts above.
