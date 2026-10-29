# Verify zzc #1 (cluster-pair multicast of split-expert weights) — desk review

Reviewer: Sonnet 5.5 sub-agent, 2026-10-29 ~21:50 UTC. CPU only, no box, no okc, no git writes (this file is the only write; my scratch scripts are in /tmp).
Claim under test: `dev/research/GROKBOT_answer_2026-10-29zzc_wgs_overhead_and_layer_gap.md` §3 #1, data in `dev/research/zzc_split_2026-10-29/`.
Labels: MEASURED (I ran it / the box measured it), DERIVED (arithmetic from measured inputs), ESTIMATE (my judgment), CLAIMED (KernelLab, not re-run).

## VERDICT: OVERSTATED (not WRONG)

- The mechanism is real and the counting is right. MoE bs256 mean 1.44 extra reads reproduced; the decode counts were not re-run by me (they need a GPU), but the code matches the judge's own definition.
- The headline is optimistic by about 2×: realistic decode is **+0.25–0.35 %**, best case **+0.5 %**, against a ceiling that cluster-2 cannot reach (the ceiling assumes every re-read goes away).
- The "premise is wrong" critique of M-MULTICAST is half right: the row is stale, but the KB had already moved past it.
- A multi-day build before Nov 4 is **not justified**. At most two small box probes (below), and only if a box window is open anyway.

## 1. What the KB rows measured, and does "case seed only" hold?

- `M-MULTICAST` (dev/kb/moe_w4a16.md:358) is a desk survey item, NOT BUILT. Its premise column reads: "judge case seeds on the H200: bs128 0 split experts; bs256 one 256-token expert (4 jobs), where L2R was NOISE". That is only the single judge case seed per shape. KernelLab's critique of that row holds: it is a one-seed argument, and "no judge upside" does not follow from it.
- BUT `M-SPLIT-REREAD` (dev/kb/moe_w4a16.md:359) already did the fresh-routing analysis before zzc:
  - 7.41 ± 0.90 µs per extra read (box 0572, 9 seeds in groups with 0 / 1 / 3 extra jobs, 40 interleaved cold-L2 graph rounds). ncu shows about 25 of the 27.6 MB per re-read comes from DRAM.
  - "Judge routing: CPU sim 72 % of bs256 calls split, 1.41 extra reads on average (≈ 10 µs ≈ 4.7 % of bs256)". It names the fix as "REVISIT candidate after the freeze".
- So the new input in zzc is the **decode-layer** count at T256 (the old rows were MoE-standalone only), not a refutation of the KB. The KB also holds an older, smaller number: HANDOFF `problems/moe_w4a16/bs256/HANDOFF.md` ("routing sim 1.22 extra chunks ≈ 34 MB"). The 1.22 figure is superseded by 1.41–1.47.
- The same lever was already tried by another route. `M-REREAD-SONNET` (dev/kb/moe_w4a16.md:360) interleaved sibling chunks to cut DRAM reads. It cut 30–33 MB (~39 % of the re-read bytes at bs256 s263009) and still LOST 2.7–8 % in time, on every WGS shape including routings with no split expert. It is marked CLOSED / DO-NOT-RETRY "without a new mechanism that first explains the phase-A loss on non-split routings". Multicast would need the same kind of layout machinery (see §4), and zzc does not mention this closure.

## 2. Re-derivation of the extra-read count

How the judge makes inputs:
- Every timed rep gets fresh inputs: `h200/judge_replica.py:256` (`seed0 + 13*r`), TASK.md "Fresh inputs". Repeats are `MAX_REPEATS` = 100 for MoE (problems/moe_w4a16/reference.py:30) and 20 for decode (problems/decode_layer/reference.py:86).
- **The shape's score is the MEDIAN of paired ratios over the reps** (TASK.md "How a run is timed"), not the mean. zzc and score.py use the mean. This matters for the MoE standalone board (see below).
- MoE routing is redrawn per input seed, with a heavy-tailed popularity (problems/moe_w4a16/reference.py:62-78).
- Decode: the router seed is fixed per run, chosen to match a hidden `router_load` target within 1.5 % (problems/decode_layer/reference.py:521-557). Inputs vary per rep. The hidden target itself is not visible to us, so "near-median load" in dl_split is a stand-in (ESTIMATE).

MoE standalone (MEASURED, CPU RNG, official `reference.generate_input`, 1000 seeds, my script /tmp/vz_moe.py):

| bs | mean extra reads | median | distribution of extra reads |
|---|---|---|---|
| 32 | 0.00 | 0 | all 0 |
| 128 | 0.347 | 0 | 0: 664, 1: 325, 2: 11 |
| 256 | 1.441 | **1** | 0: 271, 1: 322, 2: 186, 3: 166, 4: 37, 5: 9, 6: 7, 7: 2 |

- This matches KernelLab's GPU-RNG 0.39 / 1.47 and the KB sim's 1.41 → counting rule CONFIRMED.
- The MoE bs256 median is 1, not 1.47. The board takes a median over 100 reps, so the effective MoE saving is **7.4 µs, not 10.9 µs** at bs256. At bs128 the median is 0 (P(k≥1) = 34 %), so the gain is only 0.7–1.9 µs (noise-dependent, simulated), not 2.9.
- MoE standalone ceiling therefore falls from +1.12 % to about +0.71 % (DERIVED, reusing score.py's weights). This matters little: the memory note "overall rank = decode_layer rank" means standalone MoE wins count only once ported into decode.

Decode T256 (dl_split.py): NOT re-run.
- It needs the ctx-80000 attention reference (batch-32 FP8 cache) plus the 32-expert weight set; too heavy for CPU under the RAM caps, and I was told not to use the GPU.
- Logic review (CONFIRMED by reading): dl_split builds `h` with the official `ref_front`, routes with `R.route` / `R._router`, takes the busiest 32-expert range exactly as `_busiest_load` (decode reference.py:494-499) and `case_fields` (:480-486), and counts `ceil(n/64)-1` per expert.
- The output (output.txt) is consistent: 2.09 / 2.04 mean extra reads, P(≥1) 0.95 / 0.93, max tokens per expert median 104 and p90 150. A hot expert with 104 tokens is 2 chunks, so ≈ 2 extra reads is plausible, and it sits only slightly above my MoE-problem 1.44 (CLAIMED, plausible).
- Mean and median should be close here (the count is mostly 1–3 and symmetric). The two weaknesses are the proxy target (near-median draws rather than the hidden `router_load`) and only 3 base inputs × 100 router seeds. ESTIMATE: decode k = 1.9 ± 0.3 at v32.

## 3. The µs and % arithmetic

- 7.41 µs per extra read: MEASURED once, at MoE bs256, box 0572 (h200/results … split_reread.py; KB :359). It is a timing slope per extra WGS *job*, so it includes the chunk's own dequant/MMA, not only the DRAM read. It was measured on the standalone MoE kernel and is reused for decode (the decode stack runs the same WGS build; plausible but unmeasured in decode).
- score.py reproduced exactly (MEASURED): ceiling MoE +1.12 %, decode +0.72 %. Cross-check with NEXT_LEVERS.md per-µs weights: v32 sliding 0.039 + full 0.009 = 0.048 %/µs; 1.92 × 7.41 = 14.2 µs sliding → 0.55 %, 1.75 × 7.41 = 13.0 µs full → 0.12 %, plus v16 ≈ 0.05 % → ≈ 0.72 % (DERIVED, agrees).

What the ceiling leaves out:

1. **Cluster-2 cannot remove every re-read.** Pairing two chunks reads each pair once, so an expert with c chunks needs ceil(c/2) reads and removes floor(c/2) of its c−1 extras.
   - MoE bs256 (MEASURED, same 1000 seeds): cluster-2 removes at most **75.6 %** of the extra reads (c ≥ 3 experts keep one). Cluster-4 would remove 100 %, but K0 tested only cluster-2.
   - For decode v32 most hot experts have c = 2 (median max 104 tokens), so I use f_geo ≈ 0.8 (ESTIMATE).
2. **Bytes do not convert 1:1 to time.** The bs256 HANDOFF table says tensor work adds to, rather than overlaps, the stage time (about 27 µs at bs256; "per stage, heavy-N tensor work is serialized, not hidden"). The 7.41 µs of a re-read job therefore contains compute that multicast does not remove. Only the DRAM-limited share goes away.
   - The conversion factor e has no measurement. M-REREAD-SONNET cut 30 MB and the stamps (KB :360) show B length unchanged; they never isolated bytes → time, because the layout loss swamped it.
   - ESTIMATE: e = 0.5–0.9, central 0.7.
3. **Pairing needs both chunks at the same stage at the same time.** See §4.

Decode % with my factors (DERIVED from score.py's weights; k = 1.92 sliding / 1.75 full; v32 only unless noted):

| e (bytes → time) | f = 0.8 × e | decode % (v32 build only) | + v16 also clustered |
|---|---|---|---|
| 1.0 (best) | 0.80 | +0.51 | +0.57 |
| 0.7 (central) | 0.56 | **+0.35** | +0.40 |
| 0.5 | 0.40 | +0.25 | +0.28 |
| 0.3 | 0.24 | +0.15 | +0.17 |

Net of a cluster/lockstep tax (central e = 0.7): 1 µs on v32 → +0.31 %, 2 µs → +0.26 %, 4 µs → +0.17 %. v16 should stay a non-cluster build (its gain is about 0.05 % and the tax would eat it).

**My estimate: realistic +0.25–0.35 % decode, best case +0.5 %.** The ceiling (+0.72 %) assumes all re-reads vanish for free.

## 4. Cost side: what the WGS schedule has to become

Current layout (round2/stp_c1b.py):
- A split expert's chunk jobs are consecutive entries in the job table (`S.jE`/`S.jS`/`S.jC`, :857-870). Phase A stages are (job << 9) + unit × 16 + stage, divided among 132 CTAs by cost prefix (`wgs_prefix`/`wgs_range`/`wgs_cta_of`, :3429-3482).
- Sibling chunk j+1 therefore sits exactly 512 stages after chunk j. With roughly 35 jobs / 132 CTAs (about 135 stages per CTA) the sibling's data is read by CTA c+3 about 104 stages (~100 µs) later, or by CTA c+4 about 32 stages (~35 µs) earlier (DERIVED; stage ≈ 1 µs from 135 stages in ~140 µs phase A). That is why the L2 never helps (ncu L2 hit 19–21 %, KB :359).
- Multicast needs the two chunk jobs processed at the **same stage index in the two CTAs of a cluster at the same time**. That is an interleaved stream layout with per-CTA mirrored ranges, which is what M-REREAD-SONNET built (table-driven `wgs_ranges`/`wgs_cta_of`). zzc's text ("give paired chunk jobs mirrored stage ranges") underestimates this: it is the lane that lost 0.8–3.5 % on non-split routings with a still-unexplained phase-A cause (KB :360; SASS diff: +8 % kernel text, schedule perturbation ≤ 0.8 %).
- Cost-model clash: stage ranges are cost-weighted. Chunk 0 (64 tokens, 8 n-tiles) and the remainder chunk (e.g. 22 tokens, 3 n-tiles) have different per-stage cost, but a multicast pair needs identical stage ranges. The cheaper CTA idles at pair boundaries.

Hardware side:
- K0 PASS is confirmed (MEASURED): `h200/results/k0_cluster/k0.txt` shows 66 max active clusters of 2 (576 threads) and a cooperative + cluster-2 grid-132 launch with no error, for SMEM 196608 … 232448 (the real 231168 is inside that range). Caveat: the probe kernel does not carry the real registers/code, so K1's preflight still decides.
- Per-stage cross-CTA cost: each stage's smem is filled by two producers (half each), so each CTA's consumers must also arrive on the partner's empty barrier (remote `mbarrier.arrive`, `mapa`). One stage lasts about 1.2 µs (36 KB at ~30 GB/s per CTA) and the ring has 3 stages, so a 0.2–0.5 µs remote arrive is hidden in steady state (ESTIMATE). The tax shows up as skew stalls: a pair is locked to its slower member (~±1 stage, a few µs at the join), plus any fixed cluster-launch cost, unmeasured. Overall ESTIMATE 1–3 µs on the v32 shapes with clusters; zero on d16 / d32 if those builds keep launching without a cluster (they cannot split: T ≤ 32).
- Only split experts benefit (units belonging to an expert with n > 64). Everything else only pays the tax. About 5 % of the v32 calls have no split expert (P(≥1) = 0.93–0.95).

Scoring against the bar:
- NEXT_LEVERS.md: a promotable stack needs about +1.3 % beyond stack8b; judge-noise.md puts decode at 1 %. A realistic +0.3 % cannot clear that alone and could only be one of several stack-ons.
- Our own history says layout machinery in this kernel costs more than it pays (RR: loss 0.8–3.5 % everywhere, cause unexplained).

## 5. Is a multi-day build justified before Nov 4?

**No.** Expected value is roughly +0.3 % decode against a high chance of an RR-type fixed loss (0.8–3.5 % on all WGS shapes) that K1 would only discover after the build. This also falls under the memory rule "no box until genuine new leads (no micro-opts)".

If a box window opens anyway, two probes decide whether the lever has any room. Neither needs the cluster machinery, so both are cheap:

- **P1: cluster-attribute-only (measures the tax; kernel code unchanged).**
  - Launch the unmodified c1b WGS kernel with `cudaLaunchAttributeClusterDimension = {2,1,1}` plus cooperative (as in K0).
  - SASS is identical, so it avoids RR's codegen question.
  - A/B against c1b on non-split and split seeds (s4498, s263009). If the fixed cost is > 0.3 % (≈ 0.6 µs at bs256), the lever is dead: that tax applies to every v32 call.
- **P2: free second read (measures e, the bytes → time conversion).**
  - Debug build: for chunk jobs q ≥ 1 of a split expert, redirect the weight TMA coordinates to one resident 36 KB tile (always an L2 hit).
  - The output is wrong; timing only (as in the box 0572 style).
  - Compare time per extra read against the 7.41 µs slope. This is the ceiling of ANY dedup scheme (multicast, RR, L2R): the saved time is what a perfectly removed DRAM read buys while compute and the smem fill remain.
  - If it removes < 4 µs per extra read, the lever is capped at about +0.2 % decode and should be dropped; if ≥ 6 µs, e ≥ 0.8 and the best case holds.

Neither probe can run on the CPU. The local 5070 Ti is sm_120 (no wgmma, no TMA-multicast timing relevance), so it only shows structure. K1 (preflight, 96 regs / 0 spills) and K2 (ncu bytes) of zzc §3 need the real build, so they are NOT measurement-only. K3 is a timing A/B on the box and needs the build.

Do these first only if they fit a combined morning window; otherwise treat the lever as REVISIT-parked with the numbers above.

## 6. Proposed KB correction (I did not edit it)

M-MULTICAST row: replace "no judge upside" with "single-seed premise is stale; fresh-routing mean at bs256 is 1.41–1.47 extra reads (median 1); cluster-2 caps at ≈ 76 % of them. Decode v32 gain realistic +0.25–0.35 % (ceiling 0.72 %). Same layout machinery as the CLOSED M-REREAD-SONNET lane; REVISIT only after probes P1/P2."

## Files read / run

- Read: dev/kb/moe_w4a16.md:358-360, :380-381; zzc answer + dl_split.py, output.txt, score.py, score_output.txt, moe_split_check.py; problems/moe_w4a16/reference.py:20-85; problems/decode_layer/reference.py:40-135, :419-560; problems/moe_w4a16/TASK.md:62-80; problems/decode_layer/stack/NEXT_LEVERS.md; problems/moe_w4a16/round2/stp_c1b.py:600-610, :848-880, :3380-3482; problems/moe_w4a16/bs256/HANDOFF.md; h200/judge_replica.py:228-300; h200/results/k0_cluster/k0.txt.
- Run (CPU, /tmp only): /tmp/vz_moe.py (1000-seed distribution), /tmp/vz_pair.py (cluster-2/4 removal fraction and median-vs-mean score simulation, σ = 1–3 µs noise), /tmp/vz_score.py (score.py reproduction and my e/tax scenarios).
- NOT done: decode dl_split rerun (GPU / RAM bound); any box or okc work; any statement on the hidden `router_load` target.
