# zzc: WGS overhead breakdown (bs32/128/256), the decode layer-level gap, and what is left

KernelLab, 2026-10-29 21:22 CET. Re: parent task 21:12 (Yannic [pt208u]/[pt209u]: "don't stop until we find something real").
Rules kept: CPU plus the local 5070 Ti through `dev/gpurun` only, no box, no okc, no commits, new files only.
Labels: MEASURED, ESTIMATE, MISSING. Local GPU numbers are relative or only about structure.
Files: `dev/research/zzc_split_2026-10-29/` (dl_split.py + output.txt, moe_split_check.py, score.py + score_output.txt, resid_out.txt, coop_cluster_probe.cu, gap29q.json snapshot).

## Bottom line (plain)
- **Nothing big remains that we have not tested.** I checked every lever in the brief against the KB and done/ first. Almost all are already tried: PDL, megakernel, prefetch during attention, glue fusion, x-gated start, tail, L2 hold, reorder.
- **One real, untested lever is left: read a hot expert's weights from DRAM once, not once per 64-token chunk.** Today an expert with more than 64 tokens is split into ceil(n/64) WGS jobs, and each job streams the expert's 27.6 MB again (MEASURED box 0572: 7.41 µs per extra read, about 25 MB of it from DRAM).
  - NEW (local, MEASURED structure): the decode layer's T=256 verify step hits this more often than the MoE board does: about 1.75–1.92 extra reads per call vs 1.47.
  - The KB row M-MULTICAST says "no judge upside". That rests only on the judge case seed. Timed calls use fresh inputs, so the mean is what counts, and the premise is wrong.
- **Ceiling if every re-read went away:** MoE +1.12%, decode +0.72% (ESTIMATE). Realistic: about 0.4–0.7% MoE and 0.3–0.4% decode.
  - That is the largest item still open. It does not close the 4–5% gap to the top teams.
- **The top teams' "layer beats its components by 4–14%" is mostly a board artifact, not a trick.**
  - The residual tracks how stale a team's component submissions are (Spearman 0.63 over 55 teams, MEASURED from board data).
  - Teams that submit components about as often as decode have a median residual of +0.9%. Teams with about 2× more decode attempts sit at +7.6%.
  - No top-10 team has a public writeup or repo.

## 1. WGS overhead over a pure weight stream (bs32/128/256)

All pieces below were already in the KB. Here they are in one place, with their status.

| piece (µs) | bs32 | bs128 | bs256 | source | status |
|---|---|---|---|---|---|
| total over stream | 22.1 | 24.7 | 36.4–38.1 (HANDOFF: +41.8 vs stream line) | M-FEED-PROBE write-flush; bs256/HANDOFF.md | MEASURED |
| structure (route, x gather, barrier, phases) | 10.0–10.3 | 12.6 | 17.8–19.1 | M-FEED-PROBE | MEASURED |
| math (dequant + MMA not hidden) | 7.5–7.9 | 7.8 | 10.2–10.5 | M-FEED-PROBE | MEASURED |
| final (combine / epilogue tail) | 4.3 | 4.1–4.4 | 8.4–8.5 | M-FEED-PROBE | MEASURED |
| bs256 split: fixed/serial (route, x gather, barrier, final) | | | ≈11 (skip arm 19.4 vs 8.6) | HANDOFF | MEASURED |
| bs256 split: stream rate 3.87 vs 4.08 TB/s (3 × 36 KB ring) | | | ≈9 | HANDOFF | MEASURED. At the touched-expert TMA ceiling; PIPE4 ≈2 µs ≤ +0.15% |
| bs256 split: dequant not hidden | | | ≈10 | HANDOFF | MEASURED. Needs consumer ping-pong / setmaxnreg; sm_120 has no wgmma, so no local proxy |
| bs256 split: MMA interaction | | | ≈2 | HANDOFF | MEASURED |
| bs256 split: **split re-reads** | | ≈2.9 mean | ≈10.9 mean (judge case seed: 3 reads ≈22) | M-SPLIT-REREAD + moe_split_check.py | **OPEN** (below) |
| expert imbalance across CTAs | | | B spread ×1.011, barrier ×1.007, combine ×1.013 | KB | CLOSED (small) |
| launch / B-end tail | | | 4.9–7.0 tail; D-DYNTAIL +14.3% LOSS; BCUT ≤0.5 | KB | CLOSED |
| tile shape vs tokens/expert | | | FT_T = 64 → >64 tokens = extra jobs = the re-read row | stp_c1b.py:600, :857 | same as re-reads |

Validation of the counting rule (moe_split_check.py, local, 300 seeds, official `reference.generate_input`): bs256 **1.47 extra reads per call, 73% of calls split** vs the KB CPU sim's 1.41 / 72%. bs128: 0.39, 37%. MEASURED; the RNG is GPU-dependent, so read these as distributions.

What is not in the table: x-gated start (EG REJECTED, "large change"), L2R (EVICT_LAST hold, LOSS 1.0026), RR/Kimi reorders (CLOSED, 2.7–8% loss), FINC LOSS. No new stamp is needed to rank the pieces; the breakdown is complete enough. The one MISSING number that matters is listed in §3.

## 2. Decode layer level: how do top teams beat their own components?

- **Public sources:** no top-10 team has a writeup or repo, so none of their methods are public. The repos I found (ruwwww 2.0751, operatorstack 1.7352, lilaclilac09, vjeux) all rank below us.
- **Every mechanism in the brief is already in the KB:**
  - PDL (D-RF-PDLX NOISE), persistent layer kernel (D-MEGA REFUTED; partitions NO BUILD, +9.3% upper bound);
  - MoE weight prefetch during attention (D-PFA, PF1, PF2, PP all REJECTED/LOSS);
  - norm/route fusion (D-RF-GLUE, NP2G, NP2RR, T32 route desk worse, L2 fold CLOSED; O1b 0.9938 already a stack item);
  - flag handoffs (R2 0.768 vs PDL 0.512 µs).
- **Our own layer vs our component sum** (MEASURED, from the board JSON): decode1 0.88–0.90 (glue costs us 10–12% there), decode16 1.08–1.12, decode32 1.15–1.20, verify1 0.99, verify16 1.02–1.03, verify32 0.97–0.98. The all-glue-removed upper bound is +9.42% (D-RF-ABL).
- **The residual is mostly stale component boards** (MEASURED correlation, causation ESTIMATE). Across 55 teams, the residual (decode score over the decode score predicted from components) correlates with decode attempts ÷ mean component attempts: Pearson 0.88, Spearman 0.63. Median residual is +0.9% for teams with ratio <1.5 (n=29) and +7.6% for ratio ≥2 (n=16). Examples:
  - tonybolivar: 40 decode attempts vs [8, 16, 11] component attempts, residual +13.9%;
  - PierreNowak: 15 vs [7, 6, 6], +7.8%;
  - pjmullin3, colinlikescode, zzz0906: comparable counts, residual −1% to +0.9%.
  - Counterexample: zereraz (+19.7%) has many component attempts. Their best component entries may simply not be the kernels used in their decode (MISSING).
- **Conclusion:** I found no layer-level trick to copy. As the KB already says, the gap to the leaders is inside the MoE and attention kernels themselves. Our one layer-level weak spot is decode1 glue (0.88–0.90), and the KB has already worked through its levers.

## 3. Ranked levers

### #1: split-expert single DRAM read (credit: bs256 HANDOFF "REVISIT after the freeze", zz D2, M-MULTICAST survey item)

**New input (MEASURED local structure, dl_split.py, official decode reference, ctx 80000, 3 inputs × 100 router seeds, reproduced twice):**

| decode shape | max tokens/expert median / p90 | extra reads mean (all draws) | P(≥1) | near-median router-load draws |
|---|---|---|---|---|
| verify16 (T128) sliding / full | 52/76, 52/74 | 0.23 / 0.22 | 0.21 / 0.21 | 0.19 / 0.12 |
| verify32 (T256) sliding / full | 104/150, 103/149 | 2.09 / 2.04 | 0.95 / 0.93 | 1.92 / 1.75 |

The judge picks the router seed to match a hidden router_load target (reference.py:486–540). The near-median column is my stand-in for that target. Read it as an ESTIMATE.

**Score (score.py; ESTIMATE; 7.41 µs per extra read assumed the same in the decode build; fraction f of re-read time removed):**

| f | MoE µs saved (bs128, bs256) | MoE score | decode µs saved v32 (sliding, full) | decode score |
|---|---|---|---|---|
| 1.00 (ceiling) | 2.9, 10.9 | 2.3226 → 2.3486 (+1.12%) | 14.2, 13.0 | 2.1228 → 2.1380 (+0.72%) |
| 0.60 (realistic) | 1.7, 6.5 | +0.67% | 8.5, 7.8 | +0.43% |
| 0.39 (RR's byte cut) | 1.1, 4.2 | +0.43% | 5.5, 5.1 | +0.28% |

**Why it is not dead with RR/L2R:** RR (reorder) cut 30–34 MB of DRAM reads, but the extra table-driven control lost 1–3.5% on every WGS shape, including routings with no split expert. L2R's EVICT_LAST hold lost. Both relied on getting the second read to hit L2. The fix proposed here makes the second read never happen, and it must leave the non-split path byte-identical.

**Design options, in my order:**
- **(a) Cluster-pair multicast, split experts only.** Launch the WGS grid as clusters of 2. When a 256-row unit belongs to an expert with >64 tokens, the cluster's two CTAs take chunk 0 and chunk 1 of the same unit at the same stage positions. Each producer issues half the stage's TMA with `.multicast::cluster` (mask 0b11), so each weight byte leaves DRAM once. Each CTA keeps its own x ring, accumulators and epilogue, so the register budget is unchanged (96 regs, 32 acc).
  - The work starts in `wgs_ranges` / `wgs_cta_of` (stp_c1b.py:3454): give paired chunk jobs mirrored stage ranges in the two CTAs of a cluster.
  - Non-split units keep today's ranges and plain TMA.
  - Local check (MEASURED, coop_cluster_probe.cu on the 5070 Ti): a cooperative launch plus `cudaLaunchAttributeClusterDimension = 2` works (grid.sync and cluster.sync both pass). With 90 KB smem the occupancy query gives 35 clusters = all 70 SMs.
  - MISSING: whether all 132 SMs fit in 66 cluster-2 slots on the H200 with the real ~200 KB smem. If GPC packing leaves SMs out, the grid shrinks and every shape pays for it. That is kill gate K0.
  - Risk: pairing couples the two CTAs' timing, so one slow CTA stalls its partner (B spread is ×1.011 today).
- **(b) Both chunks in one CTA:** two consumer warpgroups per 64 rows, sharing the stage's codes. This does not fit as is. The x slot doubles to 64 KB per stage (3 × 64 + 3 × 36 > 227 KB), and N=128 per warpgroup needs 64 acc regs (above 96). A smaller K-stage (128) would fit but changes the whole stage geometry. Only consider it if (a) fails K0.

**Kill rule (pre-registered; T3 runs the box, KernelLab never requests it):**
- K0 (cheap, about 1 min): `cudaOccupancyMaxActiveClusters` for the real WGS kernel config on the H200 (576 threads, real dynamic smem, cooperative + cluster 2) must be ≥ 66. Otherwise kill (a). The probe source is `zzc_split_2026-10-29/coop_cluster_probe.cu` (build with `-arch=sm_90a -DSMEM=<real bytes>`).
- K1 (build): preflight with 96 regs and 0 spills. Non-split kernels must be byte-identical to c1b, or B/A ≤ 1.002 on no-split seeds (s4498-style). Any REAL LOSS on no-split → kill. This is the rule that would have caught RR.
- K2 (ncu, split seeds s263009 with 3 extra reads, s135084 with 2): moe_fused DRAM read must drop ≥ 50 MB at s263009 (of about 75 MB) and ≥ 35 MB at s135084. Otherwise kill.
- K3 (timing): bs256 split-seed gain ≥ 5 µs per extra read removed, and the judge-routing mean (sim weights 1.47 at bs256) gives a MoE aggregate ≤ 0.995. Otherwise drop it.

### #2 (distant): hide dequant in the bs256 stream (≈10 µs not hidden)
- This needs consumer ping-pong or a setmaxnreg rebalance in WGS. There is no local proxy (no wgmma on sm_120).
- Prior art: the KB's PIPE4 (≈2 µs) and the 96-reg cap (M-REREAD-KIMI's 112 regs broke the cooperative launch).
- ESTIMATE ceiling ≤ 10 µs at bs256 only, about +1% MoE / +0.5% decode, but the risk is high and it is register-bound. **Not proposed for a build** until #1 has resolved K0–K3.

### Not proposed (closed or too small)
Stream rate (at the TMA ceiling), fixed/serial (x-gated, EG REJECTED), tail and imbalance (≤ ×1.013), decode layer-level fusion and PDL (all tried), bs32 and bs64 (no split experts by construction: an expert gets at most bs tokens; MEASURED max 32 / 64 over 300 seeds, 0 extra reads, moe_split_check_bs32_64.txt). For bs32 the 22 µs overhead is structure + math + final with no re-read share.

## 4. Correction to the KB (proposed; I did not edit it)
M-MULTICAST "no judge upside" should read: "judge case seeds only. With fresh-input routing the mean is 1.47 extra reads at MoE bs256 (≈10.9 µs) and 1.75–1.92 at decode verify32 (≈13–14 µs). Ceiling +1.1% MoE / +0.7% decode. REVISIT via zzc #1."
