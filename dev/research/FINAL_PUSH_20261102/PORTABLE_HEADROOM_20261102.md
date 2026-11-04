# Portable decode headroom: is there a BIG portable gain left? (2026-11-02, written 22:15-22:45 UTC)

Author: Opus (sub-agent of T3). Analysis only: no build, no okc, no box, no git.
Question (Yannic via T3, 21:57 UTC): are there big portable gains left (several %, not 0.5 %), or is portable decode
near its ceiling?

Labels: **MEASURED** = a judge number or a profiled kernel span, copied by script. **CLAIMED** = anything that comes out
of a model: floors, gaps, board effects, scenarios. The inputs are MEASURED, but the model is not.

## Answer first (blunt)

1. **The work does not hit the hardware first. The schedule does.** If every stage of our 9-kernel chain ran at its
   practical floor, the board would read **2.70-2.86** (CLAIMED), against our **2.117** (MEASURED, mean of 3 draws).
   That is +27 to +35 %, so the portable file is far from a hardware ceiling.
2. **Only one stage has a gap of several percent on its own: the MoE.** MoE at its floor on all 12 shapes would give
   **+13.3 %** (CLAIMED). That splits into T=1 +2.7 %, T=8..32 +5.7 % and T>=128 +4.35 %. Every other stage, even at
   its floor, is worth at most **+4.3 %**: attention +4.3, small-T dense +4.3, glue +3.8, large-T dense +2.3. Most of
   those small-stage gaps are per-kernel fixed cost, about 1.5-2 µs per kernel above a 1.2 µs minimum, spread over 8
   kernels, about 0.8-1.8 % each.
3. **Before the board closes (2026-11-05 07:59 UTC), no portable lever worth several percent is reachable.** Every big
   item needs a new MoE kernel or schedule. Our recent MoE-side attempts lost or were neutral: SOW at M=4..8 (stopped
   before a build), the L2 route fold (2.0858), C2 (2.0824) and PT (2.1159, neutral). The small items that can reach a judge check in time
   (route fold, cluster boundary2, pinned cuBLASLt plans) add up to about **+1.3-1.6 %** (CLAIMED). That puts the
   portable line near 2.14-2.15, still below the swap gate of 2.1607.
4. **The leader's 2.4884 is not reachable by fixing one stage.** We would need x1.1756 overall, i.e. 14.9 % less time
   on every load.
   - The MoE alone would have to lose 29.8 % of its time on every shape, which is below its floor on 5 of 6 loads.
   - Attention alone, even deleted entirely, gives 2.508, so it would have to lose 96 % of its time.
   - The glue kernels alone, even deleted entirely, give 2.281.
   - MoE **and** attention both at their floors on every shape give 2.516. That is the smallest combination that
     clears 2.4884.
   - Our measured portability tax (stack10 non-portable vs our portable line) is only about 1 %. So the leader's lead
     is mainly kernel quality, which is portable in principle, plus possibly a high provisional draw. Screening reruns
     have landed 1-10 % below the provisional number, e.g. decode #1 on 10-27: 2.399 → 2.245 (`NOTES.md:685`).

Recommendation (opinion): do not start a several-day board kernel. The large-T MoE is the biggest single item in µs,
and it is also the biggest item for serving (M0 runs this very kernel), so it belongs to the serving track. For the
board, build the small glue items only if a builder is idle. They cannot pass the gate alone.

## 0. Method, sources, constants

- **Profiles:** judge profiles `39e82c36` (keell p3_sow4b, 2.1175) and `2d1e5d4a` (keell p3_sow6, 2.1159), files
  `problems/decode_layer/pubbase_20261102/keell/profiles/cand_keell_p3_sow{4b,6}.*.json`. They contain one profiled
  graph replay per shape (per-kernel spans) plus the judge's median per shape.
- **Calculator:** `dev/research/FINAL_PUSH_20261102/headroom_calc_20261102.py` (md5 `0397866b6919e5e16db763c8b6405062`,
  stdlib only, CPU). Full output, including both spans per kernel, bytes and GFLOP:
  `headroom_calc_20261102.out.md` (md5 `b583efacb5ce907fdb94680d5f7c2697`) and `headroom_calc_20261102.json`
  (md5 `9b53cb3defd8d6bf2f5996d4256d138e`). The compact tables below are generated from that JSON by script.
- **Board model:** per load, 46 x sliding + 16 x full shape time; board = geometric mean over the 6 loads of SGLang time
  / our time. It reproduces both judge scores to 4 decimals (2.1175, 2.1159). Base used below: the mean of both draws,
  **2.1168**.
- **Stage map:** each profiled kernel is assigned a stage by a regex on its name, following the keell source. For
  example, `glue_cluster_boundary<4,32,true,...>` is `b2c` (boundary2) and `<4,32,false,...>` is `b1`; see
  `cand_keell_p3_sow4b.py:12017-12042`. The mapping of the four cuBLAS kernels at T>=128 to individual GEMMs is
  inferred, so those four are kept together as one "dense" row.
- **Duration, not span** (to remove waits). Under PDL, a kernel's span includes its wait for the previous kernel. For
  example, o at d16f shows 12.4 µs vs 6.1 µs at d16s, and unpooler spans grow under PT. So I use:
  - stages whose work is identical across shapes of the same T: the **minimum** over {4b, 6} x {sliding, full};
  - attention: the minimum over the two files for that shape;
  - MoE: the **mean** over {4b, 6} x {s, f} of the load, because routing changes the work in every draw.
  - The calculator reruns everything with scaled gaps as a sensitivity check. The conclusions do not move: MoE +12.7
    instead of +13.3 %.
- **Experts touched:** the mean distinct local experts per load, back-solved from the judge's own
  `speed_of_light_ns` (`problems/decode_layer/porttax/portability_matched_v1/ft1_floors.py backsolve`, exact to 1e-16):
  **d1 2.50, d16 7.53, d32 9.00, v1 7.50, v16 18.44, v32 21.35** (MEASURED inputs, exact arithmetic). The judge's SOL
  counts only 75 % of these; the practical floor counts all of them.
- **Bytes the portable file must move:**
  - the 12-bit lossless dense codec at T<=32 (sk2), BF16 at T>=128 (cuBLAS);
  - router 8.39 MB (FP32 at T<=8, BF16 hi+lo above);
  - NVFP4 experts at 28.31 MB each;
  - FP8 K+V at 256 B per attended token (mean length);
  - each boundary at 12 B per token and column.
- **Practical floor** = max(bytes / 4.0 TB/s, FLOP / 900 TF/s) + 1.2 µs per kernel launch (CLAIMED). Where the
  constants come from:
  - **4.0 TB/s:** our judge probe `aa9d638b` measured TMA at 4.05 TB/s on a 512 MB calibration and 3.7-4.05 on touched
    experts (`dev/kb/infra.md:156`). Our sk2 kernels' marginal rate is 3.99 TB/s (section 1.3). trxphxle measured
    about 3 TB/s for d1's 64 MB expert read, best of 13 patterns (`LEADS_online_grok.md:78`); with that, the d1 MoE
    floor would be 24.8 µs instead of 18.9. Guild bulk copies at 4.42-4.49 TB/s (CLAIMED) would lower the large-stream
    floors by 9 %.
  - **900 TF/s:** judge clocks are 1.70-1.79 GHz; the measured cuBLAS peak is 807 TF/s (KB `G-1`).
  - **1.2 µs per launch:** trxphxle measured that deleting one glue launch saves 1.2-2.0 µs.

## 1. Headroom per shape and stage

### 1.1 Duration, floor and gap (µs)

**Duration, wait-stripped (MEASURED spans, min/mean rule above)**

| stage | d1s | d1f | d16s | d16f | d32s | d32f | v1s | v1f | v16s | v16f | v32s | v32f |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qkv | 9.8 | 9.8 | 9.6 | 9.6 | 10.9 | 10.9 | 9.3 | 9.3 | – | – | – | – |
| attention | 5.1 | 11.4 | 7.7 | 90.5 | 9.3 | 170.5 | 7.3 | 15.1 | 12.1 | 104.1 | 15.5 | 190.6 |
| o | 5.5 | 5.5 | 6.0 | 6.0 | 6.4 | 6.4 | 5.8 | 5.8 | – | – | – | – |
| boundary1 | 3.0 | 3.0 | 3.2 | 3.2 | 4.2 | 4.2 | 2.9 | 2.9 | 4.5 | 4.5 | 6.7 | 6.7 |
| pooler+router | 16.9 | 16.9 | 17.5 | 17.5 | 21.0 | 21.0 | 18.6 | 18.6 | – | – | – | – |
| route | 3.0 | 3.0 | 2.0 | 2.0 | 2.0 | 2.0 | 2.8 | 2.8 | 2.7 | 2.7 | 3.5 | 3.5 |
| MoE | 30.9 | 30.9 | 71.0 | 71.0 | 83.3 | 83.3 | 67.5 | 67.5 | 156.6 | 156.6 | 204.8 | 204.8 |
| unpooler | 4.5 | 4.5 | 16.0 | 16.0 | 17.0 | 17.0 | 5.4 | 5.4 | – | – | – | – |
| boundary2 | 4.6 | 4.6 | 4.8 | 4.8 | 4.2 | 4.2 | 4.6 | 4.6 | 4.5 | 4.5 | 6.7 | 6.7 |
| dense (4 cuBLAS GEMMs, T>=128) | – | – | – | – | – | – | – | – | 71.0 | 71.0 | 85.9 | 85.9 |
| **Σ durations** | 83.3 | 89.6 | 137.8 | 220.6 | 158.4 | 319.6 | 124.2 | 132.0 | 251.5 | 343.4 | 323.1 | 498.1 |
| **judge time (mean of 39e82c36, 2d1e5d4a)** | 78.7 | 86.7 | 130.8 | 206.2 | 154.6 | 306.3 | 116.4 | 126.8 | 246.7 | 335.6 | 314.8 | 478.7 |
| **launch gaps / overlap = judge − Σ** | -4.6 | -2.9 | -6.9 | -14.4 | -3.8 | -13.2 | -7.8 | -5.1 | -4.7 | -7.8 | -8.3 | -19.4 |

**Practical floor (CLAIMED)**

| stage | d1s | d1f | d16s | d16f | d32s | d32f | v1s | v1f | v16s | v16f | v32s | v32f |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qkv | 8.3 | 8.3 | 8.3 | 8.3 | 8.3 | 8.3 | 8.3 | 8.3 | – | – | – | – |
| attention | 1.3 | 6.3 | 3.3 | 83.1 | 5.4 | 165.0 | 1.3 | 6.3 | 3.3 | 83.1 | 5.4 | 165.1 |
| o | 4.3 | 4.3 | 4.3 | 4.3 | 4.3 | 4.3 | 4.3 | 4.3 | – | – | – | – |
| boundary1 | 1.2 | 1.2 | 1.6 | 1.6 | 2.0 | 2.0 | 1.4 | 1.4 | 4.3 | 4.3 | 7.5 | 7.5 |
| pooler+router | 15.9 | 15.9 | 15.9 | 15.9 | 15.9 | 15.9 | 15.9 | 15.9 | – | – | – | – |
| route | 1.2 | 1.2 | 1.2 | 1.2 | 1.2 | 1.2 | 1.2 | 1.2 | 1.2 | 1.2 | 1.3 | 1.3 |
| MoE | 18.9 | 18.9 | 54.5 | 54.5 | 64.9 | 64.9 | 54.3 | 54.3 | 131.7 | 131.7 | 152.3 | 152.3 |
| unpooler | 2.8 | 2.8 | 13.8 | 13.8 | 13.8 | 13.8 | 2.8 | 2.8 | – | – | – | – |
| boundary2 | 1.2 | 1.2 | 1.6 | 1.6 | 2.0 | 2.0 | 1.4 | 1.4 | 4.3 | 4.3 | 7.5 | 7.5 |
| dense (4 cuBLAS GEMMs, T>=128) | – | – | – | – | – | – | – | – | 54.1 | 54.1 | 60.9 | 60.9 |
| **Σ floors** | 55.2 | 60.1 | 104.5 | 184.3 | 117.8 | 277.4 | 90.9 | 95.9 | 199.0 | 278.9 | 234.8 | 394.5 |
| of which launches (9 x 1.2) | 10.8 | 10.8 | 10.8 | 10.8 | 10.8 | 10.8 | 10.8 | 10.8 | 10.8 | 10.8 | 10.8 | 10.8 |
| TASK.md nominal SOL (4.8 TB/s, BF16, 75 % routing) | 40.0 | 44.2 | 76.7 | 137.5 | 84.5 | 208.1 | 62.3 | 66.4 | 126.6 | 188.7 | 143.8 | 267.2 |

**Gap = duration − floor (CLAIMED)**

| stage | d1s | d1f | d16s | d16f | d32s | d32f | v1s | v1f | v16s | v16f | v32s | v32f |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qkv | 1.5 | 1.5 | 1.3 | 1.3 | 2.6 | 2.6 | 1.0 | 1.0 | – | – | – | – |
| attention | 3.8 | 5.1 | 4.4 | 7.4 | 3.9 | 5.5 | 6.0 | 8.8 | 8.8 | 21.0 | 10.1 | 25.5 |
| o | 1.2 | 1.2 | 1.7 | 1.7 | 2.1 | 2.1 | 1.5 | 1.5 | – | – | – | – |
| boundary1 | 1.8 | 1.8 | 1.6 | 1.6 | 2.3 | 2.3 | 1.5 | 1.5 | 0.2 | 0.2 | 0.0 | 0.0 |
| pooler+router | 1.0 | 1.0 | 1.6 | 1.6 | 5.1 | 5.1 | 2.7 | 2.7 | – | – | – | – |
| route | 1.8 | 1.8 | 0.8 | 0.8 | 0.8 | 0.8 | 1.6 | 1.6 | 1.5 | 1.5 | 2.2 | 2.2 |
| MoE | 12.0 | 12.0 | 16.5 | 16.5 | 18.4 | 18.4 | 13.2 | 13.2 | 24.8 | 24.8 | 52.4 | 52.4 |
| unpooler | 1.7 | 1.7 | 2.2 | 2.2 | 3.2 | 3.2 | 2.6 | 2.6 | – | – | – | – |
| boundary2 | 3.4 | 3.4 | 3.2 | 3.2 | 2.3 | 2.3 | 3.2 | 3.2 | 0.2 | 0.2 | 0.0 | 0.0 |
| dense (4 cuBLAS GEMMs, T>=128) | – | – | – | – | – | – | – | – | 16.9 | 16.9 | 25.0 | 25.0 |
| **Σ gaps** | 28.1 | 29.4 | 33.3 | 36.3 | 40.6 | 42.2 | 33.3 | 36.1 | 52.4 | 64.6 | 89.8 | 105.2 |
| **gap share of judge time** | 36 % | 34 % | 25 % | 18 % | 26 % | 14 % | 29 % | 28 % | 21 % | 19 % | 29 % | 22 % |

### 1.2 Board effect if ONLY that stage reaches its floor (CLAIMED, % on 2.1168)

| stage | d1s | d1f | d16s | d16f | d32s | d32f | v1s | v1f | v16s | v16f | v32s | v32f | **all 12** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qkv | +0.23 | +0.08 | +0.11 | +0.04 | +0.17 | +0.06 | +0.11 | +0.04 | – | – | – | – | **+0.84** |
| attention | +0.59 | +0.27 | +0.37 | +0.21 | +0.25 | +0.12 | +0.63 | +0.32 | +0.41 | +0.34 | +0.35 | +0.31 | **+4.31** |
| o | +0.18 | +0.06 | +0.14 | +0.05 | +0.13 | +0.05 | +0.15 | +0.05 | – | – | – | – | **+0.81** |
| boundary1 | +0.27 | +0.09 | +0.13 | +0.05 | +0.15 | +0.05 | +0.16 | +0.05 | +0.01 | +0.00 | +0.00 | +0.00 | **+0.97** |
| pooler+router | +0.16 | +0.05 | +0.13 | +0.05 | +0.33 | +0.11 | +0.29 | +0.10 | – | – | – | – | **+1.23** |
| route | +0.28 | +0.10 | +0.07 | +0.02 | +0.05 | +0.02 | +0.17 | +0.06 | +0.07 | +0.02 | +0.08 | +0.03 | **+0.96** |
| **MoE** | +1.96 | +0.65 | +1.42 | +0.48 | +1.22 | +0.41 | +1.44 | +0.48 | +1.19 | +0.40 | +1.94 | +0.65 | **+13.29** |
| unpooler | +0.27 | +0.09 | +0.18 | +0.06 | +0.21 | +0.07 | +0.28 | +0.10 | – | – | – | – | **+1.27** |
| boundary2 | +0.53 | +0.18 | +0.27 | +0.09 | +0.15 | +0.05 | +0.34 | +0.12 | +0.01 | +0.00 | +0.00 | +0.00 | **+1.75** |
| dense (cuBLAS, T>=128) | – | – | – | – | – | – | – | – | +0.80 | +0.27 | +0.89 | +0.30 | **+2.32** |

Groups and totals (CLAIMED; board, change):

| scenario | board | change |
|---|---|---|
| MoE at floor, T=1 only (d1) | 2.1742 | +2.71 % |
| MoE at floor, T=8..32 only (v1, d16, d32) | 2.2375 | +5.70 % |
| MoE at floor, T>=128 only (v16, v32) | 2.2088 | +4.35 % |
| dense at floor, T<=32 (qkv, o, pooler+router, unpooler) | 2.2081 | +4.31 % |
| dense at floor, T>=128 (cuBLAS) | 2.1658 | +2.32 % |
| attention at floor: sliding / decode full / verify full | 2.1725 / 2.1297 / 2.1374 | +2.63 / +0.61 / +0.97 % |
| glue at floor (boundary1 + route + boundary2) | 2.1971 | +3.80 % |
| MoE + attention at floor | 2.5162 | +18.87 % |
| MoE + attention + dense at floor | 2.7207 | +28.53 % |
| **everything at floor** (the measured overlap kept) | **2.8577** | **+35.0 %** |
| **Σ practical floors as the shape time** (no overlap) | **2.6993** | **+27.5 %** |
| Σ stream floors with zero launch cost | 2.9772 | +40.7 % |

### 1.3 What the numbers say, stage by stage

- **Dense at T<=32 (sk2: qkv, o, pooler+router, unpooler) already streams at the practical rate.** Fit over 16
  points at T<=8 (8 distinct durations: 4 kernels x T=1, 8): duration = **2.85 µs + bytes / 3.99 TB/s** (MEASURED
  points; fit CLAIMED; residuals up to 1.1 µs).
  The low "achieved rates" of o (2.0-2.3 TB/s) and the 1024-row unpooler (1.2-1.4 TB/s) are this fixed 2.85 µs on small
  transfers, not slow streaming. A faster stream would buy nothing here. Only a smaller fixed part per kernel, or fewer
  kernels, would. KB `D-RF-PP` reached the same verdict from the other side: "sk2 at T <= 32 is not DRAM-bound"
  (prefetching the whole o stream into L2 only took 3.87 → 3.63 µs).
- **MoE: the only stage that is slow on its bytes.** It reaches 2.29 TB/s at T=1 (SOW), 3.0-3.15 at T=8..32 (WGS b4) and
  2.95-3.33 at T>=128 (WGS main), all on the distinct-expert bytes (CLAIMED rates from MEASURED durations). Known
  pieces:
  - T=8: the one-layout tax is about 6-7 µs (TINY2 start / tail), about 11 µs over the pure stream
    (`WGS_FIXEDCOST_NOTE.md` section 0).
  - bs256: stream-only 3.87 TB/s; base minus stream 11.9 µs (alu 10.0, mma 5.5) (KB `M-B256-PROBE`).
  - Split-expert re-reads: 7.41 µs per extra job, 1.41 extra jobs on average at bs256, up to 3 on the judge's seed
    (about 10-22 µs) (KB `M-SPLIT-REREAD`).
  - The phase-B end spread: 4.45-6.2 µs (c1b 0564).
  Together these explain most of v32's 52 µs gap.
- **Attention.**
  - Decode full runs at **3.62 / 3.84 TB/s** (d16f / d32f), 90-96 % of the floor: essentially done.
  - Verify full runs at 3.15 / 3.44 TB/s (v16f / v32f), 79-86 %. alygg measured the consumer loop at 40.5 % exp,
    17.5 % QK + V transpose, 12.7 % PV barrier and 12.5 % waits.
  - Sliding and T<=8 shapes (5-15 µs against 1.3-6.3 µs floors) are split-KV fixed cost: two phases plus a merge.
    alygg measured the merge tail alone at 2.5-2.8 µs. My 1.2 µs-per-launch floor is optimistic for a two-phase kernel,
    so the +2.63 % sliding entry is mostly not reachable.
- **Dense at T>=128 (cuBLAS, BF16):** 71 / 86 µs against 54 / 61 µs floors. KB `G-1`: standalone they reach 80-94 % of
  the practical ridge, and CUTLASS builders are slower. KB `G-2`: in the chain, dirty L2 lines from earlier kernels
  are written back during the weight stream, about +3 µs per 8 MB dirty. The in-chain gap is G-2 more than GEMM
  quality.
- **Glue (boundary1, route, boundary2):** 2.0-4.8 µs each at T<=32, against a 1.2 µs minimum. KB `D-RF-ABL` (older
  stack): deleting them outright gives bnd1 +2.74 %, route +2.80 %, bnd2 +3.35 %, all three +9.42 %, but "a fusion keeps
  a grid reduction (~1-1.5 µs)". At T>=128 the boundaries are already at their floor.
- **Launch gaps:** "judge − Σ durations" is **negative on all 12 shapes** (−2.9 to −19.4 µs). The timed replays already
  overlap kernels (PDL prologues) more than the profiled replay shows, and no positive idle gap is visible. trxphxle
  measured under 1.1 µs of idle gaps at T<=8; our nsys job `0646` measured 1.22 µs of visible gaps around the MoE at
  T128 and T256 (KB `D-L2-FOLD-NSYS`). **Launch gaps are not a lever. The serial overhead sits inside the kernels.**

### 1.4 Serial launch/latency overhead that no single kernel can remove

- A 9-kernel chain pays at least 9 x 1.2 = **10.8 µs per shape** at the floor (CLAIMED). That alone separates 2.98
  (zero-cost launches) from 2.70 (practical floors), i.e. **about 10 % of board**. Only fewer kernels can remove it,
  and our fusion attempts lost:
  - D-MEGA: megakernel 82.98 vs 80.98 µs for PDL with 32 KB pre-staging (`dev/kb/decode_layer.md:100`);
  - D-HANDOFF-R2: an in-kernel flag costs 0.768 µs vs 0.512 µs for a PDL edge;
  - D-MEGA-PARTITIONS: desk estimate 2.10-2.12 realistic, 2.13-2.15 best (`:396`);
  - trxphxle: router + top-k fusion −4.2 %, pre-expert norm fusion −2 to −4 %.
- Our kernels currently pay about **2-5 µs each** in fixed cost at T<=32: sk2 2.85 µs (fit above), boundary1 2.9-4.2,
  route 2.0-3.0, boundary2 4.2-4.8. Summed over the 7 non-MoE, non-attention kernels, that is roughly 12-18 µs per
  small-T shape above the 1.2 µs minimum. This is what the "dense T<=32 +4.3 %" and "glue +3.8 %" rows are made of. In
  principle each kernel can be fixed on its own; in practice each kernel is worth 0.8-1.8 % at best.

## 2. What the leader's 2.4884 implies

- **Needed factor:** 2.4884 / 2.1168 = **x1.1756** (CLAIMED from MEASURED scores), i.e. 14.9 % less time on every load.
  Against p3_sow4b alone (2.1175) it is x1.1752.
- **One stage alone (CLAIMED):**
  - MoE: −29.8 % of its time on every shape. Our MoE gap to its floor is 39 % (d1), 23 % (d16), 22 % (d32), 20 % (v1),
    16 % (v16) and 26 % (v32). So a 29.8 % cut is **below the practical floor on 5 of 6 loads: not possible**.
  - Attention: −95.9 %; deleting it entirely gives 2.508.
  - Dense: −47 %. It is not possible either: sk2 already streams at 3.99 TB/s.
  - Glue: deleting all three glue kernels gives 2.281.
- **Two stages:** MoE + attention, both at floor on every shape, give **2.516**. That is the smallest combination that
  clears 2.4884.
- **trxphxle's attribution** of the leader's lead (MoE about 15 %, attention about 21 %, dense about 6.5 % faster than
  their base; their arithmetic, CLAIMED, `LEADS_online_grok.md:78`), applied to our durations, gives **2.382**. That is
  4.5 % short of 2.4884. So either the leader is better than that attribution says (glue, small-T fixed costs), or the
  2.4884 draw is high.
- **Per shape (CLAIMED):** a uniform 14.9 % cut needs 42-109 % of each shape's whole gap to the floors (median about
  55 %). At **d32f the uniform cut (45.8 µs) is larger than our entire gap to the floors (42.2 µs)**: d32f is 56 %
  decode-full attention, already at 96 % of its floor. The leader therefore cannot be uniformly 15 % ahead. They must be
  well ahead on the MoE, the verify shapes and the small-T chain.

| shape | judge | cut needed | Σ gaps to floor | share of that gap | MoE gap | attention gap | dense gap | glue gap |
|---|---|---|---|---|---|---|---|---|
| d1s | 78.7 | 11.8 | 28.1 | 42 % | 12.0 | 3.8 | 5.4 | 7.0 |
| d1f | 86.7 | 13.0 | 29.4 | 44 % | 12.0 | 5.1 | 5.4 | 7.0 |
| d16s | 130.8 | 19.5 | 33.3 | 59 % | 16.5 | 4.4 | 6.8 | 5.6 |
| d16f | 206.2 | 30.8 | 36.3 | 85 % | 16.5 | 7.4 | 6.8 | 5.6 |
| d32s | 154.6 | 23.1 | 40.6 | 57 % | 18.4 | 3.9 | 13.0 | 5.3 |
| d32f | 306.3 | 45.8 | 42.2 | **109 %** | 18.4 | 5.5 | 13.0 | 5.3 |
| v1s | 116.4 | 17.4 | 33.3 | 52 % | 13.2 | 6.0 | 7.8 | 6.3 |
| v1f | 126.8 | 18.9 | 36.1 | 53 % | 13.2 | 8.8 | 7.8 | 6.3 |
| v16s | 246.7 | 36.8 | 52.4 | 70 % | 24.8 | 8.8 | 16.9 | 1.9 |
| v16f | 335.6 | 50.1 | 64.6 | 78 % | 24.8 | 21.0 | 16.9 | 1.9 |
| v32s | 314.8 | 47.0 | 89.8 | 52 % | 52.4 | 10.1 | 25.0 | 2.2 |
| v32f | 478.7 | 71.5 | 105.2 | 68 % | 52.4 | 25.5 | 25.0 | 2.2 |

**Is it reachable portably at all?** Physically yes: the practical-floor chain sits at 2.70-2.86. But 2.4884 means
closing about two thirds of the log-distance from us (2.117) to the practical-floor chain (2.70): ln(2.4884/2.1168)
/ ln(2.6993/2.1168) = 0.66. That needs all of the following, under our rules:
- a one-layout MoE near 4 TB/s at every T. Nothing we have, and no public file we audited, does better than 2.3-3.3
  TB/s;
- verify attention near 4 TB/s;
- per-kernel fixed costs roughly halved, with the FP32 router at T<=8, separate boundary kernels at the all-reduce
  points, and every BF16 boundary kept.

What the rules cost us: our MEASURED non-portable bundle is stack10 at 2.1347 / 2.1437. It has a BF16 router at T<=8,
O1 sums, missing BF16 boundaries and 4 MoE layouts, and it is only about 1 % above our portable line. The one-layout
MoE tax is MEASURED at +14.7 µs for bs1 and +6.2 µs for bs8 on the MoE board, and SOW recovers about 10 µs of it at
T=1. **So the rules explain about 1-2 % of the 17.5 % lead.** The rest is kernel quality, or the draw.

## 3. Top 5 portable levers, ranked by board impact

"Upper" = that stage at its practical floor (section 1.2). "Realistic" = my estimate of what a working
implementation of the named mechanism would buy. Every number is CLAIMED.

| # | lever (mechanism class) | upper / realistic | KB closures (do not repeat) | unknowns | cheapest decisive experiment | judge check before 2026-11-05 07:59 UTC? | serving |
|---|---|---|---|---|---|---|---|
| 1 | **MoE at T=8..32 (v1, d16, d32): a one-layout small-M schedule** (WGS b4 at 3.0-3.15 TB/s; about 6-7 µs one-layout start/tail tax plus a slower stream) | **+5.70 % / +2.27 %** if the 6.5 µs tax is fully recovered; +3.94 % for "SOW fixed 8.5 µs + 4.0 TB/s stream" incl. d1 | SOW at M=4..8 STOP (slope 0.794 vs WGS 0.616 vs tiny2 0.661, gather pattern, NS5 no change); C2 judge 1cc20d77 2.0824 (direct x serializes); PT neutral (2d1e5d4a); C1 adopted (~1.5 µs); EG/ES NOISE (M-FC-EG, M-B256-ES); FINSS0/FIN2/FINC spills; L1b combine (M-FZ); B-end rebalance (D-WGSB, M-HOLES-BCUT, D-DYNTAIL); D-RF-NP2G; D-L1-O7SPLITK; M-RINGNS | whether a one-layout kernel can stream the WGS bank at ≥3.8 TB/s with a SOW-like fixed part, using 64-row whole-piece units (9 KB contiguous runs). SOW's 16-row units run at 3.2 TB/s effective | H200 TMA microbench, about 1 h on the box: box gather of 64-row WGS pieces vs contiguous bulk at M=8 sizes. It decides whether the bank layout itself caps small-M streaming | **No.** A new kernel of the WGS kind (multi-day, sm_90a only, box + soak) | yes: EP8 decode at 8-32 tokens per GPU |
| 2 | **MoE at T>=128 (v16, v32): large-T stream efficiency** (moe_fused<true> at 2.95-3.33 TB/s: split-expert re-reads, fixed part 11.9 µs at bs256, dequant ALU, phase-B end spread) | **+4.35 % / about +0.5-2 %** (removing re-reads alone: about 10 µs at v32, about +0.5 %) | D-DYNTAIL (+14 % at T=32); D-WGSB (noise / v32 loss); M-RINGNS; cost-table refit and flush-warp (LEADS rank 2); trxphxle: deeper rings / wider tiles / 2 CTAs −1 to −3 %, unpack deletion ceiling +0.5-0.9 %, perfect balance +1.1-1.3 %, re-read removal about 1.5 % (expert board) | whether reusing one expert's stages across its 64-token jobs (2-CTA cluster TMA multicast) adds a sync tail that eats the 7.4 µs per re-read; phase-B stall breakdown in our own build (alygg's 51.9 % issue utilization is on theirs) | one ncu pass of moe_fused<true> at v32s on the box (stall reasons + DRAM bytes; the re-read bytes are already MEASURED in M-SPLIT-REREAD) | **No** (cluster multicast in a cooperative persistent kernel: days) | **highest of all five**: serving batches put T>=128 per GPU on exactly this kernel (M0) |
| 3 | **Small-T fixed costs (T<=32): 8 non-MoE kernels at 2.6-3.2 µs fixed each** (single fused small-T chain class) | **+8.1 %** (dense T<=32 +4.31, glue +3.80, if every kernel cost only 1.2 µs) **/ +1.32 %** for two concrete items: route folded into the FP32 pooler (−2 µs at T<=8, R3) + a cluster boundary2 at T<=8 (−1.7 µs: Triton `_boundary2` 4.6-5.2 µs vs the cluster b1 2.9-3.2 µs) | D-MEGA (lost 2.0 µs); D-MEGA-PARTITIONS; D-HANDOFF-R2; D-RF-B1RM; D-RT (≤0.5 µs); D-RF-F1/F2 (epilogue fusions lost); D-RF-PP (L2 fill REAL LOSS); trxphxle router+top-k −4.2 %, pre-expert norm fusion −2 to −4 %, pre-warmed constants +0.16 %. Portability: no O1 sums (N2), boundary1 after the all-reduce; N2b for boundary2 | where sk2's 2.85 µs intercept goes (x load after the wait, ring fill, tail; PCX already hoists the weights); whether a cluster boundary2 can serve the `nu=1024` general boundary2 without N2b issues | one judge check per item. R3 is a known design (stack10 np2rr v2bw4 adapted to FP32 stages; MEASURED analogue 0.969-0.989 at d1, KB D-RF-NP2RR2B). Cluster b2: build + local test + check | **Yes, possibly**: cluster b2 about 0.5-1 day, R3 about 1 day. Together about +1.3 %, i.e. about 2.14-2.15. Below the 2.1607 gate on their own | yes for latency (each launch also costs in serving), modest |
| 4 | **Attention: verify-full schedule + small-T split-KV fixed cost** (v16f / v32f at 3.15 / 3.44 TB/s; sliding 5-15 µs vs 1-5 µs floors) | **+4.31 % / about +0.5-1 %** (sliding +2.63 is mostly fixed cost a two-phase kernel keeps; verify full +0.97; decode full +0.61) | D-ATTN-Q8FLAGS (PROBE_NO_GO: "the whole full-attention curve gap is worth <= +1.16 % decode"); alygg: dynamic pair split, degree-5 exp2, one-CTA FA3 pipeline (116.4 vs 100.5 µs), V-transpose move (+0.55 to +0.87), wave balance, page sort, single-CTA / cluster merges | the multi-CTA tree merge for the d1/v1 merge tail (2.5-2.8 µs), not measured by alygg; FP8 QK MMA with E4M3 Q (legal: Q may be rounded to E4M3) to cut issue in verify | one attention-board check of the tree merge at batch 1 | possibly (about 1 day), but small: about +0.3-0.5 % | yes for long-context verify, moderate |
| 5 | **Dense at T>=128 (cuBLAS BF16)** (71 / 86 µs vs 54 / 61; in-chain dirty-L2 write-back) | **+2.32 % / about +0.25 %** (port of the pinned FP32-out cuBLASLt plan for the pooler, if keell lacks it) | G-1 REJECTED (standalone 80-94 % of the practical ridge, CUTLASS slower, cuBLASLt sweep within 1 µs except pr); G-3 (access-policy window: no effect); D-LT256; D-VJ-NN / NNAB (noise); bf16 board B-17 / B-18 / B6 (hand kernels 1.5-7x slower) | whether keell already uses the G-6 plans (pr in chain 26.9 → 24.5 µs at T128, 33.5 → 29.9 at T256, MEASURED in our older stack); any G-2 mitigation | desk check (10 min): grep keell's T>32 pooler path for cuBLASLt plans; if absent, port + one check | yes if absent (about 0.5 day), about +0.25 % | low: SGLang has its own dense GEMM path |

Not in the top 5 but worth a line: **MoE at T=1 (SOW)**, +2.71 % upper. SOW streams at 2.29 TB/s effective (8.5 µs fixed
plus 3.2 TB/s marginal). Against trxphxle's size-matched ~3 TB/s for a 64 MB expert read, the realistic gap is about
6 µs (about +1.4 %). There is no idea in hand: NS5 changed nothing, and 32-row units cost registers (my 16:50 note).

## 4. Bottom line for Yannic

- **Is portable decode near its ceiling?** Not near the hardware floors: about 28-35 % of board is left in principle
  (CLAIMED). But it is spread over 9 kernels. The only big block is the one-layout MoE, which is at 2.3-3.3 TB/s
  against about 4.
- **Is there a big portable lever we can land this week?** No. The MoE items need new kernels, and our recent MoE-side
  checks (L2 route fold 2.0858, C2 2.0824, PT 2.1159, against 2.1175) did not move the judge. The landable items add
  about +1.3-1.6 % CLAIMED, below the +2.1 % needed to pass the swap gate (2.1607) over stack10's mean draw.
- **Where the leader is:** 2.4884 needs both the MoE and attention near their practical floors on every shape (2.516
  CLAIMED). That is consistent with a much better MoE at all T plus better verify attention. It is not consistent with
  "the portability rules cost us 17 %": they cost about 1-2 % (MEASURED stack10 vs portable).
- **Learning note:** at T<=32 every dense kernel already moves its bytes at the marginal HBM rate (3.99 TB/s). What
  costs time is that each of the 9 kernels needs about 3 µs to ramp up, synchronize and drain, and the layer has 8
  true data dependencies between them. At T>=128, the MoE is the one big stream that is slow per byte: one layout, 16-
  to 64-row jobs, split experts re-read from DRAM, and a long phase-B tail.

## Provenance

- Inputs (MEASURED): the two judge JSONs above; `problems/decode_layer/reference.py` (dims, `speed_of_light_ns`);
  `dev/kb/infra.md:156` (judge clocks and probes); `dev/kb/decode_layer.md` (rows D-MEGA :100, D-RF-ROOF :315,
  D-RF-ABL :316, D-RF-PP :328, D-RF-NP2RR2B :339, G-1..G-6 :367-374, D-MEGA-PARTITIONS :396, D-ATTN-Q8FLAGS :400,
  D-L2-FOLD-NSYS :399); `dev/kb/moe_w4a16.md` (M-RINGNS :310, M-B256-PROBE :332, M-B256-ES :331, M-FC-EG :356,
  M-SPLIT-REREAD :359, M-HOLES-BCUT :369, M-HOLES-FINX :370);
  `dev/research/problem_owners_2026-10-31/decode/leads_20261101/LEADS_online_grok.md` (trxphxle :60-78, ranks 2-8
  :203-209); `problems/moe_w4a16/smallt_onelayout_20261102/{NOTES.md, WGS_FIXEDCOST_NOTE.md}`;
  `DECODE_SMALLT_ATTRIBUTION.md` (R2, R3, stack10 deltas); `STATUS_20261102_1333Z.md` (gate 2.1607); `NOTES.md:685`
  (screening).
- Regenerate: `python3 -I dev/research/FINAL_PUSH_20261102/headroom_calc_20261102.py --json <out.json>`. The tables in
  sections 1.1, 1.2 and 2 come from that JSON through a short formatting script (same numbers as `.out.md`).
