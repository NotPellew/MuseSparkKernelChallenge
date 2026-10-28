# ROOFLINE_np2b — where np2b does not reach what the H200 can do

np2b = `cand_vj_np2b.py` (md5 37a33891; submitted as e617b3e2, 2.0813×, rank 86). Written 2026-10-28 ~07:10 UTC by the
decode implementation agent. Every number is labelled **MEASURED (job)** (dev box okc-h200p = judge image, clocks locked
1980 MHz) or **ESTIMATED** (arithmetic on measured numbers, or a datasheet). Claims from other agents are CLAIMED until
a row below checks them.

Sources: `lab/fusion_profile.sh` (0235: nsys 20 cold-L2 graph replays per shape + ncu every kernel node with PM
sampling), `lab/bw_probe.py` + `lab/route_stats.py` (0245), ablations `lab/make_ablate.py` (0236, 0251, 0253), MoE phase
stamps `lab/make_moedbg.py` + `lab/moe_phases.py` (0252). Tables: `lab/roofline.py`, `lab/fusion_analyze.py`,
`lab/ablate_compare.py`. Raw data: `lab/results/fusion/`.

Definitions. **incr** = end(kernel) − end(previous kernel): the chain time a kernel adds (the incrs of a replay sum to its
span; with PDL a kernel starts before its predecessor ends, so durations overlap and do not sum). **lost** = incr −
max(DRAM bytes / 4.45 TB/s, FLOPs / 989 TFLOP/s, launch floor), clipped at 0. A second floor, **lost vs curve**, replaces
the asymptotic bandwidth by the MEASURED time a lone streaming kernel needs for the same bytes (ramp and tail included).
Score gain = Σ over the 12 shapes of weight / 372 × ln(span / (span − saving)) (the score is a weighted geomean of
per-shape speedups; weight 46 sliding, 16 full).

## 1. Ceilings and claims checked

| item | value | label |
|---|---|---|
| DRAM read ceiling (one kernel, cold L2, ≥ 520 MB) | **4.42–4.45 TB/s** | MEASURED 0245 (bw_probe, 132 × 8 CTAs) |
| same at kernel sizes: 4 / 12.6 / 28.5 / 61 / 87 / 128 MB | 2.45 / 3.37 / 3.79 / 4.10 / 4.18 / 4.27 TB/s | MEASURED 0245 |
| copy (read + write) | 3.96–4.49 TB/s | MEASURED 0245 |
| graph launch floor per kernel node | 0.66 µs plain, 0.55–0.59 µs with PDL | MEASURED k-graphfloor (box, h200/results/spec/k-graphfloor) |
| tensor peak, dense BF16 | 989 TFLOP/s | ESTIMATED (datasheet; not measured here) |
| CLAIM "judge ceiling ~4.3–4.4 TB/s" (orchestrator) | **confirmed**: 4.42–4.45 at ≥ 520 MB; but a single kernel of 12–60 MB only reaches 3.4–4.1 | MEASURED 0245 |
| CLAIM "decode intermediates are negligible in bytes" (orchestrator) | **confirmed for bytes**: whole-graph DRAM (one flush per replay) is within 1–3 % of the per-kernel cold sum (e.g. decode 1 sliding 192 vs 196 MB, verify 32 sliding 895 vs 923 MB). **Not for time**: the glue kernels that hand the intermediates on cost 9.4 % of score (§3) | MEASURED 0235, 0253 |
| CLAIM "launch tax alone ~1 %" | per boundary ~0.7–1.1 % of score (kernel removal minus work removal, §3); 3 glue boundaries ≈ 2.4 % | MEASURED 0236 / 0251 / 0253 |
| CLAIM (NewCUDA-5) grids just above a wave boundary | **not present in np2b**: no kernel at 1.0 < waves < 1.3; the occupancy issue is the reverse, `sk2` qkv at 96 CTAs = 0.73 waves at all 8 T ≤ 32 shapes (router at T 32 too) | MEASURED 0235 (ncu launch__waves_per_multiprocessor) |
| MoE expert bytes at T = 1 (3 local experts) | 84.9 MB needed, 87.4 MB read | MEASURED 0245 (routing) / 0235 (ncu) |

## 2. Lost µs per shape and stage, ranked (full per-kernel tables at the end)

Against the asymptote (ESTIMATED from MEASURED 0235 / 0245):

| shape | weight | span µs | qkv | attn | o | bnd1 | pr | route | moe | un | bnd2 | lost µs | lost % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 1 sliding | 46 | 83.3 | 3.6 | 4.8 | 1.0 | 4.6 | 2.2 | 3.1 | 11.6 | 1.6 | 4.4 | **37.0** | 44 % |
| decode 1 full | 16 | 89.0 | 3.6 | 6.2 | 1.3 | 4.5 | 3.0 | 3.1 | 11.0 | 1.6 | 4.3 | **38.6** | 43 % |
| decode 16 sliding | 46 | 138.8 | 3.8 | 6.2 | 1.1 | 4.4 | 2.4 | 3.8 | 15.8 | 2.0 | 4.4 | **43.8** | 32 % |
| decode 16 full | 16 | 230.1 | 3.8 | 12.9 | 1.2 | 4.5 | 2.4 | 3.9 | 19.2 | 1.5 | 4.4 | **54.0** | 23 % |
| decode 32 sliding | 46 | 176.9 | 4.8 | 6.4 | 1.9 | 4.2 | 5.6 | 3.4 | 25.9 | 1.8 | 4.0 | **58.2** | 33 % |
| decode 32 full | 16 | 319.8 | 4.9 | 18.6 | 1.4 | 4.1 | 5.5 | 3.3 | 23.4 | 1.6 | 4.0 | **66.8** | 21 % |
| verify 1 sliding | 46 | 104.7 | 3.7 | 7.6 | 1.0 | 4.3 | 2.4 | 3.2 | 10.6 | 2.0 | 4.4 | **39.2** | 37 % |
| verify 1 full | 16 | 105.3 | 3.7 | 10.0 | 1.1 | 4.4 | 2.8 | 3.2 | 10.7 | 1.9 | 4.4 | **42.1** | 40 % |
| verify 16 sliding | 46 | 252.1 | 4.8 | 10.1 | 3.6 | 4.6 | 9.3 | 4.7 | 34.1 | 6.3 | 5.1 | **82.5** | 33 % |
| verify 16 full | 16 | 337.6 | 4.5 | 27.4 | 3.6 | 4.7 | 8.6 | 4.5 | 30.0 | 6.4 | 4.6 | **94.4** | 28 % |
| verify 32 sliding | 46 | 322.6 | 8.2 | 10.8 | 5.4 | 7.5 | 14.6 | 5.0 | 45.9 | 8.9 | 5.8 | **112.1** | 35 % |
| verify 32 full | 16 | 487.1 | 8.2 | 38.9 | 4.9 | 7.2 | 13.7 | 5.1 | 45.8 | 9.1 | 5.9 | **138.8** | 28 % |
| **score gain if recovered (%)** | | | **2.84** | **5.59** | **1.13** | **3.10** | **2.89** | **2.36** | **12.87** | **1.81** | **3.01** | **42.5** | |

Against the MEASURED single-kernel curve (ramp and tail a lone kernel cannot avoid; glue kernels: launch floor):

| shape | qkv | attn | o | bnd1 | pr | route | moe | un | bnd2 | total lost | lost % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| decode 1 sliding | 2.5 | 4.6 | 0.1 | 4.6 | 1.1 | 3.1 | 10.3 | 0.8 | 4.4 | **31.4** | 38 % |
| decode 1 full | 2.5 | 5.1 | 0.4 | 4.5 | 1.9 | 3.1 | 9.7 | 0.8 | 4.3 | **32.1** | 36 % |
| decode 16 sliding | 2.6 | 5.3 | 0.1 | 4.4 | 1.2 | 3.8 | 14.2 | 0.8 | 4.4 | **36.9** | 27 % |
| decode 16 full | 2.7 | 11.6 | 0.3 | 4.5 | 1.2 | 3.9 | 17.7 | 0.3 | 4.4 | **46.7** | 20 % |
| decode 32 sliding | 3.7 | 5.2 | 1.0 | 4.2 | 3.5 | 3.4 | 24.6 | 0.6 | 4.0 | **50.3** | 28 % |
| decode 32 full | 3.8 | 17.4 | 0.5 | 4.1 | 3.4 | 3.3 | 21.9 | 0.3 | 4.0 | **58.8** | 18 % |
| verify 1 sliding | 2.6 | 7.4 | 0.1 | 4.3 | 1.2 | 3.2 | 8.9 | 1.2 | 4.4 | **33.3** | 32 % |
| verify 1 full | 2.6 | 8.8 | 0.2 | 4.4 | 1.6 | 3.2 | 9.3 | 1.1 | 4.4 | **35.5** | 34 % |
| verify 16 sliding | 3.6 | 9.2 | 2.4 | 5.3 | 8.1 | 4.7 | 33.4 | 5.1 | 5.8 | **77.6** | 31 % |
| verify 16 full | 3.3 | 26.1 | 2.4 | 5.5 | 7.4 | 4.5 | 29.3 | 5.2 | 5.4 | **89.0** | 26 % |
| verify 32 sliding | 7.0 | 9.6 | 4.7 | 9.7 | 14.4 | 5.5 | 44.7 | 8.9 | 8.0 | **112.4** | 35 % |
| verify 32 full | 7.0 | 37.7 | 4.2 | 9.4 | 13.6 | 5.5 | 44.7 | 9.1 | 8.1 | **139.2** | 29 % |
| **score gain if recovered (%)** | **2.08** | **5.07** | **0.51** | **3.26** | **2.07** | **2.38** | **11.87** | **1.20** | **3.16** | **36.7** | |

Ranked (score gain if that stage's lost time were recovered):

| rank | stage | score gain % (vs asymptote) | score gain % (vs single-kernel curve) | lost us vs asymptote by shape (d1s d1f d16s d16f d32s d32f v1s v1f v16s v16f v32s v32f) |
|---|---|---|---|---|
| 1 | moe | **12.87** | 11.87 | 11.6 11.0 15.8 19.2 25.9 23.4 10.6 10.7 34.1 30.0 45.9 45.8 |
| 2 | attn | **5.59** | 5.07 | 4.8 6.2 6.2 12.9 6.4 18.6 7.6 10.0 10.1 27.4 10.8 38.9 |
| 3 | bnd1 | **3.10** | 3.26 | 4.6 4.5 4.4 4.5 4.2 4.1 4.3 4.4 4.6 4.7 7.5 7.2 |
| 4 | bnd2 | **3.01** | 3.16 | 4.4 4.3 4.4 4.4 4.0 4.0 4.4 4.4 5.1 4.6 5.8 5.9 |
| 5 | pr | **2.89** | 2.07 | 2.2 3.0 2.4 2.4 5.6 5.5 2.4 2.8 9.3 8.6 14.6 13.7 |
| 6 | qkv | **2.84** | 2.08 | 3.6 3.6 3.8 3.8 4.8 4.9 3.7 3.7 4.8 4.5 8.2 8.2 |
| 7 | route | **2.36** | 2.38 | 3.1 3.1 3.8 3.9 3.4 3.3 3.2 3.2 4.7 4.5 5.0 5.1 |
| 8 | un | **1.81** | 1.20 | 1.6 1.6 2.0 1.5 1.8 1.6 2.0 1.9 6.3 6.4 8.9 9.1 |
| 9 | o | **1.13** | 0.51 | 1.0 1.3 1.1 1.2 1.9 1.4 1.0 1.1 3.6 3.6 5.4 4.9 |

The "lost" columns are an upper bound on what any rewrite of that stage alone could gain. The glue stages (bnd1, route,
bnd2) have no memory floor, so their whole time beyond the launch floor counts as lost. §3 measures what removing them
actually buys.

## 3. What a fusion can buy, MEASURED by ablation (verifies the fusion-driving claims)

`lab/v_abl.py` (lab only) changes the glue kernels in two ways.
- **Work skipped** (`NP_ABL`): the kernel still launches and does its PDL wait, but skips its work after a correct
  first replay. Its outputs keep their values in persistent buffers.
- **Kernel removed** (`NP_ABL_RM`): a second graph is captured without that launch. Its outputs come from persistent
  buffers that a normal graph filled.

In both modes every downstream kernel does exactly the same work: the MoE durations are unchanged and the output check
passes (0251, 0253). The first route run (0236) showed why persistent buffers are needed: graph-pool aliasing left
stale routing at T ≤ 16 and MoE collapsed to 5 µs, so those rows were discarded.

| change (all 12 shapes, same session) | T ≤ 32: µs per call | T = 128 / 256: µs per call | score gain | label |
|---|---|---|---|---|
| boundary1 work skipped | 1.8–3.0 | 5.6–11.0 | +2.04 % | MEASURED 0236 |
| routing work skipped | 1.8–4.0 | 3.2–5.9 | +2.16 % | MEASURED 0251 |
| boundary2 work skipped | 2.4–3.5 | 3.4–7.6 | +2.21 % | MEASURED 0236 |
| **boundary1 removed** | 2.0–3.7 | 6.6–12.2 | **+2.74 %** | MEASURED 0253 |
| **routing removed** | 3.4–4.5 | 5.3–7.1 | **+2.80 %** | MEASURED 0253 |
| **boundary2 removed** | 3.6–5.2 | 5.3–9.0 | **+3.35 %** | MEASURED 0253 |
| **all three removed** | 11.3–12.8 | 19.2–28.7 | **+9.42 %** | MEASURED 0253 |

What this means for fusion:
- **These are upper bounds.** A fused kernel still has to do the row norms (8192-wide RMS) and the top-k. Inside a GEMM
  epilogue those need a grid-wide reduction, ESTIMATED at ~1–1.5 µs each. So a single fusion realistically returns
  roughly half its row: ~1.3–1.7 %.
- **The boundary itself costs ~0.7–1.1 % each.** That is removal minus work-skip, the launch plus PDL-wait part. Only
  fusing the kernel away removes it; making the glue kernel faster removes only the work part.
- **The only large prize is removing all three (9.4 %).** That takes a persistent post-attention chain, or the routing
  plus both boundaries folded into their GEMM / MoE neighbours.

## 4. MoE internals (the largest stage), MEASURED

Phase stamps from vjeux's own `DBG()` markers. The MoE is built with `-DOKC_DEBUG=1` in a lab variant, plus one stamp
after `griddepcontrol.wait`. Per-CTA `%globaltimer` values; median of 12 cold-L2 replays; µs from the first CTA's entry.
MEASURED 0252.

| shape | T | wait | routing tables | WGS gather+ranges | phase A (median CTA) | A finish spread (max−min) | phase B | barrier wait | final combine (median / last CTA) | kernel (last exit) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode 1 sliding | 1 | 0.2 | 2.1 | 0.0 | 14.9 | 2.1 | 9.6 | 0.8 | 0.2 / 2.1 | 30.0 |
| decode 1 full | 1 | 0.2 | 2.2 | 0.0 | 14.9 | 2.3 | 9.5 | 0.8 | 0.2 / 2.2 | 30.1 |
| decode 16 sliding | 16 | 0.2 | 2.8 | 0.0 | 40.2 | 4.1 | 24.1 | 1.1 | 0.3 / 0.9 | 71.8 |
| decode 16 full | 16 | 0.2 | 2.8 | 0.0 | 48.4 | 3.6 | 27.2 | 1.0 | 0.4 / 1.0 | 82.8 |
| decode 32 sliding | 32 | 0.1 | 1.8 | 2.3 | 60.2 | 4.4 | 30.3 | 0.8 | 1.2 / 5.3 | 103.4 |
| decode 32 full | 32 | 0.1 | 1.8 | 2.1 | 50.8 | 7.0 | 25.1 | 0.8 | 1.0 / 5.4 | 89.1 |
| verify 1 sliding | 8 | 0.2 | 2.3 | 0.0 | 27.5 | 2.4 | 16.6 | 1.0 | 0.4 / 0.9 | 49.2 |
| verify 1 full | 8 | 0.1 | 2.3 | 0.0 | 22.8 | 2.0 | 14.7 | 1.0 | 0.4 / 1.3 | 42.9 |
| verify 16 sliding | 128 | 0.2 | 2.2 | 3.3 | 87.9 | 11.3 | 43.3 | 1.0 | 4.0 / 4.9 | 149.0 |
| verify 16 full | 128 | 0.2 | 2.2 | 3.5 | 87.3 | 12.4 | 42.1 | 1.0 | 4.5 / 5.0 | 145.5 |
| verify 32 sliding | 256 | 0.2 | 2.8 | 4.6 | 114.7 | 15.8 | 56.9 | 0.9 | 6.5 / 8.1 | 193.0 |
| verify 32 full | 256 | 0.2 | 2.8 | 4.5 | 108.8 | 16.1 | 53.4 | 0.8 | 6.3 / 7.9 | 184.5 |

Reading, with the local-expert counts MEASURED in 0245: 3 experts at T = 1, 8–10 at T = 16, 12 / 10 at T = 32, 5–6 at
T = 8, 18 at T = 128, 22 / 20 at T = 256. One expert is 28.3 MB: W13 18.9 MB, W2 9.4 MB.
- **Phase A streams at ~3.6–3.8 TB/s** (ESTIMATED from the stamps and the bytes), 82–86 % of the ceiling. The PM
  samples agree (0235): 85–95 % of DRAM peak per 1.5 µs sample inside the phases.
- **Phase B is slower at small T**: 2.95 TB/s at T = 1, 3.1 TB/s at T = 16 (the A→B handoff, see the bubble below).
- **Structural holes, per call, all without DRAM traffic:**
  - Routing-table prologue after the wait: 1.8–2.8 µs, at every shape.
  - WGS gather and ranges: 2.1–4.6 µs at T ≥ 32.
  - Barrier wait: ~1 µs.
  - Final combine after the grid barrier: 0.2 µs at T ≤ 16, 1.2 µs at T = 32, 4–6.5 µs (last CTA up to 8 µs) at
    T = 128 / 256.
  - The PM timeline shows an A→B bubble, DRAM at 0–15 % for 2–3 samples (~3–4.5 µs) at every shape.
  - At T = 128 / 256 the phase-A finish times spread by 11–16 µs: the stage-range cost model is uneven, so CTAs idle.
- **Sum of the holes** (ESTIMATED): ~7–9 µs at T ≤ 16, ~12 µs at T = 32, ~25–30 µs at T = 128 / 256. That accounts for
  most of the MoE's lost µs (11–46).

## 5. The other stages

| stage | finding | label |
|---|---|---|
| qkv (`sk2`, T ≤ 32) | 10.0–11.4 µs for 28.5 MB (12-bit weights) = 2.5–2.8 TB/s, against 7.5 µs on the single-kernel curve. Grid 96 CTAs (2304 rows / 24) = 0.73 waves. `sk2` runs ~30 GB/s per SM (pooler: 128 CTAs at 3.8 TB/s), so 36 idle SMs cost ~2.5 µs at all 8 T ≤ 32 shapes. No sk2 config has more CTAs without a K split (sk2 has no cross-CTA reduction) | MEASURED 0235 / 0245 |
| qkv / pr / un at T = 256 | qkv 18.1 µs (9.7 GFLOP, 44 MB), pr 34.1 µs (19.3 GFLOP, 82 MB), un 26.2 µs (17.2 GFLOP, 71 MB): memory floor and tensor floor (≈ 10–20 µs each) coincide (ridge). cuBLAS / pinned cuBLASLt reach 55–65 % of max(both). "Lost" overstates what is reachable here | MEASURED 0235; FLOPs ESTIMATED |
| o (`sk2`), pr at T ≤ 16, un at T 16–32 | at the single-kernel curve (0.1–1 µs over) | MEASURED |
| attention, small T sliding | 5.4 µs (T = 1) / 8.2 µs (T = 8) for 0.5–0.6 MB of KV: latency, 32–33 CTAs | MEASURED 0235 |
| attention, full layers | decode 32 full 169.5 µs for 658 MB = 3.9 TB/s (near the curve). verify 16 / 32 full: 103 / 189 µs for 328 / 649 MB = 3.2 / 3.4 TB/s, with 42 / 83 GFLOP (FP8 KV, q_len 8) = 42 / 84 µs of BF16 tensor peak: bandwidth and compute both matter there | MEASURED 0235 / 0245 |
| glue (`_boundary1`, `_route_split` / `_route`, `_boundary2`) | grid = T (1–32 CTAs at T ≤ 32), < 50 % of SMs active the whole time (PM), 4.5–5.5 µs incr each. One program per token, two dependent 8192-wide reductions after the PDL wait | MEASURED 0235 |

## 6. NewCUDA mechanisms ranked with these numbers (orchestrator 07:00 UTC inputs; all CLAIMED until measured)

| rank | mechanism | where the roofline says it applies | ESTIMATED score potential | status |
|---|---|---|---|---|
| 1 | **(b) L2 prefetch of the next kernel's weights during HBM-idle windows** (`cp.async.bulk.prefetch.L2`, within the call) | DRAM is idle while the latency-bound kernels run (PM, 0235). The windows at T ≤ 32 are attention 5–8 µs (next: o, 12.6 MB), boundary1 ~5 µs (next: pooler+router, 61 MB), routing 3.7–4.5 µs plus the MoE routing prologue 2–3 µs (next: the selected experts, known only after top-k), and the MoE final / barrier (next: unpooler). Each window could hold 10–25 MB of the next weights | 2–3 % (if the windows fill at ~4.4 TB/s and an L2 hit costs ~45 % of a DRAM read) | **next experiment**: boundary1 prefetches the pooler weights, measure pr's incr |
| 2 | MoE structural holes (not in the list) | §4: routing prologue 2–3 µs at every shape; final combine 4–6.5 µs and A-phase spread 11–16 µs at T ≥ 128 | 3–5 % | open problem OP1 (vjeux's MoE; shared with the MoE lane) |
| 3 | glue fusion (route→MoE prologue, o + boundary1, un + boundary2) | §3 upper bounds 2.7–3.4 % each, 9.4 % for all three | ~1.3–1.7 % each realistic, more for a persistent chain | design next |
| 4 | (a) PDL early trigger | glue kernels already trigger at entry. `sk2` triggers after its main loop and issues 2 weight stages before its wait. MoE triggers after both phases, but its consumer (unpooler `sk2`) cannot co-reside with MoE's smem anyway. qkv is the first kernel | ≤ 0.5 % (only o after attention, pr after boundary1) | NewCUDA-5b measures the edge types; not duplicated |
| 5 | (c) setmaxnreg producer / consumer in MoE WGS | MoE phases already stream at 82–86 % of the ceiling; the lost time is structural (§4), not consumer issue rate | ≤ 1 % | after OP1 |
| 6 | waves re-split (NewCUDA-5) | no kernel just above a wave boundary; the inverse case (qkv 0.73 waves) needs a stream-K split (OP3) | 0 as stated; ~1.5 % via OP3 | — |
| 7 | (d) elect.sync / try_wait hints / TMA descriptor prefetch | MoE entry to after-wait is already 0.1–0.2 µs | < 0.3 % | last |

## 7. Plan for this round and box time

1. **np2c** (read-only fences, orchestrator 06:5x): DONE.
   - Built by `make_np2c.py`, md5 ef265935. All 11 sites R1–R11 are read-only; they emit no instruction on CUDA 13.0
     (MEASURED fence count, 0263).
   - Gate, soak and changing-input soak OK (0260 / 0261).
   - A/B vs np2b **REAL WIN 0.9971 [0.9955, 0.9986]** (0262).
   - Sanitizers: MoE and sk2 report 0 errors; attention shows the documented upstream pattern (0264 / 0265).
   - np2c is the base for this round's fusion work. Details: NOTES_np1b_np2.md "np2c".
2. **L2-prefetch experiment** (rank 1 above): lab variant, boundary1 prefetching the pooler / router weights and
   attention prefetching o's; nsys incr of pr / o; then the A/B.
3. **Glue fusion design**: routing into the MoE prologue first (its own prologue already rebuilds the routing tables:
   2–3 µs), then the GEMM-epilogue boundaries.
4. MoE structural items (OP1), together with the MoE lane.

Box time still needed this round (ESTIMATED): ~1.5 h of np2c already queued, ~0.5 h for the prefetch experiment and
its A/B, ~3 h for a glue-fusion prototype (build, gate, soaks, sanitizers, 6+6 A/B), ~3 h for one MoE structural fix:
**~8 box-hours** in the next window.

## 8. Open problems (numbers, what was tried, why hard)

- **OP1 MoE structural holes.** 7–30 µs per call (§4) with no DRAM traffic: routing-table prologue 1.8–2.8 µs; WGS
  gather + ranges 2–4.6 µs; A→B bubble ~3–4.5 µs; final combine 4–6.5 µs at T ≥ 128; A-phase finish spread 11–16 µs at
  T ≥ 128.
  - Tried: measurement only (0252, PM 0235).
  - Hard: vjeux's MoE is one cooperative persistent kernel with 4 builds (tiny / tiny2 / mid / WGS). The prologue
    depends on the routing; the bubble is the phase-A → phase-B data dependency through `doneAs` (the W2 GEMM needs the
    whole 4096-wide activation); the spread comes from the WGS cost model. Fixes need its internals (e.g. route →
    job tables emitted by the routing kernel, phase-B weight prefetch before `doneAs`, finer stream-K units at the end
    of phase A). The same kernel is the MoE lane's standalone problem, so changes should be shared.
- **OP2 attention at verify 16 / 32 full**: lost 26–39 µs; KV at 3.2–3.4 TB/s with 42–83 GFLOP of q_len 8 work.
  - Tried: nothing yet.
  - Hard: near the compute / memory ridge on FP8 KV; it is vjeux's attention kernel and the attention lane's problem.
- **OP3 qkv `sk2` uses 96 of 132 SMs** at T ≤ 32: ~2.5 µs × 8 shapes ≈ 1.5–2 % (ESTIMATED).
  - Tried: config review. All qkv configs are 24 rows / CTA; 16 rows → 144 CTAs (> 1 wave); no K split exists.
  - Hard: needs a stream-K split with a cross-CTA reduction in vjeux's `sk2` (or a 2-CTA cluster DSMEM reduction).
- **OP4 T = 256 GEMMs at the ridge**: pr 34 µs and un 26 µs against max(memory, tensor) ≈ 20 / 17 µs. cuBLAS picks
  (pinned descriptors) reach 55–65 %.
  - Hard: needs a GEMM reaching ~80 % of both ceilings at once (8192 × 4608 × 256, 8192 × 4096 × 256).
- **OP5 small-T sliding attention latency**: 5.4–8.2 µs for 0.5 MB at T = 1 / 8 (32–33 CTAs).
  - Hard: a latency chain (page table → K/V → softmax → merge) on few CTAs. Candidate: split-KV over more CTAs, or
    overlap with qkv (F5).

## 9. Per-shape per-kernel roofline tables (generated by lab/roofline.py; times MEASURED 0235, floors ESTIMATED)

Ceiling: DRAM read 4.45 TB/s (MEASURED 0245, best of the bw_probe curve); tensor 989 TFLOP/s (ESTIMATED, datasheet); launch floor 0.59 us with PDL (T <= 32) / 0.66 us plain (MEASURED k-graphfloor).

### decode 1 sliding (T=1, weight 46): span 83.3 us (MEASURED 0235), sum of floors 46.3 us, **lost 37.0 us = 44 % of span**

| # | stage | kernel | grid | waves (last-wave fill) | incr us | dur us | gap us | DRAM MB | TB/s | GFLOP | % peak | tensor pipe % | <50 % SM us | floor us (bound) | lost us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | qkv | `sk2_kernel` | 96 | 0.73 (0.73) | 10.05 | 10.05 | -0.37 | 28.49 | 2.84 | 0.04 | 0.4 | 0.5 | 3.0 | 6.40 (memory) | **3.65** |
| 1 | attn | `attn_kernel` | 32 | 0.08 (0.08) | 5.42 | 5.79 | -2.21 | 0.58 | 0.11 | 0.01 | 0.2 | 0.0 | 6.0 | 0.59 (launch) | **4.83** |
| 2 | o | `sk2_kernel` | 256 | 0.97 (0.97) | 3.82 | 6.00 | -0.26 | 12.63 | 3.30 | 0.02 | 0.4 | 0.2 | 0.0 | 2.84 (memory) | **0.99** |
| 3 | bnd1 | `_boundary1` | 1 | 0.01 (0.01) | 5.20 | 5.44 | -2.59 | 0.10 | 0.02 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **4.61** |
| 4 | pr | `sk2_kernel` | 128 | 0.97 (0.97) | 15.92 | 18.53 | -2.43 | 60.92 | 3.83 | 0.08 | 0.5 | 0.9 | 3.0 | 13.69 (memory) | **2.23** |
| 5 | route | `_route_split` | 1 | 0.00 (0.00) | 3.66 | 6.32 | -0.46 | 0.04 | 0.01 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **3.07** |
| 6 | moe | `moe_fused` | 132 | 1.00 (1.00) | 31.22 | 31.04 | -2.75 | 87.41 | 2.80 | 0.30 | 1.0 | 1.7 | 3.0 | 19.64 (memory) | **11.58** |
| 7 | un | `sk2_kernel` | 128 | 0.97 (0.97) | 3.01 | 5.62 | -0.14 | 6.33 | 2.10 | 0.01 | 0.3 | 0.1 | 3.0 | 1.42 (memory) | **1.59** |
| 8 | bnd2 | `_boundary2` | 1 | 0.01 (0.01) | 4.99 | 5.06 | +0.00 | 0.10 | 0.02 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **4.40** |

### decode 1 full (T=1, weight 16): span 89.0 us (MEASURED 0235), sum of floors 50.4 us, **lost 38.6 us = 43 % of span**

| # | stage | kernel | grid | waves (last-wave fill) | incr us | dur us | gap us | DRAM MB | TB/s | GFLOP | % peak | tensor pipe % | <50 % SM us | floor us (bound) | lost us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | qkv | `sk2_kernel` | 96 | 0.73 (0.73) | 9.98 | 9.98 | -0.35 | 28.49 | 2.85 | 0.04 | 0.4 | 0.5 | 3.0 | 6.40 (memory) | **3.58** |
| 1 | attn | `attn_kernel` | 252 | 0.64 (0.64) | 10.93 | 11.26 | -2.56 | 20.88 | 1.91 | 0.33 | 3.0 | 0.5 | 3.0 | 4.69 (memory) | **6.24** |
| 2 | o | `sk2_kernel` | 256 | 0.97 (0.97) | 4.14 | 6.59 | -0.37 | 12.63 | 3.05 | 0.02 | 0.4 | 0.2 | 3.0 | 2.84 (memory) | **1.31** |
| 3 | bnd1 | `_boundary1` | 1 | 0.01 (0.01) | 5.06 | 5.36 | -2.50 | 0.10 | 0.02 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **4.47** |
| 4 | pr | `sk2_kernel` | 128 | 0.97 (0.97) | 16.70 | 18.66 | -2.70 | 60.83 | 3.64 | 0.08 | 0.5 | 0.9 | 3.0 | 13.67 (memory) | **3.04** |
| 5 | route | `_route_split` | 1 | 0.00 (0.00) | 3.68 | 6.37 | -0.42 | 0.04 | 0.01 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **3.09** |
| 6 | moe | `moe_fused` | 132 | 1.00 (1.00) | 30.61 | 30.94 | -2.66 | 87.42 | 2.86 | 0.30 | 1.0 | 1.8 | 3.0 | 19.64 (memory) | **10.97** |
| 7 | un | `sk2_kernel` | 128 | 0.97 (0.97) | 3.01 | 5.62 | -0.14 | 6.33 | 2.10 | 0.01 | 0.3 | 0.1 | 1.5 | 1.42 (memory) | **1.59** |
| 8 | bnd2 | `_boundary2` | 1 | 0.01 (0.01) | 4.90 | 5.02 | +0.00 | 0.10 | 0.02 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **4.31** |

### decode 16 sliding (T=16, weight 46): span 138.8 us (MEASURED 0235), sum of floors 94.9 us, **lost 43.8 us = 32 % of span**

| # | stage | kernel | grid | waves (last-wave fill) | incr us | dur us | gap us | DRAM MB | TB/s | GFLOP | % peak | tensor pipe % | <50 % SM us | floor us (bound) | lost us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | qkv | `sk2_kernel` | 96 | 0.73 (0.73) | 10.22 | 10.22 | -0.40 | 28.76 | 2.81 | 0.60 | 6.0 | 0.5 | 4.5 | 6.46 (memory) | **3.76** |
| 1 | attn | `attn_kernel` | 16 | 0.65 (0.65) | 8.16 | 8.58 | -2.54 | 8.70 | 1.07 | 0.13 | 1.7 | 0.2 | 3.0 | 1.95 (memory) | **6.21** |
| 2 | o | `sk2_kernel` | 256 | 0.97 (0.97) | 3.90 | 6.32 | -0.34 | 12.66 | 3.24 | 0.27 | 7.0 | 0.2 | 3.0 | 2.84 (memory) | **1.06** |
| 3 | bnd1 | `_boundary1` | 16 | 0.12 (0.12) | 4.99 | 5.34 | -2.42 | 0.83 | 0.17 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **4.40** |
| 4 | pr | `sk2_kernel` | 128 | 0.97 (0.97) | 16.16 | 18.54 | -2.94 | 61.25 | 3.79 | 1.21 | 7.6 | 1.0 | 3.0 | 13.76 (memory) | **2.40** |
| 5 | route | `_route_split` | 16 | 0.02 (0.02) | 4.42 | 7.12 | -0.42 | 0.17 | 0.04 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **3.83** |
| 6 | moe | `moe_fused` | 132 | 1.00 (1.00) | 72.06 | 72.33 | -1.09 | 250.54 | 3.48 | 2.32 | 3.2 | 4.0 | 3.0 | 56.28 (memory) | **15.78** |
| 7 | un | `sk2_kernel` | 256 | 0.97 (0.97) | 13.81 | 15.04 | -0.22 | 52.64 | 3.81 | 1.07 | 7.9 | 0.9 | 1.5 | 11.83 (memory) | **1.98** |
| 8 | bnd2 | `_boundary2` | 16 | 0.12 (0.12) | 5.02 | 5.22 | +0.00 | 0.85 | 0.17 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **4.43** |

### decode 16 full (T=16, weight 16): span 230.1 us (MEASURED 0235), sum of floors 176.1 us, **lost 54.0 us = 23 % of span**

| # | stage | kernel | grid | waves (last-wave fill) | incr us | dur us | gap us | DRAM MB | TB/s | GFLOP | % peak | tensor pipe % | <50 % SM us | floor us (bound) | lost us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | qkv | `sk2_kernel` | 96 | 0.73 (0.73) | 10.30 | 10.30 | -0.48 | 28.73 | 2.79 | 0.60 | 5.9 | 0.5 | 1.5 | 6.46 (memory) | **3.85** |
| 1 | attn | `attn_kernel` | 264 | 1.00 (1.00) | 88.34 | 88.78 | -2.06 | 335.72 | 3.80 | 5.25 | 6.0 | 6.1 | 6.0 | 75.42 (memory) | **12.91** |
| 2 | o | `sk2_kernel` | 256 | 0.97 (0.97) | 4.02 | 6.08 | -0.58 | 12.66 | 3.15 | 0.27 | 6.8 | 0.2 | 3.0 | 2.84 (memory) | **1.17** |
| 3 | bnd1 | `_boundary1` | 16 | 0.12 (0.12) | 5.09 | 5.60 | -2.74 | 0.83 | 0.16 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **4.50** |
| 4 | pr | `sk2_kernel` | 128 | 0.97 (0.97) | 16.13 | 18.59 | -2.88 | 61.03 | 3.78 | 1.21 | 7.6 | 0.9 | 4.5 | 13.71 (memory) | **2.42** |
| 5 | route | `_route_split` | 16 | 0.02 (0.02) | 4.51 | 7.46 | -0.46 | 0.17 | 0.04 | 0.00 | 0.0 | 0.0 | 4.5 | 0.59 (launch) | **3.92** |
| 6 | moe | `moe_fused` | 132 | 1.00 (1.00) | 83.39 | 83.76 | -1.44 | 285.55 | 3.42 | 2.72 | 3.3 | 5.1 | 3.0 | 64.15 (memory) | **19.24** |
| 7 | un | `sk2_kernel` | 256 | 0.97 (0.97) | 13.33 | 14.72 | -0.06 | 52.50 | 3.94 | 1.07 | 8.1 | 0.8 | 3.0 | 11.79 (memory) | **1.53** |
| 8 | bnd2 | `_boundary2` | 16 | 0.12 (0.12) | 5.02 | 5.02 | +0.00 | 0.85 | 0.17 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **4.43** |

### decode 32 sliding (T=32, weight 46): span 176.9 us (MEASURED 0235), sum of floors 118.8 us, **lost 58.2 us = 33 % of span**

| # | stage | kernel | grid | waves (last-wave fill) | incr us | dur us | gap us | DRAM MB | TB/s | GFLOP | % peak | tensor pipe % | <50 % SM us | floor us (bound) | lost us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | qkv | `sk2_kernel` | 96 | 0.73 (0.73) | 11.36 | 11.36 | -0.22 | 29.02 | 2.55 | 1.21 | 10.8 | 1.0 | 4.5 | 6.52 (memory) | **4.84** |
| 1 | attn | `attn_kernel` | 8 | 0.65 (0.65) | 10.29 | 10.19 | -1.95 | 17.37 | 1.69 | 0.27 | 2.6 | 0.4 | 1.5 | 3.90 (memory) | **6.39** |
| 2 | o | `sk2_kernel` | 256 | 0.97 (0.97) | 4.77 | 6.61 | -0.29 | 12.69 | 2.66 | 0.54 | 11.4 | 0.5 | 3.0 | 2.85 (memory) | **1.92** |
| 3 | bnd1 | `_boundary1` | 32 | 0.24 (0.24) | 4.80 | 5.06 | -2.27 | 1.62 | 0.34 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **4.21** |
| 4 | pr | `sk2_kernel` | 128 | 0.97 (0.97) | 14.27 | 16.38 | -0.51 | 53.00 | 3.71 | 2.15 | 15.2 | 1.7 | 1.5 | 11.91 (memory) | **2.37** |
| 5 | pr | `sk2_kernel` | 96 | 0.73 (0.73) | 5.28 | 5.65 | -0.69 | 8.93 | 1.69 | 0.27 | 5.1 | 0.2 | 3.0 | 2.01 (memory) | **3.27** |
| 6 | route | `_route_split` | 32 | 0.04 (0.04) | 3.97 | 4.64 | -0.50 | 0.32 | 0.08 | 0.00 | 0.0 | 0.0 | 4.5 | 0.59 (launch) | **3.38** |
| 7 | moe | `moe_fused` | 132 | 1.00 (1.00) | 103.87 | 104.03 | -4.99 | 346.93 | 3.34 | 4.93 | 4.8 | 4.2 | 6.0 | 77.94 (memory) | **25.93** |
| 8 | un | `sk2_kernel` | 128 | 0.97 (0.97) | 13.70 | 18.59 | -0.56 | 52.80 | 3.86 | 2.15 | 15.9 | 1.8 | 1.5 | 11.86 (memory) | **1.83** |
| 9 | bnd2 | `_boundary2` | 32 | 0.24 (0.24) | 4.61 | 5.12 | +0.00 | 1.64 | 0.36 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **4.02** |

### decode 32 full (T=32, weight 16): span 319.8 us (MEASURED 0235), sum of floors 253.0 us, **lost 66.8 us = 21 % of span**

| # | stage | kernel | grid | waves (last-wave fill) | incr us | dur us | gap us | DRAM MB | TB/s | GFLOP | % peak | tensor pipe % | <50 % SM us | floor us (bound) | lost us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | qkv | `sk2_kernel` | 96 | 0.73 (0.73) | 11.39 | 11.39 | -0.16 | 29.04 | 2.55 | 1.21 | 10.7 | 1.0 | 3.0 | 6.52 (memory) | **4.87** |
| 1 | attn | `attn_kernel` | 264 | 1.00 (1.00) | 169.53 | 169.76 | -2.82 | 671.82 | 3.96 | 10.53 | 6.3 | 9.6 | 6.0 | 150.93 (memory) | **18.61** |
| 2 | o | `sk2_kernel` | 256 | 0.97 (0.97) | 4.29 | 6.90 | -0.34 | 12.69 | 2.96 | 0.54 | 12.7 | 0.5 | 1.5 | 2.85 (memory) | **1.44** |
| 3 | bnd1 | `_boundary1` | 32 | 0.24 (0.24) | 4.74 | 5.09 | -2.24 | 1.62 | 0.34 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **4.15** |
| 4 | pr | `sk2_kernel` | 128 | 0.97 (0.97) | 14.10 | 16.22 | -0.35 | 53.14 | 3.77 | 2.15 | 15.4 | 1.7 | 1.5 | 11.94 (memory) | **2.16** |
| 5 | pr | `sk2_kernel` | 96 | 0.73 (0.73) | 5.36 | 5.66 | -0.72 | 8.93 | 1.67 | 0.27 | 5.1 | 0.2 | 1.5 | 2.01 (memory) | **3.35** |
| 6 | route | `_route_split` | 32 | 0.04 (0.04) | 3.90 | 4.64 | -0.45 | 0.32 | 0.08 | 0.00 | 0.0 | 0.0 | 4.5 | 0.59 (launch) | **3.31** |
| 7 | moe | `moe_fused` | 132 | 1.00 (1.00) | 88.49 | 89.06 | -4.62 | 289.85 | 3.28 | 4.73 | 5.4 | 3.1 | 4.5 | 65.12 (memory) | **23.38** |
| 8 | un | `sk2_kernel` | 128 | 0.97 (0.97) | 13.44 | 18.03 | -0.56 | 52.89 | 3.94 | 2.15 | 16.2 | 1.6 | 3.0 | 11.88 (memory) | **1.56** |
| 9 | bnd2 | `_boundary2` | 32 | 0.24 (0.24) | 4.58 | 5.14 | +0.00 | 1.64 | 0.36 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **3.99** |

### verify 1 sliding (T=8, weight 46): span 104.7 us (MEASURED 0235), sum of floors 65.5 us, **lost 39.2 us = 37 % of span**

| # | stage | kernel | grid | waves (last-wave fill) | incr us | dur us | gap us | DRAM MB | TB/s | GFLOP | % peak | tensor pipe % | <50 % SM us | floor us (bound) | lost us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | qkv | `sk2_kernel` | 96 | 0.73 (0.73) | 10.16 | 10.16 | -0.46 | 28.63 | 2.82 | 0.30 | 3.0 | 0.5 | 1.5 | 6.43 (memory) | **3.73** |
| 1 | attn | `attn_kernel` | 33 | 0.12 (0.12) | 8.24 | 8.61 | -3.58 | 0.64 | 0.08 | 0.07 | 0.8 | 0.0 | 9.0 | 0.59 (launch) | **7.65** |
| 2 | o | `sk2_kernel` | 256 | 0.97 (0.97) | 3.87 | 7.44 | -0.34 | 12.64 | 3.27 | 0.13 | 3.5 | 0.2 | 3.0 | 2.84 (memory) | **1.03** |
| 3 | bnd1 | `_boundary1` | 8 | 0.06 (0.06) | 4.86 | 5.18 | -2.22 | 0.44 | 0.09 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **4.27** |
| 4 | pr | `sk2_kernel` | 128 | 0.97 (0.97) | 16.14 | 18.37 | -2.91 | 61.22 | 3.79 | 0.60 | 3.8 | 0.9 | 3.0 | 13.75 (memory) | **2.39** |
| 5 | route | `_route_split` | 8 | 0.01 (0.01) | 3.74 | 6.53 | -0.40 | 0.10 | 0.03 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **3.15** |
| 6 | moe | `moe_fused` | 132 | 1.00 (1.00) | 49.28 | 49.62 | -1.17 | 172.27 | 3.50 | 1.21 | 2.5 | 3.4 | 1.5 | 38.70 (memory) | **10.58** |
| 7 | un | `sk2_kernel` | 128 | 0.97 (0.97) | 3.44 | 4.66 | -0.34 | 6.39 | 1.86 | 0.07 | 2.0 | 0.1 | 3.0 | 1.43 (memory) | **2.01** |
| 8 | bnd2 | `_boundary2` | 8 | 0.06 (0.06) | 4.99 | 5.26 | +0.00 | 0.34 | 0.07 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **4.40** |

### verify 1 full (T=8, weight 16): span 105.3 us (MEASURED 0235), sum of floors 63.3 us, **lost 42.1 us = 40 % of span**

| # | stage | kernel | grid | waves (last-wave fill) | incr us | dur us | gap us | DRAM MB | TB/s | GFLOP | % peak | tensor pipe % | <50 % SM us | floor us (bound) | lost us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | qkv | `sk2_kernel` | 96 | 0.73 (0.73) | 10.10 | 10.10 | -0.53 | 28.62 | 2.83 | 0.30 | 3.0 | 0.5 | 4.5 | 6.43 (memory) | **3.67** |
| 1 | attn | `attn_kernel` | 252 | 0.95 (0.95) | 14.72 | 15.17 | -3.22 | 21.15 | 1.44 | 2.62 | 18.0 | 0.8 | 3.0 | 4.75 (memory) | **9.97** |
| 2 | o | `sk2_kernel` | 256 | 0.97 (0.97) | 3.92 | 7.20 | -0.24 | 12.64 | 3.23 | 0.13 | 3.5 | 0.2 | 1.5 | 2.84 (memory) | **1.08** |
| 3 | bnd1 | `_boundary1` | 8 | 0.06 (0.06) | 5.02 | 5.17 | -2.26 | 0.44 | 0.09 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **4.43** |
| 4 | pr | `sk2_kernel` | 128 | 0.97 (0.97) | 16.48 | 18.62 | -2.82 | 60.98 | 3.70 | 0.60 | 3.7 | 0.8 | 3.0 | 13.70 (memory) | **2.78** |
| 5 | route | `_route_split` | 8 | 0.01 (0.01) | 3.79 | 6.64 | -0.42 | 0.10 | 0.03 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **3.20** |
| 6 | moe | `moe_fused` | 132 | 1.00 (1.00) | 43.01 | 43.52 | -1.39 | 143.94 | 3.35 | 1.41 | 3.3 | 2.7 | 3.0 | 32.34 (memory) | **10.67** |
| 7 | un | `sk2_kernel` | 128 | 0.97 (0.97) | 3.30 | 4.64 | -0.24 | 6.39 | 1.94 | 0.07 | 2.1 | 0.1 | 3.0 | 1.43 (memory) | **1.86** |
| 8 | bnd2 | `_boundary2` | 8 | 0.06 (0.06) | 4.99 | 5.25 | +0.00 | 0.34 | 0.07 | 0.00 | 0.0 | 0.0 | 6.0 | 0.59 (launch) | **4.40** |

### verify 16 sliding (T=128, weight 46): span 252.1 us (MEASURED 0235), sum of floors 169.6 us, **lost 82.5 us = 33 % of span**

| # | stage | kernel | grid | waves (last-wave fill) | incr us | dur us | gap us | DRAM MB | TB/s | GFLOP | % peak | tensor pipe % | <50 % SM us | floor us (bound) | lost us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | qkv | `qb_kernel` | 108 | 0.82 (0.82) | 14.14 | 14.14 | +0.51 | 41.53 | 2.94 | 4.83 | 34.5 | 2.6 | 1.5 | 9.33 (memory) | **4.81** |
| 1 | attn | `attn_kernel` | 8 | 0.48 (0.48) | 12.24 | 11.74 | +0.54 | 9.69 | 0.79 | 1.07 | 8.9 | 0.3 | 1.5 | 2.18 (memory) | **10.06** |
| 2 | o | `ol_projection` | 128 | 0.97 (0.97) | 7.46 | 6.85 | +0.42 | 17.05 | 2.29 | 2.15 | 29.1 | 1.3 | 1.5 | 3.83 (memory) | **3.63** |
| 3 | bnd1 | `_boundary1` | 128 | 0.97 (0.97) | 5.98 | 5.57 | +0.43 | 6.34 | 1.06 | 0.00 | 0.0 | 0.0 | 1.5 | 1.42 (memory) | **4.56** |
| 4 | pr | `nvjet_sm90_tss_96x64_64x10_4` | 8 | 0.73 (0.73) | 27.30 | 26.27 | +0.40 | 80.09 | 2.93 | 9.66 | 35.8 | 4.5 | 3.0 | 17.99 (memory) | **9.30** |
| 5 | route | `_route` | 128 | 0.19 (0.19) | 5.38 | 4.94 | +0.45 | 2.39 | 0.44 | 0.00 | 0.0 | 0.0 | 1.5 | 0.66 (launch) | **4.72** |
| 6 | moe | `moe_fused` | 132 | 1.00 (1.00) | 150.97 | 150.57 | +0.70 | 520.12 | 3.45 | 17.21 | 11.5 | 8.1 | 1.5 | 116.85 (memory) | **34.13** |
| 7 | un | `nvjet_sm90_tst_128x64_64x8_1` | 2 | 0.97 (0.97) | 22.13 | 21.36 | +0.32 | 70.66 | 3.19 | 8.59 | 39.3 | 4.2 | 3.0 | 15.88 (memory) | **6.25** |
| 8 | bnd2 | `_boundary2` | 128 | 0.48 (0.48) | 6.48 | 5.82 | +0.00 | 6.36 | 0.98 | 0.00 | 0.0 | 0.0 | 3.0 | 1.43 (memory) | **5.05** |

### verify 16 full (T=128, weight 16): span 337.6 us (MEASURED 0235), sum of floors 243.3 us, **lost 94.4 us = 28 % of span**

| # | stage | kernel | grid | waves (last-wave fill) | incr us | dur us | gap us | DRAM MB | TB/s | GFLOP | % peak | tensor pipe % | <50 % SM us | floor us (bound) | lost us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | qkv | `qb_kernel` | 108 | 0.82 (0.82) | 13.82 | 13.82 | +0.51 | 41.53 | 3.00 | 4.83 | 35.3 | 2.5 | 3.0 | 9.33 (memory) | **4.49** |
| 1 | attn | `attn_kernel` | 264 | 1.00 (1.00) | 103.34 | 102.75 | +0.58 | 337.84 | 3.27 | 41.94 | 41.0 | 8.7 | 3.0 | 75.90 (memory) | **27.45** |
| 2 | o | `ol_projection` | 128 | 0.97 (0.97) | 7.42 | 6.88 | +0.42 | 17.05 | 2.30 | 2.15 | 29.2 | 1.3 | 1.5 | 3.83 (memory) | **3.59** |
| 3 | bnd1 | `_boundary1` | 128 | 0.97 (0.97) | 6.13 | 5.70 | +0.46 | 6.34 | 1.03 | 0.00 | 0.0 | 0.0 | 1.5 | 1.42 (memory) | **4.70** |
| 4 | pr | `nvjet_sm90_tss_96x64_64x10_4` | 8 | 0.73 (0.73) | 26.64 | 26.14 | +0.26 | 80.08 | 3.01 | 9.66 | 36.7 | 5.3 | 3.0 | 17.99 (memory) | **8.65** |
| 5 | route | `_route` | 128 | 0.19 (0.19) | 5.12 | 4.88 | +0.42 | 2.39 | 0.47 | 0.00 | 0.0 | 0.0 | 3.0 | 0.66 (launch) | **4.46** |
| 6 | moe | `moe_fused` | 132 | 1.00 (1.00) | 146.86 | 146.26 | +0.74 | 520.10 | 3.54 | 18.72 | 12.9 | 7.5 | 0.0 | 116.84 (memory) | **30.02** |
| 7 | un | `nvjet_sm90_tst_128x64_64x8_1` | 2 | 0.97 (0.97) | 22.22 | 21.36 | +0.30 | 70.62 | 3.18 | 8.59 | 39.1 | 4.0 | 3.0 | 15.87 (memory) | **6.36** |
| 8 | bnd2 | `_boundary2` | 128 | 0.48 (0.48) | 6.06 | 5.76 | +0.00 | 6.36 | 1.05 | 0.00 | 0.0 | 0.0 | 0.0 | 1.43 (memory) | **4.64** |

### verify 32 sliding (T=256, weight 46): span 322.6 us (MEASURED 0235), sum of floors 210.5 us, **lost 112.1 us = 35 % of span**

| # | stage | kernel | grid | waves (last-wave fill) | incr us | dur us | gap us | DRAM MB | TB/s | GFLOP | % peak | tensor pipe % | <50 % SM us | floor us (bound) | lost us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | qkv | `nvjet_sm90_tst_72x64_64x12_1` | 1 | 0.97 (0.97) | 18.13 | 18.13 | +0.38 | 44.17 | 2.44 | 9.66 | 53.9 | 4.7 | 3.0 | 9.92 (memory) | **8.20** |
| 1 | attn | `attn_kernel` | 4 | 0.48 (0.48) | 15.17 | 14.81 | +0.88 | 19.37 | 1.28 | 2.15 | 14.3 | 0.6 | 3.0 | 4.35 (memory) | **10.82** |
| 2 | o | `rl_early_projection` | 128 | 0.97 (0.97) | 9.76 | 8.78 | +0.53 | 17.32 | 1.77 | 4.29 | 44.5 | 2.7 | 3.0 | 4.34 (compute) | **5.42** |
| 3 | bnd1 | `_boundary1` | 256 | 1.94 (0.94) | 10.37 | 9.79 | +0.43 | 12.84 | 1.24 | 0.00 | 0.0 | 0.0 | 1.5 | 2.88 (memory) | **7.48** |
| 4 | pr | `nvjet_sm90_tss_80x128_64x8_4` | 8 | 0.91 (0.91) | 34.11 | 33.33 | +0.26 | 82.18 | 2.41 | 19.33 | 57.3 | 8.2 | 3.0 | 19.54 (compute) | **14.57** |
| 5 | route | `_route` | 256 | 0.39 (0.39) | 6.11 | 5.89 | +0.46 | 4.74 | 0.78 | 0.00 | 0.0 | 0.0 | 3.0 | 1.07 (memory) | **5.05** |
| 6 | moe | `moe_fused` | 132 | 1.00 (1.00) | 194.03 | 193.65 | +0.78 | 659.39 | 3.40 | 33.02 | 17.2 | 12.4 | 3.0 | 148.14 (memory) | **45.90** |
| 7 | un | `nvjet_sm90_tst_128x128_64x6_` | 1 | 0.97 (0.97) | 26.22 | 25.71 | +0.29 | 71.37 | 2.72 | 17.18 | 66.2 | 9.2 | 1.5 | 17.37 (compute) | **8.85** |
| 8 | bnd2 | `_boundary2` | 256 | 0.97 (0.97) | 8.69 | 8.42 | +0.00 | 12.65 | 1.46 | 0.00 | 0.0 | 0.0 | 3.0 | 2.84 (memory) | **5.85** |

### verify 32 full (T=256, weight 16): span 487.1 us (MEASURED 0235), sum of floors 348.4 us, **lost 138.8 us = 28 % of span**

| # | stage | kernel | grid | waves (last-wave fill) | incr us | dur us | gap us | DRAM MB | TB/s | GFLOP | % peak | tensor pipe % | <50 % SM us | floor us (bound) | lost us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | qkv | `nvjet_sm90_tst_72x64_64x12_1` | 1 | 0.97 (0.97) | 18.08 | 18.08 | +0.26 | 44.04 | 2.44 | 9.66 | 54.0 | 5.3 | 1.5 | 9.89 (memory) | **8.19** |
| 1 | attn | `attn_kernel` | 264 | 1.00 (1.00) | 188.74 | 188.41 | +0.54 | 667.05 | 3.53 | 83.12 | 44.5 | 13.3 | 1.5 | 149.86 (memory) | **38.88** |
| 2 | o | `rl_early_projection` | 128 | 0.97 (0.97) | 9.28 | 8.72 | +0.38 | 17.32 | 1.87 | 4.29 | 46.8 | 2.4 | 1.5 | 4.34 (compute) | **4.94** |
| 3 | bnd1 | `_boundary1` | 256 | 1.94 (0.94) | 10.02 | 9.60 | +0.43 | 12.65 | 1.26 | 0.00 | 0.0 | 0.0 | 1.5 | 2.84 (memory) | **7.18** |
| 4 | pr | `nvjet_sm90_tss_80x128_64x8_4` | 8 | 0.91 (0.91) | 33.23 | 32.86 | +0.29 | 81.94 | 2.47 | 19.33 | 58.8 | 8.9 | 3.0 | 19.54 (compute) | **13.69** |
| 5 | route | `_route` | 256 | 0.39 (0.39) | 6.19 | 5.82 | +0.42 | 4.74 | 0.77 | 0.00 | 0.0 | 0.0 | 3.0 | 1.07 (memory) | **5.13** |
| 6 | moe | `moe_fused` | 132 | 1.00 (1.00) | 186.40 | 186.40 | +0.72 | 625.94 | 3.36 | 32.11 | 17.4 | 11.8 | 3.0 | 140.62 (memory) | **45.78** |
| 7 | un | `nvjet_sm90_tst_128x128_64x6_` | 1 | 0.97 (0.97) | 26.48 | 25.54 | +0.26 | 71.64 | 2.71 | 17.18 | 65.6 | 8.5 | 1.5 | 17.37 (compute) | **9.11** |
| 8 | bnd2 | `_boundary2` | 256 | 0.97 (0.97) | 8.74 | 8.40 | +0.00 | 12.66 | 1.45 | 0.00 | 0.0 | 0.0 | 3.0 | 2.84 (memory) | **5.89** |


## 10. Cross-check with the standalone roofline constants (orchestrator 07:1x; dev/research/ROOFLINE_moe_attn_2026-10-28.md, CLAIMED there, MEASURED here 0235)

MoE fit t = 8.6 us + bytes / 4.08 TB/s; sliding attention fit t = 4.7 us + MB / 3.2 (q1), 7.0 + MB / 2.4 (q8). Decode's measured incr against the fits:

| shape | MoE incr | MoE fit | MoE excess over fit | sliding attn incr | attn fit |
|---|---|---|---|---|---|
| decode 1 sliding | 31.2 | 30.0 | +1.2 | 5.4 | 4.9 |
| decode 1 full | 30.6 | 30.0 | +0.6 | (full layer) | |
| decode 16 sliding | 72.1 | 70.0 | +2.1 | 8.2 | 7.4 |
| decode 16 full | 83.4 | 78.6 | +4.8 | (full layer) | |
| decode 32 sliding | 103.9 | 93.6 | +10.2 | 10.3 | 10.1 |
| decode 32 full | 88.5 | 79.6 | +8.9 | (full layer) | |
| verify 1 sliding | 49.3 | 50.8 | -1.5 | 8.2 | 7.3 |
| verify 1 full | 43.0 | 43.9 | -0.9 | (full layer) | |
| verify 16 sliding | 151.0 | 136.1 | +14.9 | 12.2 | 11.0 |
| verify 16 full | 146.9 | 136.1 | +10.8 | (full layer) | |
| verify 32 sliding | 194.0 | 170.2 | +23.8 | 15.2 | 15.1 |
| verify 32 full | 186.4 | 162.0 | +24.4 | (full layer) | |

Reading: the same fixed costs are inside decode. MoE matches the fit within about 2 us at T <= 16; sliding attention matches within 0.1–1.2 us at every T.
The decode MoE runs 9–25 us above the fit at T >= 32. That is the WGS build: gather and ranges 2–4.6 us, phase-A spread 4–16 us, final combine 1–6.5 us (§4).
Per the orchestrator, the kernel-internal constants go to Kimi (MoE) and Sol (sliding attention), and their fixes get ported. This round works on what the decode chain adds between kernels: the glue boundaries (§3), HBM-idle windows (L2 prefetch, §6), qkv occupancy (OP3), and the T >= 32 MoE extras, flagged to Kimi.

## 11. PDL placement in np2b / np2c (orchestrator 07:2x; NewCUDA-2b claims CLAIMED, H200 runs queued by them)

Source review (np2c line numbers). PDL is on only for T ≤ 32 (`PDL_MAX_T = 32`; vjeux measured ~1 % loss at T = 256
with big grids). At T ≥ 128 every boundary is a plain launch, and the MEASURED gaps there are +0.3…+0.9 µs (0235).

| kernel | before its `griddepcontrol.wait` (overlaps the predecessor) | trigger (`launch_dependents`) |
|---|---|---|
| qkv (sk2, first kernel) | 2 weight stages (BFP_PDL_N = 2) | after the main loop, before the epilogue stores |
| attention (`attn_kernel`) | page indices, constants, the first K/V tiles | end of the tile loop, before merge / finalize (l. 3018 / 3759) |
| o, pooler+router, unpooler (sk2) | 2 weight stages each | after the main loop (l. 10585) |
| `_boundary1`, `_route_split` / `_route`, `_boundary2` (Triton) | gate vectors, bias, `stream`; `_boundary2` also `s1` | **entry** (before their own wait) |
| MoE (`moe_fused`) | nothing (waits at entry, l. 8420) | after phases A / B, before its grid barrier and final combine (l. 8664) |

Notes:
- **Entry triggers are not a race here.** Every consumer reads its predecessor's data only after its own
  `griddepcontrol.wait`, which (PTX ISA) waits until the prerequisite grid has completed and its memory is visible.
  The NewCUDA-2b "entry fails the output check" result needs a consumer that reads before waiting.
- **One pre-wait read relies on transitive completion.** `_boundary2` loads `s1` (written by `_boundary1`) before its
  wait. That is safe because every kernel in between waits before its own trigger: sk2 and MoE trigger after their
  wait. vjeux documents this at `_boundary2`. A fusion that changes any trigger in that chain must re-check it.
- **"Trigger right after the producing write" (claimed 0.739 vs 0.959 for end-of-kernel, sm_120, 9 trivial kernels)**:
  np2b's producers already trigger before their epilogues. What the trigger can buy here is limited by co-residency.
  MoE takes every SM's shared memory, so the unpooler's CTAs cannot become resident early anyway. Measure on the H200
  before acting.
- **Bigger PDL lever (ESTIMATED):** PDL at T ≥ 128 for the boundaries into and out of the small kernels (glue,
  attention). The positive gaps there sum to ~4–6 µs per call, ≈ 1–1.5 % at verify 16 / 32 (weight 46). It was
  rejected as a blanket switch (big-grid loss), not per boundary.
- **L2 prefetch (3):** `lab/v_pf.py` experiment queued as 0284. CLAIMED 0.904 on the dependent kernel on sm_120;
  measured here on the H200 at T ≤ 32 (o after attention, pooler after boundary1).

## 12. L2-prefetch experiment 1 (0284): side-branch prefetch kernel, NEGATIVE as built

`lab/v_pf.py`: a 1-CTA kernel on a forked graph branch issues `cp.async.bulk.prefetch.L2` for o's weights during
attention (NP_PF=1) and for the pooler's during boundary1 (NP_PF=2). T ≤ 32 only. Same-session nsys spans, output
check OK:

| variant | decode 1 sliding span | T ≤ 32 shapes | T ≥ 128 | score | label |
|---|---|---|---|---|---|
| np2b path (NP_PF=0) | 83.5 µs | | | | MEASURED 0284 |
| NP_PF=1 (o weights, 12.6 MB) | 111.2 µs | +15…+28 µs | unchanged | **−11.9 %** | MEASURED 0284 |
| NP_PF=2 (pooler head, 20 MB) | 150.4 µs | +62…+71 µs | unchanged | **−28.8 %** | MEASURED 0284 |

Why it failed (MEASURED from the traces):
1. **One CTA cannot drive the prefetch fast enough.** It issued 12.6 MB in 62.6 µs and 20 MB in 92 µs: ~0.2 TB/s per
   SM for `cp.async.bulk.prefetch.L2`.
2. **The cooperative MoE launch waits for any concurrent kernel.** MoE needs every SM (K3 coop), so it started only
   when the prefetch kernel ended. This is the whole slowdown. It also matters for NewCUDA-5b-style graph branches:
   nothing may run beside the MoE launch.
3. **The prefetch itself did help the kernel it fed:** o-proj went from 6.9 to 5.95 µs even at that rate.
4. **The prototype also prefetched the wrong bytes for pr.** sk2's weight stream is stage-major
   (`wsrc + stage * wstride`), so the useful bytes are the head of the buffer, not per-CTA segment heads.

Follow-up queued before the cap (0293, `lab/make_skpf.py`): use the PDL window of the sk2 kernels themselves, where all
128–256 CTAs are already resident before their wait.
- `BFP_PDL_N` 2 → 4 / 16: more smem stages issued before `griddepcontrol.wait`.
- sk2 self-prefetch of each CTA's next 8 / 32 stages into L2 before the wait.

Box time still needed (ESTIMATED): **~8 h next window**.
- A/B and safety checks of the best 0293 variant: ~1.5 h.
- Glue-fusion prototype (routing into MoE, or a boundary into its GEMM): ~3–4 h with gate, soaks, sanitizers and
  6 + 6 A/B.
- One combined exact-file check: on the judge, not the box.
- Margin for the PDL-at-T ≥ 128 per-boundary experiment: ~1 h.

## 13. L2-prefetch experiment 2 (0293): use the sk2 kernels' own PDL window, also NEGATIVE

Same-session nsys spans; output check OK on all variants; T ≥ 128 is unchanged (no PDL there).

| variant (from np2c) | score vs np2c | label |
|---|---|---|
| `BFP_PDL_N` 2 → 4 (smem stages before the wait) | −0.84 % | MEASURED 0293 |
| `BFP_PDL_N` 2 → 16 | −1.66 % | MEASURED 0293 |
| sk2 L2 self-prefetch of the next 8 stages before the wait | −2.76 % | MEASURED 0293 |
| sk2 L2 self-prefetch of the next 32 stages | −4.84 % | MEASURED 0293 |
| np2c again (A/A) | +0.09 % | MEASURED 0293 |

Per kernel (decode 1 / 16 sliding, incr µs, np2c → `BFP_PDL_N` 16 → self-prefetch 32):

| kernel | np2c | `BFP_PDL_N` 16 | self-prefetch 32 |
|---|---|---|---|
| qkv (first kernel) | 10.1 | 11.4 | 13.7 |
| `_boundary1` | 5.2 | 7.6 | 6.9 |
| pr | 16.0 | 14.4 | 18.3 |

- **qkv slows** because its x loads queue behind the extra weight traffic.
- **`_boundary1` slows** because its loads see a higher memory latency while the next kernel's weights stream.
- **pr gains 1.0–1.7 µs only with more smem stages.** L2 self-prefetch doubles the traffic and loses everywhere.

**Conclusion (MEASURED):** the HBM-idle windows under the latency-bound glue kernels cannot be filled without slowing
those kernels, because their critical path is memory latency and that rises with background traffic. The NewCUDA-2
"prefetch during a compute-bound kernel" setting does not exist at decode's small T. Glue time comes back only by
taking the glue kernels off the critical path (fusion; upper bounds §3: +2.7 / +2.8 / +3.4 %, all three +9.4 %).
Recommended order for the next window:
1. **Routing into the MoE prologue** (all shapes; the MoE already rebuilds its routing tables per CTA). It needs the
   per-token pre-expert norm. This touches the MoE kernel Kimi works on, so it needs coordination.
2. **boundary2 into the unpooler sk2 epilogue at T ≤ 32.** One grid reduction via the four-sum identity that vjeux's
   gluev2 already uses.

## 14. Fusion round status (2026-10-28 ~08:15 UTC, after the box cap)

### F2: boundary2 folded into the unpooler `sk2` epilogue (decision 1)

**Built offline:** `make_np2d.py` → `cand_vj_np2d.py` (md5 0126ba00, regenerates byte-exactly), np2c + F2.

What it does:
- The unpooler kernel runs with 128 CTAs at T ≤ 32: slice8 at T ≤ 8, the 64-row config at T 9–32. It launches
  cooperatively, together with PDL.
- After storing its BF16 rows, every CTA adds three per-token sums over its rows (Σfg², Σαβ·s1·fg, Σβ²fg²) and one
  over its 64-column share (Σ(α·s1)²). These go into a [T, 4] buffer. One grid barrier follows, then the CTA applies
  `_boundary2` to its 64 columns.
- The identity Σs2² = SA + 2·r1·SB + r1²·SC gives both norms after a single barrier (vjeux's gluev2 uses the same four
  sums).
- `_boundary1` of the same call zeroes the sums and the barrier counter, so nothing carries across calls.
- A prepare self-check compares fused against separate at T 1, 3, 8, 12, 16, 24, 32. Any mismatch or launch failure
  switches F2 off.

**Compile and expectations:**
- Local compile (nvcc 13.4, sm_90a): OK. The 6 FUSE2 instantiations use 64–124 registers with no spills.
- Expected (ESTIMATED): removal measured 3.6–5.2 µs at T ≤ 32 (0253). The fused epilogue adds ~1.5–2.5 µs (barrier +
  64 columns × T), so the net is ~2–3 µs per T ≤ 32 call, ≈ 1.2–1.8 % of score.
- T ≥ 128 is unchanged: the unpooler is cuBLASLt there.

**Next-window jobs** (`h200/next_window/queue.txt`, in order):
1. `opus-dec-np2d-check` (`lab/san_f2.py` correctness, then the gate);
2. `-spans` (nsys np2c vs np2d);
3. `-soak`;
4. `-ab` (6 + 6 blocks vs np2c);
5. `-san` (synccheck / memcheck / racecheck on sk2 incl. sk2b).

Also queued: `opus-dec-pdlx` (per-boundary PDL at T ≥ 128).

### Routing → MoE prologue (decision 2): design, to sit on Kimi's prologue work

Kimi's lane (`problems/moe_w4a16/constant/`) is rewriting the same MoE prologue: `cand_const_route1` builds the
small-M routing tables in one warp, and job 0285 splits the routing-table time. Our 0252 measured 1.8–2.8 µs for that
build at every decode shape. Design, so the fusion composes with their changes rather than replacing them:
1. **Inputs change, the table build stays Kimi's.** The MoE reads `logits` [T, 256] (fp32), `bias`, `local_start`
   and `pooled` [T, 4096] (bf16) instead of `lids` / `wts` / `xm`. A new first prologue step computes top-8 per token
   (sigmoid × 0.1767766952966369 + bias, normalized weights, local ids) into the same shared-memory arrays Kimi's
   route1 fills from `lids`. Their table build then runs unchanged.
2. **The pre-expert norm's per-token Σpooled²** comes from the producer, not from 132 CTAs re-reading 8 KB per token:
   - T ≤ 32: the fused pooler/router `sk2` epilogue adds per-token partials, as F2 does (one global atomic per token
     per CTA). No grid barrier is needed, since the MoE reads the sums after its PDL wait.
   - T ≥ 128 (pooler on cuBLAS / Triton split-K): the WGS gather computes it while copying each row, reading the 8 KB
     row twice (≈ 5 MB in total at T = 256).
3. **x scaling.**
   - WGS gather: scale the row while writing xA. The existing K6 global proxy fence still covers it.
   - tiny / tiny2 / mid: scale in `load_x_regs` with a per-token rstd held in shared memory. Only the CTA's own job
     tokens are needed, ~2–3 at T = 16.
4. **`ids` output** (kernel_fn returns it): written by CTA 0 from the same top-k.
5. **What it removes:** `_route_split` / `_route`, measured +2.80 % on removal (0253). The fused work adds ~1 µs
   (ESTIMATED).

Owner question for the orchestrator: pair with Kimi once 0285 shows the table-build time. Kimi's route1 would be the
base for step 1.

### Open problems: owners

| id | problem | measured size | owner / status |
|---|---|---|---|
| OP1 | MoE structural holes (routing-table prologue, WGS gather / ranges, A→B bubble, final combine, A-phase spread) | 7–30 µs per call; decode 9–25 µs above the standalone fit at T ≥ 32 | Kimi (MoE constant lane); the T ≥ 32 WGS extras flagged to Kimi |
| OP2 | attention at verify 16 / 32 full (KV 3.2–3.4 TB/s with 42–83 GFLOP) | lost 26–39 µs | attention lane (Sol) |
| OP3 | qkv `sk2` on 96 of 132 SMs at T ≤ 32 | ~2.5 µs × 8 shapes ≈ 1.5–2 % | this lane, analysis below; OPEN for Yannic. sk2 streams ~30 GB/s per SM, so time ∝ the busiest SM's rows × K. Now 24 rows × K on 96 SMs; the ideal is 17.45 on 132. sk2's own cluster K-split (CL) or 8- / 16-row blocks still leave the busiest SM at 1.15–1.4× the ideal, unless 4–5 small-ring CTAs fit per SM. A persistent stream-K (132 CTAs, contiguous (row-block, stage) ranges, FP32 partials of the split row blocks reduced in a fixup) reaches ~1.0× but is a rewrite of vjeux's sk2 producer and epilogue |
| OP4 | T = 256 GEMMs at the compute / memory ridge (pr 34 µs, un 26 µs vs ~20 / 17) | ~1.5 % | open: needs a GEMM at ~80 % of both ceilings |
| OP5 | small-T sliding attention latency (5.4–8.2 µs for 0.5 MB) | ~2 % | attention lane (Sol: t = 4.7 + MB / 3.2 µs) |
| OP6 | filling HBM-idle windows with prefetch | MEASURED negative (0284, 0293) | closed: latency-bound glue kernels slow under extra traffic; recover glue time by fusion |

### np2de: truly empty read-only fence on CUDA 13.0 (orchestrator 08:2x; dev/kb/infra.md UPDATE, prefill 0283: the
empty `asm volatile("" ::: "memory")` alone cost 5.2 %)

Site audit (source): every one of the 11 sites is followed by an unconditional compiler memory barrier.
- R1–R4: `CTA_SYNC()` = `bar.sync` asm with "memory", or `__syncthreads()`.
- R11: `bar.sync 2` asm with "memory".
- R5, R6, R7–R10: `__syncwarp()`, then lane 0's `mbarrier.arrive` asm with "memory".

So the empty clobber adds no ordering anywhere. `make_np2de.py` → `cand_vj_np2de.py` (md5 c6b4791b, byte-exact) =
np2d with `#define NP_READ_PROXY_FENCE() do { } while (0)` in the CUDA < 13.4 branch (3 sources); the 13.4 branch is
unchanged.

Next-window jobs:
- `opus-dec-np2de-sass`: fresh 13.0 builds of np2d and np2de. `lab/arrive_check.py` reports per-kernel SASS identity
  and, where SASS differs, the shared-memory load count of every segment between releases, so a load that moved past
  an arrive shows up.
- `opus-dec-np2de-ab`: 6 + 6 blocks vs np2d.

Both run after the np2d jobs.

### Box results, 2026-10-28 09:28–09:35 UTC

| job | what | result | label |
|---|---|---|---|
| 0314 | per-boundary PDL at T ≥ 128 (`lab/v_pdlx.py`: glue / + MoE / + split-K) vs np2c, nsys spans | **NOISE**: −0.10 / −0.04 / +0.09 % score; A/A repeat +0.10 %; T ≥ 128 per shape ±0.6 %. The full edges at verify 32 cost nothing measurable. Closed | MEASURED |
| 0315 | np2d (F2 v1): fused vs separate at 7 T, gate | **correct**: rel s2 ≤ 2.4e-5, out ≤ 5e-5; prepare "F2 on"; GATE ALL OK | MEASURED |
| 0316 | np2d (F2 v1) vs np2c, nsys spans | **−10.8 % score**: the fused unpooler kernel took 13.1 µs at T 1 (vs 5.4 + 5.0) and 96 µs at T 32 (vs 18.5 + 5.2) | MEASURED |

Cause of 0316: every epilogue element did a shared-memory float `atomicAdd` into the same per-token slot. 16–64 lanes
collided on one address, and that work grew with T. The gate weights were also recomputed per token and element (two
`expf` each).

**F2 v2** (`make_np2d.py` rewritten; np2d md5 6fd09bea, np2de bd4323d8, np2f 4ddaab89) changes three things:
- per-column constants (α, β, 1+g) are computed once per CTA into shared memory;
- all threads map onto (token, column) pairs, with warp-segmented shuffle reductions; at most 2-way shared atomics
  remain, plus one global atomic per token and sum;
- the apply phase uses no atomics.

Local sm_90a compile is OK: 12 FUSE2 instantiations, no spills. The old np2d / np2de / np2f jobs were cancelled.
**Job 0335**: correctness and gate of np2d and np2f, then spans np2c / np2d / np2f / np2c.

Realistic ceiling (ESTIMATED from 0236 / 0253): the fused epilogue still does `_boundary2`'s work. It wins at most
the boundary cost (removal minus work-skip, ~1 µs) plus whatever work it does more cheaply than the single-CTA-per-token
kernel, minus the grid barrier (~1 µs). The gain is expected mainly at T 1 / 8.

### F2 v2 and F1: MEASURED negative (job 0335, 10:14 UTC); np2d / np2f not frozen

| variant | correctness | T 1 | T 8 | T 16 | T 32 | T ≥ 128 | score vs np2c |
|---|---|---|---|---|---|---|---|
| np2d (F2 v2) | SAN F2 ALL OK, gate OK | ±0.3 µs | −1.8 µs | −6.2…−7.0 µs | −15.5 µs | ±1 µs | **−2.23 %** |
| np2f (F1 + F2 v2) | SAN F1 ALL OK, gate OK | −2.0…−2.4 µs | −5.6 µs | −12.7…−13.9 µs | −26 µs | ±1 µs | **−4.77 %** |
| np2c repeat (A/A) | | | | | | | −0.03 % |

Why a GEMM-epilogue fusion of these boundaries loses, from 0335 against 0236 / 0253:
- **The latency chain stays.** The boundary's work is a chain of dependent steps: load the row, a full-row reduction,
  a second full-row reduction, store. Fused, it becomes: read back the CTA's rows, a reduction across warps, a global
  atomic, a grid barrier, read the sums back, apply. That is as many dependent L2 round trips as the separate kernel.
- **It runs on fewer warps.** The fused tail runs on the GEMM's 4 consumer warps per SM, after the GEMM's own tail, so
  each dependent step is exposed and the cost grows with T (more elements per thread). The separate `_boundary`
  kernel has 16 warps per CTA.
- **The removable part is small.** The kernel boundary itself is worth ~0.7–1.1 % per glue kernel (removal minus
  work-skip, §3); the grid barrier alone costs about that.

Conclusion: removing a glue kernel only pays if its latency chain overlaps with something long-running, as weight
streaming does in the MoE. It does not pay when the chain is moved to the end of a GEMM. Hence:
- F1 / F2: **rejected**.
- Routing → MoE prologue stays the one promising fusion. MoE's phase A starts streaming weights as soon as the
  experts are known; the x normalization can sit in the gather or x-load path, behind the weight ring fill.
- The read-only-fence follow-up moved to np2c: `make_np2ce.py` → `cand_vj_np2ce.py` (md5 4c63515f). Jobs 0354
  (13.0 SASS arrive check) and 0355 (6 + 6 A/B vs np2c).

### np2ce (np2c + truly empty read-only fence on 13.0): 13.0 SASS identical (job 0354, 10:27 UTC)

Fresh builds of np2c and np2ce on the box's CUDA 13.0 (`lab/arrive_check.py`, `lab/sass_compare.py`): **125 / 125
kernel functions have identical SASS**. No load-count change across any release. Every vjeux / v18 / Triton kernel
is SASS-identical (the cubins differ only in path metadata). In decode, the empty `asm volatile("" ::: "memory")`
changes no machine code (unlike prefill's 0283). So np2ce = np2c and there is nothing to gain or freeze. The A/B arm in
0359 only records noise. The elect.sync MoE arm (0360) was dropped: Grok measured MoE hard5 REAL LOSS 1.0043. The sk2
arm stays in 0359 as the one batched elect A/B.

**np2ce result (MEASURED 0359):** NOISE 1.0011 [0.9999, 1.0023]; elect.sync on sk2 NOISE 0.9993. Glue num_warps sweep
(0361): within noise. np2c stays the base.

## 15. Prefetch piggyback (orchestrator lead 11:00 UTC; CLAIMED upper bound 10–15 µs at bs1): REAL LOSS (0374, 0375)

`lab/make_pp.py` → `lab/v_pp_{e,o,op}.py`. Extra prefetch-only CTAs ride in the SAME attention launch, up to one CTA
per SM in total. They take the highest block indices, issue `cp.async.bulk.prefetch.L2` (16 KB pieces, warp 0) and
return at kernel entry before any sync; every coop / unev decision uses the real grid.
- **Where it applies:** only at the 1-D sliding attention grids, decode 1 sliding (32 → 132 CTAs) and verify 1 sliding
  (33 → 132; cooperative). Every other attention grid is 2-D (decode 16 / 32 sliding: 256 CTAs) or already
  252–264 CTAs (full).
- **Arms:** e = extra CTAs with nothing to prefetch (control); o = the o projection's whole sk2 stream (12.6 MB);
  op = o + the first 16 MB of the fused pooler stream (stage-major, so the head is the first stages of every CTA).
- **Checks:** output check OK on every arm. The `[pp]` log confirms 100 / 99 extra CTAs at exactly those two shapes
  and 0 elsewhere.

Per kernel, decode 1 sliding (nsys incr µs, same session, MEASURED 0374):

| arm | attn | o | bnd1 | pr | span |
|---|---|---|---|---|---|
| np2c | 5.38 | 3.87 | 5.38 | 15.97 | 82.7 |
| e (empty extra CTAs) | 5.97 | 3.87 | 5.17 | 16.14 | 83.2 |
| o (o's 12.6 MB in L2) | 6.90 | **3.63** | 5.26 | 15.92 | 84.0 |
| op (o + 16 MB pooler head) | 7.58 | 3.86 | 4.90 | **15.49** | 83.5 |

Block A/B vs np2c (6 blocks, shared A/A ±0.26 %, MEASURED 0375):

| arm | geomean B/A [95% CI] | verdict | decode 1 sliding vs A/A | verify 1 sliding vs A/A |
|---|---|---|---|---|
| e | 1.0040 [1.0033, 1.0047] | REAL LOSS | +0.60 % (noise) | **+1.33 %** |
| o | 1.0047 [1.0040, 1.0053] | REAL LOSS | **+1.50 %** | **+1.08 %** |
| op | 1.0036 [1.0028, 1.0044] | REAL LOSS | **+1.01 %** | **+0.62 %** |

(Per shape vs A/A: `lab/pershape_aa.py`. verify 1 full also reads +0.7–0.9 % with 0 extra CTAs there. That is the
modified attention build itself, an entry branch on every instance; it does not change the conclusion.)

What it shows (MEASURED):
1. **L2-resident weights barely speed up the weight-streaming kernels at T ≤ 32.**
   - o with its entire 12.6 MB stream prefetched: 3.87 → 3.63 µs (−0.24).
   - pr with 16 of its 61 MB prefetched: −0.48 µs.
   - So sk2 at these sizes is bound by its per-SM pipeline (ring depth × latency, decode, epilogue) and its ramp, not
     by DRAM bandwidth. Even a perfect fill of every HBM-idle window would recover ~1–2 µs at bs1, not 10–15.
2. **The fill costs more than it returns.** At decode 1 sliding:
   - 100 empty extra CTAs alone add ~0.6 µs to attention: dispatch of 58–94 KB-smem CTAs onto SMs that the qkv kernel
     is still leaving.
   - The prefetch traffic adds another 0.9–1.6 µs: the latency-bound attention loads queue behind it, the same effect
     as `_boundary1` in 0293.
3. The two earlier negatives were a 1-CTA side branch (0284) and the next kernel's PDL window (0293). This is the
   multi-CTA same-launch version; it closes the "fill the HBM-idle windows" family for decode T ≤ 32.

**Consequence for a megakernel restructure** (Yannic's approval was conditional on this probe paying): the
condition is **not met**. Mechanism (a) of the Hazy / MPK megakernels (the next stage's weight loads during the
current stage) buys little here for the same reason as point 1. What a persistent layer could still remove is the
glue latency chains and the per-kernel ramps / tails. F1 / F2 (§14) showed that moving a glue chain into a GEMM tail
does not shorten it. A megakernel would have to run the boundaries' reductions on all SMs with a fast grid barrier
instead. That is a separate, unmeasured hypothesis.

## 16. PDLKV (GROKBOT 10-28b §4) and np2g (routing → MoE prologue): both REAL LOSS (0383, 0390, 0391; 2026-10-28 14:20 UTC)

**PDLKV** (`lab/make_pdlkv.py`).
- np2c built ATTN7 with `OKC_PDLKV` = 0. `v_pdlkv` builds it with 1: page indices, constants and the first K/V tiles
  go before `griddepcontrol.wait`; q and the new k / v are direct loads after it.
- `v_pdlkvq` adds the qkv sk2 kernel triggering `launch_dependents` at entry instead of after its main loop.
- Gates ALL OK (0391), output check OK, local nvcc 13.0.88 compile OK.

| arm | 6-block A/B vs np2c (A/A ±0.43 %) | per shape vs A/A | spans (0391) |
|---|---|---|---|
| v_pdlkv | **REAL LOSS 1.0083 [1.0078, 1.0089]** | decode 1 full +1.7 %, verify 1 full +2.6 %, sliding T ≤ 32 +0.9…+1.2 % | −0.72 % |
| v_pdlkvq | **REAL LOSS 1.0061 [1.0050, 1.0071]** | decode 1 full +1.5 %, verify 1 full +2.3 %, decode 1 / 16 / 32 sliding +0.6…+1.1 % | −0.26 % |

Per kernel (incr µs, 0391; qkv / attention):

| shape | np2c | v_pdlkv | v_pdlkvq |
|---|---|---|---|
| decode 1 sliding | 10.08 / 5.47 | 10.00 / 6.14 | 10.24 / **4.74** |
| decode 16 sliding | 10.16 / 8.35 | 10.30 / 9.66 | **11.49** / 7.15 |
| decode 32 sliding | 11.30 / 10.03 | 11.15 / 11.82 | **12.27** / 10.14 |
| decode 1 full | 9.97 / 10.77 | 10.02 / 12.16 | 10.02 / 12.08 |
| verify 1 full | 10.03 / 14.72 | 10.03 / 16.35 | 10.13 / 15.97 |

- The PDLKV prologue itself costs attention 0.7–1.8 µs at every T ≤ 32 shape: the direct q / new-k,v loads after the
  wait expose their latency, and the cp.async staging of the default order is gone.
- An early qkv trigger does hide attention's prologue (sliding −0.2…−1.2 µs), but the attention CTAs' pre-wait
  K/V traffic during qkv's main loop slows qkv by 0.2–1.3 µs.
- **REJECTED**; np2c keeps OKC_PDLKV = 0.

**np2g** (`make_np2g.py`, md5 882eb6d0).
- Gate ALL OK (0389). R2M self-check passed at every T ≤ 32 and local_start 0 / 96 (worst rel 2.4e-3, ids exact).
- Spans vs np2c (0390): **−1.38 % weighted**, every shape slower (decode 32 sliding −2.9 %, verify 1 −2.0 %).

| shape | `_route_split` np2c | pr np2c → np2g | MoE np2c → np2g | net µs |
|---|---|---|---|---|
| decode 1 sliding (tiny) | 3.66 | 16.14 → 16.69 | 30.38 → 34.03 | +0.5 |
| verify 1 sliding (tiny2, T 8) | 3.78 | 15.97 → 16.94 | 48.48 → 53.70 | +2.4 |
| decode 16 sliding (mid) | 4.35 | 16.05 → 16.74 | 70.40 → 76.38 | +2.3 |
| verify 16 sliding (WGS, R2M off) | – | – | 148.50 → 152.88 | +4.4 |
| verify 32 sliding (WGS, R2M off) | – | – | 190.83 → 193.41 | +2.6 |

1. **Routing on the MoE's critical path costs more than the separate kernel.** In the prologue, every CTA's weight
   stream (FAST1's pre-issue) now waits for the top-8 rounds, two dependent L2 round trips (logits, then the xss
   sums) and a CTA barrier. Before, FAST1 issued right after the wait while the other warps built the tables. MoE grows
   3.7–6.0 µs where `_route_split` took 3.7–4.4 µs.
2. **The pooler epilogue adds 0.55–0.97 µs** (gpre loads, x' scaling, per-token RED).
3. **The main WGS build is slower even where R2M is off** (T 128 / 256: +2.6…+4.4 µs). The per-element
   `fr_logits` branch at the SwiGLU sites and the routing step add +2.4k SASS instructions (+10 %), and that build
   also serves T 32.

**REJECTED as built** (no A/B spent: the spans are uniformly negative and the mechanism is clear). This is the same
lesson as F1 / F2 (§14): a glue chain moved onto the consumer's critical path costs as much as the separate kernel.
Only the launch boundary (~1 µs) is removable, and the fused work's own latency exceeds it. Possible fixes, all
unmeasured:
- a separate R2M-only main build for T 17–32, so T ≥ 128 is untouched;
- the xss loads issued together with the logits;
- FAST1 driven from a per-warp partial routing.

Even with all three, T ≤ 16 stays net-negative on these numbers (+0.5…+2.4 µs per shape before fixes 1–2 of ~1 µs).

## 17. OP3 (qkv sk2 on 96 of 132 SMs at T ≤ 32): CLOSED, the SM count is not the bottleneck (0395, 0414; 2026-10-28 17:25 UTC)

1. **Config sweep** (`lab/make_qk.py`, vjeux's sk2 template as is; local nvcc 13.0: 58–106 regs, no spills; 0395 nsys
   spans, outputs OK): CL 2 / 3 cluster K-split with a DSMEM reduction (192–288 CTAs, 2–3 per SM, 256-k or 512-k
   stages) and 8 consumer warps per CTA. **Every config is slower at every T ≤ 32 shape** (weighted −0.65…−2.21 %):

   | qkv incr µs | decode 1 | decode 16 | decode 32 | verify 1 |
   |---|---|---|---|---|
   | np2c (96 CTAs, 6–8-stage rings) | 9.82 | 10.10 | 11.46 | 10.06 |
   | 8 consumer warps per CTA | 10.11 | 10.56 | 13.15 | 10.29 |
   | CL 2, 256-k stages, 72 KB ring | 10.91 | 11.14 | 15.14 | 10.93 |
   | CL 2, 512-k stages | 10.75 | 11.63 | 18.74 | 10.51 |
   | CL 3, 288 CTAs | 11.49 | 12.24 | 20.37 | 11.58 |

2. **Stream-K timing proxy** (`lab/make_qksk.py`; wrong outputs by design, lab only). The SAME config and per-unit work
   on 132 CTAs, one per SM, each over a contiguous range of (row block, stage) units. No fixup, so it is a lower bound
   on what a real stream-K could reach. It is armed only after prepare(); the first run showed bf16_proj's own route
   check disabling sk2 for qkv when the wrong outputs were visible during prepare.

   | qkv incr µs (0414) | decode 1 sl | decode 1 full | decode 16 sl | decode 32 sl | verify 1 sl | verify 1 full |
   |---|---|---|---|---|---|---|
   | 96 CTAs (np2c) | 10.21 | 10.05 | 10.14 | 11.36 | 10.05 | 10.00 |
   | 132 CTAs (proxy) | 10.03 | 10.00 | 10.34 | 12.11 | 9.89 | 9.95 |

**Conclusion (MEASURED):** 37 % more SMs, each streaming 27 % fewer bytes, changes qkv by −0.2…+0.75 µs, before any
fixup cost. The qkv sk2 is not limited by its SM count, nor by consumer warps per SM (sweep, item 1).
- Its ~10 µs for 28.5 MB is about the measured single-kernel DRAM ceiling at that size (3.79 TB/s → 7.5 µs, 0245)
  plus ~2.5 µs of fixed cost: ramp, first-bytes latency as the first node after the cold-L2 flush, escape table and
  epilogue.
- A stream-K rewrite (fixups, per-segment escape tables) cannot beat the proxy, so OP3 is closed. No candidate, nothing
  to freeze. The remaining qkv gap is the per-kernel fixed cost, which only overlapping it with the previous layer's
  tail (outside this kernel's control in the judge's per-layer graph) could hide.

## 18. Glue kernels on many CTAs (orchestrator 18:00 UTC; base np2b, np2c is unsafe after fence stress 0393)

### 18.1 Dependency chains (source reading, np2b)

| kernel | grid (T ≤ 32) | before griddepcontrol.wait | after the wait (serial) | bytes per token row |
|---|---|---|---|---|
| `_boundary1` | T CTAs x 16 warps | gate alpha / beta (bf16 8192 → sigmoid, sqrt), input stream row (fp32 32 KB), pre-FFN norm (bf16 16 KB) | load o-proj row (bf16 16 KB) → **block sum Σa² (8192)** → s1 = α·stream + β·a·rsqrt → store s1 (fp32 32 KB) → **block sum Σs1²** → h = s1·rsqrt·(1+g) → store h (bf16 16 KB) | ~112 KB through ONE SM |
| `_route_split` | T CTAs x 8 warps | bias (256 fp32), pre-expert norm (bf16 8 KB), local_start | load logits (256 fp32) + pooled (bf16 8 KB) → sigmoid → **8 rounds x (block argmax over 256 + block masked sum)** = 16 dependent block reductions → weights / sum (another block sum) → **block sum Σpooled² (4096)** → x store (bf16 8 KB) | ~17 KB |
| `_boundary2` | T CTAs x 16 warps | gate alpha / beta, post-FFN and next norms (bf16 2 x 16 KB), s1 row (fp32 32 KB, from `_boundary1`, long complete) | load unpooler row (bf16, 1024 or 8192 columns) → f·(1+gpost) → **Σf²** → s2 = α·s1 + β·f·rsqrt → store s2 (fp32) → **Σs2²** → out (bf16) | ~128 KB through ONE SM |

MEASURED (§3 ablation): their work is 1.8–4.0 µs per call at T ≤ 32 (+2.0–2.2 % score each if it vanished). At
T 128 / 256 they already run T CTAs, move 25–33 MB and are bandwidth-bound, so more CTAs cannot help there.

### 18.2 Build (lab/make_glue.py → lab/v_glue.py, md5 ad4307ff; NP_GLUE = b1,rt,b2 picks the kernels)
- `np_b1` / `np_b2`: grid (8, T), a cluster of 8 CTAs per token, 128 threads x 8 columns.
  - Each of the two row sums is a warp / CTA sum plus a DSMEM all-gather of the 8 CTA partials and one cluster
    barrier; every rank adds the 8 partials in rank order.
  - The first barrier's arrive is at kernel entry and its wait sits just before the first remote store.
  - Weights and the stream / s1 rows load before the PDL wait; launch_dependents at entry (as the Triton kernels).
- `np_route`: one CTA per token, 4 warps. Warp 0 does the top-8 (redux-based, np2g's unit-tested code) while all
  4 warps form the 4096-wide norm.
- Local unit test (`lab/glue_unit.py`, sm_120, MEASURED correctness): vs np2b's Triton kernels at T 1–32,
  local_start 0 / 96, 3 repetitions each.
  - s1 / s2 rel 4–5e-8; h / out bf16 ≤ 1.5e-5.
  - Routing ids and local ids exact, weights ≤ 3e-8, x bit-exact.
  - Deterministic.
- Judge nvcc 13.0: the glue extension compiles with 56 / 62 / 106 registers and no spills. preflight vs np2b:
  PASS, all 94 kernels in its build sets SASS-identical (the glue kernels have no async-proxy release: war 0).

### 18.3 Result (job 0431, nsys spans, same session, outputs OK on every arm): all three are SLOWER, REJECTED

| incr µs, np2b → glue | decode 1 sl | decode 1 full | decode 16 sl | decode 16 full | decode 32 sl | decode 32 full | verify 1 sl | verify 1 full |
|---|---|---|---|---|---|---|---|---|
| `_boundary1` → 8-CTA cluster | 5.15 → 5.30 | 5.02 → 5.17 | 4.96 → 5.06 | 5.12 → 5.10 | 4.77 → 5.50 | 4.82 → 5.44 | 4.86 → 4.93 | 4.93 → 4.99 |
| `_route_split` → warp top-8 | 3.65 → 4.13 | 3.65 → 4.19 | 4.38 → 5.23 | 4.45 → 4.96 | 4.02 → 5.49 | 4.03 → 5.44 | 3.81 → 4.46 | 3.81 → 4.80 |
| `_boundary2` → 8-CTA cluster | 4.78 → 5.26 | 4.77 → 5.20 | 4.99 → 5.55 | 4.83 → 5.44 | 4.61 → 5.46 | 4.61 → 5.49 | 4.94 → 5.07 | 4.91 → 5.01 |

Spans, score-weighted vs np2b: b1 −0.34 %, route −0.28 %, b2 −0.07 %, all three −0.98 %. T 128 / 256 are unchanged
(Triton fallback).

What it shows (MEASURED; interpretation ESTIMATED):
- **The glue kernels are not limited by one SM's load bandwidth.** Spreading each 8192-wide row over 8 CTAs (14 KB
  instead of ~112 KB per SM) gives nothing back, and each cluster all-gather barrier adds latency.
- **The top-k is not the routing kernel's bottleneck either.** A single-warp redux top-8 is slower than Triton's 8-warp
  version, which runs the 16 block reductions with all warps busy.
- **What remains is a fixed latency chain**, the same for 1 or 8 CTAs and for T = 1 or T = 32: the PDL wait on the
  producer's completion, one L2 round trip for the producer's row, two on-chip reductions, and the store drain before
  the grid completes.
- With the §3 ablation (work-skip 1.8–4 µs), this leaves only removing the kernels, and fusion so far moved the chain
  rather than removing it (F1 / F2 / np2g). The glue-on-many-CTAs family is closed.
