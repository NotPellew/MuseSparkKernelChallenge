# Decode projection kernels on stack8d: ncu (0647) + nsys (0646) analysis, 2026-10-29 19:21Z (desk, no box)

Candidate: cand_stack8d.py 1c738817 (stamp.txt in both result dirs).
- Data: h200/results/s8d_ncu/{table_met,table_metcold}.txt, sec.sass.csv; h200/results/s8d_nsys/summary_desk.txt (nsys_sum.py a50e4e62).
- Kernels: qkv / o / pr (fused pooler+router, sk2f) / un (unpooler), sliding layers, T = 1 / 8 / 16.
- Labels: MEASURED, DERIVED (arithmetic on measured values), ESTIMATE.

## 0. Clock during the ncu job: UNRESOLVED (orchestrator correction, 2026-10-29 ~19:40Z)
- MEASURED: `gpc__cycles_elapsed.max / gpu__time_duration` = **1.75-1.80 GHz** for all 36 profiled launches. That is not 1.98 GHz, and the cause is unexplained.
- An earlier version of this section concluded "the lock did not take". That is withdrawn. Counter-evidence (MEASURED, 10-27 rental, h200/results/rental_mirror/20261027_083818/):
  - setup_host.log shows the lock applied ("GPU clocks set to (gpuClkMin 1980, gpuClkMax 1980)");
  - the same rental's env_container.json read 1830 MHz at idle (P0, reasons 0x1 GpuIdle).
  - So an idle 1830 read (stamp.txt) is consistent with a WORKING lock.
- Candidate explanations, all CLAIMED and unverified:
  - ncu's replay gaps leave the GPU at its idle clock;
  - the gpc__cycles_elapsed and gpu__time_duration windows don't match on short kernels.
- What stands:
  - A/B ratios (0645, 0650) are unaffected in kind, since both arms ran under the same conditions.
  - The judge's numbers (okc check 2.1373) are unaffected.
  - The stall mix and the ratios below don't depend on the absolute clock.
- No absolute-µs conclusion here rests on a "+10 % at 1.98 GHz" assumption. The SM-active µs values use ncu's own cycles / elapsed ratio (see §1), and the nsys durations are taken as measured.
- From now on, probes read the clock UNDER load: nvidia-smi sampled during a warm loop, plus a cycle-counted spin (stamp/stamp_drv.py). h200/clock_gate.sh now gates `remote_dev.sh up`.

## 1. ncu vs nsys cross-check (MEASURED / DERIVED)
- The raw xcheck flags 5/12 rows (met) and 6/12 (metcold), all on the short kernels: qkv x3, un T1/T8, plus o T16 in metcold.
- Cause: ncu's `gpu__time_duration` = SM-active window + a **fixed 1.92-2.10 us** in EVERY one of the 12 kernels.
  - SM-active window = `sm__cycles_active.max` / clock; the extra is launch + drain inside ncu's measurement.
  - Clock-free form: the extra = gpu__time_duration x (1 - sm__cycles_active.max / gpc__cycles_elapsed.max), i.e. the share of ncu's elapsed cycles in which even the busiest SM was idle. It does not need the absolute clock.
  - A fixed ~2 us is > 15 % of a 4-10 us kernel and < 15 % of a 20 us one. That fully explains the flagged set.
- With that offset removed, ncu's SM-active time matches the nsys graph duration within 15 % on all 12 rows.
  - Examples: qkv 9.37 vs 9.76, pr 18.09 vs 18.78, un 4.19 vs 4.74, o 6.79 vs 7.86 raw (5.22 exposed).
- The stall mix is per issued instruction / per active cycle, so the fixed overhead does not touch it.
- **Verdict:** the stall and throughput numbers are usable for all four kernels; only ncu's durations need the -2 us correction.
- `--cache-control none` vs `all`:
  - DRAM bytes are identical (e.g. qkv 27.07 / 27.07 MB, pr 56.21 / 56.34 MB). The feared warm-L2 replay passes did not happen.
  - `all` raises long_scoreboard / imc_miss slightly on o / un (cold constants and x).

## 2. Where the time over the floor goes (T <= 16)
Floors: single-kernel DRAM curve from NEXT_LEVERS / kernel_map. "exp" = nsys exposed time, end - max(start, latest earlier end).
"act tail" = (max SM cycles - mean over the SMs that ran a CTA) / clock, from ncu: how much later the busiest SM finishes than the average busy SM.

| T | kernel | grid | nsys raw / exp us | floor | exp - floor | ncu SM-active us | act tail us | DRAM % pk | issue % | occ % | top stalls (cycles per issue) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | qkv | 96 | 9.76 / 9.76 | 7.5 | +2.26 | 9.37 | 0.82 | 52 | 40 | 13 | wait 1.40, long_sb 0.98, barrier 0.42 |
| 1 | o | 256 | 7.86 / 5.22 | 3.0 | +2.22 | 6.79 | 0.76 | 30 | 37 | 18 | long_sb 2.59, barrier 1.61, wait 1.61, imc 0.72 |
| 1 | pr | 128 | 18.78 / 17.30 | 12.2 | +5.10 | 18.09 | **1.97** | 61 | 33 | 23 | long_sb 3.78, barrier 1.94, wait 1.55 |
| 1 | un | 128 | 4.74 / 3.78 | 1.3 | +2.48 | 4.19 | 0.35 | 22 | 32 | 15 | barrier 2.28, wait 1.58, long_sb 1.32, imc 0.85 |
| 8 | qkv | 96 | 9.92 / 9.92 | 7.5 | +2.42 | 9.46 | 0.78 | 51 | 40 | 13 | wait 1.40, long_sb 0.98 |
| 8 | o | 256 | 9.07 / 5.34 | 3.0 | +2.34 | 6.85 | 0.61 | 31 | 35 | 18 | long_sb 2.71, wait 1.63, barrier 1.53 |
| 8 | pr | 128 | 20.99 / 19.33 | 12.2 | +7.13 | 19.96 | **4.00** | 56 | 34 | 24 | long_sb 3.86, barrier 1.61, wait 1.61 |
| 8 | un | 128 | 4.86 / 3.74 | 1.3 | +2.44 | 4.36 | 0.25 | 21 | 30 | 15 | barrier 2.27, long_sb 2.13, wait 1.57 |
| 16 | qkv | 96 | 10.24 / 10.24 | 7.5 | +2.74 | 9.84 | 0.95 | 50 | 37 | 13 | wait 1.46, long_sb 1.29 |
| 16 | o | 256 | 6.62 / 4.03 | 3.0 | +1.03 | 5.69 | 0.61 | 35 | 35 | 22 | long_sb 3.51, barrier 1.71 |
| 16 | pr | 128 | 21.68 / 19.01 | 12.2 | +6.81 | 20.35 | **3.73** | 55 | 28 | 23 | long_sb 3.49, barrier 3.13 |
| 16 | un | 256 | 15.12 / 13.65 | 10.5 | +3.15 | 14.06 | 1.14 | 65 | 38 | 25 | long_sb 4.76, wait 1.59 |

Per kernel:
- **qkv (+2.3-2.7 us). Nothing new; it confirms the closed rows.**
  - The busy-SM tail is only 0.8-1.0 us. The 36 idle SMs are the grid (96 CTAs), and D-RF-QKSK showed 132 CTAs give no gain.
  - Stall load is light: 4.4 cycles per issue, issue 40 %, top stall `wait` (fixed-latency dependency = the 12-bit dequant chain).
  - In-kernel time (SM-active 9.4 us; nsys 9.76 us) sits next to R1's pure-stream 96-CTA proxy (END0 8.35 us).
  - So the ~2.3 us is the fixed cost D-RF-QKSW / QKSK / RSWG describe. D-QKV-READY-R1 closed stream-K / split-K.
- **o (+2.2-2.3 us at T <= 8, +1.0 at T16): latency-bound small stream** (12 MB, DRAM 30 %, occupancy 18 %).
  - long_scoreboard + barrier + imc_miss (constant-cache misses on the params).
  - The O1 epilogue costs ~1.2 us exposed at T <= 8 over the T16 o (DERIVED, 5.22-5.34 vs 4.03). It replaces `_boundary1` (~5 us), so that is accepted.
  - Lever 6 (stream-only O1 work before the wait) was part of stack8e: NOISE (0650).
- **pr (+5.1 us at T1, +7.1 at T8, +6.8 at T16): the only kernel with a large, T-dependent tail.**
  - The mean SM's active cycles are flat over T (28.2k / 27.8k / 28.7k), and DRAM bytes are flat (56.2-56.7 MB).
  - The busiest SM's cycles grow (32.6k -> 35.8k -> 36.3k). So the extra time at T8 / T16 sits on a few CTAs, not in the shared stream.
    - Busy-SM tail: 1.97 -> 4.00 / 3.73 us (DERIVED from ncu).
    - nsys exposed: 17.30 -> 19.33 / 19.01 = **+2.03 / +1.71 us** vs T1. That matches the tail growth (+2.03 / +1.76).
  - The streaming instance is the same 16-row sk2f at every T <= 16. The only work that grows with T and sits on few CTAs is the per-token routing / top-8, plus at T <= 8 the rw8 router epilogue and O1 combine.
    - The routing runs on the 4 routing warps of the one CTA that finalizes the last router tile.
    - KB D-RF-NP2RR / NP2RR2B already showed it scales with tokens per routing warp: 2 warps x 8 tokens gave pr +9 us.
  - Which CTA actually ends last is NOT measured (ncu has no per-CTA view). Lever 1's first step stamps it.
  - SASS stall sampling (sec.sass.csv, pr): ~17 % of samples sit in two `@!P0 BRA` mbarrier try-wait loops (long_sb = weights not yet landed) and ~6-9 % at the end-of-kernel CTA barrier. That is a memory-latency-bound stream with an end barrier; the code view itself shows no hot compute spot.
- **un, T <= 8 (+2.4-2.5 us): ramp / latency-bound** (6 MB, DRAM 21 %, top stall `barrier`, tail 0.25-0.35 us).
  - All CTAs land in one wave. The question is whether the end is set by the post-wait chain or by the landing time: KernelLab 29zd models (i) / (ii).
  - ncu cannot answer it (kernel replay, no PDL); only the L1 stamps can.
- **un, T16 (+3.2 us):** 48 MB at DRAM 65 %, tail 1.1 us. Small, generic.

## 3. Levers (1-3), with estimates and do-not-retry checks
Score per us: T1 pair 0.217, T8 (verify 1) pair 0.164, T16 (decode 16) pair 0.108 %/us (NEXT_LEVERS).

**L-A: spread the pr routing over CTAs at T 2..16 (lever 5, revised). ESTIMATE realistic +0.28 %, best +0.52 %.**
- Mechanism: CTAs c < T each route one token, instead of 4 routing warps of one CTA routing T tokens. Their idle routing warps poll the second-level router-tile counter (epoch-based, never reset; acquire then CTA barrier).
- Sync: no new consumer wait. The MoE's `griddepcontrol.wait` already waits for the whole pr grid. All 128 CTAs are co-resident: 1 per SM, 128 <= 132.
- Target: the T-dependent part of the tail, +2.03 us (T8) / +1.71 us (T16) MEASURED.
  - Best (all of it): 2.03 x 0.164 + 1.71 x 0.108 = +0.52 %.
  - Realistic (~55 % after polling, the counter's return latency and the per-token rw8 / O1 work that does not move): +0.28 %.
- This replaces the 18:20Z SKIP (+0.11 %). That estimate was d16-only and assumed the router-first cost was the bigger part. The new data shows the T8 tail is the larger and better-weighted target.
- Do-not-retry checks:
  - D-RF-NP2RR v1 (top-8 on the tail by ONE CTA, 1 warp per token per round): this lever removes exactly that concentration.
  - NP2RR2B "8 warps spill": spreading over CTAs instead of more warps per CTA avoids the register cap.
  - Full rw at T 9..16 (+2.5 us pr, 0587): don't move the router epilogue at T16. L-A moves only the top-8, not the epilogue.
  - D-RF-NP2G (routing in the MoE prologue): a different place, not touched. D-RT (router in the pooler lsk epilogue): unrelated.
  - D-MEGA / R2 (in-kernel flag handoff slower than PDL): L-A adds no cross-kernel handoff. The poll is intra-kernel and replaces the existing last-arriver.
- **First step (cheap, before any build): per-CTA end stamps of pr at T 1 / 8 / 16.**
  - The existing hook needs only a define: SK2_DIAG=1 with dg & 32 gives per-CTA smid / start / end at dbg[8192 + 3 cta].
  - Add one flag for "this CTA ran the routing"; lab copy only.
  - GO if at T8 and T16 the last-ending CTA is the routing CTA (or the rw8 tile finalizers) AND its end minus the median CTA end >= 1.5 us.
  - Prep ~1 h, box ~5 min.

**L-B: K8 (un, T <= 8) landing / post-wait stamps = KernelLab L1 (29zd). ESTIMATE +0.08..+0.26 %.**
- The un data agrees with 29zd's picture: latency-bound ramp, one landing wave, top stall `barrier`.
- Next steps by model (29zd rules): (i) K8-only BFP_PDL_N=4; (ii) arrive-and-exit for K7's non-final CTAs.
- Do-not-retry: D-RF-PF2 (BFP_PDL_N 4 GLOBALLY lost; qkv / _boundary1 slowed). The K8-only form is untested.
- Prep 2-3 h (L1 skip note, HANDOFF 18:34Z). It can share the stamp lab copy with L-A: the same SK2_DIAG define plus the moe OKC_DEBUG slots.

**No third lever from this data.**
- qkv is closed (QKSW / QKSK / R1 / RSWG, confirmed here).
- o's excess is the O1 epilogue + latency; lever 6 was NOISE.
- un16 is 3 us at DRAM 65 %, i.e. generic stream efficiency, with no specific stall to remove.

## 4. L2 GRAY: what it means for the prologue fold (T128 / T256)
- MEASURED (10 replays): visible gaps 1.22 / 1.22 us = A (_route end -> moe_fused start) +0.43 / +0.45 and B (moe_fused end -> cuBLAS unpooler start) +0.78 / +0.77.
- A prologue fold (top-8 + rho into the MoE prologue) can only remove A plus `_route`'s own time (5.15 / 6.38 us exposed).
  - B is the cuBLAS unpooler's launch gap, which no prologue fold touches. D-RF-PDLX: PDL on edges above T 32 was NOISE.
- The fold was built once: D-RF-NP2G, −1.38 % weighted, every shape slower.
  - The MoE grew +3.7…+6.0 us at small T. The WGS build grew +2.6…+4.4 us at T 128 / 256: the routing delays FAST1's weight issue.
- Net at T128 / T256 with NP2G's growth: (5.15..6.38 + 0.44) − (2.6..4.4) = +1.2..+4.2 us best case, realistically ~0-1 us.
  - Score: v16 pair 0.063, v32 pair 0.048 %/us, so ≈ **+0.0..+0.05 % realistic, +0.2 % best**.
- **Recommendation: CLOSE the prologue fold.**
  - The fold-addressable gap (A) is < 1 us at both shapes, which is KernelLab's own CLOSE criterion applied to the part a fold can touch.
  - The NP2G build is the do-not-retry precedent.
  - Revisit only with a fold that does not delay the MoE's first weight issue (e.g. top-8 on spare warps while FAST1 streams). That would be a new mechanism, not a retry.

## Files
- ANALYSIS.md (this file).
- nsys_sum.py a50e4e62: now also strips `<unnamed>::` / `(anonymous namespace)::`; attention kernels had empty names in the box summary.
- MD5SUMS updated. h200/results/s8d_nsys/summary_desk.txt was regenerated on the PC.
