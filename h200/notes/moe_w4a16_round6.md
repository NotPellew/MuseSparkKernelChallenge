# moe_w4a16 round 6 (track agent, 2026-10-24 16:25-~18:00 UTC)

Files: `h200/candidates/moe_w4a16/round6/` (pins; sources in `problems/moe_w4a16/`: r15 = `moe_cuda_src_r15.py`
made by `r15/make_src_r15.py` from r14, driver `driver_r14.py`, freeze `r15/freeze_r15.py`, labs `r15/`).
Track NOTES: `problems/moe_w4a16/NOTES.md` section "Round 11 (= orchestrator round 6)".

## Result
- **Submit candidate `problems/moe_w4a16/cand_r15_f1.py`** (pin `10_r15_f1.py`, sha256 e673cf1f...): table R1 =
  cand_r14_fm's table M with 2-row-block-per-warp (RB2) kernels at bs1/8/16/32 (bs128+ unchanged).
  Judge-timed with SASS-identical kernels in two labs: **1.754x** (C4 03c7029594ad4d3b) and **1.736x** (C5
  bacfd5e7d1dc4d0b) vs table M's 7 samples 1.694-1.709 -> **+2.8%** (bs16 1.55 -> 1.66-1.68, bs32 1.35 -> 1.38-1.40,
  bs8 1.65 -> 1.70-1.72, bs1 2.23 -> 2.26-2.28). Exact-file check C6 6d87ac45ffac4ea3 = **1.746x [1.720, 1.772]**, 5/5 (bs1 2.231 | bs16 1.655 | bs32 1.392 | bs8 1.732 | bs128 1.787 | bs256 1.779).
- Local gate PASS (eager x2, graph x2, dup experts, 40 judge-like replays bs 1..1100 incl. 128-skewed, racecheck 0
  hazards, sm_90 PDL audit clean); nearby sizes 1..300 locally within 0.98-1.01 of cand_r14_fm.

## Measured on the judge (in-prepare probes / A/B)
- **TMA does not lift the memory side.** BK (per-warp cp.async.bulk ring, C1) and PT (CTA-wide ring, producer warp,
  18 KB bulk copies from the IL2 layout, full/empty mbarriers, C2) lose at every bucket (bs16 K1 +8..+43 us, K2 +7..+30;
  bs32 +6..+68; bs256 +31..+88). PT weights-only probe is slower than the register ring (bs16 K1 74.5 vs 66.0 us).
  -> the "per-SM LSU miss cap" hypothesis of round 5 is refuted.
- **Probes (K alone: full / weights + x / weights only):** bs16 K1 76.6 / 77.5 / 66.0, K2 45.0 / 48.0 / 39.1; bs32 K1
  103.2 / 98.9 / 85.4, K2 61.0 / 58.3 / 47.5. The weight stream alone runs at ~3.5-3.75 TB/s; **the x path cost 9-14 us
  (15-20%)**. Blocked task order (x tile re-read from L1, BO) does not reduce it (and costs DRAM locality) -> the cost is
  x-load instructions / per-super-step sync per weight byte, not L2 traffic.
- **RB2 fix:** each warp serves 2 row blocks per x chunk -> loads-only falls to ~weights-only (bs16 K1 77.2 -> 67.1,
  K2 48.0 -> 39.4; bs32 K1 99.2 -> 85.9, K2 57.8 -> 50.0). The full kernels are now compute-side bound (bs16 K1 full
  74.5 vs compute-only 67.0 vs weights-only ~66).
- Losers (in prepare): 16-warp CTAs (+2..+21 us), KS8 x RB2 at bs16/32, RB4 at 1 CTA/SM, RB2 d2 U2 at 1 CTA/SM,
  KS4 x RB2 x NT2 at bs128, fixed 32-token tiles at bs128/256.
- **Next-round candidate:** bs256 RB2 x adaptive 32-token tiles at 1 CTA/SM for both kernels (`a4both`): FULL -4.8 us
  (median -9.6), K1 alone -11.0, K2 alone -4.5 (C5). Frozen as `problems/moe_w4a16/r15/cand_r15_f2.py` (R1 + that
  bs256 entry; not judged; its bs256 kernels need > 99 KB smem at bs >= 64, so large-bs correctness is H200-only:
  run `r15/ab_forcebs.py r15/cand_r15e_lab.py 256 a4both 64,128,200,257,300,362` on the H200 first).

## Rental to-dos
1. Exact-file duel cand_r15_f1.py vs cand_r14_fm.py (board) on scored + nearby shapes.
2. Correctness + timing of `r15/cand_r15_f2.py` at bs 182..362 (bucket 256 range), then a judge check.
3. ncu on cand_r15_f1.py bs16/bs32 K1: issue stalls of the compute side (MMA accumulator chains, dequant ALU, x LDS)
   now that the x path no longer dominates; the remaining gap to the ~66 us weights-only floor at bs16 K1 is ~8.5 us.
