# moe_w4a16 round 5 (track agent, 2026-10-24 13:42-15:20 UTC)

Files: `h200/candidates/moe_w4a16/round5/` (pins; sources in `problems/moe_w4a16/`, r14 = `moe_cuda_src_r14.py`,
`driver_r14.py`, `freeze_r14.py`, `r14/`). Track NOTES: `problems/moe_w4a16/NOTES.md` section "Round 10".

## Result
- **Submit candidate `problems/moe_w4a16/cand_r14_fm.py`** (pin `10_r14_fm.py`, byte-identical, sha256 fcd6ff0d...):
  exact-file check 3c73ea2804d64be1 = **1.694x [1.669, 1.720]**, 5/5, fused path ok. Table M timed in 4 runs:
  1.699 / 1.694 / 1.698 / 1.694 vs board F3 1.677 (+1.1%; bs32 1.311 -> 1.345, bs1 2.19 -> 2.23, bs8 +1-2%).
- What changed vs F3 (both are SASS-level fixes):
  1. **PW**: ptxas (sm_90) sank every K2's prologue `ld.global.nc` weight loads below `griddepcontrol.wait` (PTX had them
     above), so K2 never prefetched W2 during K1's tail. Prologue loads as weak `ld.global.L1::no_allocate` + memory
     clobber stay above ACQBULK (audited). Small win at every bucket (-0.1..-1.8 us).
  2. **U2** on the two d2 register-ring kernels (bs16 K1, bs32 K2): loop unrolled 2x per stage + unconditional ring
     issue (past the last super-step it re-reads a.wq) -> no ring-register MOVs (were 1.4-2.3 per HMMA). On d1 kernels U2
     lost (code size / spills), so it is not used there.
- `20_r14_fm2.py` (M + bs16 K2 d2 + bs32 K2 RB=2): local gate PASS, judge timed 1.696 in a lab = no better than M.

## Measured on the judge (in-prepare A/B, see NOTES for numbers) -- dead ends
- `.L2::256B` prefetch-size hint on weight loads (LH): +0.1..+0.9 us everywhere.
- Pre-wait L2 bulk prefetch of K2's first task (PL2): worse everywhere (+0.5..+6.7 us).
- Row-block-interleaved weight layout IL / IL2 (8-16 KB contiguous per CTA super-step, codes+scales in one block): neutral.
- cp.async weight rings with real depth (CPA s2/s4, and CX = CPA + shared x ring in one commit group): lose 8-42 us.

## Diagnosis (PROBES, K alone, us: full / loads-only / compute-only)
bs16 K1 76.6 / 77.4 / 68.6; bs16 K2 45.1 / 47.4 / 41.7; bs32 K1 103.6 / 99.4 / 92.3; bs32 K2 60.8 / 58.0 / 54.2;
bs256 K1 223 / 157.5 / 206.4; bs256 K2 121 / 86.5 / 111. Loads-only CPA s4 86.7, CX s4 83.0 (bs16 K1).
- **bs <= 32: memory-side bound at ~3 TB/s** -- the loads alone (no dequant/MMA) take as long as the full kernel; page
  locality (IL) and real prefetch depth through cp.async do not raise it. Remaining hypothesis: per-SM outstanding-miss
  capacity of the LSU/L1 path (LDG and LDGSTS both use it) at our ~1.5-2 us loaded latency.
- **bs256: compute-bound** (compute-only ~= full, loads 30% faster) -> fewer instructions per (weight x token):
  wider adaptive tiles (NT8=4, 127 regs, 61 KB SASS; compiled in `/tmp` only, not judged) or a cheaper dequant.
- SASS scoreboard note: register-ring weight prefetches of all stages and some x loads share SB5, so DSS=2 has ~1 stage
  of effective depth (explains d1 ~= d2); but since cp.async depth did not help either, this is not the cap.

## Rental to-dos (in priority order)
1. **TMA test (decisive)**: `lab/r14f_bk_lab.py` (BK = per-warp `cp.async.bulk` weight ring with mbarriers, xs x ring;
   locally correct, racecheck/memcheck clean). Run it as a check-like prepare (TUNE=True prints the A/B): loads-only
   probe BK vs register at bs16/32/256 -- if BK loads-only drops well below 77 us at bs16 K1, the LSU/L1 cap is real and
   a TMA engine is the next big lever; then FULL A/B at all buckets. Run `r14/ab_localtest.py r14/cand_r14f_lab.py`
   from `problems/moe_w4a16/` on the H200 first (BK RB=2 entries at bs128/256 need > 99 KB smem, untested locally).
2. ncu on cand_r14_fm.py bs16 K1/K2 and bs256 K1: lsu/l1 pending requests, dram throughput, stall reasons (long
   scoreboard vs LG throttle vs MIO) -- confirms or refutes the outstanding-miss hypothesis directly.
3. bs256/128: adaptive NT8=4 xs tiles `(8,2,1,4,2049,1,2)` K1 / `(8,2,1,4,2561+16384,1,2)` K2 (compute-bound regime).
4. Paired duel cand_r14_fm.py vs cand_r11_f3.py (board) on scored + nearby shapes (bs 2..2048).
