# attention_decode round 8 (2026-10-24, 19:25-23:30 UTC): WGMMA full verify (WV8) vs FA3 h128

Files
- `30_r8_frozen_a.py` = `problems/attention_decode/cand_r8_frozen_a.py` (md5 f465fa96): board `cand_r4_frozen_d.py`
  byte-identical + a separate wv8 build (variant 25089 only) + one table entry: full v1 (B1, L8, page 1) -> wv8 s132
  /d+fp8+coal+xwg. Every other shape keeps the board route. **Check R8-5 = 4f2b53078a224cf9: 1.8586x [1.831, 1.897],
  16/16, content_hash MATCH; full v1 20.99 us (board 22.00/22.17), all other shapes = board within noise.** Submit
  candidate (orchestrator decides).
- `_r8_rob_lab.py` = frozen_a + robustness seed sweep (full v16/v32: h128 ns sweep + WV8 over 8 seeds); check
  b04798743e354161 (R8-6). Motivation: board h128 ns8 measured 455 us on one synthetic B32 seed in R8-2.
- `wv8.cu` = the board WV kernel with variant bits as template parameters (1 DEFER, 2 FUSE, 4 LAZY, 8 INTV, 16-128
  diagnostics, 256 PROF, 512 FP8PV, 1024 +1 stage, 2048/4096 poly-exp 25/50%, 8192 COAL, 16384 XWG).
- `_r8_lab4_xwg.py` = the last lab check file (board + import-time lab); `mk_r8lab.py` / `mk_r8freeze.py` generators
  (copies of dev/r8ad/).

Judge-H200 lab results (us incl. ~4.7 us graph; 4 lab checks 08cc367c, 7f83279f, 85d88615, 89a0f4a1)
- full v16 (B16 s33): board h128 164-165 | WV /d 179-180 | best fp8/xwg 171.8-174.0 (+5%).
- full v32 (B32 s16/s24): board h128 299-301 | WV /d 338-341 | best fp8/xwg 331.8, fp8/coal s24 326-335 (+9-11%).
- full v1 (B1 s132): board WV 25.6-25.8 | fp8 25.1 (3 seeds) | fp8/coal/xwg 24.67 -> frozen.
- sliding v1: board 13.6 | f/fp8 13.4 (inside build noise) -> not frozen.
- Diagnostics fB16: LOADONLY 122, NOEXP 168, NOVT 152, NOSOFT 144, NOVT/NOSOFT 128 (vs /d 180); PROF per WG-tile
  wait 171 | load issue 613 | QK+V^T+bar 838 | wgmma wait 51 | softmax 1162 (MUFU-bound phase) | PV issue 279 cycles.
- Losers: INTV (+3-4%), poly-exp (+3-6%), LAZY (~0), +1 stage (~0), FP8PV alone (~0: byte transpose costs as much as
  the f16 conversion and the loop grew ~40 instr at the 128-register cap).

Next (needs an H200 rental with ncu, or a multi-day rework): WV at v16/v32 needs an FA3-style structure: producer warp
with mbarrier stages (consumers never issue loads / wait on cp.async groups), Q in registers (RS QK), 1 CTA/SM with
128-key tiles and S double buffering so softmax(k) overlaps QK(k+1); per-WG ping-pong instead of the CTA barrier.

R8-6 (b04798743e354161, frozen_a + seed sweep): 1.8647x [1.837, 1.899], 16/16; full v1 21.23 us (2nd sample). Over 8 new
seeds each, h128 is flat and robust (fB32 ns8 295.7-300.2, every ns 294-302; fB16 ns16 158.7-164.4): the 455 us
sample of R8-2 does not reproduce. WV8 25089: fB32 s24 323-332 (+11%), fB16 s33 171-175 (+7%).
