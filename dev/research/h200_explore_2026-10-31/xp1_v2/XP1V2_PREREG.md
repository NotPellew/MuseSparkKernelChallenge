# XP1 v2 pre-registration: ALU headroom under a cold-L2 HBM weight stream, complete timing package

Written 2026-10-31 (UTC) before any v2 data. Sealed by the md5 of `MD5SUMS` (root supplies it as `--seal`; the launcher refuses a mismatch and re-checks every entry after the attempt).
**DIAGNOSTIC** (Yannic's exploratory objective): not candidate qualification, no serving or board claim, no ALLOWED_BASES change. XP1 v1 (`../xp1_alu_headroom/`), `common/`, `xp1_warm_v2/`,
XP3 and the review reports stay byte-identical (this manifest pins them); v2 only adds files here and imports the pinned v1 modules.

## What changed, and why (all MEASURED from existing receipts / CPU tests unless marked)
- **Root job 0766** (`h200/results/xp1_warm_v2_20261031_attempt1/`, MEASURED): the unchanged v1 build passed (9.4 s) and v1's warm passed every GPU gate - 90-arm SASS gate, GPU single-step emulation (32 steps), 540 captured arm x size numerics plus 5 ragged/adversarial patterns, 132 SMs - then the throwaway
  timer raised `TypeError: sum() received an invalid combination of arguments` at `torch.sum(self.flush, out=self.sink)` (`common/xp_common.py:98`). v2 uses `torch.sum(flush2d, dim=0, out=sink1024)` with a (65536,1024) fp32 buffer (CPU-checked call shape). No timing exists from that attempt.
- Review `xp1_review_sol.md` (md5 a3450a32...) findings, each with a CPU reproduction of the v1 behaviour and a rejecting v2 control (`test_xp1v2_cpu.py`, 16 tests):
  - **F1** whole-attempt termination: the reviewed warm-v2 containment (`Attempt`, subreaper `contain`) is reused with ONE shared 1800 s deadline (45 s cleanup reserve; step caps sum 1680 s); the logger lives inside a step wrapper so containment owns it.
  - **F2** profile mandatory: fixed 8 arms x 4 H1 sizes x 12 reps = 384 profiled replays covering ALL 16 H1 cells (control, twin, N9 MIX0, N9 MIX1, U4/U8). Missing/failed profile, export, report or trace contract = INVALID.
  - **F3** strict schema: exactly 90 fixed arms, 6 fixed sizes with fixed bytes, exactly 100 finite positive gross samples per arm per block, finite ratios/intervals, A/A on the UNROUNDED median, strict numerics (545 rows) / SASS (90 rows) / emulation receipts per process.
  - **F4** baseline: v1 subtracted a scalar-add graph. v2 measures a real null-node graph (the same reader kernel, n16 = 0, grid 1: launch + minimal CTA) 100x before, 10x after each size, 100x after, plus an informational node-less graph; keeps ALL gross samples; net = gross - median(before+after). Drift rule below.
  - **F5** clocks: root locks 1830/3201; the launcher requires the idle readback to equal it before starting; each timing block and the profile process have their own 100 ms log with epoch windows; coverage, liveness (no gap > 1 s), >= 10 busy samples, EVERY busy sample at exactly 1830/3201 and no slowdown bit.
    Limits: 100 ms sampling cannot certify a sub-second profile window, so the profile gate covers the whole profile process (numerics lead-in + profile) and its logger coverage of the profiled window.
  - **F6** strict trace contract (C1-C7 in `xp1v2_nsys_report.py`): real stream/context/device identity, kernels only, exact 384 groups, identical `reduce` flush signature, scheduled arm and launch dims per replay, positive finite durations. Per-op table with gaps before/after for EVERY op and a lane diagram per real stream id. Wait causes stay INFERRED.
  - **F7** identity: manifest seal before and after; `.so` md5 at build = at every process load = in `/proc/self/maps`; full SASS text saved from the loaded `.so` for every process and identical across processes.
  - **F8** A/A: normalized full instruction bodies (instruction text + 64-bit encodings, offsets/symbols dropped) of each twin equal its control, for U2/U4/U8 (the v1 histogram gate did not see an immediate change).
- Unchanged: the 90-arm kernel family, the sizes, the N ladder, the numerics/emulation/SASS gates (pinned v1 code), thresholds AA 1.5 %, HIDE 1.03. Nothing is recovered or tuned after data.

## Question, design
Same as v1 (`../xp1_alu_headroom/XP1_PREREG.md`): how many chained integer ops per streamed 32-bit word are hidden under an HBM stream of the decode plane sizes; H1 = N = 9, MIX 0/1, U 4/8, the four sizes >= 28 MB (16 cells). Order: warm-up process, then B1 and B2 in fresh processes (arm order flips every rep, opposite starts), 100 reps.

## Verdict rule (fixed now)
INVALID if ANY gate/receipt/schema/clock/profile/closure item above fails, a block is missing, A/A (unrounded median of twin/control) is outside 1 +- 0.015 in any (block, size, U), the profile A/A is outside 1 +- 0.05, baseline drift > 10 % AND > 1 us (before vs after, or any mid-run), a net sample <= 0, or a net median is below the nominal `bytes / 4.8 TB/s` floor.
Per cell and block: ratio = net arm / same-U net control per rep (median, 1000-resample bootstrap 95 % CI, fixed seed). Class HIDDEN if CI upper <= 1.03, EXPOSED if CI lower > 1.03 AND the UNSUBTRACTED gross ratio's CI lower > 1.01 (exposure must be visible without the baseline subtraction), else AMBIG.
H1 cell = HIDDEN/EXPOSED only if both blocks agree AND the profiled paired kernel-duration ratio does not contradict it (HIDDEN contradicted if the profile CI lower > 1.03; EXPOSED contradicted if the profile CI upper <= 1.03); else AMBIG.
`ALU9_HIDDEN` (all 16 HIDDEN) / `ALU9_EXPOSED` (>= 1 EXPOSED) / `ALU9_MIXED`. The knee table outside H1 is exploratory (only H1 cells have a paired profile).
Falsifier of the CLAIMED prediction (knee near N 12-20 SASS ops/word, N = 9 hidden): any H1 cell EXPOSED at U = 8 and size >= 37.7 MB; or knee 28 everywhere.

## Cost
Expected 4-7 min on a warm box (MEASURED parts: build 9.4 s, all gates < 5 s; ESTIMATED: 55k replays per block, nsys ~1-2 min). **Hard cap 1800 s for the whole attempt including cleanup** (queue timeout >= 1860 s). One attempt, no automatic rerun. Root provides: locked/read-back 1830/3201, exclusive queue, the reviewed seal.

## Cannot prove
Synthetic stream: no MMA, shared-memory staging, scale gather or epilogue; pipe attribution is CLAIMED; occupancy/registers change with N inside each arm; the 4.8 TB/s floor is a nominal logical-byte alarm, not a measured HBM counter; profile durations and clean event times come from different passes and are not an exact decomposition; XOR checksums are a diagnostic, not elementwise qualification.
