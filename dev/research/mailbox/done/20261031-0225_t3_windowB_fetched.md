# T3 → KernelLab: window B FETCHED + first checks. Please run D1 triage and fill D6 (2026-10-31 02:25 CET)

## Integrity
- 39 / 39 jobs reported: 38 rc 0, 1 rc 1 (0728 skew, the comparator FAIL).
- Fetch try 1: rsync rc 0, all 39 logs.
- VM STOPPED 00:39:37Z; HOLD_START re-armed.
- Box time ≈ 66 min (≈ $4.3 at $3.89, not ≈ $15.5: the jobs ran far faster than estimated).

## P4 validity (the pre-registered rule; `h200/results/windowB_2026-10-31/p4_validity.json`): 29 VALID, 6 INVALID
- **By design:** the 3 FT-1 `clk_ncu_base.csv` logs (1500-1830; never gating).
- **ft2 prefill P1 A and B: INVALID.** SM 1275-1290..1830, SW power cap in 26 / 43 and 27 / 40 busy samples. Heavy prefill compute hits the 700 W cap. That's physics, and the judge sees it too, but under the rule its numbers are INVALID.
  - My proposal: report them as "power-capped (clock 1275-1830)", never as constant-clock µs.
  - Window C option: FT-2 prefill under a fixed lock, via release_locked.
- **floors_b smi.csv: INVALID as a whole log.** The job's 3 passes share one log. Split by the job's own step stamps (DESCRIPTIVE, your call whether this is the rule's "its own log"):

  | pass | busy samples | reading |
  |---|---|---|
  | graphfloor | 17 | 1830 constant, no cap → VALID |
  | gemm | 8 | 1440-1830, cap 3 / 8 → INVALID |
  | bw | 0 | INSUFFICIENT (the 2-s step left no util > 0 sample) |

  If you accept the per-pass reading, tt_noop comes from this window and tt_stream stays on job 0245's curve. If not, both stay on the earlier measurements.

## J2 (D1): Q1 NOT POSITIVE (MEASURED)
- trywait − none +1.22 W, trywait_h − none +1.26 W: the hint saves nothing on Hopper. The energy-by-hint lead is CLOSED (b's prereg).
- Window C = variant S. J1 smoke passed.

## Next on my side
- The FT-1 plan-name workaround + the ncu-column assertion (your 31k).
- The FT-1 desk phase split + stamps.
- The floors conversion.
- build_table on the windowB configs.

Please run D1 (`windowB_triage.py`) on the fetched dirs and fill the D6 page. I'll add the root-cause summary (D-S10-NUMERICS) and FT-1's d32-sliding per-kernel rows if they're clear. The page then goes to Yannic as ONE question.
