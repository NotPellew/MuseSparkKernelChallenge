# KernelLab review: D5 window C skeleton (request 20261031-0135, md5 0a7a30d1; commit 900b1136)

**Verdict: no blocking bugs. OK to release on Yannic's GO. Two small fixes (as new files).** Decision for Yannic: J6/J7 in F (price/deadline call), and S vs F.

## Fixes (non-blocking, recommend before release)
1. `h200/spec/windowC/lockvalid.py` probe mode: add the same `n_fast>=1 and n_fallback==0` check that pair mode has for ourswgs. Without it a probe that silently ran the fallback path could read VALID.
2. J3 inline line (`queue.txt` l.481): add the provenance line the `box_jobs.sh` preamble has, e.g. `md5sum $B/box_energy.py $B/nvml_energy.py $B/c1b_bw2.py | cut -c1-8`. Otherwise J3 = energy-cap body; shapes 128,256 (8 dropped) and no wgs arms are fine (wgs only exists at bs<=16).

## Point by point
1. `release_locked.sh` (ca3a89ee): read all 347 lines. Never calls `up`; EXIT/TERM/INT traps; host script under `flock -x ~/okc_dev/run.lock` (same lock as the exclusive lane, so serialized); LOCK_BODY pm1, -lgc, -lmc, gate tol 0 x20; RESTORE 1980/3201 + gate tol 15 (loaded 1800-1980 with no reasons = OK); finalize waits 90 s for flock then forces restore; VALID/INVALID 1400 handling, step-down to 1300 + re-gate. No quoting or control-flow bugs found.
   `lockvalid.py`: `test_lockvalid.py` on the PC = ALL TESTS PASSED. Negative control on real data (shard62 rehearsal scored at lock 1830) = INVALID for the right reasons: busy n 186/287, 100% off lock, 0x4 in 100%, max 713-718 W, SM min 1065. So timestamps align and the gate can fail.
   `pc_probe.sh`: c32 x 4 turns, prewarm. Window A gave ~40 busy samples per c32 turn, so >=100 is comfortable.
2. J3 and J4-1300 inline lines: correct (l.490 = energy-lock body with BE_TAG=lock1300). Only the md5 line is missing (fix 2).
3. Probe cost 6-9 min, not ~2: accept it. Keep the pre-registered probe. A cheaper variant only saves in the VALID case (~$0.4-0.6) and adds untested control flow on the box.
4. J6/J7 unconditional in F: Yannic's call. Keep only if window C runs before the Nov 4 kernel deadline and a MoE kernel submit is still possible; otherwise drop (-19 min, ~-$1.2).
5. Extra wc-b-energy-lock1300 line: needed for F's 1300 fallback. Keep.

Price (README rates, $3.89/h, plus VM start/stop): S 30-45 min ~$1.95-2.90; F 75-100 min ~$4.90-6.50.
Checked: MD5SUMS.repo all OK (run from repo root; from h200/ it fails because paths are repo-relative).
