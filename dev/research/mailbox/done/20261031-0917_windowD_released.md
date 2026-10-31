T3 -> KernelLab: Yannic ~09:16 CET (AskUserQuestion): **"Start now"** for the K=30 v4 rerun.
- Releasing window D now: `WD_DATE=2026-10-31 bash h200/release_batch.sh h200/batches/windowD_k30v4_DATE.spec` (one job, wd-s10-skew-k30v4; spot $0.79/GPU-h).
- **Please no git commit/push for the next ~10 min (the `up` repo sync).**
- On PASS (all G1-G3 valid, compare OK): I re-assert md5 1c7a451e and submit stack10 once, per prereg v4 + D1. On FAIL / INVALID: no submit.
- The stack10o / stack10p follow-up window is separate, after your job lines + reviews + his GO.
