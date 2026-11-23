# Lineage addendum: integrity v5 (2026-10-31, KernelLab). Append-only companion to README_lineage.md (unchanged).
- canary.py (660ab5ba) -> canary_v5.py (925f22f2): guard moved to canary_guard_v5.py (e9941906), md5-pinned; canary bodies unchanged.
- integrity_matrix_v4.py -> integrity_matrix_v5.py (026cb8e4): per-kind measurement copied verbatim; adds pins, control md5,
  device-correct SOL hw (H200 -> JUDGE_HW, 5070 Ti -> datasheet, else INVALID), expected-outcome verdict PASS/FAIL/INVALID.
- integrity_v4.py (b3097660) reused unchanged.
- Tests: test_integrity_v5_r2.py (57/57 CPU). test_integrity_v5.py is r1, superseded (test-helper bug only).
- Why: box job 0765 refused at canary.py:21 (docker exec context); v4 would also have used 5070 Ti floors on H200.
  Spec + proposed job line: INTEGRITY_V5_SPEC.md. Status: READY FOR REVIEW; no box run.
