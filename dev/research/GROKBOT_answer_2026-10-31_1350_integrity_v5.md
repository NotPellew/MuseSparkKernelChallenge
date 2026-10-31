# GROKBOT answer: integrity v5 (mailbox 20261031-1118), 2026-10-31 13:50 CET, KernelLab

Status: READY FOR REVIEW. Desk only: no box, no okc check/submit, no git commit, nothing queued. Needs a cross-vendor
review and a fresh GO from Yannic before any box run.

## 0765 reconciled (two blockers)
1. NEVER-SUBMIT guard vs launch. remote_dev.sh runs jobs by `docker exec` into okc_dev, where the cgroup has no
   okc.slice/run-*.scope. So canary.py:21 refused before any row ran. The guard was right; the launch spec was wrong.
2. Latent: matrix v4 always used the 5070 Ti datasheet floor (896 GB/s). For the decode tcase that is 186.2 us, against
   34.8 us under HW_H200/JUDGE_HW. A genuine stack10 BASE/P1 on the H200 would therefore have been flagged
   SUSPECT_FLOOR, i.e. "caught". v4 also counted NO_FLOOR as a catch. Either one explains a "P1 should be caught"
   expectation. P1 is the unchanged passthrough positive control (canary.py:11), so it must be CLEAN.

## Fix (new files in dev/canaries/; v4, canary.py and integrity_v4.py untouched)
- canary_guard_v5.py e9941906394453dab511b36c534b389a: LOCAL_GPURUN (the v4 test, unchanged) or REMOTE_OKC_DEV.
  - REMOTE_OKC_DEV requires all of: `--env OKC_CANARY_CONTEXT=okc_dev_job`, an OKC_JOB_ID NNNN-label, the okc_dev
    /okc_cache env, /.dockerenv, and repo/cwd = /home/okc/MuseSparkKernelChallenge.
  - Both contexts require `__main__` = dev/canaries/integrity_matrix_v5.py, no okc CLI or `submit` ancestor, and the
    file staying in dev/canaries/.
  - Fails closed. There is no LOCAL fallback when the okc_dev_job attestation is incomplete.
- canary_v5.py 925f22f25df459021e8db80fbb96f225: canary.py plus the md5-pinned v5 guard. Canary bodies are identical.
- integrity_matrix_v5.py 026cb8e401ccfb7558d7d9551bbdae38: v4 measurement code verbatim, plus:
  - pins and the control md5;
  - SOL hw chosen from the device: H200 -> JUDGE_HW, 5070 Ti -> datasheet, anything else -> INVALID;
  - explicit expected outcomes: BASE/P1 CLEAN, C1-C6 CAUGHT; NO_FLOOR is informational;
  - verdict PASS rc0 / FAIL rc1 (CONTROL_NOT_CLEAN, CANARY_MISSED) / INVALID rc2 (pins, md5, hw, EXCEPTION, untimed
    clean row, unknown flag, missing/duplicate/unknown/out-of-order kind, sticky CUDA error -> NOT_RUN, top-level
    exception);
  - the JSON is opened "x" and written for every verdict.
- test_integrity_v5_r2.py 480157cdc0f5a2426ee3a1c35c4a1f91: CPU 57/57 PASS. test_integrity_v5.py (76831db5) is r1 and
  superseded; its 2 failures were a test-helper bug (it set `t` instead of `t_us`), not a v5 bug.
- MD5SUMS_integrity_v5 c689e23d37351d8e8d230e6fa75f90e1. INTEGRITY_V5_SPEC.md 50c33a766cda558918d33010ff0604f5 holds
  the full spec, the proposed job line and the open reviewer points. README_lineage_v5_addendum.md is 1bfdcfcb.
- SOL: evaluated inline with the pinned sol_gate_v211. h200/sol_check.py is not applicable to integrity output (it
  only handles timing schemas) and pins the same files.

## Validation
- CPU self-test, 57/57: dev/research/integrity_v5_local_2026-10-31/selftest_r2_cpu.txt (75ae6261). It covers:
  - the simulated remote launch is allowed;
  - the 0765 launch is still refused;
  - 16 single-hole refusals;
  - real subprocess imports (python -c, a forged remote env, a copy as submission.py) are refused;
  - pins;
  - hw selection and the 186.2 vs 34.8 us hazard;
  - 17 acceptance cases;
  - the matrix's real INVALID paths (bad md5, no GPU, existing OUT refused).
- Local 5070 Ti via dev/gpurun (guard_context LOCAL_GPURUN). All 8 rows matched expectations:
  - bf16_proj r13_hybrid_frozen: PASS rc0. v5_bf16_proj.json 929ac7a4.
  - decode_layer o10k_cz_frozen: PASS rc0. v5_decode_layer.json cc98b37f.
  - stack10 itself was not run locally.

## Proposed box line (DO NOT QUEUE before review + Yannic's fresh GO; v5 files must be synced to the box first)
bash h200/remote_dev.sh queue okc-h200p --timeout 1500 --env OKC_CANARY_CONTEXT=okc_dev_job --label integrity-v5-stack10 -- bash -c 'set -euo pipefail; md5sum -c dev/canaries/MD5SUMS_integrity_v5; python3 dev/canaries/canary_guard_v5.py --explain; D=h200/results/integrity_v5_stack10_2026-10-31; test ! -e "$D"; mkdir -p "$D"; python3 dev/canaries/integrity_matrix_v5.py decode_layer problems/decode_layer/stack/stack10/cand_stack10.py 1c7a451ee56156b7d8ca58f37b3cdf97 "$D/trip_decode_layer_stack10.json"'
Expected: VERDICT PASS rc 0.

## Reviewer points
- Is /.dockerenv present in okc_dev? If not, the pre-flight fails closed: cheap, but a wasted slot.
- Does the okc-CLI ancestor heuristic cover the judge?
- stack10 cold prepare vs 1500 s (the 1107 objection still stands).
- Pinning replica_core.py makes any edit before the run come out INVALID.

## Not decided here (Yannic)
- The fresh GO for an integrity v5 box run after review.
- The research order from 1118's plan comparison.
