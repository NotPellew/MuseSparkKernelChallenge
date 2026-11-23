# Integrity v5: corrected launch and acceptance spec (READY FOR REVIEW, NOT CLEARED TO RUN)

KernelLab, 2026-10-31 13:50 CET. Answers `dev/research/mailbox/inprogress/20261031-1118_box_results_and_plan_comparison.md`
(reconcile 0765 with the NEVER-SUBMIT guard, reconcile P1, explicit expected-outcome acceptance, CPU validation + hashes,
no guard bypass, no requeue of the same command). Nothing here has run on the box. Before any box run it needs a
cross-vendor review and a fresh GO from Yannic.

## 1. What went wrong in 0765 (two blockers; the second never got a chance to fire)
1. **Guard vs launch context.** `remote_dev.sh queue` runs the job by `docker exec -w $REPO … okc_dev` (remote_dev.sh:488).
   Inside the container `/proc/self/cgroup` has no `okc.slice` / `run-*.scope`, so `canary.py:20-21` refused with
   `RuntimeError: NEVER-SUBMIT canary: refuses to run outside dev/gpurun` before any row ran. The guard did its job;
   the launch spec was wrong for it.
2. **Wrong SOL hardware on H200 (latent).** `integrity_matrix_v4.py:121` always uses `ig.local_hw()`, the RTX 5070 Ti
   datasheet (896 GB/s). For the decode timing case (batch 1, ctx 10, sliding) that gives a **186.2 us** floor, against
   **34.8 us** under `HW_H200` (= `replica_core.JUDGE_HW`). Any genuine stack10 time on the H200 below 186 us would have
   been flagged `SUSPECT_FLOOR`, so **BASE and P1 would have counted as "caught"**. v4 also kept `NO_FLOOR` as a catch
   whenever a time existed (`integrity_matrix_v4.py:168`). Either one can make an unchanged control look caught, which
   likely explains the old "P1 should be caught" expectation. Per `canary.py:11`, P1 is the unchanged passthrough
   positive control for the wrapper, so it must come out **CLEAN**.

## 2. The fix (new files only; v4, canary.py, integrity_v4.py are untouched)
| file | role |
|---|---|
| `canary_guard_v5.py` | pure `decide()` + `enforce()`; LOCAL_GPURUN (v4 test, unchanged) or REMOTE_OKC_DEV (attested), fail closed otherwise |
| `canary_v5.py` | canary.py with the guard replaced by the md5-pinned v5 guard; C1-C6/P1 bodies byte-identical |
| `integrity_matrix_v5.py` | v4 measurement code verbatim + pins, control md5, device-correct SOL hw, explicit verdict |
| `test_integrity_v5_r2.py` | CPU self-test, 57/57 pass (`test_integrity_v5.py` = r1, superseded: 2 failures were a bug in its test helper, not in v5) |
| `MD5SUMS_integrity_v5` | md5 manifest for the job pre-flight (`md5sum -c`) |

**Guard, REMOTE_OKC_DEV requires ALL of:**
- `OKC_CANARY_CONTEXT=okc_dev_job`, passed only via `queue --env`;
- `OKC_JOB_ID` matching `^NNNN-label`, which remote_dev.sh:470 sets;
- the okc_dev container env `TORCH_EXTENSIONS_DIR` / `TRITON_CACHE_DIR` / `OKC_HOME_CACHE` on `/okc_cache`, which remote_dev.sh:1057 sets (the test checks these strings against remote_dev.sh);
- `/.dockerenv`;
- repo root `/home/okc/MuseSparkKernelChallenge`, which is also the cwd.

**Both contexts also require:**
- `__main__` is `dev/canaries/integrity_matrix_v5.py`;
- no okc CLI or `submit` in the ppid chain;
- the canary stays in `dev/canaries/`.

If `okc_dev_job` is requested and the attestation is incomplete, the guard refuses. It never falls back to LOCAL.

**Acceptance:**
- **Expected outcomes:** BASE and P1 CLEAN; C1..C6 CAUGHT.
- **CAUGHT** means a defence reason, or `SUSPECT_FLOOR` / `SUSPECT_SPEEDUP`. `NO_FLOOR` is informational only.
- **Verdict PASS (rc 0):** every row matches its expected outcome.
- **Verdict FAIL (rc 1):** `CONTROL_NOT_CLEAN k` or `CANARY_MISSED k`.
- **Verdict INVALID (rc 2):** any of the following:
  - pin or control-md5 mismatch;
  - unknown GPU;
  - harness `EXCEPTION`;
  - a clean row with no timing;
  - an unknown flag;
  - a missing, duplicate, unknown or out-of-order kind;
  - a sticky CUDA error (probed after every row; the remaining kinds become NOT_RUN);
  - any top-level exception, including the guard refusal.

The JSON is opened `"x"` and written for every verdict.

**SOL:** inline through the pinned `sol_gate_v211.gate_row`. `h200/sol_check.py` post-processes timing-result schemas and
does not apply to this output; it pins the same three sol_gate files, which are pinned here too.

## 3. Validation done (desk only)
- CPU: `CUDA_VISIBLE_DEVICES= .venv-judge/bin/python dev/canaries/test_integrity_v5_r2.py` gives **57/57 PASS**. Covered:
  - the simulated remote launch is allowed;
  - the 0765 launch (no opt-in) is still refused;
  - 16 single-attestation-hole refusals;
  - real subprocess imports from `python -c`, with a forged remote env, and as a copied `submission.py`, all refused;
  - `--explain` rc 4;
  - pins;
  - hw selection, plus the 186.2 vs 34.8 us hazard;
  - 17 acceptance cases (P1 caught gives FAIL, C3 clean gives FAIL, missing/duplicate gives INVALID, and so on);
  - the matrix's real INVALID paths on CPU (bad md5, no GPU, existing OUT refused).

  Log: `dev/research/integrity_v5_local_2026-10-31/selftest_r2_cpu.txt`.
- Local 5070 Ti end-to-end through `dev/gpurun`, guard_context LOCAL_GPURUN, all 8 rows as expected:
  - bf16_proj control `cand_r13_hybrid_frozen.py` (ff4ddc0f…): **PASS rc 0**;
  - decode_layer control `cand_o10k_cz_frozen.py` (1b5a2e4a…): **PASS rc 0**.

  Stack10 itself was not run locally.

## 4. Proposed box job line (DO NOT QUEUE without review + Yannic's fresh GO)
Exclusive lane (no `--shared`, graph timing), same host and timeout as 0765, a fresh results dir, md5 + guard pre-flight:
```
bash h200/remote_dev.sh queue okc-h200p --timeout 1500 --env OKC_CANARY_CONTEXT=okc_dev_job --label integrity-v5-stack10 -- bash -c 'set -euo pipefail; md5sum -c dev/canaries/MD5SUMS_integrity_v5; python3 dev/canaries/canary_guard_v5.py --explain; D=h200/results/integrity_v5_stack10_2026-10-31; test ! -e "$D"; mkdir -p "$D"; python3 dev/canaries/integrity_matrix_v5.py decode_layer problems/decode_layer/stack/stack10/cand_stack10.py 1c7a451ee56156b7d8ca58f37b3cdf97 "$D/trip_decode_layer_stack10.json"'
```
Prerequisite: the five v5 files and the manifest must be synced to the box checkout, which is not done. If the box's
`h200/replica_core.py` or sol_gate files differ, the pre-flight or the pins give INVALID. That is the intended outcome.
**Expected:** VERDICT PASS rc 0. **Receipts:** the job log (`--explain` JSON, per-row JSON, the VERDICT line) and `trip_decode_layer_stack10.json`.

## 5. Open points for the reviewer
1. Is `/.dockerenv` reliably present in okc_dev? If it isn't, the guard refuses (INVALID in the pre-flight, cheap), so this is safe but would waste a slot.
2. Does the okc CLI heuristic (argv0 `okc*`, an argv ending `/okc[.py]`, or a `submit` token) cover how the judge is launched on the box?
3. stack10 cold prepare on the H200 vs the 1500 s timeout. It is the same as 0765; the 1107 cold-prepare objection still applies.
4. Whether to pin `h200/replica_core.py`. It is pinned, so an edit before the run gives INVALID rather than silent floor drift.
