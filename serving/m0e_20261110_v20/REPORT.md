# M0e v20: v19 plus Sol's one re-check fix (B1: a helper's create request left in flight)

Written 2026-11-11 (`date -u` 08:01 UTC) by the implementation sub-agent (Opus 5.5) for T3. Sol's re-check of v19
(`serving/m0e_20261110_v19/REVIEW_v19_sol.md`) was FIX FIRST on one item; v20 = v19 + that fix only. The sealed files of
v17, v18 and v19 are unchanged. No VM, no vmctl, no okc, no git write, no operator prep, no image pull. CPU work ran in
dev-job `20261111T073334-m0e-v20-build-5fd5c6c0aeef`. The real-docker tests used the local pinned image, with no GPU and
`--network none`. MEASURED = run or read here (file named); CLAIMED = inferred (basis given).

## 0. Result

- **Sealed at 08:00:36 UTC:**
  - PREREG `ff84c3889536694387229e7d847acf47`
  - PINS `b76631ee7b1508db6905c3ef2b8dd35d` (43 lines; `rp_lib.sh` still 229f9acb)
  - MD5SUMS `bcbfef658507a0690e2e29df538369bd` (57 files)

  The seals of v17, v18 and v19 still verify.
- **Runner** `tools/run_tests_v20.sh`: **exit 0, 34 of 34** (`tests/out/run_final/SUMMARY.txt`, finished 08:00:01 UTC).
  The mutation test has 0 mutants passing outside the whitelist and 0 crashes (unchanged counts).
- **Seal negative control** (`tests/out/seal_negative_control/`): **19/19**.
  - The clean mirror reproduces the three md5s.
  - All 10 mutants are refused: the gate's predicate always true, only rc 124 unresolved, no pending record, the gate
    renamed, unresolved not final, the gated receipt says verified, the stage 3 window, cleanup without the C2B test, an
    undeclared file, and an edited diff.
  - 8 of them are refused again with the diff regenerated, because the seal pins the gate's code lines exactly.
- **GO:** carried over under the standing rule (same md5 79ee7d9d, same conditions; recorded in PREREG section 0 and
  `DECISIONS.log.t3`). The start waits for Sol's QA of the sealed v20 packet and the operator prep.
- **GPU-min ceiling: unchanged** at 86.17; no deadline moves.

## 1. The fix: the create gate (`box/run_m0e.sh`)

As T3 instructed, it uses Sol's minimal rule. It does not try to detect when an in-flight create has finished, and it
never waits.

- **The rule.** If any helper's docker client timed out or was killed, the C2B creation counts as UNRESOLVED for the rest
  of the session. That means the client's exit was 124 or >= 128. Exit 125 also counts, because the client got no result
  from the daemon; that is my decision, listed below.
- **The record** (`:206`, `:212`, in `run_helper`). `run_helper` writes `pending` BEFORE its client starts. After the
  client returns it writes `resolved` or `unresolved`, and `unresolved` is final. Both records are ones the watchdog
  reads: its state file (`C2B_CREATE=`) and `00_image/c2b_create.txt`. A launcher killed during a helper leaves
  `pending`, which also counts as unresolved, so a gone launcher cannot lose the state.
- **The gate** (`:81-113`, defined before the watchdog is forked at `:119`). `rp_verify_cleanup` is redefined by name.
  The shared function is kept, byte for byte, as `rp_shared_verify_cleanup`; bash's own text of the two is identical
  (checked by the seal). `rp_lib.sh` is not edited: it is still pinned at 229f9acb, and its watchdog calls
  `rp_verify_cleanup` by name.
  - When every create is resolved, the gate calls the shared function unchanged.
  - Otherwise it writes the receipt with `"verified": false` and `"container_absent": null` (unknown), using the shared
    receipt's own keys, so the stage 3 scorer's strict schema still accepts it. It removes `.cleanup_done` and never writes
    it.
- **What follows.** This applies to the launcher and the watchdog alike.
  - The launcher still does every best-effort `docker rm -f` of C2B (`helper_gone`, `cleanup()`) and exits 6.
  - The watchdog never stands down on a marker. At its hard end it removes C2B by name but reports NOT verified.
  - The session takes its existing fail-closed path: this branch writes no `batch_env.txt`, so its inspection fails
    (operator_error 90), HOLD_START is restored and the VM is stopped.
- **Cost:** none in PASS terms. A timed-out or killed helper already ended the job in section 2a, before stage 2b (exit 2,
  now 6).
- **Unchanged:** `cleanup()`, `batch_env.txt`, `helper_gone`, `session.py`, `remote_preflight.sh`, `stop_plan.py` and the
  whole stage 3 tail. Against v19, `run_m0e.sh` only inserts lines (the seal checks it).

## 2. Changed lines (full diff: `tools/v19_to_v20.diff`, 622 lines; the seal refuses any other change)

- **`box/run_m0e.sh`:**
  - `:81-113` the gate block: `create_state` `:92`, `create_resolved` `:97`, the copy of the shared function `:103`,
    and the gated `rp_verify_cleanup` `:104`.
  - `:206` `create_state pending`; `:212` the unresolved / resolved record.
  - `:17-20` header comment.
- **`tests/test_helper_cleanup.py`:**
  - The gate is included in the launcher text and in the watchdog, as the launcher forks it.
  - H1, H2 and H6 now require receipt false and no marker, by the rule (their clients are killed).
  - H8 is Sol's delayed-create case, through his private RPC proxy; H9 is its zero-delay causal control. `--only` was added.
- **`tests/test_image_section.py`, `tests/image_dryrun.py`:** the gate and a state file in their section scripts.
- **`tests/test_stop_plan.py`:** C3b now finds `cleanup()` at the start of its line, because `rp_verify_cleanup() {`
  now comes first in the file. This changes only where the check looks, not what it checks.

## 3. Fail-first (MEASURED; `tests/out/run_final/test_helper_cleanup.log`, `ff_b1_*.log`)

| case | v17 | v18 | v19 | v20 |
|---|---|---|---|---|
| H1 / H2 helper outlives its 8-s client timeout | FAIL | FAIL | FAIL (verified) | OK: exit 6, receipt false, no marker, 0 left |
| H3 `docker rm` a no-op | FAIL | FAIL | OK | OK |
| H4 control | OK | OK | OK | OK: exit 0, verified |
| H5 TERM-ignoring helper, failing `rm`, watchdog | FAIL | FAIL | OK | OK |
| H6 launcher KILLed during the helper | FAIL | FAIL | FAIL (watchdog verified) | OK: watchdog removes C2B, receipt false, no marker |
| H7 as H6, failing `rm` | FAIL | FAIL | OK | OK |
| **H8 Sol's delayed create (14 s past 8 s)** | FAIL | FAIL | **FAIL: exit 2, receipt verified, marker, late C2B listed, watchdog skipped** | **OK: exit 6, receipt false, no marker, late C2B listed, watchdog acts (removes it), its receipt false** |
| H9 zero-delay causal control | FAIL | OK | OK | OK: 0 left after the launcher |

The runner's controls require exactly these sets:
- v19: `failed=H1,H2,H6,H8`, with the H8 signature `launcher_verified=True launcher_marker=True late_listed=True
  watchdog_skipped=True`;
- v18: `failed=H1,H2,H3,H5,H6,H7,H8`;
- v17: `failed=H1,H2,H3,H5,H6,H7,H8,H9`.

I stated these sets in the test's docstring before running the test on v17, v18 and v19. Every labelled container was
force-removed afterwards and its absence checked (0 left).

## 4. Suites (MEASURED, `tests/out/run_final/`)

| suite | result |
|---|---|
| patch / check_patch / make_tree / base manifests / fixtures_cpu / dryrun_probe / schema / device proof | pass (as v19) |
| fixtures_scorer / fixtures_stage2b / mutation_scorers | 126/126 / 115/115 / **0 outside the whitelist, 0 crashes** |
| test_stage2b_arm / dryrun_flow / test_stop_plan / test_idle_guard / test_operator_paths | 14/14 / 29/29 / 29/29 / 105/105 / 35/35 |
| test_image_section / image_dryrun (real image, CPU) | 17/17 / 6/6 |
| **test_helper_cleanup** (real docker, real watchdog, Sol's proxy) | **9/9**; H8: `launcher_verified=False launcher_marker=False late_listed=True watchdog_skipped=False` |
| fail-first: v16 pins, one CUDA byte, B2 on v17 / v18 | all refused (as v19) |
| **fail-first `ff_b1_late_create_on_v19`** | **refused: `5/9 failed=H1,H2,H6,H8`; H8 `launcher_verified=True launcher_marker=True late_listed=True watchdog_skipped=True`** |
| fail-first `ff_b1_on_v18` / `ff_b1_helpers_on_v17` | refused: `failed=H1,H2,H3,H5,H6,H7,H8` / `failed=H1,H2,H3,H5,H6,H7,H8,H9` |
| syntax (8 sh, 31 py) / ruff / qualify_offline --help | pass |

## 5. Deadlines, cap, GPU-min: unchanged

- `stop_plan.py` is v17's bytes. Rows a-e are 78.25 to 84.67 GPU-min, and the last local command by S+5,170 is **86.17
  GPU-min**. Expected use is 21.4 to 32.4 GPU-min (CLAIMED, v17's estimate).
- The gate adds two file appends per helper. On the unresolved branch the job ends in section 2a with exit 6 and the
  existing stop (about 2 to 3 GPU-min, as for v19's exit 2).

## 6. Remaining (for T3; not changed, by the brief's scope)

- **The same in-flight-create exposure, CLAIMED from the code, not measured,** exists for the two other bounded container
  creates:
  - stage 2b's `c2a "$S2B_RUN" docker run -d --name "$C2B"` (`s2b_setup`);
  - stage 3's `bounded 120 docker run -d --name "$CNAME"` (`s3_run`).

  If either client is killed while its create is in flight, the container could appear after the later checks. Both
  branches already fail (stage 2b FAIL → exit 20, or a set -e exit in stage 3), so the same rule there would cost no
  PASS. That would need a change in the stage 2b and stage 3 code, so it is outside this brief.
- The tests do not exercise the helpers' inner `timeout`; Sol measured it in v18, and the code is unchanged.

## Decisions I made

- **Exit 125 counts as unresolved**, with 124 and >= 128. Docker's 125 means the client got no result from the daemon,
  which may include a lost connection mid-request. It costs no PASS, because any nonzero helper exit already ends section
  2a. Exits 1 to 123, 126 and 127 come from a container that ran, so its create had completed.
- **The record is kept in two places**, the watchdog's state file and `00_image/c2b_create.txt`. Both must say
  `resolved` (or both be empty, meaning no helper started) for the gate to pass, so losing either record fails closed.
