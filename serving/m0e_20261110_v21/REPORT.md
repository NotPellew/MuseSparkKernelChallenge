# M0e v21: v20 with its create rule at every container start of the job

Written 2026-11-11 (`date -u` 09:01 UTC) by the implementation sub-agent (Opus 5.5) for T3. T3 asked (08:05 UTC) for
v21 = v20 + the same rule for EVERY container start, before any review of v20. The sealed files of v17 to v20 are
unchanged. No VM, no vmctl, no okc, no git write, no operator prep, no image pull, no GPU: the test wrapper drops
`--gpus all`. CPU work ran in dev-job `20261111T080805-m0e-v21-build-ccbfde7e6183`. MEASURED = run or read here (file
named); CLAIMED = inferred (basis given).

## 0. Result

- **Sealed at 09:01:12 UTC:**
  - PREREG `63852c88947aa26d57c530c51aeec9cb`
  - PINS `a2e8d96adcdb0aba235b59536987ab96` (43 lines; `rp_lib.sh` still 229f9acb)
  - MD5SUMS `a2a4593781172094dcfa22cf7a580214` (57 files)

  The seals of v17 to v20 still verify.
- **Runner** `tools/run_tests_v21.sh`: **exit 0, 35 of 35** (`tests/out/run_final/SUMMARY.txt`, finished 09:00:08 UTC).
  The mutation test has 0 mutants passing outside the whitelist and 0 crashes (unchanged counts).
- **Seal negative control** (`tests/out/seal_negative_control/`): **19/19**.
  - The clean mirror reproduces the three md5s.
  - All 10 mutants are refused: the stage 2b or stage 3 start outside `create_run`, only rc 124 unresolved, no pending
    record, the predicate always true, a fourth start, the stage 3 window, cleanup without the C2B test, an undeclared
    file, and an edited diff.
  - 8 of them are refused again with the diff regenerated.
- **GO:** carried over under the standing rule (same md5 79ee7d9d, same conditions; recorded in PREREG section 0 and
  `DECISIONS.log.t3`). The start waits for Sol's QA of the sealed v21 packet and the operator prep.
- **GPU-min ceiling: unchanged** at 86.17; no deadline moves.

## 1. The container starts (MEASURED by reading every box `.sh` / `.py` file; the seal re-checks it)

There are exactly three:
1. section 2a's two helpers (`run_helper`, `:219`, `docker run --rm --name C2B`);
2. stage 2b's container (`s2b_setup`, `:362`, `c2a S2B_RUN docker run -d --name C2B`);
3. stage 3's container (`s3_run`, `:471`, `bounded 120 docker run -d --name CNAME`).

Nothing else starts a container:
- the image pull (`docker pull`, `:296`) creates image layers only;
- every `docker exec` (cleanup(), `X2B`, `EXEC`) runs inside an existing container and dies with it;
- `rp_lib.sh`'s watchdog only removes and lists;
- `stage2b_handoff.py` and `session.py` only list; `remote_preflight.sh` only inspects.

The seal refuses any `docker create`, `docker start` or `docker run` in a box file outside the three `create_run` lines.

## 2. No PASS can be lost (checked on every branch, from the code)

- **Helpers:** any nonzero exit ends section 2a (exit 2, now 6 when unresolved).
- **Stage 2b's start:** `((rc == 0)) || { set -e; return 1; }` in `s2b_setup`. No arm runs, `ran` stays 0, and `STAGE2B`
  cannot be PASS (`flow.sh:12-18`).
- **Stage 3's start:** a plain statement under `set -e` in `s3_run`. `s3_run` sits in a `then` body (`flow.sh:20`), and
  `flow_main` is called plainly at the launcher's end, so any nonzero exit ends the launcher before the stage 3 scorer.

No branch lets a timed-out, killed or no-result start continue toward PASS. Nothing in the stage logic was changed.

## 3. Changed lines (full diff: `tools/v20_to_v21.diff`, 582 lines; the seal refuses any other change)

- **`box/run_m0e.sh`:**
  - **The create gate**, `:82-125`, defined before the watchdog is forked (`:131`):
    - v20's `create_state` / `create_resolved`, now keyed `CREATE_STATE=` in the watchdog's state file plus
      `create_state.txt` in the results dir, each line naming the start;
    - the new **`create_run WHAT CMD`** (`:107`). It records `pending` before the client starts; if that cannot be recorded, the
      client is not started (exit 125). Afterwards it records `resolved`, or `unresolved` on exit 124, 125 or >= 128;
      `unresolved` is final;
    - the gated `rp_verify_cleanup`, unchanged from v20; it still calls the shared function's byte-identical copy when
      every start is resolved.
  - **`:219` / `:362` / `:471`**: the three starts are v20's lines with `create_run "helper $name"`, `create_run "stage2b
    $C2B"` and `create_run "stage3 $CNAME"` in front. v20's two record lines in `run_helper` are gone; `create_run` does
    that work.
  - `:20` header comment.
  - `cleanup()`, `batch_env.txt`, `helper_gone`, the stage logic, `session.py`, `remote_preflight.sh` and `stop_plan.py`
    are unchanged.
- **`tests/test_helper_cleanup.py`:**
  - S1 to S4 run the packet's own stage 2b / stage 3 start statement under its names, cleanup(), traps and gate, then
    the real watchdog.
  - The wrapper labels every `docker run` and drops `--gpus all`.
  - The proxy is now a streaming relay. Sol's proxy buffered whole responses, so `docker run -d`'s wait-before-start
    (`POST /containers/{id}/wait?condition=next-exit`, MEASURED in a trace) never answered and no zero-delay start could
    succeed. The relay still holds create requests the same way, and it never half-closes a daemon connection with a
    request in flight. My first version did, and the daemon then cancelled the held create (MEASURED: no late container).
- **`tests/test_image_section.py`, `tests/image_dryrun.py`:** the gate's new markers.

## 4. Fail-first (MEASURED; `tests/out/run_final/test_helper_cleanup.log`, `ff_b1_*.log`)

| case | v20 | v21 |
|---|---|---|
| **S1 stage 2b start, create completion delayed 14 s past its 8-s cap** | **FAIL: exit 20, receipt verified, marker, late C2B (Created) listed, watchdog skipped** | OK: exit 6, receipt false, no marker, late C2B listed, watchdog acts (removes it), its receipt false |
| S2 zero-delay control | OK: exit 0, verified, nothing left | OK: same |
| **S3 stage 3 start, create completion delayed 130 s past its real `bounded 120`** | **FAIL: as S1 (exit 137)** | OK: as S1 |
| S4 zero-delay control | OK | OK |
| H1-H9 (v20's cases, now through the streaming proxy) | 9/9 (v20's rule) | 9/9 |

Fail-first failure sets with the new proxy:
- v19: `failed=H1,H2,H6,H8`;
- v18: `failed=H1,H2,H3,H5,H6,H7,H8`;
- v17: `failed=H1,H2,H3,H5,H6,H7,H8,H9`.

These are unchanged from v20's runner. I stated each set in the test's docstring before running. Every labelled container
was force-removed afterwards and its absence checked (0 left).

## 5. Suites (MEASURED, `tests/out/run_final/`)

| suite | result |
|---|---|
| patch / check_patch / make_tree / base manifests / fixtures_cpu / dryrun_probe / schema / device proof | pass (as v20) |
| fixtures_scorer / fixtures_stage2b / mutation_scorers | 126/126 / 115/115 / **0 outside the whitelist, 0 crashes** |
| test_stage2b_arm / dryrun_flow / test_stop_plan / test_idle_guard / test_operator_paths | 14/14 / 29/29 / 29/29 / 105/105 / 35/35 |
| test_image_section / image_dryrun (real image, CPU) | 17/17 / 6/6 |
| **test_helper_cleanup** (real docker, real watchdog, streaming proxy) | **13/13**; H8, S1, S3 each `launcher_verified=False launcher_marker=False late_listed=True watchdog_skipped=False` |
| **fail-first `ff_b1_stage_starts_on_v20`** | **refused: `2/4 failed=S1,S3`; S1 and S3 each `launcher_verified=True launcher_marker=True late_listed=True watchdog_skipped=True`** |
| fail-first on v19 / v18 / v17 (H cases) | refused: `failed=H1,H2,H6,H8` / `H1,H2,H3,H5,H6,H7,H8` / `H1,H2,H3,H5,H6,H7,H8,H9` |
| other fail-first controls (v16 pins, one CUDA byte, B2 on v17 / v18) | all refused |
| syntax (8 sh, 31 py) / ruff / qualify_offline --help | pass |

## 6. Deadlines, cap, GPU-min: unchanged

- `stop_plan.py` is v17's bytes. Rows a-e are 78.25 to 84.67 GPU-min, and the last local command by S+5,170 is **86.17
  GPU-min**. Expected use is 21.4 to 32.4 GPU-min (CLAIMED, v17's estimate).
- Each start adds two file appends. An unresolved start ends its stage, as any failed start did before; only the exit code
  (6) and the receipt change.
- The session's `finally` restores HOLD_START and stops the VM on every path.

## 7. Remaining

- The session's inspection does not read the receipt's `verified`. On the stage 2b / stage 3 branches it reports the
  launcher's 6 when the daemon lists nothing at that moment, and 90 when a container is still listed. Both end in the
  same stop. CLAIMED from `session.py:269-272`; unchanged session code.
- The tests do not exercise the helpers' inner `timeout`; Sol measured it in v18, and the code is unchanged.
