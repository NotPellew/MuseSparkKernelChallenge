# M0e v19: v18 plus Sol's two re-check fixes (B1 receipt / watchdog vs helpers, B2 symlinked disk paths)

Written 2026-11-10 (`date -u` 22:42 UTC) by the implementation sub-agent (Opus 5.5) for T3. Sol's re-check of v18
(`serving/m0e_20261110_v18/REVIEW_v18_sol.md`) was FIX FIRST on two items; v19 = v18 + those two fixes only. v17's and
v18's sealed files are unchanged. No VM, no vmctl, no okc, no git write, no operator prep, no image pull. CPU work in
dev-job `20261110T221845-m0e-v19-build-6c2396f848b8`; the real-docker tests ran the local pinned image without a GPU and
with `--network none`. MEASURED = run or read here (file named); CLAIMED = inferred (basis given).

## 0. Result

- **Sealed at 22:42:06 UTC:**
  - PREREG `bf7825e092a61285c51225b23a310f9d`
  - PINS `718ca1bc4e1efceadc158ff78e98ebe2` (43 lines; `rp_lib.sh` still 229f9acb)
  - MD5SUMS `c541a41016516c1f0769ea9a7725b735` (57 files)

  v17's (b1ee1dcd / 11df2856 / e40a8eb3) and v18's (c39d2b4a / 90f7158a / 022a6325) seals still verify.
- **Runner** `tools/run_tests_v19.sh`: **exit 0, 33 of 33** (`tests/out/run_final/SUMMARY.txt`, finished 22:41:52 UTC).
  The mutation test has 0 mutants passing outside the whitelist and 0 crashes, the same counts as v17 and v18.
- **Seal negative control** (`tests/out/seal_negative_control/`): **19/19**.
  - The clean mirror reproduces the three md5s.
  - All 10 mutants are refused: a separate helper name back, an unnamed `--rm` tree copy, cleanup without the C2B test, the
    session without `container_2b`, `helper_gone` without its daemon check, v18's uncanonicalized path, a `readlink -f`
    sudo fallback, the stage 3 window, an undeclared file, and an edited diff.
  - 8 of them are refused again with the diff regenerated, so the content checks alone refuse them.
- **GO:** carried over under the standing rule (same md5 79ee7d9d, same conditions; recorded in PREREG section 0 and
  `DECISIONS.log.t3`). The start waits for Sol's QA of the sealed v19 packet and the operator prep.
- **GPU-min ceiling: unchanged** at 86.17; no deadline moves.

## 1. B1: the approach and why

**Chosen: the structural option, with no separate helper container names.** Both section 2a helpers (the write test, then
the base-tree copy) run under **C2B**, the stage 2b container's own tracked name. C2B is CNAME from before section 2a until
stage 3. Each helper is removed by name and verified gone (v18's `helper_gone`, unchanged) before the next step may use the
name. Every container the job can start is therefore C2B or the stage 3 container. The stage 3 container is named only
after `s3_handoff_ok` has verified with the daemon that C2B is absent (`stage2b_handoff.py check --require-clean`), and
nothing creates C2B again. So all three existing checks cover every container on every path:
- the receipt and `.cleanup_done` (the shared `rp_verify_cleanup`, which checks CNAME);
- the watchdog's final removal and verification (CNAME, by name);
- the session's inspection (the receipt container and `container_2b`).

This needs no change to `rp_lib.sh` (pinned md5 229f9acb, unchanged) or to the watchdog. It also covers a helper that the
daemon creates late, after its client was killed. That helper is also named C2B, so the stage 2b `docker run --name` fails,
stage 3 never runs, and CNAME stays C2B.

v18's separate names and their extra code are removed. `cleanup()` and the `batch_env.txt` block are v17's bytes again,
and `session.py` is v17's (apart from the packet path). The seal tool checks all three.

**Why not the alternatives:**
- **`docker create` + `docker cp` + `docker rm`:**
  - The write test needs a running process: it proves that a process in a container running as this user can write the
    results dir.
  - `docker cp` gives the copied files the CLI user's ownership (root under the launcher's `sudo -n docker` fallback)
    instead of `--user`. That would change the tree that the md5 and image dry-run proofs cover (CLAIMED from the `docker cp`
    documentation).
  - A created container still has to be removed and verified like any other.
- **Helper identities in the watchdog:** `rp_lib.sh` must not be edited, and gating it from v19's code would add a second
  removal and verification path to prove.

Reusing the tracked name is the smaller change. Against v17, v19's launcher differs only in the helper functions, the two
calls and comments.

## 2. Changed lines (full diff: `tools/v18_to_v19.diff`, 583 lines; the seal refuses any other change)

- **B1, `box/run_m0e.sh`:**
  - `:149-151` comment, replacing v18's `C2AW` / `C2AT` names and `helper_containers.txt`.
  - `:152-178` `helper_gone` / `run_helper` are v18's bytes.
  - `:265-266` the write test runs as `run_helper "$C2B"`; `:271-272` the tree copy runs as `run_helper "$C2B"`.
  - `:218` (`cleanup()`) and `:289` (`batch_env.txt`) are v17's lines again: v18's `helpers_final.txt`, its two
    cleanup-time `helper_gone` calls and the `container_2a_*` keys are gone.
  - `:11-16` header comment.
- **B1, `box/operator/session.py:269`:** v17's inspection again, which checks the receipt container and `container_2b`.
  The whole file is v17's bytes with the packet path read as v19's.
- **B2, `box/operator/remote_preflight.sh`:**
  - `:81` sets `p=$(readlink -e PATH) || p=$(sudo -n readlink -e PATH)`, replacing v18's `p="${fpath[$i]}"`.
  - `:82` adds `[[ "$p" == /* ]]`, so a missing path is refused.
  - `stat` and `df`, with their sudo fallbacks, now both get that canonical path.
  - `:72-74` comment.

## 3. Fail-first (MEASURED; `tests/out/run_final/ff_*.log` and `test_helper_cleanup.log`)

`tests/test_helper_cleanup.py` runs the real docker with the pinned image. It uses the packet's own launcher text and the
real shared watchdog. A docker wrapper labels every helper and can make one slow, make it ignore TERM, or make `docker rm`
a no-op or a failure. A case FAILS whenever a labelled container is still listed while the receipt says verified or the
marker exists, or when the watchdog skips its cleanup on a marker.

| case | v17 | v18 | v19 |
|---|---|---|---|
| H1 / H2 write test / tree copy outlive their 8-s client timeout | FAIL (helper left, verified) | OK | OK: exit 2, verified, 0 left |
| H3 as H1, `docker rm` a no-op | FAIL | **FAIL: exit 6 but receipt verified, marker present** | OK: exit 6, receipt false, no marker |
| H4 control | OK | OK | OK: exit 0, verified, 0 left |
| H5 Sol's case: TERM-ignoring helper, failing `docker rm`, then the watchdog | FAIL | **FAIL: receipt verified, marker; watchdog "cleanup already verified, no signal"** | OK: exit 6, receipt false, watchdog acts, its receipt false, no marker |
| H6 Sol's case: launcher KILLed while the helper runs, the watchdog alone | FAIL | **FAIL: watchdog receipt verified, helper still listed** | OK: the watchdog removes C2B (= the helper), verified, 0 left |
| H7 as H6, failing `docker rm` | FAIL | **FAIL: verified, helper listed** | OK: receipt false, no marker |
| summary line | `1/7 failed=H1,H2,H3,H5,H6,H7` | `3/7 failed=H3,H5,H6,H7` | `7/7` |
| B2 P1c Sol's case: real `/dev/shm` symlink as Docker root (200 GiB), link's own fs 6 GiB | OK (refused) | **FAIL: accepted** | OK: refused |

I stated the expected failing sets before running (in this test's docstring), and the runner's controls require exactly
those sets. P1c's other three real-device cases (200 GiB everywhere passes; a 40-GiB target is refused; a missing root is
refused) pass on v19. Every labelled container was force-removed afterwards and its absence checked (0 left).

## 4. Suites (MEASURED, `tests/out/run_final/`)

| suite | result |
|---|---|
| patch md5 / check_patch selftest / CLEAN / make_tree / base manifests | pass |
| fixtures_cpu / dryrun_probe_cpu / schema / device proof | 93/93 / OK 10/10 / 8/8 / IDENTICAL |
| fixtures_scorer / fixtures_stage2b | 126/126 / 115/115 |
| mutation_scorers | s3 74,327, 364 whitelisted PASS, **0 outside, 0 crashes**; s2 7,112, 214, **0, 0** |
| test_stage2b_arm / dryrun_flow / test_stop_plan / test_idle_guard | 14/14 / 29/29 / 29/29 / 105/105 |
| test_operator_paths | **35/35** (v18: 34; B5g-B5j replaced by one B5g; + P1c x4) |
| test_image_section / image_dryrun (real image, CPU) | 17/17 / 6/6 |
| **test_helper_cleanup** (real docker, real watchdog) | **7/7** (v18: 4) |
| qualify_offline --help / syntax (8 sh, 31 py) / ruff | pass |
| fail-first: v16's scorers, patch, tree md5, base list; one CUDA byte | all refused |
| fail-first `ff_b1_helpers_on_v17` / `ff_b2_disk_on_v17` | refused (`failed=H1,H2,H3,H5,H6,H7`; P1b Sol's v17 case) |
| **fail-first `ff_b1_on_v18` / `ff_b2_symlink_on_v18`** | **refused (`failed=H3,H5,H6,H7`; P1c Sol's v18 case)** |

The `ff_b1_session_on_v17` control is dropped: it tested v18's separate-name inspection, and v19's `session.py` is v17's.
MemAvailable was 15 GiB before every heavy suite.

## 5. Deadlines, cap, GPU-min: unchanged

- `stop_plan.py` is v17's bytes. Rows a-e are 78.25 to 84.67 GPU-min, and the last local command by S+5,170 is **86.17
  GPU-min**. Expected use is 21.4 to 32.4 GPU-min (CLAIMED, v17's estimate).
- Section 2a's worst case stays v18's 1,780 s (two `helper_gone` calls, inside `LAUNCH_WINDOW`; `test_stop_plan.py` C3b).
  `cleanup()` is v17's again, so v18's two cleanup-time checks are gone from the 120-s reserve.
- The preflight adds one `readlink` per path.

## 6. Remaining

- The tests do not exercise the helpers' inner `timeout` (cap - 5 s); Sol measured it in v18 (`A/inner_timeout.*`), and its
  code is unchanged.
- C2B is covered after stage 3 starts only through `s3_handoff_ok`'s daemon check before the CNAME switch. That is v17's
  code, unchanged; CLAIMED from the code path (`box/flow.sh:19-20`, `box/run_m0e.sh` `s3_handoff_ok` / `s3_run`).
- As before, a section 2a refusal ends before `batch_env.txt` is written. The session's inspection then fails closed (90),
  which `test_operator_paths.py` B5g covers.
- This PC's disk: 18-25 GB free during the build, used by other people's jobs (not touched). Both real-docker tests report a
  fixed 250 GiB free to the launcher's own disk checks and print the real value.
