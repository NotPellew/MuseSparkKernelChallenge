# Operator session for the M0e v30 job (stage 2b, stage 3 with the v2e extension, on v2f, then the report-only memory part; the one-build patch rebased onto SGLang 297e54fd, v2f patch (v2e eaeb7407 + decode once for hot experts); judge image f832b5c3 pulled by the launcher; Sol's v17, v18 and v19 B1 / B2 fixed; every container start gated, default-deny records): what changed against the gate start-2 session (NOT RUN)

Base: `h200/results/gate_ops_20261104T190317Z/session.py` (md5 86e8da6e37b18f4b5757d28f640b9298; it ran gate start 2 on
2026-11-04 19:54 UTC and stopped the VM at 20:02:08; its own SESSION_DIFF.md traces it back to the working realprobe2
recovery). `diff base session.py` shows 31 removed and 54 added lines in 25 hunks for v4 (MEASURED 2026-11-06, `diff | grep -c`; v3's
were 31 / 38 / 23, which v3's copy of this file understated as 31 / 36 / 22). Every edit
was made by a script asserting each occurrence count. The changes fall into two groups.

## 1. Renames and the start window (v1, unchanged)

| # | base | M0e |
|---|---|---|
| 1 | `stamp=ops.name.removeprefix('gate_ops_')` | `'m0e_ops_'` |
| 2 | fuse unit `gate-stop-<stamp>` | `m0e-stop-<stamp>` |
| 3 | result-dir pattern `h200/results/gate_<UTC>_<id>` (fetch, poll, discovery: 3 places) | `h200/results/m0e_<UTC>_<id>` |
| 4 | remote operator dir `$HOME/gate_ops_XXXXXX` (create, two cleanup assertions, regex) | `$HOME/m0e_ops_XXXXXX` |
| 5 | earliest start hard-coded to 2026-11-04 19:54:00 UTC | `paths.json` `earliest_utc`, which T3 sets only after Yannic's explicit GO; empty or malformed refuses (`NO_START_WINDOW_SET`) before any VM call |
| 6 | launcher `serving/m0_20261104_gate/box/detached.sh` | `serving/m0e_20261109_v16/box/detached.sh` (v15: `serving/m0e_20261109_v15/...`, v14: `serving/m0e_20261109_v14/...`, v13: `serving/m0e_20261109_v13/...`, v12: `serving/m0e_20261105_v12/...`, v11: `..._v11/...`, v10: `..._v10/...`, v9: `..._v9/...`, v8: `..._v8/...`, v7: `..._v7/...`, v6: `..._v6/...`, v5: `..._v5/...`, v4: `..._v4/...`, v3: `..._v3/...`, v2: `..._v2/...`) |
| 7 | cleanup inspection: container `gate_*`, scratch `/var/tmp/gate_weights_*` | `m0e_*`, `/var/tmp/m0e_weights_*` (v4: the launcher's two exact names, section 4) |

## 2. The stop plan (v2, Sol R4 / Kimi 3.5)

All deadlines now come from `stop_plan.py` (copied beside `session.py`), with S = the price-gate epoch.

| # | base | M0e v2 |
|---|---|---|
| 8 | retries end by S+1200; a status read inside a retry had its own 30 s | `SP.retry_end`: 180 s per step, never past S+RECOVERY_END = 1140; the status read inside a retry is capped to what is left of the step |
| 9 | the launcher ran to its own launch + 16 min | the launch passes `--hard-end-epoch S+1050`; `run_m0e.sh` only lowers HARD_END with it, so a late launch still ends by S+1050 |
| 10 | host sampler end S+1200 | S+RECOVERY_END |
| 11 | one `vmctl stop` (180 s), then 12 status reads 5 s apart | `SP.stop_sequence`: attempt 1 at once (by S+1141; 120 s), status reads every 5 s (20 s each), attempt 2 if not STOPPED at min(attempt 1 + 130 s, S+1270), cut at S+1315 so it never overlaps the fuse, then status reads until STOPPED or S+1560 |
| 12 | nothing if STOPPED is never observed | `STOP_NOT_CONFIRMED` file + printed line: stop the VM from the Nebius console; the fuse is left as it is; HOLD_START is already restored |
| 13 | fuse at S+1320 with `timeout 180` stop, `timeout 60` status (literals) | the same values, read from `SP.FUSE_AT`, `SP.FUSE_STOP_TIMEOUT`, `SP.FUSE_STATUS_TIMEOUT` |
| 14 | poll loop to S+1080 (literal) | `SP.POLL_END` (same value) |

`tests/test_stop_plan.py` drives `stop_sequence` and `retry_end` with a fake clock and a slow, failing, raising and
never-stopping fake vmctl, plus a hanging status. It also checks the wiring above in the source (v2: 16/16; v4's count is in
`tests/out/RUN_STATUS.md`). No VM was used.

## 3. v3 (stage 2b before stage 3)

`session.py` differs from v2's in three lines (MEASURED, `diff`): the launcher path `m0e_20261105_v2` -> `m0e_20261105_v3`,
and one bounded `release_idle_flag` call (with its comment) after the final fetch and before the stop sequence. It hands
back the box's idle-shutdown flag that the launcher keeps fresh (`box/idle_guard.sh`; the box's idle check ignores
run.lock, see PREREG section 7). Every deadline moved through `stop_plan.py` alone: `STAGE2B_CAP = 3520 s`, the sum of the launcher's stage 2b
step caps (`tests/test_stop_plan.py` C3 recomputes it from `run_m0e.sh`), is added after the launch, and v2's offsets after
the box hard end are kept.

| deadline (from S) | v2 | v3 |
|---|---|---|
| `BOX_HARD_END` (`--hard-end-epoch`) | 1050 | 4570 |
| `POLL_END` | 1080 | 4600 |
| `RECOVERY_END` | 1140 | 4660 |
| `STOP2_AT` / `STOP_SESSION_END` | 1270 / 1315 | 4790 / 4835 |
| `FUSE_AT` (systemd-user fuse) | 1320 | 4840 |
| `CONFIRM_END` (stop watching) | 1560 | 5080 |

`SYNC_FILES.txt` adds the five pinned tiny_muse tools (`make_tiny.py`, `st_io.py`, `verify_tiny.py`, `launch_tiny.sh`,
`client.py`). `client.py` is uncommitted in the repo; the box refuses any bytes other than md5 9d00f2b1... (PINS_m0e.md5).
The launcher exits 20 when stage 2b fails; the session treats every exit code alike (fetch, then the stop sequence).

## 4. v4 (Sol's v3 harness review, B3-B5; NOT RUN)

| # | v3 | v4 |
|---|---|---|
| 15 | retries end by S+RECOVERY_END (4660); then the idle-flag release with a full 20-s timeout, so stop attempt 1 could start at S+4680 (Sol B4, reproduced: `tests/out/fail_first/B_B4_before.log` C10) | `SP.retry_end(..., SP.RELEASE_TIMEOUT)`: retries end by S+4640 and none starts with < 1 s left; the release is capped by `SP.release_timeout` to end by S+4660 and skipped at or after it, so attempt 1 starts by S+4661 (C10: at S+4660.0) |
| 16 | `stop_sequence` on a late entry: an unshortened 120-s stop at or after S+4835 (overlapping the fuse) and watching to max(S+5080, now + 20) | no session stop command at or after S+STOP_SESSION_END (4835), no status read starting < 1 s before S+CONFIRM_END (5080), each read capped to end by it, also on entry (F10-F12; the enclosing `cleanup()` driven with a fake clock: C10-C13) |
| 17 | cleanup inspection `n.startswith('m0e_')`: a stage 2b negative (receipt container `m0e2b_<pid>_<epoch>`) became operator error 90 (Sol B5) | the receipt's container must be the launcher's recorded one (`batch_env.txt`: `container_2b`, and `container` when stage 3 ran), names exactly `m0e2b_<digits>_<digits>` / `m0e_<digits>_<digits>`; both containers asked of the daemon; the launcher's exit code (e.g. 20) stays the session's (`tests/test_operator_paths.py` B5a-f) |
| 18 | the VM's live idle check never read | after SSH is up, before the sync: `sudo -n cat /usr/local/sbin/okc-idle-check` saved as `vm_idle_check.sh` + `vm_idle_check.json`; unless its normalized md5 is one of `SP.IDLE_CHECKS` (the yaml 20/15/90 or the creation-time 45/60 version) the session STOPS before the launch (B3r0-3) |

On the box (launcher, not the session): the idle guard starts its own expiry releaser with the flag (UNTIL + 900 s, its own
session, identity-bound; it also releases on SIGTERM, i.e. a guest shutdown before the expiry), and the early EXIT trap
starts the 900-s delayed release as cleanup does (`tests/test_idle_guard.py` B3a-f, S4, S5). The launcher path is
`m0e_20261105_v4` in `session.py` (two lines) and in `detached.sh` (v5: `m0e_20261105_v5`, section 5). `remote_preflight.sh` checks a separately mounted Docker data root for 5 GiB free (P1).

**What a test now backs (MEASURED on CPU, 2026-11-06; no VM):** the items above, on fake clocks, stub ssh/daemon and the
real idle-check scripts. **Not backed:** any live VM behaviour (the live idle script's bytes, real ssh timing, the cloud's
stop latency).

## 5. v5 (Kimi's v4 harness review; NOT RUN)

`session.py` differs from v4's only in its two launcher-path lines (`m0e_20261105_v4` -> `m0e_20261105_v5`); `stop_plan.py`,
`remote_preflight.sh`, the deadlines, the release reserve and the fuse are v4's bytes. On the box, `idle_guard.sh start` is
now transactional (owner id, then the expiry releaser, verified running, then state and flag; any failure rolls back at
once), so a refused acquisition leaves no flag for the session's release to miss (`tests/test_idle_guard.py` B3g-k).

## 6. v6 (Kimi's narrow re-check of v5; NOT RUN)

`session.py` differs from v5's only in its two launcher-path lines (`m0e_20261105_v5` -> `m0e_20261105_v6`); `stop_plan.py`,
`remote_preflight.sh`, the deadlines, the release reserve and the fuse are v5's (= v4's) bytes. On the box, `idle_guard.sh`
refuses a symlinked or non-regular FLAG/STATE/OWNER before any write, reads the owner id back before starting its releaser,
releases in checked steps (flag, STATE, OWNER) and keeps its owner and releaser while STATE survives a rollback; the
releaser retries a failed release every 60 s (`tests/test_idle_guard.py` B3l-p).

**After the stop sequence** the session runs up to three local commands, each with the default 30-s timeout: the fuse
disarm (only when STOPPED was observed) and two systemd timer checks (`session.py` cleanup). The session's last command
therefore ends by S+5,080 + 90 = S+5,170 at most (86.17 min, arithmetic); Kimi measured S+5,169.2 (86.153 min) with
hanging commands, reproduced on v6 (`tests/out/kimi_scripts/on_v6/post_watch_audit.json`). These are PC-side commands, not
VM work. No deadline changed.

## 7. v7 (Yannic's decisions A and B, 2026-11-08; NOT RUN)

`session.py` differs from v6's only in its paths (`m0e_20261105_v6` -> `m0e_20261105_v7`) and in the one idle-flag release
call of its cleanup. That call is now `python3 -I <remote>/serving/m0e_20261105_v7/box/idle_guard.py release
<remote>/<results dir>`: the minimal guard deletes the flag only if it is still the inode its start record (in the results
dir) names. The call has the same cap and clip as before (`SP.release_timeout`: at most 20 s, ending by S+4,660, none at
or after it). It is also skipped when no results dir is known (`RELEASE_SKIPPED_NO_RESULTS_DIR`). When it is skipped or
fails, the flag stays on the box and the stop sequence, the fuse and `STOP_NOT_CONFIRMED` cover it, exactly as before.
There is no expiry releaser on the box any more.

`stop_plan.py`'s code is v6's (= v4's); one comment and one docstring now name the v7 guard. `remote_preflight.sh` and
`host_memory.sh` are v6's bytes. No deadline, cap, the fuse, the price gate or the idle-script receipt changed.
`tests/test_stop_plan.py` recognises the new release command (its only change besides the paths), and its 27 cases
still drive the real cleanup.

## 8. v8 (Yannic's decision D, 2026-11-08; NOT RUN)

`session.py` differs from v7's only in its paths (`m0e_20261105_v7` -> `m0e_20261105_v8`). Decision D lives in the box's
guard alone (`box/idle_guard.py start`): no new session step, no new call. A stale flag the guard deletes is logged in the
results dir (`idle_guard_stale.json` and a plain line in `idle_guard.log`), which the session's fetch brings back with the
rest of the results; it is never a verdict input. Every deadline, cap, the fuse, the price gate and the idle-script receipt
are v7's.

## 9. v9 (Sol's narrow re-check of v8, FIX FIRST, 2026-11-08; NOT RUN)

`session.py` differs from v8's only in its paths (`m0e_20261105_v8` -> `m0e_20261105_v9`; `tools/seal_v9.py` refuses
otherwise). The two guard fixes (findings 1 and 2: decision D's moves are no-replace `renameat2` moves into a private
directory) live in the box's guard alone (`box/idle_guard.py start`), and the stage 2b fix (finding 3: sealed limits)
in the box's scorer alone (`box/stage2b_score.py`): no new session step, no new call. The stale-flag log's
`moved_aside_as` becomes `private_dir`, `private_dir_left` and `move`; it is still never a verdict input. Every deadline, cap, the fuse, the
price gate and the idle-script receipt are v8's (= v7's).

## 10. v10 (Yannic's decision E, 2026-11-08; NOT RUN)

`session.py` differs from v9's only in its paths (`m0e_20261105_v9` -> `m0e_20261105_v10`; `tools/seal_v10.py` refuses
otherwise). Decision E (nothing but this job writes in `~/okc_dev` during a session) makes decision D a plain unlink in
the box's guard (`box/idle_guard.py start`): no new session step, no new call. The stale-flag log drops v9's
`private_dir`, `private_dir_left` and `move`; it is still never a verdict input. The session's one release call is
unchanged; decision E also covers its lstat-then-unlink window (v7's R6). Every deadline, cap, the fuse, the price gate
and the idle-script receipt are v9's (= v7's).

## 11. v11 (Sol's re-check of v10, one fix within decision E, 2026-11-08; NOT RUN)

`session.py` differs from v10's only in its paths (`m0e_20261105_v10` -> `m0e_20261105_v11`; `tools/seal_v11.py` refuses
otherwise). The fix (a strict btime parser, and no unexpected error escaping decision D) lives in the box's guard alone
(`box/idle_guard.py start`): no new session step, no new call. Every deadline, cap, the fuse, the price gate and the
idle-script receipt are v10's. The session's last local command ends by S+5,170 s = 86.167 min at most (arithmetic
ceiling); 86.153 min is one measured scenario (Kimi's fake-clock audit), not the bound.

## 12. v12 (Sol's re-check of v11: an exact btime byte grammar, 2026-11-08; NOT RUN)

`session.py` differs from v11's only in its paths (`m0e_20261105_v11` -> `m0e_20261105_v12`; `tools/seal_v12.py` refuses
otherwise). The fix (`/proc/stat` split only on `b"\n"`, exactly one `btime` candidate fullmatching `rb"btime [0-9]{1,20}"`)
lives in the box's guard alone (`box/idle_guard.py start`): no new session step, no new call. Every deadline, cap, the
fuse, the price gate and the idle-script receipt are v11's.

## 13. v13 (the re-pin to the one-build patch 1f448599, 2026-11-09; NOT RUN)

`session.py` differs from v12's only in its paths (`serving/m0e_20261105_v12` -> `serving/m0e_20261109_v13`;
`tools/seal_v13.py` refuses otherwise): no new session step, no new call, every deadline, cap, the fuse, the price gate
and the idle-script receipt are v12's. The box job changes (one build, no Part A, no finalizer) live in the launcher, the
probe and the scorers (PREREG section 5). The two lessons of the v12 session's preparation are now required steps
(Preparation, below).

## 14. v14 (the re-pin to the one-build patch 8c74d628 with the restored self-test calls, 2026-11-09; NOT RUN)

`session.py` differs from v13's only in its paths (`serving/m0e_20261109_v13` -> `serving/m0e_20261109_v14`;
`tools/seal_v14.py` refuses otherwise): no new session step, no new call, every deadline, cap, the fuse, the price gate
and the idle-script receipt are v13's (= v12's). The box job changes (the 32 x 32-row calls and two iso1024 runs per
item, judged by the main bounds) live in the probe and the scorers (PREREG section 5); the launcher changes only its
CUDA pin and comments. v13's two required preparation steps stay required (Preparation, below). v13 was superseded
before any start.

**v14 report-only addition: removed in v16** (decision F). v14 added a sync line for the companion's 8 test files and
pinned them; v16 has neither: `SYNC_FILES.txt` is v13's again, and no companion file is pinned or synced.

## 15. v15 (the fix round for Sol's re-check of v14, 2026-11-09; NOT RUN)

Superseded before any start. Its operator side was v14's; its report-only fixes were found FIX FIRST again by Sol
(`serving/m0e_20261109_v15/REVIEW_v15_sol.md`).

## 16. v16 (decision F: stages 2b + 3 only, 2026-11-09; NOT RUN)

- **`session.py`** differs from v14's only in its paths (`serving/m0e_20261109_v14` -> `serving/m0e_20261109_v16`;
  `tools/seal_v16.py` refuses otherwise): no new session step, no new call, every deadline, cap, the fuse, the price gate
  and the idle-script receipt are v14's (= v12's).
- **`SYNC_FILES.txt`** is v13's (no companion line).
- **The job** runs stages 2b and 3 only (PREREG header and section 10).
- **v13's two required preparation steps** stay required (Preparation, below), now for this packet's sync list only.
- **The report-only work** is a separate job on its own start, with its own operator session
  (`REPORT_ONLY_JOB_PLAN.md`). It shares no ops dir or results dir with this one.

## 17. v17 (base 297e54fd, image f832b5c3, patch 79ee7d9d; Yannic's 900-s health cap, 2026-11-10 19:14 UTC; NOT RUN)

- **`session.py`** differs from v16's only in its paths (`serving/m0e_20261109_v16` -> `serving/m0e_20261110_v17`, two
  lines: the idle-flag release and the launch). No new session step or call.
- **`stop_plan.py`:** every deadline is v16's number. One constant is renamed, `STAGE2B_CAP` -> `LAUNCH_WINDOW` (3,520 s
  both): it is now the launcher's window for the image pull, the base tree and stage 2b together (PREREG section 0).
- **The image pull happens in the launcher** (`run_m0e.sh` section 2a), after the launch, inside the box hard end: the
  session's 300-s launch cutoff and its pre-launch steps are unchanged. The results dir and `results_path` exist before
  the pull, so the incremental fetch every 60 s also carries `00_image/pull.log`. A pull refused or past its cap ends
  the launcher with exit 2, and the session fetches and stops as for any exit.
- **`remote_preflight.sh`:** the token audit reads the image's environment from the packet's content-addressed config
  (`manifest/image/config_f3a303d4.json`, its sha256 checked); the image may be absent (its Id or
  `IMAGE_ABSENT_THE_LAUNCHER_PULLS_IT` is printed); it runs no container any more (the container write test runs in the
  launcher after the pull); /var/tmp needs 100 GiB (v16: 50 GB); a separate Docker data root needs 45 GiB (v16: 5 GiB).
- **`check_pins.template.sh`:** the packet paths; the `serving/sglang` base-list check is removed (no longer an input).
- **`SYNC_FILES.txt`:** no `serving/sglang/python/sglang/` (about 6,000 files fewer) and no `realprobe.py`; adds
  `serving/tools/tiny_muse_297e54fd/{make_tiny.py, st_io.py, verify_tiny.py, launch_tiny.sh, ref/}`; keeps
  `serving/tools/tiny_muse/client.py`.
- **`DECISIONS.log.t3`** is T3's log, outside the seal: leave it out of `sync_files.txt` (the box never reads it), so a
  later entry cannot break the sync verification.
- **Preparation:** v13's two required steps stay required, now for v17's sync list.

## 18. v18 (Sol's v17 QA, B1 and B2, 2026-11-10; NOT RUN)

- **`session.py`:** its post-run cleanup inspection (`batch_cleanup_inspection`) also reads `batch_env.txt`'s
  `container_2a_write` / `container_2a_tree` (the launcher's section 2a helpers), requires their exact scheme
  (`m0e2aw_` / `m0e2at_<launcher pid>_<epoch>`, the stage 2b container's pid) and their absence from the daemon. One still
  listed, or a record without them, is `CLEANUP_NOT_VERIFIED`: the exception path (operator_error, exit 90), then HOLD_START
  restored and the VM stopped. Otherwise v17's code (and the packet path).
- **`remote_preflight.sh`:** the disk floors are one block (`# >>> disk floors`): every filesystem must hold the sum of the
  floors of the paths on it (/var/tmp 100 GiB, repo 5, /tmp 5, Docker's data root 45). The VM's one filesystem needs 155 GiB.
- **No session deadline, step or call changes** (`stop_plan.py` is v17's bytes).

## 19. v19 (Sol's v18 re-check, B1 and B2, 2026-11-10; NOT RUN)

- **`session.py`:** v18's helper-name inspection (section 18, first item) is removed again. The launcher's section 2a
  helpers now run under the stage 2b container's own name (`container_2b`), which v17's inspection, kept, already asks the
  daemon about; `session.py` is v17's bytes apart from the packet path.
- **`remote_preflight.sh`:** the disk-floor block canonicalizes each path once (`readlink -e`, with `sudo -n readlink -e`
  as the fallback; a missing path is refused) and gives that one path to both `stat` and `df`. Floors and sums are v18's.
- **No session deadline, step or call changes** (`stop_plan.py` is v17's bytes).

## 20. v20 (Sol's v19 re-check, B1, 2026-11-11; NOT RUN)

- **No session change.** The launcher's create gate (PREREG section 0) ends a timed-out or killed helper with an
  unverified receipt and exit 6, before `batch_env.txt` exists; the session's existing inspection then fails closed
  (operator_error, exit 90), then HOLD_START restored and the VM stopped. `session.py` and `remote_preflight.sh` are v19's
  bytes (packet path aside); `stop_plan.py` is v17's.

## 21. v21 (the create rule for every container start, 2026-11-11; NOT RUN)

- **No session change.** The launcher's create gate now covers stage 2b's and stage 3's container starts too (PREREG
  section 0). An unresolved start ends with an unverified receipt and exit 6. The session's `finally` restores HOLD_START
  and stops the VM on every path. Its inspection reports 90 (CLEANUP_NOT_VERIFIED) when a container is still listed or
  the record is incomplete; otherwise the session keeps the launcher's 6. `session.py` and `remote_preflight.sh` are
  v20's bytes (packet path aside); `stop_plan.py` is v17's.

## 22. v22 (Sol's v21 re-check, B1, and the sync list, 2026-11-11; NOT RUN)

- **`SYNC_FILES.txt`:** the whole-packet line is replaced by the packet's top-level files, `box/`, `manifest/`,
  `offline/`, `tools/` and the 16 `tests/*` files one by one, so the generated `tests/out/` outputs are no longer synced
  (nothing on the VM reads them). The operator's expansion (directories = everything under them) is unchanged. The packet
  lines expand to exactly `MD5SUMS_m0e`'s files plus `MD5SUMS_m0e` and `REPORT.md`, which the seal checks.
- **No session code change.** The launcher's create gate is default-deny (PREREG section 0); `session.py`,
  `remote_preflight.sh` and `stop_plan.py` are v21's bytes (packet path aside).

## 23. v23 (v22's CLEAN job re-pinned to the v2 patch, 2026-11-11; NOT RUN)

- **No session change.** Only the patch and its pins change (PREREG section 0); `session.py`, `remote_preflight.sh`,
  `stop_plan.py`, `SYNC_FILES.txt` and every other operator file are v22's bytes (packet path aside). The operator's
  `check_pins.sh` takes v23's three seal md5s from REPORT.md as before.

## 24. v24 (v23 re-pinned to the v2d patch, the 60-GPU-min budget and the memory part, 2026-11-13; NOT RUN)

- **No session code change.** `session.py`, `remote_preflight.sh`, `check_pins.template.sh` and the other operator files
  are v23's bytes (packet path aside). `session.py` reads every deadline from `stop_plan.py`, so they move with it.
- **The deadlines move** (`stop_plan.py`: LAUNCH_WINDOW 1890, was 3520; Yannic's cap of 60 GPU-min for this start, 2026-11-13).
  Every offset after the box hard end is v2's, as before:
  - box hard end S+2940;
  - polls until S+2970;
  - recovery by S+3030;
  - stop attempt 1 by S+3031, attempt 2 by S+3160, cut at S+3205;
  - the fuse at S+3210 (53.5 min);
  - watching ends at S+3450 (57.5 min); the session's last local command by S+3540 (59.0 min).

  The numbers in "Unchanged" below are v3-v23's; v24's are these.
- **The launcher runs longer only inside stage 3's own 960-s window**: the memory part follows Part B and ends by stage
  3's STAGE_END - 180 (`box/run_m0e.sh` mem_part). The session sees one more results subdirectory, `60_memory/`, which the
  final exact-inventory fetch brings back like the rest. The launcher's exit code is still `verdicts.py`'s.
- **`SYNC_FILES.txt`** lists the four new test files. The memory part's box files (`box/mem_probe.py`,
  `box/mem_report.py`, `manifest/fetch_plan_mem.json`, `manifest/v2c_patch.diff`, `manifest/tree_v2c.md5`) are under the
  directories it already syncs, and they are in `PINS_m0e.md5`, so the box's pins check covers them.
- The operator's `check_pins.sh` takes v24's three seal md5s from REPORT.md, as before.

## 26. v26 (v25 re-pinned to the v2e patch, plus the stage 3 extension, 2026-11-14; NOT RUN)

- **No session code change.** `session.py`, `remote_preflight.sh`, `check_pins.template.sh` and the other operator files
  are v25's bytes (packet path aside). `session.py` reads every deadline from `stop_plan.py`.
- **The deadlines are v24's numbers** (`stop_plan.py`: S3_WINDOW 1,500, LAUNCH_WINDOW 1,350; BOX_HARD_END = 90 + 1,350 +
  1,500 = 2,940, as v24's 1,050 + 1,890): the fuse at S+3,210, watching ends at S+3,450, the last local command by
  S+3,540 (59.0 GPU-min); Yannic's cap for v2e is set at his GO (PREREG section 0: 60 GPU-min).
- **The image must already be on the VM** (IMG_PULL 120 s): the operator prep should confirm it is present (it was in
  v23's and v25's runs). Absent, the launcher exits 2 before any GPU work: a lost start, not a verdict.
- **The results dir gains `50_v2e/`** (the extension's records, P4 logs, an nsys report of a few MB), which the final
  exact-inventory fetch brings back like the rest. The launcher's exit code is still `verdicts.py`'s; stage 3 now
  includes the extension (PREREG section 0.X).
- **`SYNC_FILES.txt`** lists the extension's tests and `dev/research/timing_table/tools/p4_validity.py`, which the box's
  scorer imports. The extension's box files (`box/v2e_probe.py`, `box/v2e_score.py`, `manifest/fetch_plan_ext.json`,
  `manifest/items_ext.json`) are under the directories it already syncs, and they are in `PINS_m0e.md5`.
- The operator's `check_pins.sh` takes v26's three seal md5s from REPORT.md, as before.

## 27. v27 (v26 plus the fixes of Sol's v26 QA, B1-B4, 2026-11-14; NOT RUN)

- **No session code change.** Every operator file is v26's bytes (packet path aside); the deadlines, the stop plan and
  the budget are v26's (59.0 GPU-min worst case, cap 60). v26's operator prep `h200/results/m0e_ops_20261114T153245Z` is
  not used: a new prep is made for v27's sealed bytes.
- **The image (Sol's v26 NOTE N1, worded precisely):** a missing image triggers one bounded pull of at most 120 s; only if
  that pull fails or times out does the launcher exit 2, before any GPU work (a lost start, not a verdict). The operator
  prep confirms the image is present on the VM before the start, as it was in v23's and v25's runs.
- **The results dir** is v26's layout. `50_v2e/nsys/run/v2e.nsys-rep` and the `v2e.sqlite` beside it are retained for the
  post-run per-operation reader (Sol's v26 NOTE N2; each far below the fetch's 200,000,000-B per-file cap).
- The operator's `check_pins.sh` takes v27's three seal md5s from REPORT.md, as before.

## 28. v28 (v27 plus the stock-path JIT warm-up and the E-D fix, 2026-11-16; NOT RUN)

- **No session code change.** Every operator file is v27's bytes (packet path aside); the deadlines, the stop plan and the
  budget are v27's (59.0 GPU-min worst case, cap 60). v27's operator prep is not used: a new prep is made for v28's sealed
  bytes.
- **The results dir gains** `50_v2e/jit/` and `50_v2e/jit_forced/` (report only: each JIT build and forward with its
  seconds), fetched with the rest. The container's `/tmp/v2e_jit` (the extension's JIT cache) goes with the container at
  cleanup, as `/tmp/v2e_work` does.
- The operator's `check_pins.sh` takes v28's three seal md5s from REPORT.md, as before.

## 29. v29 (v28 re-pinned to v2f, with the stop-rule harness repairs and v2f's rules, 2026-11-16; NOT RUN)

- **No session code change.** Every operator file is v28's bytes, apart from the packet path. The deadlines, the stop plan
  and the budget are v28's: 59.0 GPU-min worst case, cap 60. v28's operator prep is not used: a new prep is made for v29's
  sealed bytes.
- **The results dir gains** `50_v2e/jit_fast/`, report only: the fast layer's build (v2f's Triton decoder and GEMMs) and
  its forwards, with their seconds. It is fetched with the rest.
- The container's `/tmp/v2e_triton` (the extension's Triton cache) goes with the container at cleanup, as `/tmp/v2e_jit`
  and `/tmp/v2e_work` do.
- The operator's `check_pins.sh` takes v29's three seal md5s from REPORT.md, as before.
- The sync list (`SYNC_FILES.txt`) gains `tests/v28_ybuf_cases.json`, the scorer fixtures' copy of v28's 16 cases, so that
  it still expands to exactly the sealed files.

## 30. v30 (v29 plus the fix of Sol's v29 B1: Q-S1 on the rule shapes only, 2026-11-16; NOT RUN)

- **No session code change.** Every operator file is v29's bytes, apart from the packet path. The deadlines, the stop plan,
  the budget (59.0 GPU-min worst case, cap 60) and the results dir layout are v29's.
- v29's operator prep is not used: a new prep is made for v30's sealed bytes, and `check_pins.sh` takes v30's three seal
  md5s from REPORT.md.

## Unchanged (inherited behaviour, the reason it is reused)

- Three local exclusive locks.
- HOLD_START copied and restored byte-for-byte on every path.
- The keeper and watchdog timers must be inactive and disabled.
- At least 3600 s since the last start attempt.
- A fresh eu-north1 H200 spot quote strictly under 3 USD/GPU-hour, used within 20 s.
- The independent systemd-user VM-stop fuse, armed BEFORE the start (v2: S + 22 min; v3 and v4: S+FUSE_AT = S+4840,
  80.7 min; stop timeout 180 s, then a 60-s status read).
- One start attempt.
- The elevated receiver `rsync -azR --rsync-path="sudo -n rsync" --files-from=<expanded SYNC_FILES>` for the root-owned
  `serving/` tree.
- Remote SHA256 of every synced file and the pins, before the launch.
- The presence-only token audit (`remote_preflight.sh`).
- Exactly one detached launch, within S + 5 min.
- Polls until S+POLL_END (v2: S + 18 min; v3 and v4: S+4600, 76.7 min), with an incremental pull at least every 60 s.
- Recovery (fetch, remote operator cleanup) by S+RECOVERY_END = S+4660 (77.7 min); v4: retries by S+4640, the release by
  S+4660. Stop attempt 1 by S+4661 (120 s), attempt 2 by S+4790 cut at S+4835, watching ends at S+5080 (84.7 min).
- The final exact-inventory fetch, then the cleanup inspection.
- Fetch before stop on every path.
- The fuse is disarmed only after STOPPED is observed.

## Preparation (T3, after the reviews and Yannic's GO; not done here)

A fresh `h200/results/m0e_ops_<UTC>/` holding:
- this directory's `session.py`, `stop_plan.py`, `remote_preflight.sh`, `host_memory.sh` and `check_pins.sh`;
- a `paths.json` from `paths.template.json`, with `earliest_utc` set;
- `sync_files.txt` (the exact expansion of `SYNC_FILES.txt`) and `local_sync_sha256.txt`.

`check_pins.sh` must print ALL_PINS_VERIFIED locally first.

**Required steps, added in v13 and kept in v14 and v16 to v30 (the two operator-prep lessons of the v12 session, 2026-11-08; T3 does them, each with
its receipt in the ops dir, before the session starts):**
1. **Permissions of everything synced.** Every file in `sync_files.txt` must have o+r, and every repo-relative parent
   directory of every synced path, up to the repo root, must have o+rx (the lesson T3 relayed from the v12 session's
   preparation: a synced file or directory without them could not be read by the job). Receipt: the list of every synced file with its
   mode and every parent directory with its mode, and an empty "missing permission" list. Fix with `chmod o+r` /
   `chmod o+rx` on the PC (no content change; the md5 pins stay), then re-run `check_pins.sh`.
2. **The local results dir and every local write path.** Create the empty local results dir that `paths.json` names in
   `results` (`h200/results/m0e_<UTCSTAMP>/`) before the start, and audit every local path the session writes: the
   ops dir and its receipts, the results dir, the fetch-back destination, and any lock or log file `session.py` names
   (for example `/tmp/okc_devbox_ensure.lock` and the `h200/results/.*.lock` files). Each must exist or be creatable by
   the session's user, with enough free space. Receipt: the list of those paths with existence, owner, mode and free
   space. A missing or unwritable path stops the preparation, not the session.

