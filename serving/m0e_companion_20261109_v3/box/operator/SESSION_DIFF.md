# Operator session for the M0e v16 job (stage 2b + stage 3 only, one-build patch 8c74d628 with the restored self-test calls; decision F): what changed against the gate start-2 session (NOT RUN)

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
| 6 | launcher `serving/m0_20261104_gate/box/detached.sh` | `serving/m0e_companion_20261109_v3/box/detached.sh` (v15: `serving/m0e_20261109_v15/...`, v14: `serving/m0e_20261109_v14/...`, v13: `serving/m0e_20261109_v13/...`, v12: `serving/m0e_20261105_v12/...`, v11: `..._v11/...`, v10: `..._v10/...`, v9: `..._v9/...`, v8: `..._v8/...`, v7: `..._v7/...`, v6: `..._v6/...`, v5: `..._v5/...`, v4: `..._v4/...`, v3: `..._v3/...`, v2: `..._v2/...`) |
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

- **`session.py`** differs from v14's only in its paths (`serving/m0e_20261109_v14` -> `serving/m0e_companion_20261109_v3`;
  `tools/seal_v16.py` refuses otherwise): no new session step, no new call, every deadline, cap, the fuse, the price gate
  and the idle-script receipt are v14's (= v12's).
- **`SYNC_FILES.txt`** is v13's (no companion line).
- **The job** runs stages 2b and 3 only (PREREG header and section 10).
- **v13's two required preparation steps** stay required (Preparation, below), now for this packet's sync list only.
- **The report-only work** is a separate job on its own start, with its own operator session
  (`REPORT_ONLY_JOB_PLAN.md`). It shares no ops dir or results dir with this one.

## 17. The companion job (Yannic's decision G, 2026-11-09; NOT RUN)

This packet is v16 with its stage step replaced by the companion GPU test (PREREG_m0e.md section 1). On the operator side:
- **`session.py`, `SYNC_FILES.txt`, `check_pins.template.sh`, `paths.template.json`, `remote_preflight.sh` and
  `host_memory.sh`** are v16's bytes. The packet path `serving/m0e_20261109_v16` reads `serving/m0e_companion_20261109_v3`;
  `tools/seal_companion.py` refuses otherwise. So there is no new session step and no new call, and the fuse, the price
  gate and the idle-script receipt are v16's.
- **`stop_plan.py`** changes only its stage constant: `COMP_CAP = 1050` and `BOX_HARD_END = 90 + COMP_CAP = 1140` replace
  `STAGE2B_CAP = 3520` and `BOX_HARD_END = 1050 + STAGE2B_CAP = 4570`. Every offset after it is v16's. The session's
  deadlines become:
  - poll S+1170;
  - recovery S+1230 (retries by S+1210, the release by S+1230);
  - stop attempt 1 by S+1231, attempt 2 by S+1360, cut at S+1405;
  - the fuse at S+1410 (23.5 min);
  - watching ends S+1650 (27.5 min); the last local command by S+1740 (29.0 min).
- **The same name schemes as v16:** ops dirs `h200/results/m0e_ops_<UTC>`, results `h200/results/m0e_<UTC>_<id>`, the
  fuse unit `m0e-stop-<utc>`. The cleanup inspection reads `container_2b` (reserved by the launcher, never started, and
  verified absent) and `container` (the companion's container).
- **The sync** carries this packet's directory. v16's extra lines (the realprobe box files and manifest, `gate_lib.py`,
  the tiny-model tools) are synced unused: the launcher pins only what it reads (PREREG section 3).
- **The preparation** (below) is v16's, with v13's two required steps, for this packet's sync list.
- **After the final fetch**, T3 runs `tools/desk_companion.py` on the PC (PREREG section 4). It is not a session step.

## 18. Companion v2: the session's process lifetimes (Sol's re-check of companion v1, findings 2 and 3; NOT RUN)

Both gaps are inherited from v16 and fixed here only. v16 already ran and is not edited. Any future main job must take the
same fix. `session.py` is v16's text plus four hunks in two regions (`tools/seal_companion.py` refuses any other difference):
- **The command wrapper** (`cmd()`, finding 2). Every operator command runs in its own session and process group, with a
  unique environment token, through `run_group()`.
  - On its timeout, and on an interruption (the session's signal handler raising), the group gets TERM, then a grace of
    min(2 s, a quarter of what is left), then KILL.
  - Then every process still in the command's session, or still carrying its token, is killed and checked again.
  - All of this ends inside the command's own timeout: the command itself gets at most its timeout minus
    min(4 s, a quarter of it), and the rest is for the kill.
  - After a normal exit, a process still carrying the token is killed the same way.
  - A process found after its command ended is logged as a finding, `OPERATOR_COMMAND_SURVIVORS`.
  - The callers' absolute deadlines (`stop_plan.py`) are unchanged: each still passes the time left to its deadline as the
    command's timeout.
  - The stated residual: a descendant that leaves the session AND empties its environment (`setsid env -i`) cannot be
    found. The wrapper still returns by its deadline (`tests/test_operator_procs.py` P5).
- **The fuse** (finding 3). `emergency_stop.sh` runs each call through `fuse_call TERM_AT KILL_AT`: the call in its own
  session, TERM to its whole group at TERM_AT, KILL at KILL_AT, then whatever of the group outlives its leader.
  - Stop: 170 / 180 s. Status: 55 / 60 s. These are the stop plan's FUSE_STOP_TIMEOUT and FUSE_STATUS_TIMEOUT, so the
    status call always runs and CONFIRM_END = FUSE_AT + 240 still bounds the fuse.
  - GNU timeout's group handling is not relied on: the PC's `timeout` (uutils coreutils 0.10.0, MEASURED) KILLs only its
    direct child at `--kill-after`.
  - The fuse is armed exactly as before: the same `systemd-run` call, before the start.

## 19. Companion v3: one cgroup per command (T3 decision B, after Sol's re-check of companion v2; NOT RUN)

v2's process-group helpers and environment marker (section 18) are gone, replaced by systemd's own containment.
`session.py` is v16's text with changes only inside three regions; `tools/seal_companion.py` refuses any other difference.
- **The command runner.** Every operator command runs as `systemd-run --user --scope --collect --slice=app.slice
  --unit=m0e-op-<stamp>-<n>`: a transient scope with an exact name, i.e. its own cgroup.
  - Every descendant stays in that cgroup, whatever it does with its session, its process group or its environment.
  - The scope has `RuntimeMaxSec` = timeout minus half the kill reserve, and `TimeoutStopSec` = a quarter of the
    reserve, so systemd ends it inside the command's own deadline even when this session dies or hangs.
  - On the deadline, or an interruption: TERM to the scope (`systemctl --user kill`), a short grace, then `cgroup.kill`.
    The kernel ends every member at once. The code signals no PID except its own unreaped child.
  - After a normal exit, whatever is left in the scope is killed the same way and logged.
  - The cgroup is then verified empty or gone (`cgroup.events`). A populated cgroup at the deadline, or anything found
    after a command exited, is the finding `OPERATOR_COMMAND_SURVIVORS`.
  - SIGINT / SIGTERM are held (signal mask) while a scope is cleaned, and delivered after it.
  - A command whose scope was not created, i.e. systemd-run's "Running as unit: <name>" line is missing, never ran:
    rc 125 and `OPERATOR_COMMAND_NOT_CONTAINED`.
- **The cleanup.** v16's `cleanup()` steps are split, statement for statement (AST-checked), into `cleanup_recover`
  (fetch, remote operator dir, idle-flag release), `cleanup_hold` (HOLD_START) and `cleanup_stop` (the stop sequence,
  the final state, the fuse disarm, the timer checks).
  - The new `cleanup()` first makes SIGTERM / SIGINT record an `INTERRUPT_DEFERRED` event instead of raising. Every step
    is bounded by its own deadline.
  - It then runs the recovery, and in `finally` the HOLD restore and, in an inner `finally`, the stop sequence: so an
    interruption or a failing recovery step can no longer skip the stop.
- **The fuse.** Its own timer unit and `systemd-run` call, armed before the start, are unchanged. Each call now runs as
  `fuse_call BOUND NAME`, in its own scope `m0e-fuse-<stamp>-stop` / `-status`, with `RuntimeMaxSec` = BOUND - 5 s and
  `TimeoutStopSec` = 2 s.
  - Whatever is left after the call returns is killed through the unit, and the scope is checked.
  - The bounds are the stop plan's: stop 180 s, status 60 s.
  - If the user manager does not answer, the call runs under `timeout(1)` instead, still within BOUND. Stated residual of
    that degraded path: the PC's timeout (uutils 0.10.0) KILLs only its direct child.
- **Unchanged:** the deadlines (`stop_plan.py`) and every other session step.
- **Any future main job** must take this runner, the cleanup split and the scoped fuse.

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

**Required steps, added in v13 and kept in v14 and v16 (the two operator-prep lessons of the v12 session, 2026-11-08; T3 does them, each with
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

