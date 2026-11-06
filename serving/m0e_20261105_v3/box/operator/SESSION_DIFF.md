# Operator session for the M0e v3 job (stage 2b + stage 3): what changed against the gate start-2 session (NOT RUN)

Base: `h200/results/gate_ops_20261104T190317Z/session.py` (md5 86e8da6e37b18f4b5757d28f640b9298; it ran gate start 2 on
2026-11-04 19:54 UTC and stopped the VM at 20:02:08; its own SESSION_DIFF.md traces it back to the working realprobe2
recovery). `diff base session.py` shows 31 removed and 36 added lines in 22 hunks (MEASURED, `diff | grep -c`). Every edit
was made by a script asserting each occurrence count. The changes fall into two groups.

## 1. Renames and the start window (v1, unchanged)

| # | base | M0e |
|---|---|---|
| 1 | `stamp=ops.name.removeprefix('gate_ops_')` | `'m0e_ops_'` |
| 2 | fuse unit `gate-stop-<stamp>` | `m0e-stop-<stamp>` |
| 3 | result-dir pattern `h200/results/gate_<UTC>_<id>` (fetch, poll, discovery: 3 places) | `h200/results/m0e_<UTC>_<id>` |
| 4 | remote operator dir `$HOME/gate_ops_XXXXXX` (create, two cleanup assertions, regex) | `$HOME/m0e_ops_XXXXXX` |
| 5 | earliest start hard-coded to 2026-11-04 19:54:00 UTC | `paths.json` `earliest_utc`, which T3 sets only after Yannic's explicit GO; empty or malformed refuses (`NO_START_WINDOW_SET`) before any VM call |
| 6 | launcher `serving/m0_20261104_gate/box/detached.sh` | `serving/m0e_20261105_v3/box/detached.sh` (v2: `..._v2/...`) |
| 7 | cleanup inspection: container `gate_*`, scratch `/var/tmp/gate_weights_*` | `m0e_*`, `/var/tmp/m0e_weights_*` |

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
never-stopping fake vmctl, plus a hanging status. It also checks the wiring above in the source: 16/16 OK (MEASURED,
`tests/out/test_stop_plan.log`). No VM was used.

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

## Unchanged (inherited behaviour, the reason it is reused)

- Three local exclusive locks.
- HOLD_START copied and restored byte-for-byte on every path.
- The keeper and watchdog timers must be inactive and disabled.
- At least 3600 s since the last start attempt.
- A fresh eu-north1 H200 spot quote strictly under 3 USD/GPU-hour, used within 20 s.
- The independent systemd-user VM-stop fuse, armed BEFORE the start at S + 22 min.
- One start attempt.
- The elevated receiver `rsync -azR --rsync-path="sudo -n rsync" --files-from=<expanded SYNC_FILES>` for the root-owned
  `serving/` tree.
- Remote SHA256 of every synced file and the pins, before the launch.
- The presence-only token audit (`remote_preflight.sh`).
- Exactly one detached launch, within S + 5 min.
- Polls until S + 18 min, with an incremental pull at least every 60 s.
- The final exact-inventory fetch, then the cleanup inspection.
- Fetch before stop on every path.
- The fuse is disarmed only after STOPPED is observed.

## Preparation (T3, after the reviews and Yannic's GO; not done here)

A fresh `h200/results/m0e_ops_<UTC>/` holding:
- this directory's `session.py`, `stop_plan.py`, `remote_preflight.sh`, `host_memory.sh` and `check_pins.sh`;
- a `paths.json` from `paths.template.json`, with `earliest_utc` set;
- `sync_files.txt` (the exact expansion of `SYNC_FILES.txt`) and `local_sync_sha256.txt`.

`check_pins.sh` must print ALL_PINS_VERIFIED locally first.
