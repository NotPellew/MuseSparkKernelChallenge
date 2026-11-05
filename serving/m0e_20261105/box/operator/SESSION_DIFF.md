# Operator session for the M0e smoke test: what changed against the gate start-2 session (NOT RUN)

Base: `h200/results/gate_ops_20261104T190317Z/session.py` (the session that ran gate start 2 on 2026-11-04 19:54 UTC and
stopped the VM at 20:02:08; its own SESSION_DIFF.md traces it back to the working realprobe2 recovery). `session.py` here
is that file with exactly these replacements (12 occurrences, `diff` shows 15 changed lines; produced by a script that
asserts each occurrence count):

| # | base | M0e |
|---|---|---|
| 1 | `stamp=ops.name.removeprefix('gate_ops_')` | `'m0e_ops_'` |
| 2 | fuse unit `gate-stop-<stamp>` | `m0e-stop-<stamp>` |
| 3 | result-dir pattern `h200/results/gate_<UTC>_<id>` (fetch, poll, discovery: 3 places) | `h200/results/m0e_<UTC>_<id>` |
| 4 | remote operator dir `$HOME/gate_ops_XXXXXX` (create, two cleanup assertions, regex) | `$HOME/m0e_ops_XXXXXX` |
| 5 | earliest start hard-coded to 2026-11-04 19:54:00 UTC | `paths.json` `earliest_utc`, which T3 sets only after Yannic's explicit GO; empty or malformed refuses (`NO_START_WINDOW_SET`) before any VM call |
| 6 | launcher `serving/m0_20261104_gate/box/detached.sh` | `serving/m0e_20261105/box/detached.sh` |
| 7 | cleanup inspection: container `gate_*`, scratch `/var/tmp/gate_weights_*` | `m0e_*`, `/var/tmp/m0e_weights_*` |

Unchanged (inherited behaviour, the reason it is reused): three local exclusive locks; HOLD_START copied and restored
byte-for-byte on every path; the keeper / watchdog timers must be inactive and disabled; >= 3600 s since the last start
attempt; a fresh eu-north1 H200 spot quote strictly under 3 USD/GPU-hour, used within 20 s; the independent systemd-user
VM-stop fuse armed BEFORE the start at start + 22 min; one start attempt; SSH recovery at most 3 min per step; the
elevated receiver `rsync -azR --rsync-path="sudo -n rsync" --files-from=<expanded SYNC_FILES>` for the root-owned
`serving/` tree; remote SHA256 of every synced file and the pins before the launch; the presence-only token audit
(`remote_preflight.sh`, only its probe directory name changed); exactly one detached launch within start + 5 min; polls
until start + 18 min with an incremental pull at least every 60 s; the final exact-inventory fetch; the cleanup
inspection; fetch before stop on every path; STOPPED verified, then the fuse disarmed.

Preparation (T3, after the reviews and Yannic's GO; not done here): a fresh `h200/results/m0e_ops_<UTC>/` holding this
directory's `session.py`, `remote_preflight.sh`, `host_memory.sh`, `check_pins.sh`, a `paths.json` from
`paths.template.json` with `earliest_utc` set, `sync_files.txt` (the exact expansion of `SYNC_FILES.txt`) and
`local_sync_sha256.txt`; `check_pins.sh` must print ALL_PINS_VERIFIED locally first.
