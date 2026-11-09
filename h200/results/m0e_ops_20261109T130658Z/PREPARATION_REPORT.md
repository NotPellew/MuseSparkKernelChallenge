V16 preparation complete; preparation only. No VM start, session execution/import, fuse arming or lock acquisition.

Report written 2026-11-09T13:09:38Z. Ops: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T130658Z`. earliest_utc = `2026-11-09T13:06:58Z` (the creation-time date -u reading).

Local results: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261109T130658Z`. Created with mkdir only after confirming absence; empty and writable; actual create/unlink write probe passed.

Pin-check output:

```text
serving/m0e_20261109_v16/PREREG_m0e.md: OK
serving/m0e_20261109_v16/PINS_m0e.md5: OK
serving/m0e_20261109_v16/MD5SUMS_m0e: OK
ALL_PINS_VERIFIED
```

MEASURED: all four operator copies are byte-identical to the sealed v16 originals. check_pins.sh is the exact template with only the three hash placeholders replaced. Outer seal MD5s and full patch MD5 8c74d628c594bf6cc44854312005b360 match. Receipts: copy_verification.json and preparation_preservation_verification.json.

MEASURED: independent exact expansion of SYNC_FILES.txt contains 5687 files, including STAGES.log and all 24 final stage 1 receipt files. Companion test payload files: ZERO. No external _companion/ path is in SYNC_FILES, the expanded list or PINS; box/report_only.sh and box/companion*.sh are absent. The packet retains report_only_removed evidence files documenting removal; these are not companion payload or executable job steps. Receipt: sync_expansion.json.

MEASURED: all 5687 files have o+r, and all 657 distinct repo-relative parent directories have o+rx. The repo root and ancestors are excluded. Missing-permission list empty; no chmod was needed. Full modes/owners: preparation_permissions.json.

MEASURED: 74 local path or path-family entries, 5687 concrete sync inputs and 5616 manifest input entries; zero unresolved parent/access issues. Results filesystem available bytes in preservation receipt: 36723539968. A chosen 5 GiB preparation margin was checked; this is not a sealed aggregate-output bound.

Every source-declared local runtime path is listed with file:line in [LOCAL_PATH_AUDIT.md](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T130658Z/LOCAL_PATH_AUDIT.md). Fresh existence, owner, mode and free-space metadata are in local_path_audit.json and input_parent_index.json. The path definitions were reused only after exact v14/v16 source-delta proof; every metadata value was measured anew. The removed report-only output row was omitted.

Parent ordering: dest exists before session.py:74 creates raw_results. Rsync at 79 creates nested result directories and temporaries before hash reads at 86/97. Incremental archive parents use mkdir(parents=True) at 94 before move at 95. ops/remote_operator and ops/__pycache__ were precreated empty. Ops contains all generated receipts/marks; all 24 mark call sites and 51 command-label call sites are indexed. session.py:221 generated fuse reads hold_original created at 185, appends emergency_stop.log under ops, restores h200/HOLD_START under its existing parent and calls vmctl with the audited log/lock parents. stop_plan.py:2-3 has no direct filesystem I/O.

Precondition changes versus v14: NONE. session.py differs solely in the two packet paths, at lines 151 (idle-guard release) and 247 (detached launcher). stop_plan.py, remote_preflight.sh and host_memory.sh are byte-identical to v14. Receipts: session_v14_v16.diff and operator_v14_identity.json.

| Before-start check | File:line |
|---|---|
| Readable/importable operator files and paths.json | session.py:6-10 |
| Acquire three nonblocking exclusive locks | session.py:182-183 |
| HOLD_START is a regular file; preserve its original | session.py:184-185 |
| Local pins/copies and sync SHA256 checks, repeated immediately before start | session.py:187-188,203-204; check_pins.sh:5-18 |
| VM STOPPED on both prestart checks | session.py:189,202 |
| Four keeper/watchdog units inactive and both timers disabled, checked twice | session.py:190-193,205-208 |
| Valid earliest_utc, parsed and reached | session.py:195-200 |
| Existing .last_start_attempt mtime at least 3600 seconds old | session.py:201 |
| Unique eu-north1 gpu-h200-sxm quote, finite nonnegative USD/GPU-hour price strictly below 3 | session.py:210-216 |
| Generated fuse syntax check, systemd-run, active-timer and deadline readback commands succeed | session.py:217-227 |
| At most 20 seconds elapsed since start_budget_epoch | session.py:217,228 |
| Only then rename HOLD_START and issue the start command | session.py:229-231 |

MEASURED read-only VM check at 2026-11-09T13:08:05Z:

```text
state STOPPED  started-today 0.00 h (cap 24 h)
```

Keeper/watchdog: four inactive; both timers disabled. systemctl rc 3 for all-inactive and rc 1 for disabled are expected. No local judge image is an input to the session; its image inspection is remote during preflight. Receipt: preparation_readonly_state.json.

MEASURED preservation: all 13 earlier ops directories and their recorded contents/metadata are unchanged. The full v16 packet, HOLD_START and .last_start_attempt also retain original contents, inode, mtime, mode and owner. No session.started, start.requested or emergency_stop.sh exists in this fresh ops directory.

Earlier-start lessons remain covered in source: session.py:236 uses --rsync-path=sudo -n rsync; box/run_m0e.sh:124-141 restores pinned base originals, removes copied extras, restores the pinned symlink and verifies the base/patched inventories and hashes. These remote protections were not exercised during preparation.

CLAIMED PREREG v16 durations: expected 17.28-18.63 GPU-min (PREREG_m0e.md:915). Unchanged deadline rows span 78.25-84.67 GPU-min (920; stop_plan.py:23-34). At 84.67 minutes the session ends stop/status watching; STOP_NOT_CONFIRMED does not mean cloud billing has ended.

The initial sha256sum -c check returned rc 0 for 5687 files. The required second check is run after this report is written; its exact rc and receipts are appended below.

No unresolved preparation finding. Actual lock acquisition, fresh start-time spot quote, fuse arming/readback and all remote preflight/image/GPU/idle-guard gates remain unverified in this preparation. Independent-review GO completeness is not inferred; wait for the separate START.

Exact start command (only after separate START):

```bash
python3 -u /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T130658Z/session.py
```

Stopping after the final hash check and waiting for START.

Final sha256sum -c: rc **0**, 5687 files, 2026-11-09T13:09:38Z. Receipts: final_sync_sha256.json, final_sync_sha256.rc, final_sync_sha256.stdout, final_sync_sha256.stderr.
