Report-only operator preparation: prescribed tool succeeded; one requested scope confirmation remains unmet.

Written 2026-11-09T15:12:15Z. Preparation only: no session.py execution/import, VM start, fuse arming or lock acquisition.

Ops: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ro_ops_20261109T150513Z`. Results: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ro_20261109T150513Z` (fresh, create/unlink write-probed by the prescribed tool, empty and writable).

Prescribed preparation command (rc 0):

```bash
python3 -I -B /home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_reportonly_20261109/tools/prepare_ops.py --stamp 20261109T150513Z --results-root /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results
```

The command uses an absolute output root and fresh stamp. Original tool receipt: PREPARATION_REPORT.json; command and stdout: prepare_tool_command.json and prepare_tool.stdout.

Check-pins output:

```text
serving/m0e_reportonly_20261109/PREREG.md: OK
serving/m0e_reportonly_20261109/PINS.md5: OK
serving/m0e_reportonly_20261109/MD5SUMS: OK
ALL_PINS_VERIFIED
```

check_pins.sh was independently compared to this packet's template with only the three specified seal hashes substituted: PREREG.md b383537c1e9d8b72a9ff5617129f989b; PINS.md5 0bd644d48804f288dc2786ca6c366d8a; MD5SUMS 3330b229cc076273bc0068acfae56f69. All four operator copies are byte-identical. Full patch MD5: 8c74d628c594bf6cc44854312005b360.

Launcher chain confirmed: session.py:247 launches serving/m0e_reportonly_20261109/box/detached.sh; its line 23 invokes this packet's box/run_ro.sh under its outer timeout. launcher_chain_verification.json records the correct lines.

Sync scope: independent expansion agrees with the prescribed tool: 5,596 files = 50 packet files (48 MD5SUMS entries plus PINS.md5 and MD5SUMS) + 5,546 dependency files. Main-job results, every h200/results/ path, the main-job packet, DECISIONS.log, REPORT.md, reviews and tests/out are excluded. All synced bytes have local SHA256 snapshots.

**Unmet confirmation: sealed-pinned dependencies only.** Eleven dependency files are included by the prescribed directory expansion but have no coverage in the packet's sealed MD5s, the sealed base-tree manifest, the sealed tree manifests or the pinned official-metadata MD5s. The last check also found no matching digest for any of these eleven in any sealed MD5 table. All eleven DO have hashes in local_sync_sha256.txt. The prescribed list and all sealed files were left unchanged; this does not certify the requested pinned-only scope.

Exact paths:

- `serving/m0_20261104_realprobe/manifest/compare.json`
- `serving/m0_20261104_realprobe/manifest/fetch_plan.json`
- `serving/m0_20261104_realprobe/manifest/header_requests.jsonl`
- `serving/m0_20261104_realprobe/manifest/mirror_trees.json`
- `serving/m0_20261104_realprobe/manifest/official_tree.json`
- `serving/m0_20261104_realprobe/manifest/pin_manifest.log`
- `serving/m0_20261104_realprobe/manifest/tensor_map.json`
- `serving/sglang/python/sglang/srt/environ.py`
- `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py`
- `serving/sglang/python/sglang/srt/layers/muse_spark_fp4_moe.py`
- `serving/sglang/python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py`

Full scope receipt: sync_scope_audit.json. Resolve this scope discrepancy with T3 before treating the preparation as satisfying every requested confirmation; do not edit the sealed packet or silently narrow its prescribed list.

Permissions: all 5,596 files have o+r and all 657 distinct repo-relative parent directories have o+rx, excluding the repo root and ancestors. Missing-permission list is empty; no chmod was performed. Full modes and owners: preparation_permissions.json.

Local paths: 74 explicit path/family entries, 5,596 concrete sync-input parents and 5,614 hash-manifest entries; no unresolved parent/access issue. Full file:line table: [LOCAL_PATH_AUDIT.md](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ro_ops_20261109T150513Z/LOCAL_PATH_AUDIT.md). Fresh existence/owner/mode/free-space metadata: local_path_audit.json and input_parent_index.json. These supplement the prescribed tool's narrower constant-path list.

Parent ordering: dest exists before session.py:74 makes raw_results. Rsync at 79 makes nested directories and temporaries before hashing at 86/97. session.py:94 mkdir(parents=True) precedes incremental-only archive moves at 95. ops/remote_operator and __pycache__ were precreated empty. All marks, command receipts, inventories, locks, vmctl log/config, transient fuse units and the fuse's emergency_stop.sh/log and hold_original/HOLD_START paths are covered. stop_plan.py:2-3 has no own filesystem I/O; its common functions are AST-identical to v16, plus the pure ceiling() at 148-150.

Activation values:

- `earliest_utc = "2026-11-09T15:05:14Z"` in `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ro_ops_20261109T150513Z/paths.json`. Set from date -u under the explicit current preparation instruction. The tool writes it empty at tools/prepare_ops.py:172-173; the session validates/waits at session.py:195-200. The original PREPARATION_REPORT.json remains the original pre-activation tool receipt and therefore still records empty earliest_utc; activation_preparation.json records the override.
- `owner_go`: not a field used by this packet; not added or set.
- `numerics_only_confirmed`: not a field used by this packet; not added or set. The relayed GO and exemption are recorded in PREREG.md; no separate boolean configuration gate exists here.

Read-only VM state at 2026-11-09T15:09:17Z:

```text
state STOPPED  started-today 0.25 h (cap 24 h)
```

Keeper/watchdog: four inactive; both timers disabled (expected systemctl rc 3 and 1 respectively). State receipts: preparation_readonly_state.json. The last-start-attempt file mtime was 2026-11-09T13:18:46Z, over one hour before preparation; the previous start-request marker was 13:18:45Z. No start was issued.

Preservation: all 14 earlier ops directories, main-job results, sealed packet inputs, HOLD_START and .last_start_attempt were unchanged at the recorded preservation check. No session.started, start.requested or emergency_stop.sh exists in this new ops dir.

CLAIMED budget from PREREG.md section 7: expected 9.85-13.10 GPU-min; stop/status watching ends at 28.00 minutes, with the last-local-command arithmetic ceiling 29.50 minutes, under the 30-minute cap. STOP_NOT_CONFIRMED is not a guarantee of stopped billing. Fresh price, actual locks/fuse arming and all remote preflight/idle-guard/runtime checks remain for an explicitly authorized session; independent review is outside this preparation.

Exact start command, only after a separate START:

```bash
python3 -u /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ro_ops_20261109T150513Z/session.py
```

The final sha256sum -c is performed after writing this report. Its result and receipts follow.

Final SHA256 check: rc **0**, 5596 files, 2026-11-09T15:12:15Z. Receipts: final_sync_sha256.json/.rc/.stdout/.stderr.
