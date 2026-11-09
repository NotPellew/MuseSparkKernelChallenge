# Local path audit

Checked 2026-11-09T19:43:45Z; preparation only. No session import/execution, VM start, lock acquisition or fuse arming.

Every source-declared local path/family in session.py, stop_plan.py, generated fuse and vmctl helper. Tool-internal OS/library/credential paths are outside source-declared outputs. Prior definitions reused only after exact source-delta proof; all metadata freshly measured.

Every concrete input is in input_parent_index.json. Fresh ownership, modes, existence and free space are in local_path_audit.json.

Local results: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261109T193336Z`. Created fresh, empty; actual create/unlink write probe passed. Available bytes: 185862520832.
Chosen preparation margin: 5368709120 bytes; no aggregate sealed output bound claimed.

| Local path or family | Operation | Source | Parent before use |
|---|---|---|---|
| ops/session.py | read | session.py:7 (executed file) | exists now |
| ops/stop_plan.py | read | session.py:8 | exists now |
| ops/paths.json | read | session.py:9 | exists now |
| ops/check_pins.sh | read | session.py:187,203,240 | exists now |
| ops/local_sync_sha256.txt | read | session.py:188,204,237 | exists now |
| ops/sync_files.txt | read | session.py:236 | exists now |
| ops/remote_preflight.sh | read | session.py:239 | exists now |
| ops/host_memory.sh | read | session.py:245 | exists now |
| ops/last_date_utc.txt | write/truncate | session.py:18 | exists now |
| ops/events.jsonl | append | session.py:22 | exists now |
| ops/vm_idle_check.sh | write | session.py:67 | exists now |
| ops/vm_idle_check.json | write | session.py:68 | exists now |
| ops/final_fetch_inventory_audit.json | write | session.py:90 | exists now |
| ops/remote_operator_cleanup.json | write | session.py:135 | exists now |
| ops/batch_cleanup_inspection.json | write | session.py:271 | exists now |
| ops/hold_original | copy/write, later read | session.py:185;155-156;221 | exists now |
| ops/HOLD_START.moved | rename destination | session.py:229 | exists now |
| ops/price_gate.json | write | session.py:215 | exists now |
| ops/emergency_stop.sh | write, syntax-check/read, later fuse execution | session.py:220-224 | exists now |
| ops/emergency_stop.log | fuse append/create | session.py:221 | exists now |
| ops/cleanup.started | write via mark; some later read | session.py:139;20 | exists now |
| ops/final_vm_state.log | write via mark; some later read | session.py:167;20 | exists now |
| ops/cleanup.finished | write via mark; some later read | session.py:177;20 | exists now |
| ops/session.started | write via mark; some later read | session.py:186;20 | exists now |
| ops/price.requested | write via mark; some later read | session.py:209;20 | exists now |
| ops/start_budget_epoch | write via mark; some later read | session.py:217;20 | exists now |
| ops/fuse.deadline | write via mark; some later read | session.py:219;20 | exists now |
| ops/start.requested | write via mark; some later read | session.py:230;20 | exists now |
| ops/ssh.ready | write via mark; some later read | session.py:232;20 | exists now |
| ops/remote_operator_path | write via mark; some later read | session.py:244;20 | exists now |
| ops/launch.requested | write via mark; some later read | session.py:248;20 | exists now |
| ops/session.exitcode | write via mark; some later read | session.py:273;20 | exists now |
| ops/hold_restored.log | write via mark; some later read | session.py:157;20 | exists now |
| ops/stop.requested | write via mark; some later read | session.py:161;20 | exists now |
| ops/stop.attempts | write via mark; some later read | session.py:165;20 | exists now |
| ops/stopped.observed | write via mark; some later read | session.py:169;20 | exists now |
| ops/CLEANUP_COMPLETE | write via mark; some later read | session.py:169;20 | exists now |
| ops/operator_error.txt | write via mark; some later read | session.py:276;20 | exists now |
| ops/session.exitcode | write via mark; some later read | session.py:276;20 | exists now |
| ops/result_dir.txt | write via mark; some later read | session.py:108;20 | exists now |
| ops/STOP_NOT_CONFIRMED | write via mark; some later read | session.py:173;20 | exists now |
| ops/result_dir.txt | write via mark; some later read | session.py:255;20 | exists now |
| ops/run.exitcode | write via mark; some later read | session.py:258;20 | exists now |
| ops/run.finished | write via mark; some later read | session.py:258;20 | exists now |
| ops/<command-label>.stdout and ops/<command-label>.stderr | write | session.py:30; all call-site label expressions indexed in JSON | exists now |
| ops/<sub>_remote_inventory.sha256; ops/<sub>_fetch_verified.json; actual sub=raw_results | write | session.py:82,97,110 | exists now |
| ops/<name> (remote_script helper; no call sites) | read | session.py:70-71 | exists now |
| ops/__pycache__/stop_plan.cpython-<cache-tag>.pyc and importer atomic temp | optional Python import cache read/write | session.py:8 (Python importer) | exists now |
| dest = /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261109T193336Z | existing result root | session.py:9;74 | exists now |
| dest/raw_results | mkdir | session.py:74,110 | exists now |
| dest/raw_results/<relative-file> and rsync .<file>.<suffix> temporaries | rsync create/write/rename, hash read, optional move out | session.py:79,86,95,97 | raw_results is created at 74; rsync creates each transferred directory before its files; hashing/move occurs only after successful rsync |
| ops/incremental_only_files/raw_results/<relative-file> | mkdir parents then move/create | session.py:94-95 | aside.parent.mkdir(parents=True,exist_ok=True) at 94 immediately precedes move at 95 |
| ops/remote_operator/ | rsync directory target | session.py:99,112,130 | exists now |
| ops/remote_operator/{host_memory.sh,host_memory.log,host_memory.pid,detached.log,results_path,launcher.started,launcher.exitcode.tmp,launcher.exitcode,launcher.finished} and other rsync entries | rsync write/read tree | session.py:99,247,253; box/detached.sh:13-19 | exists now |
| ops/remote_operator/launch_once/ | rsync mkdir | session.py:99; box/detached.sh:13 | exists now |
| /tmp/okc_devbox_ensure.lock | open append/flock | session.py:182-183 | exists now |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/.testfirst_window.lock | open append/flock | session.py:182-183 | exists now |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/.h200_exclusive_operations.lock | open append/flock | session.py:182-183 | exists now |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/HOLD_START | read/copy, rename source, restore/write/read; fuse copy target | session.py:184-185,229,155-156,168,221 | exists now |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/.last_start_attempt | stat/read; vmctl touch | session.py:201; vmctl.sh:64-67 | exists now |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/vmctl.sh | execute/read | session.py:38,163,221,231 | exists now |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/vmctl.conf | read/source | vmctl.sh:12-16 | exists now |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/vmctl.log | read/append/create | vmctl.sh:12,21,26-46,48,68,71 | exists now |
| all repo-relative files indexed in sync_files.txt / input_parent_index.json | read for hashes, pins and rsync | session.py:187-188,203-204,236-240; check_pins.sh:5-16 | exists now |
| /run/user/1000/systemd/transient/m0e-stop-20261109t193336z.timer | manager creates/writes/reads/removes transient unit | session.py:224,226-227,170 | exists now |
| /run/user/1000/systemd/transient/m0e-stop-20261109t193336z.service | manager creates/writes/reads/removes transient unit | session.py:224,226-227,170 | exists now |
| /home/yannic/.nebius/bin/nebius | execute/read | session.py:210,224; fuse session.py:221 | exists now |
| /usr/bin/bash | execute/read | session.py:210,224; fuse session.py:221 | exists now |
| host SSH user configuration/known-host/identity paths (tool-managed; no secret contents read) | SSH configuration/known-host access | session.py:13-14,66,79,99,151,236-239,242-249 | exists now |
| stop_plan.py: no direct filesystem paths or I/O | pure clock/hash/deadline functions; callback effects listed above | stop_plan.py:2-3,24,51-83,86-134,137-152 | exists now |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge | resolve cwd/chdir/read | session.py:6 | exists now |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T193336Z | resolve __file__ parent/read directory | session.py:7 | exists now |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T193336Z/__pycache__ | pre-created cache directory | session.py:8 (Python importer) | exists now |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T193336Z/remote_operator | pre-created local rsync target directory | session.py:99 | exists now |
| dest/raw_results/40_companion/{gpu,cpu}/** | rsync create/write then hash-read with all other results | session.py:74,79,86,97 | raw_results created at 74; rsync creates 40_companion/gpu and cpu directories before their files at 79; hashes read after successful transfer |

Every mark and command-label call site is indexed in JSON. All label suffixes stay in the existing ops directory.

Unresolved parent/access issues: 0.

stop_plan.py has no direct filesystem I/O (lines 2-3); callbacks enter session.py:163-164. The fuse at session.py:221 appends ops/emergency_stop.log, reads hold_original created at 185, writes h200/HOLD_START under its existing parent and invokes the audited vmctl helper.

Dest exists before session.py:74 creates raw_results. Rsync at 79 creates nested directories and temporaries before hash reads at 86/97. session.py:94 uses mkdir(parents=True) before move at 95. remote_operator and __pycache__ were precreated empty.
