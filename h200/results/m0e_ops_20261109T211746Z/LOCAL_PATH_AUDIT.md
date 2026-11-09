# Companion v3 local-path audit

Checked 2026-11-09T21:22:42Z; no session import/execution.

Source-declared local filesystem paths; tool-internal OS/library paths excluded. V1 path definitions reused after an exact seven-hunk comparison, with current v3 line references and fresh metadata. New cgroup/control paths audited read-only. No session import/execution, scope creation or process-control calls.

| Path/family | Operation | V3 file:line | Parent before use |
|---|---|---|---|
| ops/session.py | read | session.py:7 (executed file) | copied/generated in prep; present now |
| ops/stop_plan.py | read | session.py:8 | copied/generated in prep; present now |
| ops/paths.json | read | session.py:9 | copied/generated in prep; present now |
| ops/check_pins.sh | read | session.py:274,290,340 | copied/generated in prep; present now |
| ops/local_sync_sha256.txt | read | session.py:275,291,337 | copied/generated in prep; present now |
| ops/sync_files.txt | read | session.py:336 | copied/generated in prep; present now |
| ops/remote_preflight.sh | read | session.py:339 | copied/generated in prep; present now |
| ops/host_memory.sh | read | session.py:345 | copied/generated in prep; present now |
| ops/last_date_utc.txt | write/truncate | session.py:18 | ops exists before session import or fuse arming |
| ops/events.jsonl | append | session.py:22 | ops exists before session import or fuse arming |
| ops/vm_idle_check.sh | write | session.py:139 | ops exists before session import or fuse arming |
| ops/vm_idle_check.json | write | session.py:140 | ops exists before session import or fuse arming |
| ops/final_fetch_inventory_audit.json | write | session.py:162 | ops exists before session import or fuse arming |
| ops/remote_operator_cleanup.json | write | session.py:207 | ops exists before session import or fuse arming |
| ops/batch_cleanup_inspection.json | write | session.py:371 | ops exists before session import or fuse arming |
| ops/hold_original | copy/write, later read | session.py:272;228-229;313 | ops exists before session import or fuse arming |
| ops/HOLD_START.moved | rename destination | session.py:329 | ops exists before session import or fuse arming |
| ops/price_gate.json | write | session.py:302 | ops exists before session import or fuse arming |
| ops/emergency_stop.sh | write, syntax-check/read, later fuse execution | session.py:307-324 | ops exists before session import or fuse arming |
| ops/emergency_stop.log | fuse append/create | session.py:313 | ops exists before session import or fuse arming |
| ops/cleanup.started | write via mark; some later read | session.py:211;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/final_vm_state.log | write via mark; some later read | session.py:242;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/cleanup.finished | write via mark; some later read | session.py:252;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/session.started | write via mark; some later read | session.py:273;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/price.requested | write via mark; some later read | session.py:296;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/start_budget_epoch | write via mark; some later read | session.py:304;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/fuse.deadline | write via mark; some later read | session.py:306;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/start.requested | write via mark; some later read | session.py:330;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/ssh.ready | write via mark; some later read | session.py:332;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/remote_operator_path | write via mark; some later read | session.py:344;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/launch.requested | write via mark; some later read | session.py:348;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/session.exitcode | write via mark; some later read | session.py:373;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/hold_restored.log | write via mark; some later read | session.py:230;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/stop.requested | write via mark; some later read | session.py:236;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/stop.attempts | write via mark; some later read | session.py:240;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/stopped.observed | write via mark; some later read | session.py:244;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/CLEANUP_COMPLETE | write via mark; some later read | session.py:244;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/operator_error.txt | write via mark; some later read | session.py:376;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/session.exitcode | write via mark; some later read | session.py:376;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/result_dir.txt | write via mark; some later read | session.py:180;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/STOP_NOT_CONFIRMED | write via mark; some later read | session.py:248;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/result_dir.txt | write via mark; some later read | session.py:355;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/run.exitcode | write via mark; some later read | session.py:358;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/run.finished | write via mark; some later read | session.py:358;20 | ops exists; run.exitcode written at 358 before read at 373 |
| ops/<command-label>.stdout and ops/<command-label>.stderr | write | session.py:102; all call-site label expressions indexed in JSON | all concrete labels and dynamic suffixes contain no directory separator |
| ops/<sub>_remote_inventory.sha256; ops/<sub>_fetch_verified.json; actual sub=raw_results | write | session.py:154,169,182 | ops exists |
| ops/<name> (remote_script helper; no call sites) | read | session.py:142-143 | helper is never called by this session |
| ops/__pycache__/stop_plan.cpython-<cache-tag>.pyc and importer atomic temp | optional Python import cache read/write | session.py:8 (Python importer) | cache parent pre-created empty in prep; importer handles optional cache writes |
| dest = /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261109T211746Z | existing result root | session.py:9;146 | fresh mkdir in prep, did not preexist; actual create/unlink write probe passed |
| dest/raw_results | mkdir | session.py:146,182 | dest exists now and is empty/writable; session mkdir creates raw_results before rsync/hash walk |
| dest/raw_results/<relative-file> and rsync .<file>.<suffix> temporaries | rsync create/write/rename, hash read, optional move out | session.py:151,158,167,169 | raw_results is created at 146; rsync creates each transferred directory before its files; hashing/move occurs only after successful rsync |
| ops/incremental_only_files/raw_results/<relative-file> | mkdir parents then move/create | session.py:166-167 | aside.parent.mkdir(parents=True,exist_ok=True) at 166 immediately precedes move at 167 |
| ops/remote_operator/ | rsync directory target | session.py:171,184,202 | remote_operator pre-created empty in prep |
| ops/remote_operator/{host_memory.sh,host_memory.log,host_memory.pid,detached.log,results_path,launcher.started,launcher.exitcode.tmp,launcher.exitcode,launcher.finished} and other rsync entries | rsync write/read tree | session.py:171,347,353; box/detached.sh:13-19 | parent pre-created; flat producer files, launch_once directory created by rsync under this existing parent |
| ops/remote_operator/launch_once/ | rsync mkdir | session.py:171; box/detached.sh:13 | parent pre-created; source directory is empty |
| /tmp/okc_devbox_ensure.lock | open append/flock | session.py:269-270 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/.testfirst_window.lock | open append/flock | session.py:269-270 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/.h200_exclusive_operations.lock | open append/flock | session.py:269-270 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/HOLD_START | read/copy, rename source, restore/write/read; fuse copy target | session.py:271-272,329,228-229,243,313 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/.last_start_attempt | stat/read; vmctl touch | session.py:288; vmctl.sh:64-67 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/vmctl.sh | execute/read | session.py:110,238,313,331 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/vmctl.conf | read/source | vmctl.sh:12-16 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/vmctl.log | read/append/create | vmctl.sh:12,21,26-46,48,68,71 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| all repo-relative files indexed in sync_files.txt / input_parent_index.json | read for hashes, pins and rsync | session.py:274-275,290-291,336-340; check_pins.sh:5-16 | each file and direct parent checked individually; nested hash manifests also checked below |
| /run/user/1000/systemd/transient/m0e-stop-20261109t211746z.timer | manager creates/writes/reads/removes transient unit | session.py:324,326-327,245 | user manager transient root exists now; manager owns unit lifecycle |
| /run/user/1000/systemd/transient/m0e-stop-20261109t211746z.service | manager creates/writes/reads/removes transient unit | session.py:324,326-327,245 | user manager transient root exists now; manager owns unit lifecycle |
| /home/yannic/.nebius/bin/nebius | execute/read | session.py:297,324; fuse session.py:313 | executable and parent present |
| /usr/bin/bash | execute/read | session.py:297,324; fuse session.py:313 | executable and parent present |
| host SSH user configuration/known-host/identity paths (tool-managed; no secret contents read) | SSH configuration/known-host access | session.py:13-14,138,151,171,223,336-339,342-349 | existing SSH root; SSH/libc/CLI implementation-internal library/credential paths are not source-declared output targets |
| stop_plan.py: no direct filesystem paths or I/O | pure clock/hash/deadline functions; callback effects listed above | stop_plan.py:2-3,24,51-83,86-134,137-152 | no own file creation/open/rename calls |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge | resolve cwd/chdir/read | session.py:6 | already exists from workspace/prep before session invocation |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T211746Z | resolve __file__ parent/read directory | session.py:7 | already exists from workspace/prep before session invocation |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T211746Z/__pycache__ | pre-created cache directory | session.py:8 (Python importer) | already exists from workspace/prep before session invocation |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T211746Z/remote_operator | pre-created local rsync target directory | session.py:171 | already exists from workspace/prep before session invocation |
| dest/raw_results/40_companion/{gpu,cpu}/** | rsync create/write then hash-read with all other results | session.py:146,151,158,169 | raw_results created at 146; rsync creates 40_companion/gpu and cpu directories before their files at 151; hashes read after successful transfer |
| /sys/fs/cgroup | read cgroup mount root | session.py:36 | existing kernel cgroup mount |
| /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service | read user manager cgroup root | session.py:34-36 | manager is running; root exists |
| /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice | read delegated scope parent | session.py:36,62 | app.slice exists and is writable/searchable |
| /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/m0e-op-20261109t211746z-<n>.scope | systemd creates scope before executing command | session.py:61-67 | app.slice exists; manager creates scope before command and containment header |
| /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/m0e-op-20261109t211746z-<n>.scope/cgroup.events | read scope populated state | session.py:39-40 | manager/kernel create scope and controls before execution; gone is explicitly handled |
| /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/m0e-op-20261109t211746z-<n>.scope/cgroup.procs | read scope process list | session.py:43-44 | manager/kernel create scope and controls; disappearance/read errors are explicitly handled |
| /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/m0e-op-20261109t211746z-<n>.scope/cgroup.kill | write own populated scope kill control | session.py:53-55 | manager/kernel create scope and controls before command; only used for own populated scope; OSError is handled |
| /run/user/1000/systemd/transient/m0e-op-20261109t211746z-<n>.scope | manager transient scope unit lifecycle | session.py:65-67 | user manager transient root exists |
| /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/m0e-fuse-20261109t211746z-<stop\|status>.scope | manager creates fuse call scope | session.py:313-321 | app.slice exists; user manager creates scope before fuse command |
| /run/user/1000/systemd/transient/m0e-fuse-20261109t211746z-<stop\|status>.scope | manager transient fuse scope unit lifecycle | session.py:313-321 | user manager transient root exists |

Unresolved parent/access issues: 0.

Results root exists before session.py:146 (mkdir without parents=True). Rsync at 151 creates nested directories before hashes at 158/169; archive parents use mkdir(parents=True) at 166 before move at 167. All 24 mark and 51 command-label call sites are indexed.

The fuse writes emergency_stop.sh at session.py:313-321 and emergency_stop.log under existing ops. It reads hold_original copied at 272 and restores h200/HOLD_START under its existing parent. Its timer/service files are manager-created in the existing transient root. Each stop/status call uses its own scope under app.slice, with the direct timeout fallback when the manager does not answer.

The new runner uses cgroup.events, cgroup.procs and cgroup.kill in its own manager-created scope (session.py:39,43,54). Existing delegated app.slice controls were stat/access checked only; actual future scope creation and permissions are unverified until START. No scope was created and no cgroup control file was written during preparation. cgroup virtual files need no ordinary artifact-space floor.
