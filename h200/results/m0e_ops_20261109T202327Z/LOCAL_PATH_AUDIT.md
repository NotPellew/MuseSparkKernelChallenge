# Companion v2 local-path audit

Checked 2026-11-09T20:32:10Z; no session import/execution.

Source-declared local filesystem paths; tool-internal OS/library paths excluded. V1 path definitions reused after exact documented four-hunk comparison, with current v2 line references and fresh metadata. New /proc reads audited without reading environment contents. No session import/execution or process-control calls.

| Path/family | Operation | V2 file:line | Parent before use |
|---|---|---|---|
| ops/session.py | read | session.py:7 (executed file) | copied/generated in prep; present now |
| ops/stop_plan.py | read | session.py:8 | copied/generated in prep; present now |
| ops/paths.json | read | session.py:9 | copied/generated in prep; present now |
| ops/check_pins.sh | read | session.py:248,264,309 | copied/generated in prep; present now |
| ops/local_sync_sha256.txt | read | session.py:249,265,306 | copied/generated in prep; present now |
| ops/sync_files.txt | read | session.py:305 | copied/generated in prep; present now |
| ops/remote_preflight.sh | read | session.py:308 | copied/generated in prep; present now |
| ops/host_memory.sh | read | session.py:314 | copied/generated in prep; present now |
| ops/last_date_utc.txt | write/truncate | session.py:18 | ops exists before session import or fuse arming |
| ops/events.jsonl | append | session.py:22 | ops exists before session import or fuse arming |
| ops/vm_idle_check.sh | write | session.py:128 | ops exists before session import or fuse arming |
| ops/vm_idle_check.json | write | session.py:129 | ops exists before session import or fuse arming |
| ops/final_fetch_inventory_audit.json | write | session.py:151 | ops exists before session import or fuse arming |
| ops/remote_operator_cleanup.json | write | session.py:196 | ops exists before session import or fuse arming |
| ops/batch_cleanup_inspection.json | write | session.py:340 | ops exists before session import or fuse arming |
| ops/hold_original | copy/write, later read | session.py:246;216-217;286 | ops exists before session import or fuse arming |
| ops/HOLD_START.moved | rename destination | session.py:298 | ops exists before session import or fuse arming |
| ops/price_gate.json | write | session.py:276 | ops exists before session import or fuse arming |
| ops/emergency_stop.sh | write, syntax-check/read, later fuse execution | session.py:281-293 | ops exists before session import or fuse arming |
| ops/emergency_stop.log | fuse append/create | session.py:286 | ops exists before session import or fuse arming |
| ops/cleanup.started | write via mark; some later read | session.py:200;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/final_vm_state.log | write via mark; some later read | session.py:228;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/cleanup.finished | write via mark; some later read | session.py:238;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/session.started | write via mark; some later read | session.py:247;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/price.requested | write via mark; some later read | session.py:270;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/start_budget_epoch | write via mark; some later read | session.py:278;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/fuse.deadline | write via mark; some later read | session.py:280;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/start.requested | write via mark; some later read | session.py:299;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/ssh.ready | write via mark; some later read | session.py:301;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/remote_operator_path | write via mark; some later read | session.py:313;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/launch.requested | write via mark; some later read | session.py:317;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/session.exitcode | write via mark; some later read | session.py:342;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/hold_restored.log | write via mark; some later read | session.py:218;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/stop.requested | write via mark; some later read | session.py:222;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/stop.attempts | write via mark; some later read | session.py:226;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/stopped.observed | write via mark; some later read | session.py:230;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/CLEANUP_COMPLETE | write via mark; some later read | session.py:230;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/operator_error.txt | write via mark; some later read | session.py:345;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/session.exitcode | write via mark; some later read | session.py:345;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/result_dir.txt | write via mark; some later read | session.py:169;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/STOP_NOT_CONFIRMED | write via mark; some later read | session.py:234;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/result_dir.txt | write via mark; some later read | session.py:324;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/run.exitcode | write via mark; some later read | session.py:327;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/run.finished | write via mark; some later read | session.py:327;20 | ops exists; run.exitcode written at 327 before read at 342 |
| ops/<command-label>.stdout and ops/<command-label>.stderr | write | session.py:90; all call-site label expressions indexed in JSON | all concrete labels and dynamic suffixes contain no directory separator |
| ops/<sub>_remote_inventory.sha256; ops/<sub>_fetch_verified.json; actual sub=raw_results | write | session.py:143,158,171 | ops exists |
| ops/<name> (remote_script helper; no call sites) | read | session.py:131-132 | helper is never called by this session |
| ops/__pycache__/stop_plan.cpython-<cache-tag>.pyc and importer atomic temp | optional Python import cache read/write | session.py:8 (Python importer) | cache parent pre-created empty in prep; importer handles optional cache writes |
| dest = /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261109T202327Z | existing result root | session.py:9;135 | fresh mkdir in prep, did not preexist; actual create/unlink write probe passed |
| dest/raw_results | mkdir | session.py:135,171 | dest exists now and is empty/writable; session mkdir creates raw_results before rsync/hash walk |
| dest/raw_results/<relative-file> and rsync .<file>.<suffix> temporaries | rsync create/write/rename, hash read, optional move out | session.py:140,147,156,158 | raw_results is created at 135; rsync creates each transferred directory before its files; hashing/move occurs only after successful rsync |
| ops/incremental_only_files/raw_results/<relative-file> | mkdir parents then move/create | session.py:155-156 | aside.parent.mkdir(parents=True,exist_ok=True) at 155 immediately precedes move at 156 |
| ops/remote_operator/ | rsync directory target | session.py:160,173,191 | remote_operator pre-created empty in prep |
| ops/remote_operator/{host_memory.sh,host_memory.log,host_memory.pid,detached.log,results_path,launcher.started,launcher.exitcode.tmp,launcher.exitcode,launcher.finished} and other rsync entries | rsync write/read tree | session.py:160,316,322; box/detached.sh:13-19 | parent pre-created; flat producer files, launch_once directory created by rsync under this existing parent |
| ops/remote_operator/launch_once/ | rsync mkdir | session.py:160; box/detached.sh:13 | parent pre-created; source directory is empty |
| /tmp/okc_devbox_ensure.lock | open append/flock | session.py:243-244 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/.testfirst_window.lock | open append/flock | session.py:243-244 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/.h200_exclusive_operations.lock | open append/flock | session.py:243-244 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/HOLD_START | read/copy, rename source, restore/write/read; fuse copy target | session.py:245-246,298,216-217,229,286 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/.last_start_attempt | stat/read; vmctl touch | session.py:262; vmctl.sh:64-67 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/vmctl.sh | execute/read | session.py:99,224,286,300 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/vmctl.conf | read/source | vmctl.sh:12-16 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/vmctl.log | read/append/create | vmctl.sh:12,21,26-46,48,68,71 | parent exists now; vmctl additionally mkdir -p log parent at 21 |
| all repo-relative files indexed in sync_files.txt / input_parent_index.json | read for hashes, pins and rsync | session.py:248-249,264-265,305-309; check_pins.sh:5-16 | each file and direct parent checked individually; nested hash manifests also checked below |
| /run/user/1000/systemd/transient/m0e-stop-20261109t202327z.timer | manager creates/writes/reads/removes transient unit | session.py:293,295-296,231 | user manager transient root exists now; manager owns unit lifecycle |
| /run/user/1000/systemd/transient/m0e-stop-20261109t202327z.service | manager creates/writes/reads/removes transient unit | session.py:293,295-296,231 | user manager transient root exists now; manager owns unit lifecycle |
| /home/yannic/.nebius/bin/nebius | execute/read | session.py:271,293; fuse session.py:286 | executable and parent present |
| /usr/bin/bash | execute/read | session.py:271,293; fuse session.py:286 | executable and parent present |
| host SSH user configuration/known-host/identity paths (tool-managed; no secret contents read) | SSH configuration/known-host access | session.py:13-14,127,140,160,212,305-308,311-318 | existing SSH root; SSH/libc/CLI implementation-internal library/credential paths are not source-declared output targets |
| stop_plan.py: no direct filesystem paths or I/O | pure clock/hash/deadline functions; callback effects listed above | stop_plan.py:2-3,24,51-83,86-134,137-152 | no own file creation/open/rename calls |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge | resolve cwd/chdir/read | session.py:6 | already exists from workspace/prep before session invocation |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T202327Z | resolve __file__ parent/read directory | session.py:7 | already exists from workspace/prep before session invocation |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T202327Z/__pycache__ | pre-created cache directory | session.py:8 (Python importer) | already exists from workspace/prep before session invocation |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T202327Z/remote_operator | pre-created local rsync target directory | session.py:160 | already exists from workspace/prep before session invocation |
| dest/raw_results/40_companion/{gpu,cpu}/** | rsync create/write then hash-read with all other results | session.py:135,140,147,158 | raw_results created at 135; rsync creates 40_companion/gpu and cpu directories before their files at 140; hashes read after successful transfer |
| /proc | enumerate process directories | session.py:30 | kernel creates process entries before enumeration; exited/inaccessible entries caught at session.py:37 |
| /proc/<pid> | kernel process-directory family | session.py:30 | kernel creates process entries before enumeration; exited/inaccessible entries caught at session.py:37 |
| /proc/<pid>/stat | read process metadata; disappearance handled by OSError | session.py:33 | kernel creates process entries before enumeration; exited/inaccessible entries caught at session.py:37 |
| /proc/<pid>/environ | runtime token comparison; no contents read/copied in preparation | session.py:36 | kernel creates process entries before enumeration; exited/inaccessible entries caught at session.py:37 |

Unresolved parent/access issues: 0.

Dest exists before session.py:135. Rsync at 140 creates nested directories before hashes at 147/158; archive parents use mkdir(parents=True) at 155 before move at 156. All 24 mark and 51 command-label call sites are indexed.

Fuse writes emergency_stop.sh at 286-290 and emergency_stop.log under existing ops. It reads hold_original copied at 246, restores h200/HOLD_START under its existing parent, then runs the audited vmctl helper with TERM/KILL supervision. It introduces no new persistent file paths. Process tokens and pipes are in memory/kernel objects, not pid/token files.

Dynamic /proc entries are kernel-created and may disappear or be unreadable; members() catches OSError at line 37. Only representative stat metadata was observed during preparation; no environ contents were read or copied.
