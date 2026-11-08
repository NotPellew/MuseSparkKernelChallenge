# Local path audit before v12 start 3

MEASURED 2026-11-08T21:08:04Z; date -u executed first.

Ops: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z`
Results: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261108T210612Z` (fresh, empty, actual create/unlink write probe passed).

Source references below use sealed v12 box/operator/session.py and stop_plan.py; vmctl.sh references h200/vmctl.sh.

| Local path or family | Operations / source | Parent before use |
|---|---|---|
| ops/session.py | read; session.py:7 (executed file) | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; copied/generated in prep; present now |
| ops/stop_plan.py | read; session.py:8 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; copied/generated in prep; present now |
| ops/paths.json | read; session.py:9 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; copied/generated in prep; present now |
| ops/check_pins.sh | read; session.py:187,203,240 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; copied/generated in prep; present now |
| ops/local_sync_sha256.txt | read; session.py:188,204,237 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; copied/generated in prep; present now |
| ops/sync_files.txt | read; session.py:236 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; copied/generated in prep; present now |
| ops/remote_preflight.sh | read; session.py:239 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; copied/generated in prep; present now |
| ops/host_memory.sh | read; session.py:245 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; copied/generated in prep; present now |
| ops/last_date_utc.txt | write/truncate; session.py:18 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists before session import or fuse arming |
| ops/events.jsonl | append; session.py:22 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists before session import or fuse arming |
| ops/vm_idle_check.sh | write; session.py:67 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists before session import or fuse arming |
| ops/vm_idle_check.json | write; session.py:68 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists before session import or fuse arming |
| ops/final_fetch_inventory_audit.json | write; session.py:90 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists before session import or fuse arming |
| ops/remote_operator_cleanup.json | write; session.py:135 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists before session import or fuse arming |
| ops/batch_cleanup_inspection.json | write; session.py:271 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists before session import or fuse arming |
| ops/hold_original | copy/write, later read; session.py:185;155-156;221 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists before session import or fuse arming |
| ops/HOLD_START.moved | rename destination; session.py:229 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists before session import or fuse arming |
| ops/price_gate.json | write; session.py:215 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists before session import or fuse arming |
| ops/emergency_stop.sh | write, syntax-check/read, later fuse execution; session.py:220-224 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists before session import or fuse arming |
| ops/emergency_stop.log | fuse append/create; session.py:221 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists before session import or fuse arming |
| ops/cleanup.started | write via mark; some later read; session.py:139;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/final_vm_state.log | write via mark; some later read; session.py:167;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/cleanup.finished | write via mark; some later read; session.py:177;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/session.started | write via mark; some later read; session.py:186;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/price.requested | write via mark; some later read; session.py:209;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/start_budget_epoch | write via mark; some later read; session.py:217;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/fuse.deadline | write via mark; some later read; session.py:219;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/start.requested | write via mark; some later read; session.py:230;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/ssh.ready | write via mark; some later read; session.py:232;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/remote_operator_path | write via mark; some later read; session.py:244;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/launch.requested | write via mark; some later read; session.py:248;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/session.exitcode | write via mark; some later read; session.py:273;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/hold_restored.log | write via mark; some later read; session.py:157;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/stop.requested | write via mark; some later read; session.py:161;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/stop.attempts | write via mark; some later read; session.py:165;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/stopped.observed | write via mark; some later read; session.py:169;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/CLEANUP_COMPLETE | write via mark; some later read; session.py:169;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/operator_error.txt | write via mark; some later read; session.py:276;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/session.exitcode | write via mark; some later read; session.py:276;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/result_dir.txt | write via mark; some later read; session.py:108;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/STOP_NOT_CONFIRMED | write via mark; some later read; session.py:173;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/result_dir.txt | write via mark; some later read; session.py:255;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/run.exitcode | write via mark; some later read; session.py:258;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/run.finished | write via mark; some later read; session.py:258;20 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists; run.exitcode written at 258 before read at 273 |
| ops/<command-label>.stdout and ops/<command-label>.stderr | write; session.py:30; all call-site label expressions indexed in JSON | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; all concrete labels and dynamic suffixes contain no directory separator |
| ops/<sub>_remote_inventory.sha256; ops/<sub>_fetch_verified.json; actual sub=raw_results | write; session.py:82,97,110 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; ops exists |
| ops/<name> (remote_script helper; no call sites) | read; session.py:70-71 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; helper is never called by this session |
| ops/__pycache__/stop_plan.cpython-<cache-tag>.pyc and importer atomic temp | optional Python import cache read/write; session.py:8 (Python importer) | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z/__pycache__; cache parent pre-created empty in prep; importer handles optional cache writes |
| dest = /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261108T210612Z | existing result root; session.py:9;74 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results; fresh mkdir in prep, did not preexist; actual create/unlink write probe passed |
| dest/raw_results | mkdir; session.py:74,110 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261108T210612Z; dest exists now and is empty/writable; session mkdir creates raw_results before rsync/hash walk |
| dest/raw_results/<relative-file> and rsync .<file>.<suffix> temporaries | rsync create/write/rename, hash read, optional move out; session.py:79,86,95,97 | dest/raw_results/<relative-parent>; raw_results is created at 74; rsync creates each transferred directory before its files; hashing/move occurs only after successful rsync |
| ops/incremental_only_files/raw_results/<relative-file> | mkdir parents then move/create; session.py:94-95 | ops/incremental_only_files/raw_results/<relative-parent>; aside.parent.mkdir(parents=True,exist_ok=True) at 94 immediately precedes move at 95 |
| ops/remote_operator/ | rsync directory target; session.py:99,112,130 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z; remote_operator pre-created empty in prep |
| ops/remote_operator/{host_memory.sh,host_memory.log,host_memory.pid,detached.log,results_path,launcher.started,launcher.exitcode} | rsync write/read tree; session.py:99,247,253; box/detached.sh:13-18 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z/remote_operator; parent pre-created; flat producer files, launch_once directory created by rsync under this existing parent |
| ops/remote_operator/launch_once/ | rsync mkdir; session.py:99; box/detached.sh:13 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T210612Z/remote_operator; parent pre-created; source directory is empty |
| /tmp/okc_devbox_ensure.lock | open append/flock; session.py:182-183 | /tmp; parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/.testfirst_window.lock | open append/flock; session.py:182-183 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results; parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/.h200_exclusive_operations.lock | open append/flock; session.py:182-183 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results; parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/HOLD_START | read/copy, rename source, restore/write/read; fuse copy target; session.py:184-185,229,155-156,168,221 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200; parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/.last_start_attempt | stat/read; vmctl touch; session.py:201; vmctl.sh:64-67 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results; parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/vmctl.sh | execute/read; session.py:38,163,221,231 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200; parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/vmctl.conf | read/source; vmctl.sh:12-16 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200; parent exists now; vmctl additionally mkdir -p log parent at 21 |
| /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/vmctl.log | read/append/create; vmctl.sh:12,21,26-46,48,68,71 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results; parent exists now; vmctl additionally mkdir -p log parent at 21 |
| all repo-relative files indexed in sync_files.txt / input_parent_index.json | read for hashes, pins and rsync; session.py:187-188,203-204,236-240; check_pins.sh:5-16 | /home/yannic/Documents/Repos/MuseSparkKernelChallenge; each file and direct parent checked individually; nested hash manifests also checked below |
| /run/user/1000/systemd/transient/m0e-stop-20261108t210612z.timer | manager creates/writes/reads/removes transient unit; session.py:224,226-227,170 | /run/user/1000/systemd/transient; user manager transient root exists now; manager owns unit lifecycle |
| /run/user/1000/systemd/transient/m0e-stop-20261108t210612z.service | manager creates/writes/reads/removes transient unit; session.py:224,226-227,170 | /run/user/1000/systemd/transient; user manager transient root exists now; manager owns unit lifecycle |
| /home/yannic/.nebius/bin/nebius | execute/read; session.py:210,224; fuse session.py:221 | /home/yannic/.nebius/bin; executable and parent present |
| /usr/bin/bash | execute/read; session.py:210,224; fuse session.py:221 | /usr/bin; executable and parent present |
| host SSH user configuration/known-host/identity paths (tool-managed; no secret contents read) | SSH configuration/known-host access; session.py:13-14,66,79,99,151,236-239,242-249 | /home/yannic/.ssh; existing SSH root; SSH/libc/CLI implementation-internal library/credential paths are not source-declared output targets |
| stop_plan.py: no direct filesystem paths or I/O | pure clock/hash/deadline functions; callback effects listed above; stop_plan.py:2-3,20,47-79,82-130 | not applicable; no own file creation/open/rename calls |

## Every mark() path

- `ops/result_dir.txt` — session.py:108; parent ops exists.
- `ops/cleanup.started` — session.py:139; parent ops exists.
- `ops/hold_restored.log` — session.py:157; parent ops exists.
- `ops/stop.requested` — session.py:161; parent ops exists.
- `ops/stop.attempts` — session.py:165; parent ops exists.
- `ops/final_vm_state.log` — session.py:167; parent ops exists.
- `ops/stopped.observed` — session.py:169; parent ops exists.
- `ops/CLEANUP_COMPLETE` — session.py:169; parent ops exists.
- `ops/STOP_NOT_CONFIRMED` — session.py:173; parent ops exists.
- `ops/cleanup.finished` — session.py:177; parent ops exists.
- `ops/session.started` — session.py:186; parent ops exists.
- `ops/price.requested` — session.py:209; parent ops exists.
- `ops/start_budget_epoch` — session.py:217; parent ops exists.
- `ops/fuse.deadline` — session.py:219; parent ops exists.
- `ops/start.requested` — session.py:230; parent ops exists.
- `ops/ssh.ready` — session.py:232; parent ops exists.
- `ops/remote_operator_path` — session.py:244; parent ops exists.
- `ops/launch.requested` — session.py:248; parent ops exists.
- `ops/result_dir.txt` — session.py:255; parent ops exists.
- `ops/run.exitcode` — session.py:258; parent ops exists.
- `ops/run.finished` — session.py:258; parent ops exists.
- `ops/session.exitcode` — session.py:273; parent ops exists.
- `ops/operator_error.txt` — session.py:276; parent ops exists.
- `ops/session.exitcode` — session.py:276; parent ops exists.

## Every command-label call site

Each produces `ops/<label>.stdout` and `.stderr` via session.py:30. retry adds `.attemptN` and may add `.cloudN`; all their parents are ops.
- session.py:34 cmd(`label`)
- session.py:38 cmd(`label`)
- session.py:49 cmd(`label + f'.attempt{i}'`)
- session.py:54 cloud(`label + f'.cloud{i}'`)
- session.py:66 retry(`'idle_check_script'`)
- session.py:71 retry(`label`)
- session.py:78 retry(`label + '_safety'`)
- session.py:79 retry(`label`)
- session.py:81 retry(`label + '_sha256'`)
- session.py:99 retry(`label`)
- session.py:104 retry(`'discover_results'`)
- session.py:112 pull_operator(`'pull_operator_' + str(int(time.time()))`)
- session.py:129 retry(`'stop_host_sampler'`)
- session.py:130 pull_operator(`'pull_operator_final'`)
- session.py:134 retry(`'remove_remote_operator'`)
- session.py:151 cmd(`'release_idle_flag'`)
- session.py:163 cmd(`'stop_attempt' + str(k)`)
- session.py:164 cloud(`'final_state_' + str(k)`)
- session.py:166 cloud(`'final_state_0'`)
- session.py:170 cmd(`'fuse_disarm'`)
- session.py:175 cmd(`'final_timers'`)
- session.py:176 cmd(`'final_timers_enabled'`)
- session.py:187 must(`'local_pins'`)
- session.py:188 must(`'local_sync_verify'`)
- session.py:189 cloud(`'prestart_state'`)
- session.py:190 cmd(`'prestart_timers'`)
- session.py:192 cmd(`'prestart_timers_enabled'`)
- session.py:202 cloud(`'immediate_prestart_state'`)
- session.py:203 must(`'immediate_local_pins'`)
- session.py:204 must(`'immediate_local_sync_verify'`)
- session.py:205 cmd(`'immediate_timers'`)
- session.py:207 cmd(`'immediate_timers_enabled'`)
- session.py:210 must(`'spot_price'`)
- session.py:223 must(`'fuse_syntax'`)
- session.py:224 must(`'fuse_arm'`)
- session.py:226 must(`'fuse_readback'`)
- session.py:227 must(`'fuse_deadline_readback'`)
- session.py:231 must(`'start'`)
- session.py:232 retry(`'ssh_ready'`)
- session.py:233 cloud(`'running_state'`)
- session.py:236 retry(`'sync_exact_files'`)
- session.py:237 retry(`'remote_sync_verify'`)
- session.py:238 retry(`'remote_pins'`)
- session.py:239 retry(`'remote_preflight'`)
- session.py:240 must(`'local_prerun_pins'`)
- session.py:242 must(`'create_operator_dir'`)
- session.py:245 retry(`'upload_host_sampler'`)
- session.py:249 cmd(`'launch_once'`)
- session.py:253 retry(`'poll_' + str(int(time.time()))`)
- session.py:265 retry(`'remote_postrun_pins'`)
- session.py:270 retry(`'batch_cleanup_inspection'`)

Every source-side read path and parent is indexed in input_parent_index.json; every mark and call-site label is also in local_path_audit.json. Optional Python cache and remote_operator parents were pre-created under the fresh ops directory. dest remains empty.

No unresolved parent path found.

This is the requested static path/parent audit, not execution or a claim about future VM, transport or tool-runtime behavior. It does not execute the session, arm the fuse, access credentials or contact the VM.

Explicit directory reads/pre-created roots: repo root (session.py:6), ops (7), ops/__pycache__ (implicit importer at 8), ops/remote_operator (99). Each directory and its parent exists now; indexed in local_path_audit.json.
