# Companion v3 operator preparation

Checked 2026-11-09T21:24:05Z. PREPARATION ONLY. Await a separate START.

Ops: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T211746Z`
Results: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261109T211746Z` (fresh, empty, writable).
earliest_utc: `2026-11-09T21:17:46Z`. No owner_go/numerics_only_confirmed fields in this harness; GO and numerics exemption remain external authority.

## Checks

- `ALL_PINS_VERIFIED`; current packet seals: PREREG `ac235dd14710844383d81838d39e90d9`, PINS `14a97e0a087949e5b36ee1d9c702bd85`, MD5SUMS `f148ca596c2869dcc064a118924c1063`.
- session.py, stop_plan.py, remote_preflight.sh and host_memory.sh equal the sealed v3 source bytes. check_pins.sh equals its template after exactly the three seal substitutions. session.py differs from v16 and companion v2.
- Exact prescribed sync expansion: 5661 files (109 packet, 5552 dependencies). Eight companion Python files and pytest.ini included; all h200/results paths excluded, including main-job results.
- Permissions: 5661 files o+r, 668 repo-relative parent directories o+rx; zero failures. Repo root and its ancestors excluded.
- Local path audit: 85 entries, 24 mark call sites, 51 command-label call sites; zero unresolved parent/access issues. See LOCAL_PATH_AUDIT.md, local_path_audit.json and input_parent_index.json.
- Results root exists before session.py:146 (mkdir without parents=True); rsync:151 creates nested paths before hash reads:158. Incremental-only archive parents:166 use parents=True before move:167.
- Ops receipt/log/mark parents exist (session.py:18-22,102,139-140,154-169,207,271-272,301-321,371). Fuse script/log parents exist; hold_original is copied at 272 before fuse read/restore at 313. Transient unit parent exists; app.slice exists, with readable events/procs controls and writable kill control by stat/access checks only (session.py:34-54,61-67,313-321).
- stop_plan.py has no direct filesystem I/O (24,51-152). vmctl.sh uses existing h200/results and h200 parents for lock/start/log/HOLD paths; full inventory and metadata are in the audit.
- Preservation: 19 earlier ops directories, 62 packet files, main results, HOLD_START and .last_start_attempt unchanged; no run marker or fuse artifact in new ops.

## Read-only states

- User manager answers. is-system-running: `degraded` (rc 1). Version: `259.9-0ubuntu0.1` (rc 0). ControlGroup query: rc 0, `/user.slice/user-1000.slice/user@1000.service`.
- No scope was created during preparation. Actual transient scope creation/command execution remains unverified until START. No manager reset, repair, restart or cgroup writes were performed.
- VM: `state STOPPED  started-today 0.25 h (cap 24 h)` (rc 0). Keeper/watchdog timers and services: inactive; timers: disabled.

## Launcher and preconditions

- session.py:347 launches serving/m0e_companion_20261109_v3/box/detached.sh; detached.sh:15 launches this packet's run_m0e.sh.
- New command containment uses manager ControlGroup lookup at session.py:34-36 and its per-command scopes at 61-95. Failure records OPERATOR_COMMAND_NOT_CONTAINED and returns 125. Cleanup split/finally:226-264; scoped fuse:313-321. All are v3 bytes.
- Before VM start: nonblocking exclusive locks:269-270; HOLD_START:271-272; pins:274,290; local SHA:275,291; STOPPED:276,289; inactive/disabled timers:277-280,292-295; valid earliest_utc and wait:282-287; one-hour spacing:288; price quote uniqueness/USD/GPU hour/0 <= price < 3:298-303; syntax/armed active fuse/deadline readback:323-327; price freshness <=20 s:328; only then HOLD rename:329 and start:330-331.

## Dependencies outside current and inherited seals

24 external files are outside direct/current seal coverage; 14 are covered by independently verified v16/realprobe pins, leaving 10 below. All are in the prescribed sync list and have local SHA256 hashes. No changes were made to remove or modify them. See sync_scope_audit.json for the complete coverage inventory.

- `serving/m0_20261104_realprobe/manifest/compare.json`
- `serving/m0_20261104_realprobe/manifest/fetch_plan.json`
- `serving/m0_20261104_realprobe/manifest/header_requests.jsonl`
- `serving/m0_20261104_realprobe/manifest/mirror_trees.json`
- `serving/m0_20261104_realprobe/manifest/official_tree.json`
- `serving/m0_20261104_realprobe/manifest/pin_manifest.log`
- `serving/sglang/python/sglang/srt/environ.py`
- `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py`
- `serving/sglang/python/sglang/srt/layers/muse_spark_fp4_moe.py`
- `serving/sglang/python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py`

The broad directory sync also includes unsealed packet report/review/test-output metadata; enumerated separately in sync_scope_audit.json. Coverage here is the packet and its verified inherited pin closure, not an assertion about unrelated historical seals.

## Budget (PREREG claims, not measurements of this unrun job)

Expected 7.62–10.35 GPU-min; last stop-watch 27.50 min; local arithmetic ceiling 29.00 min under the 30 GPU-min cap. STOP_NOT_CONFIRMED does not guarantee cloud shutdown.

## Start command — only after START

```bash
python3 -u /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T211746Z/session.py
```

## Preparation-only helper correction

The dependency helper initially looked for official config files one directory too high (manifest/config.json). Its local path was corrected to manifest/official/config.json and the complete helper reran successfully. No sealed or operator-copy file was changed.


Final `sha256sum -c local_sync_sha256.txt`: rc 0, 5661 OK lines.
