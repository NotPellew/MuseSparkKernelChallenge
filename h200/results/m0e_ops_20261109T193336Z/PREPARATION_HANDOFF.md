Companion GPU-test job: preparation complete; no VM start, session.py execution/import, fuse arming or lock acquisition.

Written 2026-11-09T19:44:48Z. Ops: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T193336Z`. Local results: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261109T193336Z` (fresh, empty, writable; actual create/unlink write probe passed).

Prepared manually per this packet's SESSION_DIFF.md Preparation and section 17, using v16's procedure. No superseded report-only prepare tool was used.

Pin-check output:

```text
serving/m0e_companion_20261109/PREREG_m0e.md: OK
serving/m0e_companion_20261109/PINS_m0e.md5: OK
serving/m0e_companion_20261109/MD5SUMS_m0e: OK
ALL_PINS_VERIFIED
```

The three template substitutions are exactly PREREG_m0e.md 900fd9b4be72754a7abc366c6f8fd1a2, PINS_m0e.md5 80a7b3bda753d91a934d1b0818dc61be, MD5SUMS_m0e 22baf651a376ff78ea266bbca2fdfec0. Four operator copies are byte-identical (copy_verification.json). Patch MD5: 8c74d628c594bf6cc44854312005b360.

Launcher verified: session.py:247 -> serving/m0e_companion_20261109/box/detached.sh:15 -> this packet's box/run_m0e.sh. session.py differs from v16 only at packet paths 151/247. The stop-plan functions are AST-identical to v16; only stage constants change to COMP_CAP=1050, BOX_HARD_END=1140. remote_preflight.sh and host_memory.sh are v16's bytes.

Sync: 5647 files = 95 packet files + 5552 dependencies. Exact expansion follows the whole directories in SYNC_FILES.txt, excluding __pycache__. All PINS inputs are included; every h200/results/ path and main-job result is excluded. Eight companion test files and pytest.ini match manifest/companion_tests.md5 and PINS:

- `serving/m0e_companion_20261109/companion/test/pytest.ini`
- `serving/m0e_companion_20261109/companion/test/registered/kernels/ops/moe/test_muse_spark_wgs.py`
- `serving/m0e_companion_20261109/companion/test/registered/unit/layers/moe/muse_spark_wgs/test_admission.py`
- `serving/m0e_companion_20261109/companion/test/registered/unit/layers/moe/muse_spark_wgs/test_lifecycle.py`
- `serving/m0e_companion_20261109/companion/test/registered/unit/layers/moe/muse_spark_wgs/test_packing.py`
- `serving/m0e_companion_20261109/companion/test/registered/unit/layers/moe/muse_spark_wgs/test_runner_dispatch.py`
- `serving/m0e_companion_20261109/companion/test/registered/unit/layers/moe/muse_spark_wgs/test_selftest_launches.py`
- `serving/m0e_companion_20261109/companion/test/registered/unit/layers/moe/muse_spark_wgs/test_selftest_stats.py`
- `serving/m0e_companion_20261109/companion/test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py`

Permissions PASS: 5647 files o+r, 667 repo-relative parent directories o+rx, excluding repo root and ancestors. No missing permissions; no chmod. Full modes/owners: preparation_permissions.json.

Local-path audit PASS: 75 runtime paths/families, 5647 concrete sync inputs and 5,613 hash-manifest entries; no unresolved parent/access issue. [Complete file:line audit](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T193336Z/LOCAL_PATH_AUDIT.md). Fresh existence, owner, mode, writable-parent and free-space records: local_path_audit.json and input_parent_index.json.

Parent ordering: dest exists before session.py:74 mkdir(raw_results). Rsync at 79 creates nested directories/temporaries before hash reads at 86/97, including 40_companion/{gpu,cpu}/**. Archive parents use mkdir(parents=True) at 94 before move at 95. remote_operator and __pycache__ were precreated empty. All marks, command receipts, inventories, locks, vmctl paths, transient fuse units and generated emergency_stop.sh/log/HOLD_START restore paths are audited. stop_plan.py has no own filesystem I/O. Prior path definitions were reused only after source identity checks; metadata was remeasured.

Dependency coverage: 24 dependencies are outside the companion packet's own sealed MD5 coverage. Fourteen are covered by verified v16 pins or v16's pinned official metadata; v16's three outer seals, PINS and MD5SUMS were independently verified. The full current-only and inherited-only lists are in sync_scope_audit.json.

Outside both companion and verified upstream v16 coverage (10):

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

All dependencies have local SHA256 snapshots. SESSION_DIFF section 17 explicitly says the extra inherited sync lines are unused. tensor_map.json is covered by v16, unlike the earlier report-only-only coverage calculation. No sealed packet or prescribed sync list was modified.

Preparation notes: after the interruption, saved receipts and empty results were checked before continuing. The first inventory check found no drift. A later final check detected REVIEW_sol.md arriving; the snapshot was refreshed, then pins, permissions and the full path audit reran successfully (final_snapshot_refresh.json). This v16 directory expansion includes unsealed metadata; its exact list is in sync_scope_audit.json. An initial coverage assertion incorrectly assumed the report-only list would be identical; it was corrected using the verified v16 pin closure. Required pin checks remained successful.

Activation: earliest_utc = `2026-11-09T19:33:36Z` in `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T193336Z/paths.json`, from the creation-time date -u reading as instructed. owner_go and numerics_only_confirmed are not fields used by this operator and were not added.

Read-only VM check at 2026-11-09T19:41:04Z:

```text
state STOPPED  started-today 0.25 h (cap 24 h)
```

Keeper/watchdog: four units inactive; both timers disabled (expected systemctl rc 3/1). Receipt: preparation_readonly_state.json.

Preservation PASS at the recorded check: all 17 earlier ops dirs, all report-only ops dirs unused, main-job results, sealed companion inputs, HOLD_START and .last_start_attempt unchanged. In particular m0e_ro_ops_20261109T182313Z remains unused and unchanged. No session.started, start.requested or emergency_stop.sh exists here.

CLAIMED PREREG section 5 budget: expected 7.62-10.35 GPU-min; stop/status watching ends at 27.50 min; last-local-command arithmetic ceiling 29.00 min, under 30. STOP_NOT_CONFIRMED is not a guarantee of ended cloud billing. Fresh price, actual locks/fuse and all remote runtime behaviour remain for a separate START. Independent-review GO completeness is not inferred. T3's post-fetch desk parser was not run.

Exact start command, only after separate START:

```bash
python3 -u /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T193336Z/session.py
```

Final sha256sum -c follows this report; result is appended below.

Final SHA256: rc **0**, 5647 files, 2026-11-09T19:44:48Z. Receipts: final_sync_sha256.json/.rc/.stdout/.stderr.
