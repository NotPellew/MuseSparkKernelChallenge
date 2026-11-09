Companion v2 preparation complete. No VM start, session.py import/execution, fuse arming or lock acquisition.

Written 2026-11-09T20:32:10Z. Ops: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T202327Z`. Local results: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261109T202327Z` (created fresh, empty and writable; actual create/unlink write probe passed).

Followed this packet's SESSION_DIFF.md Preparation. All four operator files were copied from v2 and compared byte for byte. The session copy differs from both v16 and companion v1. Receipt: copy_verification.json; preservation receipt reconfirms v2 identity.

Pin-check output:

```text
serving/m0e_companion_20261109_v2/PREREG_m0e.md: OK
serving/m0e_companion_20261109_v2/PINS_m0e.md5: OK
serving/m0e_companion_20261109_v2/MD5SUMS_m0e: OK
ALL_PINS_VERIFIED
```

check_pins.sh is exactly the v2 template with its three placeholders replaced: PREREG_m0e.md 39185c55ff026e66d3693a87a33c6df0; PINS_m0e.md5 69dd6b06d306fe96ee3e2105d69d29ce; MD5SUMS_m0e 03a978f2a19f1d7f9fa156b696e808bc. Patch MD5: 8c74d628c594bf6cc44854312005b360.

Launcher verified: session.py:316 -> serving/m0e_companion_20261109_v2/box/detached.sh:15 -> v2 box/run_m0e.sh. No launcher ran. The normalized source diff has exactly the four documented supervision/fuse changes; line mappings and full diff are in session_line_map_v1_v2.json and session_v1_v2.diff.

The new wrapper is present in the sealed copy: members/kill_left/end_group/run_group at session.py:28-84, cmd at 85-93 (interrupted event 89, survivor event 91). The fuse is generated at 281-290, with stop TERM/KILL 170/180 s and status 55/60 s. These are static/source confirmations, not runtime tests.

Independent exact sync expansion: 5661 files (109 packet files plus 5552 dependencies), every current PINS input included. Main-job results and all h200/results/ paths excluded. Whole directories are expanded except __pycache__, as prescribed. Mutable packet metadata remains included under that rule; late additions, if any, are in late_packet_metadata_refresh.json.

All eight companion test files plus pytest.ini are present, MD5-verified against manifest/companion_tests.md5, and pinned:

- `serving/m0e_companion_20261109_v2/companion/test/pytest.ini`
- `serving/m0e_companion_20261109_v2/companion/test/registered/kernels/ops/moe/test_muse_spark_wgs.py`
- `serving/m0e_companion_20261109_v2/companion/test/registered/unit/layers/moe/muse_spark_wgs/test_admission.py`
- `serving/m0e_companion_20261109_v2/companion/test/registered/unit/layers/moe/muse_spark_wgs/test_lifecycle.py`
- `serving/m0e_companion_20261109_v2/companion/test/registered/unit/layers/moe/muse_spark_wgs/test_packing.py`
- `serving/m0e_companion_20261109_v2/companion/test/registered/unit/layers/moe/muse_spark_wgs/test_runner_dispatch.py`
- `serving/m0e_companion_20261109_v2/companion/test/registered/unit/layers/moe/muse_spark_wgs/test_selftest_launches.py`
- `serving/m0e_companion_20261109_v2/companion/test/registered/unit/layers/moe/muse_spark_wgs/test_selftest_stats.py`
- `serving/m0e_companion_20261109_v2/companion/test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py`

Permissions PASS: 5661 files o+r, 668 distinct repo-relative parent directories o+rx; repo root and ancestors excluded. Empty missing-permission list; no chmod. Full mode/owner receipt: preparation_permissions.json.

Local-path audit PASS: 79 path/family entries; 5661 concrete sync inputs; no unresolved parent/access issues. [V2 file:line table](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T202327Z/LOCAL_PATH_AUDIT.md). Ownership, modes, writability and free space are measured in local_path_audit.json; every concrete input is in input_parent_index.json.

V2 parent ordering: results root exists before session.py:135 makes raw_results. Rsync at 140 creates nested paths before hashes at 147/158. Archive parents use mkdir(parents=True) at 155 before move at 156. ops/remote_operator and __pycache__ precreated empty. All 24 mark and 51 command-label call sites are indexed with current v2 lines. Locks are at 243-244; HOLD_START is copied at 246; restored at 216-217; moved only at 298 on an authorised start.

New runtime reads are explicitly covered: /proc enumeration at 30, /proc/<pid>/stat at 33, /proc/<pid>/environ at 36. Kernel creates their process parents before enumeration; disappearing or inaccessible entries are caught at 37. Preparation inspected representative stat metadata only; no environment contents were read or copied. Command tokens and pipes have no named persistent pid/token files.

The fuse creates emergency_stop.sh and appends emergency_stop.log inside existing ops, reads hold_original created at 246, restores h200/HOLD_START under its existing parent, then invokes audited vmctl calls. TERM/KILL supervision adds no persistent filesystem paths. The stop-plan functions are unchanged from companion v1.

Dependency coverage: 24 synced dependencies are outside the companion v2 seal coverage; 14 are covered by independently verified upstream v16 pins or its pinned official metadata. v16 outer seals, PINS and MD5SUMS were rechecked. Full current-only and inherited-only lists: sync_scope_audit.json. Outside both current and verified inherited coverage (10):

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

All sync files have local SHA256 snapshots. SESSION_DIFF section 17 says the inherited extra dependency lines are synced unused. The prescribed list and all sealed files were left unchanged.

Activation: earliest_utc = `2026-11-09T20:23:27Z` in `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T202327Z/paths.json`, from the preparation-time date -u reading as instructed. owner_go and numerics_only_confirmed are not fields used by this operator and were not added.

Read-only VM check at 2026-11-09T20:30:24Z:

```text
state STOPPED  started-today 0.25 h (cap 24 h)
```

Keeper/watchdog: four inactive; both timers disabled (expected systemctl rc 3/1). Receipt: preparation_readonly_state.json.

Preservation PASS: all 18 earlier ops directories, main-job results, sealed companion v2 inputs, HOLD_START and .last_start_attempt were unchanged at the recorded check. Companion v1 m0e_ops_20261109T193336Z remains unused. No session.started, start.requested or emergency_stop.sh exists here.

CLAIMED PREREG budget: expected 7.62-10.35 GPU-min, stop/status watching ends at 27.50 min, last-local-command arithmetic ceiling 29.00 min, below the 30-min cap. STOP_NOT_CONFIRMED is not a guarantee of ended billing. Actual process-supervision/fuse behaviour, locks, fresh price and all remote runtime behaviour remain for an authorised START. Independent review GO completeness is not inferred. No desk parser was run.

Exact command, only after separate START:

```bash
python3 -u /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261109T202327Z/session.py
```

Final sha256sum -c follows; exact result and receipts are appended below.

Final SHA256: rc **0**, 5661 files, 2026-11-09T20:32:11Z. Receipts: final_sync_sha256.json/.rc/.stdout/.stderr.
