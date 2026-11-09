Report-only job v2: preparation complete; no VM start or session.py execution/import.

Written 2026-11-09T16:23:52Z. Ops: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ro_ops_20261109T162107Z`. Local results: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ro_20261109T162107Z` (fresh, empty, writable; prescribed tool create/unlink write probe passed).

Prescribed preparation command, rc 0:

```bash
python3 -I -B /home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_reportonly_20261109_v2/tools/prepare_ops.py --stamp 20261109T162107Z --results-root /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results
```

Check-pins output:

```text
serving/m0e_reportonly_20261109_v2/PREREG.md: OK
serving/m0e_reportonly_20261109_v2/PINS.md5: OK
serving/m0e_reportonly_20261109_v2/MD5SUMS: OK
ALL_PINS_VERIFIED
```

check_pins.sh was independently compared to v2's template with only the three placeholders substituted: PREREG.md 401af2520c7129780b2a056288ce3838, PINS.md5 bc4c5c0de6110fb51b709dcb4572b6d6, MD5SUMS 2176ec55c2526e1a06ee36eeb0afb1d1. All four copied operators are byte-identical to sealed v2. Patch MD5 remains 8c74d628c594bf6cc44854312005b360.

Correct launcher chain: session.py:247 -> serving/m0e_reportonly_20261109_v2/box/detached.sh:23 -> this packet's box/run_ro.sh. No launch was executed. Compared with the first packet, session.py changes only the two packet paths at 151 and 247; no start-gate change.

Independent exact sync expansion: 5,600 files = 54 packet files (52 sealed MD5SUMS entries plus PINS.md5 and MD5SUMS) + 5,546 dependencies. All h200/results/ paths, the main-job results, previous packets, DECISIONS.log, REPORT.md, reviews and tests/out are excluded. Receipt: sync_scope_audit.json. All synced files have local SHA256 snapshots.

Both official config files are explicitly pinned in v2 PINS.md5 and their current bytes match:

- official/config.json: 961e27a14f54d7b350f56d8f9fec5512
- official/hf_quant_config.json: dd082323bf378986a402243f3e3e96a0

Dependencies still outside this job's sealed MD5 closure: the same eleven as the first preparation. Coverage includes PINS, the external sealed base-tree manifest, all nested packet MD5 tables, and pinned official-metadata MD5s. No matching digest for these eleven was found in any of those sealed MD5 tables. As acknowledged by the current T3/user instruction and v2 PREREG section 1, Sol confirmed them unused or neutralised. They are listed without introducing a new preparation blocker; the prescribed sync list was not altered.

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

Permissions PASS: all 5,600 synced files o+r; all 657 distinct repo-relative parent directories o+rx, excluding the repo root and its ancestors. Missing-permission list empty; no chmod. Full modes/owners: preparation_permissions.json.

Local-path audit PASS: 74 runtime path/family entries, 5,600 concrete sync inputs and 5,621 hash-manifest entries, with no unresolved parent/access issue. Fresh existence, owner, mode and free-space records: local_path_audit.json and input_parent_index.json. Full file:line table: [LOCAL_PATH_AUDIT.md](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ro_ops_20261109T162107Z/LOCAL_PATH_AUDIT.md).

Parent ordering: results root exists before session.py:74 creates raw_results; rsync at 79 creates nested directories and temporaries before hash reads at 86/97. Archive parents use mkdir(parents=True) at 94 before move at 95. ops/remote_operator and __pycache__ were precreated empty. All marks, command receipts, inventories, locks, vmctl paths, transient fuse units and emergency_stop.sh/log paths are covered. stop_plan.py:2-3 has no own filesystem I/O. Its pure functions and the local filesystem expressions in session.py were compared with the previously audited main-job sources before reusing path-family definitions; metadata was remeasured.

Activation: earliest_utc = `2026-11-09T16:21:08Z` in `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ro_ops_20261109T162107Z/paths.json`, set from date -u under the explicit current preparation instruction. The prescribed tool initially writes it empty (tools/prepare_ops.py:172-173), and its original PREPARATION_REPORT.json still records that initial state; activation_preparation.json records the change. owner_go and numerics_only_confirmed are not fields used by this packet and were not added.

Read-only VM check at 2026-11-09T16:22:45Z:

```text
state STOPPED  started-today 0.25 h (cap 24 h)
```

Keeper/watchdog units: four inactive; both timers disabled (expected systemctl rc 3/1). State receipts: preparation_readonly_state.json.

Preservation PASS: all 15 earlier ops directories, including the unused first report-only ops directory m0e_ro_ops_20261109T150513Z, main-job results, sealed v2 inputs, HOLD_START and .last_start_attempt remain unchanged at the recorded check. No session.started, start.requested or emergency_stop.sh exists in this new ops directory.

CLAIMED budget (v2 PREREG section 8): expected 9.85-13.10 GPU-min; end of stop/status watching at 28.00 minutes; last-local-command arithmetic ceiling 29.50 minutes, below the 30-minute cap. STOP_NOT_CONFIRMED does not guarantee ended cloud billing. Fresh price, actual lock acquisition, fuse arming/readback and remote runtime checks remain for an explicitly authorised start. Independent-review GO completeness is not inferred here.

Exact start command, only after separate START:

```bash
python3 -u /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ro_ops_20261109T162107Z/session.py
```

The final sha256sum -c is run after writing this handoff; result follows.

Final SHA256 check: rc **0**, 5600 files, 2026-11-09T16:23:52Z. Receipts: final_sync_sha256.json/.rc/.stdout/.stderr.
