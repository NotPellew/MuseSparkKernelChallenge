Report-only job v3: preparation complete. No VM start, session.py execution/import, fuse arming or lock acquisition.

Written 2026-11-09T18:26:02Z. Ops: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ro_ops_20261109T182313Z`. Local results: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ro_20261109T182313Z` (fresh, empty, writable; prescribed tool create/unlink write probe passed).

Prescribed preparation command, rc 0:

```bash
python3 -I -B /home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_reportonly_20261109_v3/tools/prepare_ops.py --stamp 20261109T182313Z --results-root /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results
```

Check-pins output:

```text
serving/m0e_reportonly_20261109_v3/PREREG.md: OK
serving/m0e_reportonly_20261109_v3/PINS.md5: OK
serving/m0e_reportonly_20261109_v3/MD5SUMS: OK
ALL_PINS_VERIFIED
```

check_pins.sh was independently compared to v3's template with only the three placeholders substituted: PREREG.md 46a963f1b03da07eaebad0c97658be9b; PINS.md5 1cd071e2fa8c3c06d71dbe4702449df3; MD5SUMS 6db2223039751f75962356dc7fc803bf. All four copied operator files are byte-identical to sealed v3. Patch MD5: 8c74d628c594bf6cc44854312005b360.

Launcher chain confirmed: session.py:247 -> serving/m0e_reportonly_20261109_v3/box/detached.sh:23 -> this packet's box/run_ro.sh. No launcher was run. Versus v2, session.py changes the packet paths at 151/247 and extends cleanup inspection at 267-269 to include container_summary (m0e_ro_sum_*). The local filesystem operations, start gates and stop deadlines remain unchanged.

Sync audit PASS: independent expansion agrees with the prescribed tool. 5,605 files = 59 packet files (57 MD5SUMS entries plus PINS.md5 and MD5SUMS) + 5,546 dependencies. Every PINS input is included. All h200/results/ paths, main-job results, previous packets, DECISIONS.log, REPORT.md, reviews and tests/out are excluded. Receipt: sync_scope_audit.json.

Both official configs remain explicitly pinned and match their expected bytes: config.json 961e27a14f54d7b350f56d8f9fec5512; hf_quant_config.json dd082323bf378986a402243f3e3e96a0.

Dependencies outside this job's sealed MD5 coverage remain the same eleven. Checked coverage: direct PINS, external sealed base-tree manifest, all nested packet MD5 tables, and pinned official-metadata MD5s. All eleven have local SHA256 snapshots. T3 previously acknowledged Sol's assessment that these files are unused or neutralised; they are listed without creating a new preparation blocker. The prescribed list was left unchanged.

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

Permissions PASS: 5,605 files o+r; 657 distinct repo-relative parent directories o+rx. Repo root and its ancestors excluded; no chmod. Full modes/owners and empty missing-permission list: preparation_permissions.json.

Local-path audit PASS: 74 explicit runtime path/family entries, 5,605 concrete sync inputs and 5,629 hash-manifest input entries. No unresolved parent/access issue. Complete file:line table: [LOCAL_PATH_AUDIT.md](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ro_ops_20261109T182313Z/LOCAL_PATH_AUDIT.md). Fresh existence/owner/mode/free-space data: local_path_audit.json and input_parent_index.json. The tool's original constant-path receipt is PREPARATION_REPORT.json.

Parent ordering: results root exists before session.py:74 creates raw_results; rsync at 79 creates nested directories/temporaries before hash reads at 86/97. session.py:94 uses mkdir(parents=True) before archive move at 95. ops/remote_operator and __pycache__ were precreated empty. All marks, receipts, inventories, locks, vmctl paths, transient fuse units and emergency_stop.sh/log paths are audited. stop_plan.py:2-3 has no direct filesystem I/O. Source-delta and local-I/O AST comparisons passed before reusing the previously audited path definitions; all metadata was remeasured.

Activation: earliest_utc = `2026-11-09T18:23:15Z` in `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ro_ops_20261109T182313Z/paths.json`, set from date -u as explicitly instructed. The prescribed tool initially writes it empty at tools/prepare_ops.py:172-173; its original PREPARATION_REPORT.json retains that initial value, and activation_preparation.json records the update. owner_go and numerics_only_confirmed are not fields used by this packet and were not added.

Read-only VM check at 2026-11-09T18:24:58Z:

```text
state STOPPED  started-today 0.25 h (cap 24 h)
```

Keeper/watchdog: four inactive; both timers disabled (expected systemctl rc 3/1). Receipt: preparation_readonly_state.json.

Preservation PASS: all 16 earlier ops directories, main-job results, sealed v3 inputs, HOLD_START and .last_start_attempt are unchanged at the recorded check. Both m0e_ro_ops_20261109T150513Z and m0e_ro_ops_20261109T162107Z remain unused. No session.started, start.requested or emergency_stop.sh exists in the new ops directory.

CLAIMED budget (v3 PREREG section 8): expected 9.85-13.10 GPU-min; stop/status watching ends at 28.00 minutes; last-local-command arithmetic ceiling 29.50 minutes, below the 30-minute cap. STOP_NOT_CONFIRMED does not guarantee ended billing. Fresh price, actual locks/fuse arming and all remote runtime checks remain for a separate START. Independent-review GO completeness is not inferred by this preparation.

Exact command, only after separate START:

```bash
python3 -u /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ro_ops_20261109T182313Z/session.py
```

The required final sha256sum -c is performed after writing this handoff; result follows.

Final SHA256 check: rc **0**, 5605 files, 2026-11-09T18:26:02Z. Receipts: final_sync_sha256.json/.rc/.stdout/.stderr.
