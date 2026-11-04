# M0d single-H200 operator report (round 13)

Written 2026-11-04 00:37:01 UTC after `date -u`.

**QUALIFICATION PASS (requested stages 1,2,3,4,5,6; local=0; mode: box)**

- Authorization: Yannic AskUserQuestion Yes, 2026-11-03 ~18:10 UTC: exactly one reviewed M0d qualification batch automatically at eu-north1 preemptible H200 spot price strictly under $3/GPU-h through 2026-11-04; one start attempt, VM stopped afterwards. Sol r13 and Kimi r13: OK TO RUN.
- Command: `bash serving/m0_20261103/box/run_m0_qual.sh --fix-perms`, in box mode. No `--real-ckpt` was supplied.
- Operator session reused from `h200/results/m0qual_ops_20261103T142420Z/session.sh`; changes limited to paths, pins and budget/fuse deadline. Exclusive ensure/window/operations locks held throughout.
- MEASURED VM start request 2026-11-04T00:16:53Z; stop request 2026-11-04T00:35:45Z; STOPPED observed 2026-11-04T00:36:10Z.
- MEASURED SSH ready 2026-11-04T00:17:58Z; launcher 2026-11-04T00:18:08Z to 2026-11-04T00:35:41Z; fetch complete 2026-11-04T00:35:45Z.
- MEASURED fresh gated price $2.5/GPU-h at 2026-11-04T00:16:53.425550+00:00; quote effective 2026-11-03T23:41:00Z; gate pass True.
- CALCULATED conservative VM interval 1157 s = **19.283 GPU-min**, cost **$0.803472** at the admission price. Start request through confirmed STOPPED includes boot, sync, fetch and shutdown; this is not the invoice or kernel runtime.
- Session cap 120 minutes. Independent systemd-user stop fuse at 2026-11-04T02:16:53Z (start + 120 min); execution capped at budget minute 110 for fetch/stop reserve.

VM control events (MEASURED, copied by script):

- 2026-11-04T00:17:21+00:00 START by orchestrator (was STOPPED)
- 2026-11-04T00:36:10+00:00 STOP by orchestrator

All stage verdicts / exit codes / clock validity below are copied by script from fetched `SUMMARY.json`. P4 clocks are reported; timing is gated by its independent per-round NVML clock rule.

| Stage | Status | Verdict | Exit code | P4 clocks | Timing clock |
|---|---|---|---|---|---|
| build | OK | PASS | 0 | VALID | N/A |
| numerics | OK | PASS | 0 | INVALID | N/A |
| soak | OK | PASS | 0 | INVALID | N/A |
| timing | OK | REPORT | 0 | INVALID | VALID |
| nsys | OK | REPORT | 0 | VALID | N/A |
| controls | OK | PASS | 0 | VALID | N/A |
| startup | OK | PASS | 0 | INVALID | N/A |

- Qualification launcher exit 0; operator session exit 0.

Pins and transport (MEASURED):

- `MD5SUMS_ALL` `619aea4563351328769e5938fc2a6799`: 442 entries; `box/PINS.md5` `07fd0b7438dcab551db87ea56ed5e5ab`: 19 entries. Every entry verified locally before sync and remotely before execution and after the batch.
- `box/m0_box.py` `65a867d716b99ea4140c6e798d6fd2ca`; `box/run_m0_qual.sh` `cfe7e43f05b67d705e7080912647a49e`.
- M0d module `36e9d2b9711455b78be3d1de0f9525e4`; M0d patch `d3dc7926f67935872d8a0234ffd25c6b`.
- Sync: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261104T001640Z/sync_files.txt`, `local_sync_sha256.txt`, `remote_sync_verify.log` and `sync_summary.json`. Current launcher/README dependency closure plus every MD5SUMS_ALL/PINS entry; complete SGLang Python runtime; no broad repository sync.
- Fetch: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261104T001640Z/remote_inventory.sha256`, `fetch_verify.log`, `fetch_inventory.json`; SHA256 and exact regular-file inventory verified before adding this operator report.
- Original remote results: `/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261104T001809Z_k7t7GO`; full local results: `h200/results/m0qual_20261104T001640Z`.
- Operator receipts: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261104T001640Z`. Frozen serving artifacts were not modified.

Key numbers (MEASURED; extracted by this script from stage JSON):

- Build and cold startup: `{"all_forwards_finite": true, "child_primary_ctx": [0], "extra_build_failures": 0, "extra_builds": 10, "extra_wall_s": 124.54, "forwards": 36, "rank_records": 8, "ranks_wall_s": 125.94, "stock_calls": [{"T": 1, "first_s": 214.88, "second_s": 0.001}, {"T": 4, "first_s": 0.139, "second_s": 0.001}, {"T": 8, "first_s": 0.327, "second_s": 0.001}, {"T": 32, "first_s": 0.229, "second_s": 0.001}, {"T": 128, "first_s": 0.001, "second_s": 0.001}, {"T": 256, "first_s": 0.001, "second_s": 0.001}, {"T": 385, "first_s": 0.001, "second_s": 0.001}, {"T": 1024, "first_s": 0.001, "second_s": 0.001}], "stock_first_calls_s": 226.01, "stock_prepare_s": 10.42}`.
- M0d vs stock worst vs_marlin: 0.0010260064677906334; case `{"T": 1, "case": "T1", "class": "std", "config": "default", "kind": "late", "lo": 96, "variant": "m0d"}`; bounds `{"batch": 0.0015, "bit": 0.9, "row": 0.0075}`.
- M0d vs stock worst row_vs_marlin: 0.0028710310212355719; case `{"T": 16384, "case": "T16384", "class": "std", "config": "default", "kind": "board", "lo": 96, "variant": "m0d"}`; bounds `{"batch": 0.0015, "bit": 0.8998645782470703, "row": 0.0075}`.
- M0d vs stock worst expert_vs_marlin: 0.001999940195625014; case `{"T": 32, "case": "iso32", "class": "iso", "config": "default", "kind": "early", "lo": 96, "variant": "m0d"}`; bounds `{"batch": 0.0015, "bit": 0.9, "expert": 0.004, "row": 0.0075}`.
- Lowest M0d vs stock bit-identical share: `{"case": {"T": 1, "case": "T1", "class": "std", "config": "default", "kind": "late", "lo": 96, "variant": "m0d"}, "floor": 0.9, "stock_aa": 1.0, "value": 0.930419921875}`.
- M0d vs frozen M0c (report only): `{"bit_identical": 32, "cases": 36, "max_rel_l2": 8.02002864927058e-05, "minimum_bit_share": 0.9993419647216797}`.
- Candidate inventory 453/453; independent reference identical to module oracle 453/453; nonfinite 0; all oracles finite True.

M0d soak BIT-EXACT (gated): every queued output equals its first synced output bitwise; every synced repeat also equals it. Counts copied from JSON:

| Config | T | Synced mismatches | Queued mismatches | Max differing elements | Minimum bit share |
|---|---|---|---|---|---|
| default | 1 | 0 | 0 | 0 | 1.0 |
| default | 4 | 0 | 0 | 0 | 1.0 |
| default | 8 | 0 | 0 | 0 | 1.0 |
| default | 16 | 0 | 0 | 0 | 1.0 |
| default | 32 | 0 | 0 | 0 | 1.0 |
| default | 128 | 0 | 0 | 0 | 1.0 |
| default | 256 | 0 | 0 | 0 | 1.0 |
| swapped | 1 | 0 | 0 | 0 | 1.0 |
| swapped | 4 | 0 | 0 | 0 | 1.0 |
| swapped | 8 | 0 | 0 | 0 | 1.0 |
| swapped | 16 | 0 | 0 | 0 | 1.0 |
| swapped | 32 | 0 | 0 | 0 | 1.0 |
| swapped | 128 | 0 | 0 | 0 | 1.0 |
| swapped | 256 | 0 | 0 | 0 | 1.0 |

- Prefill bit counts: `[{"T": 383, "bits_differ": 0, "pass": true, "reps": 50}, {"T": 384, "bits_differ": 0, "pass": true, "reps": 50}, {"T": 385, "bits_differ": 0, "pass": true, "reps": 50}, {"T": 400, "bits_differ": 0, "pass": true, "reps": 50}, {"T": 768, "bits_differ": 0, "pass": true, "reps": 50}, {"T": 1024, "bits_differ": 0, "pass": true, "reps": 50}, {"T": 16384, "bits_differ": 0, "pass": true, "reps": 8}]`.
- Stock soak determinism (report only): `{"note": "REPORT ONLY: stock Marlin under the candidate soak's procedure; never gated (T3, round 13)", "runs": [{"K": 16, "N": 2000, "T": 1, "bit_repeatable": true, "inputs_nondeterministic": 0, "max_vs_synced": 0.0, "nonfinite": 0, "queued_bits_differ": 0, "queued_bits_max_elems": 0, "synced": 3, "synced_bits_differ": 0, "synced_spread_max": 0.0}, {"K": 16, "N": 2000, "T": 4, "bit_repeatable": true, "inputs_nondeterministic": 0, "max_vs_synced": 0.0, "nonfinite": 0, "queued_bits_differ": 0, "queued_bits_max_elems": 0, "synced": 3, "synced_bits_differ": 0, "synced_spread_max": 0.0}, {"K": 16, "N": 2000, "T": 8, "bit_repeatable": true, "inputs_nondeterministic": 0, "max_vs_synced": 0.0, "nonfinite": 0, "queued_bits_differ": 0, "queued_bits_max_elems": 0, "synced": 3, "synced_bits_differ": 0, "synced_spread_max": 0.0}, {"K": 16, "N": 2000, "T": 16, "bit_repeatable": false, "inputs_nondeterministic": 8, "max_vs_synced": 0.00016854229524694399, "nonfinite": 0, "queued_bits_differ": 297, "queued_bits_max_elems": 212, "synced": 3, "synced_bits_differ": 3, "synced_spread_max": 0.00016854229524694399}, {"K": 16, "N": 2000, "T": 32, "bit_repeatable": false, "inputs_nondeterministic": 9, "max_vs_synced": 0.0003108816105063041, "nonfinite": 0, "queued_bits_differ": 534, "queued_bits_max_elems": 1085, "synced": 3, "synced_bits_differ": 5, "synced_spread_max": 0.00021843587296770206}, {"K": 16, "N": 2000, "T": 128, "bit_repeatable": false, "inputs_nondeterministic": 9, "max_vs_synced": 0.00029640316389089585, "nonfinite": 0, "queued_bits_differ": 1121, "queued_bits_max_elems": 3208, "synced": 3, "synced_bits_differ": 18, "synced_spread_max": 0.0002179807515225954}, {"K": 16, "N": 2000, "T": 256, "bit_repeatable": false, "inputs_nondeterministic": 13, "max_vs_synced": 0.0003112171669834794, "nonfinite": 0, "queued_bits_differ": 1618, "queued_bits_max_elems": 6792, "synced": 3, "synced_bits_differ": 26, "synced_spread_max": 0.00025455058163048274}]}`.
- Soak counts: `{"bit_exact_rule": true, "mandatory_soak_complete": true, "mixed_bits_differ": 0, "mixed_fail": 0, "mixed_steps": 2000, "mixed_synced_fail": 0, "prefill_bits_differ": 0, "prefill_repeats": 308, "prefill_run_fail": 0, "prefill_run_pass": 7, "queued_bits_differ": 0, "queued_fail": 0, "queued_total": 28000, "run_fail": 0, "run_pass": 14, "synced_bits_differ": 0, "synced_fail": 0, "synced_total": 672}`.

| Config | T | Queued total | Fail | Synced fail | Pass |
|---|---|---|---|---|---|
| default | 1 | 2000 | 0 | 0 | True |
| default | 4 | 2000 | 0 | 0 | True |
| default | 8 | 2000 | 0 | 0 | True |
| default | 16 | 2000 | 0 | 0 | True |
| default | 32 | 2000 | 0 | 0 | True |
| default | 128 | 2000 | 0 | 0 | True |
| default | 256 | 2000 | 0 | 0 | True |
| swapped | 1 | 2000 | 0 | 0 | True |
| swapped | 4 | 2000 | 0 | 0 | True |
| swapped | 8 | 2000 | 0 | 0 | True |
| swapped | 16 | 2000 | 0 | 0 | True |
| swapped | 32 | 2000 | 0 | 0 | True |
| swapped | 128 | 2000 | 0 | 0 | True |
| swapped | 256 | 2000 | 0 | 0 | True |

Timing (MEASURED): paired duration ratios, median [p10, p90]; lower is faster. Absolute medians copied from median_ns / 1000.

| T | Clean / total | Clock | Stock us | M0c us | M0d us | M0d/stock | M0d/M0c |
|---|---|---|---|---|---|---|---|
| 8 | 1000/1000 | VALID | 168.048001826 | 87.136000395 | 88.879998773 | 0.528758564 [0.522484750, 0.534604359] | 1.019885827 [1.002928195, 1.037174745] |
| 32 | 1000/1000 | VALID | 186.143994331 | 111.359998584 | 113.151997328 | 0.607806062 [0.603092767, 0.613503295] | 1.016381656 [1.007439189, 1.025217381] |
| 128 | 1000/1000 | VALID | 481.263995171 | 175.935998559 | 176.799997687 | 0.367233878 [0.361836001, 0.372568616] | 1.003923109 [0.987852878, 1.022057494] |
| 256 | 1000/1000 | VALID | 657.952010632 | 220.640003681 | 220.607995987 | 0.335195267 [0.330965361, 0.338213845] | 0.998412195 [0.987838400, 1.009159607] |

| T | Pair (all reported arms and controls) | Median [p10, p90] |
|---|---|---|
| 8 | m0/stock | 0.517746711 [0.510242448, 0.524301530] |
| 8 | m0b/stock | 0.514700306 [0.507249095, 0.519893390] |
| 8 | m0c/stock | 0.518416311 [0.511645666, 0.524875588] |
| 8 | m0d/m0c | 1.019885827 [1.002928195, 1.037174745] |
| 8 | m0d/stock | 0.528758564 [0.522484750, 0.534604359] |
| 8 | m0d_aa/m0d | 0.972222258 [0.958972548, 0.984510136] |
| 8 | m0d_off/m0d | 0.986569855 [0.960926150, 1.007592164] |
| 8 | m0d_on/m0d | 0.984227646 [0.960734906, 1.010167023] |
| 8 | m0d_swapped/m0d | 0.986344348 [0.955739472, 1.013376650] |
| 32 | m0/stock | 0.593897735 [0.588919292, 0.598762263] |
| 32 | m0b/stock | 0.595751962 [0.590526849, 0.601294933] |
| 32 | m0c/stock | 0.598105871 [0.593488981, 0.603149854] |
| 32 | m0d/m0c | 1.016381656 [1.007439189, 1.025217381] |
| 32 | m0d/stock | 0.607806062 [0.603092767, 0.613503295] |
| 32 | m0d_aa/m0d | 0.982957865 [0.972120514, 0.993813226] |
| 32 | m0d_off/m0d | 0.991500205 [0.975437616, 1.005654553] |
| 32 | m0d_on/m0d | 0.995203865 [0.979471291, 1.009577472] |
| 32 | m0d_swapped/m0d | 0.994066139 [0.975651201, 1.009977205] |
| 128 | m0/stock | 0.361895296 [0.357831732, 0.365411428] |
| 128 | m0b/stock | 0.360621515 [0.357000775, 0.364356566] |
| 128 | m0c/stock | 0.365383355 [0.361526247, 0.369402981] |
| 128 | m0d/m0c | 1.003923109 [0.987852878, 1.022057494] |
| 128 | m0d/stock | 0.367233878 [0.361836001, 0.372568616] |
| 128 | m0d_aa/m0d | 0.994603829 [0.980945472, 1.011380324] |
| 128 | m0d_off/m0d | 0.991997799 [0.968052794, 1.016281259] |
| 128 | m0d_on/m0d | 0.998558454 [0.978854113, 1.017896687] |
| 128 | m0d_swapped/m0d | 0.990130377 [0.975138634, 1.005620015] |
| 256 | m0/stock | 0.331493870 [0.327401449, 0.335905832] |
| 256 | m0b/stock | 0.333082344 [0.331022104, 0.335227552] |
| 256 | m0c/stock | 0.335217310 [0.332536124, 0.338306282] |
| 256 | m0d/m0c | 0.998412195 [0.987838400, 1.009159607] |
| 256 | m0d/stock | 0.335195267 [0.330965361, 0.338213845] |
| 256 | m0d_aa/m0d | 0.993605135 [0.982564810, 1.004852944] |
| 256 | m0d_off/m0d | 0.990153219 [0.978367435, 1.004118821] |
| 256 | m0d_on/m0d | 0.995349497 [0.984521965, 1.006302227] |
| 256 | m0d_swapped/m0d | 0.989184588 [0.977851253, 1.000145173] |

- Expected-clock NVML evidence: `{"applications_sm_mhz": 1980, "enforced_power_limit_w": 700.0, "expected_sm_mhz": 1980, "expected_source": "NVML applications SM clock", "handle": "PCI 00000000:8D:00.0", "max_sm_mhz": 1980}`.
- Per-round clock rule: `{"expected_sm_mhz": 1980, "observed_modal_sm_mhz": 1980, "off_clock_reads": 59, "per_T": {"1": {"clean": 300, "need": 150, "rounds": 300, "verdict": "VALID"}, "1024": {"clean": 300, "need": 150, "rounds": 300, "verdict": "VALID"}, "128": {"clean": 1000, "need": 500, "rounds": 1000, "verdict": "VALID"}, "16": {"clean": 300, "need": 150, "rounds": 300, "verdict": "VALID"}, "16384": {"clean": 0, "need": 20, "rounds": 30, "verdict": "INVALID"}, "256": {"clean": 1000, "need": 500, "rounds": 1000, "verdict": "VALID"}, "32": {"clean": 1000, "need": 500, "rounds": 1000, "verdict": "VALID"}, "385": {"clean": 300, "need": 150, "rounds": 300, "verdict": "VALID"}, "4": {"clean": 300, "need": 150, "rounds": 300, "verdict": "VALID"}, "64": {"clean": 300, "need": 150, "rounds": 300, "verdict": "VALID"}, "8": {"clean": 1000, "need": 500, "rounds": 1000, "verdict": "VALID"}}, "reads": 11660, "slowdown_reads": {"sw_power_cap": 57}, "sm_mhz_seen": [[1470, 2], [1485, 2], [1515, 4], [1575, 6], [1605, 4], [1635, 4], [1650, 3], [1665, 6], [1680, 2], [1695, 6], [1710, 6], [1725, 6], [1740, 4], [1755, 2], [1770, 2], [1980, 11601]], "verdict": "VALID", "why": [], "window_s": 0.25}`.
- Unavailable arms: `null`.
- Complete raw timing: 04_timing/run/timing_raw.csv and timing_rounds.csv. Per-arm absolute medians and clean/all-round statistics are retained in operator_extract.json.

| Other T (report only) | Clean / total | Clock | M0d/stock clean | M0d/stock all rounds |
|---|---|---|---|---|
| 1 | 300/300 | VALID | 0.501278185 [0.463113313, 0.539524961] | 0.501278185 [0.463113313, 0.539524961] |
| 4 | 300/300 | VALID | 0.505421466 [0.497334358, 0.514212537] | 0.505421466 [0.497334358, 0.514212537] |
| 16 | 300/300 | VALID | 0.460790272 [0.455344848, 0.466573805] | 0.460790272 [0.455344848, 0.466573805] |
| 64 | 300/300 | VALID | 0.467000525 [0.462685151, 0.473310636] | 0.467000525 [0.462685151, 0.473310636] |
| 385 | 300/300 | VALID | 0.365048135 [0.362444643, 0.367824253] | 0.365048135 [0.362444643, 0.367824253] |
| 1024 | 300/300 | VALID | 0.714931929 [0.710473894, 0.718946928] | 0.714931929 [0.710473894, 0.718946928] |
| 16384 | 0/30 | INVALID | UNAVAILABLE | 1.000722623 [0.978239484, 1.028531206] |

- Nsys content check: **OK**; range count 36; problems `[]`. Full evidence: 04b_nsys/nsys_check.json, the nonempty nsys report and per-range kernel statistics.

| Control | OK | Detail |
|---|---|---|
| hook, default on: fast path, natives freed, stock repack not called | True | {'stock_calls': [], 'fast': True, 'natives_left': [], 'fast_module_imported': True, 'new_build_dirs': []} |
| hook, master switch off: stock repack, fast module never imported, no build | True | {'stock_calls': ['stock'], 'fast': False, 'natives_left': [], 'fast_module_imported': False, 'new_build_dirs': []} |
| hook, refused layer (group size 32): stock repack, no fast path | True | {'stock_calls': ['stock'], 'fast': False, 'natives_left': [], 'fast_module_imported': True, 'new_build_dirs': []} |
| refusal, bad norm eps 1e-6: stock, tensors unchanged (md5 + pointer), stock output = pristine stock | True | fast=False unchanged=True stock vs pristine 3.9e-05 bit-equal 0.9999 log ['[fast-moe m0d] experts@96: stock Marlin (post_expert_norm eps 1e-06 != 1e-8 (compiled into the kernel))'] |
| refusal, permuted expert map: stock, tensors unchanged (md5 + pointer), stock output = pristine stock | True | fast=False unchanged=True stock vs pristine 3.9e-05 bit-equal 0.9999 log ['[fast-moe m0d] experts@96: stock Marlin (expert map is not one contiguous block of 32)'] |
| refusal, expert TP: stock, tensors unchanged (md5 + pointer), stock output = pristine stock | True | fast=False unchanged=True stock vs pristine 3.9e-05 bit-equal 0.9999 log ['[fast-moe m0d] experts@96: stock Marlin (needs gated SwiGLU experts without expert TP)'] |
| refusal, self-test failure (bound 1e-12): stock, tensors unchanged (md5 + pointer), stock output = pristine stock | True | fast=False unchanged=True stock vs pristine 3.9e-05 bit-equal 0.9999 log ['[fast-moe m0d] experts@96: stock Marlin (RuntimeError: self-test T8: rel L2 7.323e-04 (tol 1e-12), worst row 9.041e-04 (tol 0.0052) vs the stock-boundary oracle)'] |
| guard: enable_two_batch_overlap -> stock before any build | True | {'enable_two_batch_overlap': True, 'enable_single_batch_overlap': False, 'enable_pdmux': False} log ['[fast-moe m0d] experts@96: stock Marlin (--enable-two-batch-overlap can run MoE forwards concurrently on one scratch set)'] |
| guard: enable_single_batch_overlap -> stock before any build | True | {'enable_two_batch_overlap': False, 'enable_single_batch_overlap': True, 'enable_pdmux': False} log ['[fast-moe m0d] experts@96: stock Marlin (--enable-single-batch-overlap can run MoE forwards concurrently on one scratch set)'] |
| guard: enable_pdmux -> stock before any build | True | {'enable_two_batch_overlap': False, 'enable_single_batch_overlap': False, 'enable_pdmux': True} log ['[fast-moe m0d] experts@96: stock Marlin (--enable-pdmux can run MoE forwards concurrently on one scratch set)'] |
| build failure (no nvcc): stock for this and later layers, one build attempt | True | BUILDFAIL True True 1 ['extension build/load: RuntimeError: extension build failed (rc 1): ccache: error: execute_noreturn of /nonexistent_cuda/bin/nvcc failed: No such file or directory \| [2/3] ccache c++ -MMD -MF main.o.d -DTORCH_EXTENSION_NAME=sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_ok |
| hang watchdog exits the process with code 70 | True | rc 70 in 2.4s |

- Startup: 60 layers, total 34.44 s, sum of prepare calls 34.35 s; first prepare 4.774 s, later median 0.501 s; load sum 0.06 s.
- Startup memory: banks 49.219 GiB, scratch 0.1534 GiB x 1; memory ledger `{"after_layers": {"allocated": 50.248, "device_used": 53.153, "max_allocated": 51.978, "max_reserved": 52.48, "reserved": 52.48}, "end": {"allocated": 50.25, "device_used": 64.53, "max_allocated": 73.466, "max_reserved": 73.574, "reserved": 63.783}, "start": {"allocated": 0.844, "device_used": 2.606, "max_allocated": 0.844, "max_reserved": 2.002, "reserved": 2.002}}`.

| 60-layer chain T | Kind | Synced / queued | Bit-exact | Differing layers | Max vs first queued | Rule A max ratio / pass | Rule B max / pass | Pass |
|---|---|---|---|---|---|---|---|---|
| 1 | raw | 20/20 | True | 0 | 0.000000000 | 0.000000000 / True | 0.000000000 / True | True |
| 1 | residual | 20/20 | True | 0 | 0.000000000 | 0.000000000 / True | 0.000000000 / True | True |
| 8 | raw | 20/20 | True | 0 | 0.000000000 | 0.000000000 / True | 0.000000000 / True | True |
| 8 | residual | 20/20 | True | 0 | 0.000000000 | 0.000000000 / True | 0.000000000 / True | True |
| 32 | raw | 20/20 | True | 0 | 0.000000000 | 0.000000000 / True | 0.000000000 / True | True |
| 32 | residual | 20/20 | True | 0 | 0.000000000 | 0.000000000 / True | 0.000000000 / True | True |
| 256 | raw | 20/20 | True | 0 | 0.000000000 | 0.000000000 / True | 0.000000000 / True | True |
| 256 | residual | 20/20 | True | 0 | 0.000000000 | 0.000000000 / True | 0.000000000 / True | True |

- Per-layer bit mismatch counts, residual h_L checks and Rule A/B profiles are retained in 06_startup/run/stage_startup.json and operator_extract.json.
- Rules A/B are report only; the qualification gate requires bit-exactness and finiteness at every layer, and the final residual stream.
- Stock chains (report only): `{"chains": [{"T": 1, "bit_repeatable": true, "differing_layers": 0, "final_identical": true, "finite": true, "first_differing_layer": null, "kind": "raw", "last_layer_spread": {"queued": 0.0, "synced": 0.0}, "max_vs_first_queued": 0.0}, {"T": 1, "bit_repeatable": true, "differing_layers": 0, "final_identical": true, "finite": true, "first_differing_layer": null, "kind": "residual", "last_layer_spread": {"queued": 0.0, "synced": 0.0}, "max_vs_first_queued": 0.0}, {"T": 8, "bit_repeatable": true, "differing_layers": 0, "final_identical": true, "finite": true, "first_differing_layer": null, "kind": "raw", "last_layer_spread": {"queued": 0.0, "synced": 0.0}, "max_vs_first_queued": 0.0}, {"T": 8, "bit_repeatable": true, "differing_layers": 0, "final_identical": true, "finite": true, "first_differing_layer": null, "kind": "residual", "last_layer_spread": {"queued": 0.0, "synced": 0.0}, "max_vs_first_queued": 0.0}, {"T": 32, "bit_repeatable": true, "differing_layers": 0, "final_identical": true, "finite": true, "first_differing_layer": null, "kind": "raw", "last_layer_spread": {"queued": 0.0, "synced": 0.0}, "max_vs_first_queued": 0.0}, {"T": 32, "bit_repeatable": true, "differing_layers": 0, "final_identical": true, "finite": true, "first_differing_layer": null, "kind": "residual", "last_layer_spread": {"queued": 0.0, "synced": 0.0}, "max_vs_first_queued": 0.0}, {"T": 256, "bit_repeatable": true, "differing_layers": 0, "final_identical": true, "finite": true, "first_differing_layer": null, "kind": "raw", "last_layer_spread": {"queued": 0.0, "synced": 0.0}, "max_vs_first_queued": 0.0}, {"T": 256, "bit_repeatable": true, "differing_layers": 0, "final_identical": true, "finite": true, "first_differing_layer": null, "kind": "residual", "last_layer_spread": {"queued": 0.0, "synced": 0.0}, "max_vs_first_queued": 0.0}], "note": "REPORT ONLY: stock Marlin's chain; never gated (T3, round 13)"}`.

Abnormal conditions and limits:

- numerics P4 result (reported): `{"detail": "INVALID      busy   836/ 1144  sm 1965.0..1980.0 mem 3201.0..3201.0  SM clock not constant (1965-1980 MHz); slowdown bits: sw_power_cap 2/836  [/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261104T001809Z_k7t7GO/02_numerics/clk_numerics.csv]", "rc": 1, "verdict": "INVALID"}`
- soak P4 result (reported): `{"detail": "INVALID      busy   317/  479  sm 1890.0..1980.0 mem 3201.0..3201.0  SM clock not constant (1890-1980 MHz); slowdown bits: sw_power_cap 3/317  [/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261104T001809Z_k7t7GO/03_soak/clk_soak.csv]", "rc": 1, "verdict": "INVALID"}`
- timing P4 result (reported): `{"detail": "INVALID      busy   531/  791  sm 1470.0..1980.0 mem 3201.0..3201.0  SM clock not constant (1470-1980 MHz); slowdown bits: sw_power_cap 40/531  [/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261104T001809Z_k7t7GO/04_timing/clk_timing.csv]", "rc": 1, "verdict": "INVALID"}`
- startup P4 result (reported): `{"detail": "INVALID      busy   543/  709  sm 1710.0..1980.0 mem 3201.0..3201.0  SM clock not constant (1710-1980 MHz); slowdown bits: sw_power_cap 29/543  [/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261104T001809Z_k7t7GO/06_startup/clk_startup.csv]", "rc": 1, "verdict": "INVALID"}`
- MEASURED cold stock T1 first call: 214.88 s; immediate repeat: 0.001 s. The read-only progress probe observed an active ninja/nvcc process and idle GPU during this interval; the build completed without intervention.
- MEASURED clean serving clocks are VALID for all four serving T values, despite broad P4 logs being INVALID in numerics, soak, timing and startup; these P4 records are report-only under the reviewed rules. T16384 timing has 0/30 clean rounds and an INVALID clock: its all-round result is diagnostic only.
- MEASURED candidate A/A paired median ratio at T8 is 0.972222258 and T32 is 0.982957865. The A/A offset is comparable to the apparent M0d/M0c difference, so the latter alone does not isolate the causal cost of determinism. No cause for this offset was established.
- All eight report-only stock chains were bit-repeatable on their tested chain inputs, although stock's soak was not bit-repeatable at T16/32/128/256. These use different input inventories.
- No preemption, transport failure, failed stage, operator retry or emergency-fuse firing occurred. All 69 remote regular files were fetched and authenticated before local report generation. Local manifest entries were verified again after shutdown.
- Exactly ONE start attempt and one qualification launcher invocation. No OKC, Git, installs, child agents, serving artifact edits, box-side patches or reruns by this operator.
- The reviewed launcher allows controls/startup after a failed timing/nsys stage; this is the authorized batch behavior (README round 8), not an operator retry.
- Synthetic single-GPU qualification does not establish real-weight, TP8/EP8, 60-layer exact-token, text, throughput or TTFT serving acceptance. M0, M0b and frozen M0c are control arms.
- No real checkpoint scan requested; no `--real-ckpt` supplied.

- Final VM state: `state STOPPED  started-today 0.31 h (cap 24 h)`.
- HOLD_START byte-for-byte restored: True; CLEANUP_COMPLETE: True.
- Keeper/watchdog final active states: `inactive, inactive`; enable states `disabled, disabled`. Fuse disarmed only after STOPPED/HOLD verification.

Per-operation profile evidence (MEASURED, separate from clean timing):

- `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261104T001640Z/nsys_operations.csv`: every profiled GPU kernel, stream, execution time, launch-to-start interval, and preceding/following same-stream gaps; `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261104T001640Z/nsys_operation_summary.json`: grouped statistics.
- Measured lane diagram: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261104T001640Z/nsys_lane.html`; clean timing ratio chart: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261104T001640Z/timing_chart.html`. The trace contains one GPU stream. Observed gaps are not automatically synchronization waits; their causal reasons and per-kernel memory/compute floors remain UNKNOWN because this batch does not capture the required byte/FLOP or dependency accounting. Profile durations are never substituted for clean timing.

Artifact locations:

- Fetched summary/report: `h200/results/m0qual_20261104T001640Z/SUMMARY.json`, `h200/results/m0qual_20261104T001640Z/REPORT.md`; this report: `h200/results/m0qual_20261104T001640Z/OPERATOR_REPORT.md`.
- Per-stage evidence: `<stage>/run/stage_<name>.json`, logs, P4 CSV and verdict/exitcode files. Numerics rows: `02_numerics/run/numerics_rows.pt`. Soak raw witnesses if any: `03_soak/run/witness_*.pt`. Nsys: `04b_nsys/m0qual.nsys-rep`, SQLite and stats CSVs.
- Operator extraction: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261104T001640Z/operator_extract.json`; session/launcher logs: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261104T001640Z/session.log`, `batch.log`; pins, SHA256 inventories and cleanup receipts in the same ops directory.
