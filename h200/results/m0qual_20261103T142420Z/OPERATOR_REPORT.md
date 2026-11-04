# M0c single-H200 operator report (round 11)

Written 2026-11-03 14:45:41 UTC after `date -u`.

**QUALIFICATION FAIL (requested stages 1,2,3,4,5,6; local=0; mode: box)**

- Failure: the 60-layer startup chain at T8 failed repeat agreement (`max_vs_first=0.5525097383381662`, 20 queued replays). T256 passed. Root cause UNKNOWN; no patch or retry.

- Authorization: Yannic AskUserQuestion ~14:20 UTC Yes, 2026-11-03: fourth single-GPU M0c session, exactly this batch, ~40–55 GPU-min expected, within ~145 GPU-min remaining of the approved 3 GPU-hours. Strict eu-north1 preemptible H200 spot price < $3/GPU-h; stop afterwards. Kimi r9 and Sol r11: OK TO RUN.
- Command: `bash serving/m0_20261103/box/run_m0_qual.sh --fix-perms`, in box mode. No `--real-ckpt` was supplied.
- Operator session reused from `h200/results/m0qual_ops_20261103T101323Z/session.sh`; changes limited to paths, pins and budget/fuse deadline. Exclusive ensure/window/operations locks held throughout.
- MEASURED VM start request 2026-11-03T14:24:40Z; stop request 2026-11-03T14:42:23Z; STOPPED observed 2026-11-03T14:42:55Z.
- MEASURED SSH ready 2026-11-03T14:25:43Z; launcher 2026-11-03T14:25:55Z to 2026-11-03T14:42:20Z; fetch complete 2026-11-03T14:42:23Z.
- MEASURED fresh gated price $2.45/GPU-h at 2026-11-03T14:24:40.569456+00:00; quote effective 2026-11-03T12:51:00Z; gate pass True.
- CALCULATED conservative VM interval 1095 s = **18.250 GPU-min**, cost **$0.745208** at the admission price. Start request through confirmed STOPPED includes boot, sync, fetch and shutdown; this is not the invoice or kernel runtime.
- Budget WITHIN ~145 GPU-min remaining; approximately 126.750 GPU-min remain. Independent systemd-user stop fuse at 2026-11-03T16:24:40Z (start + 120 min); execution capped at budget minute 110 for fetch/stop reserve.

VM control events (MEASURED, copied by script):

- 2026-11-03T14:25:12+00:00 START by orchestrator (was STOPPED)
- 2026-11-03T14:42:55+00:00 STOP by orchestrator

All stage verdicts / exit codes / clock validity below are copied by script from fetched `SUMMARY.json`. P4 clocks are reported; timing is gated by its independent per-round NVML clock rule.

| Stage | Status | Verdict | Exit code | P4 clocks | Timing clock |
|---|---|---|---|---|---|
| build | OK | PASS | 0 | VALID | N/A |
| numerics | OK | PASS | 0 | VALID | N/A |
| soak | OK | PASS | 0 | INVALID | N/A |
| timing | OK | REPORT | 0 | INVALID | VALID |
| nsys | OK | REPORT | 0 | VALID | N/A |
| controls | OK | PASS | 0 | VALID | N/A |
| startup | NOT OK | FAIL | 1 | INVALID | N/A |

- Qualification launcher exit 1; operator session exit 1.
- Summary problem: startup: NOT OK (FAIL, exit 1)

Pins and transport (MEASURED):

- `MD5SUMS_ALL` `1cff0289c6b6c3989263d0a841e3ddf2`: 327 entries; `box/PINS.md5` `f660e830d93429de2ab0f9d08dc05ed4`: 17 entries. Every entry verified locally before sync and remotely before execution and after the batch.
- `box/m0_box.py` `b4e4b8ea4c65f423aefb4709c5d2e068`; `box/run_m0_qual.sh` `63670d1370bc359fcff63d0093387adc`.
- M0c module `52478b9e2cb8161ff7a35a3ddf0698f2`; M0c patch `e5e50ca09275fbea44f8acd5ab5e54a3`.
- Sync: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T142420Z/sync_files.txt`, `local_sync_sha256.txt`, `remote_sync_verify.log` and `sync_summary.json`. Current launcher/README dependency closure plus every MD5SUMS_ALL/PINS entry; complete SGLang Python runtime; no broad repository sync.
- Fetch: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T142420Z/remote_inventory.sha256`, `fetch_verify.log`, `fetch_inventory.json`; SHA256 and exact regular-file inventory verified before adding this operator report.
- Original remote results: `/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261103T142556Z_Dw0nOR`; full local results: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_20261103T142420Z`.
- Operator receipts: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T142420Z`. Frozen serving artifacts were not modified.

Key numbers (MEASURED; extracted by this script from stage JSON):

- Build and cold startup: `{"all_forwards_finite": true, "child_primary_ctx": [0], "extra_build_failures": 0, "extra_builds": 8, "extra_wall_s": 78.56, "forwards": 30, "rank_records": 8, "ranks_wall_s": 126.42, "stock_calls": [{"T": 1, "first_s": 238.153, "second_s": 0.001}, {"T": 4, "first_s": 0.544, "second_s": 0.001}, {"T": 8, "first_s": 0.374, "second_s": 0.001}, {"T": 32, "first_s": 0.256, "second_s": 0.001}, {"T": 128, "first_s": 0.001, "second_s": 0.001}, {"T": 256, "first_s": 0.001, "second_s": 0.001}, {"T": 385, "first_s": 0.001, "second_s": 0.001}, {"T": 1024, "first_s": 0.001, "second_s": 0.001}], "stock_first_calls_s": 250.87, "stock_prepare_s": 11.53}`.
- M0c vs stock worst vs_marlin: 0.0010260064677906334; case `{"T": 1, "case": "T1", "class": "std", "config": "default", "kind": "late", "lo": 96, "variant": "m0c"}`; bounds `{"batch": 0.0015, "bit": 0.9, "row": 0.0075}`.
- M0c vs stock worst row_vs_marlin: 0.0028710310212355719; case `{"T": 16384, "case": "T16384", "class": "std", "config": "default", "kind": "board", "lo": 96, "variant": "m0c"}`; bounds `{"batch": 0.0015, "bit": 0.8998867511749268, "row": 0.0075}`.
- M0c vs stock worst expert_vs_marlin: 0.001999940195625014; case `{"T": 32, "case": "iso32", "class": "iso", "config": "default", "kind": "early", "lo": 96, "variant": "m0c"}`; bounds `{"batch": 0.0015, "bit": 0.9, "expert": 0.004, "row": 0.0075}`.
- Lowest M0c vs stock bit-identical share: `{"case": {"T": 1, "case": "T1", "class": "std", "config": "default", "kind": "late", "lo": 96, "variant": "m0c"}, "floor": 0.9, "stock_aa": 1.0, "value": 0.930419921875}`.
- Candidate inventory 453/453; independent reference identical to module oracle 453/453; nonfinite 0; all oracles finite True.
- Soak counts: `{"mandatory_soak_complete": true, "mixed_fail": 0, "mixed_steps": 2000, "mixed_synced_fail": 0, "prefill_repeats": 308, "prefill_run_fail": 0, "prefill_run_pass": 7, "queued_fail": 0, "queued_total": 28000, "run_fail": 0, "run_pass": 14, "synced_fail": 0, "synced_total": 672}`.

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

Timing: clean-round paired duration ratios, median [p10, p90]; lower is faster. Absolute medians in microseconds, copied from `median_ns` / 1000.

| T | Clean / total | Clock | Stock us | M0c us | M0c/stock | A/A / M0c | on / M0c | off / M0c | swapped / M0c |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 1000/1000 | VALID | 167.807996273 | 86.975999177 | 0.518447700 [0.511144954, 0.524155034] | 0.976418562 [0.964194440, 0.988492946] | 0.987356266 [0.962140567, 1.015526748] | 0.987945283 [0.961552647, 1.012991846] | 0.991521906 [0.965466562, 1.012615965] |
| 32 | 1000/1000 | VALID | 186.240002513 | 111.263997853 | 0.597419347 [0.592643293, 0.601928389] | 0.982106781 [0.973034992, 0.990719254] | 0.996838214 [0.984544883, 1.010913285] | 0.992239116 [0.979095049, 1.006320004] | 0.992787019 [0.981807839, 1.003173644] |
| 128 | 1000/1000 | VALID | 477.887988091 | 175.871998072 | 0.367890742 [0.363818697, 0.371827387] | 0.999091891 [0.985315461, 1.013377373] | 0.997647921 [0.983633349, 1.010286547] | 1.000000000 [0.983393543, 1.017572811] | 1.002025057 [0.987949674, 1.018451491] |
| 256 | 1000/1000 | VALID | 652.639985085 | 220.159992576 | 0.337226399 [0.333333356, 0.341155141] | 0.993455481 [0.981687123, 1.004947583] | 0.994008798 [0.982613738, 1.005423637] | 0.987639243 [0.976787766, 1.000294206] | 0.990416345 [0.979071760, 1.002631599] |

- Expected-clock NVML evidence: `{"applications_sm_mhz": 1980, "enforced_power_limit_w": 700.0, "expected_sm_mhz": 1980, "expected_source": "NVML applications SM clock", "handle": "PCI 00000000:8D:00.0", "max_sm_mhz": 1980}`.
- Per-round clock rule: `{"expected_sm_mhz": 1980, "observed_modal_sm_mhz": 1980, "off_clock_reads": 57, "per_T": {"1": {"clean": 300, "need": 150, "rounds": 300, "verdict": "VALID"}, "1024": {"clean": 300, "need": 150, "rounds": 300, "verdict": "VALID"}, "128": {"clean": 1000, "need": 500, "rounds": 1000, "verdict": "VALID"}, "16": {"clean": 300, "need": 150, "rounds": 300, "verdict": "VALID"}, "16384": {"clean": 0, "need": 20, "rounds": 30, "verdict": "INVALID"}, "256": {"clean": 1000, "need": 500, "rounds": 1000, "verdict": "VALID"}, "32": {"clean": 1000, "need": 500, "rounds": 1000, "verdict": "VALID"}, "385": {"clean": 300, "need": 150, "rounds": 300, "verdict": "VALID"}, "4": {"clean": 300, "need": 150, "rounds": 300, "verdict": "VALID"}, "64": {"clean": 300, "need": 150, "rounds": 300, "verdict": "VALID"}, "8": {"clean": 1000, "need": 500, "rounds": 1000, "verdict": "VALID"}}, "reads": 11660, "slowdown_reads": {"sw_power_cap": 57}, "sm_mhz_seen": [[1425, 2], [1485, 2], [1530, 5], [1545, 2], [1560, 2], [1590, 4], [1605, 2], [1620, 2], [1635, 2], [1650, 2], [1665, 6], [1680, 8], [1695, 2], [1710, 8], [1725, 4], [1740, 2], [1770, 2], [1980, 11603]], "verdict": "VALID", "why": [], "window_s": 0.25}`.

| T | M0/stock | M0b/stock | M0c/M0b |
|---|---|---|---|
| 8 | 0.514451992 [0.508087530, 0.520206855] | 0.514293928 [0.506292910, 0.519900470] | 1.007816957 [0.992225043, 1.025169062] |
| 32 | 0.593862495 [0.588637920, 0.598966376] | 0.596081139 [0.590706417, 0.601483001] | 1.002015564 [0.992272475, 1.012149287] |
| 128 | 0.364530030 [0.360649142, 0.367979047] | 0.363612055 [0.359954632, 0.367420951] | 1.011464809 [0.998900083, 1.024718703] |
| 256 | 0.334984743 [0.330756415, 0.338759364] | 0.335648956 [0.333626497, 0.337773866] | 1.004837294 [0.993310013, 1.015327908] |

- Full clean/all-round statistics, captured-output gates, unavailable-arm reasons and small-T admission: `04_timing/run/stage_timing.json`; raw measurements: `timing_raw.csv`, `timing_rounds.csv`.

- Nsys content check: **OK**, 32 planned ranges; problems `[]`. Every range has 30 replays. Stock ranges contain Marlin (60 kernel instances each); all seven FastMoe arms contain `okc::moe_fused` (30 instances each), with no foreign kernels. Full check: `04b_nsys/nsys_check.json`.

| Control | OK | Detail |
|---|---|---|
| hook, default on: fast path, natives freed, stock repack not called | True | {'stock_calls': [], 'fast': True, 'natives_left': [], 'fast_module_imported': True, 'new_build_dirs': []} |
| hook, master switch off: stock repack, fast module never imported, no build | True | {'stock_calls': ['stock'], 'fast': False, 'natives_left': [], 'fast_module_imported': False, 'new_build_dirs': []} |
| hook, refused layer (group size 32): stock repack, no fast path | True | {'stock_calls': ['stock'], 'fast': False, 'natives_left': [], 'fast_module_imported': True, 'new_build_dirs': []} |
| refusal, bad norm eps 1e-6: stock, tensors unchanged (md5 + pointer), stock output = pristine stock | True | fast=False unchanged=True stock vs pristine 8.3e-05 bit-equal 0.9995 log ['[fast-moe m0c] experts@96: stock Marlin (post_expert_norm eps 1e-06 != 1e-8 (compiled into the kernel))'] |
| refusal, permuted expert map: stock, tensors unchanged (md5 + pointer), stock output = pristine stock | True | fast=False unchanged=True stock vs pristine 3.9e-05 bit-equal 0.9998 log ['[fast-moe m0c] experts@96: stock Marlin (expert map is not one contiguous block of 32)'] |
| refusal, expert TP: stock, tensors unchanged (md5 + pointer), stock output = pristine stock | True | fast=False unchanged=True stock vs pristine 3.9e-05 bit-equal 0.9999 log ['[fast-moe m0c] experts@96: stock Marlin (needs gated SwiGLU experts without expert TP)'] |
| refusal, self-test failure (bound 1e-12): stock, tensors unchanged (md5 + pointer), stock output = pristine stock | True | fast=False unchanged=True stock vs pristine 3.9e-05 bit-equal 0.9999 log ['[fast-moe m0c] experts@96: stock Marlin (RuntimeError: self-test T8: rel L2 7.323e-04 (tol 1e-12), worst row 9.041e-04 (tol 0.0052) vs the stock-boundary oracle)'] |
| guard: enable_two_batch_overlap -> stock before any build | True | {'enable_two_batch_overlap': True, 'enable_single_batch_overlap': False, 'enable_pdmux': False} log ['[fast-moe m0c] experts@96: stock Marlin (--enable-two-batch-overlap can run MoE forwards concurrently on one scratch set)'] |
| guard: enable_single_batch_overlap -> stock before any build | True | {'enable_two_batch_overlap': False, 'enable_single_batch_overlap': True, 'enable_pdmux': False} log ['[fast-moe m0c] experts@96: stock Marlin (--enable-single-batch-overlap can run MoE forwards concurrently on one scratch set)'] |
| guard: enable_pdmux -> stock before any build | True | {'enable_two_batch_overlap': False, 'enable_single_batch_overlap': False, 'enable_pdmux': True} log ['[fast-moe m0c] experts@96: stock Marlin (--enable-pdmux can run MoE forwards concurrently on one scratch set)'] |
| build failure (no nvcc): stock for this and later layers, one build attempt | True | BUILDFAIL True True 1 ['extension build/load: RuntimeError: extension build failed (rc 1): ccache: error: execute_noreturn of /nonexistent_cuda/bin/nvcc failed: No such file or directory \| [2/3] ccache c++ -MMD -MF main.o.d -DTORCH_EXTENSION_NAME=sgl_msfm_m0c_8f02a5d8_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_ok |
| hang watchdog exits the process with code 70 | True | rc 70 in 2.4s |

- Startup: 60 layers, total 35.01 s, sum of prepare calls 34.92 s; first prepare 4.978 s, later median 0.508 s; load sum 0.06 s.
- Startup memory: banks 49.219 GiB, scratch 0.1534 GiB x 1; memory ledger `{"after_layers": {"allocated": 50.248, "device_used": 53.153, "max_allocated": 51.978, "max_reserved": 52.48, "reserved": 52.48}, "end": {"allocated": 50.293, "device_used": 51.987, "max_allocated": 51.978, "max_reserved": 52.482, "reserved": 51.246}, "start": {"allocated": 0.844, "device_used": 2.606, "max_allocated": 0.844, "max_reserved": 2.002, "reserved": 2.002}}`.

| 60-layer chain T | Queued replays | Max vs first | Finite | Pass |
|---|---|---|---|---|
| 8 | 20 | 0.55250973833816619 | True | False |
| 256 | 20 | 0 | True | True |

Abnormal conditions and limits:

- soak P4 result (reported): `{"detail": "INVALID      busy   213/  339  sm 1695.0..1980.0 mem 3201.0..3201.0  SM clock not constant (1695-1980 MHz); slowdown bits: sw_power_cap 4/213  [/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261103T142556Z_Dw0nOR/03_soak/clk_soak.csv]", "rc": 1, "verdict": "INVALID"}`
- timing P4 result (reported): `{"detail": "INVALID      busy   469/  719  sm 1425.0..1980.0 mem 3201.0..3201.0  SM clock not constant (1425-1980 MHz); slowdown bits: sw_power_cap 36/469  [/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261103T142556Z_Dw0nOR/04_timing/clk_timing.csv]", "rc": 1, "verdict": "INVALID"}`
- startup P4 result (reported): `{"detail": "INVALID      busy   329/  447  sm 1650.0..1980.0 mem 3201.0..3201.0  SM clock not constant (1650-1980 MHz); slowdown bits: sw_power_cap 4/329  [/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261103T142556Z_Dw0nOR/06_startup/clk_startup.csv]", "rc": 1, "verdict": "INVALID"}`
- Primary qualification failure: startup 60-layer chain at T8 failed repeat agreement: 20 replays, max_vs_first 0.5525097383381662, finite=true, pass=false. T256 had 20 replays, max_vs_first 0, pass=true. All 60 layer prepares completed. Root cause UNKNOWN; no patch or retry. This failure is separate from the single-layer soak PASS.
- Timing P4 aggregate was INVALID, while the reviewed per-round NVML serving clock gate was VALID. All four serving buckets had 1,000/1,000 clean rounds at the independent expected 1980 MHz. Non-serving T16384 had 0/30 clean rounds and INVALID clocks; its all-round result is not a clean timing claim.
- The M0c A/A duration ratio at T8 is 0.9764185619044278 (see full table). Small Arm A configuration differences need to be read alongside this A/A variation; this operator session establishes no configuration choice.
- Actual conservative VM window is shorter than the authorization’s ~40–55 GPU-min estimate; all requested stages ran once. The failed startup stage is preserved. No restart or preemption was observed.
- No startup raw tensor witness was emitted by the reviewed startup stage; its retained evidence is the stage JSON/log and aggregate max_vs_first over 20 replays, not a reconstructed root cause.
- Exactly ONE start attempt and one qualification launcher invocation. No OKC, Git, installs, child agents, serving artifact edits, box-side patches or reruns by this operator.
- The reviewed launcher allows controls/startup after a failed timing/nsys stage; this is the authorized batch behavior (README round 8), not an operator retry.
- Synthetic single-GPU qualification does not establish real-weight, TP8/EP8, 60-layer exact-token, text, throughput or TTFT serving acceptance. M0 and M0b are control arms.
- No real checkpoint scan requested; no `--real-ckpt` supplied.

- Final VM state: `state STOPPED  started-today 0.84 h (cap 24 h)`.
- HOLD_START byte-for-byte restored: True; CLEANUP_COMPLETE: True.
- Keeper/watchdog final active states: `inactive, inactive`; enable states `disabled, disabled`. Fuse disarmed only after STOPPED/HOLD verification.

Artifact locations:

- Fetched summary/report: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_20261103T142420Z/SUMMARY.json`, `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_20261103T142420Z/REPORT.md`; this report: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_20261103T142420Z/OPERATOR_REPORT.md`.
- Per-stage evidence: `<stage>/run/stage_<name>.json`, logs, P4 CSV and verdict/exitcode files. Numerics rows: `02_numerics/run/numerics_rows.pt`. Soak raw witnesses if any: `03_soak/run/witness_*.pt`. Nsys: `04b_nsys/m0qual.nsys-rep`, SQLite and stats CSVs.
- Operator extraction: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T142420Z/operator_extract.json`; session/launcher logs: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T142420Z/session.log`, `batch.log`; pins, SHA256 inventories and cleanup receipts in the same ops directory.
