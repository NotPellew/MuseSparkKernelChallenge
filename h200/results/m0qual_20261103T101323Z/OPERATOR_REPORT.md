# M0c single-H200 operator report (round 7)

Written 2026-11-03 10:28:55 UTC after `date -u`.

**QUALIFICATION FAIL**

- Primary stop cause: timing captured-output gate rejected the M0b control at T1 (`1.24e-3` vs its `1.2e-3` oracle bound). No timing rounds ran; nsys, controls and startup were skipped.

- Authorization: Yannic AskUserQuestion 2026-11-03 ~10:10 UTC Yes: exactly ONE more M0c session, about 40-55 GPU-min, within 159 GPU-min remaining of today approved 3 GPU-h, including boot, sync, fetch and stop. Strict eu-north1 preemptible H200 spot price < $3/GPU-h. Sol `REVIEW_RS_sol_r7.md` and Kimi `REVIEW_RK_kimi_r7.md`: both OK TO RUN.
- Command: `bash serving/m0_20261103/box/run_m0_qual.sh --fix-perms` (no `--real-ckpt`).
- MEASURED VM start request: 2026-11-03T10:13:30Z; stop request: 2026-11-03T10:26:55Z; STOPPED confirmed: 2026-11-03T10:27:27Z.
- MEASURED SSH ready: 2026-11-03T10:15:10Z; qualification launcher: 2026-11-03T10:15:19Z to 2026-11-03T10:26:52Z; fetch completed: 2026-11-03T10:26:55Z.
- MEASURED price admission: $1.4/GPU-h, observed 2026-11-03T10:13:30.402889+00:00; effective 2026-11-03T09:26:00Z; strict < $3 gate True.
- CALCULATED conservative single-GPU VM window (start request through confirmed STOPPED, including provisioning/sync/fetch): 837 s = 13.950 GPU-min = 0.232500 GPU-h; cost at gated price **$0.325500**. This is a budget/cost estimate at the admission quote, not an invoice or kernel runtime.
- Budget: WITHIN remaining 159 GPU-min; 145.050 GPU-min remain from that authorization after this session. Independent systemd-user fuse deadline 2026-11-03T12:43:30Z (start + 150 min); execution limited to budget minute 140 for fetch/stop reserve.

VM control events (MEASURED, copied by script from `h200/results/vmctl.log`):

- 2026-11-03T10:14:38+00:00 START by orchestrator (was STOPPED)
- 2026-11-03T10:27:27+00:00 STOP by orchestrator

Stage verdicts, exit codes and clock validity below are copied by script from the fetched `SUMMARY.json`; skipped stages have no execution exit code.

| Stage | Status | Verdict | Exit code | P4 clocks | Artifact |
|---|---|---|---|---|---|
| build | OK | PASS | 0 | VALID | `01_build` |
| numerics | OK | PASS | 0 | VALID | `02_numerics` |
| soak | OK | PASS | 0 | INVALID | `03_soak` |
| timing | NOT OK | INVALID (clocks: per-round rule None: ['serving T8 recorded 0 times (exactly once required)', 'serving T32 recorded 0 times (exactly once required)', 'serving T128 recorded 0 times (exactly once required)', 'serving T256 recorded 0 times (exactly once required)']) | 3 | VALID | `04_timing` |
| nsys | SKIPPED | SKIPPED | N/A | N/A | `04b_nsys` |
| controls | SKIPPED | SKIPPED | N/A | N/A | `05_controls` |
| startup | SKIPPED | SKIPPED | N/A | N/A | `06_startup` |

- MEASURED timing clock rule (SUMMARY.json): `{"expected_sm_mhz": null, "observed_modal_sm_mhz": null, "off_clock_reads": null, "reads": null, "slowdown_reads": null, "verdict": null, "why": null}`.

- Launcher exit code: 1; session exit code: 1.
- Summary problem: timing: NOT OK (INVALID (clocks: per-round rule None: ['serving T8 recorded 0 times (exactly once required)', 'serving T32 recorded 0 times (exactly once required)', 'serving T128 recorded 0 times (exactly once required)', 'serving T256 recorded 0 times (exactly once required)']), exit 3)
- Summary problem: nsys: SKIPPED (skipped: stage timing was not OK (strict chain), exit None)
- Summary problem: controls: SKIPPED (skipped: stage timing was not OK (strict chain), exit None)
- Summary problem: startup: SKIPPED (skipped: stage timing was not OK (strict chain), exit None)

Pins and transport (MEASURED):

- `MD5SUMS_ALL`: `101f50094a89de16087e3444f9ab7020`, exactly 236 entries; every entry checked locally before sync and on the box before running.
- `box/PINS.md5`: `da23ae0830af62cc403e8d931701ccf8`, exactly 17 entries checked.
- `box/m0_box.py`: `845adf089e3d21585638abc94495a71c`; `box/run_m0_qual.sh`: `1d16f5cba14b2035e59c5b053b99a6de`.
- M0c module: `cf8bebca0f0ba05462bff52e7be01e15`; patch: `085e63c607f817b5d412fbd3e7787a0f`.
- Sync inventory: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T101323Z/sync_files.txt`; exact SHA256 inventory `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T101323Z/local_sync_sha256.txt`; remote verification `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T101323Z/remote_sync_verify.log`. Current README/launcher dependencies included, including `out_m0c/`, independent arithmetic reference in the box driver, all tests and `box/numerics_capture/`; inventory statistics in `sync_summary.json`.
- Fetch inventory: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T101323Z/remote_inventory.sha256`; SHA256 verification `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T101323Z/fetch_verify.log`; exact file inventory `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T101323Z/fetch_inventory.json`.
- Remote original result directory: `/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261103T101520Z_NyOTuj`; full local copy: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_20261103T101323Z`.
- Pin logs: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T101323Z/local_pins.log`, `local_presync_pins.log`, `remote_pins.log`, `remote_postrun_pins.log`, `final_local_pins.log`.

Artifacts:

- Summary: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_20261103T101323Z/SUMMARY.json`; generated report: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_20261103T101323Z/REPORT.md`; launcher output: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T101323Z/batch.log`.
- Per-stage JSON: `<stage>/run/stage_<name>.json`; logs: `<stage>/<name>.log`; P4: `<stage>/clk_<name>.csv`; exit and verdict files: `<stage>/exitcode`, `<stage>/verdict`. Skipped markers replace skipped stage directories.
- Numerics vectors: `02_numerics/run/numerics_rows.pt` if emitted. Soak witnesses: `03_soak/run/witness_*.pt` if emitted. Timing: `04_timing/run/timing_raw.csv` if emitted. Nsys: `04b_nsys/m0qual.nsys-rep` and `stats*.csv` if executed.
- Operator controls, locks, quote, fuse, sync/fetch and cleanup receipts: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T101323Z`.

Abnormal conditions and limits:

- soak clock result: {"verdict": "INVALID", "rc": 1, "detail": "INVALID      busy   203/  324  sm 1740.0..1980.0 mem 3201.0..3201.0  SM clock not constant (1740-1980 MHz); slowdown bits: sw_power_cap 3/203  [/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261103T101520Z_NyOTuj/03_soak/clk_soak.csv]"}
- timing error: RuntimeError: [path] gate: arm m0b T1 vs its oracle 1.24e-03
- MEASURED build evidence: 8/8 rank records; child primary context active [0]; 8/8 additional builds succeeded; 30 forwards recorded, all recorded finite=True; stock first calls 238.46 s.
- MEASURED prepare m0c/board: path_ok=True; prmt=True, sc6=True.
- MEASURED prepare m0c/plain: path_ok=True; prmt=True, sc6=False.
- MEASURED prepare m0c/lut: path_ok=True; prmt=False, sc6=False.
- MEASURED prepare m0/board: path_ok=True; prmt=True, sc6=True.
- MEASURED prepare m0b/board: path_ok=True; prmt=True, sc6=True.

Key numbers (MEASURED, extracted by this script from stage JSON; ratios are candidate/control durations, lower is faster):

- M0c vs stock worst vs_marlin: 0.0010260064677906334, case `{"T": 1, "case": "T1", "class": "std", "config": "default", "kind": "late", "lo": 96, "variant": "m0c"}`, bounds `{"batch": 0.0015, "bit": 0.9, "row": 0.0075}`.
- M0c vs stock worst row_vs_marlin: 0.0028710310212355719, case `{"T": 16384, "case": "T16384", "class": "std", "config": "default", "kind": "board", "lo": 96, "variant": "m0c"}`, bounds `{"batch": 0.0015, "bit": 0.8998503923416138, "row": 0.007578430754567709}`.
- M0c vs stock worst expert_vs_marlin: 0.001999940195625014, case `{"T": 32, "case": "iso32", "class": "iso", "config": "default", "kind": "early", "lo": 96, "variant": "m0c"}`, bounds `{"batch": 0.0015, "bit": 0.9, "expert": 0.004, "row": 0.0075}`.
- Lowest M0c/stock bit-identical share: 0.930419921875; floor 0.90000000000000002 (stock A/A 1); case `{"T": 1, "case": "T1", "class": "std", "config": "default", "kind": "late", "lo": 96, "variant": "m0c"}`.
- Numerics candidate inventory 453/453; independent reference = module oracle 453/453; nonfinite 0; all oracles finite True.
- Numerics per configuration: `{"default": {"median_vs_stock": 0.0004731821710009445, "stock_gated_cases": 327}, "swapped": {"median_vs_stock": 0.000475605888692757, "stock_gated_cases": 93}}`.
- Soak: `{"mandatory_soak_complete": true, "mixed_fail": 0, "mixed_steps": 2000, "mixed_synced_fail": 0, "prefill_repeats": 308, "prefill_run_fail": 0, "prefill_run_pass": 7, "queued_fail": 0, "queued_total": 28000, "run_fail": 0, "run_pass": 14, "synced_fail": 0, "synced_total": 672}`.

| Soak config | T | Queued pass | Queued fail | Synced fail | Verdict |
|---|---|---|---|---|---|
| default | 1 | 2000 | 0 | 0 | PASS |
| default | 4 | 2000 | 0 | 0 | PASS |
| default | 8 | 2000 | 0 | 0 | PASS |
| default | 16 | 2000 | 0 | 0 | PASS |
| default | 32 | 2000 | 0 | 0 | PASS |
| default | 128 | 2000 | 0 | 0 | PASS |
| default | 256 | 2000 | 0 | 0 | PASS |
| swapped | 1 | 2000 | 0 | 0 | PASS |
| swapped | 4 | 2000 | 0 | 0 | PASS |
| swapped | 8 | 2000 | 0 | 0 | PASS |
| swapped | 16 | 2000 | 0 | 0 | PASS |
| swapped | 32 | 2000 | 0 | 0 | PASS |
| swapped | 128 | 2000 | 0 | 0 | PASS |
| swapped | 256 | 2000 | 0 | 0 | PASS |

| Serving T | M0c/stock median | M0c/M0b median | M0b/stock median | Clean rounds / total | Clock |
|---|---|---|---|---|---|
| 8 | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | 0/0 recorded | UNAVAILABLE (no rounds recorded) |
| 32 | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | 0/0 recorded | UNAVAILABLE (no rounds recorded) |
| 128 | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | 0/0 recorded | UNAVAILABLE (no rounds recorded) |
| 256 | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | 0/0 recorded | UNAVAILABLE (no rounds recorded) |

- Timing JSON contains no shapes or statistics. Both raw timing CSV files contain headers only. All ratios are UNAVAILABLE; each serving T has zero recorded clean rounds. The SUMMARY.json per-round clock/inventory verdict is INVALID; P4 is independently VALID.
- Timing error: RuntimeError: [path] gate: arm m0b T1 vs its oracle 1.24e-03
- Startup: NOT RUN / no stage JSON; no startup timings.
- Cold-build startup: `{"extra_wall_s": 75.89, "ranks_wall_s": 115.11, "stock_calls": [{"T": 1, "first_s": 226.156, "second_s": 0.001}, {"T": 4, "first_s": 0.147, "second_s": 0.0}, {"T": 8, "first_s": 0.344, "second_s": 0.001}, {"T": 32, "first_s": 0.246, "second_s": 0.001}, {"T": 128, "first_s": 0.001, "second_s": 0.001}, {"T": 256, "first_s": 0.001, "second_s": 0.001}, {"T": 385, "first_s": 0.001, "second_s": 0.001}, {"T": 1024, "first_s": 0.002, "second_s": 0.001}], "stock_first_calls_s": 238.46, "stock_prepare_s": 11.55}`.

Additional operator observations:

- MEASURED primary stop cause: timing stage JSON records `RuntimeError: [path] gate: arm m0b T1 vs its oracle 1.24e-03`, exit 3. The fixed oracle tolerance is 1.2e-3. This is the M0b control, before any serving-size timing rounds; it is not an M0c numerics-stage failure.
- The timing exception handler retained the INVALID error/traceback but not the in-progress stage data. SUMMARY.json then additionally marks missing per-round clock metadata and all four absent serving buckets. Its clock/inventory wording is secondary to the captured-output gate exception. No valid timing ratios or clean-round observations exist; the four serving sizes each have zero recorded rounds.
- Soak correctness PASS is separate from its reported P4 INVALID: SM 1740..1980 MHz, memory 3201 MHz, sw_power_cap on 3/203 busy samples. Under the reviewed round-7 rules, soak P4 is reported rather than gated. Build, numerics and timing P4 are VALID.
- Nsys, controls and 60-layer startup were SKIPPED by the strict chain after timing INVALID; no profiling report, serving ratio or startup measurement exists.
- MEASURED numerics inventory is full: 453 M0c cases plus 33 M0b control cases. Every M0c oracle is finite, all M0c outputs are finite, and independent-reference identity holds on every M0c case.
- M0 control fell back at board@0 and board@224 in numerics, on its T1 self-test (relative L2 1.485e-3 and 1.514e-3 versus 1.2e-3). These fallbacks are reported controls. The timing M0 and M0b preparations succeeded before the later M0b captured-output gate failure.
- No preemption, timeout, transport failure or additional start was observed. The session returned launcher/session exit 1 after fetching and shutdown.
- Sync excludes the same pre-existing non-runtime symlink `serving/sglang/python/sglang/multimodal_gen/.claude/skills` as the prior sessions. It is outside the launcher runtime dependencies.
- Operator container write probe omits GPU access and emitted the expected NVIDIA-driver warning; the qualification probe and stages used GPU access. SSH emitted a post-quantum key-exchange warning; transfers and all hashes verified.
- Synthetic single-GPU result only. Native 60-layer startup, real-weight numerics, TP8/EP8 collectives, full-depth output agreement, serving-step timing and TTFT remain UNKNOWN. No --real-ckpt was used; no real checkpoint was part of this sync.
- Exactly ONE start attempt and one qualification launcher invocation for this rerun. No OKC, Git command, install, child agent, serving artifact modification, partial rerun or box-side repair performed by this operator.
- Failed stages and skipped dependents are preserved; no failure was patched or retried.
- Operator container write probe omits GPU access; any NVIDIA-driver warning in that filesystem-only probe is separate from the launcher, which uses `--gpus all`.
- Synthetic single-GPU evidence only. Real-weight numerics, TP8/EP8 collectives, 60-layer exact-token agreement, serving timing and TTFT remain outside this batch. M0 and M0b are control arms.
- Final VM state: `state STOPPED  started-today 0.54 h (cap 24 h)`.
- HOLD_START byte-for-byte restored: True. CLEANUP_COMPLETE: True.
- Keeper/watchdog final active states: `inactive, inactive`; enable states: `disabled, disabled`. Fuse disarmed only after STOPPED/HOLD verification.

Fetched artifact inventory (remote inventory, before this operator report was added):

| Artifact | Bytes |
|---|---|
| `01_build/build.log` | 5786 |
| `01_build/clk_build.csv` | 372016 |
| `01_build/exitcode` | 2 |
| `01_build/p4.txt` | 236 |
| `01_build/run/stage_build.json` | 17028 |
| `01_build/verdict` | 5 |
| `02_numerics/clk_numerics.csv` | 86072 |
| `02_numerics/exitcode` | 2 |
| `02_numerics/numerics.log` | 20258 |
| `02_numerics/p4.txt` | 242 |
| `02_numerics/run/numerics_rows.pt` | 2166374 |
| `02_numerics/run/stage_numerics.json` | 984004 |
| `02_numerics/verdict` | 5 |
| `03_soak/clk_soak.csv` | 25679 |
| `03_soak/exitcode` | 2 |
| `03_soak/p4.txt` | 245 |
| `03_soak/run/stage_soak.json` | 13250 |
| `03_soak/soak.log` | 4954 |
| `03_soak/verdict` | 5 |
| `04_timing/clk_timing.csv` | 24139 |
| `04_timing/exitcode` | 2 |
| `04_timing/p4.txt` | 238 |
| `04_timing/run/stage_timing.json` | 1458 |
| `04_timing/run/timing_raw.csv` | 24 |
| `04_timing/run/timing_rounds.csv` | 52 |
| `04_timing/timing.log` | 4366 |
| `04_timing/verdict` | 8 |
| `04b_nsys.skipped` | 48 |
| `05_controls.skipped` | 48 |
| `06_startup.skipped` | 48 |
| `PINS.md5` | 1450 |
| `REPORT.md` | 8506 |
| `SUMMARY.json` | 3557 |
| `batch_env.txt` | 237 |
| `build.command` | 866 |
| `numerics.command` | 875 |
| `probe.command` | 1059 |
| `probe.log` | 550 |
| `probe_build.py` | 712 |
| `soak.command` | 863 |
| `summary.command` | 860 |
| `summary.log` | 1744 |
| `timing.command` | 869 |

- MEASURED container image SHA256: `11244d805109814bad974f763a0b5255ce41a42c89da36acf2bb2a9f3ec5db61`.
