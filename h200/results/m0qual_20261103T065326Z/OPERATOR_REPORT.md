# M0/M0b single-H200 operator report (round-5 rerun)

Written 2026-11-03 07:06:14 UTC after `date -u`.

**QUALIFICATION FAIL**

- Authorization: Yannic 2026-11-03 ~01:35 UTC, retry explicitly authorized under the same one-batch GO. Prior attempt consumed 9.983 GPU-min; reserve 10, leaving 170 GPU-min including boot, sync, fetch and stop. Strict eu-north1 preemptible H200 spot price < $3/GPU-h. Kimi round-5 `REVIEW_RK_kimi_r5.md`: OK TO RUN.
- Command: `bash serving/m0_20261103/box/run_m0_qual.sh --fix-perms` (no `--real-ckpt`).
- MEASURED VM start request: 2026-11-03T06:53:57Z; stop request: 2026-11-03T07:04:20Z; STOPPED confirmed: 2026-11-03T07:04:45Z.
- MEASURED SSH ready: 2026-11-03T06:55:03Z; qualification launcher: 2026-11-03T06:55:14Z to 2026-11-03T07:04:17Z; fetch completed: 2026-11-03T07:04:20Z.
- MEASURED price admission: $1.09/GPU-h, observed 2026-11-03T06:53:57.917924+00:00; effective 2026-11-03T04:56:00Z; strict < $3 gate True.
- CALCULATED conservative single-GPU VM window (start request through confirmed STOPPED, including provisioning/sync/fetch): 648 s = 10.800 GPU-min = 0.180000 GPU-h; cost at gated price **$0.196200**. This is a budget/cost estimate at the admission quote, not an invoice or kernel runtime.
- Budget: WITHIN remaining 170 GPU-min; 20.783 GPU-min combined with first attempt. Independent systemd-user fuse deadline 2026-11-03T09:38:57Z (start + 165 min); execution limited to budget minute 155 for fetch/stop reserve.

VM control events (MEASURED, copied by script from `h200/results/vmctl.log`):

- 2026-11-03T06:54:26+00:00 START by orchestrator (was STOPPED)
- 2026-11-03T07:04:44+00:00 STOP by orchestrator

Stage verdicts, exit codes and clock validity below are copied by script from the fetched `SUMMARY.json`; skipped stages have no execution exit code.

| Stage | Status | Verdict | Exit code | P4 clocks | Artifact |
|---|---|---|---|---|---|
| build | OK | PASS | 0 | VALID | `01_build` |
| numerics | NOT OK | FAIL | 1 | INVALID | `02_numerics` |
| soak | SKIPPED | SKIPPED | N/A | N/A | `03_soak` |
| timing | SKIPPED | SKIPPED | N/A | N/A | `04_timing` |
| nsys | SKIPPED | SKIPPED | N/A | N/A | `04b_nsys` |
| controls | SKIPPED | SKIPPED | N/A | N/A | `05_controls` |
| startup | SKIPPED | SKIPPED | N/A | N/A | `06_startup` |

- Launcher exit code: 1; session exit code: 1.
- Summary problem: numerics: NOT OK (FAIL, exit 1)
- Summary problem: soak: SKIPPED (skipped: stage numerics was not OK (strict chain), exit None)
- Summary problem: timing: SKIPPED (skipped: stage numerics was not OK (strict chain), exit None)
- Summary problem: nsys: SKIPPED (skipped: stage numerics was not OK (strict chain), exit None)
- Summary problem: controls: SKIPPED (skipped: stage numerics was not OK (strict chain), exit None)
- Summary problem: startup: SKIPPED (skipped: stage numerics was not OK (strict chain), exit None)

Pins and transport (MEASURED):

- `MD5SUMS_ALL`: `eb61317c0c493203fd55b7d0d7b9b922`, exactly 133 entries; every entry checked locally before sync and on the box before running.
- `box/PINS.md5`: `855bd2c10e496767583b6442fb579ba4`, exactly 15 entries checked.
- `box/m0_box.py`: `58b360bc5dcd2e3dc2864ec416705d25`; `box/run_m0_qual.sh`: `4d8cda24a63f1b5ab7d2db5f9e74bf67`.
- M0b module: `b3c522868335d0232812f2584137616b`; patch: `3697f3f7ac2b1b3960c317d26235c69b`.
- Sync inventory: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T065326Z/sync_files.txt`; exact SHA256 inventory `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T065326Z/local_sync_sha256.txt`; remote verification `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T065326Z/remote_sync_verify.log`. Current README/launcher dependencies included, including new `tests/box_build_matrix.*` and `tests/cubin_vs_full_compile.py`; inventory statistics in `sync_summary.json`.
- Fetch inventory: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T065326Z/remote_inventory.sha256`; SHA256 verification `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T065326Z/fetch_verify.log`; exact file inventory `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T065326Z/fetch_inventory.json`.
- Remote original result directory: `/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261103T065515Z_Fzxo2b`; full local copy: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_20261103T065326Z`.
- Pin logs: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T065326Z/local_pins.log`, `local_presync_pins.log`, `remote_pins.log`, `remote_postrun_pins.log`, `final_local_pins.log`.

Artifacts:

- Summary: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_20261103T065326Z/SUMMARY.json`; generated report: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_20261103T065326Z/REPORT.md`; launcher output: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T065326Z/batch.log`.
- Per-stage JSON: `<stage>/run/stage_<name>.json`; logs: `<stage>/<name>.log`; P4: `<stage>/clk_<name>.csv`; exit and verdict files: `<stage>/exitcode`, `<stage>/verdict`. Skipped markers replace skipped stage directories.
- Numerics vectors: `02_numerics/run/numerics_rows.pt` if emitted. Soak witnesses: `03_soak/run/witness_*.pt` if emitted. Timing: `04_timing/run/timing_raw.csv` if emitted. Nsys: `04b_nsys/m0qual.nsys-rep` and `stats*.csv` if executed.
- Operator controls, locks, quote, fuse, sync/fetch and cleanup receipts: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T065326Z`.

Abnormal conditions and limits:

- numerics why: ['m0b default late@96 x2^-8_T32: bit-identical vs stock 0.885 < stock A/A 1.0000 - 0.1', 'm0b swapped late@96 x2^-8_T32: bit-identical vs stock 0.885 < stock A/A 1.0000 - 0.1']
- numerics clock result: {"verdict": "INVALID", "rc": 1, "detail": "INVALID      busy   265/  517  sm 1935.0..1980.0 mem 3201.0..3201.0  SM clock not constant (1935-1980 MHz); slowdown bits: sw_power_cap 4/265  [/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261103T065515Z_Fzxo2b/02_numerics/clk_numerics.csv]"}
- MEASURED build evidence: 8/8 rank records; child primary context active [0]; 6/6 additional builds succeeded; 24/24 forwards recorded, all recorded finite=True; stock first calls 226.37 s.
- MEASURED prepare m0b/board: path_ok=True; prmt=True, sc6=True.
- MEASURED prepare m0b/plain: path_ok=True; prmt=True, sc6=False.
- MEASURED prepare m0b/lut: path_ok=True; prmt=False, sc6=False.
- MEASURED prepare m0/board: path_ok=True; prmt=True, sc6=True.
- MEASURED numerics FAIL reasons, copied directly from stage_numerics.json:
  - m0b default late@96 x2^-8_T32: bit-identical vs stock 0.885 < stock A/A 1.0000 - 0.1
  - m0b swapped late@96 x2^-8_T32: bit-identical vs stock 0.885 < stock A/A 1.0000 - 0.1
- MEASURED numerics inventory: 453 actual cases and 453 expected; scope `full`. All cases are M0b; M0 control fallbacks are reported in the prepare records.
- MEASURED numerics P4 INVALID independently of the numerical FAIL: SM clocks 1935..1980 MHz; sw_power_cap on 4/265 busy samples; memory 3201 MHz. Build P4 VALID. Clock validity and correctness verdicts are separate.
- No preemption, timeout, transport failure or additional start was observed. Numerics returned FAIL/exit 1 and the strict chain skipped every dependent stage. No timing or profiling was performed.
- Keeper/watchdog timers remained inactive and disabled from prestart through final inspection.
- The sync inventory excludes a pre-existing non-runtime symlink `serving/sglang/python/sglang/multimodal_gen/.claude/skills`, as did the first attempt; it is outside the launcher runtime dependencies.
- MEASURED failing case details (identical default/swapped): `late@96 x2^-8_T32`, bit-identical share 0.8846435546875 against required >=0.9 (stock A/A 1.0); vs-stock batch L2 0.0008863864897947995, worst-row 0.0018807266569903368; vs-oracle batch 0.0006758009399228048, worst-row 0.0013072116451432504. Recorded FAIL is the bit-identical-share gate, not an L2-bound miss.
- MEASURED all 453 M0b cases have nonfinite count 0 and finite oracles: True. Every one of the 15 M0b prepares passed its path gate; both M0-control prepares fell back.
- MEASURED M0 control fallback board@0: [fast-moe m0] experts@0: stock Marlin (RuntimeError: self-test T1: rel L2 1.485e-03 (tol 0.0012), worst row 1.485e-03 (tol 0.0052) vs the stock-boundary oracle)
- MEASURED M0 control fallback board@224: [fast-moe m0] experts@224: stock Marlin (RuntimeError: self-test T1: rel L2 1.514e-03 (tol 0.0012), worst row 1.514e-03 (tol 0.0052) vs the stock-boundary oracle)
- Exactly ONE start attempt and one qualification launcher invocation for this rerun. No OKC, Git command, install, child agent, serving artifact modification, partial rerun or box-side repair performed by this operator.
- Failed stages and skipped dependents are preserved; no failure was patched or retried.
- Operator container write probe omits GPU access; any NVIDIA-driver warning in that filesystem-only probe is separate from the launcher, which uses `--gpus all`.
- Synthetic single-GPU evidence only. Real-weight numerics, TP8/EP8 collectives, 60-layer exact-token agreement, serving timing and TTFT remain outside this batch. M0 is a control arm.
- Final VM state: `state STOPPED  started-today 0.33 h (cap 24 h)`.
- HOLD_START byte-for-byte restored: True. CLEANUP_COMPLETE: True.
- Keeper/watchdog final active states: `inactive, inactive`; enable states: `disabled, disabled`. Fuse disarmed only after STOPPED/HOLD verification.

Fetched artifact inventory (remote inventory, before this operator report was added):

| Artifact | Bytes |
|---|---|
| `01_build/build.log` | 4885 |
| `01_build/clk_build.csv` | 347279 |
| `01_build/exitcode` | 2 |
| `01_build/run/stage_build.json` | 14387 |
| `01_build/verdict` | 5 |
| `02_numerics/clk_numerics.csv` | 40986 |
| `02_numerics/exitcode` | 2 |
| `02_numerics/numerics.log` | 15422 |
| `02_numerics/run/numerics_rows.pt` | 1542234 |
| `02_numerics/run/stage_numerics.json` | 642934 |
| `02_numerics/verdict` | 5 |
| `03_soak.skipped` | 50 |
| `04_timing.skipped` | 50 |
| `04b_nsys.skipped` | 50 |
| `05_controls.skipped` | 50 |
| `06_startup.skipped` | 50 |
| `PINS.md5` | 1251 |
| `REPORT.md` | 4760 |
| `SUMMARY.json` | 2338 |
| `batch_env.txt` | 237 |
| `build.command` | 866 |
| `numerics.command` | 875 |
| `probe.command` | 1059 |
| `probe.log` | 550 |
| `probe_build.py` | 712 |
| `summary.command` | 860 |
| `summary.log` | 1434 |

- MEASURED container image SHA256: `11244d805109814bad974f763a0b5255ce41a42c89da36acf2bb2a9f3ec5db61`.
