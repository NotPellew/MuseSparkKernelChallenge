# M0/M0b single-H200 operator report

Written 2026-11-03 05:24:12 UTC after `date -u`.

**QUALIFICATION FAIL**

- Authorization: Yannic 2026-11-03 ~01:35 UTC; ONE single-GPU M0/M0b batch, <3 GPU-h, strict spot < $3/GPU-h, stopped after. Kimi r3 and Sol r4 OK TO RUN; no other batch, retry, OKC, Git, install, child agent or serving artifact modification.
- Command: `bash serving/m0_20261103/box/run_m0_qual.sh --fix-perms` (no `--real-ckpt`).
- MEASURED VM start request: 2026-11-03T05:13:04Z; stop request: 2026-11-03T05:22:34Z; STOPPED confirmed: 2026-11-03T05:23:03Z.
- MEASURED SSH ready: 2026-11-03T05:14:08Z; qualification launcher: 2026-11-03T05:14:17Z to 2026-11-03T05:22:31Z; fetch completed: 2026-11-03T05:22:34Z.
- MEASURED price admission: $1.09/GPU-h, observed 2026-11-03T05:13:04.427286+00:00; effective 2026-11-03T04:56:00Z; strict < $3 gate True.
- CALCULATED conservative single-GPU VM window (start request through confirmed STOPPED, including provisioning/sync/fetch): 599 s = 9.983 GPU-min = 0.166389 GPU-h; cost at gated price **$0.181364**. This is a budget/cost estimate at the admission quote, not an invoice or measured GPU kernel runtime.
- Budget: WITHIN 180 GPU-min. Independent systemd-user fuse deadline 2026-11-03T08:03:04Z; execution also limited to budget minute 160 for fetch/stop reserve.

VM control events (MEASURED, copied from `h200/results/vmctl.log`):

- 2026-11-03T05:13:31+00:00 START by orchestrator (was STOPPED)
- 2026-11-03T05:23:03+00:00 STOP by orchestrator

Stage verdicts and exit codes below are copied by script from the fetched `SUMMARY.json`; skipped stages have no execution exit code.

| Stage | Status | Verdict | Exit code | P4 clocks | Artifact |
|---|---|---|---|---|---|
| build | NOT OK | FAIL | 1 | VALID | `01_build` |
| numerics | SKIPPED | SKIPPED | N/A | N/A | `02_numerics` |
| soak | SKIPPED | SKIPPED | N/A | N/A | `03_soak` |
| timing | SKIPPED | SKIPPED | N/A | N/A | `04_timing` |
| nsys | SKIPPED | SKIPPED | N/A | N/A | `04b_nsys` |
| controls | SKIPPED | SKIPPED | N/A | N/A | `05_controls` |
| startup | SKIPPED | SKIPPED | N/A | N/A | `06_startup` |

- Launcher exit code: 1; session exit code: 1.
- Summary problem: build: NOT OK (FAIL, exit 1)
- Summary problem: numerics: SKIPPED (skipped: stage build was not OK (strict chain), exit None)
- Summary problem: soak: SKIPPED (skipped: stage build was not OK (strict chain), exit None)
- Summary problem: timing: SKIPPED (skipped: stage build was not OK (strict chain), exit None)
- Summary problem: nsys: SKIPPED (skipped: stage build was not OK (strict chain), exit None)
- Summary problem: controls: SKIPPED (skipped: stage build was not OK (strict chain), exit None)
- Summary problem: startup: SKIPPED (skipped: stage build was not OK (strict chain), exit None)

Pins and transport (MEASURED):

- `MD5SUMS_ALL`: `529de9970c8a87d99c6f6c1d7578cb3e`, every listed entry checked locally before sync and on the box before execution.
- `box/PINS.md5`: `2666cf00cf418bb553ab91ffd7112d5e`, exactly 15 entries checked.
- `box/m0_box.py`: `f246da3c6f391116c32e56a21ce28506`; `box/run_m0_qual.sh`: `4d8cda24a63f1b5ab7d2db5f9e74bf67`.
- M0b module: `7af36a5da90cd6a4e7c3a1116cf182cd`; patch: `6688354c97e3bca2e1c7dcb0437f6799`.
- Sync inventory: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T051158Z/sync_files.txt`; local SHA256 inventory `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T051158Z/local_sync_sha256.txt`; remote verification `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T051158Z/remote_sync_verify.log`.
- Fetch inventory: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T051158Z/remote_inventory.sha256`; hash verification `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T051158Z/fetch_verify.log`; exact file inventory `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T051158Z/fetch_inventory.json`.
- Remote original result directory: `/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261103T051418Z_HOa6RC`; full local copy: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_20261103T051158Z`.
- Pins verification logs: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T051158Z/local_pins.log`, `local_presync_pins.log`, `remote_pins.log`, `remote_postrun_pins.log`.

Artifacts:

- Qualification summary and generated report: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_20261103T051158Z/SUMMARY.json`, `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_20261103T051158Z/REPORT.md`; launcher output `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T051158Z/batch.log`.
- Per-stage JSON: `<stage>/run/stage_<name>.json`; logs: `<stage>/<name>.log`; P4: `<stage>/clk_<name>.csv`; exit and launcher verdict files: `<stage>/exitcode`, `<stage>/verdict`. Skipped markers replace directories for skipped stages.
- Numerics raw row/expert vectors: `02_numerics/run/numerics_rows.pt` if stage completed. Soak witnesses: `03_soak/run/witness_*.pt` if emitted. Timing: `04_timing/run/timing_raw.csv` if emitted. Nsys: `04b_nsys/m0qual.nsys-rep` and `stats*.csv` if executed.
- All operator actions, locks, quote, fuse, sync/fetch receipts, and cleanup: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0qual_ops_20261103T051158Z`.

Abnormal conditions and limits:

- MEASURED build failure: 2 of 6 additional builds failed. Both M0b configurations without PRMTSC (LUT), with/without `-DOKC_WGSDAI=0`, report extension compiler rc 1.
- Failed build defines (copied from stage JSON): `-DOKC_NW=16 -DOKC_FAST1=0 -DOKC_EPI4=0 -DOKC_WGS=1 -DOKC_MRND=1`; error: `RuntimeError: extension build failed (rc 1):  | 1 error detected in the compilation of "/tmp/m0qual_cache_umxEqb/torch_ext/sgl_msfm_m0b_aeec71b2_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_mrnd1_okc_dq71_sm90a/cuda.cu". | ninja: build stopped: subcommand failed.`.
- Failed build defines (copied from stage JSON): `-DOKC_NW=16 -DOKC_FAST1=0 -DOKC_EPI4=0 -DOKC_WGS=1 -DOKC_WGSDAI=0 -DOKC_MRND=1`; error: `RuntimeError: extension build failed (rc 1): 1 error detected in the compilation of "/tmp/m0qual_cache_umxEqb/torch_ext/sgl_msfm_m0b_aeec71b2_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_wgsdai0_okc_mrnd1_okc_dq71_sm90a/cuda.cu". | [2/3] ccache c++ -MMD -MF main.o.d -DTORCH_EXTENSION_NAME=sgl_msfm_m0b_aeec71b2_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_wgsdai0_okc_mrnd1_okc_dq71_sm90a -DTORCH_API_INCLUDE_EXTENSION_H -isystem /opt/sglang/lib/python3.12/site-packages/torch/include -isystem /opt/sglang/lib/python3.12/site-packages/torch/include/torch/csrc/api/include -isystem /usr/local/cuda/include -isystem /usr/include/python3.12 -fPIC -std=c++20 -c /tmp/m0qual_cache_umxEqb/torch_ext/sgl_msfm_m0b_aeec71b2_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_wgsdai0_okc_mrnd1_okc_dq71_sm90a/main.cpp -o main.o  | ninja: build stopped: subcommand failed.`.
- MEASURED failed prepare: m0b / lut: `STOCK (prepare_layer returned None)`; path_ok=False.
- MEASURED build evidence: 8/8 rank records; child primary context active [0]; 18/24 planned forwards recorded, recorded forwards all finite=True; stock first calls 227.04 s.
- Compiler root cause remains UNKNOWN: the producer retained truncated compiler-error tails, which name the failed CUDA source and compiler rc, but omit the precise compiler diagnostic. The launcher removed its temporary build cache as designed; no repair, rerun or diagnostic compilation was attempted.
- No preemption or timeout was observed. The launcher and summary returned 1 for the recorded build FAIL; all dependent stages were skipped.
- Operator final inspection found keeper/watchdog timers inactive but enabled. Applied `systemctl --user disable --now` to both as requested; final state is inactive and disabled. Before/after and command receipts are retained in the ops directory.
- No automatic restart, second start attempt, partial rerun, or box-side artifact repair was performed. Any failed stage and skipped dependents are preserved.
- The operator container write probe deliberately omitted GPU access; its NVIDIA-driver warning is from that filesystem-only probe. The qualification launcher independently detected the H200 and used `--gpus all`.
- Synthetic single-GPU evidence only. Real-weight numerics, TP8/EP8 collectives, full-depth token agreement, serving timing and TTFT remain outside this batch. M0 is a control arm.
- Final VM state: `state STOPPED  started-today 0.16 h (cap 24 h)`.
- HOLD_START byte-for-byte restored: True. CLEANUP_COMPLETE: True.
- Keeper/watchdog final active states: `inactive, inactive`; enable states: `disabled, disabled`. Fuse disarmed after STOPPED/HOLD verification.

Fetched artifact inventory (exactly the remote inventory, before this operator report was added):

| Artifact | Bytes |
|---|---|
| `01_build/build.log` | 4257 |
| `01_build/clk_build.csv` | 349472 |
| `01_build/exitcode` | 2 |
| `01_build/run/stage_build.json` | 13578 |
| `01_build/verdict` | 5 |
| `02_numerics.skipped` | 47 |
| `03_soak.skipped` | 47 |
| `04_timing.skipped` | 47 |
| `04b_nsys.skipped` | 47 |
| `05_controls.skipped` | 47 |
| `06_startup.skipped` | 47 |
| `PINS.md5` | 1251 |
| `REPORT.md` | 1731 |
| `SUMMARY.json` | 2070 |
| `batch_env.txt` | 237 |
| `build.command` | 866 |
| `probe.command` | 1059 |
| `probe.log` | 550 |
| `probe_build.py` | 712 |
| `summary.command` | 860 |
| `summary.log` | 1515 |

- MEASURED container image: `11244d805109814bad974f763a0b5255ce41a42c89da36acf2bb2a9f3ec5db61` (SHA256 value; see host preflight and batch_env.txt for full prefix).
