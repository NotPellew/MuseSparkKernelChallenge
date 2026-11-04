# M0d realprobe operator report

Written 2026-11-04 14:07:39 UTC after `date -u`.

**REALPROBE INVALID EVIDENCE (1): treated as a BLOCKER; nothing here may be used; go to T3 and Yannic**

The SSH connection closed during Q5 build. Fetch-back also failed with SSH 255 before any remote result file was retrieved. The actual launcher exit and cause of the interruption are UNKNOWN; preemption is possible but unconfirmed. This report contains no GPU result evidence. All available operator numbers below are MEASURED from retained receipts unless explicitly labelled CALCULATED or UNKNOWN. Tables are copied or derived by this ops directory's `write_report.py`; serving inputs were not edited.

## Session and cost

| event | value |
|---|---|
| Launcher exit | UNKNOWN (SSH transport 255; no remote launcher exit receipt) |
| SSH transport exit | 255 |
| Session exit | 255 |
| Summary exit | 1 |
| VM start requested UTC | 2026-11-04T14:00:01Z |
| SSH ready UTC | 2026-11-04T14:01:06Z |
| Launcher start UTC | 2026-11-04T14:01:17Z |
| SSH execution connection ended UTC | 2026-11-04T14:04:14Z |
| Stop requested UTC | 2026-11-04T14:04:14Z |
| STOPPED observed UTC | 2026-11-04T14:04:54Z |
| Conservative VM interval s / GPU-min (CALCULATED) | 293.0 / 4.883333333333334 |
| Gated USD/GPU-h | 2 |
| Cost at gated price USD (CALCULATED, excludes non-GPU charges) | 0.1627777777777777777777777778 |
| Fuse deadline UTC | 2026-11-04T14:45:01Z |
| Final VM state | state STOPPED  started-today 0.39 h (cap 24 h) |
| HOLD_START | HOLD_START_RESTORED |
| CLEANUP_COMPLETE | True |

Exactly one start attempt and one launcher invocation; no retry, patch, restart, install, okc, git, child agent, or local Docker action. Spot gate is `price_gate.json`; authorization and both OK-WITH-RISKS reviews are those supplied in the task.

## Pins, sync, secrets and cleanup

All six requested MD5 identities, all 26 PINS_v3 entries, all 54 MD5SUMS_v3 entries and all 5,526 SGLang base-tree entries passed locally and on the VM before execution. All 6,039 sync files were SHA256-verified on the VM. Post-run pins could not be checked because SSH closed.

| receipt | result |
|---|---|
| local_pins.log | ALL_PINS_VERIFIED |
| local_presync_pins.log | ALL_PINS_VERIFIED |
| remote_pins.log | ALL_PINS_VERIFIED |
| remote_postrun_pins.log | NOT VERIFIED / see receipt |

sync_inventory.json: `{"bytes": 99979172, "files": 6039}`

fetch_inventory.json: `{}`

remote_cleanup_inspection.json: `{}`

Token-presence check (no token names/values logged): {"token_variable_present": false, "token_file_present": false, "presence_only": true}

Launcher cleanup receipt: `{}`

Summary regenerated locally after fetch: yes; no remote files could be fetched; generated from absent stage records, not GPU evidence.

## Transfers (MEASURED)

HF range download: `{"abort": null, "bytes_used": null, "client": null, "elapsed_s": null, "items_done": null, "items_failed": null, "items_total": null, "mb_per_s": null, "started_utc": null, "status": null, "updated_utc": null}`

Download MB/s is the fetcher's cumulative bytes_used / elapsed_s / 1e6, including waits and any retried bytes, not an instantaneous link speed. Range-byte integrity uses HTTPS content-address headers as accepted in PREREG_v3; ranges are not whole-file content-hashed.

sync.log:
```text
Number of files: 7,010 (reg: 6,039, dir: 971)
Total file size: 99,979,172 bytes
Total transferred file size: 26,139,080 bytes
Literal data: 26,139,080 bytes
Matched data: 0 bytes
Total bytes sent: 3,481,085
Total bytes received: 9,800
sent 3,481,085 bytes  received 9,800 bytes  997,395.71 bytes/sec
total size is 99,979,172  speedup is 28.64
```

fetch.log:
```text
```

## Verdict, every stage and blocker

| stage | state | rc | last progress |
|---|---|---|---|
| q5build | NOT RUN | None | None |
| stockwarm | NOT RUN | None | None |
| q1 | NOT RUN | None | None |
| q3 | NOT RUN | None | None |
| q2 | NOT RUN | None | None |
| q4 | NOT RUN | None | None |
| q5nonroot | NOT RUN | None | None |

Offline stage states describe absent fetched records only; NOT RUN does not establish what executed remotely. Q5 build start was observed at 14:01:27 UTC in batch.log; its completion and all question measurements are UNKNOWN.

B1:
- none recorded; not assessable without remote evidence

B2:
- none recorded; not assessable without remote evidence

B3:
- none recorded; not assessable without remote evidence

B4:
- none recorded; not assessable without remote evidence

B5:
- none recorded; not assessable without remote evidence

B6:
- none recorded; not assessable without remote evidence

invalid:
- fetch: no fetch receipt (fetch_state.json)

stop_tell_t3:
- none

incomplete:
- stage q5build NOT RUN ()
- stage stockwarm NOT RUN ()
- stage q1 NOT RUN ()
- stage q3 NOT RUN ()
- stage q2 NOT RUN ()
- stage q4 NOT RUN ()

reports:
- non-root control (report only): NOT RUN; None in None s; None
- CLEANUP NOT VERIFIED (operator: check the container and the weight scratch on the VM): None

## Q1: admission and gates (UNANSWERED)

No per-layer/rank result was retrieved. FAST/fallback, reason, selected build, every gate value and margin, CONDITIONAL and forced-sweep items are UNKNOWN for all 32 items. Bounds are preregistered, not measured: row < 0.0052; batch < 0.0012; expert < 0.0028; pooled < 0.001; empty output == 0, T128 touched experts == 32.

| layer | ranks | path / reason | build | gate values / margins | CONDITIONAL / forced sweep |
|---|---|---|---|---|---|
| 1 | 0-7 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN |
| 2 | 0-7 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN |
| 31 | 0-7 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN |
| 59 | 0-7 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN |

## Q2: 60 layers x 8 ranks (UNANSWERED)

0 of 480 expected guard records were retrieved; pass/failure counts, header and norm checks, scale-byte coverage, LUT/PRMT/SC6 outcomes and refusal reasons are UNKNOWN. No measured success or failure is established.

## Q3: per-width M0d vs stock beside stock A/A (UNANSWERED)

Conditional proxy, report only per PREREG_v3. No per-rank cases or eight-rank sums were retrieved. No agreement, acceptance or token-flip estimate can be made. The following lists the sealed inventory, not measurements.

| width | M0d vs stock | stock A/A |
|---|---|---|
| 1 | UNKNOWN | UNKNOWN |
| 4 | UNKNOWN | UNKNOWN |
| 8 | UNKNOWN | UNKNOWN |
| 16 | UNKNOWN | UNKNOWN |
| 24 | UNKNOWN | UNKNOWN |
| 32 | UNKNOWN | UNKNOWN |
| 40 | UNKNOWN | UNKNOWN |
| 48 | UNKNOWN | UNKNOWN |
| 56 | UNKNOWN | UNKNOWN |
| 64 | UNKNOWN | UNKNOWN |
| 80 | UNKNOWN | UNKNOWN |
| 96 | UNKNOWN | UNKNOWN |
| 112 | UNKNOWN | UNKNOWN |
| 128 | UNKNOWN | UNKNOWN |
| 144 | UNKNOWN | UNKNOWN |
| 160 | UNKNOWN | UNKNOWN |
| 176 | UNKNOWN | UNKNOWN |
| 192 | UNKNOWN | UNKNOWN |
| 208 | UNKNOWN | UNKNOWN |
| 224 | UNKNOWN | UNKNOWN |
| 240 | UNKNOWN | UNKNOWN |
| 256 | UNKNOWN | UNKNOWN |

## Q4: the 14 widths (UNANSWERED)

0 of 322 expected numeric records and 0 of 28 expected soak records were retrieved. All measured errors and bit-exact counts are UNKNOWN. Preregistered bounds: oracle batch <= 0.0012 / row <= 0.0052; stock batch <= max(0.0015, 4 x A/A) / row <= max(0.0075, 4 x A/A); bit share >= A/A - 0.10; per-configuration median vs stock <= 0.001. Soak: N >= 300, K=8, synced=3; zero bit mismatches; vs synced <= 0.001 / vs oracle <= 0.0018 / synced vs oracle <= 0.0012 / synced spread <= 0.001.

| width | values vs bounds | queued bit-exact count | synced bit-exact count |
|---|---|---|---|
| 24 | UNKNOWN | UNKNOWN | UNKNOWN |
| 40 | UNKNOWN | UNKNOWN | UNKNOWN |
| 48 | UNKNOWN | UNKNOWN | UNKNOWN |
| 56 | UNKNOWN | UNKNOWN | UNKNOWN |
| 80 | UNKNOWN | UNKNOWN | UNKNOWN |
| 96 | UNKNOWN | UNKNOWN | UNKNOWN |
| 112 | UNKNOWN | UNKNOWN | UNKNOWN |
| 144 | UNKNOWN | UNKNOWN | UNKNOWN |
| 160 | UNKNOWN | UNKNOWN | UNKNOWN |
| 176 | UNKNOWN | UNKNOWN | UNKNOWN |
| 192 | UNKNOWN | UNKNOWN | UNKNOWN |
| 208 | UNKNOWN | UNKNOWN | UNKNOWN |
| 224 | UNKNOWN | UNKNOWN | UNKNOWN |
| 240 | UNKNOWN | UNKNOWN | UNKNOWN |

## Q5 and q5nonroot (UNANSWERED)

Q5 build started at 14:01:27 UTC. No completion, rank or memory receipt was fetched. Build result, actual directory, duration, ready/racing ranks, selected libraries and NVML peak are UNKNOWN. The intended race was ranks 0-7, but its execution is unverified. q5nonroot outcome and time are UNKNOWN.

## Interruption and cleanup limits

- SSH closed at 14:04:14 UTC during the observed Q5 stage, with execution transport exit 255. Actual launcher exit is UNKNOWN.
- The single fetch-back attempt also exited 255; no remote inventory or result file was retrieved (0 bytes). HF download bytes and measured speed are UNKNOWN. The sync rate above measures PC-to-VM sync, not HF download.
- Cause is UNKNOWN: preemption is possible but not confirmed. Cloud status exposes state and network interfaces, no stop reason. No restart or retry was attempted.
- The frozen stdlib-only summary was regenerated locally after the failed fetch, against absent stage records. Its exit 1 / INVALID verdict records missing evidence, not a demonstrated kernel defect. Its NOT RUN states are absence-of-evidence labels.
- Remote scratch deletion and run-container removal are UNKNOWN: the cleanup inspection itself failed with SSH 255. Residual weights may remain only on the stopped VM disk.
- EXIT cleanup restored HOLD_START byte-for-byte, issued vmctl stop regardless of SSH failure, verified STOPPED, wrote CLEANUP_COMPLETE and disarmed the 45-minute fuse. Keeper and watchdog timers remain disabled and inactive.
- No serving result, real-layer qualification or 14-width qualification was obtained. Full-model TP8/EP8, real activations, text, DFlash acceptance, token agreement, TTFT and throughput remain unestablished.

## Local artifacts and weight exclusion

- Results: /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/realprobe_20261104T135923Z
- Ops execution/receipts: /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/realprobe_ops_20261104T135923Z
- Remote result path observed: /home/okc/MuseSparkKernelChallenge/h200/results/realprobe_20261104T140118Z_yLLquZ
- The OPERATOR_BATCH_TRANSCRIPT.log is a local copy of the received launcher transcript; REPORT.md and SUMMARY.json were generated locally, not fetched.
- No remote result bytes were fetched. Local results contain no .safetensors and no file above 200 MB; largest-file details follow in local_results_safety.json.

Final VM state: state STOPPED  started-today 0.39 h (cap 24 h); HOLD_START_RESTORED.


Largest locally generated files at exclusion check (MEASURED; before audit insertion):

| bytes | file |
|---|---|
| 10584 | OPERATOR_REPORT.md |
| 2103 | operator_extract.json |
| 1396 | REPORT.md |
| 1243 | SUMMARY.json |
| 783 | OPERATOR_BATCH_TRANSCRIPT.log |

