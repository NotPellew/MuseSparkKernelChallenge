# Gate measurement operator report: preflight refused

Written 2026-11-04 18:59:00 UTC after `date -u`.

**Operator outcome 2 — PREFLIGHT REFUSED; NO BATCH VERDICT. Launcher: NOT RUN (no launcher exit code). Raw operator-session code: 90 after an explicit TERM to enter unconditional cleanup.**

**bias statistic viable: UNKNOWN / NOT MEASURED.**

The upload failed because remote serving/ is root-owned. The operator used unprivileged rsync instead of elevated remote rsync. The exact gate directory could not be created. This is an operator setup failure, not evidence about the frozen M0d, its self-test, or the proposed fix. All failing-instance and defect outcomes remain unmeasured. No batch launch, patch, permission repair, second run or second VM start was performed.

All timestamps and counts below are MEASURED from retained receipts and copied by this script. VM duration and cost are CALCULATED from the conservative request-to-observed-STOPPED interval and the gated single-GPU price, excluding other cloud charges.

## VM times, GPU budget and price

| event | value |
|---|---|
| Start requested UTC | 2026-11-04T18:53:39Z |
| SSH ready UTC | 2026-11-04T18:54:39Z |
| Abort requested UTC | Wed Nov  4 18:56:45 UTC 2026 |
| Stop requested UTC | 2026-11-04T18:56:45Z |
| STOPPED observed UTC | 2026-11-04T18:57:14Z |
| VM conservative seconds / GPU-minutes | 215.0 / 3.5833333333333335 |
| Spot USD/GPU-hour | 2.8 |
| GPU cost USD at gated price | 0.1672222222222222222222222222 |
| Remaining of authorized 45 GPU-minutes | 41.416666666666664 |
| Starts used in this batch / launcher requests | 1 / 0 |
| Independent 22-minute fuse deadline UTC | 2026-11-04 19:15:39 UTC |

The fresh price gate passed immediately before the one start request:
```json
{
  "observed_utc": "2026-11-04T18:53:39Z",
  "quote": {
    "sku_id": "sku-e00agrh84hf7fwlrgsfsv",
    "product_title": "Preemptible NVIDIA\u00ae H200 NVLink",
    "region": "eu-north1",
    "compute_instance": {
      "platform": "gpu-h200-sxm"
    },
    "price": {
      "value": "2.8",
      "currency": "usd",
      "unit_title": "GPU hour"
    },
    "effective_time": "2026-11-04T18:26:00Z"
  },
  "limit": "strictly under 3 USD/GPU hour",
  "pass": true
}
```

One-hour start spacing was checked against .last_start_attempt. The independent systemd-user fuse was armed and read back before the start. It was disarmed only after STOPPED. No keepalive ran. The local ensure/window/exclusive-operations locks were held. Keeper/watchdog timer/service readbacks were inactive, with both timers disabled, before and after. HOLD_START was restored byte-for-byte. This start used 3.5833333333333335 of the 45 GPU-minutes; the second start remains unspent.

## Pins and exact sync

| receipt | result |
|---|---|
| preparation_pins.log | ALL_PINS_VERIFIED |
| local_pins.stdout | ALL_PINS_VERIFIED |
| immediate_local_pins.stdout | ALL_PINS_VERIFIED |
| final_local_pins.log | ALL_PINS_VERIFIED |
| remote_pins.attempt1.stdout | NOT REACHED |

The seven explicit requested MD5 identities, 31 PINS_v3 entries, 24 MD5SUMS_v3 entries, and pinned SGLang base tree verified locally. The seven explicit checks are copied verbatim:
```text
serving/m0_20261104_gate/PREREG_v3.md: OK
serving/m0_20261104_gate/PINS_v3.md5: OK
serving/m0_20261104_gate/MD5SUMS_v3: OK
serving/m0_20261104_gate/box/gate_probe.py: OK
serving/m0_20261104_gate/box/gate_summary.py: OK
serving/m0_20261104_gate/box/run_gate.sh: OK
serving/release_m0d_20261104/patch.diff: OK
ALL_PINS_VERIFIED
```

The sync list was expanded exclusively from serving/m0_20261104_gate/SYNC_FILES.txt, excluding __pycache__, with no external cache or weights:
```json
{
  "files": 5635,
  "bytes": 77554143,
  "no_pycache": true,
  "only_SYNC_FILES_entries": true
}
```

Every local sync file was SHA256-verified (local_sync_verify.stdout). Remote SHA256 verification, remote pin assertions, token-presence preflight, service/GPU lock acquisition and the detached launch were NOT REACHED. No HF token or HF token variable was sent and no Hugging Face cache was synced. The gate never ran, so there was no token-dependent download. No serving artifact was modified locally. Remote sync is incomplete and is not certified.

The permission failure is copied verbatim from sync_exact_files.attempt1.stderr:
```text
** WARNING: connection is not using a post-quantum key exchange algorithm.
** This session may be vulnerable to "store now, decrypt later" attacks.
** The server may need to be upgraded. See https://openssh.com/pq.html
rsync: [generator] failed to set times on "/home/okc/MuseSparkKernelChallenge/serving": Operation not permitted (1)
rsync: [generator] recv_generator: mkdir "/home/okc/MuseSparkKernelChallenge/serving/m0_20261104_gate" failed: Permission denied (13)
*** Skipping any contents from this failed directory ***
rsync: [generator] failed to set times on "/home/okc/MuseSparkKernelChallenge/serving/m0_20261104_realprobe": Operation not permitted (1)
rsync error: some files/attrs were not transferred (see previous errors) (code 23) at main.c(1356) [sender=3.4.1]
```

The retry helper treated rsync code 23 as recoverable and made 6 identical upload attempts, all refused. These are sync retries, not VM starts or batch runs. The operator aborted at Wed Nov  4 18:56:45 UTC 2026 to stop spending before the launch cutoff. The missing sudo rsync setting and treating this permission error as retryable were operator mistakes. No in-place repair or second run was attempted. All attempt receipts are retained.

## Requested measurement extraction

| field | observed result |
|---|---|
| Summary verdict lines | No summary produced; no batch verdict |
| bias statistic viable | UNKNOWN / NOT MEASURED |
| Reproduction | 0/21 items evaluated; not reproduced is NOT inferred |
| F1 / F2 / REFUTES | UNKNOWN / UNKNOWN / UNKNOWN; 0/25 failing instances evaluated |
| Dominant shares and M0d/stock ULP distances | NOT MEASURED |
| Stock on the same inputs / A-A | NOT MEASURED |
| C1 / C2 / report-only C3 | NOT MEASURED |
| No-local exact-zero invariant, both arms | NOT MEASURED |
| Clean-arm signed bias, each arm | NOT MEASURED |
| Required defect doses and R=4 separation | NOT MEASURED for all six (below) |
| Candidate bounds and both margins | No candidates produced; no deployment inference |
| HF range payload / download speed | 0 bytes / NOT APPLICABLE |
| Batch-result fetch bytes / speed | 0 bytes / NOT APPLICABLE |
| Host-memory peak | UNKNOWN: separate host sampler was not started |

| required defect | achieved dose | bias / excess / ulpmax / batch separation | cleared R=4 |
|---|---|---|---|
| Q-expert | NOT MEASURED | NOT MEASURED | UNKNOWN |
| Q-row | NOT MEASURED | NOT MEASURED | UNKNOWN |
| K-expert | NOT MEASURED | NOT MEASURED | UNKNOWN |
| K-expert-neg | NOT MEASURED | NOT MEASURED | UNKNOWN |
| K-scale16 | NOT MEASURED | NOT MEASURED | UNKNOWN |
| O-group16 | NOT MEASURED | NOT MEASURED | UNKNOWN |

There is no summary from which to copy numerical cause or separation rows; fabricating zeros would imply observations that never occurred. No prior batch result was substituted. The planned 25 failures remain unanswered on these inputs.

## Fetch, cleanup and abnormalities

No remote operator directory, gate result directory, gate container, scratch or sampler was created because upload failed before preflight. Thus no batch evidence existed to fetch; the evidence consists of the locally retained command stdout/stderr and events. The unconditional exit cleanup restored HOLD_START, stopped the VM, and verified STOPPED. No remote operator directory needs deletion. No local Docker action, OKC, Git action, install or child agent was used.

The stale-PID fix was implemented and tested locally before this start: final-inventory extra files deleted remotely are moved intact to ops/incremental_only_files before exact equality; missing or changed expected files still fail. That final-fetch path was not exercised by this preflight refusal. OPERATOR_REVIEW.md and operator_scripts.sha256 retain the source inspection and seals.

Batch fixture leak-scan logic: {"source": "serving/m0_20261104_gate/tests/fixtures_cpu.py", "source_sha256": "9c291ce0568e957de06edaf6fca6713c7455c724c74bc871c5dc868509fa3027", "records_scanned": 0, "findings": [], "status": "NOT APPLICABLE: batch never launched, no fetched batch records; empty-set invocation only"}. No fetched weight/scale records exist; this empty-set result establishes no real-record leak-scan coverage. The local results/ops safety scan below checks sizes, extensions and token-pattern presence without printing matching values.

## What stays unanswered

All measurement questions stay unanswered: reproduction, one-step cause classes and dominant-element attribution, stock comparisons, exact-zero invariants, signed bias, defect dose/separation and candidate margins. The batch never ran and supplies no positive or negative arithmetic evidence. The future replacement self-test, independent held-out layer/rank re-probe, integration checks, full real-activation / TP8 / EP8 behavior and deployment qualification remain outside this start.

## Artifact locations and final state

- Report and structured extraction: /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/gate_20261104T185112Z
- Operator scripts, review, pins, upload failures, UTC events, fuse and shutdown receipts: /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/gate_ops_20261104T185112Z
- Remote packet sync: incomplete; remote gate pins are NOT verified.

Final VM state: **STOPPED**. **HOLD_START restored byte-for-byte. CLEANUP_COMPLETE verified.** Keeper/watchdog timers remain disabled and inactive.

## Largest local result files before this report

| bytes | file |
|---|---|
| 3076 | operator_extract.json |
| 299 | weight_leak_scan.json |

## Largest local ops files

| bytes | file |
|---|---|
| 831935 | local_sync_sha256.txt |
| 483723 | local_sync_verify.stdout |
| 460025 | sync_files.txt |
| 18006 | write_report.py |
| 17040 | session.py |
| 13487 | write_preflight_report.py |
| 4583 | spot_price.stdout |
| 3806 | remote_preflight.sh |
| 3435 | events.jsonl |
| 3196 | OPERATOR_REVIEW.md |

No .safetensors or files above 200,000,000 bytes are permitted. local_results_safety.json includes the finished report.

