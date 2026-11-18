# v2i-C versus frozen B: interrupted H200 batch

Written 2026-11-18T08:20:30Z. **VM lost before a final decision was recovered; cause not established. VM STOPPED.** One release, one start attempt and one identical detached host-entry invocation; no retry, job/probe/scorer rerun, git command or okc command.

**Identity and gates.** SEAL `2526663aec38e1aa33adec16b5a351a5`; candidate C `de5ccfdec6a0973de8ca3d1446e112b6`; frozen B `8f97133774f5acf97cd6e2a034392291`. Raw A/C are frozen B and raw B is candidate C. The named harness review was CLEAR TO START. Both requested checks exited 0, including `SLICES 11 914373632`. All 32 sealed files verified before release and still verify after the interruption. Synced-file permissions passed. The three result directories were absent before release. The proposed HOLD queue line was appended once. Project inventory showed only this stopped H200 VM; the last prior request was 01:41:14.735197 UTC, more than an hour before this one.

**UTC times and GPU-minutes.** Local start request `2026-11-18T07:59:10.476091+00:00`; provider start created `2026-11-18T07:59:10.675595Z`, completed `2026-11-18T07:59:36.444755Z`. The last successful snapshot was `snapshot_20261118T081555Z.stdout`, recording no gate completion and no decision. First observed SSH failure: 08:16:50 UTC. Serial guest power-down: `2026-11-18T08:16:57.069081Z`. Provider Stop Instance created `2026-11-18T08:17:56.069467Z`, completed `2026-11-18T08:18:04.208156Z`. Persisted independent STOPPED confirmation: `2026-11-18T08:18:38Z`; subsequent provider read `2026-11-18T08:19:09Z` also reports STOPPED. The provider stop follows the serial shutdown; neither the batch watcher nor our independent fuse initiated it. These receipts do not establish who or what initiated the guest shutdown or provider stop; no preemption claim is made.

Start-request to provider stop completion: **18.895534 GPU-min elapsed upper bound**. Conservative start-request to persisted STOPPED confirmation: **19.458732 GPU-min**. Neither is a provider billing measurement. With the instructed 43.84 GPU-min debit for batch B, aggregate conservative usage is **63.298732 GPU-min**, leaving **56.701268** of the 120-minute allowance. This batch's cap was 65 GPU-min.

**Fresh price.** The strict eu-north1 < $3/GPU-h gate passed immediately before release:

```json
{
  "observed_utc": "2026-11-18T07:59:08Z",
  "region": "eu-north1",
  "price": {
    "value": "2.18",
    "currency": "usd",
    "unit_title": "GPU hour"
  },
  "pass": true
}
```

**Deadline and independent fuse.** Immediately before release, the epoch was `1794988748`; the deadline was `1794992648` (09:04:08 UTC). Independent user-systemd timer `m0ec1-stop-20261118t075841z.timer` was armed and read back active before release for 08:59:08 UTC (deadline minus 300 s), with RuntimeMaxSec=180, KillMode=control-group and TimeoutStopSec=5. It was still active during the SSH failure. It did not fire. After STOPPED confirmation only, HOLD_START was restored byte-identical and the timer was stopped; its final state is inactive.

**Results and decision.json.** Partial results: `h200/results/m0ec1_20261118_measure/`; operator receipts: `h200/results/m0ec1_ops_20261118T075841Z/`; worker job `0882-nw-m0ec1-rank-prefill`. There are 54 recovered top-level measurement files, inventoried in `recovered_measure_files.json`. Stock and all three warm-ups completed. Recovered timing JSONs include all three block-0 arms and block-1 arms B/C; block-1 arm A was the latest observed running process. No soak/profile/final-score completion was recovered. Incremental pulls succeeded through the last successful snapshot, then failed at the first SSH reset. No final fetch was possible after the VM stopped.

**decision.json verbatim: unavailable.** No `decision.json` was recovered, so there is no scorer verdict to reproduce. No replacement decision file was created and no verdict was inferred. Job exit code: **not recovered**. Last observed gate `done`: `None`; no completion file was fetched. Host-entry SSH transport rc 0 records successful detachment only, not job success.

**Cleanup.** **Not verified.** No sealed-host cleanup result or `operator_cleanup_observation.json` was recovered; residual container/scratch state on the stopped disk is unverified. The read-only cleanup observer had been launched once but did not provide a receipt before loss. There was no post-loss remote mutation or restart. The owned detached local watcher was terminated only after STOPPED confirmation, to end its SSH-only monitoring of an unreachable guest; no remote job cancellation was attempted.

```json
{
  "STOPPED_confirmed_utc": "2026-11-18T08:18:38Z",
  "vmctl_rc": 0,
  "vmctl_status": "state STOPPED  started-today 0.99 h (cap 24 h)",
  "HOLD_START_restored_byte_identical": true,
  "WANT_BOX_absent": true,
  "fuse_disarmed_utc": "2026-11-18T08:18:38Z",
  "fuse_stop_rc": 0,
  "fuse_active_rc": 4,
  "fuse_state": "inactive",
  "fuse_fired": false,
  "cleanup_verified": false,
  "cleanup_reason": "Guest poweroff before host completion; no done or cleanup receipt fetched"
}
```

```json
{
  "checked_utc": "2026-11-18T08:18:38Z",
  "reason": "VM already confirmed STOPPED; no restart or remote job cancellation",
  "watcher_pid": 380529,
  "identity_verified": true,
  "TERM_sent_utc": "2026-11-18T08:18:38Z",
  "final_proc_state": "absent"
}
```

**STOPPED and operation evidence (safe fields only).**

```json
{
  "observed_utc": "2026-11-18T08:19:09Z",
  "metadata": {
    "id": "computeinstance-e00vwce8ptjwj23dad",
    "created_at": "2026-10-27T23:23:36.537360Z"
  },
  "state": "STOPPED",
  "stopped": true,
  "recovery_policy": "FAIL",
  "reservation_policy": {
    "policy": "FORBID"
  }
}
```

```json
[
  {
    "id": "computeoperation-e00tnbbhkj4dgedsw8",
    "description": "Stop Instance",
    "created_at": "2026-11-18T08:17:56.069467Z",
    "finished_at": "2026-11-18T08:18:04.208156Z",
    "status": {},
    "resource_id": "computeinstance-e00vwce8ptjwj23dad"
  },
  {
    "id": "computeoperation-e00tb9pd61x6zm0f73",
    "description": "Start Instance",
    "created_at": "2026-11-18T07:59:10.675595Z",
    "finished_at": "2026-11-18T07:59:36.444755Z",
    "status": {},
    "resource_id": "computeinstance-e00vwce8ptjwj23dad"
  }
]
```

Local state history:

```text
2026-11-18T01:41:14+00:00 orchestrator: HOLD_START removed for batch m0eb2_20261118_batch ONLY (spec serving/m0e_v2i_20261118/B/box/request.spec)
2026-11-18T01:42:09+00:00 START by orchestrator (was STOPPED)
2026-11-18T02:22:13+00:00 batch_watch: batch 0881-nw-m0eb2-rank-prefill done (fail=0, logs_ok=1); HOLD_START re-armed, VM stop requested
2026-11-18T02:22:56+00:00 STOP by orchestrator
2026-11-18T07:59:09+00:00 orchestrator: HOLD_START removed for batch m0ec1_20261118_batch ONLY (spec serving/m0e_v2i_20261118/C/box/request.spec)
2026-11-18T07:59:36+00:00 START by orchestrator (was STOPPED)
2026-11-18T08:02:20+00:00 NEXTWIN 0882-nw-m0ec1-rank-prefill m0ec1-rank-prefill
2026-11-18T08:18:09+00:00 STOPPED observed (idle shutdown or preemption)
```

**Unexpected errors, as written.**

```text
kex_exchange_identification: read: Connection reset by peer
Connection reset by 89.169.102.33 port 22
kex_exchange_identification: read: Connection reset by peer
Connection reset by 89.169.102.33 port 22
rsync: connection unexpectedly closed (0 bytes received so far) [Receiver]
rsync error: unexplained error (code 255) at io.c(232) [Receiver=3.4.1]
```

Watcher output before its local termination:

```text
2026-11-18T08:16:42+00:00 job 0882-nw-m0ec1-rank-prefill: box not answering (wait rc=255), try 1
2026-11-18T08:17:42+00:00 job 0882-nw-m0ec1-rank-prefill: box not answering (wait rc=255), try 2
```

Setup emitted the following default 1980 MHz clock warnings. The sealed request has `CLOCK_GROUPS=()` and the batch sets/checks its own 1320 MHz measurement clock. No admission check was overridden, and no final scorer result was recovered.

```text
[clock_gate] CLOCK_GATE FAIL 2026-11-18T08:01:36Z computeinstance-e00vwce8ptjwj23dad target sm=1980 mem=3201 tol=15: idle: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830; loaded: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830
[clock_gate] VERDICT: FAIL
[clock_gate] CLOCK_GATE FAIL 2026-11-18T08:01:47Z computeinstance-e00vwce8ptjwj23dad target sm=1980 mem=3201 tol=15: idle: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830; loaded: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830
[clock_gate] VERDICT: FAIL
[remote_dev 08:01:47] WARN clock gate rc=3: CLOCK_GATE FAIL 2026-11-18T08:01:47Z computeinstance-e00vwce8ptjwj23dad target sm=1980 mem=3201 tol=15: idle: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830; loaded: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 (absolute timings are not judge-comparable)
```

The stock log also emitted `w1_weight_scale_2 must match w3_weight_scale_2. Accuracy may be affected.` A separate read-only process query printed the SSH client's post-quantum key-exchange warning. Neither was interpreted as a scorer verdict. The public range fetch completed rc 0, 11/11 items, 0.914 GB, zero resets.

**Provider-hosted shutdown evidence.** The first serial query used the default text format, returned rc 0 but parsed zero NDJSON records; it did not establish absence of shutdown lines. The explicit JSON-format query below returned rc 0 and parsed 248 records. Only shutdown-related text and timestamps were retained; full VM get/cloud-init and full serial output were never saved. Stopping `okc-idle.timer` during shutdown is not evidence that it caused shutdown.

```json
{
  "queried_utc": "2026-11-18T08:18:08Z",
  "query_rc": 0,
  "records_parsed": 248,
  "record_keys": [
    "timestamp",
    "message",
    "level",
    "labels"
  ],
  "shutdown_lines": [
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:42.04522Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[\u001b[0;32m  OK  \u001b[0m] Stopped \u001b[0;1;39mokc-idle.timer\u001b[0m - OKC idle auto-shutdown check every 5 min.\r\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.094171Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[\u001b[0;32m  OK  \u001b[0m] Reached target \u001b[0;1;39mpoweroff.target\u001b[0m - System Power Off.\r\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.151731Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.275505] systemd-shutdown[1]: Syncing filesystems and block devices.\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.15662Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.280319] systemd-shutdown[1]: Sending SIGTERM to remaining processes...\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.195239Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.318858] systemd-shutdown[1]: Sending SIGKILL to remaining processes...\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.204753Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.328480] systemd-shutdown[1]: Unmounting file systems.\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.486297Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.610111] systemd-shutdown[1]: All filesystems unmounted.\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.486731Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.610610] systemd-shutdown[1]: Deactivating swaps.\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.487171Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.611084] systemd-shutdown[1]: All swaps deactivated.\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.487599Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.611466] systemd-shutdown[1]: Detaching loop devices.\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.48878Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.612584] systemd-shutdown[1]: All loop devices detached.\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.489176Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.613081] systemd-shutdown[1]: Stopping MD devices.\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.489654Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.613568] systemd-shutdown[1]: All MD devices stopped.\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.490054Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.613961] systemd-shutdown[1]: Detaching DM devices.\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.490524Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.614382] systemd-shutdown[1]: All DM devices detached.\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.491269Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.614833] systemd-shutdown[1]: All filesystems, swaps, loop devices, MD devices and DM devices detached.\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.625649Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.749390] systemd-shutdown[1]: Successfully changed into root pivot.\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:55.626092Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1017.749974] systemd-shutdown[1]: Returning to initrd...\r"
        }
      ]
    },
    {
      "timestamps": {
        ".timestamp": "2026-11-18T08:16:57.069081Z"
      },
      "matches": [
        {
          "field": ".message",
          "text": "[ 1019.193108] reboot: Power down\r"
        }
      ]
    }
  ],
  "scope": "Filtered serial shutdown-related text only; full serial not retained"
}
```


## Cause analysis

Appended 2026-11-18T08:26:43Z; no VM start, SSH to the stopped guest, test or retry performed.

- **MEASURED — attribution unavailable.** The provider serial export has 1,822 records from 07:59:52 through 08:16:57 UTC. It contains no recorded power-key press, `systemctl poweroff`, idle “no work … -> poweroff” message or provider reclaim notice. The three `PREEMPT` matches are kernel boot messages; the ACPI power-button line registers the button at boot, and S5 is the final power-down transition. `okc-idle.timer` starting/stopping is not an initiating idle message. The guest reaches poweroff.target at 08:16:55 and powers down at 08:16:57. The only Stop Instance operation begins **08:17:56**, afterwards, and ends 08:18:04; operation/get/tracker exposes no caller or reason and no separate preemption operation. The installed CLI exposes serial and operations, but no instance-events command. Serial is not a full journal or caller audit. **CLAIMED — conclusion: initiator remains unknown; neither spot preemption, ACPI-triggered shutdown nor another guest unit is established.** Evidence: [h200/results/m0ec1_ops_20261118T075841Z/cause_full_boot_serial_selection.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec1_ops_20261118T075841Z/cause_full_boot_serial_selection.json), [h200/results/m0ec1_ops_20261118T075841Z/cause_serial_power_events.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec1_ops_20261118T075841Z/cause_serial_power_events.json), [h200/results/m0ec1_ops_20261118T075841Z/cause_operation_window.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec1_ops_20261118T075841Z/cause_operation_window.json).

- **MEASURED — idle policy in retained copies.** All 12 retained `vm_idle_check.sh` copies, including the newest captured copy, are byte-identical: IDLE_MIN=20, GRACE_MIN=15, FLAG_MAX_MIN=90. The check exits without shutdown for a flag fresher than 90 minutes, any queued/running job, any NVIDIA compute PID, or a `who`/TTY login. Otherwise job-file mtimes or boot time define last activity; both grace and idle thresholds must expire. It does **not** test run.lock or arbitrary host processes. [h200/results/m0e_ops_20261116T090449Z/vm_idle_check.sh:2](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261116T090449Z/vm_idle_check.sh:2). The 45/60-minute prose in [h200/H100_DEV.md:12](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/H100_DEV.md:12) disagrees with those captured bytes. **CLAIMED — conditional deduction:** unchanged captured code cannot fire before 20 minutes of uptime, whereas the serial final power-down is at kernel uptime 1019.193 s (~17 min). That argues against this exact idle script; its currently installed bytes and guest journal were not captured during C, so it does not identify the actual initiator.

- **MEASURED — detachment and protection.** Both B and C operator scripts use `setsid nohup` with stdin redirected from /dev/null; B was not foreground. Neither operator creates or refreshes NO_IDLE_SHUTDOWN; its actual guest presence/mtime was not recorded. C's seal-matching ready/started gate and queue job 0882 were observed. **CLAIMED — source-backed expectation:** the queue guard stays running while waiting for done, and remote_dev holds its exclusive run.lock for that worker child ([h200/remote_dev.sh:520](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/remote_dev.sh:520), [serving/m0e_v2i_20261118/C/box/queue_guard.sh:20](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_v2i_20261118/C/box/queue_guard.sh:20)). A running queue state should protect against the retained idle check regardless of host-entry detachment; the live lock/state was not independently read at shutdown. Foreground non-TTY SSH alone does not satisfy `who` and is not an evidenced fix. Launch evidence: [h200/results/m0ec1_ops_20261118T075841Z/release_once.py:62](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec1_ops_20261118T075841Z/release_once.py:62) and [h200/results/m0eb2_ops_20261118T013937Z/release_once.py:62](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0eb2_ops_20261118T013937Z/release_once.py:62).

- **MEASURED — progress.** Five timing JSONs each contain six cells: **30 completed arm-cells**, comprising one complete three-arm block (block 0) and two arms of block 1. Block 0's last JSON is at +14.87 min; the latest recovered JSON, `b1-C.json`, is at **+16.56 min** (08:15:44 UTC, preserved file mtime). Block-1 arm A had started but has no recovered timing JSON. The host body began at +3.16 min; serial power-down was +17.78 min after the start request. No soak, profile, final verdict or cleanup completion was recovered. [h200/results/m0ec1_ops_20261118T075841Z/cause_measurement_progress.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec1_ops_20261118T075841Z/cause_measurement_progress.json).

- **CLAIMED — operator mitigation, not a proved root-cause fix.** After boot but **before host_entry**, inspect the installed idle check, set and read back a fresh regular `/home/okc/okc_dev/NO_IDLE_SHUTDOWN`, and maintain it only until a fixed absolute deadline, with the independent stop fuse still armed; remove it on normal cleanup and confirm queue state/run-lock ownership. A flag cannot be set on this stopped guest before release. This protects against the documented idle policy, not provider reclamation or an unknown unit; foreground execution is not a substitute. Nothing in this mitigation was executed and no sealed byte was changed.

- **CLAIMED — retry feasibility.** Release+3300 s is **55 min**, within the measured conservative remainder of **56.70 GPU-min**, leaving ~1.70 min. A fuse at release+3000 s with a 180 s service bound fits within 53 min. The sealed launcher accepts a shorter deadline and reserves 300 s; at C's observed startup duration it would allow ~46.84 min for the body, versus **31.58 min MEASURED** for B's completed host body (entry request through worker end). Runtime/budget are therefore plausible, not guaranteed. **As-is replay is not viable:** sealed output/gate names are fixed and already exist; the freshness checks will refuse them. A retry needs new reviewed fresh result paths and a new GO, while preserving this evidence. The unexplained shutdown risk remains.
