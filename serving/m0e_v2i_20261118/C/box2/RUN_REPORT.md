# v2i-C retry (box2): interrupted H200 batch

Written 2026-11-18T09:06:49Z. **VM lost before a measurement verdict was recovered; cause unknown. VM confirmed STOPPED.** One authorized release, one VM start attempt and one detached invocation of the exact sealed host-entry command. No retry, independent probe/scorer launch, operator git command or okc command.

**Gates and identity.** SEAL `61a55cdb9114f27d45552afe243db4d4`. Candidate C patch `de5ccfdec6a0973de8ca3d1446e112b6`; frozen B patch `8f97133774f5acf97cd6e2a034392291`. Raw A/C are frozen B controls, raw B is candidate C. Harness diff review was CLEAR TO START. Both required checks exited 0; the packet check printed `SLICES 11 914373632`. All 33 manifest entries and permissions verified before release; every sealed input still matches after the loss. The three result paths were absent, and the exact proposed HOLD queue line was inserted once. Project inventory showed only the stopped H200 VM. The hourly wait was honored: previous request 07:59:10.476091 UTC; this request `2026-11-18T08:59:28.870276+00:00`. This is the third batch under the 120 GPU-minute GO; prior conservative usage is the instructed 63.30 GPU-minutes.

**UTC times and GPU-minutes.** Release epoch: `1794992366` (08:59:26 UTC). Local start request `2026-11-18T08:59:28.870276+00:00`; provider start created `2026-11-18T08:59:29.051726Z` and completed `2026-11-18T08:59:52.764349Z`. Post-boot flag readback 09:02:32 UTC; host-entry requested `2026-11-18T09:02:32Z`. First watcher SSH failure 09:02:52 UTC. The last successful snapshot/fetch is 09:02:40 UTC, before the failure. Serial reaches poweroff.target at 09:03:05.845036 UTC and powers down at `2026-11-18T09:03:07.341608Z`. Provider Stop Instance begins `2026-11-18T09:04:00.727585Z` and finishes `2026-11-18T09:04:10.771419Z`. Persisted independent STOPPED confirmation: `2026-11-18T09:05:03Z`; another read at `2026-11-18T09:05:30Z` confirms STOPPED. The provider stop follows serial shutdown; our fuse did not fire and the watcher had not requested a stop. These receipts do not identify the shutdown initiator.

Start-request to provider stop completion: **4.698352 GPU-min elapsed upper bound**. Conservative start-request to persisted STOPPED confirmation: **5.568829 GPU-min**. These are elapsed bounds, not provider billing measurements. Aggregate conservative usage is **68.868829/120 GPU-min**, leaving **51.131171 GPU-min**. The batch cap was 55 GPU-min.

**Fresh strict price gate.** Re-read immediately before release, with the inventory, hourly and seal checks repeated:

```json
{
  "observed_utc": "2026-11-18T08:59:26Z",
  "region": "eu-north1",
  "price": {
    "value": "2.18",
    "currency": "usd",
    "unit_title": "GPU hour"
  },
  "pass": true
}
```

**Independent stop fuse and window.** Before release, timer `m0ec2-stop-20261118t083728z.timer` was armed and read back active for **09:49:26 UTC**, release+3000 s. Deadline **09:54:26 UTC**, release+3300 s. The stop/status service has RuntimeMaxSec=180 and KillMode=control-group. Its flag-removal SSH is bounded to 10 s and its two stop/status attempts total at most 160 s including kill-after margins, within that service bound. The timer was disarmed only after STOPPED confirmation; it did not fire. Recovered sealed launcher window:

```text
release=1794992366 deadline=1794995666 fuse=1794995366 body_start=1794992553 body_timeout=2520
```

**One-touch idle flag (live readback, MEASURED).** After the VM came up and before host entry, the installed `/usr/local/sbin/okc-idle-check` was read and hashed; it matches the retained bytes and explicitly has FLAG_MAX_MIN=90. Its queue guard was running with the seal-matching ready gate, and run.lock was busy. NO_IDLE_SHUTDOWN was absent before this attempt; one fresh regular flag was touched and read back. No refresher was started. The complete safe receipt is:

```json
{
  "checked_utc": "2026-11-18T09:02:31Z",
  "touch_readback_utc": "2026-11-18T09:02:32Z",
  "path": "/home/okc/okc_dev/NO_IDLE_SHUTDOWN",
  "touch_count": 1,
  "refresher": false,
  "regular": true,
  "dev": 64769,
  "ino": 1050444,
  "mtime_ns": 1794992552069865694,
  "previous_flag_metadata": null,
  "live_idle_script_sha256": "b74f97d0bdd973a01cf71bc63c1c1af12e9c994130c00f73b702b0df8e8470ed",
  "IDLE_MIN": 20,
  "GRACE_MIN": 15,
  "FLAG_MAX_MIN": 90,
  "flag_self_expiry_utc": "2026-11-18T10:32:32.069866+00:00",
  "operator_release_epoch": 1794992366,
  "operator_deadline_epoch": 1794995666,
  "VM_epoch_at_readback": 1794992552.0717115,
  "guard_job": "0883-nw-m0ec2-rank-prefill",
  "guard_state": "running",
  "gate_ready_seal": "61a55cdb9114f27d45552afe243db4d4",
  "run_lock_busy": true
}
```

**Flag removal: NOT CONFIRMED. The next start must remove `/home/okc/okc_dev/NO_IDLE_SHUTDOWN`.** It may remain on the stopped persistent disk. Its measured self-expiry is `2026-11-18T10:32:32.069866+00:00` if neither removed nor modified. The observer was arranged to remove only this attempt's inode/mtime-matching flag after completion, but no completion/removal receipt was recovered. No SSH or file mutation was attempted after STOPPED. The expiry does not substitute for the required next-start removal.

**Recovered results and decision.json.** Local partial directory `h200/results/m0ec2_20261118_measure/`; operator receipts `h200/results/m0ec2_ops_20261118T083728Z/`; queue job `0883-nw-m0ec2-rank-prefill`. Exactly four recovered files: `clock.json, host.log, supported.csv, window.txt`. No completed stock/warm/timing cell, soak, profile or verdict was recovered. The host log's `All done.` is nvidia-smi's clock-setting output, not a job-completion record.

**decision.json verbatim: unavailable.** No decision file was recovered, so no verdict is invented, rescored or reproduced. No replacement decision file was created. Job exit code: **not recovered**. Last observed gate ready/started match the seal and done is null. Host-entry transport rc 0 proves detachment only.

**Cleanup: NOT VERIFIED.** No sealed-host cleanup completion or operator cleanup/flag-removal receipt was recovered. Current stopped-disk container/scratch/flag state remains unverified. HOLD_START is restored byte-identical; WANT_BOX is absent. After STOPPED, only the owned local watcher process group was terminated, ending its SSH monitoring without any remote job cancellation.

```json
{
  "STOPPED_confirmed_utc": "2026-11-18T09:05:03Z",
  "vmctl_rc": 0,
  "vmctl_status": "state STOPPED  started-today 1.07 h (cap 24 h)",
  "HOLD_START_restored_byte_identical": true,
  "WANT_BOX_absent": true,
  "fuse_disarmed_utc": "2026-11-18T09:05:03Z",
  "fuse_stop_rc": 0,
  "fuse_active_rc": 4,
  "fuse_state": "inactive",
  "fuse_fired": false,
  "cleanup_verified": false,
  "NO_IDLE_SHUTDOWN_removal_confirmed": false,
  "next_start_must_remove_NO_IDLE_SHUTDOWN": true,
  "flag_self_expiry_utc": "2026-11-18T10:32:32.069866+00:00",
  "reason": "VM lost before job completion; no cleanup/flag-removal receipt recovered; no restart or SSH attempt after STOPPED"
}
```

```json
{
  "checked_utc": "2026-11-18T09:05:03Z",
  "reason": "Terminate only owned local SSH watcher after confirmed STOPPED",
  "watcher_pid": 439030,
  "identity_verified": true,
  "TERM_sent_utc": "2026-11-18T09:05:03Z",
  "final_proc_state": "absent"
}
```

**STOPPED and operation evidence (whitelisted fields only).**

```json
{
  "observed_utc": "2026-11-18T09:05:30Z",
  "id": "computeinstance-e00vwce8ptjwj23dad",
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
    "id": "computeoperation-e00jjvqkc5yk2azk9h",
    "description": "Stop Instance",
    "created_at": "2026-11-18T09:04:00.727585Z",
    "finished_at": "2026-11-18T09:04:10.771419Z",
    "status": {},
    "resource_id": "computeinstance-e00vwce8ptjwj23dad"
  },
  {
    "id": "computeoperation-e00f0s2ejectr0j89t",
    "description": "Start Instance",
    "created_at": "2026-11-18T08:59:29.051726Z",
    "finished_at": "2026-11-18T08:59:52.764349Z",
    "status": {},
    "resource_id": "computeinstance-e00vwce8ptjwj23dad"
  }
]
```

**Unexpected errors, as written.**

```text
ssh: connect to host 89.169.102.33 port 22: Connection timed out
ssh: connect to host 89.169.102.33 port 22: Connection timed out
rsync: connection unexpectedly closed (0 bytes received so far) [Receiver]
rsync error: unexplained error (code 255) at io.c(232) [Receiver=3.4.1]
```

Watcher output:

```text
2026-11-18T09:02:52+00:00 job 0883-nw-m0ec2-rank-prefill: box not answering (wait rc=255), try 1
2026-11-18T09:03:52+00:00 job 0883-nw-m0ec2-rank-prefill: box not answering (wait rc=255), try 2
2026-11-18T09:04:52+00:00 job 0883-nw-m0ec2-rank-prefill: box not answering (wait rc=255), try 3
```

**Selected provider-hosted shutdown lines.** Full filtered receipt: `h200/results/m0ec2_ops_20261118T083728Z/loss_serial_initial.json`, rc 0, 1,825 serial records parsed. Its PREEMPT matches are Linux kernel boot text, not a provider preemption verdict. No initiating power-key press or idle no-work message was selected. The documented idle check was verified live, with a fresh flag and a 15-minute boot grace; the kernel's final power-down uptime is only 174.440341 s. This does not identify what initiated the shutdown. No full serial dump, VM get response/cloud-init or credentials was retained.

```json
[
  {
    "timestamp": "2026-11-18T09:03:05.845036Z",
    "message": "[\u001b[0;32m  OK  \u001b[0m] Reached target \u001b[0;1;39mpoweroff.target\u001b[0m - System Power Off.\r\r"
  },
  {
    "timestamp": "2026-11-18T09:03:05.889701Z",
    "message": "[  172.988096] systemd-shutdown[1]: Sending SIGTERM to remaining processes...\r"
  },
  {
    "timestamp": "2026-11-18T09:03:06.288447Z",
    "message": "[  173.386950] shutdown[1]: Sending SIGTERM to remaining processes...\r"
  },
  {
    "timestamp": "2026-11-18T09:03:07.341608Z",
    "message": "[  174.440341] reboot: Power down\r"
  }
]
```

**Setup clock warning, as written.** The default remote_dev 1980 MHz check again reads 1830 MHz. The sealed request has `CLOCK_GROUPS=()`; the batch uses its own 1320 MHz path and clock checks. No final scorer result was recovered and no result override was applied.

```text
[clock_gate] CLOCK_GATE FAIL 2026-11-18T09:01:50Z computeinstance-e00vwce8ptjwj23dad target sm=1980 mem=3201 tol=15: idle: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830; loaded: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830
[clock_gate] VERDICT: FAIL
[clock_gate] CLOCK_GATE FAIL 2026-11-18T09:02:01Z computeinstance-e00vwce8ptjwj23dad target sm=1980 mem=3201 tol=15: idle: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830; loaded: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830
[clock_gate] VERDICT: FAIL
[remote_dev 09:02:01] WARN clock gate rc=3: CLOCK_GATE FAIL 2026-11-18T09:02:01Z computeinstance-e00vwce8ptjwj23dad target sm=1980 mem=3201 tol=15: idle: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830; loaded: 5 reads, sm 1830-1830 MHz, off: gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 gpu0:sm=1830 (absolute timings are not judge-comparable)
```
