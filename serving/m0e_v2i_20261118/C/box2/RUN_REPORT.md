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


## Root cause

Investigation timestamp: 2026-11-18T09:20:54Z. **MEASURED:** VM remains STOPPED; no start, SSH connection to the stopped VM, code execution on it, git command, okc command or credential change occurred. This investigation read source/receipts, local process and systemd/journal state, and provider APIs. It appended this section and safe audit receipts only.

**CLAIMED — conclusion:** the initiating actor is **not established**. The known idle, local watchdog/capdrain, release-failure, batch-watcher and retained fuse paths are contradicted or unsupported by the measured timing/state below. Investigation priority is (1) an unrecorded provider/platform or guest-agent power request, then (2) an unrecorded guest unit or external SSH caller. This is a ranking for follow-up, not proof of preemption or attribution. **No next VM start is safe under the requested cause-first rule.**

### Shutdown-capable paths and live controls

**MEASURED — source inventory:** the targeted source scan found 338 matching lines in 212 files: 8 production control files, 41 sealed packet session/fuse generators, 106 retained session/fuse sources, 12 captured idle scripts and 45 test/seal references. The full repo scan added only an emulator comment containing “init 0”, not a shutdown command. A broader shutdown/reboot scan also retained path/line references, including harmless executor/P4 shutdown and idle-guard prose. Mirrors, caches and staged source snapshots were excluded from the full-repo scan; retained operator copies were inspected separately. Exact paths and source lines are indexed in [h200/results/m0ec2_ops_20261118T083728Z/root_cause_shutdown_source_paths.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_shutdown_source_paths.json), [h200/results/m0ec2_ops_20261118T083728Z/root_cause_shutdown_source_inventory.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_shutdown_source_inventory.json), [h200/results/m0ec2_ops_20261118T083728Z/root_cause_full_repo_shutdown_inventory.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_full_repo_shutdown_inventory.json) and [h200/results/m0ec2_ops_20261118T083728Z/root_cause_broad_shutdown_lexical_paths.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_broad_shutdown_lexical_paths.json). These are lexical/source inventories, not claims that a matching file executed.

| Path/family | MEASURED capability and evidence |
|---|---|
| [h200/h100_cloud_init.yaml:20](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/h100_cloud_init.yaml:20) and all indexed `vm_idle_check.sh` copies | Provision `/usr/local/sbin/okc-idle-check` and `okc-idle.service/.timer`; the script calls `/sbin/shutdown -h now`. This is the identified guest-native poweroff path in our provisioning. |
| [h200/vmctl.sh:70](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/vmctl.sh:70) | `compute instance stop` through Nebius; does not SSH poweroff. State polling merely logs “STOPPED observed”. |
| [h200/devbox_watchdog.sh:13](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/devbox_watchdog.sh:13) | Can stop through the API after its idle/lock/job gates. Its timer is disabled/inactive, its service has no start recorded, and no watchdog journal or STOP line appears in either failure window. |
| [h200/devbox_capdrain.sh:8](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/devbox_capdrain.sh:8) | Active two-minute timer; can API-stop only at the daily cap and after queue/lock drain. The recorded used hours were ~0.68–1.07 against cap 24; its observed runs were ~0.2–1 s, rc 0, without cap/STOP logs. |
| [h200/batch_watch.sh:84](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/batch_watch.sh:84) and `:114` | Fetches after job completion, arms HOLD_START and API-stops. B reached this path normally at 02:22:13 UTC. C1/C2 only logged SSH failures; their local watchers were terminated after STOPPED confirmation. |
| [h200/release_batch.sh:88](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/release_batch.sh:88), [h200/release_long_2026-10-29.sh](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/release_long_2026-10-29.sh), [h200/release_locked.sh](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/release_locked.sh) | Failure/closure paths can API-stop. All three relevant release commands and host-entry transports returned 0, and none emitted `operator_error.txt`; no recorded release-failure stop precedes either guest shutdown. |
| Sealed `box/operator/session.py` files and retained `session.py`, `session.sh`, `emergency_stop.sh`, `external_stop.sh`, local-fuse wrappers in the exact index | Can arm a local stop fuse or call vmctl stop on cleanup. None is evidence of a persistent guest unit. Sixteen sampled earlier fuse timer/service identities (including the used v27/v28 ops) are now inactive/not-found; no old fuse service firing is recorded in the failure-window journals, and no old `m0e_ops_*` fuse/emergency log was modified today. v29/v30 packet source/prep is not evidence of an armed timer. |

**MEASURED — related tooling that does not itself issue a guest poweroff:** [h200/remote_dev.sh](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/remote_dev.sh) installs/starts its detached worker and stops/restarts DCGM agents, not a VM poweroff unit; [h200/devbox_ensure.sh](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/devbox_ensure.sh) starts/adopts the VM; [h200/bare_env.sh](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/bare_env.sh) builds a Python environment; [h200/devbox_keeper.sh](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/devbox_keeper.sh) starts or re-arms HOLD and never directly powers off; [h200/weekend_keepalive.sh](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/weekend_keepalive.sh) refreshes the idle flag or lapses its GO and enables the watchdog, but does not itself stop the VM. Keeper/watchdog/keepalive timers are inactive, WEEKEND_GO and WANT_BOX are absent. The only active H200-related user timer found is capdrain. Ordinary PC system timers showed no H200 stop control. No relevant local control process remains; extensionless local-bin scan found no H200 wrapper, there is no user crontab, and evaluated SSH options have no LocalCommand, RemoteCommand or ProxyCommand. Evidence: [h200/results/m0ec2_ops_20261118T083728Z/root_cause_current_user_timers.txt](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_current_user_timers.txt), [h200/results/m0ec2_ops_20261118T083728Z/root_cause_local_unit_properties.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_local_unit_properties.json), [h200/results/m0ec2_ops_20261118T083728Z/root_cause_unit_definition_inventory.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_unit_definition_inventory.json), [h200/results/m0ec2_ops_20261118T083728Z/root_cause_control_processes_extended.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_control_processes_extended.json), [h200/results/m0ec2_ops_20261118T083728Z/root_cause_ssh_options_safe.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_ssh_options_safe.json), [h200/results/m0ec2_ops_20261118T083728Z/root_cause_crontab_summary.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_crontab_summary.json).

**MEASURED — provisioning limitation:** current provider user-data metadata contains only the idle script/service/timer and systemctl daemon-reload/enable commands, with no cloud-init `power_state`. Its original idle script says 45-minute idle/60-minute grace; this is not the current on-disk version captured during C2 (20/15/90). Metadata therefore cannot stand in for a complete live guest unit/journal inventory. See [h200/results/m0ec2_ops_20261118T083728Z/root_cause_provisioned_unit_details.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_provisioned_unit_details.json). No other installed guest unit definition, sudo/auth log or shutdown D-Bus caller record was retained from the stopped disk.

### Comparison with successful B

**MEASURED — all times UTC, taken from retained receipts:**

| Observation | B, successful | C1, interrupted | C2, interrupted |
|---|---|---|---|
| Start request | 01:41:14.735197 | 07:59:10.476091 | 08:59:28.870276 |
| Host entry | 01:50:02 | 08:02:20 | 09:02:32 |
| Invocation | setsid/nohup, no TTY | same | same |
| Operator idle flag | not touched/refreshed; actual flag state not sampled | same | absent before one touch at 09:02:32.069866; no refresher |
| Queue/lock evidence | queued guard and final rc 0 | ready/started gate and active measurements | live guard `running`, seal-matching gate and busy run.lock at flag check |
| Own fuse due / disarmed | 03:06:13 / 02:25:06 | 08:59:08 / 08:18:38 | 09:49:26 / 09:05:03 |
| Gated spot quote | $1.88/GPU-h | $2.18/GPU-h | $2.18/GPU-h |

The sources and event logs show the same HOLD/WANT flow in every release: touch WANT_BOX, remove HOLD_START before starting, remove WANT_BOX after bring-up, then restore HOLD after stop. HOLD removal is logged at 01:41:14, 07:59:09 and 08:59:28 respectively. Final HOLD is byte-identical to the original and WANT_BOX absent in all three receipts. **CLAIMED:** no evidenced boot-time HOLD/WANT or foreground/detachment difference explains C. These local flags gate starts; they are not guest poweroff commands. Actual per-instant boot filesystem flag sampling was not retained.

**MEASURED — C2 flag path/clock:** the live checked path is exactly `/home/okc/okc_dev/NO_IDLE_SHUTDOWN`; previous flag metadata is null, fresh regular file readback succeeded, and the live idle script hash is `b74f97d0bdd973a01cf71bc63c1c1af12e9c994130c00f73b702b0df8e8470ed`. Guest readback epoch minus flag mtime is approximately 0.001846 s. Live FLAG_MAX_MIN is 90 and GRACE_MIN is 15; power-down kernel uptime is 174.440341 s. **CLAIMED:** the captured standard idle check is inconsistent with triggering C2 at under three minutes, both because of the grace and the fresh flag. It cannot be rescued as an explanation merely by changing foreground/nohup. This does not exclude an uncaptured different unit or subsequent guest modification. Flag evidence: [h200/results/m0ec2_ops_20261118T083728Z/flag_receipt.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/flag_receipt.json).

**MEASURED — bodies did start:** C1 recovered 30 completed timing arm-cells (one full block plus two arms), so it was not lost before the body. C2's `window.txt` records body_start 09:02:33 and host.log records its 1320 MHz clock set; it was lost before any completed measurement cell was recovered, not before entering host.sh. The same default remote_dev 1980→1830 MHz warning occurred in B, C1 and C2. No new root-cause claim is assigned to that common warning. Comparison receipt: [h200/results/m0ec2_ops_20261118T083728Z/root_cause_run_procedure_comparison.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_run_procedure_comparison.json).

### Local logs and provider control

**MEASURED — B 01:41–02:23:** the only recorded VM stop request is its normal watcher closure after job rc 0 and complete fetch, at 02:22:13; provider Stop Instance was created 02:22:13.630797. There is no recorded earlier failed/late poweroff caller. Its fuse timer was armed but never fired and was disarmed at 02:25:06, long before C1. Capdrain ran but did not request a stop. **MEASURED — C1/C2 windows:** manager/user journals show capdrain checks and the later explicit disarms, no stop-fuse service activation. The C timers were due well after their respective guest losses. No orphan watcher remains. Evidence: [h200/results/m0ec2_ops_20261118T083728Z/root_cause_manager_control_events.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_manager_control_events.json), [h200/results/m0ec2_ops_20261118T083728Z/root_cause_fuse_unit_statuses.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_fuse_unit_statuses.json), [h200/results/m0ec2_ops_20261118T083728Z/root_cause_earlier_fuse_liveness.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_earlier_fuse_liveness.json), [h200/results/m0ec2_ops_20261118T083728Z/root_cause_old_fuse_logs_modified_today.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_old_fuse_logs_modified_today.json), [h200/results/m0ec2_ops_20261118T083728Z/root_cause_vmctl_day.txt](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_vmctl_day.txt). This is absence of recorded activity, not universal process auditing.

**MEASURED — serial absence does not identify who asked systemd to stop.** B is a positive control: our known cloud StopInstance request preceded its serial poweroff.target at 02:22:30.588358 and Power down at 02:22:33.126206, yet the serial export also contains no recorded Power key pressed line. Therefore **CLAIMED:** “no key/ACPI serial event” cannot exclude a provider-triggered request. C1/C2 provider Stop operations were created after the serial power-down (08:17:56 vs 08:16:57, and 09:04:00 vs 09:03:07), which is different ordering but still does not expose the actor or preemption reason. The retrieved serial windows show no initiating idle no-work line, Xid/OOM/panic/critical-thermal message or power-key press. Provider policy is `follows_spot_price`, on_preemption STOP, recovery FAIL; no maximum-price field is configured, so an assumed old $2 cap is unsupported. Evidence: [h200/results/m0ec2_ops_20261118T083728Z/root_cause_known_API_stop_control.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_known_API_stop_control.json), [h200/results/m0ec2_ops_20261118T083728Z/root_cause_serial_fault_comparison.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_serial_fault_comparison.json), [h200/results/m0ec2_ops_20261118T083728Z/root_cause_vm_policies.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/root_cause_vm_policies.json).

**MEASURED — remaining evidence gap:** local Nebius debug logs rotate; all eight files found during the first window inventory were later absent. They cannot serve as a complete historical caller audit. Provider operation records expose no caller/reason; retained console output is not the guest journal/sshd/sudo/audit trail. **CLAIMED — fix and safe-next-start decision:** no proved startup/procedure fix follows from these data. Keep HOLD_START armed and do not start again. Obtain the stopped guest's persistent journal/auth/sudo/logind records through an authorized offline read-only path, or provider-side actor/reclaim evidence that identifies the request; then fix the identified caller. Fresh NO_IDLE_SHUTDOWN plus a fuse already failed to prevent this shutdown and is not a root-cause fix. No sealed code, unit state, credential, queue or flag was changed during this analysis.
