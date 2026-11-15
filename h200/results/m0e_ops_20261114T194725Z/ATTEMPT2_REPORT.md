# v27 second-start outcome

`OPERATOR_EXCEPTION VM_STOPPED_DURING_ssh_ready`

The VM was lost again before SSH readiness, sync, preflight, remote operator-directory creation or launcher invocation. No third start was attempted. No job exit code, patch_md5.txt, verdicts.json or batch cleanup receipt exists. The local results directory is empty. Session exitcode is 90; the Python process itself completed normally after its finally cleanup.

Start requested: 2026-11-14T20:22:25+00:00; first STOPPED observed: 2026-11-14T20:25:08Z; own cleanup stop requested: 2026-11-14T20:25:08+00:00; final STOPPED confirmed: 2026-11-14T20:25:18+00:00.
GPU-min upper bound: 2.883333, measured start-request to final STOPPED confirmation. To first observed STOPPED: 2.716667. These are operator elapsed-time bounds, not a provider billing ledger.
Start attempts under this GO: 1. Provider Start Instance operations today: 2.

| Provider operation | created_at UTC | finished_at UTC |
|---|---|---|
| Start Instance (`computeoperation-e00y1eh32wapybj1ka`) | 2026-11-14T20:22:25.945926Z | 2026-11-14T20:22:51.448729Z |
| Stop Instance (`computeoperation-e00v5we2pz3pdpbnfj`) | 2026-11-14T20:24:47.094058Z | 2026-11-14T20:24:57.626850Z |
| Stop Instance (`computeoperation-e00vg35dp0vrgwvmrx`) | 2026-11-14T20:25:08.924131Z | 2026-11-14T20:25:16.743382Z |

The earlier Stop Instance operation was not requested by this session. Actor/reason are not returned. Provider-hosted serial shutdown excerpts:

- `2026-11-14T20:23:31.921542Z`: `[  OK  ] Reached target poweroff.target - System Power Off.`
- `2026-11-14T20:23:31.978737Z`: `[   19.259156] systemd-shutdown[1]: Sending SIGTERM to remaining processes...`
- `2026-11-14T20:23:32.188943Z`: `[   19.469284] shutdown[1]: Sending SIGTERM to remaining processes...`
- `2026-11-14T20:23:32.275378Z`: `[   19.555933] shutdown[1]: Powering off.`
- `2026-11-14T20:23:32.639745Z`: `[   19.920299] reboot: Power down`

Cause: NOT ESTABLISHED. The returned VM status exposes no reason/preemption-event fields. An orderly guest poweroff is recorded; its initiator is not. The previous audit query was PermissionDenied; no credentials or permissions were changed.

Errors as retained:

```text
OPERATOR_EXCEPTION VM_STOPPED_DURING_ssh_ready
ssh: connect to host 89.169.102.33 port 22: Connection timed out
ssh: connect to host 89.169.102.33 port 22: Connection refused
```

Safety state: HOLD_START restored and byte-identical to hold_original; session final state STOPPED; fuse disarmed (current state inactive); keeper/watchdog final receipts inactive/disabled. No new idle guard was created because launch was never reached. The previous VM disk residue and old idle flag remain unverified offline. The session CLEANUP_COMPLETE marker confirms its local/VM stop sequence; it is not a batch cleanup_receipt.json.

Results: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261114T194725Z` (empty). Evidence: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261114T194725Z`; attempt2_cloud_state.json, attempt2_cloud_operations.json, attempt2_serial_shutdown.json, attempt2_errors.json and attempt2_summary.json. First ops and partial results were not modified. No Git or okc command, local test suite, scorer or CPU-heavy job ran. No third start.
