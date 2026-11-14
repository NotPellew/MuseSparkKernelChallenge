# Provider-side shutdown investigation

Cause: **NOT ESTABLISHED**. Hosted serial logs establish an orderly guest poweroff; they do not identify the trigger. No VM/SSH/container/session start or remote mutation was performed.

Instance `computeinstance-e00vwce8ptjwj23dad`; API receipt `2026-11-14T19:48:24Z`: `status.state=STOPPED`, `spec.stopped=true`, `preemptible.on_preemption=STOP`, `recovery_policy=FAIL`, `reservation_policy.policy=FORBID`. Returned status contains only state and network_interfaces: no reason/preemption-event/last-transition fields.

| Operation id | description | created_at UTC | finished_at UTC |
|---|---|---|---|
| computeoperation-e00wpvryv5vkqhnga5 | Start Instance | 2026-11-14T19:22:07.271364Z | 2026-11-14T19:22:43.049162Z |
| computeoperation-e00vk472748n0krda2 | Stop Instance | 2026-11-14T19:34:42.069690Z | 2026-11-14T19:34:55.282810Z |
| computeoperation-e00e1f46m3sh7qkhsq | Stop Instance | 2026-11-14T19:35:15.149402Z | 2026-11-14T19:35:23.120982Z |

The first Stop Instance operation predates the session cleanup stop; operation objects provide no actor or reason. `status={}` and progress_tracker only describes Stopping instance. Completion times are not separately reported guest status-transition timestamps.

Provider-hosted serial log excerpts (ANSI formatting removed):

- `2026-11-14T19:33:17.894206Z`: `[  OK  ] Stopped okc-idle.timer - OKC idle auto-shutdown check every 5 min.`
- `2026-11-14T19:33:38.199894Z`: `[  OK  ] Reached target shutdown.target - System Shutdown.`
- `2026-11-14T19:33:38.201997Z`: `[  OK  ] Reached target poweroff.target - System Power Off.`
- `2026-11-14T19:33:38.237305Z`: `[  634.074887] systemd-shutdown[1]: Syncing filesystems and block devices.`
- `2026-11-14T19:33:38.249147Z`: `[  634.086728] systemd-shutdown[1]: Sending SIGTERM to remaining processes...`
- `2026-11-14T19:33:48.255339Z`: `[  644.092526] systemd-shutdown[1]: Waiting for process: 11796 (sh), 11068 (ccache), 10263 (sleep), 11044 (python3), 11797 (cicc), 11064 (ninja)`

The okc-idle.timer stopped line is part of shutdown and does not prove it initiated poweroff. Shutdown SIGTERM messages are from PID 1 and do not establish a provider preemption notice. Neither spot preemption, guest idle shutdown nor an external Stop API caller is established.

Audit event history was queried read-only for this resource and interval. It returned:

```text
Error: rpc error: code = PermissionDenied desc = Permission denied
request = e77d3a77-a022-478f-80fb-7ba20be4bc2d
caused by service error:
  Permission denied PermissionDenied: service audit-trails-cpl, resource ID: tenant-e00jxy01ws43wevdvc

This issue may be linked to API request calls. The following information may be helpful while debugging the issue:
  Trace ID: 7f1a157bb34e86dded1ea881a799d29e
```

No alternate credential, permission change or access workaround was attempted. Safe provider fields are in cloud_instance_safe.json, cloud_operations.json, cloud_serial_shutdown.json and cloud_audit_access.json. No credentials or cloud-init content are retained.

Billing for this VM: published Compute pricing charges GPU/vCPU/RAM only while running; API state STOPPED and reservation policy FORBID. One 500-GiB NETWORK_SSD boot disk is retained and chargeable; no additional attached disks/filesystems/local disks returned. Static public IP remains assigned; Nebius lists public IP address pricing as Free. This is resource-state plus published-pricing verification, not an account-wide invoice audit.

Sources: https://docs.nebius.com/compute/resources/pricing and https://nebius.com/prices .

STALE_STATE_AUDIT.md gives known old paths and source-level handling. Actual old objects on the stopped disk remain unverified; no old cleanup receipt was fetched.
