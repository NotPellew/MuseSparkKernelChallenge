# Final box6c run report

**Provider Start failed: `NotEnoughResources`. Exactly one Start attempt; no guest measurement ran. The instance was confirmed STOPPED and all four resources are confirmed deleted.**

Packet: `serving/m0e_v2i_20261118/E/box6c/`; seal `3fac01212ee6daa034d1b1152aa673ef`. Persistent operator runner: **screen**, session `m0ee6c` (now ended), with retained [operator.screen.log](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6b_20261118_measure/operator.screen.log). T3 explicitly authorized screen instead of tmux, confirmed Yannic's second-device console watch, received the four IDs, and answered Yes before release. No sealed byte, credential or IAM permission was changed. No git or okc command was used.

## UTC times and usage

All timestamps below are MEASURED from the retained receipts or provider operation.

| Event | UTC |
| --- | --- |
| Create Instance operation | 2026-11-18T18:42:09.744781Z – 2026-11-18T18:42:15.966915Z |
| Independent pre-release STOPPED confirmation / IDs published | 2026-11-18T18:42:53Z |
| Sole Start dispatch (local epoch receipt) | 2026-11-18T18:45:07Z |
| Provider Start operation created | 2026-11-18T18:45:07.569052Z |
| Provider Start operation finished with error | 2026-11-18T18:50:29.481415Z |
| Sealed provider-stop.sh invoked / STOPPED confirmed | 2026-11-18T18:50:57Z |
| All four deletions confirmed by sealed cleanup | 2026-11-18T18:51:30Z |
| Final independent closure verification | 2026-11-18T18:56:57+00:00 |

**Actual provider-billed node-minutes and GPU-minutes are not established by these receipts.** No billing export was created. The CALCULATED conservative start-request-to-STOPPED upper bound is **350 seconds = 5.833333 node-minutes = 46.666667 GPU-minutes**, using eight GPUs. It is below the approved 35 node-minute cap. This upper bound is not presented as actual allocated/running/billed GPU usage: the provider never completed the Start, and the observed states were STARTING before its error.

The MEASURED release price was **USD 1.78/GPU-hour** ([release.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6b_20261118_measure/release.json)); the dedicated policy ceiling was USD 2.140/GPU-hour. The CALCULATED compute-cost upper bound at that policy ceiling is USD 1.664444; temporary disk/IP charges are separate and are not measured here. All dedicated resources were deleted.

## Exact provider failure and outputs

MEASURED provider operation `computeoperation-e00mp3w529gewtyvrt` returned status code `8`, service error `NotEnoughResources`, requested preset `8gpu-128vcpu-1600gb`, and `retry_type: NOTHING`. Exact message:

```text
VM schedule timeout, most likely due to insufficient hardware resources, for more information see https://docs.nebius.com/compute/virtual-machines/not-enough-resources
```

See [start_operation_safe.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6b_20261118_measure/start_operation_safe.json). This retains filtered operation metadata and the error status, without a VM response or cloud-init.

**decision.json (verbatim): not emitted.** The guest body was never launched, there is no raw results directory or capture, and no scorer was run. No measurement verdict is invented. Guest job exit code: not applicable. Offline analysis: not run. PC operator exit code: **1** ([operator.exit](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6b_20261118_measure/operator.exit)); the sole manual re-entry into sealed `provider-stop.sh` completed with exit code **0**.

After the failed Start, only the sealed stop/cleanup path was invoked. The sealed operator's already-running bounded address loop continued until its original bootstrap deadline; it printed this exact line 66 times while polling the now-deleted instance:

```text
CONTROL FAILED: provider RPC failed: compute instance get
```

At exit, its cleanup trap also printed the exact following line because the fuse unit had already been correctly removed by the earlier cleanup; its fallback entered the same sealed stop path, found cleanup complete, and issued no new Start:

```text
Failed to start muse6b-6328c5a6d8524f86-stop.service: Unit muse6b-6328c5a6d8524f86-stop.service not found.
```

No second Start, re-provision, deadline extension, repair, alternative preset or rerun was attempted.

## Fuse, STOPPED and deletion evidence

MEASURED: the independent persistent timer rehearsal passed, the user-manager control-profile probe confirmed the new STOPPED identity, and the live fuse read-back preceded the Start claim. The live timer and service were real enabled unit files; the timer was active with Persistent=yes before dispatch. The planned body end was 2026-11-18T19:10:07Z, fuse 2026-11-18T19:15:07Z, hard STOPPED deadline 2026-11-18T19:20:07Z; no deadline changed. Receipts: [fuse.txt](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6b_20261118_measure/fuse.txt), [operator_fuse_readback.txt](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6b_20261118_measure/operator_fuse_readback.txt), [fuse-rehearsal.log](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6b_20261118_measure/fuse-rehearsal.log), [stop-probe.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6b_20261118_measure/stop-probe.json), [start.dispatched](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6b_20261118_measure/start.dispatched).

The sealed cleanup confirmed STOPPED before disarming/removing the persistent units and deleting the instance, both disks and pricing policy. Deletions were confirmed 33 seconds after STOPPED, within the 300-second cleanup budget. Exact [cleanup.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6b_20261118_measure/cleanup.json):

```json
{
  "instance_id": "computeinstance-e00qxd6s8byhd1a4kd",
  "absent": {
    "pricing_policy": "pricingpolicy-e00maa6kez7teovvolnmw",
    "boot_disk": "computedisk-e00x81hgb9x1wrpyx2",
    "data_disk": "computedisk-e00hx4r6ky82vntdpa",
    "instance": "computeinstance-e00qxd6s8byhd1a4kd"
  },
  "stopped_confirmed_epoch": 1795027857,
  "cleanup_deadline_epoch": 1795028157,
  "deleted_confirmed_epoch": 1795027890,
  "fuse_disarmed_before_delete": true,
  "seal": "3fac01212ee6daa034d1b1152aa673ef"
}
```

Independent successful complete provider inventories, repeated after the operator exited, confirm all four owned IDs absent and no `muse6b-*` instance, disk or pricing policy. Local checks confirm no `muse6b-*` unit files, loaded units (including dispose), or wants links. Screen has ended. The old one-GPU VM remains STOPPED; its HOLD_START remains present with its original empty-file SHA-256. Evidence: [stop.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6b_20261118_measure/stop.json), [independent_deletion_verification.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6b_20261118_measure/independent_deletion_verification.json), [final_closure_verification.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6b_20261118_measure/final_closure_verification.json), [cleanup.log](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6b_20261118_measure/cleanup.log).

Retained control/results path: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6b_20261118_measure`. All four non-secret IDs remain documented in [RESOURCE_IDS.md](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_v2i_20261118/E/box6c/RESOURCE_IDS.md); they now refer to deleted resources.

---

## Retained preparation, capacity and authorization history

The history below records earlier observations and holds; the final outcome and closure above supersede its interim status. Both authorized capacity-check results are retained as individual CAPACITY_RECHECK lines.

# box6c operator report — precondition failure

Checked 2026-11-18, beginning with `date -u` at 16:54:46 UTC; stopped during read-only preflight. Packet: `serving/m0e_v2i_20261118/E/box6c/`, expected seal `3fac01212ee6daa034d1b1152aa673ef`.

**HOLD — no provider write and no Start attempt.** The requested tmux execution prerequisite failed. No provisioning, fuse rehearsal/arming, credentials/IAM changes, guest job, collection, stop or deletion command was invoked. The old VM and its HOLD_START logic were left untouched. This report is the only intentional task filesystem write.

## Blocking precondition

MEASURED: `tmux -V` exited 127 with the exact error:

```text
/bin/bash: line 23: tmux: command not found
```

The user's required tmux procedure and review §5 item 11 cannot be satisfied in the current command environment. Per the instruction to end immediately on a failed precondition, the remaining gates were not exercised. No attempt was made to install tmux or change credentials/IAM.

## Read-only checks completed before the failure

- MEASURED: Opus review was read: CLEAR TO START, subject to its §5 prerequisites. This is a review verdict, not a successful operator preflight.
- MEASURED: `h200/results/m0ee6b_20261118_measure` and `h200/results/.m0ee6b_start_attempt` were absent. `h200/HOLD_START` was present.
- MEASURED: `.last_start_attempt` mtime age was 28,684.12 seconds at inspection, exceeding one hour. Other operators' prospective start plans were not independently confirmed.
- MEASURED: the only configured Nebius profile was `okc-vm-control`; auth type was previously inspected as service account and its configured field names include `private-key-file-path`, `public-key-id`, `service-account-id`. No credential values or key-file contents were printed. **IAM create/stop/delete authority for this new instance, disks and policy was not verified.** No alternate profile was selected.
- MEASURED: `loginctl show-user yannic -p Linger` returned `Linger=yes`.
- MEASURED: active block-mode sleep inhibitors included T3 Code, reason `Agents are working`, and `sleep infinity`, reason `Stay-awake`.
- MEASURED: `systemctl --user list-unit-files 'muse6b-*'` returned `0 unit files listed.`; `list-units --all 'muse6b-*'` returned `0 loaded units listed.`
- MEASURED: `/var/run/reboot-required` and `/run/systemd/shutdown/scheduled` were absent. `apt-config shell AUTO_REBOOT Unattended-Upgrade::Automatic-Reboot` printed no configured value; this alone is not a full auto-reboot/planned-reboot proof.
- MEASURED: `okc-devbox-keeper.timer`, `okc-devbox-watchdog.timer`, and `okc-weekend-keepalive.timer` each reported `disabled`. No timer state was changed.
- MEASURED: local results filesystem free space was 59.53 GiB. Sufficient space for all possible later Nsight/SQLite artifacts was not separately established.

## Gates not completed

Seal recomputation and `run.sh <seal> --check`; live spot price/capacity and quotas; IAM rights and runtime key-file accessibility for both roles; old/current provider inventory and VM state; full reboot/mains/network and capdrain targeting checks; watcher/second-device-console arrangements; all post-provision and post-run gates. None is claimed PASS. The profile accessibility inspection itself had a local parsing error before completing, exactly:

```text
AttributeError: 'str' object has no attribute 'get'
```

This was a local inspection error, not a provider or harness verdict. It changed no state.

## Requested run outputs

- VM start UTC / stop UTC: not applicable — no instance provisioned or Start attempted.
- Billed node-minutes / GPU-minutes for this request: 0 / 0 (no provider resource was created).
- Start count: 0.
- Price: not refreshed; no current price claimed.
- `decision.json`: not emitted; no measurement ran.
- STOPPED evidence: no new instance exists from this request, so no new-instance stop receipt was produced. The old VM was not operated or freshly queried.
- Deletion evidence: no resources were created by this request, so no deletion was required or attempted. No fresh provider-wide inventory claim is made.
- `muse6b-*` units: locally absent at the read-only check; none armed by this operator.
- Results/control directory: not created. Previous attempt evidence was untouched.

A later run requires the tmux prerequisite and every outstanding precondition to pass, including read-only proof of the required IAM rights, before any provider write. No retry or schedule was created.


## Continuation: screen procedure authorized; read-only preflight

T3 explicitly replaced the tmux requirement with `/usr/bin/screen` (preferred), or a lingering systemd user service. No sealed byte was changed. Intended runner: screen session `m0ee6c`; no operator runner has been launched yet.

MEASURED: `/usr/bin/screen --version` reports `Screen version 4.09.01 (GNU) 20-Aug-23`; no screen session exists. Seal md5 is `3fac01212ee6daa034d1b1152aa673ef`; `bash box6c/run.sh <seal> --check` exited 0 and printed exactly `M0E6B VERDICT SEAL_OK` after all 75 manifest entries verified.

MEASURED: IAM was queried read-only with the existing service-account profile `okc-vm-control`; its key file exists and is readable, without opening/printing its contents. `iam service-account get`, `iam group-membership list-member-of --subject-id <configured service account> --page-size 100`, and `iam access-permit list --parent-id <each returned group> --all` all exited 0. Memberships were `viewers` (tenant) and `okc-vm-power` (project). The latter has project-scoped `admin`, `editor`, `compute.instance-power-operator` and viewer grants, among others. Thus the installed profile is broader than vmctl.sh's old scope comment: it covers creation/read/power/deletion of this project's new instance, disks and pricing policy. Both PROVISION_PROFILE and CONTROL_PROFILE will use this existing profile. No credential, profile or IAM change was made.

MEASURED: spot at 2026-11-18T17:00:51Z was USD 2.08/GPU-hour, effective 16:46:00Z, satisfying both the USD 2.140 bid ceiling and strict USD 3 ceiling. Exact preset `gpu-h200-sxm / 8gpu-128vcpu-1600gb`, fabric-7, had fresh preemptible availability 1, MEDIUM, limit 10. The sealed controller will refresh these gates again at release. Successful complete inventories showed only the old one-GPU VM, STOPPED and not reconciling, and no muse6b instance, disk or pricing policy.

MEASURED: tenant quota headroom: preemptible instances 1/10, disks 1/20, network SSD 500/4096 GiB, public IPv4 1/3, allocations 2/1000. The requested two disks total 750 GiB. Regular-VM H200 quota 32 is not claimed as a spot-specific GPU quota; the exact preset's live preemptible capacity gate passed. Project-specific rows report usage without an explicit separate limit. Project is eu-north1 and subnet belongs to that project.

MEASURED: linger=yes; sleep block inhibitors active; no muse6b unit files or loaded units; no reboot-required or scheduled-shutdown file; automatic-reboot setting absent (packaged default false); old keeper/watchdog/keepalive timers disabled and inactive. Capdrain invokes vmctl with old instance ID computeinstance-e00vwce8ptjwj23dad; it does not target a new ID. Local results filesystem has 59.53 GiB free. SSH private/public key references exist; no key content was displayed. The fresh control directory and campaign start marker remain absent, and HOLD_START remains present. Global start marker age exceeded 8 hours.

Outstanding before any provider write: the required independent human/second-device console watch (§5.12) has been asked through the question tool and is awaiting confirmation. No resource, start attempt, fuse or operator session has been created while this confirmation is pending.


### Current status: awaiting required console-watch confirmation

The screen procedure is accepted and available; the previous tmux blocker is superseded. IAM authority, seal, hourly spacing, quote, exact-preset spot capacity, quotas and initial inventory passed their read-only checks. Provider IAM role semantics were checked against https://docs.nebius.com/iam/authorization/roles.md (General roles: project admin manages all resource types, including instance and disk creation/deletion). No provider write has occurred. No operator runner has been used yet; intended runner remains screen, session m0ee6c, log CONTROL_DIR/operator.screen.log after the sealed provisioner creates CONTROL_DIR.

Review_harness_opus.md line 112 requires: “A person watches from release until cleanup.json, with the Nebius console on a second device and the four IDs at hand.” This fact cannot be verified from local/provider read-only queries. A yes/no confirmation was requested through the question tool; dependent provisioning remains on hold until it is answered. The quote will be refreshed before any later provision/release; USD 2.08 is an observation, not a reserved price.

No new instance, disk, policy, fuse, start marker or control directory was created. Run start count remains 0; node-minutes and GPU-minutes attributable to this request remain 0. No decision.json or STOPPED/deletion receipt exists for a new instance. The old VM inventory was STOPPED; its HOLD_START remains armed and unchanged. No retries, IAM changes or credential changes were performed.


## Latest continuation — HOLD: fresh capacity gate failed

MEASURED: this continuation began with `date -u` = `Wed Nov 18 18:06:58 UTC 2026`. Yannic's personal second-device console watch was confirmed, and T3 added a further mandatory checkpoint: provision STOPPED, write RESOURCE_IDS.md, ask “IDs written; release the Start?” (Yes/Hold), and wait before arming the fuse or invoking the operator. That checkpoint was not reached.

MEASURED: the fresh read-only quote remained USD 2.08/GPU-hour, effective `2026-11-18T18:01:00Z`. The quote passed the sealed quote() gate (maximum USD 2.140/GPU-hour, also strictly below USD 3).

MEASURED: the following fresh read-only capacity reply was passed to the sealed box6c `provider_fields.capacity()` function:

```text
nebius --profile okc-vm-control --format json --timeout 20s --retries 1 --no-check-update --no-browser capacity resource-advice list --parent-id tenant-e00jxy01ws43wevdvc --all
```

The exact refusal was:

```text
ValueError: fresh spot capacity unavailable for exact preset
```

This supersedes the earlier passing capacity observation. The function requires a fresh eu-north1 gpu-h200-sxm / 8gpu-128vcpu-1600gb preemptible row, at least one available node, and HIGH or MEDIUM availability. The failing response's individual capacity fields were not printed or retained; no narrower cause is claimed. The capacity gate was not retried.

Other MEASURED local checks before the refusal: global last-start marker age 32,850.2 seconds; fresh control dir and campaign marker absent; HOLD_START present; service-account key-file configuration still valid/readable; local free disk 59.57 GiB; linger=yes; no muse6b unit files or loaded units; old keeper/watchdog/keepalive inactive; block-mode sleep inhibitors active. Provider inventory queries scheduled after capacity were not reached, so the old VM's earlier STOPPED observation was not freshly repeated in this continuation.

**Stopped before all provider writes, as required on a failed gate.** No provisioner, operator, fuse, provider Start/Stop/Delete, guest command or scoring job was run. No instance, disk or policy was created. RESOURCE_IDS.md was not created because there are no new IDs. No release question was asked because provisioning never happened. Runner used: none; screen was the authorized intended runner and remains available. The original tmux prerequisite was waived by T3, not repaired or installed.

Start count = 0; node-minutes = 0; GPU-minutes = 0. No measurement ran, decision.json was not emitted, and no new-instance STOPPED or deletion receipt is applicable. There is no cleanup to perform for this request. No Start authorization was consumed. The old one-GPU VM, HOLD_START and all earlier evidence were untouched. No credential/IAM change, sealed-byte edit, git or okc command was made.

CAPACITY_RECHECK {"utc":"2026-11-18T18:09:48+00:00","region":"eu-north1","platform":"gpu-h200-sxm","preset":"8gpu-128vcpu-1600gb","price":{"quotes":[{"price":{"value":"2.08","currency":"usd","unit_title":"GPU hour"},"effective_time":"2026-11-18T18:01:00Z"}],"pass":true,"usd_per_gpu_hour":"2.08"},"capacity":{"rows":[{"fabric":"fabric-7","preemptible":{"data_state":"DATA_STATE_FRESH","limit":10,"availability_level":"AVAILABILITY_LEVEL_LOW","effective_at":"2026-11-18T17:31:57.052Z"}}],"pass":false,"error":"fresh spot capacity unavailable for exact preset"},"both_pass":false}

CAPACITY_RECHECK {"utc":"2026-11-18T18:39:45+00:00","region":"eu-north1","platform":"gpu-h200-sxm","preset":"8gpu-128vcpu-1600gb","price":{"quotes":[{"price":{"value":"2.08","currency":"usd","unit_title":"GPU hour"},"effective_time":"2026-11-18T18:01:00Z"}],"pass":true,"usd_per_gpu_hour":"2.08"},"capacity":{"rows":[{"fabric":"fabric-7","preemptible":{"data_state":"DATA_STATE_FRESH","available":3,"limit":10,"availability_level":"AVAILABILITY_LEVEL_MEDIUM","effective_at":"2026-11-18T18:16:13.721Z"}}],"pass":true},"both_pass":true}

PRE_PROVISION_GATE {"utc": "2026-11-18T18:41:47+00:00", "usd_per_gpu_hour": "2.08", "capacity_pass": true, "remaining_preflight_pass": true, "seal": "3fac01212ee6daa034d1b1152aa673ef", "watch_confirmed": true, "start_release_requires_Yes_after_IDs": true}


## Capacity recovered; provisioned STOPPED; awaiting release

MEASURED: the authorized capacity retry passed at 2026-11-18T18:39:45Z: three exact-preset nodes available, MEDIUM, price USD 2.08/GPU-hour. A further pre-provision price/capacity gate passed at 18:41:47Z. The remaining read-only preflight was refreshed: hourly age over nine hours, old VM STOPPED, no muse6b resources/units, current project-admin service-account grants, screen ready, linger and inhibitors active, no pending reboot, old automatic-start timers disabled/inactive, fresh paths, and the seal verified with SEAL_OK. PC free disk was 94.79 GiB.

Local inspection note: systemctl list-unit-files with an unmatched pattern returns rc 1 and “0 unit files listed.” with empty stderr on this system. An initial wrapper incorrectly required rc 0 and raised CalledProcessError; reading the actual output confirmed the required absence. No units or sealed bytes were changed.

The exact sealed provision.sh ran once and exited 0, printing `STOPPED, fresh instance, disks and dedicated policy recorded`. All four owned IDs are recorded in owned.json and RESOURCE_IDS.md.

STOPPED was independently re-confirmed at 2026-11-18T18:42:53+00:00, with the sealed identity/shape/attached-disk/recovery/preemption/policy checks and reconciling=false. No Start claim, dispatch, campaign marker or fuse intent exists. The old HOLD_START remains armed. Runner used for provisioning: the retained exec process, completed rc 0. The authorized persistent runner for the operator remains screen; it has not yet been invoked.

T3/Yannic confirmed the human console watch. As newly required, the operator now asks “IDs written; release the Start?” with Yes/Hold and waits. No fuse arming or Start occurs before Yes; Hold requires sealed pre-start cleanup.

START_RELEASE_APPROVED: T3 answered Yes to “IDs written; release the Start?” after RESOURCE_IDS.md was written and the fresh instance was confirmed STOPPED. The operator is to run exactly once under screen m0ee6c; the sealed operator owns fuse arming/read-back, the sole Start and all cleanup.

PRE_START_OPERATOR_GATE {"utc": "2026-11-18T18:44:41+00:00", "price_usd_gpu_hour": "1.78", "state": "STOPPED", "instance_id": "computeinstance-e00qxd6s8byhd1a4kd", "release_answer": "Yes", "persistent_runner": "screen m0ee6c"}

## Attempt 2

**BLOCKED before provisioning.** The reviewed seal `3fac01212ee6daa034d1b1152aa673ef` verified at 2026-11-18T19:00:48Z with `M0E6B VERDICT SEAL_OK`. The sealed operator is limited to one release across control directories.

MEASURED: `h200/results/.m0ee6b_start_attempt` contains `3fac01212ee6daa034d1b1152aa673ef 1795027507`, the first release at 2026-11-18T18:45:07Z. [operator.sh:67](operator.sh#L67)–70 derives the marker path from the repository root and requires `[[ -e $hour && ! -e $campaign ]]` before the fuse rehearsal. Lines 85–89 check again and write the campaign marker with noclobber. [Review §5 item 2](REVIEW_harness_opus.md#5-operator-preconditions-before-the-start-updated-from-box6b) also requires the marker to be absent. A fresh `CONTROL_DIR` and an empty guest disk leave this guard in force. Waiting until 19:45:07Z satisfies the hourly gate separately. This release path needs a re-seal that authorizes a distinct attempt while preserving the first marker and hourly guard.

- Start, stop, and deletion UTC for Attempt 2: none. No provision, fuse, Start, or measurement occurred. Sealed files, Attempt 1 receipts and both start markers were preserved.
- Billed usage upper bound: **0 node-minutes, 0 GPU-minutes, $0**. The bid ceiling was $2.140/GPU-hour. A fresh price and capacity quote was not requested after the sealed guard was identified.
- `decision.json`: not produced.
- Deletion evidence: at 2026-11-18T19:01:11Z, successful complete instance, disk and pricing-policy inventories for the eu-north1 project each returned zero `muse6b-*` names and zero matches for the four Attempt 1 IDs. No new IDs were issued. Local scans found zero `muse6b-*` unit files and zero loaded units.

Outcome: blocked by the sealed campaign start marker.
Cost bound: $0 (0 node-minutes, 0 GPU-minutes).
no muse6b resources remain: yes
