# E/box6: 8×H200 provisioning preparation

PREPARATION ONLY. Checked 2026-11-18T14:57:16Z. No cloud resource, disk, snapshot, SSH alias, timer, operator script or results directory was created; no VM was started/stopped/deleted, no SSH/GPU job was run, and no git/okc command was used. This requested document is the only intentional filesystem write. Read-only CLI calls may maintain their own client logs. No key material or full VM/cloud-init response is included.

**Hardware available: YES, at the observation below. Launch ready: NO.** The pending packet seal/review, new-resource IAM permissions and the exact interpretation/implementation of “provider-side stop fuse” remain gates. This prep does not exercise the provisioning or stop mechanism.

## 1. Platform, availability and price — MEASURED

- Region/project: eu-north1; use the project's eu-north1 subnet.
- Platform: `gpu-h200-sxm`, catalog description NVIDIA H200 NVLink with Intel Sapphire Rapids; 141 GB GPU memory per GPU.
- Exact preset: `8gpu-128vcpu-1600gb`: **8 GPUs, 128 vCPUs, 1600 GiB RAM**. The `1600gb` suffix is RAM, not disk.
- Catalog `allowed_for_preemptibles=true`. One node requires no InfiniBand GPU-cluster resource for its internal eight-GPU NVLink connectivity.
- Latest capacity advice:

```json
{
  "fabric": "fabric-7",
  "preemptible": {
    "data_state": "DATA_STATE_FRESH",
    "available": 1,
    "limit": 10,
    "availability_level": "AVAILABILITY_LEVEL_MEDIUM",
    "effective_at": "2026-11-18T14:17:07.813Z"
  },
  "queried_utc": "2026-11-18T14:57:16Z"
}
```

Capacity is advice, not a reservation or start guarantee. Re-read it and the strict price gate immediately before the single start.

Latest price read:

```json
{
  "observed_utc": "2026-11-18T14:57:16Z",
  "snapshot_time": "2026-11-18T14:52:33.347744Z",
  "effective_time": "2026-11-18T14:51:00Z",
  "region": "eu-north1",
  "platform": "gpu-h200-sxm",
  "price": {
    "value": "2",
    "currency": "usd",
    "unit_title": "GPU hour"
  },
  "strict_under_3": true
}
```

At this quote: **$16.00 per 8-GPU node-hour**, or **$9.33 for 35 node-minutes** in compute charges, plus disk/IP charges. The budget is **35 node-minutes = 280 GPU-minutes**, separate from the earlier one-GPU allowance. A price merely below $3/GPU-h could cost almost $14 for 35 node-minutes; the current quote meets the “about $10” target, but that dollar estimate must be recalculated with the start-time quote.

Read-only recheck commands (placeholders are not credentials):

```bash
NEBIUS=/home/yannic/.nebius/bin/nebius
READ_PROFILE=okc-vm-control
TENANT_ID='<tenant-id>'
PROJECT_ID='<eu-north1-project-id>'
"$NEBIUS" --profile "$READ_PROFILE" --format json \
  compute platform list --parent-id "$PROJECT_ID" --all
"$NEBIUS" --profile "$READ_PROFILE" --format json \
  capacity resource-advice list --parent-id "$TENANT_ID" --all
"$NEBIUS" --profile "$READ_PROFILE" --format json \
  billing v1alpha1 spot-price list
"$NEBIUS" --profile "$READ_PROFILE" --format json \
  quotas quota-allowance list --parent-id "$TENANT_ID" --all
"$NEBIUS" --profile "$READ_PROFILE" --format json \
  quotas quota-allowance list --parent-id "$PROJECT_ID" --all
```

Filter results to eu-north1, gpu-h200-sxm and the exact 8-GPU preset. Require one available node and a finite USD/GPU-hour price strictly below 3. No fallback to another SKU, on-demand or a second start attempt is implied.

## 2. Quota and authority — MEASURED / UNVERIFIED

Tenant eu-north1 quota responses:

| Resource | Limit | Usage | Interpretation for this request |
|---|---:|---:|---|
| Preemptible VM count | 10 | 1 | Nine count slots remain; the stopped old VM still occupies one. |
| Regular, non-reserved H200 GPU quota | 32 GPUs | 0 | This is explicitly described as regular-VM quota; do not reinterpret it as the spot GPU limit. |
| Non-GPU vCPUs | 0 | 0 | Applies to non-GPU VMs; it does not prohibit the 128 vCPUs bundled with this GPU preset. No separate GPU-vCPU quota row was returned. |
| Disks | 20 | 1 | 19 disk slots remain. |
| Network SSD total | 4 TiB | 500 GiB | 3596 GiB remains; a new 500 GiB boot disk fits. |
| Public IPv4 addresses | 3 | 1 | Two slots remain. |
| VPC allocations | 1000 | 2 | Headroom is available. |

The project rows have no explicit `spec.limit` value; they report the same relevant usage, not a separate numerical project cap. The capacity API reports quota-aware availability of one 8-GPU spot node. It does not prove creation permissions.

The current CLI identity is a service-account profile. `iam access-permit list` did not provide a usable result (rc 3); no permission or quota was changed. The existing vmctl documentation describes a power-operator account scoped to the existing VM. **Creating/deleting a new VM/disk and stopping that new ID are not verified permissions.** Use an approved provisioning/control profile with the required resource scope, without copying or printing its credential. Read-only quota access is not evidence of create authority. Do not test authority by creating a throwaway resource.

## 3. Create/cleanup commands — DRAFT, NOT EXECUTED

The commands below are based on installed CLI `--help`, the successful read-only state-format check, and the current API schema. There is no create dry-run validation claim. They are instructions for a later separately authorized START, after review, not commands run during this prep.

Use a **fresh disk from the official image family**, not the old VM disk/snapshot. The existing disk's source family is verified as `ubuntu24.04-cuda13.0`; its resolved image is `computeimage-e00jhg7b67qwxawyqa`, name `ubuntu24.04-cuda13.0.0.2.1743.img`, Ubuntu 24.04 / CUDA 13.0 / driver 580.x. Resolve/pin the family again when the packet is finalized. The SSH key is referenced at `/home/yannic/.ssh/okc_h200.pub`; the private key stays at `/home/yannic/.ssh/okc_h200` and is never copied into the VM or payload.

The old runbooks recommend at least 250 GiB for the cold judge-image footprint. **500 GiB managed network SSD is the conservative draft below**, exceeds the requested ≥200 GB, matches the old disk size and fits quota. Final box6 disk floors/fetch footprint must be checked against it. A fresh OS disk has no cached judge container or JIT cache: all pull/fetch/compile time belongs inside this run's 35-minute allowance.

### Create stopped, so the ID and fuse can be established before the single start

```bash
set -euo pipefail
set +x
NEBIUS=/home/yannic/.nebius/bin/nebius
PROVISION_PROFILE='<approved-provisioner-profile>'
CONTROL_PROFILE='<approved-profile-able-to-stop-and-delete-this-new-VM>'
PROJECT_ID='<eu-north1-project-id>'
SUBNET_ID='<eu-north1-subnet-id>'
VM_NAME='<fresh-unique-e-box6-name>'
SSH_PUBKEY_FILE=/home/yannic/.ssh/okc_h200.pub

# stdout is captured; the public key/user-data value is not printed or logged.
new_user_data=$(python3 - "$SSH_PUBKEY_FILE" <<'PY'
from pathlib import Path
import sys
key = Path(sys.argv[1]).read_text().strip()
print('#cloud-config\nusers:\n  - name: okc\n'
      '    sudo: ALL=(ALL) NOPASSWD:ALL\n'
      '    shell: /bin/bash\n    ssh_authorized_keys:\n      - ' + key)
PY
)

VM_ID=$("$NEBIUS" --profile "$PROVISION_PROFILE" \
  compute instance create \
  --parent-id "$PROJECT_ID" --name "$VM_NAME" \
  --resources-platform gpu-h200-sxm \
  --resources-preset 8gpu-128vcpu-1600gb \
  --preemptible-on-preemption STOP --follows-spot-price \
  --recovery-policy FAIL --reservation-policy-policy FORBID \
  --stopped=true \
  --boot-disk-attach-mode READ_WRITE \
  --boot-disk-managed-disk-name "${VM_NAME}-boot" \
  --boot-disk-managed-disk-type network_ssd \
  --boot-disk-managed-disk-size-gibibytes 500 \
  --boot-disk-managed-disk-forbid-deletion=false \
  --boot-disk-managed-disk-source-image-family-parent-id project-e00public-images \
  --boot-disk-managed-disk-source-image-family-image-family ubuntu24.04-cuda13.0 \
  --cloud-init-user-data "$new_user_data" \
  --network-interfaces "[{\"name\":\"eth0\",\"subnet_id\":\"$SUBNET_ID\",\"ip_address\":{},\"public_ip_address\":{\"static\":false}}]" \
  --format 'jsonpath={.metadata.id}')
unset new_user_data

# Capture only safe resource IDs/state; never print a full instance response.
"$NEBIUS" --profile "$CONTROL_PROFILE" compute instance get \
  --id "$VM_ID" --format 'jsonpath={.status.state}'
BOOT_DISK_ID=$("$NEBIUS" --profile "$PROVISION_PROFILE" \
  compute disk get-by-name --parent-id "$PROJECT_ID" \
  --name "${VM_NAME}-boot" --format 'jsonpath={.metadata.id}')
```

Require STOPPED before proceeding. Save the new VM/disk/public-allocation IDs in the later run's receipt. Creation with `--stopped=true` is a proposed way to establish an ID before GPU start; it was not exercised here. The creation request creates no VM service-account token or copied control credential in the guest. The fresh cloud-init above creates only the login user; it does not clone the old idle units or add a guest shutdown timer.

### Required stop fuse: native provider-hosted scheduling NOT VERIFIED

Neither the installed Compute create/stop command schema nor the current `InstanceSpec` / `InstanceService` protobufs expose a stop-at, maximum-runtime or TTL scheduler. `nebius --timeout` bounds the client request, **not** VM lifetime. A guest `shutdown`, a background SSH sleep, or relying on spot reclamation does not meet this requirement. [Instance API schema](https://raw.githubusercontent.com/nebius/api/refs/heads/main/nebius/compute/v1/instance.proto), [Instance service RPCs](https://raw.githubusercontent.com/nebius/api/refs/heads/main/nebius/compute/v1/instance_service.proto).

**If “provider-side” means a provider-hosted scheduler that also survives loss of this PC/controller, this is a hard unresolved blocker. No verified native arm command can honestly be supplied.** An already-approved independent controller hosted elsewhere could call the provider API, but its existence, identity, scheduling and cost have not been established. This prep creates none.

If T3 instead means an **external fuse invoking the provider Stop API**, the following candidate is guest/SSH-independent. It is PC/controller-hosted, not a native provider schedule. That distinction must be accepted and the candidate reviewed before a START. It targets an explicit new VM ID and never calls the old vmctl configuration.

Candidate `<ABS_REVIEWED_API_FUSE_SCRIPT>` contents (not created during prep):

```bash
#!/usr/bin/env bash
set -uo pipefail
nebius=$1 profile=$2 vm=$3 project=$4
[[ "$vm" == computeinstance-* ]] || exit 2

# No SSH, guest command, or start command. All results below are safe status text.
timeout --signal=TERM --kill-after=5s 55s \
  "$nebius" --profile "$profile" --timeout 50s --retries 1 \
  compute instance stop --id "$vm" >/dev/null 2>&1
state=$(timeout --signal=TERM --kill-after=3s 12s \
  "$nebius" --profile "$profile" --timeout 10s --retries 1 \
  compute instance get --id "$vm" --format 'jsonpath={.status.state}' \
  2>/dev/null) || state=UNKNOWN
if [[ "$state" == STOPPED ]]; then
  date -u
  echo STOPPED_CONFIRMED
  exit 0
fi

# Cost-first fallback, ONLY for the recorded new VM and its managed disk.
timeout --signal=TERM --kill-after=5s 55s \
  "$nebius" --profile "$profile" --timeout 50s --retries 1 \
  compute instance delete --id "$vm" >/dev/null 2>&1
if timeout --signal=TERM --kill-after=3s 15s \
  "$nebius" --profile "$profile" --timeout 12s --retries 1 --format json \
  compute instance list --parent-id "$project" --all 2>/dev/null | \
  python3 -c 'import json,sys; x=json.load(sys.stdin); assert "items" in x; sys.exit(0 if all(r["metadata"]["id"] != sys.argv[1] for r in x["items"]) else 1)' "$vm" \
  2>/dev/null; then
  date -u
  echo DELETED_CONFIRMED
  exit 0
fi

date -u
echo 'STOP_NOT_CONFIRMED: stop/delete the recorded new instance from the provider console immediately'
exit 1
```

This script's explicit timeout/kill margins total at most 153 s; an independent service limit below also caps it at 180 s. Provider outage/IAM failure can still prevent a confirmed stop: escalate STOP_NOT_CONFIRMED immediately. Do not retry a VM start.

Proposed conservative schedule: fuse fires at release+30 min; its 180-second service bound ends by ~33 min, leaving margin under the 35 billed-node-minute cap. The sealed job and collection must fit before that fuse. The final Opus review must reconcile the packet window with this schedule.

```bash
# After the ID exists STOPPED; never arm this inside the GPU guest.
release_epoch=$(date -u +%s)
fuse_epoch=$((release_epoch + 1800))
hard_deadline_epoch=$((release_epoch + 2100))
FUSE_UNIT='<fresh-unique-eightgpu-stop-unit>'

systemd-run --user --unit="$FUSE_UNIT" \
  --on-calendar="$(date -u -d "@$fuse_epoch" '+%Y-%m-%d %H:%M:%S UTC')" \
  --timer-property=AccuracySec=1s \
  --property=RuntimeMaxSec=180s --property=KillMode=control-group \
  --property=TimeoutStopSec=5s \
  /usr/bin/bash '<ABS_REVIEWED_API_FUSE_SCRIPT>' \
  "$NEBIUS" "$CONTROL_PROFILE" "$VM_ID" "$PROJECT_ID"

systemctl --user is-active "$FUSE_UNIT.timer"   # require active
systemctl --user show "$FUSE_UNIT.timer" -p NextElapseUSecRealtime

# Recheck fresh strict price, capacity and global hourly marker here.
# Atomically claim the single start and update the hourly receipt before calling it.
"$NEBIUS" --profile "$CONTROL_PROFILE" compute instance start --id "$VM_ID"
# Never repeat this start, including after uncertain transport/timeout.
```

Do not use a successful client return as the entire billing proof: read back the provider state, stay with the run, and keep the fuse armed until STOPPED or deletion is independently confirmed.

### Stop/delete new resources after evidence collection

```bash
"$NEBIUS" --profile "$CONTROL_PROFILE" compute instance stop --id "$VM_ID"
"$NEBIUS" --profile "$CONTROL_PROFILE" compute instance get \
  --id "$VM_ID" --format 'jsonpath={.status.state}'  # require STOPPED
"$NEBIUS" --profile "$PROVISION_PROFILE" compute instance delete --id "$VM_ID"
```

The installed delete help explicitly says it also deletes managed disks. Check that the recorded new VM **and** `BOOT_DISK_ID` are absent using successful list/get queries; generic nonzero exit status is not proof of deletion. If a disk was created separately or remains after a failed cleanup, delete only the recorded new disk after it is detached:

```bash
"$NEBIUS" --profile "$PROVISION_PROFILE" compute disk delete --id "$BOOT_DISK_ID"
# Only if a newly allocated public IP survives deletion; never use the old VM's allocation.
"$NEBIUS" --profile "$PROVISION_PROFILE" vpc allocation delete --id '<new-public-allocation-id>'
# Verify the new VM, disk and allocation IDs are absent / explicitly NOT_FOUND.
systemctl --user stop "$FUSE_UNIT.timer"  # only after stop/deletion confirmation
```

Managed disk deletion follows the instance lifecycle; an existing attached disk is preserved instead. The draft intentionally chooses a managed disk with deletion protection off. [Managed/existing disk lifecycle](https://raw.githubusercontent.com/nebius/api/refs/heads/main/nebius/compute/v1/instance.proto). Use a dynamic public allocation and verify release. Stopping alone leaves storage charges. The old 1-GPU VM/disk/evidence are separate and must not be deleted by this cleanup; its retained disk continues its own existing storage charge.

## 4. Second-instance tooling and minimal operator

| Existing tool | Second-instance suitability |
|---|---|
| [vmctl.sh](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/vmctl.sh:12) | Sources its fixed adjacent vmctl.conf, shares the old hourly marker/log, and targets its configured instance. No CLI target argument; environment substitution is overridden by sourced config. Do not edit the old conf or use this tool to stop the new node. |
| [devbox_ensure.sh](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/devbox_ensure.sh:13) | Hard-wired old vmctl and okc-h200p SSH alias. Not suitable unchanged. |
| [release_batch.sh](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/release_batch.sh:86) | Calls that ensure path; not suitable unchanged. |
| [batch_watch.sh](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/batch_watch.sh:25) | Hard-wires H=okc-h200p and ends with old vmctl stop. Not suitable unchanged. |
| [remote_dev.sh](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/remote_dev.sh:42) | Supports explicit --host and up --gpus 8, plus run/queue --gpu all. This manages containers/jobs, not cloud lifecycle. |
| [ssh_setup.sh](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/ssh_setup.sh:13) | Has a fixed alias default; avoid overwriting an existing alias. Use an explicit new host/IP and existing key reference. |

Possible reuse after START, subject to box6's sealed sync/entry instructions:

```bash
export OKC_SSH_KEY=/home/yannic/.ssh/okc_h200
NEW_HOST='okc@<new-public-ip>'
bash h200/remote_dev.sh up --host "$NEW_HOST" --gpus 8
bash h200/remote_dev.sh run --host "$NEW_HOST" --gpu all --timeout '<sealed-body-cap>' \
  -- bash '<sealed-box6-entry>' '<sealed-arguments>'
```

`up` normally syncs the working tree. Do not use a dirty serving checkout as a sealed base: prefer the packet's exact sync manifest and image-derived pinned base. No whole-node benchmark is authorized by merely bringing up eight lanes. `remote_dev down` is container cleanup, not cloud stop.

A new minimal operator must be explicit-ID/host based: create stopped; retain new IDs; enforce a single-start marker and the global hourly spacing; refresh strict price/capacity; arm/read back the independent API fuse; call Start once; bounded wait for cloud/SSH; verify eight H200s and the sealed manifest; run only the sealed six-layer profile; mirror evidence; collect cleanup receipts; Stop API and confirm; delete all new chargeable resources; verify absence; disarm the fuse last. Keep the old HOLD_START armed and old configuration untouched. A failed guest or SSH connection must not disable the external provider-API stop path. This operator has not been created or tested here.

## 5. Existing 1-GPU VM and hourly/flag state

MEASURED current inventory contains only the old 1-GPU instance, STOPPED. Local last-start marker: **2026-11-18T08:59:28.870276+00:00**; the earliest whole-second next start under the one-hour rule is **2026-11-18T09:59:29Z**, already passed at this prep. Recheck both the marker and provider inventory immediately before any later start; this document grants none.

Retained C2 receipt: NO_IDLE_SHUTDOWN was touched once at 09:02:32, with a verified 90-minute expiry, no refresher, and no confirmed removal because the VM was lost. Its measured self-expiry was **2026-11-18T10:32:32.069866Z**, now past, but the file may still exist on that disk. **If reusing that VM, disk or a guest-derived snapshot, remove it and verify absence before work on the next authorized boot.** Its current on-disk existence is unverified; no boot or SSH was used to inspect it. A new disk from the official OS image family does not inherit this old guest file. The unexplained old guest poweroffs remain unresolved; this prep neither fixes them nor authorizes restarting that VM.

## Readiness blockers and sources

1. Final box6 seal and Opus review are pending in the user's handoff. At the local check the directory was still being populated and README/PREREG were absent; no packet gate or harness run was attempted.
2. Native provider-hosted stop scheduling was not found in the current CLI/API. Resolve whether the separately hosted provider-API fuse above meets the requirement, or supply a verified provider-hosted controller; do not silently substitute a guest timer or client timeout.
3. New-instance create/stop/delete and disk/IP deletion authority is unverified. Read-only inventory/quota success is insufficient.
4. Re-read capacity and price at START; include cold image/model download/JIT and collection/stop in the 35-node-minute window. No node/capacity is reserved by this prep.

Sources actually used: live platform, capacity, spot-price, quota, instance/disk/image read APIs and installed CLI --help; [PROVIDER_NOTES.md](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/PROVIDER_NOTES.md), [RUNBOOK.md](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/RUNBOOK.md), linked control scripts, and [C2 final flag/safety receipt](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ec2_ops_20261118T083728Z/final_safety_receipt.json). Public primary API references are linked at the relevant claims. No private key, Nebius key, OKC token, HF token or full cloud-init response was printed/copied. Older runbook warnings about guest poweroff must be read with the selected recovery policy: use provider-confirmed STOPPED/deletion as the final closure evidence, not a console shutdown line. [Stop API instructions](https://docs.nebius.com/compute/virtual-machines/stop-start.md), [recovery-policy schema](https://raw.githubusercontent.com/nebius/api/refs/heads/main/nebius/compute/v1/instance.proto).
