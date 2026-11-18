# Operator runbook — one six-layer TP8/EP8 profile

**Run on a fresh eu-north1 spot instance after Opus reviews these harness bytes and T3 releases this seal.** This packet uses a dedicated eight-GPU node. Keep the existing one-H200 VM and its queue held. The independent stop controller must be an existing, always-on Nebius CPU machine with systemd, synchronized UTC, noninteractive provider access as root, and private networking to the GPU guest. The fuse acts through the provider API even if the guest, SSH or the operator session disappears. [Pre-registration](PREREG.md) · [Nebius H200 presets](https://docs.nebius.com/compute/virtual-machines/types)

## Stage before the start

1. On CPU storage in the same region, prepare a **250 GiB or larger network SSD boot disk** from the Nebius `ubuntu24.04-cuda13.0` family with working NVIDIA Container Toolkit, Docker, passwordless guest access to Docker/GPU-clock controls and a pinned SSH host key. Boot it on a CPU staging VM to populate Docker, then stop that CPU staging VM and detach its disk. Ensure the controller's SSH alias `muse-six` selects the guest login and has the prepared key in known_hosts under `muse-six`. The controller overrides Hostname with the private address read for the actual instance ID. Use an existing **250 GiB or larger persistent data disk** mounted by UUID at `/mnt/muse6` on boot. Grant the guest login write access to the mount root for its release receipt and to the results directory. Keep at least 40 GiB free there for raw reports. Keep public download/cache space on the staging machine. Use existing storage/CPU allocations or record their incremental costs separately.
2. Pull the exact judge image onto the prepared boot disk, and onto the CPU machine that will export the traces. Use this digest and confirm the Linux/amd64 image ID.

```bash
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
docker pull "$image"
test "$(docker image inspect --format '{{.Id}}' "$image")" = sha256:f3a303d4028dc4597e312c96ada28fa19509f46559601a94e89dc630ac1ef152
```

3. Set `SEAL` to the independently reviewed manifest MD5. From the repository root, verify the packet and copy its manifest and listed files to `/mnt/muse6/repo` on the data disk. Place the same verified packet at a stable, root-owned absolute path on the separate controller. The fuse service must retain access to that path after a reboot. Run CPU staging with Python 3.10+ and huggingface_hub. The public download explicitly disables authentication. For an existing source directory, append `--source /absolute/path/to/pinned/source`.

```bash
box=serving/m0e_v2i_20261118/E/box6
bash "$box/run.sh" "$SEAL" --check
mkdir -p /mnt/muse6/repo /mnt/muse6/results
(awk '{print $2}' "$box/SEALED.md5"; echo "$box/SEALED.md5") |
  rsync -a --files-from=- ./ /mnt/muse6/repo/
python3 -B "$box/stage_weights.py" /mnt/muse6/models
```

Record the printed `STAGE_SHA256` independently on the controller. The guest rehashes every staged file. The CPU script verifies 19 upstream shard hashes before copying 141 tensors (72,102,825,984 payload bytes) from 89,732,942,664 source-shard bytes. Metadata/config/tokenizer have separate upstream hashes. It shortens only the three text layer lists and layer count, retains the original architecture and quantization, and writes a fresh weight index. The guest loads only the language model. Downloading whole shards at the earlier 273.91 MB/s rate would take a **projected 5.46 minutes** plus hash/repack time. Stage, populate Docker and detach the data/boot disks before requesting GPUs.

4. Verify the prepared guest has no unbounded idle-shutdown rule that would interrupt the profile. If it inherits the team's idle watcher, configure and verify its bounded `NO_IDLE_SHUTDOWN` flag for this boot, with automatic removal by the deadline. Verify the shared one-start-per-hour ledger before release. An interrupted start consumes the one attempt. Check the quote and available capacity. Root on the separate CPU controller needs `nebius`, `jq`, `ssh`, `systemctl`, Python and access to get/start/stop this instance and read billing, project and policy. Exercise the provider stop permission for this identity on the **already stopped** instance, then read back STOPPED. Keep all authentication in the existing controller identity. Do not mount it on the GPU.

## Provision a stopped instance and bind the price

Use the eu-north1 project and its subnet. Set `PROJECT`, `SUBNET`, `BOOT_DISK`, `DATA_DISK` to their provider IDs. Use an available pricing policy with a verified maximum $2.140/GPU-hour, or create one. A higher policy below $3 automatically shortens the window. Create the VM in **STOPPED** state with both prepared disks. The following commands return only identifiers. The data disk and boot disk remain independently owned. [Provider CLI](https://docs.nebius.com/cli/reference/compute/instance/create) · [Spot policy and quote units](https://docs.nebius.com/signup-billing/manage-pricing-policy)

```bash
set -euo pipefail
POLICY_ID=$(nebius billing pricing-policy create --parent-id "$PROJECT" --name musesix18 \
  --compute-instance-spec-v1-platform gpu-h200-sxm --pricing-max-price-v1-max-price 2.140 \
  --format json | jq -er .metadata.id)
VM_ID=$(nebius compute instance create --parent-id "$PROJECT" --name muse-six-profile \
  --resources-platform gpu-h200-sxm --resources-preset 8gpu-128vcpu-1600gb \
  --boot-disk-existing-disk-id "$BOOT_DISK" --boot-disk-attach-mode read_write \
  --secondary-disks "$(jq -cn --arg id "$DATA_DISK" '[{device_id:"muse6",attach_mode:"read_write",existing_disk:{id:$id}}]')" \
  --network-interfaces "$(jq -cn --arg subnet "$SUBNET" '[{name:"eth0",subnet_id:$subnet,ip_address:{}}]')" \
  --recovery-policy fail --preemptible-on-preemption stop --spot-pricing-policy-id "$POLICY_ID" \
  --stopped --retries 1 --format json | jq -er .metadata.id)
nebius compute instance get --id "$VM_ID" --format json | jq -e '(.status.state|ascii_upcase)=="STOPPED"' >/dev/null
```

Verify that any error from the stopped-instance permission check specifically indicates already stopped. An authorization or transport failure blocks the release. Check that the boot disk is GPU-ready, both disks are in eu-north1, the data disk mounts automatically, and Docker's image ID and sealed CPU stage receipt were read back.

## One start and bounded stop

On the independent CPU controller, as root, set `CONTROL_DIR` to a **fresh absolute path on persistent storage**. Supply the CPU stage SHA-256 and approved seal out of band. Set the attestation only after both checks in step 4. Use the root service identity that will also execute the systemd fuse.

```bash
export PROJECT VM_ID POLICY_ID STAGE_SHA256
export GUEST=muse-six HOUR_AND_IDLE_CHECKED=yes
export CONTROL_DIR=/var/lib/muse-six/20261118-control
mkdir -p /var/lib/muse-six
bash "$box/operator.sh" "$SEAL"
```

The script checks the exact STOPPED instance, region, SKU, preemption action and bound policy, and reads the fresh eight-GPU hourly spot quote divided by eight. It fixes release R before the single start. It installs `muse-six-stop-R.timer` and its service on the independent CPU controller. It verifies the active next fire epoch and the service's executable, immutable VM ID and deadline before calling `instance start --retries 1`. The timer persists across controller reboot. The guest validates the same receipt, enforces the absolute body timeout, checks the real eight-GPU NVLink topology and gates every arm. `arm-fuse.sh` and `provider-stop.sh` contain the exact unit and provider calls. The controller also requests stop immediately on normal completion, SSH failure or an interrupted foreground run. It polls until the provider returns STOPPED. Guest readiness consumes the same absolute window.

| Maximum GPU rate | Body end | Independent provider stop | Confirmed STOPPED by | Maximum GPU charge |
|---|---:|---:|---:|---:|
| $2.140/h | R + 1,500 s | R + 1,800 s | R + 2,100 s | $9.9867 |
| $2.200/h | R + 1,445 s | R + 1,745 s | R + 2,045 s | $9.9978 |

For any accepted maximum P, D = R + min(2,100, floor(4,500/P)), body end D−600 and fuse D−300. API outages can delay a stop. Monitor the stop readback, escalate immediately if still running near D, and retain any late stop as a budget failure. The stop service continues trying until it observes STOPPED. The independent timer stays armed through the deadline. After verified STOPPED, leave the VM stopped or delete the dedicated VM through the provider while preserving the result disk. Record the billed node-seconds and final cost from provider usage. [Provider stop semantics](https://docs.nebius.com/cli/reference/compute/instance/stop)

## Results and local checks

The raw result path is `/mnt/muse6/results/m0ee6_20261118_measure`. Reattach/snapshot the result disk onto CPU after STOPPED. For an early stop, retain any partial raw reports, logs, the controller receipt, stop readback and any budget failure. For a complete run, use the pinned image to export fresh SQLite files and score all three arms. Use a new analysis directory.

```bash
bash "$box/offline.sh" "$SEAL" /mnt/muse6/results/m0ee6_20261118_measure \
  /mnt/results/m0ee6_20261118_analysis "$CONTROL_DIR"
```

The collector prints `CAPTURES_DURABLE` when the three raw files have reached the persistent filesystem. The CPU readout is `decision.json`, each arm's `layers.csv`, phase totals, per-operation tables, matched collective arrivals and lane diagrams. See PREREG for interpretation and replay status. The generic queue/spec files are for the team's **local parser check only**. The operator starts this node exclusively through the dedicated controller script.

Local checks use a managed dev-job. `selftest.py` exercises checkpoint reconstruction, corrupt inputs, all eight logical ranks, the three-arm scorer and epoch limits. `check_image.sh` applies each frozen arm in a clean judge image, loads the shortened config through SGLang and checks the real tokenizer/CLI. `smoke.sh` exercises the twelve device markers through an actual local graph and the Nsight reader. `provider_test.sh` uses a disconnected container with fake provider and timer commands. These local checks leave physical eight-rank timing, real-weight loading, live provider stop and GPU billing to the operator run.

