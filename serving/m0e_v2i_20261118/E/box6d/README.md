# Cold six-layer H200 profile · PC operator

This packet captures one 74,160-token first turn for E, then B, on eight real ranks. It runs the two short E replay probes immediately after E's capture. Stock runs last when the measured remaining time admits it. The trial is released only after Opus reviews the exact seal and T3's operator checks spot capacity, price and hourly spacing.

This release covers one additional Start attempt before 21:00 UTC on November 18, 2026, subject to the shared one-hour interval.

## Operator on this PC

Keep this PC powered, awake, connected, and its user systemd manager running until the stop and deletion receipts arrive. The guest has a dynamic public IPv4 address. The PC reaches that address by SSH and calls Nebius directly with the operator's existing CLI profiles. The timer and stop service are enabled files under `~/.config/systemd/user`. The timer is active at release. Linger starts the user manager at boot, the persistent calendar timer catches a missed deadline, and the enabled stop service also starts cleanup on boot if a run was interrupted before its deadline. Loss of power or networking on this PC can delay a stop. Keep an independent operator watch on the provider state.

In the existing authorized operator account, set the provider project, tenant, eu-north1 subnet and two profile **names**. The provision profile needs create/list/delete for the dedicated instance, boot disk, data disk and pricing policy. The control profile needs read and power authority on the new instance. The public key associated with `SSH_KEY` is installed for guest user `okc`. The private key stays on this PC. Use a new absolute `CONTROL_DIR` on persistent PC storage with room for the reports and their later SQLite exports. The scripts use the absolute Nebius binary, an explicit profile, the existing user manager and `sudo -n` on the guest. Never transfer local configuration or credentials.

```bash
box=$(realpath serving/m0e_v2i_20261118/E/box6d)
export TENANT='<approved tenant ID>' PROJECT='<eu-north1 project ID>' SUBNET='<project subnet ID>'
export PROVISION_PROFILE='<approved provisioning profile>' CONTROL_PROFILE='<approved power profile>'
export CONTROL_DIR="$PWD/h200/results/m0ee6d_20261118_measure"
export SSH_KEY=/home/yannic/.ssh/okc_h200
export NEBIUS=/home/yannic/.nebius/bin/nebius
SEAL='<reviewed MD5 of SEALED.md5 from the handoff>'
bash "$box/run.sh" "$SEAL" --check
bash "$box/provision.sh"
```

Provisioning creates one **stopped** `gpu-h200-sxm / 8gpu-128vcpu-1600gb` spot instance with recovery FAIL and preemption STOP, a dedicated $2.140/GPU-hour maximum policy, dynamic public NIC, 500 GiB network SSD boot disk and 250 GiB empty network SSD data disk. The boot disk uses pinned `computeimage-e00jhg7b67qwxawyqa` (Ubuntu 24.04 CUDA 13.0). Cloud-init mounts the recorded data disk at `/mnt/muse6`. The judge container is `lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f` for linux/amd64. Each fresh ID and name goes in `owned.json`. The public IP belongs to this instance. The held one-GPU instance, disk and queue stay separate.

T3's operator verifies the global one-start-per-hour interval, keeps the existing one-GPU hold armed, checks the fresh guest bootstrap and confirms there is no idle-shutdown automation targeting this new instance. Before release, the operator must be in a position to watch the PC through STOPPED. From a persistent login or tmux session:

```bash
HOUR_AND_IDLE_CHECKED=yes bash "$box/operator.sh" "$SEAL"
```

The release first exercises the PC user-systemd timer and stop/readback/delete path with a dry-run provider. A read-only call from the same user service then checks STOPPED on the freshly provisioned real ID using the selected control profile. The live release installs a separate timer for the recorded instance, reads back its fire time and service command, and records the pre-start price, capacity and UTC epochs. The sole Start API call follows the armed fuse. The controller requires SSH, Docker and the dedicated data mount by R+600 s. A transport timeout consumes the start attempt. Every failure keeps its receipt. If provisioning completed but no release was claimed, `bash "$box/provision.sh" --cleanup` removes those dedicated resources after confirming the instance is stopped. If a released stop/delete call loses transport, re-enter only `bash "$box/provider-stop.sh" "$CONTROL_DIR"` and watch the provider state; never repeat Start. [Provider inventory and checked CLI options](../OPS_PREP_8GPU.md)

## Data path

The PC sends every path in SEALED.md5, including the compiled archive and tokenizer files that normal Git file discovery ignores. Use the full manifest for handoffs. The guest begins its single pinned judge-image pull before packet upload, records its actual start and completion epochs, and fetches the selected public tensor ranges as soon as the packet arrives. The range plan covers 141 tensors across 19 shards. It transfers 72,102,831,568 bytes including the original headers of wholly selected shards. Eight shard workers use up to two bounded HTTP reads per shard. Each response must match the pinned upstream content address, inclusive offsets and total length. The ordered writer checks SHA-256 in memory against the sealed digest as it writes. For whole shards this is the upstream LFS digest. The partial-range pins come from a separate read of the public immutable revision on this PC. A successful transfer atomically publishes the trimmed model, index and receipt. The guest checks that small receipt before launch. [Range pins](ranges.json)

The 22,159,321-byte cache contains 3 WGS libraries, 24 SGLang native libraries and 118 Triton cubins, including all 12 layer markers and stock attention/scheduler metadata. A fresh extraction produced cache hits for all 145 binaries tested in the pinned image. CUDA graphs and NCCL communicators are created on the live ranks. Driver-dependent initialization, runtime-selected code and data-dependent autotuning can still take time. Each attempted arm records new and resized cache binaries. The cache is extracted into `/mnt/muse6/compile` and mounted as `/compile` in each arm. The containers have identical paths and share the warmed runtime cache. Node builds use `MAX_JOBS=12`. The three arm source trees remain isolated. Every server completes its own disjoint warm request before Nsight captures the measured request. The E replay runs on its already-warm server. [Compiled cache inventory](cache-inventory.json)

## Time and billing

Let R be the PC release UTC epoch recorded before the only Start attempt. The policy requires **0 < live price ≤ $2.140/GPU-hour**, below the approved $3 limit. The body ends at **R+1,500 s**, the PC timer calls the stop path at **R+1,800 s**, and STOPPED must be confirmed by **R+2,100 s**. These are Unix epoch offsets, resolved to absolute values in `release.json` before Start. The maximum is 35 billed node-minutes, 4⅔ GPU-hours and $9.9867 of compute at the bid. Provider billing determines actual usage. Disk/IP costs are separate and are reduced by immediate deletion.

| Phase from R | Expected minutes (CLAIMED) | Basis |
|---|---:|---|
| Start, OS, public SSH, fresh data mount | 2–4 | Prior one-GPU Start took 54 s; eight-GPU boot is unmeasured |
| PC packet upload | 0.2–1 | Weights are fetched at the node; upload is the compiled payload, metadata and scripts |
| Cold checkpoint fetch | 4.4–8 | 72.10 GB at 150–274 MB/s; 12.0 min at 100 MB/s |
| Cold judge image pull and unpack | 5–10 | Approximately 24 GB compressed; overlaps weight fetch and cache install |
| Cache installation | 0.1–0.5 | Archive checksum and unpack once, alongside downloads |
| E self-warm, capture, two extra requests and report close | 2.5–5 | Includes residual device-specific first-use costs; replay allowance at most 40 s |
| E replay time within preceding row | 0.1–0.5 | Two additional requests after capture, 20 s limit each |
| B self-warm, capture and report close | 2–4 | Reuses the same compiler cache |
| Optional stock | 3–5 | Admission uses actual E/B launch times; minimum remaining time is 4 min 45 s |
| Final off-node copy, stop and STOPPED readback | 0.5–3 | Live copies can overlap the next arm; one-GPU provider stop previously took 42 s |
| Resource deletion and absence readback | Up to 5 after STOPPED | Starts immediately upon confirmation; GPU billing should already have stopped |

With overlapping download phases the projected E+B body is about 12–24 minutes. Slow range service, disk/image unpack, JIT misses and Nsight report size can exhaust the 25-minute body or copy window. Incomplete mandatory evidence yields INVALID. Stock's recorded budget skip preserves a valid E/B readout. The estimates are planning assumptions. [Historical transfer basis](../CHEAP_PROFILE.md) · [Cold image size](../../../../h200/PROVIDER_NOTES.md) · [One-GPU timings](../../B/box/RUN_REPORT.md)

## Results and closure

Fresh guest results are in `/mnt/muse6/results/m0ee6b_20261118_measure`. The PC mirrors the required reports to `$CONTROL_DIR/raw/` before stopping. Normal completion or failure starts a provider stop immediately; the armed PC timer independently enters the same stop and cleanup path. After confirmed STOPPED, a separate cleanup process stops, disables and removes both units, reloads the manager and verifies their absence. It then deletes only the recorded instance, both disks and the dedicated pricing policy and proves each ID absent by a successful provider inventory. Cleanup is due within 300 seconds after STOPPED. Retain the stop, cleanup, release and provider billing receipts on this PC.

Export and score on CPU after closure. Use a fresh analysis directory. This is a heavy local analysis; check slots and available memory and wait for the managed job.

```bash
dev-job slots
free -g
job=$(dev-job new muse6b-offline)
dev-job run --job "$job" -- taskset -c 6,7,14,15 nice -n 19 ionice -c3 \
  bash "$box/offline.sh" "$SEAL" "$CONTROL_DIR/raw" "$CONTROL_DIR/analysis" "$CONTROL_DIR"
dev-job finish "$job"
```

The analysis contains the E/B layer verdict, stock disposition, individual rank timings, kernel and gap tables, matched collectives and lane diagrams. `CAPTURES_DURABLE` denotes completed guest collection. The PC scorer gates the evidence, STOPPED and deletion receipts. The queue descriptor is supplied for the team's check-only parser. Use the dedicated PC operator for live release. [Decision rules](PREREG.md) · [Local verification](LOCAL_CHECKS.md)

