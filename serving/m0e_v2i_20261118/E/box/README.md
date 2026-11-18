# Operator request for a paired eight-H200 profile

**Request one fresh HGX H200 SXM spot node in eu-north1, with eight fully connected GPUs, for up to 120 node-minutes.** The estimated pre-staged run is 80–100 minutes (10.7–13.3 GPU-hours). The hard allocation cap is 16 GPU-hours and less than $48 for GPU compute. B's $1.88/GPU-hour quote would give $20.05–25.07 expected and $30.08 at the cap. It was observed on Nov 18 at 01:41 UTC. Obtain a fresh eight-GPU offer and set a provider-side maximum bid no higher than $2.99/GPU-hour. Storage, staging CPU, network and any independently billed resources need their own quote. The spot node can be preempted. [B's price and stop receipt](../../B/box/RUN_REPORT.md) · [Provider spot markets](https://nebius.com/spot-prices) · [Provider maximum-price option](https://nebius.com/preemptible-vms)

The node needs the full-sized eight-GPU host-memory configuration for the judge's HiCache setting (160 GB configured, eight ranks), Docker with NVIDIA runtime, Python 3.10+, sudo or root for GPU clocks, working NCCL/NVSwitch, and fast local storage. Request the 128-vCPU, approximately 1.6 TB host-memory SKU or larger. Allow at least 1 TB for models, Docker and compiler workspace, plus a durable results volume with at least 100 GB free for both reports and SQLite exports. The results volume must survive a guest poweroff. Use a pre-pulled copy of the pinned image on the node. [Provider H200 configuration](https://nebius.com/prices)

## Stage before renting

The target requires 533,039,771,466 bytes (127 weight shards and eight support files). The draft requires 9,774,969,495 bytes. Total **542,814,740,961 bytes**. At the previous public fetch's measured 273.91 MB/s, transfer alone projects to **33.0 min**. At 100 MB/s it takes 90.5 min, at 1 GB/s it takes 9.0 min. The measured fetch was only 5.461 GB. Hashing, provisioning, image pulls and network variability add time. A cold paid transfer at the historical rate would consume approximately 4.4 GPU-hours before any serving work. [Transfer receipt](../../../../h200/results/m0e_20261116T090449Z/raw_results/50_v2e/fetch/fetcher.log)

On a CPU staging machine with huggingface_hub, prepare a fresh persistent directory using the command below, or mount already verified checkpoints in the same target/ and draft/ layout. The public mirror's 135 selected target entries match the official pinned digests. The script fetches only the sealed files without authentication. The host verifies all 542.8 GB again at the start of the batch. At a CLAIMED 1.5 GB/s effective read+hash this costs about six minutes. Place the model directory on a filesystem that can saturate large sequential reads. No user home directory, credential store or external networking is mounted into the serving containers.

```bash
box=serving/m0e_v2i_20261118/E/box
python3 -B "$box/stage_weights.py" /mnt/weights/muse-e8
```

## Release on the eight-GPU host

T3 obtains Yannic's distinct eight-GPU GO and the template reviews. Retain the price, timestamp, selected maximum bid, instance type, image digest, start attempt, stop fuse readback and idle-policy readback as operator receipts. Both C guests powered off independently of the benchmark. Verify the provider-side stop mechanism while the guest is down and the bounded guest idle setting before releasing the host command. Use the immutable seal delivered with this request. The queue/spec files are for template validation on an isolated copy. The existing team's H200 launcher addresses the held one-GPU node. Run the following entry directly on the newly approved eight-GPU host.

Immediately before the single start request, record release epoch R. Deadline is R+7200, the body ends at R+6600, and the independent stop fuse fires at R+6900. Arm the external fuse before the start. It must operate through provider control even after guest or SSH failure and allow time to confirm STOPPED by R+7200. The detached operator watcher stops the allocation immediately on any job exit or guest loss. On failure, retain the results volume and stop. No second start belongs to this request.

Write a non-secret JSON receipt at an absolute path. All epoch fields are UTC Unix seconds. Example schema, with expressions to be replaced by the operator's actual integers:

```text
{"start_request_epoch": R, "quote_epoch": Q, "deadline_epoch": R+7200,
 "stop_fuse_epoch": R+6900, "usd_per_gpu_hour": PRICE, "provider_max_usd_per_gpu_hour": 2.99,
 "gpu_count": 8, "one_start_per_hour_checked": true,
 "independent_fuse_read_back": true, "bounded_idle_setting_verified": true}
```

Run from the reviewed repository copy. The results parent must exist. The named results directory must be absent. Copy back the complete directory, including the raw traces, after the provider confirms STOPPED. Retain raw databases outside Git.

```bash
box=serving/m0e_v2i_20261118/E/box
bash "$box/run.sh" "$SEAL" --check
bash "$box/run.sh" "$SEAL" /mnt/weights/muse-e8 /mnt/receipts/e8-release.json /mnt/results/m0ee8_20261118_measure
```

The final line is M0EE8 VERDICT PROFILE_READY or INCONCLUSIVE (exit 0), or INVALID (exit 3). Missing final line means incomplete. Collect decision.json, the clock and startup logs for every side, and both trace directories. Each includes request.nsys-rep, request.sqlite, phase.json, measured stream and GPU lanes, per-kernel time and waits, host APIs, phase/floor comparisons, matched collective arrivals and all-device idle gaps. The stock and B traces retain the whole backend request through first streamed completion. The clean samples are unprofiled. [Pre-registration](PREREG.md) · [Readout and next decisions](../REPORT.md)
