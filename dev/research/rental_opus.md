# Renting one H200 SXM for Sunday 2026-10-25: final pick (Opus synthesis)

Written Fri 2026-10-23, 20:55–21:10 UTC. This synthesizes the three slice reports (`rental_opus_vm.md`, `rental_opus_container.md`, `rental_opus_profiling.md`). I re-checked the claims that decide the ranking, ran live availability snapshots, and tried to refute the leading pick. I did not read any `rental_kimi*` file.

**Tags.** All dates are 2026-10-23 unless noted.
- **[V]**: I checked it myself at the URL, or via a public API or `gh`.
- **[V3]**: a third party's first-hand report that I read; the claim is theirs.
- **[Vs]**: verified by a sibling report and not re-checked by me.
- **[I]**: inferred, with the reasoning given.

Prices are USD and exclude VAT. Budget about 19 % German VAT on top for the EU providers **[I]**.

---

## 1. Recommendation

**Primary: Nebius AI Cloud, platform `gpu-h200-sxm`, preset `1gpu-16vcpu-200gb`, image family `ubuntu24.04-cuda13.0`, region eu-north1 (Finland).**
- **Price:** $5.40 per GPU-hour, billed per second.
- **GPU:** H200 SXM.
- **Quota:** the default H200 quota is 32 GPUs in eu-north1, so you don't wait on a quota request.
- **Image:** driver 580.x, with Docker and the NVIDIA Container Toolkit preinstalled.
- **Access:** a VM with sudo.
- **Profiling and stop/start:** a third party ran `ncu --set full` on exactly this SKU and image this month. Stopping the VM keeps the disk, so you can pre-pull the 24 GB image on Saturday and restart on Sunday.
- **Capacity:** it was the only 1x H200 on-demand SKU that Shadeform's feed showed as available on Friday evening.

**Backup: Verda (ex-DataCrunch), `1H200.141S.44V` (1x H200 SXM5), image `24.04.cuda13.0.docker`.**
- **Price:** $5.888/h, prepaid in 10-minute increments.
- **Profiling and clocks:** Verda is the only provider whose docs say ncu counters are open by default (`RmProfilingAdminOnly: 0`). A third party locked clocks at 1980 MHz on a Verda H200.
- **Weaknesses:**
  - The default GPU quota for new accounts isn't published.
  - The 1x size showed **no** availability in any snapshot on Friday evening.
  - Stopping an instance deletes its disk.
- **Fallback size:** 2x at $11.78/h was available.

**Fallback chain for Sunday:**
1. Nebius 1x in eu-north1, then eu-west1.
2. Verda 1x, then Verda 2x.
3. Hyperbolic 1x (US-east).
4. Jarvislabs VM.
5. DigitalOcean 1x (needs a $50 prepayment).
6. Nebius preemptible 1x.

If profiling can't happen at all, use RunPod for timing only, or Modal for ncu without SSH (see §3).

---

## 2. Live availability signals (Friday evening)

| Time (UTC) | Source | What it showed |
|---|---|---|
| 20:57 and 21:03 | Shadeform catalog JSON embedded in https://shadeform.com/directory/instances (HTTP `age` 33 s and 86 s) **[V]** | 1x H200 on-demand: **Nebius `gpu-h200-sxm\|1gpu-16vcpu-200gb` available in `helsinki-finland-3`**, plus Nebius spot. Verda 1x: not available in 2 of 2 regions. **Verda 2x: available in `helsinki-finland-2`**. DigitalOcean 1x/8x: not available. ExcessSupply 1x: not available. Shadeform launches into its own provider accounts, so this is a proxy for direct capacity, not a guarantee **[I]** |
| 20:42 (sibling) | Same feed **[Vs]** | Every 1x on-demand H200 unavailable, Nebius 1x included. Nebius 1x flipped to available within about 15 minutes, so capacity is fluctuating, not absent **[I]** |
| 20:59 | https://app.hyperbolic.ai/gpus (server-rendered) **[V]** | "H200 SXM5 (141GB)" us-east-1 and us-east-2, Virtual Machine, 1–5 min spin-up, Max 1 GPU, **$4.92/GPU/hr**. Radio buttons not disabled |
| 20:40–20:46 | https://getdeploying.com/gpus/nvidia-h200 **[V3]** | **Jarvislabs 1x H200 SXM in stock** (20:40Z). RunPod Secure 1x SXM in stock ($5.29). Lyceum 1x out of stock. Nebius and DigitalOcean "not reported" |
| 20:46 | https://getdeploying.com/verda **[V3]** | Verda 4x on-demand out of stock; only 8x **spot** in stock |
| 20:45 | https://gpuperhour.com/rent/h200-sxm **[V3]** | In stock: RunPod 1x, Lyceum 4x, LeaderGPU 1x. Nothing from Verda or Nebius. The 19:42 snapshot cited by a sibling report still had Verda 4x |

Nebius sells out of capacity in general. Its CFO said "as fast as we bring capacity online, we can sell it", per https://www.fool.com/investing/2026/09/27/nebius-is-raising-the-price-of-its-ai-compute-on-oct-1-here-s-what-that-says-about-the-shortage/ (search snippet, **[V3]**). A third-party analysis put the eu-north1 H200 **spot** average for 8–21 Oct at $1.39, against $5.40 on-demand (https://fourweekmba.com/ai-nebius-b300-spot-hours-averaged-up-to-63-of-list-price/; snippet only, the page returned 403). A spot price at 26 % of on-demand suggests idle H200 capacity in eu-north1 **[I]**.

---

## 3. Ranked table

| # | Provider / product | H200 SXM? | Price, billing | VM / container | ncu counters (evidence) | Driver | Docker / image | SSH | Signup (EU individual) | Sunday availability |
|---|---|---|---|---|---|---|---|---|---|---|
| **1** | **Nebius**: `gpu-h200-sxm` / `1gpu-16vcpu-200gb` (16 vCPU, 200 GiB). eu-north1, eu-west1 | **Yes [V]**: "NVIDIA H200 (Hopper, SXM form factor, 141 GB HBM3e)" (docs.nebius.com/compute/virtual-machines/types). Shadeform lists it as `sxm5` [V] | **$5.40/GPU-h from 1 Oct 2026**; billing unit **1 s**. Stopped VMs aren't charged for compute; disks are [V] (docs.nebius.com/compute/resources/pricing). Network SSD $0.071/GiB per 730 h [V]. Preemptible is spot-priced from $0.79 [V] | KVM VM with the GPU passed through **[I]**. Login is a cloud-init user with NOPASSWD sudo; Nebius refuses `root` and `admin` as login names **[V3]** (BlameGraph `lab/providers/nebius.py`) | **Probable, with a third-party run.** On a Nebius H200 the "kernel basic / full ran in 90 s / 99 s … DRAM figures physical" (BlameGraph PR #18, 2026-10-08/09) **[V3]**. On 2026-10-13, after setting `NVreg_RestrictProfilingToAdminUsers=0`, a non-root user could read counters ("The jail's user can read GPU performance counters on that image", BlameGraph RUNS.md) **[V3]**. No Nebius doc on this [V absence]. Use `sudo ncu` or `docker --cap-add SYS_ADMIN` **[I, NVIDIA mechanism]** | `ubuntu24.04-cuda13.0` = **580.x** and CUDA 13.0, "recommended" for H200; the family "stays fixed" [V] (boot-disk-images page; changelog Sep 28–Oct 4). **580.173** observed on 2026-10-13 **[V3]**. Avoid `ubuntu24.04-cuda12` (570) [V] | "Default boot disk images come with Docker preinstalled" [V]. NVIDIA Container Toolkit, DCGM and the Nebius monitoring agent are preinstalled [V]. ncu install under `/opt/nvidia` on the host **[V3]** | Yes | Sign in with Google, GitHub or Microsoft. Choose individual, add a card; a **$25 first payment** is required [V] (signup and card pages). No ID or phone step documented [V absence]. **Default H200 quota: 32 in eu-north1, 8 in eu-west1, 0 in us-central1** [V] | **Shown available at 20:57 and 21:03 UTC** in helsinki-finland-3 (eu-north1, **[I]** mapping) [V snapshot]. Console has a capacity dashboard [Vs] |
| **2** | **Verda**: `1H200.141S.44V` (44 vCPU, 170 GB). FIN-01/02/03 | **Yes [V]**: "1x H200 SXM5 141GB" (public API https://api.verda.com/v1/instance-types) | **$5.888/h** on-demand, $2.944 spot [V API]. Billed in "**pre-paid 10-minute increments**"; unused time refunded on early termination [V] (pricing-and-billing, updated 2026-10-21). 2x $11.78, 4x $23.55, 8x $47.10 [V API] | Dedicated VM, `ssh root@ip` [Vs] | **Best documented.** "Verda GPU instances are configured by default to allow non-admin users to access NVIDIA GPU hardware performance counters … `RmProfilingAdminOnly: 0`". Applies to current Ubuntu 24/26 images with CUDA 12.9 or newer; ncu and nsys are preinstalled [V] (profile-with-nsight, updated 22.09.2026; release note Sep 2026). No contrary report found [V, search] | Images `24.04.cuda13.0(.docker)` … `26.04.cuda13.4.docker` offered for this SKU [V API]. CUDA 13.x images imply ≥ 580 **[I]**. **580.126** observed on a Verda H200, Oct 2026 **[V3]** (BlameGraph RUNS.md) | `*.docker` image variants [V API] | Yes, root | Email signup and verification, then card top-up [V] (docs.verda.com inference quick start, via search). **Default GPU quota not published**; increases take "about one business day" [V] (quotas page, updated 18.08.2026). A request filed Friday night is likely reviewed Monday **[I]** | **1x: unavailable** in both Shadeform snapshots [V]. gpuperhour lists all Verda H200 sold out [V3]. **2x: available 20:57 and 21:03** [V]. Shutdown keeps billing; a third party notes "Verda deletes the disk on stop" **[V3]** |
| 3 | **Hyperbolic**: on-demand "H200 SXM5 (141GB)" VM, us-east-1/us-east-2 (24 vCPU, 240 GB) | **Yes [V]** (listing label "H200 SXM5") | **$4.92/GPU-h**. "Hourly billing" [V]; whether partial hours round up is not stated [V absence]. Balance must cover 1 h of runtime [V] | "VM here means full bare-metal passthrough" [V] | **Inferred**: "Full SSH root access", so `sudo ncu` should work **[I]**. No provider statement [V absence]. "Built-in GPU monitoring" may hold DCGM profiling resources **[I]** | Not stated ("NVIDIA drivers … preinstalled") [V]. Root can upgrade it **[I]** | "Docker preinstalled" [V] | Yes, root [V] | Card. A one-time $5+ deposit makes you "Pro", which is required for GPUs [V] (billing-payments) | **Listed rentable at 20:59 UTC** [V]. The specs match DigitalOcean's H200 droplet, so it is possibly resold DO capacity **[Vs/I]** |
| 4 | **Jarvislabs**: H200 SXM VM (28 vCPU, 300 GB) | **Yes [V]**: "Jarvislabs runs H200 SXM" (blog, updated 2026-10-20) | **$4.59/h**, billed **per minute**, "No minimum rental period", $10 minimum credit [V] (jarvislabs.ai/vm, pricing) | VM: "Take root with sudo", "patch the kernel, load your own modules" [V] | **Inferred** (root VM) **[I]**. No statement found | Not published ("GPU drivers are ready") [V]. Root can install 580.159.03 **[I]** | "Your own daemon at your own version" [V] | Yes, as `cloud@ip` [V] | Card via Stripe, $10 minimum [V] | **1x in stock at 20:40Z** [V3 getdeploying]. FAQ says servers are in India [Vs]; latency doesn't matter |
| 5 | **DigitalOcean**: GPU Droplet `gpu-h200x1-141gb` (NYC2, ATL1) | **Yes** (HGX H200; Shadeform `sxm5`) [Vs/V] | **$4.47/h**, per second, 5-minute minimum [Vs] | VM, root **[I]** | **Inferred** (root VM). The image runs `dcgm-exporter`, so pause DCGM profiling first **[I]** | AI/ML image: `nvidia-driver-pinning-580`, `cuda-toolkit-13-1`, `nvidia-container-toolkit 1.19.1-1` [V] (recommended-gpu-setup, last verified 24 Aug 2026) | Container toolkit yes; Docker not listed, so install it **[I]** | Yes | **New teams are Tier 1 = 0 GPU Droplets.** A $50 one-time prepayment moves you to Tier 2 = 1 GPU Droplet and unlocks the limit "immediately" [V] (resource-limits and view-resource-limits, verified 30 Sep 2026). Account review risk [Vs] | Not available in either Shadeform snapshot [V]. Direct capacity unknown |

**Last resorts, outside the top 5:**
- **Modal** (`gpu="H200"`, $0.001261/s ≈ $4.54/h, driver 610.57.04 [V]).
  - ncu counters are proven only on B200: KernelBot's hosted NCU doc says "no additional container privileges", PR merged 2026-09-18 **[V]**. On H200 it is **[I]**.
  - No SSH, Docker, `--ipc=host` or clock lock [Vs].
  - Use it only if every VM option fails and you still want ncu.
- **RunPod Secure** 1x H200 SXM ($5.29/h, in stock [V3]). Pods are unprivileged, so there is no ncu [Vs]. Timing only.

---

## 4. Trying to refute the pick (what I checked)

| Attack | Result |
|---|---|
| "ncu is blocked on Nebius VMs" (as Lambda's staff said of Lambda) | No report found (GitHub issue/PR search for "nebius ncu" and "nebius ERR_NVGPUCTRPERM", plus web search) **[V]**. Positive evidence: BlameGraph, the same SKU and the same `ubuntu24.04-cuda13.0` image, ran ncu basic and full on 2026-10-08 and opened counters to non-root on 2026-10-13 **[V3]**. Residual risk: that run doesn't say whether it used sudo or the modprobe path first. Either is available to you on a sudo VM **[I]** |
| "No Nebius capacity on Sunday" | Can't be ruled out. Nebius sells out generally **[V3]**, and the 20:42 snapshot showed 1x unavailable **[Vs]**, but 20:57 and 21:03 showed it available **[V]**. Hedges: eu-west1 has a separate quota of 8 [V]; a stopped, pre-pulled VM only needs capacity to restart **[I]**; the Verda, Hyperbolic and Jarvislabs fallbacks have independent pools **[I]** |
| "New-account verification delay" | Nebius docs list no ID, phone or manual review for individuals [V absence]. The only gate is the $25 card payment [V]. Not proof that fraud screening never triggers **[I]** |
| "Quota is 0 for new tenants" | Holds only for **us-central1**: B200/H200 default 0 for tenants created after 1 Dec 2025 (changelog; search snippet) **[V3]**. The quotas page today shows 32 in eu-north1 and 8 in eu-west1 [V]. Use eu-north1 or eu-west1 |
| "Driver isn't 580" | `ubuntu24.04-cuda13.0` = 580.x and fixed [V]; 580.173 observed **[V3]**. The judge runs 580.159.03, the same branch with a different patch level. Kernel timing differences should be negligible **[I]** |
| "DCGM or the monitoring agent will grab the counters" | DCGM and the Nebius monitoring agent are preinstalled [V]. ncu ran on this image anyway **[V3]**. If ncu reports "driver resource was unavailable", run `sudo dcgmi profile --pause` [Vs] |
| "Verda is strictly better" | Verda wins on documentation (counters open, root, clocks locked by a third party **[V3]**). It loses for **this Sunday** on unpublished quota, 1x unavailable all evening, coarser billing, and the disk deleted on stop. So it is the backup, not the primary |

---

## 5. Step list for the primary (Nebius)

### Friday night / Saturday (no GPU time)
1. **Account.** Go to https://console.nebius.com, sign in with Google or GitHub, choose **Individual**, country Germany, add a card, and accept the $25 first payment [V]. Expect VAT on invoices **[I]**.
2. **Quota and capacity.**
   - In Administration → Limits → Quotas, confirm "NVIDIA H200 GPUs for regular VMs" is 32 in eu-north1 and 8 in eu-west1 [V defaults].
   - Open the capacity dashboard for `gpu-h200-sxm` / `1gpu-16vcpu-200gb` [Vs].
3. **SSH key.** Create a key without a passphrase so an agent can drive it:
   ```
   ssh-keygen -t ed25519 -N '' -f ~/.ssh/okc_h200
   ```
4. **CLI.**
   - Install the `nebius` CLI from docs.nebius.com/cli. The install-script URL changed in early October [V changelog], so take it from the docs.
   - Run `nebius profile create` **[V3]**.
   - Get the subnet: `nebius vpc subnet list` (the project's default subnet) **[V3]**.
5. **Docker Hub.** Create a personal access token. Anonymous pulls are capped at 100 per 6 h per IP, and cloud NAT IPs are shared, so a token is a cheap hedge [V docs.docker.com/docker-hub/usage/pulls].
6. **Optional but recommended: a 15–20 minute rehearsal on Saturday** (≈ $1.35–1.80). It turns every [I] about ncu and clocks into a fact and pre-pulls the image.
   1. Create the VM (command below), run the Sunday checks in steps 2–5, start the `docker pull`, and wait for it to finish.
   2. Then **stop** the VM from the CLI or console, not from inside. "Powering off from inside does not end billing on Nebius" **[V3]**.
   3. While stopped there is no compute charge; the disk costs about $0.024/h for 250 GiB [V price × I size].
   4. Restarting needs free capacity **[I]**. If the start fails on Sunday, create a fresh VM.

**Create command.** This is the CLI call BlameGraph uses for this SKU **[V3]**. The disk is 250 GiB (24 GB compressed image + extraction + work; **[I]**).
```bash
SUBNET=$(nebius vpc subnet list --format json | jq -r '.items[0].metadata.id')     # [I] jq path per BlameGraph's parser
cat > /tmp/ci.yaml <<EOF
#cloud-config
users:
  - name: okc
    sudo: ALL=(ALL) NOPASSWD:ALL
    shell: /bin/bash
    ssh_authorized_keys:
      - $(cat ~/.ssh/okc_h200.pub)
EOF
nebius compute instance create --name okc-h200 \
  --resources-platform gpu-h200-sxm --resources-preset 1gpu-16vcpu-200gb \
  --boot-disk-managed-disk-name okc-h200-boot --boot-disk-managed-disk-type network_ssd \
  --boot-disk-managed-disk-size-gibibytes 250 \
  --boot-disk-managed-disk-source-image-family-image-family ubuntu24.04-cuda13.0 \
  --boot-disk-attach-mode READ_WRITE \
  --network-interfaces "[{\"name\":\"eth0\",\"ip_address\":{},\"public_ip_address\":{},\"subnet_id\":\"$SUBNET\"}]" \
  --cloud-init-user-data "$(cat /tmp/ci.yaml)"
```
The region comes from the CLI profile and project. Use an eu-north1 project; if eu-north1 has no capacity, use an eu-west1 project **[I]**. The console works too: Compute → Create VM with the same platform, preset and image.

### Sunday
1. **Launch** the VM: `nebius compute instance start <id>` if you rehearsed, otherwise the create command. Get the public IP from the console or `nebius compute instance list` **[I]**. Then `ssh -i ~/.ssh/okc_h200 okc@<ip>`.
2. **Check the part and driver** (1 min). Cancel if wrong.
   ```bash
   nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm,memory.total --format=csv
   ```
   Expect `NVIDIA H200`, 580.x, 700 W, 1980 MHz and about 141 GB. NVL would show 600 W. **[I/Vs]**
   ```bash
   nvidia-smi conf-compute -f 2>/dev/null                    # CC must be off (CC disables counters) [Vs]
   grep RmProfilingAdminOnly /proc/driver/nvidia/params      # 1 is expected on Nebius [I]; fine, we use sudo / cap-add
   systemctl list-units | grep -iE 'dcgm|hostengine'         # if present and ncu later fails: sudo dcgmi profile --pause [Vs]
   ```
3. **Start the image pull in the background** (skip if pre-pulled). It's 23.87 GB compressed for amd64, pushed 2026-10-15 [V Docker Hub API]. Expect very roughly 5–15 min including extraction **[I]**.
   ```bash
   echo "$DOCKERHUB_TOKEN" | sudo docker login -u <user> --password-stdin
   nohup sudo docker pull lmsysorg/sglang:dev-muse-spark-open > ~/pull.log 2>&1 &
   ```
4. **Run cheap probes on the host while it pulls.** The host has CUDA 13.0, ncu under `/opt/nvidia` **[V3]** and python3 **[I]**.
   1. Lock clocks to the judge's SM clock. Root on a passthrough VM should be allowed **[I]**; ncu's own base-clock lock worked there **[V3]**.
      ```bash
      sudo nvidia-smi -pm 1 && sudo nvidia-smi -lgc 1980,1980 && nvidia-smi --query-gpu=clocks.sm --format=csv
      ```
   2. Copy the repo over: `rsync -a` it to `~/okc`.
   3. Run the host probes:
      ```bash
      python3 h200/env_probe.py --section host --out h200/results/<stamp>/env_host.json --lock-clocks
      ```
      The script is stdlib only [V local file].
5. **Enable ncu inside the container** (no host change needed):
   ```bash
   sudo docker run -d --name okc --gpus all --ipc=host --cap-add SYS_ADMIN -v ~/okc:/work -w /work \
     lmsysorg/sglang:dev-muse-spark-open sleep infinity
   sudo docker exec okc python3 h200/env_probe.py --section container --out h200/results/<stamp>/env_container.json --smoke-ncu --smoke-nsys
   ```
   - `--cap-add SYS_ADMIN` is NVIDIA's container recipe; the driver checks `capable(CAP_SYS_ADMIN)` [Vs].
   - If ncu still reports ERR_NVGPUCTRPERM, retry with `--privileged`.
   - **Grep the output: ncu can exit 0 on ERR_NVGPUCTRPERM** [Vs].
   - Host-wide alternative **[V3 BlameGraph vm-setup.sh; I for reboot]**:
     ```bash
     echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/okc-prof.conf
     sudo update-initramfs -u && sudo reboot
     ```
     Then re-lock the clocks after the reboot.
   - Always pass `--clock-control none`. The image's ncu 2025.3 defaults to base clocks [Vs]. `h200/ncu.sh` already defaults to `--clock none` [V local file].
6. **Run the batch** with the checkpointed runner:
   ```bash
   sudo docker exec okc python h200/run_all.py --budget 50m --stamp <stamp>
   ```
   It is resumable with the same `--stamp`; `touch .../STOP` stops it [V local file]. Pull `h200/results/` back with `rsync` before you finish.
7. **End billing.**
   - **Delete** to end everything: `nebius compute instance delete <id>` [V3].
   - Or **stop** to keep the pre-pulled disk for the later blocks (Tue 10-27, Sat 10-31, Tue 11-03). That costs about $0.58/day for 250 GiB [V price × I], and the stopped VM still counts against quota [V].
   - Don't shut down from inside the VM [V3].

### Expected cost (Nebius, before VAT)

| Scenario | GPU | Disk 250 GiB | Total | ≈ incl. 19 % VAT [I] |
|---|---|---|---|---|
| 1 h on Sunday | $5.40 | $0.02 | **$5.42** | ≈ $6.45 |
| 2 h on Sunday | $10.80 | $0.05 | **$10.85** | ≈ $12.91 |
| Optional Saturday rehearsal (20 min) + disk stopped ~24 h | $1.80 | $0.58 | $2.38 | ≈ $2.83 |
| 2 h + rehearsal | | | **≈ $13.2** | ≈ $15.7 |

The H200 line is the only item on Nebius's price sheet, so vCPU and RAM are assumed bundled. That's not stated. Treat it as **[I]** and check the console price calculator before launching. The $25 first payment is a prepayment, not extra cost [V/I].

---

## 6. Backup step list (Verda), in short
1. **Tonight:** sign up at console.verda.com, verify your email, and top up about $30 by card.
   - Add the SSH key.
   - **Open Account settings → Quotas.** If GPUs < 1 (or < 2 for the 2x fallback), file the increase now [V quota page]. Expect a Monday review, which helps the Tuesday block **[I]**.
2. **Sunday:**
   1. Deploy Instance → On-demand → H200 1x (2x if 1x is greyed out), OS `24.04.cuda13.0.docker`, volume of 250 GB or more, your key [V API image list].
   2. `ssh root@<ip>`. `grep RmProfilingAdminOnly /proc/driver/nvidia/params` should print 0 [V].
   3. Lock clocks with `nvidia-smi -lgc 1980,1980`; this worked on a Verda H200 **[V3]**.
   4. Pull the image and run it as in §5. `--cap-add SYS_ADMIN` is harmless here.
   5. On a 2x box, pin with `CUDA_VISIBLE_DEVICES=0` **[I]**.
   6. **Delete** when done. Shutdown keeps billing [Vs], and stop deletes the disk [V3].
3. **Cost:** 1 h ≈ $5.89, 2 h ≈ $11.78. 2x: 1 h ≈ $11.78, 2 h ≈ $23.55 [V API].

---

## 7. Evidence log (what I checked myself, 2026-10-23)

**Nebius**
- https://docs.nebius.com/compute/resources/pricing: H200 $5.40 from 1 Oct 2026 ($4.50 before); billing unit 1 s; stopped VMs not charged for compute; preemptible spot from $0.79 since 8 Oct; Network SSD $0.071/GiB per 730 h [V]
- https://docs.nebius.com/compute/storage/boot-disk-images: `ubuntu24.04-cuda13.0` = 580.x / CUDA 13.0, recommended for `gpu-h200-sxm`; `cuda12` = 570.x; NVIDIA Container Toolkit, DCGM and monitoring agent included [V]
- https://docs.nebius.com/compute/virtual-machines/docker-subnet-conflict: "default boot disk images come with Docker preinstalled" [V]
- https://docs.nebius.com/compute/virtual-machines/types: `gpu-h200-sxm` = H200 SXM 141 GB; `1gpu-16vcpu-200gb` in eu-north1, eu-west1, us-central1, eu-north2 [V]
- https://docs.nebius.com/compute/resources/quotas-limits: H200 for regular VMs 32 (eu-north1), 8 (eu-west1), 0 (us-central1); quota counts stopped VMs [V]
- https://docs.nebius.com/signup-billing/sign-up and https://docs.nebius.com/signup-billing/payments/card: Google, GitHub or Microsoft sign-in; individual card path; $25 first payment; no ID or phone step described; failed charge suspends the account [V]
- https://docs.nebius.com/changelog: `ubuntu24.04-cuda13.0` stays fixed, `cuda13-latest` tracks the newest driver (Sep 28–Oct 4); price change 1 Oct; spot pricing 8 Oct; CLI install script moved [V]
- https://nebius.com/prices: $5.40 on-demand; spot from $0.79; "All prices are shown without any applicable taxes, including VAT" [V]
- https://github.com/AdvayMonga/BlameGraph:
  - PR #18 (merged 2026-10-09): ncu basic and full on a Nebius H200 [V3]
  - `RUNS.md`: Nebius H200 driver 580.173 (2026-10-13); counters readable by non-root after the modprobe option; Verda H200 clocks locked 1980 MHz (2026-10-04); Verda driver 580.126; "Verda deletes the disk on stop (use Nebius)" [V3]
  - `lab/providers/nebius.py`: create command, cloud-init user, "Nebius refuses root and admin" [V3]
  - `lab/vm-setup.sh`: counter-opening and clock-lock recipe [V3]
  - `lab/README.md`: "powering off from inside does not end billing on Nebius" [V3]

**Verda**
- https://api.verda.com/v1/instance-types (public JSON): `1H200.141S.44V` "1x H200 SXM5 141GB", 5.888/h, spot 2.944; 2x 11.78, 4x 23.55, 8x 47.10; OS list includes `24.04.cuda13.0.docker` through `26.04.cuda13.4.docker` [V]. Availability endpoints need auth (401) [V]
- https://docs.verda.com/cpu-and-gpu-instances/profile-with-nsight/ (updated 22.09.2026): counters open to non-admins by default, `RmProfilingAdminOnly: 0`; current Ubuntu 24/26 images with CUDA ≥ 12.9; ncu and nsys preinstalled [V]
- https://docs.verda.com/welcome-to-verda/release-notes/: Aug 2026 Quotas page (reviews "within one business day"); Sep 2026 "Non-root GPU profiling on instances" [V]
- https://docs.verda.com/welcome-to-verda/quotas/ (updated 18.08.2026): defaults not listed [V]
- https://docs.verda.com/welcome-to-verda/pricing-and-billing/ (updated 2026-10-21): prepaid 10-minute increments; usage capped by balance; zero balance deletes volumes (restorable for 96 h) [V]
- https://verda.com/pricing: 1x H200 SXM5 $5.888 on-demand, $2.944 spot; no VAT statement [V]

**Others**
- https://app.hyperbolic.ai/gpus (20:59 UTC): H200 SXM5 1x VM us-east-1/2, $4.92 [V]. https://hyperbolic.ai/docs/on-demand/overview: bare-metal passthrough VM, full SSH root, drivers and Docker preinstalled, hourly billing, $5+ to start [V]. https://hyperbolic.ai/docs/general/billing-payments: $5 deposit to Pro is required for GPUs; balance must cover 1 h [V]
- https://jarvislabs.ai/vm, https://jarvislabs.ai/pricing, https://jarvislabs.ai/blog/h200-price (updated 2026-10-20): H200 SXM, $4.59/h, per minute, root via sudo, own Docker daemon, kernel modules allowed [V]. https://docs.jarvislabs.ai/vm/: user `cloud` [V]
- https://docs.digitalocean.com/platform/resource-limits/ and https://docs.digitalocean.com/platform/teams/how-to/view-resource-limits/ (verified 30 Sep 2026): Tier 1 = 0 GPU Droplets, Tier 2 = 1; $50 prepayment unlocks it "immediately" [V]. https://docs.digitalocean.com/products/droplets/getting-started/recommended-gpu-setup/ (24 Aug 2026): 580 pin, CUDA 13.1, toolkit 1.19.1, dcgm-exporter [V]
- https://modal.com/pricing: H200 SXM $0.001261/s; Starter $30/month credits [V]. https://modal.com/docs/guide/cuda: driver 610.57.04, CUDA 13.3 [V]. https://github.com/gpu-mode/kernelbot `docs/hosted-ncu-profiling.md`: counters on Modal B200 with "no additional container privileges", PR #530 merged 2026-09-18 [V]
- https://shadeform.com/directory/instances (embedded JSON, 20:57 and 21:03 UTC): availability per SKU as in §2 [V]
- https://getdeploying.com/gpus/nvidia-h200 and https://getdeploying.com/verda (checked 20:40–20:46Z); https://gpuperhour.com/rent/h200-sxm (20:45 UTC) [V3]
- https://hub.docker.com/v2/repositories/lmsysorg/sglang/tags/dev-muse-spark-open: amd64 23,866,593,205 bytes compressed, pushed 2026-10-15 [V]
- https://docs.docker.com/docker-hub/usage/pulls/: 100 pulls per 6 h unauthenticated, 200 authenticated (per manifest) [V]

**From sibling reports, not re-checked** [Vs]:
- NVIDIA's ERR_NVGPUCTRPERM page and the CAP_SYS_ADMIN check in the open kernel module source.
- ncu 2025.3 defaults to base clocks (the default became boost in 2026.1).
- ncu can exit 0 on a permission error.
- DCGM pause.
- RunPod pods are unprivileged.
- Verda root login and "Shutdown instances continue to charge".
- DigitalOcean $4.47 per second with a 5-minute minimum.

---

## 8. Caveats
- Every availability signal is a Friday-evening snapshot, and capacity moved within 15 minutes. Recheck Saturday and Sunday morning: Nebius capacity dashboard, Verda console, Hyperbolic listing.
- Clock locking (`-lgc`) on Nebius and the non-Verda VMs is **[I]**. If it is refused, rely on boost and record `nvidia-smi -q -d CLOCK,PERFORMANCE` throttle reasons alongside every timing.
- A 1x VM shares an 8-GPU HGX host with other tenants. Single-GPU kernels shouldn't see them, but thermals could affect sustained boost **[I]**.
- Exact VAT handling wasn't verified for any provider.
- No provider was signed up for, paid or launched in this research.
