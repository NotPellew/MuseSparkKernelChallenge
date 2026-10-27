# One H200 SXM for 1–2 h on Sunday 2026-10-25: VM / bare-metal clouds with root

Slice: VM and bare-metal GPU clouds where you get root, plus the hyperscalers. Researched Friday 2026-10-23, roughly 20:00–21:00 UTC. Every claim below carries a tag:
**[V]** means I checked it on the cited page on 2026-10-23. **[I]** means I inferred it, and the reasoning is given. Prices are USD and exclude VAT unless stated. A German individual should expect about 19 % VAT on top at Nebius, Verda and DigitalOcean **[I]**: B2C electronic-services rules apply, and Nebius states its prices exclude VAT.

## Bottom line

- **Primary: Nebius AI Cloud, `gpu-h200-sxm` / `1gpu-16vcpu-200gb` VM, $5.40/GPU-h, billed per second.** It has the most verified boxes of any option: an SXM part, an image with the 580.x driver, Docker and the NVIDIA Container Toolkit preinstalled, a default H200 quota of 32 (eu-north1) or 8 (eu-west1) so no quota ticket is needed, individual card signup in minutes, and sudo on a passthrough VM. ncu access itself is **[I]**, supported by a third-party log from 9 Oct 2026 of `ncu` basic and full runs on a Nebius H200.
- **Backup: Verda (ex-DataCrunch), `1H200.141S.44V` VM, $5.888/h, prepaid in 10-minute steps.** Verda is the only provider whose docs explicitly say ncu works out of the box (`RmProfilingAdminOnly: 0` on current images). It logs you in as root over SSH, is EU-based (Helsinki), and offers an Ubuntu 24.04 + CUDA 13.x + Docker image. The risks: the default GPU quota for new accounts isn't published (raising it takes about one business day), and the 1x size looked out of stock in Friday-evening snapshots. The 2x size at $11.78/h is a sensible fallback.
- **Third option: Hyperbolic, "H200 SXM5 (141GB)" 1x VM in us-east-1/us-east-2, $4.92/GPU-h.** Its public listing showed this as rentable on Friday evening. Signup is a $5 deposit, you get root, and Docker is preinstalled. The driver version is unknown and billing is "hourly". The spec matches DigitalOcean's H200 droplet exactly, so it is probably resold DO capacity **[I]**.
- **DigitalOcean direct (1x HGX H200, $4.47/h, per second, driver 580.173.02)** is viable only after a **$50 prepayment**, which lifts a new team from Tier 1 (0 GPU Droplets) to Tier 2 (1 GPU Droplet). Account review at signup is a known risk.
- **Disqualified for this weekend:** AWS p5e/p5en, Google A3 Ultra and Azure ND H200 v5 sell H200 only as 8-GPU VMs, at $7–11/GPU-h. New accounts start with zero GPU quota, and A3 Ultra is reservation-led. Also out: Lambda (no H200 on-demand instances), CoreWeave, Crusoe, OVHcloud, Hyperstack, Genesis and Denvr (8-GPU only or sales-led), Scaleway and Vultr (no H200), Voltage Park (H100 only) and Hot Aisle (AMD only).
- **Biggest risk is capacity, not features.** A snapshot of Shadeform's marketplace data (Fri 20:42 UTC) showed 1x on-demand H200 **unavailable** at Nebius, Verda and DO through Shadeform's own accounts. Nebius preemptible 1x (Helsinki) and Verda 4x (Finland) were available. **Sign up at Nebius and Verda today, and at Hyperbolic as well; it costs $5–25 of credit each.** Check capacity Saturday and again on Sunday morning.

## Ranked table

| # | Provider / product | GPU variant | Price, billing | VM / container | ncu counter access | Driver | Docker / image | SSH | Signup friction | Availability notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Nebius AI Cloud**, Compute VM, platform `gpu-h200-sxm`, preset `1gpu-16vcpu-200gb` (16 vCPU, 200 GiB RAM) | "NVIDIA H200 NVLink with Intel Sapphire Rapids". The platform id is `-sxm`, and Shadeform's feed lists it as `sxm5` **[V]** | $5.40/GPU-h on-demand since 1 Oct 2026 (was $4.50), with GPU, vCPU and RAM billed together. Billing unit is **1 s**. Stopped VMs aren't charged for compute. Preemptible spot starts at $0.79 and changes every 15 min **[V]**. 2 h ≈ **$10.80** + disk + VAT ≈ $13 **[I]** | KVM VM with the full GPU passed through **[I]**, sudo user via cloud-init **[V]** | **[I]** sudo on a passthrough VM gives counter access (NVIDIA: sudo or CAP_SYS_ADMIN). Third-party log of `ncu` "kernel basic and full" runs on a Nebius H200, 9 Oct 2026 **[V]**. Default `RmProfilingAdminOnly` isn't documented, so assume 1 and use `sudo ncu` or `--cap-add SYS_ADMIN` | Image `ubuntu24.04-cuda13.0`: **580.x**, CUDA 13.0. `ubuntu24.04-cuda13-latest`: latest driver **[V]**. Exact 580 patch level not published | Docker preinstalled on the default images, plus NVIDIA Container Toolkit, DCGM and NCCL **[V]**. Can also run "containers over VMs" from public registries **[V]** | Yes **[V]** | Sign in with Google, GitHub or Microsoft. Choose "individual", add a card; the first $25 charge is credited to your balance **[V]**. Default H200 quota is **32 in eu-north1, 8 in eu-west1**, 0 in us-central1 **[V]**. Free trial suspended since 13 Jul 2026, which doesn't matter for paid use **[V]** | Regions: eu-north1 (Finland), eu-west1 (Paris), us-central1. The console has a capacity dashboard **[V]**. Shadeform snapshot showed 1x on-demand unavailable through Shadeform and preemptible 1x available in Helsinki **[V, snapshot]** |
| 2 | **Verda (DataCrunch)**, GPU instance `1H200.141S.44V` (44 vCPU, 170 GB RAM) | "1x H200 SXM5 141GB" **[V]** | $5.888/h on-demand, $2.944/h spot (public API and pricing page) **[V]**. Prepaid in **10-minute** increments, with unused time refunded **[V]**. 2x = $11.78/h, 4x = $23.55/h, 8x = $47.10/h **[V]**. 2 h ≈ **$11.78** + VAT **[I]** | Dedicated-hardware VM, root login **[V]** | **[V] Best evidence:** "Verda GPU instances are configured by default to allow non-admin users to access NVIDIA GPU hardware performance counters"; `RmProfilingAdminOnly: 0`. ncu, nsys and nvcc are preinstalled on current Ubuntu 24/26 images (doc rev. 22 Sep 2026; release note Sep 2026). Avoid Confidential Computing instances, where profiling isn't supported **[V]** | Images exist for CUDA 13.0 through 13.4 (`24.04.cuda13.0.docker`, `ubuntu-24.04-cuda-13.0-open-docker`, …) **[V]**. CUDA 13.x needs ≥ 580, so the driver should be ≥ 580 **[I]**. A Verda CC image shows 580.126.09 **[V]**, but that's a different product | `*.docker` image variants **[V]** | Yes, as `root@IP` **[V]** | Email signup, then top up by card or auto top-up **[V]**. **Default GPU quota not published.** Increase requests take "about one business day" **[V]**: check the Quotas tab immediately | All locations are in Helsinki (FIN-01/02/03) **[V]**. On Friday evening the 1x looked out of stock; **4x was in stock** in FIN (Shadeform feed and gpuperhour) **[V, snapshot]**. Shutdown instances keep billing, so delete instead **[V]** |
| 3 | **Hyperbolic** on-demand, "H200 SXM5 (141GB)" 1x VM (24 vCPU, 240 GB RAM, 720 GB disk) | `gpuFormFactor: sxm5` on the live listing **[V]** | $4.92/GPU-h, listed in us-east-1 and us-east-2, "Max: 1 GPUs", spin-up 1–5 min **[V]**. Billing basis "On-demand: hourly" **[V]**; whether partial hours are rounded up is unknown. 2 h ≈ **$9.84** (≈ $14.76 if a third hour is rounded up) **[I]** | "VM here means full bare-metal passthrough" **[V]**. "Full SSH root access" **[V]**, but the login is `ubuntu` with sudo **[V]** | **[I]** root on a passthrough VM, so `sudo ncu` should work. No provider statement found | Not documented ("drivers preinstalled") **[V]**. You can upgrade it yourself with root **[I]** | "Ubuntu with NVIDIA drivers and Docker preinstalled" **[V]** | Yes **[V]** | Card via Stripe. A one-time deposit of at least $5 upgrades the account to "Pro", which is required for GPU instances **[V]**. US company **[I]** | **Rentable on Fri 20:45 UTC** **[V, snapshot]**. The specs match DO's 1x H200 droplet exactly, so it's probably resold DO capacity in NYC/ATL **[I]**. No stop action; terminating wipes local disk **[V]** |
| 4 | **DigitalOcean** GPU Droplet, 1x "NVIDIA HGX H200" (24 vCPU, 240 GiB, 720 GiB boot NVMe + 5 TiB scratch) | HGX baseboard means SXM; Shadeform lists `gpu-h200x1-141gb` as `sxm5` **[V/I]** | $4.47/GPU-h on-demand. **Per-second billing, 5-minute minimum** **[V]**. 2 h ≈ **$8.94** + VAT **[I]** | VM, root SSH **[I]** (standard Droplet) | **[I]** root VM, so sudo or CAP_SYS_ADMIN | AI/ML-ready image pins the **580** branch (`nvidia-driver-pinning-580`), CUDA toolkit 13.1, nvidia-container-toolkit 1.19.1 (page last verified 24 Aug 2026) **[V]**. Release note: driver **580.173.02** **[V, via search snippet]** | Container toolkit preinstalled. Docker isn't listed for the AI/ML image, so `apt install docker.io` may be needed **[I]** | Yes **[I]** | **New teams are Tier 1 = 0 GPU Droplets. Tier 2 = 1 GPU Droplet, reached with a $50 one-time prepayment that "unlock[s] higher limits immediately"** **[V]**. Signup can trigger account review **[V]** | H200 only in NYC2 and ATL1 **[V]**. Shadeform snapshot showed both 1x and 8x unavailable through Shadeform **[V, snapshot]** |
| 5 | **Shadeform** marketplace ("Shade Cloud" launches into Shadeform's own accounts at Nebius, Verda, DO, …) | Same hardware as the underlying cloud **[V]** | Claims the same rate as going direct **[V]**. Its feed showed Nebius 1x at $4.63, Verda 1x at $4.41, DO 1x at $4.47; the first two look stale against today's direct prices **[V/I]** | VM. Default user `shadeform`; root is possible by adding a key to `/root/.ssh/authorized_keys` **[V]** | As for the underlying cloud **[I]** | **The H200 1x images on offer are `ubuntu22.04_cuda12.4_shade_os` and `ubuntu24.04_cuda12.8_shade_os`**, so the driver is probably below 580 and you'd have to upgrade it yourself (about 10–15 min plus a reboot) **[V list / I driver]** | Launch configuration can auto-start a Docker container **[V]** | Yes **[V]** | One signup with a Stripe-funded wallet **[V]** | Snapshot (Fri 20:42 UTC, page cache age 217 s): every 1x on-demand H200 unavailable; Nebius preemptible 1x Helsinki at $2.80 available; Verda 4x FIN available **[V, snapshot]** |

### 8-GPU and multi-GPU fallbacks (if no 1x anywhere)
- Verda **2x H200 SXM5 at $11.78/h** (2 h ≈ $23.6) or 4x at $23.55/h (was in stock Friday) **[V]**. Pin the work to one GPU with `CUDA_VISIBLE_DEVICES=0`. Single-GPU kernel behaviour should be the same because it's the same SXM part **[I]**.
- Nebius 8x at $43.20/h, DO 8x at $35.76/h, Verda 8x at $47.10/h **[V]**. 2 h costs $70–95.
- Nebius preemptible 1x H200 (spot, from $0.79/h, can be stopped at any time) **[V]**. Good for a Saturday rehearsal; risky for the real session.

## Excluded (and why)

| Provider | Finding | Tag |
|---|---|---|
| AWS p5e / p5en | Only `p5e.48xlarge` / `p5en.48xlarge` (8x H200). The only single-GPU P5 is `p5.4xlarge`, which is an **H100**. Default "Running On-Demand P instances" quota is 0. Normalised price ≈ $6.9–7.9/GPU-h via Capacity Blocks | [V] |
| Google A3 Ultra | H200 only as 8 GPUs (`a3-ultragpu-8g`). One tracker calls it "reservation only, not on-demand". Others list on-demand at about $10.60/GPU-h, spot at about $6.35, plus calendar mode. New-project GPU quota needs a request | [V] shape / [I] quota |
| Azure ND H200 v5 | Only `Standard_ND96isr_H200_v5` (8 GPUs), about $10.60/GPU-h on-demand. GPU quota approval for new subscriptions is commonly reported to take days or weeks | [V] shape / [I] quota |
| Lambda | Pricing page lists on-demand B200, H100, A100 and GH200, but **no H200 instances**; H200 only via 1-Click Clusters | [V] |
| CoreWeave | 8-GPU HGX nodes ($6.31/GPU-h), sales onboarding | [I] (third-party) |
| Crusoe | Only `h200-141gb-sxm-ib.8x` (eu-iceland1-a). Has a support article on enabling counters for non-admins, so ncu works on its VMs | [V] |
| OVHcloud | H200 instance has 8 GPUs (≈ $6.20/GPU-h) | [V] |
| Hyperstack | H200 SXM $3.99/GPU-h, per-minute billing, but the only flavor found is `n3-H200-141G-SXM5x8` (8 GPUs, Canada) | [V] price / [I] no 1x |
| Genesis Cloud | 8-GPU node minimum per trackers; a third party reports the company is in liquidation (unverified) | [I] |
| Denvr, Fluidstack | No public price; 8-GPU or contact sales | [V] (savrn list) |
| Voltage Park | Self-serve on-demand is HGX H100 only; H200 on term contracts | [V] |
| Scaleway, Vultr | No H200 offer found | [I] |
| Hot Aisle | AMD MI300X only | [I] |
| Oracle | `BM.GPU.H200.8` bare metal, $10/GPU-h | [V] (savrn) |
| Lyceum (Berlin), Sesterce, GMI Cloud, LeaderGPU | Advertise 1x H200 at $6.19 (per-second, Lyceum), $4.85, $2.5–2.6 and $6.22/h. I couldn't verify VM/root access, SXM, or the signup flow. Possible extra backups, but unchecked | [I] |

## Recommended plan

### Today/Saturday (no GPU time needed)
1. **Nebius:** sign up at console.nebius.com with a Google, GitHub or Microsoft account. Under Billing choose *individual*, country Germany, add a card; $25 is charged and credited. In **Administration → Limits → Quotas**, confirm "Total NVIDIA H200 GPUs for regular VMs" is 32 (eu-north1) and 8 (eu-west1). In **Administration → Capacity dashboard**, check `gpu-h200-sxm` / `1gpu-16vcpu-200gb` availability. Optionally install the `nebius` CLI and run `nebius compute image list-public --region eu-north1` to see the exact 580.x version in `ubuntu24.04-cuda13.0`.
2. **Verda:** sign up at console.verda.com, add a card, do a small one-time top-up (≈ $30), and add an SSH key. Open **Account settings → Quotas**. If the GPU limit is below 1 (or below 2 for the 2x fallback), file "Request increase" **now**: reviews take about one business day.
3. **Hyperbolic:** sign up and deposit $5 (unlocks GPU instances), then add an SSH key. This is the US fallback that showed availability on Friday.
4. Optional rehearsal on Saturday, 10–15 min (≈ $1.5): a Nebius preemptible 1x or a regular 1x. Check `nvidia-smi`, `ncu --version` inside the image, and how fast the image pulls. Then **delete** the VM. Don't rely on stop/start: the stop is free for compute, but restarting needs free capacity **[I]**.
5. Run `docker login` (Docker Hub account) so the 20–40 GB pull isn't hit by anonymous rate limits **[I]**.

### Sunday, decision order
Nebius 1x (eu-north1, then eu-west1) → Verda 1x (FIN) → Verda 2x → Hyperbolic 1x (US-east) → DO 1x (needs the $50 Tier 2 prepayment) → Nebius preemptible 1x → 4x/8x.

### Launching on Nebius (primary)
1. Create the boot disk and VM. Console: Compute → Create VM. Platform **NVIDIA H200 NVLink (`gpu-h200-sxm`)**, preset **`1gpu-16vcpu-200gb`**, image **Ubuntu 24.04 for NVIDIA GPUs (CUDA 13), `ubuntu24.04-cuda13.0`**, boot disk ≥ 250 GiB network SSD, public IP. Add cloud-init with a user (not named `root` or `admin`), `sudo: ALL=(ALL) NOPASSWD:ALL` and your SSH key (pattern from the Nebius quickstart **[V]**). The CLI equivalent follows the quickstart: `--resources-platform gpu-h200-sxm --resources-preset 1gpu-16vcpu-200gb`, with the disk created from `--source-image-family-image-family ubuntu24.04-cuda13.0` **[V flags from quickstart; region/disk flags to verify]**.
2. Check you have the right part:
   `nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm,memory.total --format=csv`
   Expect `NVIDIA H200`, 580.x, 700 W, 1980 MHz, about 141 GB. An H200 NVL would report "H200 NVL" and 600 W **[I]**.
   `grep RmProfilingAdminOnly /proc/driver/nvidia/params`
3. Lock clocks to match the judge: `sudo nvidia-smi -pm 1 && sudo nvidia-smi -lgc 1980,1980`. Guest root can set clocks in passthrough VMs; AWS documents `sudo nvidia-smi -ac 3201,1980` for P5e/P5en H200 **[V AWS / I Nebius]**. ncu locks clocks to base by default, so use `--clock-control none` once you've locked them yourself **[V NVIDIA profiling guide]**.
4. Pull and run: `docker pull lmsysorg/sglang:dev-muse-spark-open`, then
   `docker run --rm -it --gpus all --ipc=host --cap-add SYS_ADMIN -v $PWD:/work lmsysorg/sglang:dev-muse-spark-open bash`
   (or `--privileged`). Run `ncu --set full --clock-control none …` as root inside the container. NVIDIA: counters need "sudo or … CAP_SYS_ADMIN" **[V]**. If you'd rather not, set counters open host-wide and reboot the VM:
   `echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf && sudo update-initramfs -u && sudo reboot`
   This is the same modprobe mechanism Verda documents **[V]**.
5. When finished, **delete** the VM and its disk. Stopped VMs still bill for disk **[V]**.

### Launching on Verda (backup)
Deploy instance → On-demand → H200 → **1x** (`1H200.141S.44V`, or 2x if 1x is grey or "Notify"). The location is chosen automatically (FIN-0x). OS: **Ubuntu 24.04 + CUDA 13.0 + Docker** (`ubuntu-24.04-cuda-13.0-open-docker` or `24.04.cuda13.0.docker`). Add a volume of 250 GB or more and your SSH key, then Deploy. Connect with `ssh root@<ip>`. Check `grep RmProfilingAdminOnly /proc/driver/nvidia/params`, which should print 0 **[V]**. ncu then works without sudo, including inside containers **[I]**. Pull and run the image as above; `--cap-add SYS_ADMIN` isn't needed but does no harm. Lock clocks with `nvidia-smi -lgc 1980,1980` **[I]**. When finished, **delete** the instance: shutdown keeps billing **[V]**. Detached volumes survive and can be attached to a new instance in the same location, which lets you pre-pull the image onto a volume on Saturday **[V]**.

## Evidence log (all seen 2026-10-23)

Nebius
- https://nebius.com/prices: HGX H200 $5.40 on-demand per GPU-hour, preemptible from $0.79; "All prices are shown without any applicable taxes, including VAT" [V]
- https://docs.nebius.com/compute/resources/pricing: H200 NVLink $5.40 from 1 Oct 2026 ($4.50 before); billing unit 1 s; compute of stopped VMs not charged [V]
- https://docs.nebius.com/compute/virtual-machines/types: `gpu-h200-sxm`, presets `1gpu-16vcpu-200gb` and `8gpu-128vcpu-1600gb`; regions eu-north1, eu-west1, us-central1, eu-north2 (private) [V]
- https://docs.nebius.com/compute/storage/boot-disk-images: `ubuntu24.04-cuda13.0` = driver 580.x and CUDA 13.0 (recommended for H200); components include the NVIDIA Container Toolkit, DCGM and NCCL [V]
- https://docs.nebius.com/compute/virtual-machines/docker-subnet-conflict: "the default boot disk images come with Docker preinstalled" [V]
- https://docs.nebius.com/compute/resources/quotas-limits: H200 default quota 32 (eu-north1), 8 (eu-west1), 0 (us-central1); 12 regular GPU VMs; non-GPU vCPU quota 0 in eu-north1 and 200 in eu-west1 [V]
- https://docs.nebius.com/signup-billing/sign-up and https://docs.nebius.com/signup-billing/payments/card: individuals pay by card; first payment $25 [V]
- https://docs.nebius.com/signup-billing/free-trial: free trial suspended from 13 Jul 2026 (search snippet) [V]
- https://docs.nebius.com/compute/quickstart-host-model: CLI flags and cloud-init pattern [V]
- https://docs.nebius.com/compute/virtual-machines/capacity-advisor: capacity dashboard; data "doesn't guarantee availability" [V]
- https://docs.nebius.com/changelog: price change 1 Oct 2026; preemptible spot pricing from 8 Oct 2026; us-central1 H200 default quota 0 for tenants created after 1 Dec 2025 [V]
- https://github.com/AdvayMonga/BlameGraph/pull/18: "on a Nebius H200 … kernel basic / full ran in 90 s / 99 s" (merged 9 Oct 2026). It doesn't say how ncu permissions were handled [V third party]

Verda
- https://verda.com/pricing and https://api.verda.com/v1/instance-types (public JSON): `1H200.141S.44V` "1x H200 SXM5 141GB", 5.888/h, spot 2.944; 2x 11.78, 4x 23.55, 8x 47.10; `supported_os` includes `24.04.cuda13.0.docker`, `24.04.cuda13.4.docker` and `ubuntu-24.04-cuda-13.0-open-docker` [V]
- https://docs.verda.com/cpu-and-gpu-instances/profile-with-nsight/ (rev. 22.09.2026): non-admin counter access by default; `RmProfilingAdminOnly: 0`; ncu, nsys and nvcc preinstalled; modprobe and reboot procedure [V]
- https://docs.verda.com/welcome-to-verda/release-notes/: Sep 2026 "Non-root GPU profiling on instances"; Aug 2026 Quotas page, reviews within one business day [V]
- https://docs.verda.com/welcome-to-verda/pricing-and-billing/: "pre-paid 10-minute increments"; unused time refunded; usage capped by balance [V]
- https://docs.verda.com/welcome-to-verda/quotas/ (rev. 18.08.2026): GPU quota exists, defaults not listed, about one business day to raise [V]
- https://docs.verda.com/cpu-and-gpu-instances/connecting-to-your-verda-server/: "Use username root" [V]
- https://docs.verda.com/welcome-to-verda/locations-and-sustainability/: FIN-01/02/03, Helsinki [V]
- https://docs.verda.com/cpu-and-gpu-instances/shutdown-hibernate-and-delete/: "Shutdown instances continue to charge your account"; detached storage can be attached to new instances [V]
- https://docs.verda.com/cli/instances/: `verda availability --location FIN-01`; `--os ubuntu-24.04-cuda-13.0-open-docker` [V]
- https://gpuperhour.com/rent/h200-sxm (observation 23 Oct 19:42 UTC): Verda 4x H200 in stock in Helsinki at $5.89/GPU [V]

Hyperbolic
- https://app.hyperbolic.ai/gpus (server-rendered listing, about 20:45 UTC): "H200 SXM5 (141GB) us-east-1 / us-east-2, Virtual Machine, 1-5 mins spin up, Max: 1 GPUs, $4.92/GPU/hr"; nodes 24 vCPU, 240 GB RAM, 720 GB storage [V]
- https://hyperbolic.ai/docs/on-demand/overview: "VM here means full bare-metal passthrough"; "Full SSH root access"; "Ubuntu with NVIDIA drivers and Docker preinstalled"; fund with $5.00 or more; hourly billing; 1x H200 in us-east-1, us-east-2 and eu-north-7 [V]
- https://hyperbolic.ai/docs/general/billing-payments: "GPU instances | On-demand: hourly"; minimum credits $5 [V]
- https://hyperbolic.ai/docs/on-demand/managing-instances: SSH as `ubuntu`; billing starts at Running; termination is permanent [V]

DigitalOcean
- https://www.digitalocean.com/pricing/gpu-droplets: HGX H200 $4.47/GPU/h; 24 vCPU, 240 GiB, 720 GiB boot, 5 TiB scratch; "billed per second with a 5-minute minimum" [V]
- https://docs.digitalocean.com/products/droplets/details/gpu-availability/: H200 in NYC2 and ATL1 [V]
- https://docs.digitalocean.com/products/droplets/getting-started/recommended-gpu-setup/ (last verified 24 Aug 2026): `nvidia-driver-pinning-580`, `cuda-toolkit-13-1`, `nvidia-container-toolkit-1.19.1-1`; slug `gpu-h100x1-base` for all single-GPU plans [V]
- https://docs.digitalocean.com/products/droplets/: release note citing driver 580.173.02 and CUDA 13.1 (search snippet) [V]
- https://docs.digitalocean.com/platform/resource-limits/ (last verified 30 Sep 2026): GPU Droplets per tier: Tier 1 = 0, Tier 2 = 1, Tier 3 = 2 [V]
- https://docs.digitalocean.com/platform/teams/how-to/view-resource-limits/: Tier 2 prepayment $50; "A one-time prepayment can increase your trust tier and unlock higher limits immediately" [V]

Shadeform
- https://docs.shadeform.ai/getting-started/faq: Shade Cloud, same rate as direct, root via `/root/.ssh/authorized_keys`, Docker launch configuration [V]
- https://docs.shadeform.ai/getting-started/quickstart: wallet funded via Stripe; user `shadeform` [V]
- https://shadeform.com/directory/instances (embedded instance JSON; response date 20:42 UTC, `age: 217`): all H200 1x/8x entries with availability flags and OS options as summarised above [V snapshot]

Hyperscalers and others
- https://aws.amazon.com/ec2/instance-types/p5/: p5.4xlarge = 1x H100; p5e.48xlarge and p5en.48xlarge = 8x H200 [V]
- https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-quotas.html: "Running On-Demand P instances" default 0 (search snippet) [V]
- https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/optimize_gpu.html: P5e/P5en `sudo nvidia-smi -ac 3201,1980`, showing guest clock control on passthrough H200 VMs (search snippet) [V]
- https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines: A3 Ultra H200 comes only as 8 GPUs [V]
- https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nd-h200-v5-series: single size, Standard_ND96isr_H200_v5 [V]
- https://www.thundercompute.com/blog/nvidia-h200-pricing (reviewed 16 Oct 2026) and https://savrn.com/ai-index/pricing/gpus/h200 (checked 23 Oct 2026): cross-provider H200 prices; GCP "reservation only"; Azure $10.60; AWS $7.91; Oracle $10 [V third party]
- https://lambda.ai/pricing: no H200 in Instances [V]
- https://docs.crusoecloud.com/compute/virtual-machines/overview: H200 only `h200-141gb-sxm-ib.8x` [V]. https://support.crusoecloud.com/hc/en-us/articles/47795028185115: counter-enabling guide (search snippet; the page returned 403) [V]
- https://www.hyperstack.cloud/gpu-pricing: H200 SXM $3.99/h, per-minute billing [V]; flavor `n3-H200-141G-SXM5x8` (search snippet) [V]
- https://www.ovhcloud.com/en/public-cloud/gpu/h200/: 8 GPUs per instance [V]
- https://docs.voltagepark.com/products/on-demand: on-demand HGX H100 only (search snippet) [V]
- https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-nsightcompute: on Linux "Launch the target application with 'sudo' or as a user with the CAP_SYS_ADMIN capability" [V]
- https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/known-issues.html: profiling not supported in Confidential Computing mode (search snippet) [V]

## Caveats / possibly outdated
- Availability snapshots (Shadeform, Hyperbolic, gpuperhour) come from a Friday evening and change hourly. Shadeform's view reflects its own provider accounts and may be stricter than going direct.
- Shadeform's prices for Nebius ($4.63) and Verda ($4.41) are below today's direct prices ($5.40 and $5.888), so its data may be stale.
- The exact Nebius 580.x patch level isn't published. The judge uses 580.159.03, and any 580.x should be API-compatible with CUDA 13.0 userspace **[I]**.
- I didn't verify VAT treatment for any provider. Budget about 19 % extra.
- On a 1-GPU slice of an 8-GPU HGX host, the other seven GPUs belong to other tenants. Single-GPU kernels shouldn't notice, but host thermals could affect sustained boost **[I]**. Lock clocks and check `nvidia-smi -q -d CLOCK,POWER,PERFORMANCE` for throttle reasons.
