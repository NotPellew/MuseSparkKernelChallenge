# Renting one H200 SXM for Sunday 2026-10-25: container, marketplace and aggregator platforms

Researcher: Opus (container/marketplace slice). Written Fri 2026-10-23, about 20:00–20:50 UTC.
Scope: RunPod, Vast.ai, TensorDock, Jarvislabs, Prime Intellect, Shadeform, SF Compute, Modal, Lightning AI, Paperspace/DigitalOcean, Salad, CUDO and Thunder Compute, plus Lium, Hyperbolic and Spheron, which turned up along the way.
Tags: **[V]** means verified from a primary source (provider docs or page, a public API response, or a GitHub issue or PR) with the URL and the date I saw it. **[I]** means inferred. "Seen" is 2026-10-23 unless noted otherwise. Live stock numbers are snapshots from Friday evening and will differ on Sunday.

---

## TL;DR

1. **Modal is the best option in this slice.** It is the only container or serverless platform with concrete evidence that ncu hardware counters work inside its containers without extra privileges. GPU MODE's KernelBot ran `ncu --set full` on Modal B200 in September 2026 and collected real counters. Modal also documents H200 as SXM and runs driver 610.57.04, which is at least 580. It runs `lmsysorg/sglang:dev-muse-spark-open` directly as the container image, bills per second at about $4.54/h, and the Starter plan's $30/month free credit probably covers 2 hours (about $11 including CPU and RAM).
   - Gaps: no native SSH (you get `modal shell` and `modal container exec`, or you run sshd behind a TCP tunnel), no clock locking, no Docker inside, and GPU containers can be preempted.
   - ncu on **H200** specifically is not yet proven (the evidence is from B200). Run a 5-minute smoke test on Saturday.
2. **Backup: an H200 SXM VM with root, rented through a marketplace or aggregator.** Root in a passthrough VM normally means ncu works and `nvidia-smi -lgc` is possible [I]. Three ways in:
   - **Jarvislabs H200 VM**: $4.59/h, per-minute billing, root, Docker.
   - **Shadeform**: one account and per-second billing across 1x H200 SXM VMs from Verda ($4.41), DigitalOcean ($4.47), Nebius ($4.63) and ExcessSupply ($4.63). None of these 1x offers was available in Friday's snapshot.
   - **DigitalOcean H200 droplet directly**: $4.47/h, an image with the 580 driver branch and nvidia-container-toolkit. New accounts get **0 GPU droplets**; a **$50 prepayment** unlocks 1 immediately.
3. **RunPod Secure Cloud H200 SXM ($5.29/h, stock "Low" via its public API) is for timing only.** RunPod pods are unprivileged and ncu fails with ERR_NVGPUCTRPERM. That is documented by users from 2024 to 2025, with no sign of a change in 2026.
4. **Dropped:**
   - Vast.ai: right now only 2x/8x H200 SXM offers, and none can run as a VM.
   - TensorDock: no H200.
   - Thunder Compute: no H200, and its docs list GPU profilers as incompatible.
   - Salad: no H200.
   - CUDO: H200 is quote-only.
   - Paperspace: no H200 (use DigitalOcean instead).
   - SF Compute: 8-GPU nodes only.
   - Lightning AI: custom images are Enterprise-only, ncu support is unknown, and phone verification is required.
   - Lium: has ncu-enabled hosts, but they are rented as whole machines only (8x H200 at about $43/h). A niche backup.

---

## Ranked table (top 5 in this slice)

| # | Provider / product | GPU verified | $/GPU-h (Oct 2026) | Billing | VM or container | ncu counters | Driver | Custom image / Docker | SSH | Signup friction | Availability notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Modal**: Function or Sandbox, `gpu="H200"` | **SXM [V]**: "All H100 and H200 GPUs on the Modal platform are of the SXM variant" ([gpu guide](https://modal.com/docs/guide/gpu)) | **$4.54** ($0.001261/s) [V] ([pricing](https://modal.com/pricing)); CPU $0.047/core-h, RAM $0.008/GiB-h | Per second, no minimum increment [V] ([billing](https://modal.com/docs/guide/billing.md)) | gVisor container; GPU only on gVisor, not on the VM runtime [V] ([sandbox resources](https://modal.com/docs/guide/sandbox-resources.md)) | **Likely yes.** [V] for B200: KernelBot runs `ncu --set full … --clock-control none` on Modal and got real counters "without extra container privileges" (PR merged 2026-09-18, [PR #530](https://github.com/gpu-mode/kernelbot/pull/530), [doc](https://github.com/gpu-mode/kernelbot/blob/main/docs/hosted-ncu-profiling.md)). [I] for H200 | **610.57.04**, CUDA 13.3 [V] ([cuda guide](https://modal.com/docs/guide/cuda)) | `Image.from_registry("lmsysorg/sglang:dev-muse-spark-open")` runs it directly [V] ([existing images](https://modal.com/docs/guide/existing-images.md)). No Docker daemon, no `--privileged` | No sshd. `modal shell <id>` / `modal container exec` [V] ([debugging](https://modal.com/docs/guide/developing-debugging.md)); raw TCP tunnel for your own sshd [V] ([tunnels](https://modal.com/docs/guide/tunnels.md)) | Low. Payment method required [V]; Starter $0/month with **$30/month credits**, 10-GPU concurrency [V] | Serverless pool; GPU workloads can be preempted, and non-preemptible is not offered for GPU [V] ([preemption](https://modal.com/docs/guide/preemption.md)). No clock lock |
| 2 | **Shadeform** (aggregator; launches into Shadeform's own cloud accounts) | **SXM5 [V]** in the catalog JSON: `verda H200` 1x, `digitalocean H200_sxm5`, `nebius H200_sxm5`, `excesssupply H200_sxm5` (all `interconnect: sxm5`, `deployment_type: vm`) ([exchange](https://shadeform.com/exchange)) | 1x: Verda **$4.41**, DO $4.47, ExcessSupply / Nebius $4.63 [V] | **Per second** [V]; $20 minimum Stripe top-up [V] ([quickstart](https://docs.shadeform.ai/getting-started/quickstart.md)) | **VM** [V] ("Shadeform primarily provides GPUs as virtual machines") | Yes as root [I]. Root via sudo is documented [V] ([FAQ](https://docs.shadeform.ai/getting-started/faq.md)) | The provider's OS image is usually `ubuntu22.04_cuda12.4_shade_os`, which means driver ≈550 [V/I]. **You must upgrade to ≥580 as root** (about 10–15 min) | Docker launch config pulls and runs your image on the VM [V] ([docker guide](https://docs.shadeform.ai/guides/dockercontainers.md)) | Yes (`shadeform@ip`, can switch to root) [V] | Low. Email sign-up, onboarding form, card top-up [V]. Also has a CLI and an MCP server | **Fri 20:45 UTC snapshot: no 1x H200 marked available**; Verda 4x (FI) and ExcessSupply 8x (JP) were available [V]. Boot 5–8 min [V] |
| 3 | **Jarvislabs** H200 **VM** | **SXM [V]**: "Jarvislabs runs H200 SXM" ([H200 blog](https://jarvislabs.ai/blog/h200-price), updated 2026-10-20) | **$4.59** (spot $2.29) [V] ([pricing](https://jarvislabs.ai/pricing)) | Per minute, no minimum rental, $10 minimum credit [V] ([VM product](https://jarvislabs.ai/products/vm)) | **VM** with root (sudo as `cloud`) [V] ([VM docs](https://docs.jarvislabs.ai/vm/)); a container "Instance" type also exists | Yes as root [I] (VM; "load your own modules", "control your OS, drivers") | Not published [V]; root can upgrade [I] | Docker on VMs [V]; templates (containers) do not support Docker [V] | Yes [V] | Low. Card via Stripe, $5–10 minimum [V] ([FAQ](https://docs.jarvislabs.ai/faqs)) | 1x H200 VM listed [V]. Live stock needs a login. FAQ says "all servers are in India" [V]; this may be outdated |
| 4 | **DigitalOcean GPU Droplet** `gpu-h200x1-141gb` (Paperspace's parent; Paperspace itself has no H200) | **HGX H200 (SXM) [V]** ([pricing](https://www.digitalocean.com/pricing/gpu-droplets), [features](https://docs.digitalocean.com/products/droplets/details/features/)) | **$4.47** [V] | Per second, **5-minute minimum** [V] | **VM**, root SSH [V] ([recommended setup](https://docs.digitalocean.com/products/droplets/getting-started/recommended-gpu-setup/), last verified 2026-08-24) | Yes as root [I] | **580 branch** (`nvidia-driver-pinning-580`, `cuda-toolkit-13-1`) on the AI/ML-ready image [V] | `nvidia-container-toolkit-1.19.1` preinstalled [V] | Yes, as root [V] | **Medium.** Tier 1 (new account) = **0 GPU droplets**; a **$50 prepayment moves you to Tier 2 = 1 GPU droplet "immediately"** [V] ([limits](https://docs.digitalocean.com/platform/resource-limits/), [tiers](https://docs.digitalocean.com/platform/teams/how-to/view-resource-limits/), updated 2026-09-30) | H200 only in **NYC2 and ATL1** [V] ([availability](https://docs.digitalocean.com/products/gpu-droplets/details/availability/)). The Shadeform snapshot showed DO 1x H200 unavailable on Fri evening [V] |
| 5 | **RunPod** Secure Cloud pod, "H200 SXM" (`NVIDIA H200`) | **SXM [V]** (API `displayName: "H200 SXM"`, 141 GB) | **$5.29** Secure; Community $3.59 but none in stock [V] (public GraphQL, 20:40 UTC) | Per second [V] ([pods pricing](https://docs.runpod.io/pods/pricing.md)) | Unprivileged container; no Docker in the pod [V] ([overview](https://docs.runpod.io/pods/overview.md)) | **No.** ERR_NVGPUCTRPERM; SYS_ADMIN not allowed ([ThunderKittens #73](https://github.com/HazyResearch/ThunderKittens/issues/73), 2024-12); RunPod Discord threads from 2025-05 and 2025-06 asking for privileged mode or ncu, with no fix ([1](https://www.answeroverflow.com/m/1374250804759892008), [2](https://www.answeroverflow.com/m/1387156090524930058)) [V via search snippets; pages behind a bot wall] | Host-dependent; filter with `minCudaVersion: "13.0"` (means ≥580) [V] ([create pod API](https://docs.runpod.io/api-reference-v2/pods/create-a-pod.md)) | The pod image is the custom image [V] | Yes [V] | Low; $10 minimum credit [V] ([billing](https://docs.runpod.io/accounts-billing/billing.md)) | 1x **stock "Low"** for Secure on Fri 20:40 UTC [V]; gpuperhour shows 1x RunPod H200 SXM in stock at 19:42 UTC [V] ([gpuperhour](https://gpuperhour.com/rent/h200-sxm)). **Timing only** |

**Expected cost for 2 hours:**

| Option | Cost for 2 h |
|---|---|
| Modal | ≈ $9.08 GPU + ≈ $1.8 CPU/RAM (8 cores, 64 GiB) ≈ **$11**. Probably $0 out of pocket if this month's $30 Starter credit is unused [I] |
| Shadeform | ≈ $8.8–9.3, plus driver-upgrade minutes |
| Jarvislabs | ≈ $9.2 |
| DigitalOcean | ≈ $8.9, but requires the $50 prepayment (kept as credit) |
| RunPod | ≈ $10.6 |

---

## Provider details and evidence

### 1. Modal (serverless containers)

**H200 SXM** [V]. The GPU guide says "All H100 and H200 GPUs on the Modal platform are of the SXM variant", with 141 GB HBM3e at 4.8 TB/s. A `gpu="H100"` request can be auto-upgraded to H200; use `H100!` to stop that. Asking for `H200` directly is fine. https://modal.com/docs/guide/gpu

**Price and billing** [V]. H200 SXM costs $0.001261/s (about $4.54/h). CPU is $0.0000131 per physical core per second; memory is $0.00000222 per GiB per second. Billing is per second with "no minimum usage-time increments". Pinning a region costs 1.15–1.75x, so don't pin one. The Starter plan is $0/month with $30/month of credits, 3 seats and 10-GPU concurrency. A payment method on file is required. https://modal.com/pricing and https://modal.com/docs/guide/billing.md

**Driver** [V]: "NVIDIA Accelerated Graphics Driver for Linux-x86_64, version 610.57.04 … CUDA Driver API, version 13.3". https://modal.com/docs/guide/cuda.md
- Newer than the judge's 580.159.03. That is fine for CUDA 13.0 userspace. Small performance differences from the judge's driver are possible [I].

**ncu hardware counters: verified on B200, inferred on H200.**
- GPU MODE's KernelBot added hosted NCU profiling on its Modal runners (PR merged 2026-09-18).
- From its doc: "NCU 2026.2 from CUDA 13.3 produced many NaN counters on the tested Modal B200; repeating the same capture with 2025.2.1 restored hardware counters … **no additional container privileges** or user-facing provider setup is introduced". It reports real metrics: 12.51% achieved occupancy, 70.09% L2 hit rate, 1,565,428 executed instructions, 39 passes.
- Sources: https://github.com/gpu-mode/kernelbot/pull/530 and https://github.com/gpu-mode/kernelbot/blob/main/docs/hosted-ncu-profiling.md
- Their command (src/libkernelbot/run_eval.py) is `ncu --set full --target-processes all … --cache-control all --clock-control none --replay-mode kernel`.
- Their image is `Image.from_registry("nvidia/cuda:…")`, the same nvidia/cuda family as the sglang image, and it gets counters with default capabilities [V] (src/runners/modal_runner.py).
- Supporting context [V]: upstream gVisor, which Modal uses ([security](https://modal.com/docs/guide/security.md)), merged "nvproxy: add control commands used by Nsight Compute" on 2026-08-11 ([gvisor#14060](https://github.com/google/gvisor/pull/14060)), then more CUPTI and profiler commands through 2026-10-21 ([#15629](https://github.com/google/gvisor/pull/15629), [#16128](https://github.com/google/gvisor/pull/16128)).
- **H200 is not directly tested** [I]. KernelBot lists `H100!` and `B200` runners but validated NCU only on B200. Hopper profiler classes predate Blackwell's, so I'd expect them to work, but **smoke-test it**.
- Use `--clock-control none`. The ncu default (`base`) tries to lock clocks through ioctls that a sandbox may not proxy [I].

**Custom image** [V]. `modal.Image.from_registry(...)` accepts any public registry image built for linux/amd64 with a compatible ENTRYPOINT and with python and pip on PATH (otherwise use `add_python=`). https://modal.com/docs/guide/existing-images.md
- I checked the image on Docker Hub. `lmsysorg/sglang:dev-muse-spark-open` (amd64) is **23.9 GB compressed** across 79 layers, pushed 2026-10-15, based on nvidia/cuda 13.0.3 (Ubuntu 24.04).
- ENTRYPOINT is `/opt/nvidia/nvidia_entrypoint.sh`. It ships `cuda-nsight-compute-13-0` (ncu 2025.3.x).
- `NVIDIA_REQUIRE_CUDA=cuda>=13.0 … brand=tesla,driver>=535`.
- Sources: Docker Hub tag API and the registry manifest/config, fetched anonymously.
- Modal builds and caches the image once. **Build it on Saturday so Sunday's GPU time doesn't pay for the pull** [I].

**Access.** No sshd. `modal shell <container-or-sandbox-id>`, `modal container exec`, `modal shell --gpu … --image …`, and `Sandbox.exec` all work from a local CLI, so an agent can drive it [V] (https://modal.com/docs/cli/latest/shell.md). For real SSH, run sshd inside and expose it with `modal.forward(22, unencrypted=True)` [V] (https://modal.com/docs/guide/tunnels.md).
- Sandboxes default to a 5-minute lifetime, so set `timeout` up to 24 h [V]. Functions default to 300 s, with a maximum of 24 h [V].

**Limitations**:
- No `nvidia-smi -lgc`, because you have no host root [I].
- No `--ipc=host` or `--privileged`, and no Docker [V/I].
- GPU sandboxes and functions can be preempted [V].

### 2. Shadeform (VM aggregator)

**What it is** [V]: one console, API, CLI and MCP server across 30+ clouds. It launches into "Shade Cloud", Shadeform's own accounts with each provider, so you don't need accounts or quotas at Verda, DigitalOcean or Nebius. It charges the provider's own price with no markup. https://docs.shadeform.ai/getting-started/faq.md and https://docs.shadeform.ai/getting-started/concepts.md

**H200 1x catalog** [V], parsed from the JSON embedded in https://shadeform.com/exchange at about 20:45 UTC:

| Instance | Cloud type | Price | Default OS images | Available now? |
|---|---|---|---|---|
| verda `H200` | sxm5, vm | $4.41/h | `ubuntu22.04_cuda12.4_shade_os`, `ubuntu24.04_cuda12.8_shade_os` | no |
| digitalocean `H200_sxm5` | sxm5, vm | $4.47/h | `ubuntu22.04_cuda12.2_shade_os`, plain `ubuntu22.04` and `ubuntu24.04` | no |
| nebius `H200_sxm5` | sxm5, vm | $4.63/h | — | no (spot $2.80) |
| excesssupply `H200_sxm5` and `_eu` | 1gpu-16vcpu-200gb | $4.63/h | — | no |

- Available then: Verda `H200x4` (FI, $16.82/h) and ExcessSupply `H200x8` (JP, $32/h, `ubuntu24.04_cuda13.0_shade_os`).

**Billing and signup** [V]: per second; Stripe top-up of at least $20, or auto top-up; email verification and an onboarding form. https://docs.shadeform.ai/getting-started/quickstart.md

**Root** [V]: the FAQ shows how to SSH in as root. **Docker** [V]: `launch_configuration.type=docker` pulls and runs your image on the VM, and you keep full VM access.

**Driver.** The default images bundle CUDA 12.2–12.8 drivers, about 535–570 [I from the image names]. For ncu 2025.3 or CUDA 13 you need ≥580: `sudo apt install nvidia-driver-580-server` (or `cuda-drivers-580`) and reboot [I].
- Nsight Compute says it "requires a CUDA driver compatible with CUDA 13" [V] (https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/system-requirements.html).

**ncu**: root in a full VM, so yes [I]. Shadeform publishes nothing about profiling.

### 3. Jarvislabs (containers and VMs)

- **H200 SXM** [V]: https://jarvislabs.ai/blog/h200-price (published 2026-01-08, updated 2026-10-20). $4.59/h on demand, $2.29/h spot; per-minute billing; 1x and 8x.
- **VM product** [V] (https://jarvislabs.ai/products/vm): H200 1-GPU VM at $4.59/h. SSH in and "use sudo for root". "Patch the kernel and load your own modules", "your own Docker daemon", the NVIDIA container toolkit is optional, and "GPU drivers are ready" with no version given. Per-minute billing, no minimum rental, $10 minimum credit, about 90 s to a root shell.
- **Docs** [V] (https://docs.jarvislabs.ai/vm/, https://docs.jarvislabs.ai/faqs): CLI `jl create --vm --gpu H100 --region IN2 --storage 100`; SSH as `cloud@ip`; cards via Stripe, $5 minimum load; "All servers are in India". That last line may be stale [I].
- **ncu and clocks**: root on a VM, so ncu should work and `-lgc` is probably allowed [I]. The driver version is unknown; check with `nvidia-smi` and upgrade if below 580 [I].
- **Availability**: needs a dashboard login, so it is unverified for Sunday.

### 4. DigitalOcean GPU Droplets (Paperspace successor for H200)

- **Paperspace** lists only H100 and says it "is now part of DigitalOcean" [V] (https://www.paperspace.com/pricing).
- **H200 droplet** [V]: `gpu-h200x1-141gb` with 141 GB, 24 vCPU, 240 GiB RAM, 720 GiB boot disk and 5 TiB scratch. $4.47/GPU-h, billed per second with a 5-minute minimum (https://www.digitalocean.com/pricing/gpu-droplets). Regions NYC2 and ATL1 only.
- **AI/ML-ready image** (Ubuntu 24.04) [V]: `nvidia-driver-pinning-580`, `cuda-toolkit-13-1`, `nvidia-container-toolkit-1.19.1-1`, DCGM. You "SSH into the Droplet as the root user". https://docs.digitalocean.com/products/droplets/getting-started/recommended-gpu-setup/ (last verified 2026-08-24)
- **Quota** [V]:
  - Tier 1: 0 GPU droplets. Tier 2: 1.
  - Tier 2 needs a $50 prepayment: "A one-time prepayment can increase your trust tier and unlock higher limits immediately."
  - Alternatively, request an increase.
  - Sources: https://docs.digitalocean.com/platform/resource-limits/ and https://docs.digitalocean.com/platform/teams/how-to/view-resource-limits/ (updated 2026-09-30).
- **ncu**: root on a passthrough VM, so yes [I]. No DigitalOcean statement on profiling.
- **Workaround**: launching DO's H200 through Shadeform avoids the tier limit [I from Shade Cloud semantics], but then you get Shadeform's OS images, not DO's AI/ML image.

### 5. RunPod (Secure and Community Cloud pods)

- **Live API** (public GraphQL, no key, 2026-10-23 20:40 UTC) [V]:
  - `{"id":"NVIDIA H200","displayName":"H200 SXM","memoryInGb":141,"securePrice":5.29,"communityPrice":3.59}`
  - Secure 1x `stockStatus: "Low"`; Community 1x has no offer.
  - A separate `NVIDIA H200 NVL` type also exists. Avoid it.
- **Pricing page** [V]: Pods H200 SXM $5.29/h; Community $3.59 in the JSON-LD (https://www.runpod.io/pricing). RunPod's own H200 guide was updated 2026-10-22 [V]. gpuperhour logged a $4.59 to $5.29 increase on 2026-10-09 [V, third party].
- **Billing** [V]: per second; balance checked every 5 minutes; $10 minimum to start. **Community Cloud** [V]: "Runpod is no longer accepting new hosts for Community Cloud."
- **Container limits** [V]: "Runpod runs Docker for you, so you cannot spin up your own Docker instance". Custom images from any registry are allowed. https://docs.runpod.io/pods/overview.md
- **ncu: not available.**
  - [V] https://github.com/HazyResearch/ThunderKittens/issues/73 (2024-12-01): "I'm using a RTX4090 rented on RunPod … the container must be started with --cap-add=SYS_ADMIN but it seems that's something RunPod doesn't allow for security reasons." Closed with "I haven't find any GPU provider that offers this possibility."
  - Discord threads via AnswerOverflow: 2024-04, 2024-12, 2025-05 and 2025-06 (dates decoded from the message IDs). They report ERR_NVGPUCTRPERM, and one says "runpodctl does not have an option to set the --privileged flag". No fix was posted. Search snippets agree; the pages themselves sit behind a Vercel bot check.
  - I found no 2026 evidence of a change, and RunPod's docs never mention profiling [V, absence].
- **Use case**: CUDA-graph timing of `kernel_fn` only. No ncu and no clock lock.

### Others in the slice

- **Vast.ai** (marketplace; Docker instances plus KVM VMs).
  - Live public API at about 20:40 UTC [V]: only **4 H200 (700 W, SXM) offers**.
    - 2x in Canada at $9.74/h, verified host, driver **590.48.01**.
    - 8x in Qatar at $38.03/h and $42.94/h, driver 550.54.14.
    - 8x in Iceland at $48.43/h, driver 580.95.05.
    - **None has `vms_enabled`, and there is no 1x.**
  - The 24 cheap 1x offers at $3.34–4.67 are **H200 NVL** (600 W). That is the wrong part.
  - VMs [V]: docs list "Profile CUDA applications with full system access and hardware counters" (https://docs.vast.ai/linux-virtual-machines), but VMs must use `docker.io/vastai/kvm` images and have to be found with `vms_enabled=true` (https://docs.vast.ai/guides/instances/virtual-machines).
  - Docker instances: the template "Docker options" field only covers ports and env [V] (https://docs.vast.ai/guides/templates/template-settings.md). ncu then depends on each host's `RmProfilingAdminOnly` [I].
  - Billing: per second; Stripe card [V] (https://docs.vast.ai/guides/reference/billing.md).
  - Verdict: weak for Sunday.
- **Lium** (marketplace, Bittensor-backed, takes cards).
  - ncu [V]: explicit "**GPU Profiling (ncu)**" filter. Hosts set `NVreg_RestrictProfilingToAdminUsers=0`. "The counters are host-wide, so a profiling node is rented **only as a whole host**" (https://docs.lium.io/providers/nodes/gpu-profiling.md, https://docs.lium.io/pod-users/gpu-profiling.md).
  - Public node API at 20:41 UTC [V] (https://lium.io/api/public/v1/nodes):
    - H200 141 GB nodes mostly 8x NVLink in Jackson, MS, at $5.32–5.64/GPU-h, drivers 580.126.20, **580.159.03** (the judge's driver), 580.173.02 and 580.178.04.
    - Two **1x H200** nodes in Kansas City, MO: $5.50/h, driver 580.173.02, "spot" tier, reliability 83.9.
  - The API doesn't show which nodes have profiling. A whole 8x node costs about $43/h.
  - Billing [V]: per second, no minimum; balance must cover 15 minutes; card top-up with 3-D Secure (https://docs.lium.io/pod-users/faq.md).
  - Root and Docker-in-Docker on every pod [V] (llms.txt).
  - Verdict: niche backup. Check on lium.io whether a **1x H200 with the profiling badge** exists.
- **Prime Intellect** (aggregator).
  - [V] per-minute credit deduction; Secure Cloud providers; whether Docker-in-Docker works depends on the provider; SSH works (https://docs.primeintellect.ai/faq.md).
  - The availability API needs an API key [V] (returned `{"detail":"Not authenticated"}`), and the listing includes RunPod and Hyperstack among others.
  - 1x H200 price only from third parties, $3.14–4.46 [I] (https://computecomparison.com/provider/primeintellect).
  - VM vs container and ncu depend on the underlying provider [I]. Worth a look after signup; unverified.
- **Lightning AI.**
  - [V]: H200 $4.50/GPU-h on demand for 1x; billed per second; phone verification required; Free tier caps A100/H100/H200 sessions at 4 h; "Bring your own images" is Enterprise-only (https://lightning.ai/pricing).
  - ncu and SXM are not documented [I].
- **TensorDock**: KVM VMs with root [V] (https://www.tensordock.com/), but **no H200** among its 16 models [V, third party: https://gpuperhour.com/providers/tensordock].
- **Thunder Compute**: GPU over TCP.
  - Docs say "**GPU profilers**: use application-level logging … instead" under Known Incompatibilities [V] (https://www.thundercompute.com/docs/compatibility.md).
  - The live `v2/pricing` and `v2/status` API lists no H200 (only H100, A100, L40, A6000) [V].
- **Salad**: consumer GPUs; no H200 found [I].
- **CUDO Compute**: H200 is "Quote on request" [V] (https://www.cudocompute.com/pricing).
- **SF Compute**: 8-GPU node minimum, and H200 had no active market as of March 2026 [I, competitor blog: https://www.spheron.network/blog/spheron-vs-sf-compute/].
- **Hyperbolic / Spheron**:
  - Spheron claims full ncu on its **bare-metal** hosts with `--privileged` (https://www.spheron.network/blog/gpu-profiling-ai-workloads-nsight-compute-pytorch-profiler-guide/, modified 2026-10-19). H200 is $4.80/h with a 20-minute minimum (https://www.spheron.network/gpu-rental/h200/).
  - Whether an H200 instance is bare metal is unverified.
  - Hyperbolic H200 prices conflict ($2.2–3.99) [I].

---

## Recommendation (this slice)

- **Primary: Modal H200.** It has the strongest evidence of any container platform for ncu counters. The driver and SXM are verified. The image runs as-is and pre-builds before Sunday. Billing is per second, and the cost is probably covered by free credit.
  - Accept these gaps: no host root, so no `nvidia-smi -lgc` (rely on the default boost clock and check `nvidia-smi -q -d CLOCK`); `modal shell` instead of SSH; small preemption risk.
- **Backup A (VM with root, best availability hedge): Shadeform.** Top up $20 and launch whichever 1x H200 SXM VM is available (Verda, DO, Nebius or ExcessSupply). Budget about 15 minutes to install driver 580 if the image ships 550 or 570. ncu works as root and `-lgc` is likely.
- **Backup B: Jarvislabs H200 VM** (per minute, root, Docker). Or **DigitalOcean** directly after a $50 prepayment (driver 580 and nvidia-container-toolkit out of the box).
- **Timing-only fallback: RunPod Secure H200 SXM.** Good stock and per-second billing, but no ncu.
- **The other researcher's VM-cloud slice may beat these on clocks and SSH.** Compare before choosing. In particular, Verda and Nebius direct, without Shadeform, may offer images with driver ≥580.

## Step list: Modal (primary)

**Fri/Sat (account and pre-build, a few cents):**

1. Sign up at modal.com with GitHub or Google and add a card (required). Then:
   ```
   pip install modal && modal setup
   ```
2. Create `h200.py`:
   ```python
   import modal
   app = modal.App("okc-h200")
   img = modal.Image.from_registry("lmsysorg/sglang:dev-muse-spark-open")  # add add_python="3.12" only if the build complains
   @app.function(image=img, gpu="H200", timeout=600)
   def smoke():
       import subprocess
       subprocess.run("nvidia-smi; nvidia-smi -q | grep -iE 'product name|power limit|max clocks' ; ncu --version", shell=True)
       # tiny kernel under ncu; must print real metrics, not ERR_NVGPUCTRPERM
       subprocess.run("""python -c "import torch;a=torch.randn(4096,4096,device='cuda',dtype=torch.bfloat16);torch.cuda.synchronize()" ; \
         ncu --set full --clock-control none --launch-count 1 python -c "import torch;a=torch.randn(4096,4096,device='cuda',dtype=torch.bfloat16);(a@a).sum().item()" """, shell=True)
   ```
3. Run `modal run h200.py::smoke` on Saturday.
   - The first run builds and caches the 24 GB image on Modal's builders. Expect it to take a while.
   - The second run should start quickly.
   - Pass criteria: `NVIDIA H200` with a 700 W power limit, driver 610.x, and ncu printing metric tables.
   - If ncu fails on H200, drop Modal for profiling and keep it only for timing.

**Sunday:**

4. Start a long-lived session:
   ```python
   modal.Sandbox.create(app=app, image=img, gpu="H200", timeout=3*3600, cpu=8, memory=65536)
   ```
   Note the `sb-…` id, then `modal shell sb-…` (or have the agent use `sb.exec(...)` / `modal container exec`).
5. Copy files in with a `modal.Volume` (`modal volume put`) or `--add-local`. Results come back the same way.
6. Time CUDA-graph replays of `kernel_fn` as the judge does. For ncu, always pass `--clock-control none`.
7. Terminate the sandbox (`sb.terminate()`) as soon as you're done. Billing is per second.

## Step list: Shadeform VM (backup A)

1. Fri/Sat: sign up at platform.shadeform.ai, verify email, top up $20, add an SSH key. Optionally `pip install shade` CLI or use the MCP server.
2. Sunday: in the Compute Marketplace, filter GPU=H200, 1 GPU, VM, on demand. Pick an available `H200`/`H200_sxm5`. Prefer an OS with the newest CUDA; Verda offers `ubuntu24.04_cuda12.8`.
3. SSH in as `shadeform@ip`, then `sudo -i`.
   - `nvidia-smi`: if the driver is below 580, run `apt-get install -y nvidia-driver-580-server-open` (or `cuda-drivers-580` from NVIDIA's repo), then `reboot` [I].
   - Install Docker and nvidia-container-toolkit if they are missing.
4. Check counters:
   ```
   grep RmProfilingAdminOnly /proc/driver/nvidia/params
   ```
   As root, ncu works regardless of that value. Then:
   ```
   nvidia-smi -pm 1 && nvidia-smi -lgc 1980,1980
   ```
5. Pull and run the image:
   ```
   docker pull lmsysorg/sglang:dev-muse-spark-open   # 24 GB compressed; start this first
   docker run --gpus all --ipc=host --cap-add SYS_ADMIN -it lmsysorg/sglang:dev-muse-spark-open bash
   ```
   Or set it as the Docker launch configuration so the pull starts at boot.
6. Delete the instance from the console when you are done. Billing is per second until deletion.

## Caveats and possibly outdated items

- Every stock observation is a Friday-evening snapshot.
  - RunPod "Low", Vast's 4 SXM offers, Shadeform's "no 1x available" and Lium's two 1x nodes can all change by Sunday.
  - Shadeform's exchange page may lag the live catalog [I].
- The Modal ncu proof is on **B200** and from a third party (GPU MODE KernelBot, September 2026). For H200 it is an inference until the Saturday smoke test passes.
  - KernelBot also found NaN counters with ncu 2026.2 (CUDA 13.3) on Modal. The sglang image's ncu (CUDA 13.0.3, 2025.3.x) is older, which is good. If you see NaNs, use the image's ncu, not a newer one.
- The RunPod ncu evidence is 2024–2025, and the AnswerOverflow pages could only be read through search snippets (a bot wall blocked direct fetches).
- Jarvislabs's "all servers in India" FAQ line and its unpublished driver version are unverified for October 2026.
- On DigitalOcean, the $50 prepayment unlocking Tier 2 is documented as immediate. It is untested here, and new-account fraud checks can still intervene [I].
