# Rental slice: ncu counter access, driver/CUDA 13, clock locking (Opus)

Scope: the two usual failure points for a 1-2 h H200 SXM rental on Sunday 2026-10-25:
(a) Nsight Compute hardware counters (`ncu --set full`), (b) driver >= 580 / CUDA 13.0, plus (c) `nvidia-smi -lgc`.
All sources below were seen on **2026-10-23**. "Verified" = I read it at the URL given (or checked it directly, e.g. the Docker Hub API or a HEAD request). "Inferred" = my reasoning from verified facts, not stated by the provider.

---

## 0. Bottom line

1. **Counters are the filter that rules providers out.** Container-only clouds (RunPod pods, Vast docker instances, serverless) can't give you counter access. You can't add `--cap-add SYS_ADMIN` there and you can't change the host's `NVreg_RestrictProfilingToAdminUsers`. RunPod is reported as blocked repeatedly (2024-04, 2024-12, 2025-05), and I found nothing showing a 2026 change. A VM with root usually works, but not always: **Lambda staff say ncu is not supported on Lambda VMs** (2025-10-01).
2. **Only one provider explicitly documents open counters on single-GPU instances in 2026: Verda (ex-DataCrunch).** Its September 2026 release note says the new Ubuntu 24/26 instance images let any user read the counters, so ncu runs without sudo. Its images ship the 580 driver. **That makes Verda the best choice for this slice.**
3. **Backups are root VMs on the 580 driver where ncu should work but nobody documents it:** Nebius `gpu-h200-sxm` (its `ubuntu24.04-cuda13.0` image ships driver 580.x plus the NVIDIA Container Toolkit, verified; a user also reports Nebius supports profiling), JarvisLabs VM (root, can load kernel modules, per-minute billing), DigitalOcean H200x1 (580 pinned, per-second billing) and Hyperbolic (VM passthrough or bare metal, root). For all of these, ncu is inferred, so test it in the first 5 minutes.
4. **Driver:** CUDA forward compatibility does work on H200 for CUDA 13.0 on **R535 and R570 only**. NVIDIA's table marks `cuda-compat-13-0` compatible on 535+ and 570+. Branches it doesn't list (550, 560, 565, 575) are end of life and unsupported. The sglang image already contains `cuda-compat-13-0`, so the app would run on a 570 host. **ncu is a separate problem:** ncu 2025.3 (the version in the image) is "aligned with CUDA 13.0/R580" and errors on older drivers. NVIDIA says nothing about ncu under forward compat, and profiling cluster-launch graph nodes needs a 580+ driver. **Rent a host that already has 580+**, which is easy in October 2026, or a root VM where you can install 580.159.03 (the runfile is still downloadable).
5. **Clocks:** `-lgc` requires root, which the driver checks as `capable(CAP_SYS_ADMIN)`. It works on root VMs (Crusoe documents it; elsewhere inferred) and not in unprivileged containers. **Trap:** ncu's own `--clock-control` defaulted to **base** until 2025.4, and the image ships ncu 2025.3.x. Pass `--clock-control none` after `nvidia-smi -lgc 1980,1980`, or use ncu 2026.1 or newer, where the default is `boost`.

---

## 1. (a) What ncu counter access actually requires

### 1.1 Mechanism (verified)
- **Who gets access:** NVIDIA's ERR_NVGPUCTRPERM page says root, or any process with `CAP_SYS_ADMIN`, always gets access. **From R565, `CAP_PERFMON` also grants it.**
- **The host switch:** `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in `/etc/modprobe.d/*.conf`, then a reboot (and an initramfs rebuild on some distros). This opens counters to every user.
- **Containers:** "access must be enabled on the host, or the container must be started with the appropriate permissions by passing `--cap-add=SYS_ADMIN` as an admin user."
  - Source: https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters (verified)
- **Driver source code (verified):** In NVIDIA's open kernel module, `os_is_administrator()` is `NV_IS_SUSER()`, which is defined as `capable(CAP_SYS_ADMIN)`. `RS_ACCESS_PERFMON` maps to `capable(CAP_PERFMON)`.
  - Root in a default Docker container doesn't have CAP_SYS_ADMIN, so being uid 0 inside a pod is not enough.
  - Source: https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/kernel-open/nvidia/os-interface.c and `kernel-open/common/inc/nv-linux.h` (fetched raw, main branch)
- **NVIDIA forum, March 2025 (verified):** NVIDIA's felix_dt says you have to enable access outside Docker because the kernel module validates it, and being root inside the container doesn't help. The thread was resolved by launching the container with `--privileged`.
  - https://forums.developer.nvidia.com/t/root-user-ncu-error-no-permission-to-access-gpu-performance-counters/324409
- **How to check:** `grep RmProfilingAdminOnly /proc/driver/nvidia/params`. A value of 1 means admin-only, 0 means open.
  - **R610+ caveat:** this flag no longer reflects capability grants. Those drivers add `/dev/nvidia-caps` nodes (`profiler-context`, `profiler-device`, `trace-device`) that a host admin can chmod or setfacl, and the regkey is "planned for removal in a future release". Source: the same NVIDIA page (verified).
- **Confidential computing disables counters:** In CC mode the performance counters are switched off, so profiling won't work. Source: https://vast.ai/article/Absolute-Security-with-NVIDIA-Confidential-Computing (search snippet, verified).
  - Avoid CC or "attested" instance types. Verda made Confidential Computing generally available in August 2026, so don't pick that SKU.
- **DCGM conflict:** If DCGM profiling metrics are running (dcgm-exporter, nv-hostengine), ncu fails with "Profiling failed because a driver resource was unavailable". Fix: `sudo dcgmi profile --pause`, run ncu, then `--resume`; or stop the exporter.
  - Sources: https://docs.nersc.gov/tools/performance/nvidiaproftools and https://docs.nvidia.com/datacenter/dcgm/latest/reference/command-line-reference/dcgmi/dcgmi-profile.html (search snippets, verified)
  - DigitalOcean's AI/ML image ships `dcgm-exporter` (verified, see §4), and Hyperbolic advertises built-in GPU monitoring. Expect this on those two.
- **Exit codes lie:** ncu can print `==ERROR== ERR_NVGPUCTRPERM` and still exit 0. Grep the output; don't trust the return code.
  - Source: https://github.com/yottalabsai/Profiler/issues/2 (search snippet, verified)

### 1.2 What it means per environment
| Environment | Can you get counters without the provider's help? |
|---|---|
| **VM with GPU passthrough + root** (Verda, Nebius, JarvisLabs VM, DO, Hyperbolic, Hyperstack, Vast VM, AWS/GCP) | Usually yes. The guest loads its own `nvidia.ko`, so you can `sudo ncu`, run `docker run --cap-add SYS_ADMIN`, or set the modprobe flag and reboot (inferred from the mechanism above). **Not guaranteed:** Lambda says its "virtualization topology" blocks ncu (verified, §4). |
| **Bare metal + root** | Yes (inferred, same mechanism). |
| **Unprivileged container** (RunPod pod, Vast docker, Lightning/Modal-style) | Only if the host operator set `RmProfilingAdminOnly=0`, granted CAP_SYS_ADMIN or CAP_PERFMON, or opened the R610 cap nodes. Lium is the one marketplace with a filter for such hosts (verified), but those hosts are rented as the whole machine. |

### 1.3 Workarounds that need no host changes
1. **Pick a host whose operator already opened counters:**
   - Verda instance images, September 2026 (verified).
   - Lium nodes with the "GPU Profiling (ncu)" filter (verified). Whole machine only, so effectively 8x H200.
   - Spheron bare metal (vendor blog claim, inferred).
2. **On your own VM:** use `sudo ncu …`, or `docker run --gpus all --ipc=host --cap-add SYS_ADMIN …`, which is exactly NVIDIA's container recipe. `--cap-add PERFMON` on an R565+ driver should also work. That last one is inferred from the driver source: Docker 20.10 had a runc bug blocking PERFMON (https://github.com/docker/docs/issues/13731), so use a current Docker. `--privileged` is the blunt fallback.
3. **Partial data with no permissions at all (verified, current Profiling Guide v2026.3.1):** "Instruction-level source metrics do not require profiling permissions on the target device when collected through the command line interface." These are the SASS-patching metrics: `smsp__sass_*`, `sass__inst_executed_per_opcode`, and the Source-page per-instruction counts.
   - You don't get SOL/throughput, roofline, PM sampling or warp-stall sampling.
   - Inferred: needs a recent standalone ncu (2026.x, which needs a CUDA-13-compatible driver, i.e. 580+). I didn't check whether ncu 2025.3 in the image honours this.
   - Source: https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html (§2.2.4 footnote 3, §2.4.11)
4. **Without counters:** `nsys` CUDA trace (CUPTI tracing needs no perf counters; only `--gpu-metrics-devices` does, inferred) and CUDA-graph replay timing still work. That covers timing but not `--set full`.

---

## 2. (b) Driver / CUDA 13.0 / forward compatibility

### 2.1 What the image needs (verified via the Docker Hub API, `lmsysorg/sglang:dev-muse-spark-open`)
- **Size and date:** last updated 2026-10-15; amd64 compressed size 23.87 GB (an arm64 variant also exists).
- **Base:** `nvidia/cuda` 13.0.3 cuDNN devel on Ubuntu 24.04.
  - `CUDA_VERSION=13.0.3`, `NV_CUDA_CUDART_VERSION=13.0.96-1`, `torch==2.14.1`, cuDNN 9.14, NCCL 2.28.3.
  - `TORCH_CUDA_ARCH_LIST=9.0;10.0a;10.3a`.
- **Forward compat is built in:** a layer runs `apt-get install cuda-compat-13-0` (about 105 MB). So `/usr/local/cuda-13.0/compat/libcuda.so*` exists in the image.
- **`NVIDIA_REQUIRE_CUDA`:** `cuda>=13.0` OR driver branches 535, 550, 565, 570, 575 (all brands). The container toolkit will therefore **start** the image on those older branches.
- **ncu version:** the image installs `cuda-nsight-compute-13-0=13.0.3-1`, i.e. ncu 2025.3.x (the CUDA 13.0 line; the exact sub-version is inferred).
- Command used: `curl https://hub.docker.com/v2/repositories/lmsysorg/sglang/tags/dev-muse-spark-open/images` and reading the layer `instruction`s.

### 2.2 NVIDIA's forward-compat matrix (verified; page last updated 2026-09-09)
Source: https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html

| compat package | 535+ | 570+ | 580+ | 590+ | 595+ | 610+ | 615+ |
|---|---|---|---|---|---|---|---|
| cuda-compat-13-0 | C | C | N/A (native) | X | X | X | X |
| cuda-compat-13-4 | C | C | C | C | C | C | N/A |

- **Unlisted branches:** "Branches not listed in the table above are end of life and are not supported targets." That covers 550, 560, 565 and 575.
- **Which GPUs:** only "NVIDIA Data Center GPUs", select NGC-Server-Ready RTX, and Jetson. H200 isn't named, but it is a data-center GPU (inferred, safe).
- **Limitations:** no OpenGL/Vulkan interop, and features that need kernel-mode support don't work. **The page doesn't mention profilers, CUPTI or Nsight at all.**
- **Containers:** the CUDA Compatibility FAQ says forward compat works in containers built on official CUDA base images, and "the NVIDIA Container Toolkit has logic to correctly load the required libraries" (verified, https://docs.nvidia.com/deploy/cuda-compatibility/frequently-asked-questions.html).
  - Container Toolkit 1.17.4 disabled compat-lib mounting.
  - 1.17.5 re-added it as an `enable-cuda-compat` hook.
  - 1.17.7 added `cuda-compat-mode` (default `ldconfig`), and 1.17.8 fixed a bug in that default.
  - Use 1.17.8 or newer (verified, https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/1.17.8/release-notes.html).
  - Manual fallback: `export LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat:$LD_LIBRARY_PATH` (verified, https://docs.neutree.ai/1.1.1/user_guide/faq/vllm-cuda13-driver-too-old/).

**Answer to "does cuda-compat 13.0 run on older R5xx on H200?"** Yes, officially on R535 and R570. Not supported on 550, 565 or 575, even though the image's requirement string lets the container start there.

### 2.3 Why compat is not enough for this job
- **ncu versus the driver:** NVIDIA's veraj, 2025-12-05: "Nsight Compute 2025.3.1.0 is aligned with CUDA 13.0/R580 driver … you need to use driver after R580." On a 550 driver it fails with "Cuda driver is not compatible with Nsight Compute". https://forums.developer.nvidia.com/t/ncu-and-driver-compatibility/353668 (verified)
  - The current release notes say "Nsight Compute requires a CUDA driver that is compatible with CUDA 13".
  - Whether a compat `libcuda` on top of a 570 kernel driver satisfies that is **not documented anywhere I found (unverified)**.
- **Graphs with clusters:** "On drivers older than 580, profiling CUDA graph kernel nodes doing cluster launches is not supported." https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html (verified). Hopper kernels with TMA multicast use clusters, and the judge times CUDA graphs.
- **Timing fidelity:** the judge runs 580.159.03, and compat leaves the old kernel driver underneath (inferred).
- **Option on a root VM with a pre-580 driver:**
  - The runfile `https://us.download.nvidia.com/tesla/580.159.03/NVIDIA-Linux-x86_64-580.159.03.run` exists: HEAD returns 200, 398 MB, Last-Modified 2026-04-24 (verified).
  - Release notes: https://docs.nvidia.com/datacenter/tesla/tesla-release-notes-580-159-03/index.html (dated 2026-04-28, verified via search).
  - Ubuntu also ships `nvidia-driver-580-server` for noble and resolute (verified via search, ubuntuupdates.org).
  - Install with `--dkms` and reboot; that's about 5-10 minutes (inferred).
  - On multi-GPU HGX VMs, `nvidia-fabricmanager` must match the driver exactly, or CUDA fails with error 802 "system not yet initialized" (verified: https://forums.developer.nvidia.com/t/error-802-system-not-yet-initialized-cuda-11-3/234955 and DigitalOcean's 802 doc). 1-GPU VMs normally don't run FM in the guest (inferred).
- **CUDA 13.0 GA needs 580.65.06 or newer** (verified via search snippet, https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/).

### 2.4 Who ships 580+ by default (October 2026)
See the matrix in §4. Verda, Nebius (cuda13.0 image), DigitalOcean, Hyperstack (R595) and RunPod (selectable) all do. JarvisLabs, Hyperbolic and Lambda: unknown.

---

## 3. (c) Clock locking
- **`nvidia-smi -lgc` / `-rgc`:** "Supported on Volta+. Requires root." (verified, https://docs.nvidia.com/deploy/nvidia-smi/index.html)
  - `-lmc` "does not work on GPUs based on NVIDIA Hopper architectures; use --lock-memory-clocks-deferred". You don't need it: HBM runs at a fixed clock (inferred).
- **"Root" means CAP_SYS_ADMIN** at the driver level (verified from source, §1.1). So it works in a root VM or on bare metal, and not in an unprivileged pod (inferred).
  - Crusoe documents `sudo nvidia-smi -pm 1` + `sudo nvidia-smi -lgc …` on its VMs, with H100 SXM5 max SM 1980 MHz (verified, https://docs.crusoecloud.com/compute/virtual-machines/optimizing-gpus).
  - AWS documents `nvidia-smi -ac` on EC2 (verified, https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/optimize_gpu.html).
- **ncu's own lock:**
  - Profiling guide: "Nsight Compute locks SM clocks by default". To compare with other tools, "lock clocks with nvidia-smi externally before profiling and use --clock-control none".
  - ncu 2025.4 added boost locking ("boost and force-boost options on supported drivers").
  - **ncu 2026.1 changed the default to `boost`. Before that the default was `base`.** `force-boost` needs driver 560+ on Ampere and newer.
  - **The image ships ncu 2025.3.x, which defaults to base clocks**, well below the judge's 1980 MHz.
  - Sources: https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html and the release notes (both verified).
  - Inferred: a user who has counter permission can let ncu lock clocks even without `-lgc`. NVIDIA's vGPU note says "Enabling profiling for a VM also allows the VM to lock clocks" (Profiling Guide §2.7.1, verified).

---

## 4. Provider × (ncu, driver, clocks) matrix

Legend: OK = works or is documented; ~ = probable but not documented; NO = blocked or reported blocked; ? = unknown.

| # | Provider / product | H200 SXM 1x on-demand | Env | ncu `--set full` | Driver default (Oct 2026) | `-lgc 1980` | Notes |
|---|---|---|---|---|---|---|---|
| 1 | **Verda (ex-DataCrunch), 1x H200 SXM5 141GB instance** | Yes, listed on https://verda.com/pricing (1x **$5.888/h** on-demand, $2.944 spot; trackers show $4.59-5.72, prices are dynamic) | KVM VM, root | **OK, verified.** Release notes, Sept 2026: "New instance images let any user on the instance read NVIDIA GPU hardware performance counters, so … Nsight Compute run without sudo. Applies to current Ubuntu 24 and 26 images." https://docs.verda.com/welcome-to-verda/release-notes/ The 2025-12-17 B200/B300 blog said the same for B200/B300 VMs. | **580, verified:** "Ubuntu (24.04) with CUDA 13.0/12.8 toolkit with the latest NVIDIA driver versions (580)" https://verda.com/blog/nvidia-b200-and-b300-gpu-architecture-and-software-stack. Instant-cluster images, Oct 2026: "NVIDIA 580 open driver", CUDA 13.4 https://docs.verda.com/welcome-to-verda/release-notes/instant-clusters/ | ~ (root VM, inferred) | Pick the Ubuntu 24 image; don't pick a Confidential Computing SKU. Billing granularity isn't stated on the pricing page (other slice). |
| 2 | **Nebius, `gpu-h200-sxm` preset `1gpu-16vcpu-200gb`** | Yes, 1-GPU preset exists (Shadeform and Northflank list it; $3.65 on Shadeform; Nebius on-demand ~$4.50 per trackers, unverified) | VM, root | **~ (inferred + third-party).** A Lambda forum user (2025-09-29) wrote that "Lightning and Nebius support profiling" https://deeptalk.lambda.ai/t/nvidia-profiling-support/4763. No Nebius document found. | **580.x, verified:** `ubuntu24.04-cuda13.0` = driver 580.x and is the recommended image for `gpu-h200-sxm`; `ubuntu24.04-cuda12` = 570.x; `ubuntu24.04-cuda13-latest` = "latest available". GPU images include the NVIDIA Container Toolkit. https://docs.nebius.com/compute/storage/boot-disk-images | ~ (root VM) | Choose the `cuda13.0` image, **not** `cuda12` (570). |
| 3 | **JarvisLabs VM, H200 SXM** | Yes, **$4.59/h**, "Billed by the minute", no minimum (https://jarvislabs.ai/vm); "Jarvislabs runs H200 SXM" (https://jarvislabs.ai/blog/h200-price, updated 2026-10-20) | VM, root via sudo, "patch the kernel and load your own modules", own Docker daemon | ~ (root VM, inferred) | ? not stated; root lets you install 580.159.03 | ~ | They also sell containers; pick **VM**. |
| 4 | **DigitalOcean GPU Droplet, H200 x1** | Yes, **$4.47/GPU/h**, "billed per second with a 5-minute minimum" (https://www.digitalocean.com/pricing/gpu-droplets) | VM, root | ~ (inferred). Image ships `dcgm-exporter`, so pause or stop it before running ncu. | **580, verified:** AI/ML-ready image = Ubuntu 24.04 + `nvidia-driver-pinning-580` + `cuda-toolkit-13-1` + `nvidia-container-toolkit 1.19.1`; FM 580.173.02 on 8x ("Last verified 24 Aug 2026") https://docs.digitalocean.com/products/droplets/getting-started/recommended-gpu-setup/ | ~ | The single-GPU slug is `gpu-h100x1-base` even for H200. Avoid the "inference-optimized" image (driver 575.51.03). New-account GPU limits: unknown. |
| 5 | **Hyperbolic on-demand H200** | Listed at $2.49/h in its quickstart (verified snippet); SXM not stated | VM "full bare-metal passthrough", or bare metal in some EU/UK regions; "Full SSH root access"; Docker preinstalled (https://hyperbolic.ai/docs/on-demand/overview) | ~ (inferred) | ? "NVIDIA drivers preinstalled", version not stated | ~ | Hourly billing. Built-in GPU monitoring may hold DCGM profiling resources (inferred). |
| 6 | Hyperstack, H200 SXM | 1x availability unclear (pricing page lists $3.50/h for H200 SXM; may be 8x only) | VM, root | ~ (inferred) | **R595 + CUDA 13.2 image on Ubuntu 24.04, verified;** R535/CUDA 12.2 also offered https://docs.hyperstack.cloud/docs/hardware/gpu-driver-compability/ | ~ | Pick the R595 image. |
| 7 | Vast.ai **VM** instances | Host-dependent; H200 VM hosts are likely rare (Vast discourages VMs on multi-GPU datacenter hosts, verified https://docs.vast.ai/host/vms) | KVM VM | ~ Vast's own docs: "Profile CUDA applications with full system access and hardware counters"; the Ubuntu 22.04 VM template's use case is "CUDA performance profiling" (https://docs.vast.ai/linux-virtual-machines, https://github.com/vast-ai/docs/blob/main/guides/instances/virtual-machines.mdx) | Host-dependent; filter `driver_version` / `cuda_vers` (alias of `cuda_max_good`) and `vms_enabled=true` (verified in vast-cli source) | ~ | SSH-only launch mode; slower boot. |
| 8 | Lium (Bittensor SN51) | **Profiling nodes are rented as the whole machine only**, i.e. 8x H200 | container on an opted-in host | **OK, verified** on nodes under the "GPU Profiling (ncu)" filter (host set `RmProfilingAdminOnly=0`) https://docs.lium.io/pod-users/gpu-profiling, https://docs.lium.io/providers/nodes/gpu-profiling | "Max CUDA driver" shown per pod | ? | Expensive for 1-2 h if only 8x nodes are available. |
| 9 | Crusoe | H200 only as `h200-141gb-sxm-ib.8x` (verified snippet, docs.crusoecloud.com VM overview) | VM, root | ~ Crusoe support article on enabling counters for non-admins (H100 example; returned 403 to me, snippet only) | ? | **OK, documented** `sudo nvidia-smi -lgc` (verified) | 8x only. |
| 10 | RunPod pods (Secure/Community) | Yes, 1x H200 SXM | unprivileged container | **NO (reported).** Community answer (thread 2024-04-03): "can't be done on RunPod as containers are not privileged", and exposing `--cap-add=SYS_ADMIN` would be a security risk. ThunderKittens #73 (2024-12-01). Thread "Is it possible to do GPU profiling on Runpod's pods" (2025-05-20). Nothing newer found. https://github.com/HazyResearch/ThunderKittens/issues/73 | **580/595 selectable, verified (third party):** H200 stock under CUDA labels 13.0 and 13.2 on 2026-10-14 (https://github.com/zaitrarrio/fastvideo-rs/pull/112); a pod created with `minCudaVersion:"13.0"` landed on **driver 580.159.04** on 2026-10-07 (https://github.com/nomadoor/Kura/pull/108). `allowedCudaVersions` is an exact match; use `minCudaVersion`. | NO (inferred: needs CAP_SYS_ADMIN) | Fine for graph-replay timing and nsys. RunPod Bare Metal (full access) is 3-24-month reservations, so disqualified. |
| 11 | Lambda Cloud on-demand | (other slice) | VM | **NO, verified staff statement:** "With how our virtualization topology currently works nsight compute is not currently supported." (Hayden, 2025-10-01) https://deeptalk.lambda.ai/t/nvidia-profiling-support/4763 | ? | ? | Proof that "VM + root" doesn't guarantee counters. |
| 12 | Vast docker, Modal / serverless, Lightning | varies | container | NO / ? Vast docker: no documented cap-add (docs list only env, hostname and ports as options). Spheron's 2026 guide: "Most serverless GPU platforms block hardware counter collection." Lightning: the Lambda-forum user claims it works, but I found no doc. | varies | NO | Not recommended for this slice. |
| 13 | AWS p5e/p5en, GCP a3-ultra, Azure ND H200 v5, OCI BM.GPU.H200.8 | 8x only (~$10/GPU-h), and new accounts need quota | VM/BM, root | ~/OK (root; AWS documents clock setting) | GCP DLVM: 570 images deprecated in favour of 580; OCI H200 guide baseline 580/590 (search snippets) | OK (AWS doc) | Quota approval takes days, so disqualified for Sunday. |

---

## 5. Ranking for this slice (ncu + driver + clocks, single H200 SXM)
1. **Verda 1x H200 SXM5 VM.** It's the only single-GPU H200 product with a 2026 provider statement that counters are open on the instance images. It also ships the 580 driver and gives root, so `-lgc` should work.
2. **Nebius `gpu-h200-sxm` 1-GPU with `ubuntu24.04-cuda13.0`.** Driver 580.x and the Container Toolkit are verified, root is available, and a third party says profiling works.
3. **JarvisLabs H200 SXM VM.** Root and kernel modules are allowed, billing is per minute, and you can install any driver. ncu is inferred.
4. **DigitalOcean H200x1.** The 580 stack is verified, billing is per second, and you get root. ncu is inferred, and you need to pause DCGM first.
5. **Hyperbolic H200 VM or bare metal.** Root and Docker are preinstalled. ncu and the driver are inferred or unknown, and billing is hourly.

Use RunPod only as a no-profiling fallback for graph-replay timing on driver 580.159.04-class hosts.

**Do a dry run on Saturday.** On rank 1 or 2, a 10-minute check costs about $1 with per-second or per-minute billing. It turns every "~" above into a fact before Sunday.

---

## 6. First-10-minutes checklist (run on the rented box; cancel if a check fails)
```bash
# 1. Right part, driver, CC off, fabric OK
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit,memory.total --format=csv
#    expect: NVIDIA H200, >=580.x, 1980 MHz, 700 W, ~143771 MiB  (NVL would show 600 W; GH200 differs)
nvidia-smi conf-compute -f 2>/dev/null   # expect CC OFF
grep RmProfilingAdminOnly /proc/driver/nvidia/params   # 0 = open; 1 = need sudo/--cap-add
systemctl list-units | grep -i -E 'dcgm|nv-hostengine'  # if present: sudo dcgmi profile --pause

# 2. Clocks (root VM)
sudo nvidia-smi -pm 1 && sudo nvidia-smi -lgc 1980,1980 && nvidia-smi --query-gpu=clocks.sm --format=csv

# 3. Container + counters (in parallel: start the 24 GB pull first)
docker pull lmsysorg/sglang:dev-muse-spark-open
docker run --rm --gpus all --ipc=host --cap-add SYS_ADMIN lmsysorg/sglang:dev-muse-spark-open bash -lc '
  ncu --version
  ncu --set full --clock-control none -c 1 python3 -c "import torch;a=torch.randn(4096,4096,device=\"cuda\",dtype=torch.bfloat16);(a@a).sum().item()" 2>&1 | tee /tmp/ncu.txt
  ! grep -q "==ERROR==" /tmp/ncu.txt && echo NCU_OK'
```
- If `driver_version` is below 580 on a root VM, install 580.159.03 (runfile above, `--dkms`) and reboot.
- If you can't upgrade, the app still runs through the image's `cuda-compat-13-0` on R535/R570. ncu under compat is unverified; try it, and if it fails, use the 580 path.
- ncu in the image (2025.3.x) defaults to `--clock-control base`. Always pass `--clock-control none` after `-lgc 1980,1980`, or install ncu 2026.x, where the default is `boost`.

---

## 7. Open questions / risks
- **Nebius, JarvisLabs, DO, Hyperbolic and Hyperstack:** no provider document confirms ncu works. Lambda shows a root VM can still block it. Only a dry run settles this.
- **Verda:** the September 2026 note covers "current Ubuntu 24 and 26 images". I didn't check whether every H200 host or region is on those images. Billing granularity and Sunday stock belong to the other slices.
- **ncu with forward-compat libcuda on an R570 kernel driver:** no NVIDIA statement either way.
- **Permission-free "instruction-level source metrics":** documented in the 2026.3.1 guide. Which ncu version introduced it is not checked.
- **RunPod:** the newest blocking report is May 2025. A 2026 policy change is possible but I found no evidence.

## 8. Source index (all seen 2026-10-23)
- NVIDIA ERR_NVGPUCTRPERM: https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters
- NVIDIA open kernel modules (admin = CAP_SYS_ADMIN, perfmon = CAP_PERFMON): https://github.com/NVIDIA/open-gpu-kernel-modules (kernel-open/nvidia/os-interface.c, kernel-open/common/inc/nv-linux.h)
- NVIDIA forum, root in docker: https://forums.developer.nvidia.com/t/root-user-ncu-error-no-permission-to-access-gpu-performance-counters/324409
- NVIDIA forum, ncu 2025.3 needs R580: https://forums.developer.nvidia.com/t/ncu-and-driver-compatibility/353668
- CUDA forward compatibility (updated 2026-09-09): https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html ; FAQ: https://docs.nvidia.com/deploy/cuda-compatibility/frequently-asked-questions.html
- Container Toolkit 1.17.x notes: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/1.17.8/release-notes.html
- Neutree CUDA 13 on an old driver: https://docs.neutree.ai/1.1.1/user_guide/faq/vllm-cuda13-driver-too-old/
- Nsight Compute release notes: https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html ; CLI: https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html ; Profiling Guide v2026.3.1: https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
- nvidia-smi: https://docs.nvidia.com/deploy/nvidia-smi/index.html
- Driver 580.159.03: https://docs.nvidia.com/datacenter/tesla/tesla-release-notes-580-159-03/index.html ; runfile HEAD 200: https://us.download.nvidia.com/tesla/580.159.03/NVIDIA-Linux-x86_64-580.159.03.run
- Image metadata: https://hub.docker.com/v2/repositories/lmsysorg/sglang/tags/dev-muse-spark-open/images
- Verda: https://docs.verda.com/welcome-to-verda/release-notes/ ; https://docs.verda.com/welcome-to-verda/release-notes/instant-clusters/ ; https://verda.com/blog/nvidia-b200-and-b300-gpu-architecture-and-software-stack ; https://verda.com/pricing
- Nebius: https://docs.nebius.com/compute/storage/boot-disk-images
- Lambda forum: https://deeptalk.lambda.ai/t/nvidia-profiling-support/4763
- JarvisLabs: https://jarvislabs.ai/vm ; https://jarvislabs.ai/blog/h200-price
- DigitalOcean: https://docs.digitalocean.com/products/droplets/getting-started/recommended-gpu-setup/ ; https://www.digitalocean.com/pricing/gpu-droplets
- Hyperbolic: https://hyperbolic.ai/docs/on-demand/overview
- Hyperstack: https://docs.hyperstack.cloud/docs/hardware/gpu-driver-compability/
- Vast: https://docs.vast.ai/linux-virtual-machines ; https://docs.vast.ai/host/vms ; https://github.com/vast-ai/docs/blob/main/guides/instances/virtual-machines.mdx ; https://github.com/vast-ai/vast-cli (vast.py fields)
- Lium: https://docs.lium.io/pod-users/gpu-profiling ; https://docs.lium.io/providers/nodes/gpu-profiling
- Crusoe: https://docs.crusoecloud.com/compute/virtual-machines/optimizing-gpus ; https://support.crusoecloud.com/hc/en-us/articles/47795028185115 (403; snippet only)
- RunPod evidence: https://github.com/HazyResearch/ThunderKittens/issues/73 ; https://github.com/nomadoor/Kura/pull/108 ; https://github.com/zaitrarrio/fastvideo-rs/pull/112 ; AnswerOverflow threads 1225015304682471454 / 1312830525496365217 / 1374250804759892008 (blocked by Vercel checkpoint; content from search snippets; dates decoded from Discord snowflakes)
- Spheron 2026 profiling guide (vendor): https://www.spheron.network/blog/gpu-profiling-ai-workloads-nsight-compute-pytorch-profiler-guide/
- DCGM conflict: https://docs.nersc.gov/tools/performance/nvidiaproftools ; https://docs.nvidia.com/datacenter/dcgm/latest/reference/command-line-reference/dcgmi/dcgmi-profile.html
- AWS GPU clocks: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/optimize_gpu.html
