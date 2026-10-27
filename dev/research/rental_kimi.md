# Renting one NVIDIA H200 SXM5 for kernel profiling on Sunday 2026-10-25

**Research date:** 2026-10-23  
**Target:** one H200 SXM5 141 GB for 1–2 hours, from Germany, with Docker, SSH, driver R580+, and working `ncu --set full`.

## Bottom line

1. **Primary: Verda `1H200.141S.44V`, but only if the official console has on-demand stock and the account already has GPU quota.** It is the only shortlisted provider with current, explicit documentation that its GPU images allow non-admin users to read NVIDIA hardware counters, including `RmProfilingAdminOnly: 0` and a working Nsight Compute example. Use a current Ubuntu 24 + CUDA 13.0 + Docker image. [V: [Verda Nsight guide](https://docs.verda.com/cpu-and-gpu-instances/profile-with-nsight/), [instance API](https://api.verda.com/v1/instance-types)]
2. **Backup: Nebius `gpu-h200-sxm` / `1gpu-16vcpu-200gb`.** It has a single-H200 VM in four regions, an H200-recommended stable image with driver 580.x and NVIDIA Container Toolkit, per-second billing, and unusually clear self-service onboarding. Its weakness is that I found provider-owned Nsight coursework for Nebius Soperator, not proof of `ncu --set full` on this exact standalone H200 VM. Make the backup conditional on an immediate counter canary. [V: [VM types](https://docs.nebius.com/compute/virtual-machines/types), [boot images](https://docs.nebius.com/compute/storage/boot-disk-images), [Nebius profiling course](https://github.com/nebius/nebius-ps-services/blob/main/courses/README.md)]
3. **Create both accounts and check capacity today, not Sunday.** If Verda is out of stock or requires a quota review, Nebius becomes the primary choice immediately. Use **on-demand**, not spot/preemptible capacity. If both fail, Crusoe is an expensive 8-GPU fallback; Vast.ai is only worth trying with `vms_enabled=true`, driver R580+, and an immediate profiling test. **[I: recommendation]**
4. **No public source guarantees Sunday inventory.** Third-party trackers currently report sold-out or stale offers and conflict with official prices/features. The official Verda console and Nebius Capacity Dashboard are authoritative at launch time. I did not create an account or rent hardware, so exact patch driver, live stock, and the actual `ncu --set full` result remain to be smoke-tested. **[I: research limitation]**

### Evidence notation

Every linked source below was **seen on 2026-10-23**. A source's older publication/update date is called out where material.

- **V** = verified statement from provider documentation, provider-owned code, or NVIDIA documentation at the linked URL.
- **T** = a third-party tracker, forum, or hands-on report says this at the linked URL. It is evidence, but not independent confirmation of current stock or of every host.
- **I** = inference or operational recommendation; there is no direct provider promise.
- Prices below are USD before VAT/tax unless stated otherwise. Two-hour totals are arithmetic estimates **[I]**, not quotes.

## Ranked shortlist

| Rank / provider / product | Exact GPU and rental size | Price and billing | VM / SSH / Docker | Nsight Compute counter evidence | Driver evidence | Signup and Sunday availability |
|---|---|---|---|---|---|---|
| **1. Verda — `1H200.141S.44V`** | **V:** API says `1x H200 SXM5 141GB`, 44 CPUs, 170 GB RAM, “Dedicated Hardware Instance.” [API](https://api.verda.com/v1/instance-types) | **V:** **$5.888/GPU-h**, about **$11.776 for 2 h**. Prepaid **10-minute increments**; unused portions of terminated increments are refunded next billing period. [API/pricing](https://verda.com/pricing), [instance setup](https://docs.verda.com/cpu-and-gpu-instances/set-up-a-gpu-instance/), [billing](https://docs.verda.com/welcome-to-verda/pricing-and-billing/) | **V:** Full Linux instance with **root SSH**; current image list includes `24.04.cuda13.0.docker`. A provider H200/SGLang guide demonstrates `docker pull` and `docker run --gpus all --ipc=host` (older, 2025-01-08). [SSH](https://docs.verda.com/cpu-and-gpu-instances/connecting-to-your-verda-server/), [API](https://api.verda.com/v1/instance-types), [Docker/H200 guide](https://verda.com/blog/deepseek-v3-llm-nvidia-h200-gpu-inference-benchmarking) | **Strongest.** **V:** current Ubuntu 24/26 images allow non-admin hardware-counter access by default; Nsight tools are preinstalled, `RmProfilingAdminOnly` is 0, and the guide shows a successful `ncu` capture plus recovery steps. September 2026 release notes confirm the change. `--set full` still needs a local canary **[I]**. [Nsight guide](https://docs.verda.com/cpu-and-gpu-instances/profile-with-nsight/), [release notes](https://docs.verda.com/welcome-to-verda/release-notes/) | **V:** API advertises CUDA 13.0 and CUDA-13.0-Docker images. NVIDIA maps CUDA 13.0 to R580 and CUDA 13.x minor compatibility to driver >=580. **I:** expect an R580-branch driver, but the exact current patch (including whether it is 580.159.03) is unpublished; check `nvidia-smi`. Root can upgrade if needed. [API](https://api.verda.com/v1/instance-types), [NVIDIA compatibility](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) | **V:** docs say account + instance can be ready in minutes; prepaid card top-up supported. Every account has quotas; increases are typically reviewed in **about one business day**, so a required increase is a weekend blocker. **T:** a tracker said “20 listed, none in stock,” but its price and billing claims conflict with official docs, so treat this only as a warning to check the console. [setup](https://docs.verda.com/cpu-and-gpu-instances/set-up-a-gpu-instance/), [quotas](https://docs.verda.com/welcome-to-verda/quotas/), [third-party stock page](https://gpuperhour.com/providers/verda/h200-sxm) |
| **2. Nebius — `gpu-h200-sxm` / `1gpu-16vcpu-200gb`** | **V:** one NVIDIA H200 NVLink GPU, 16 vCPUs, 200 GiB RAM. The platform ID is `gpu-h200-sxm`; 1-GPU and 8-GPU presets exist in `eu-north1`, `eu-north2`, `eu-west1`, and `us-central1`. [VM types](https://docs.nebius.com/compute/virtual-machines/types) | **V:** **$5.40/GPU-h**, about **$10.80 for 2 h**; **1-second billing unit**, hourly pricing unit. Dynamic preemptible pricing starts at $0.79 but is unsuitable for a fixed benchmark window. [Compute pricing](https://docs.nebius.com/compute/resources/pricing) | **V:** standalone VM, SSH key, and passwordless-sudo cloud-init option. The recommended GPU image includes **NVIDIA Container Toolkit**. **I:** Docker can be used with full guest privileges; install Docker Engine first if it is absent. [VM creation](https://docs.nebius.com/compute/virtual-machines/create), [boot images](https://docs.nebius.com/compute/storage/boot-disk-images) | **Conditional, not proven on this SKU.** **V:** Nebius’s own 2026 performance course installs Nsight, captures Compute reports, and explicitly checks kernels/NVTX/hardware counters on Nebius Soperator. **I:** that demonstrates Nebius infrastructure can support counters, not that the standalone H200 VM is configured correctly. Use `sudo ncu` if restricted, or set `NVreg_RestrictProfilingToAdminUsers=0` and reboot. [Nebius course](https://github.com/nebius/nebius-ps-services/blob/main/courses/README.md), [NVIDIA permissions](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters) | **Best documented.** **V:** H200-recommended stable family `ubuntu24.04-cuda13.0` contains **driver 580.x**, CUDA Toolkit 13.0, and NVIDIA Container Toolkit. Stable families pin versions; the exact 580 patch is not printed on the page. Avoid `ubuntu24.04-cuda12`, which is 570.x. [boot images](https://docs.nebius.com/compute/storage/boot-disk-images) | **V:** individual signup via Google/GitHub/Microsoft; card setup charges **$25 into balance**. Self-service advertises no sales approval/waitlist for up to 32 GPUs and immediate deployment after >=$25 is added. Check Administration → Capacity Dashboard for current physical capacity and quota. **T:** tracker showed one H200 offer, but at the old fixed $2.45 spot rate, so it does not prove current on-demand stock. [signup](https://docs.nebius.com/signup-billing/sign-up), [self-service](https://nebius.com/self-service), [capacity advisor](https://docs.nebius.com/compute/virtual-machines/capacity-advisor), [third-party stock page](https://gpuperhour.com/providers/nebius/h200-sxm) |
| **3. Crusoe — 8× H200 141GB SXM VM** | **V:** official pricing FAQ lists **8 GPUs**, not a 1-GPU H200 slice. This meets the brief only by renting the whole node. [pricing FAQ](https://support.crusoecloud.com/hc/en-us/articles/37421109850907-FAQ-Determining-On-Demand-Pricing-for-Crusoe-Offerings) | **V:** **$4.29/GPU-h × 8 = $34.32/h**, about **$68.64 for 2 h**. Current pricing page says on-demand can bill **per second**, no minimum commitment and no setup fee. [pricing FAQ](https://support.crusoecloud.com/hc/en-us/articles/37421109850907-FAQ-Determining-On-Demand-Pricing-for-Crusoe-Offerings), [current pricing](https://www.crusoe.ai/cloud/pricing) | **V:** VM with SSH to `ubuntu`, sudo to root. **I:** root permits installation of Docker/NVIDIA Container Toolkit; I did not find a current H200-specific Docker image/driver manifest. [root/SSH](https://support.crusoecloud.com/hc/en-us/articles/31998746536091-How-To-Resolve-Root-Access-Issues) | **Good explicit recovery evidence.** **V:** provider’s March 2026 guide sets `NVreg_RestrictProfilingToAdminUsers=0`, updates initramfs, reboots, and shows `ncu --query-metrics` returning hardware counters. The example is H100, so H200 + `--set full` still needs a canary **[I]**. [counter guide](https://support.crusoecloud.com/hc/en-us/articles/47795028185115-How-To-Enable-NVIDIA-GPU-Performance-Counters-for-Non-Admin-Users) | **I:** I did not find the current H200 default driver in public docs. **V:** Crusoe documents Ubuntu 22.04 as 570/CUDA 12.8 and Ubuntu 24.04 as **580 LTS/CUDA 13.x**, but that statement is explicitly for a **B200** image, so do not generalize it to H200 **[I]**. Choose a compatible Ubuntu 24 image or upgrade as root. [driver/image note](https://support.crusoecloud.com/hc/en-us/articles/50744284410011-B200-VM-Unreachable-After-Reboot-Due-to-Unsupported-Ubuntu-22-04-Driver-Stack) | **V:** product page says HGX H200 “available now,” but that is not an inventory guarantee. **T:** tracker showed no stock and a conflicting $6.00 price, so only the console can settle actual availability. Signup/KYC timing was not verified and must be tested before relying on it. [H200 product](https://www.crusoe.ai/cloud/gpus/nvidia-h200), [third-party stock page](https://gpuperhour.com/providers/crusoe/h200-sxm), [status](https://status.crusoecloud.com/) |
| **4. Vast.ai — VM-capable marketplace host only** | **V:** marketplace supports full VMs as well as Docker instances. Filter **H200 SXM, 1 GPU, on-demand, verified host, `vms_enabled=true`**; do not accept H200 NVL or an ordinary Docker offer. Actual matching stock is unverified **[I]**. [VM docs](https://docs.vast.ai/guides/instances/virtual-machines), [offer schema](https://docs.vast.ai/api-reference/search/search-offers) | **V:** per-second compute billing; storage continues even while stopped and bandwidth can be extra. **T:** on **2026-10-03**, a search snapshot had four rentable 1-GPU H200 offers, floor **$3.56/h** (**$7.12/2 h** at that dated floor). This is not a current quote. [pricing](https://docs.vast.ai/guides/instances/pricing), [dated comparison](https://gpuinsights.net/runpod-vs-vast-ai-vs-lambda-labs-2026/) | **V:** full VM supports systemd, nested Docker and `ptrace`; Ubuntu 22.04 VM includes CUDA/Docker and is explicitly suggested for “CUDA performance profiling.” SSH is the only VM launch mode. [VM docs](https://docs.vast.ai/guides/instances/virtual-machines), [SSH](https://docs.vast.ai/guides/instances/connect/ssh) | **Mixed and host-specific.** **T:** a hands-on repo reports successful `ncu --set full` on Vast.ai Ubuntu VMs, with Ncu 2025.3 and driver **580.82.07** (tested RTX 3060/4090, not H200). **T:** a January 2026 GPU MODE summary also reports a user having Nsight issues on Vast.ai. Therefore a working counter canary on the exact H200 host is mandatory. [profiling repo](https://github.com/ekrim/kernel-profiling), [community summary](https://news.smol.ai/issues/26-01-19-not-much/) | **V:** offer API exposes both `driver_version` and `vms_enabled`. **I:** inspect/filter these before renting and require driver >=580; there is no platform-wide default to rely on. Do not assume container-root can upgrade the host kernel driver. [offer schema](https://docs.vast.ai/api-reference/search/search-offers), [CUDA compatibility](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) | **V:** credits are required up front; API access now requires an API key, so anonymous live-offer verification failed. **I:** individual signup is likely quick, but verification was not tested. **V:** status page said fully operational, 99.95% over 30 days; this says nothing about H200 stock. [pricing/credits](https://docs.vast.ai/guides/instances/pricing), [API authentication](https://docs.vast.ai/api-reference/authentication), [status](https://status.vast.ai/) |

## Cost details for the 1–2 hour session

These are **[I]** calculations from the linked official unit prices; they exclude VAT and any extra test time.

- **Verda:** $5.888 × 2 = **$11.776 compute**. A 100 GiB NVMe volume at $0.20/GiB-month is about **$0.055 for 2 h**, or **$11.83 total**. [pricing](https://verda.com/pricing)
- **Nebius:** $5.40 × 2 = **$10.80 compute**. A 100 GiB network SSD at $0.071/GiB per 730 h is about **$0.019 for 2 h**, or **$10.82 total**. The initial $25 card charge becomes balance rather than an extra fee. [compute/storage pricing](https://docs.nebius.com/compute/resources/pricing), [signup](https://docs.nebius.com/signup-billing/sign-up)
- **Crusoe:** 8 × $4.29 × 2 = **$68.64 compute**. A 100 GiB persistent disk at $0.08/GiB-month adds about **$0.022 for 2 h**, or **$68.66 total**. [pricing FAQ](https://support.crusoecloud.com/hc/en-us/articles/37421109850907-FAQ-Determining-On-Demand-Pricing-for-Crusoe-Offerings)
- **Vast.ai:** the dated $3.56/h floor would be **$7.12/2 h**, but the selected host’s current compute, storage, and bandwidth rates must be summed in the console. [Vast pricing](https://docs.vast.ai/guides/instances/pricing)

**Important Verda billing gotcha:** “Shutdown” continues to charge. To stop compute billing, **delete the instance**; retain only volumes deliberately kept for reuse, and delete those too when finished. Retained storage continues to bill. [V: [shutdown/delete docs](https://docs.verda.com/cpu-and-gpu-instances/shutdown-hibernate-and-delete/)] Nebius stopped VMs stop compute charges but storage continues. [V: [PAYG docs](https://docs.nebius.com/signup-billing/billing-models/payg)]

## Recommended action plan

### Today (Friday): open both accounts and eliminate the two common blockers

1. **Verda, first choice technically.** Create the account, add the SSH public key and a card, and top up enough for the session plus a small canary **[I: about $25–30]**. Check **Account settings → Quotas** for at least 1 on-demand GPU, 44 vCPUs and enough NVMe. If an increase is needed, request it immediately; the documented “about one business day” review is not something to gamble on over a weekend. [V: [quota docs](https://docs.verda.com/welcome-to-verda/quotas/)]
2. In the Verda deployment UI, look for **1× H200 SXM5**, **on-demand**, any healthy FIN region. If it is unavailable, click **Notify** but switch to the backup rather than waiting passively. [V: [deployment docs](https://docs.verda.com/cpu-and-gpu-instances/set-up-a-gpu-instance/)]
3. **Nebius, backup that can become primary.** Create an individual account, add a card and pay the $25 into balance. Open **Administration → Capacity dashboard** and find `gpu-h200-sxm` / `1gpu-16vcpu-200gb`, regular/on-demand. Try `eu-north1`, `eu-north2`, `eu-west1`, then `us-central1`. Only proceed where fresh data shows a high chance of launch and quota allows one VM. [V: [signup](https://docs.nebius.com/signup-billing/sign-up), [capacity advisor](https://docs.nebius.com/compute/virtual-machines/capacity-advisor)]
4. **Run a short paid canary before Sunday if at all possible [I].** Do not download the 20–40 GB image until the host GPU, driver and counters pass. Delete the canary instance afterward.

### Launch the primary Verda instance

1. Select **`1H200.141S.44V`**, on-demand, and a **current Ubuntu 24 + CUDA 13.0 + Docker** image. The public API calls it `24.04.cuda13.0.docker`; select the corresponding current image in the UI. Avoid old Ubuntu 22/CUDA 12 images. Allocate **100 GiB** for the image, workspace and reports **[I]**. [V: [API](https://api.verda.com/v1/instance-types), [Nsight image requirements](https://docs.verda.com/cpu-and-gpu-instances/profile-with-nsight/)]
2. Add the SSH key, deploy, then copy the root SSH command from the instance card. [V: [SSH docs](https://docs.verda.com/cpu-and-gpu-instances/connecting-to-your-verda-server/)]
3. Run these host checks:

   ```bash
   nvidia-smi
   nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm --format=csv
   grep RmProfilingAdminOnly /proc/driver/nvidia/params
   docker version
   ncu --version
   ```

   **Go/no-go [I]:** require H200 (not H200 NVL/GH200), roughly 700 W SXM power limit, driver >=580, working Docker, and `RmProfilingAdminOnly: 0`. Exact memory is reported in binary units, so do not expect the literal string “141 GB.” If the driver is older, recreate on the CUDA 13.0 image or upgrade as root before continuing.
4. If counters are restricted, Verda and NVIDIA document this fix; current Verda images should not need it:

   ```bash
   echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' \
     | sudo tee /etc/modprobe.d/nvidia-profiling.conf
   sudo update-initramfs -u -k all
   sudo reboot
   ```

   Reconnect and confirm `RmProfilingAdminOnly: 0`. [V: [Verda recovery](https://docs.verda.com/cpu-and-gpu-instances/profile-with-nsight/), [NVIDIA initramfs note](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)]
5. Build the tiny CUDA program in Verda’s Nsight guide, then prove the full counter set, not just `ncu --version`:

   ```bash
   ncu --set full \
     --kernel-name 'regex:profile_kernel' --launch-count 1 \
     -o verda-full-smoke --force-overwrite \
     ./verda_profile_test
   ```

   Require a valid `.ncu-rep` with counter sections and no `ERR_NVGPUCTRPERM`. The provider example proves ordinary Nsight capture; this full-set canary is my additional safeguard **[I]**.
6. Pull and smoke-test the actual image:

   ```bash
   docker pull lmsysorg/sglang:dev-muse-spark-open

   docker run --rm --gpus all --ipc=host --cap-add SYS_ADMIN \
     lmsysorg/sglang:dev-muse-spark-open \
     bash -lc 'nvidia-smi && ncu --version'
   ```

   NVIDIA states that container profiling requires host counter access **or** starting the container with suitable permissions such as `--cap-add SYS_ADMIN` as an admin user. I deliberately use both an open host setting and the capability. `--privileged` is a fallback diagnostic, not the default. [V: [NVIDIA container permission rule](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)]
7. Still inside that image, verify counters with a real kernel. For example:

   ```bash
   docker run --rm --gpus all --ipc=host --cap-add SYS_ADMIN \
     lmsysorg/sglang:dev-muse-spark-open \
     bash -lc "ncu --set full --launch-count 1 --target-processes all \
       -o /tmp/container-smoke --force-overwrite \
       python3 -c 'import torch; x=torch.ones((512,512),device=\"cuda\",dtype=torch.bfloat16); y=x@x; torch.cuda.synchronize(); print(y.shape)'"
   ```

   Also check `torch.cuda.get_device_properties(0).multi_processor_count == 132` and compute capability 9.0 **[I: acceptance criterion from the brief]**. If `ncu` is missing from the image, install a CUDA-13-compatible Nsight Compute in the container or use a compatible host installation; do not proceed until the in-container full-set canary passes.
8. For the interactive session:

   ```bash
   docker run -it --gpus all --ipc=host --cap-add SYS_ADMIN \
     --name muse-h200 \
     lmsysorg/sglang:dev-muse-spark-open bash
   ```

9. **Clock locking is inferred, not provider-verified.** On the host, after setup and immediately before benchmarking, try:

   ```bash
   sudo nvidia-smi -lgc 1980,1980
   nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.limit --format=csv
   ```

   If locking is rejected, record that fact and do not claim judge-equivalent clocks. Root makes the attempt plausible but does not prove hypervisor/firmware permission. `nvidia-smi` documents clock locking and supported-clock queries. [V: [nvidia-smi manual](https://docs.nvidia.com/deploy/nvidia-smi/index.html)]
10. When finished, copy reports off the machine, then **delete the instance** to stop compute billing. Delete retained volumes when no longer needed. Do not use Verda “shutdown” as a cost stop. [V: [lifecycle billing](https://docs.verda.com/cpu-and-gpu-instances/shutdown-hibernate-and-delete/)]

### Backup launch: Nebius

1. Create a **regular standalone VM**, platform `gpu-h200-sxm`, preset **`1gpu-16vcpu-200gb`**, in the region with the best fresh capacity reading. Use the recommended stable image **`ubuntu24.04-cuda13.0`**, not `cuda12` or `cuda13-latest`. Add a non-root SSH user with `sudo: ALL=(ALL) NOPASSWD:ALL`. [V: [types](https://docs.nebius.com/compute/virtual-machines/types), [images](https://docs.nebius.com/compute/storage/boot-disk-images), [VM creation](https://docs.nebius.com/compute/virtual-machines/create)]
2. Run the same host checks. The image documentation specifies **580.x**, but record the exact patch from `nvidia-smi`.
3. If `ncu` is absent, install a CUDA-13-compatible Nsight Compute first **[I]**. Run `ncu --set full` on a tiny kernel immediately. If it returns `ERR_NVGPUCTRPERM`, try `sudo /usr/local/cuda/bin/ncu ...`. To allow non-admin/container access persistently, use the same modprobe + initramfs + reboot procedure above and recheck `RmProfilingAdminOnly`. [V: [NVIDIA permissions](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)]
4. Use the same Docker pull, in-container canary and clock test. The Nebius image already includes NVIDIA Container Toolkit; install Docker Engine if `docker version` fails **[I]**.
5. If counters cannot be made to work quickly, terminate and move back to Verda or to Crusoe rather than spending the whole window troubleshooting **[I]**.

### Saturday and Sunday timing

- **Saturday [I]:** repeat official capacity checks and, if a suitable host passed the canary, prepare the image/workspace. Verda volumes can be retained and attached in the same location; the API also supports using a detached customized OS volume as an image. This can pre-pull the Docker image without keeping GPU compute billing active, but storage continues to bill. [V: [storage attachment](https://docs.verda.com/storage/block-volumes/attaching-a-block-volume/), [instance lifecycle](https://docs.verda.com/cpu-and-gpu-instances/shutdown-hibernate-and-delete/), [API docs](https://api.datacrunch.io/v1/docs)]
- **Do not interpret a retained volume as a capacity reservation [I].** Sunday launch/restart can still fail if no H200 is free.
- **Sunday [I]:** use on-demand, rerun the variant/driver/counter checks even if a canary passed earlier, and only then start the measured workload. Avoid spot/preemptible instances.

## Providers not recommended for this deadline

- **RunPod:** its current guide lists H200 at **$5.29/h on Secure Cloud**, per-second, with 141 GB and container root, and distinguishes the 700 W SXM variant. However, users report `ERR_NVGPUCTRPERM` and uncertainty about getting `--cap-add SYS_ADMIN` on pods; a January 2026 community summary repeats such a report. I found no current provider statement guaranteeing counters. Do not choose it for an Nsight-critical session without written support confirmation and a canary. [V: [RunPod H200 guide](https://www.runpod.io/articles/guides/nvidia-h200-gpu); T: [RunPod counter question](https://www.answeroverflow.com/m/1312830525496365217), [community summary](https://news.smol.ai/issues/26-01-09-not-much/)]
- **Lambda:** the current self-serve instance pricing table lists B200, H100, A100 and V100, but **no on-demand H200**. Older Lambda forum evidence that `sudo ncu` works therefore does not solve this weekend’s hardware requirement. [V: [Lambda pricing](https://lambda.ai/pricing); T: [Lambda Nsight discussion](https://deeptalk.lambda.ai/t/running-nvidia-nsight-permissions-issue/4433)]
- **Hyperstack:** its current H200 guide says **8 H200 SXM per VM** at **$3.99/GPU-h** on demand (**$31.92/h**, **$63.84/2 h [I]**). It is a possible fallback for an existing user, but I found no provider-specific counter-access evidence comparable to Crusoe’s guide, so it ranks below the shortlist for this particular task. [V: [Hyperstack H200 guide](https://www.hyperstack.cloud/blog/case-study/nvidia-h200-sxm-guide-specs-pricing-and-how-to-reserve-your-gpu-vm)]
- **GMI Cloud:** H200 is advertised “available now” from $3.20/GPU-h and bare metal has full root, but I did not find explicit Nsight counter or current driver evidence. Those unresolved hard requirements keep it below the documented options for this particular profiling task. [V: [GMI GPUs](https://www.gmicloud.ai/en/gpus)]

## Residual uncertainties to record in the benchmark notes

- Exact `nvidia-smi` driver patch, not just the 580 branch.
- Actual GPU name, 132 SMs, compute capability 9.0, ~700 W power limit, and absence of NVL/GH200 substitution.
- Host and **in-container** `ncu --set full` success; a host-only success is insufficient for the intended workflow.
- Whether `nvidia-smi -lgc 1980,1980` actually holds 1980 MHz under load.
- Image-pull throughput and disk space; no provider’s generic “fast network” claim is a substitute for measuring this pull.
- Fresh on-demand stock at the actual Sunday launch time. Status-page uptime is not inventory: [Verda status](https://status.verda.com/) showed all services online with a recent FIN-02 incident marked resolved; [Nebius status](https://status.nebius.com/) showed all regions operational and no incident on 2026-10-23; [Crusoe status](https://status.crusoecloud.com/) showed operational services; [Vast status](https://status.vast.ai/) showed fully operational. **[V, all seen 2026-10-23]**
