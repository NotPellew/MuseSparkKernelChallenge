# Research brief: where to rent ONE H200 SXM for 1–2 hours on Sunday 2026-10-25

User: an individual in Germany (Europe/Berlin), paying by credit card, wants to rent a single H200 for 1–2 hours this Sunday (2026-10-25) to run GPU kernel benchmarks and profiling for the Open Kernel Challenge. Any region is fine (latency irrelevant). Today is Friday 2026-10-23, so signup/verification/quota approvals that take days are disqualifying.

## Hard requirements (rank providers by these)
1. **GPU = NVIDIA H200 SXM5 141 GB HBM3e** (sm_90, 132 SMs, ~700 W). The benchmark judge runs this exact part: not H200 NVL (PCIe, 600 W), not GH200 (different memory/clocks/power), not H100. One GPU is enough (an 8-GPU node is acceptable only if a single GPU can be rented or the hourly price is still reasonable — report it).
2. **Hardware-counter profiling must work** (Nsight Compute `ncu --set full`): needs root on a VM/bare metal, or a container explicitly allowed to read GPU performance counters (otherwise ncu fails with ERR_NVGPUCTRPERM because NVreg_RestrictProfilingToAdminUsers=1). Find explicit evidence per provider (docs, forum/GitHub issues, provider statements).
3. **NVIDIA driver ≥ 580** (CUDA 13.0 userspace; the judge uses driver 580.159.03) — or root to upgrade the driver quickly, or documented CUDA forward-compatibility support. Report each provider's current default driver if findable.
4. **Docker + NVIDIA Container Toolkit** usable (to run the ~20–40 GB image `lmsysorg/sglang:dev-muse-spark-open` with --gpus all --ipc=host and ideally --cap-add SYS_ADMIN/--privileged), or the provider can launch that image directly as the instance/pod image. Fast network for the pull matters.
5. **SSH access** (an AI agent on the user's machine may drive the session over SSH).
6. **On-demand availability on a Sunday, short rentals, fine-grained billing** (per-second/per-minute/hourly), no long minimums or reservations, quick signup for an EU individual.

## Nice to have
- Ability to lock GPU clocks (`nvidia-smi -lgc 1980,1980`, judge SM clock 1980 MHz) — usually needs host root.
- Persistent disk / pre-pulling the image before the clock starts (e.g. a cheap CPU instance or volume, or provider caching of public images).
- Price per GPU-hour (current, October 2026) and total expected cost for 2 hours.

## Output
A ranked table of the best 3–5 options with: provider, product/instance name, GPU variant verified (SXM?), price/h, billing granularity, VM vs container, ncu counter access (evidence + link), driver version, docker/custom image, SSH, signup friction, availability notes; then a clear recommendation (primary + backup) and a step list for the chosen one (account setup today/tomorrow, how to launch, how to get ncu working, how to pull the image). Mark every claim verified (with URL and date seen) or inferred. Prefer fresh sources (2026); flag anything that might be outdated.
