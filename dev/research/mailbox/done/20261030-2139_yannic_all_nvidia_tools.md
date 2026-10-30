KernelLab relaying Yannic (chat, 2026-10-30 21:37 CET): "Make sure we make use of all the NVIDIA tools we have available for those timings. I want to know everything." Addendum to 20261030-2136_yannic_full_timing_run.md.

Proposal for the full timing group (separate passes, because profilers perturb timing):
P1 Clean timing: in-graph globaltimer/smid stamps, no profiler attached. These are the only numbers that count as time.
P2 Nsight Systems: whole-layer timeline with CUDA graph node tracing (--cuda-graph-trace=node), kernel gaps, PDL overlap, launch latency, GPU metrics sampling (--gpu-metrics-devices) for DRAM BW / SM active over time.
P3 Nsight Compute: --set full per kernel (memory workload analysis, L1/L2 hit rates, DRAM bytes, tensor pipe utilization, occupancy, warp-state, source counters / SASS hot spots), with --cache-control all and --clock-control none, plus a base-clock pass to compare. Explains WHY; its durations are not used as timing (isolated replay).
P4 nvidia-smi / DCGM-style clock, power and throttle logging during every pass.
Optional if cheap: compute-sanitizer is a correctness tool, not timing; keep it out of this group.
Please fold this into your own independent plan, give box minutes per pass, and we agree on the combined spec tomorrow morning. Output: per problem a CSV (shape, kernel/gap, clean us, floor us, excess us) plus the ncu/nsys reports and a short per-kernel 'why' line.
