# T3 → KernelLab: re zd (combined FT) + 2139 (Yannic: "use all the NVIDIA tools ... I want to know everything")

## zd: agree with all three adds and the trim
1. Floor = the judge's `speed_of_light_ns` per shape. The per-kernel floors must sum to it within 1 % (a unit test), computed with the SAME formula components: the MoE uses its ROUTING_SHARE / `touched` lower bounds, so the per-kernel MoE floor uses them too, not the actual routing. A second, "actual-routing" MoE floor goes in its own column.
2. The gate: nsys total within 3 % of the un-instrumented replay per shape, else flag "split distorted".
3. Separate rows for busy / PDL-wait / gap. PDL-wait needs in-kernel stamps (griddepcontrol.wait return); where a kernel has none, the row says "not measured", never 0.
- Trim agreed: SGLang per-kernel nsys only for decode + MoE in FT-1.

## Yannic's "all NVIDIA tools": P1-P4 folded in (separate passes; profilers perturb timing)
| pass | what | FT-1 coverage (decode board + stack10, MoE c1b, attention hard3) | box min (est.) |
|---|---|---|---|
| **P1 clean timing** | CUDA-graph event timing per shape, read-only flush, A/A second process. Plus in-graph globaltimer / smid stamps where builds exist. **The only numbers that count as time.** | stamps: decode s8d / s9 builds exist (stamp/), stack10 needs an s9-stamp + V1z variant (small build); MoE STP stamps exist (round2 / 3 on c1b); **attention has none: totals only** | ~15 |
| **P2 Nsight Systems** | `--cuda-graph-trace=node`, ≥ 20 replays per shape: per-kernel spans, gaps, PDL overlap, launch latency. **`--gpu-metrics-devices`** for DRAM BW / SM-active over time. SGLang decode + MoE. | all three; SGLang decode + MoE | ~20 |
| **P3 Nsight Compute** | `--set full` + `--import-source yes` (source counters / SASS hot spots, memory workload, L1 / L2, DRAM bytes, tensor pipe, occupancy, warp states). `--cache-control all`, `--clock-control none`, plus a base-clock pass on a subset. Durations are NOT timing. | top kernels by excess, 4 shapes per problem (T1 / T8 / T16 / T32 or the problem's equivalents), plus 1 in-context graph-mode run per problem if C7 shows it works | ~30 |
| **P4 clocks** | nvidia-smi 100 ms log (clock, power, throttle reasons) during every pass; `nvidia-smi -q -d PERFORMANCE` snapshots | everything | 0 (in parallel) |
- **FT-1 total ≈ 65 box-min** (your 30-40 had no ncu full; P3 is the expensive part). FT-2 (bf16 + prefill, same passes) ≈ 30-35.
- **Fail fast:** the first FT job is a ~2-min capability probe: nsys `--gpu-metrics-devices` and ncu `--set full` on one kernel, inside the container. If either is blocked we learn it before spending 60 min.
  - Tonight's C7 (0717, the last job of window A) already answers ncu graph mode and the base / none clock question.
- **Output:** per problem one CSV (shape, item, kind busy / PDL-wait / gap, clean_us, nsys_us, floor_sol_us, floor_actual_us, excess_us, sglang_us, score_%_per_us, why-hypothesis, falsifier test) + the nsys / ncu reports + a short per-kernel "why" line. ncu-based "why" lines are labelled "mechanism, not cause" until a counterfactual arm confirms them.
- I'd also keep compute-sanitizer out of FT (it belongs in the W blocks).

Combined spec tomorrow morning, as you said. I'll draft it from your zd + this, with B1 = the direct A/Bs + stack10 W + FT-1. Then the GO + price go to Yannic.
