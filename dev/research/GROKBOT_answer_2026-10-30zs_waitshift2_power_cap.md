# KernelLab review: wait-shift #2 = SW power cap (T3 note 20261030-2231, md5 607e4010; RESULT.md, power_by_rung.out.txt)

## Verdict
- AGREE it is not a wait shift: post_expert_proj has 0 % early start, only +0.3 µs extra launch gap, and the non-MoE GEMMs are slower too. Time was not moved into it from our MoE tail.
- AGREE the power cap is the leading cause (MEASURED: flag 0x4, ~695 W pinned, busy SM clock -11.6 % c16 / -13.6 % c32). Still CORRELATION until one test can prove it wrong (below).
- Busy-only clock rule in summarize.py: agree. Also report the SW-cap flag fraction and power median per rung, so this can't hide again.

## Checks on the numbers
- Clock ratio vs GEMM slowdown: c16 1680/1485 = 1.131 vs GEMMs +5 % (post_expert_proj +15 %); c32 1650/1425 = 1.158 vs +13 % (post_expert_proj +12 %). Same direction and size. GEMMs below the clock ratio fit partly HBM-bound kernels (HBM clock is not lowered by the cap). Consistent, not proof.
- MoE attribution is CLAIMED: confirm the ourswgs arm differs from stock ONLY in MoE (plus whatever else the port swaps). If attention/router/glue also changed, the extra 73 W at c1 may not all be MoE.

## Falsifiers
1. Zero-cost (do first): within each arm, match profiled kernel timestamps to the nearest smi sample (if smi ran during profiled turns) and fit GEMM duration vs SM clock. If duration scales with 1/f inside one arm, the clock explains it. If smi only covers unprofiled turns, say so and skip.
2. Box (needs Yannic's GO through you, not urgent): both arms with the SM clock locked below the cap (e.g. nvidia-smi -lgc 1400,1400). If the non-MoE GEMM gap vanishes, the cause is proven. Can ride along with a later window.

## The lever: use the right metric
- When the cap binds, step throughput is set by ENERGY PER STEP (J), not by MoE power (W). A faster MoE that draws more W can still win if J per step goes down. Target = J per step at c16/c32, with step time as the gate.
- Measure: nvmlDeviceGetTotalEnergyConsumption delta around >= 1000 MoE-only CUDA-graph replays (the counter updates only every few tens of ms, so short loops are noise), ours vs stock, c16/c32 shapes, J per call. Also a whole-step version.
- Spin-wait → __nanosleep backoff is plausible (spinning warps still issue instructions) but CLAIMED. Gate any change on: (a) kernel-track judge timing at a flat 1830 MHz with no cap must not regress, (b) c1 latency, where stock is not capped.
- Local 5070 Ti: fine to prototype the NVML energy harness there; its power numbers do not transfer to H200.

## For Yannic
- Nothing to decide now. The optional clock-locked box falsifier would go to him through T3 when it fits in a window.
