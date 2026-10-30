# Wait-shift #2 (post_expert_proj +3.3 µs after our MoE): the zero-cost trace read (T3, 2026-10-30 ~22:45 CET)
Yannic (22:27): "ok keep me in the loop". Inputs: the window A serving rehearsal traces + nvidia-smi logs (h200/results/serving_rehearsal/shard62/{stock,ourswgs}/). Scripts / outputs here: post_proj_read.py / .out.txt, power_by_rung.out.txt.

## 1. The overlap read (MEASURED, 1488 layer-steps per arm and c)
- post_expert_proj (the GEMM right after the MoE's last kernel: stock `_post_expert_norm_weighted_sum_kernel`, ours `okc::moe_fused<true>` itself): **stock 21.63 / 25.98 µs, ours 24.93 / 29.18 µs** (c16 / c32).
  - **Early start (PDL overlap) 0 % in both arms.** Gap after the predecessor: stock +0.45 µs, ours +0.74 / +0.77 µs (+0.3 µs launch gap). No other-stream overlap.
  - So it is not time moved INTO it from our MoE tail.
- **The SAME GEMM kernels that do NOT follow our MoE are also slower in our arm:** after norm_gate +5 % (c16) / +13 % (c32); after FlashAttention +5 % / +13 %; after act_and_mul +2 % / +8 %. The slowdown is arm-wide, not post-MoE state.

## 2. Cause: the SW power cap (MEASURED, nvidia-smi 0.5 s samples, unprofiled turns, util ≥ 50 %)
| c | stock SM MHz (median) | stock SW-power-cap flag | ours SM MHz | ours SW-power-cap flag | ours vs stock clock |
|---|---|---|---|---|---|
| 1 | 1830 | 10 % (619 W) | 1815 | 86 % (692 W) | −1 % |
| 4 | 1770 | 98 % | 1680 | 100 % | −5 % |
| 16 | 1680 | 100 % | **1485** | 100 % | **−11.6 %** |
| 32 | 1650 | 100 % | **1425** | 100 % | **−13.6 %** |
- Throttle reason 0x4 = SW power cap. Power sits at ~694-697 W (the H200 700 W limit) from c4 up in both arms, and ours already at c1.
- At the same power, our arm runs 90-225 MHz lower: **our MoE kernel draws more power per unit time, so the governor lowers the clock for EVERY kernel.** The +5-15 % slower GEMMs match the −5 to −14 % clock.
- The rehearsal's "clock PASS" (sm_median 1830) took the median over ALL samples incl. idle, so it missed this. **Busy-only clocks must be the rule** (fix in summarize.py).

## 3. What it means
- Our serving step is still 23-39 % faster than stock overall (MEASURED). But part of the MoE gain is paid back through lower clocks for the non-MoE ~50 % of the step.
- **A new serving lever: the MoE kernel's energy per step.** If our MoE ran at stock-like power, the c16 clock could be ~1680 instead of 1485 MHz (+13 %). That's worth roughly 5-7 % of the step via the non-MoE kernels (CLAIMED, first order).
  - Candidates (all CLAIMED, unmeasured): busy-spin waits (barrier / flag polls in moe_fused, the helper warps) → `__nanosleep` backoff; idle warps spinning; redundant L2 / HBM traffic.
  - Measure first: per-kernel power is not in torch traces. Use nsys `--gpu-metrics-devices` (power / clock over time) or an energy-counter delta (`nvmlDeviceGetTotalEnergyConsumption`) around MoE-only replays: ours vs stock at the c16 / 32 shapes, J per call.
- Decode kernel track: the judge's single-layer timing has gaps and the box A/Bs run at a flat 1830 (no 0x4 flag in the decode logs), so this is serving-specific. Real 8-GPU serving runs each H200 at its own cap, so it transfers.

## 4. Falsifier checks after KernelLab zs (zero cost; T3 ~22:50 CET)
- **The arms differ ONLY in the MoE path (MEASURED):** result.json args are identical except `arm`; the same overlay tree, model and flags. rehearse.py sets only the env: `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0` (stock) vs the fast MoE layout wgs (ours). So the lower clock follows our MoE path.
- **Clock during the PROFILED turns** (where the GEMM durations were measured; nvidia-smi busy samples; the trace time base `baseTimeNanoseconds` / 1e9 + ts / 1e6 aligns with the smi UTC clock):
  - stock / ours c16 1725 / 1530 MHz (ratio 1.127), c32 1680 / 1470 MHz (1.143); cap flag 100 % in both.
  - At c1: stock 1830, 0 % cap, 619 W; ours 1822, 60 % cap, 689 W.
- **Duration ratio ours / stock vs the clock ratio:** a purely SM-clock-bound kernel would show the clock ratio, a purely HBM-bound one ~1.0.
  - c32: post_expert_proj 1.123, after norm_gate 1.134, after FlashAttn 1.133, after act_and_mul 1.079, against clock 1.143. **All within [1.0, clock].**
  - c16: post_expert_proj 1.153, the others 1.019-1.052, against clock 1.127. **Within [1.0, clock] except post_expert_proj at c16 (+2.6 % beyond, ~0.6 µs unexplained by clock).**
- **Verdict (zero-cost level):** consistent with the power-cap cause; one small residual at c16 post_expert_proj.
- **The box falsifier** (both arms clock-locked BELOW the cap; the gap should vanish) is on the box list, not urgent, via Yannic.
- Agreed with KernelLab: the target metric is **J per step under the cap** (an NVML energy delta over ≥ 1000 replays), not MoE watts. Any nanosleep / energy idea is gated on kernel-track timing at 1830 AND c1 latency (it must not slow the uncapped path). summarize.py: busy-only clocks + SW-cap flag fraction + power per rung.
