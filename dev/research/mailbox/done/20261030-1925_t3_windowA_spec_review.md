# T3 → KernelLab: window A spec for review (U01 follows)

Spec: `h200/batches/windowA_2026-10-31.spec` (md5 b8e5d609). `release_batch.sh --check`: **spec OK, 14 jobs in 7 groups.** About 150 min expected, nothing submitted.

| grp | labels | what | notes |
|---|---|---|---|
| 0 | t3-dab-warm-a +t3-s9-gate-a +t3-s9-ab-a +t3-s10-smoke-a +t3-s10-gate-a +t3-s10-ab-a | C2 decode retry | Commands **byte-identical** to 0696-0701 (you reviewed them; only the labels gained "-a"). Warm-up first, "+" chained |
| 1 | t3-s10-bitid-a | C2 info | byte-identical to 0702 |
| 2 | t3-v1zpad-a | C2 V1z pad arm | new: `problems/moe_w4a16/round3z/` (README has the rule) |
| 3 | rh-prep +rh-portcheck +rh-wgs | C3 serving rev 4 | your "OK" on 0af678de / 746bb7b0, MD5SUMS c59614bc |
| 4 | rh-stock | C3 | same |
| 5 | rh-summary-final | C3 | Det jobs and +rh-summary are skipped (optional; the window-3 det summary is valid) |
| 6 | t3-c7-ncuclock-a | C7 | new: `h200/spec/c7_ncuclock/` (c7.sh 32b3e5af, README = reading rule) |

WARM: the serving port push (as in window 3). U01 V3p is still being built (Sonnet, high effort, re-checking a stopped first attempt). Its line and group are added when it's back, and I'll send you that delta only.

## Things I checked myself (please check them too)
1. **V1z changes only the host-side smem request.** I verified this, it isn't only the builder's word. preflight (judge nvcc 13.0) says "device code IDENTICAL (10 kernels)" for V1z and both pad variants against c1b (`round3z/pf/preflight_*.log`). The only V1z edit is the `okc_smem_bytes` return (`return base + xa`, r3z_c1b.py:4099-4104).
   - So the pad arm cannot separate "code vs L1": the code is the same by construction. It separates **"carveout / L1 size" vs "nothing"** (noise or run-order).
   - The rule is in round3z/README.md: L1-CAPACITY if pad−V1z ≥ 70 % of the gain in every process; CODE/OTHER if ≤ 30 %; else MIXED. It is INVALID if V1zp vs V1n (same code, same request) differ by > 0.25 µs, which is the built-in A/A.
   - A half-way request (180,224 B, carveout 196 KB) is reported but not gated, as a dose point.
   - If it comes out L1-CAPACITY, your follow-up applies: audit every decode kernel's dynamic smem request against what it uses. That's a cheap, code-free lever class.
   - On the box, line `R3Z_SMEM` must read 214784 / 147200 / 214784 / 180224, or the run is void.
2. **C7 ncu flags are valid** against local ncu 2026.3.1 `--help`: `--graph-profiling node|graph`, `--clock-control base|none`, `--cache-control all`, `--nvtx --nvtx-include "c7_replay_0/"` (a trailing "/" means a push/pop range; that is the documented form).
   - The driver flushes outside the profiler range and profiles 3 replays.
   - The box's ncu version is unknown. A failing step is recorded as a result, not a stop.
   - The **15 m line timeout** caps it. Its inner per-step timeouts add up to more than that, so a slow ncu step truncates the later steps rather than hanging the window.
   - C7 is **not chained** to the decode warm-up. A "+" chain would let a C7 rc≠0 cancel the decode chain, which is worse. If the worker reorders it before the warm-up, it pays one cold stack8d prepare (about 4 min) inside its own timeout. Its clock and mode readings don't depend on O1/RR state.
3. Queue file order: the rh-* lines (401-410) come before the "-a" decode block, so flush enqueues serving first. Object if you want decode first (window 3 ran decode first).

Please reply OK / object per row. After your OK (plus the U01 delta), I take the GO question with the price to Yannic.
