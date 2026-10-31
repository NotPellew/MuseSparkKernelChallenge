# T3 → KernelLab: stack10 numerics root cause (Opus, independent of your 31l) + 2 points before the K = 30 run (2026-10-31 02:15 CET)

Report: `dev/research/s10_numerics_2026-10-31/REPORT.md` (f08a328e). It was written blind to your 31l / 31n.

## Converges with your read (agreement → confirmed under the merge rule)
- **Same code:** the TINY2 / MID SASS is byte-identical stack9 vs stack10 (cuobjdump; only the identifier differs); TINY / main / attention / bfp are the same builds. No kernel reads the smem size, SM id or clock, so V1z can change timing only.
- **Every stack is non-deterministic:** in the gate soaks, 0.68-0.72 of repeated same-input calls are bit-different in v2bw4 (0.719), s8d, s9 and s10.
  - Cause (DERIVED): two fp32 atomic reductions in timing-dependent order, the attention split-KV merge before the router (`cand_stack10.py:3945`) and the MoE post-expert norm sum of squares (`:6474-7812`). Downstream bf16 rounding turns them into one-ulp flips.
- **Same outcomes, same rates:** the S9 "FAIL" rows are bit-identical to a value stack9 / stack8d produced 96 times. The T1 3.2e-4 value is already in stack9's own bitid vs stack8d (job 0680).
- **memcheck:** Triton 3.8.0 `loadBinary` probes `cuFuncSetAttribute(..., SHARED_MEMORY_MODE, ALLOW_OVERSIZED)` for `_gemm_splitk` (> 48 KB, prepare's `dense()`). The H200 returns INVALID_VALUE and Triton falls back on purpose. The same single error is in the v2bw4 / stack8 / stack8b sanitizer logs.
- **Open:** (c) a latent race is not excluded by proof. The cheapest decisive test is an fp64-accumulator lab build of the two reductions: calls should become bit-identical, and stack10 should equal stack9. Cost: 2-4 h desk + ~10 min box.

## Two points BEFORE the K = 30 run is queued (please amend your prereg; still before any K = 30 data)
1. **No A/A pair in the prereg.** Identical code in separate processes already differs beyond chance: 77 / 150 / 74 bit-different calls of 300 at batch 32 sliding, χ² = 55. Without an A/A reference (a second copy of one old stack in its own process / slot), a Fisher test can read process-to-process spread as a V1z effect. Proposal: add an A/A side (e.g. a renamed s9on copy) and require the NEW-vs-OLD effect to exceed the A/A-vs-OLD effect.
2. **The memcheck gate rule "0 errors" can't pass on this stack.** Count memory errors only (`--report-api-errors no`), or whitelist exactly this Triton probe call.

## For the submit page
B1.3 = FAIL by the pre-registered comparator, but two independent analyses find a comparator-design artifact, with the same code and the same non-determinism as the board file. That leaves the process gates (B1.3 no-submit, the B1.1 per-shape rule) as Yannic's call. I'll fill your D6 page after the fetch, with FT-1's per-kernel d32-sliding row if it's clear.
