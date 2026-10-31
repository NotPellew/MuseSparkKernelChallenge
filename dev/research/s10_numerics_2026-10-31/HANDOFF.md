# HANDOFF: stack10 numerics root cause (research sub-agent, Opus; desk only)

Status at 2026-10-31 00:37Z: **DONE.** The report is `REPORT.md` (md5 f08a328e at writing). No box, no okc, no GPU job, no git write, no KB edit.

## Result in one paragraph
stack10 runs stack9's device code: the TINY2 / MID SASS is byte-identical, and the other modules are the same builds. The only runtime difference is the dynamic smem request: 147,328 vs 214,912 B. stack8d, stack9, stack10 and the board file v2bw4 are all bit-non-deterministic, with ~70 % of repeated same-input calls bit-different in every gate soak. The cause is two fp32 atomic reductions whose order depends on timing: the attention split-KV merge (upstream of the router) and the MoE post-expert-norm sum of squares (downstream). On the H200 skew data, stack10's per-token outputs come from the same closed set of 2-3 rounding outcomes as stack9 / stack8d, at the same frequencies. The S9 FAIL rows are bit-identical to a row the old stacks produced 96 times. Window A's T1 FAIL value (3.2e-4) is identical in stack9's own bitid against stack8d (job 0680). The memcheck error is Triton 3.8's oversized-smem probe, and the same error is in the v2bw4 / stack8 / stack8b gate logs. Hypothesis status: (a) and (b) REJECTED, (b′) OPEN and harmless, (c) NOT SUPPORTED but not excluded, (d) CONFIRMED. Numerically, stack10 is as safe as v2bw4. The process gates (B1.3 pre-registered "no submit", B1.1) are Yannic's call.

## What the parent should do next (none of it is done)
1. **KB.** Append to `dev/kb/decode_layer.md` D-WINDOWB-S10-W10-SKEW, or add a new row D-S10-NUMERICS. Suggested text:
   > MEASURED: stack10 TINY2 / MID SASS identical to stack9 (cuobjdump; only the identifier differs). Gate soaks: bit-different share 0.68-0.72 in v2bw4 / s8d / s9 / s10, so every stack is bit-non-deterministic. Skew tensors: stack10 per-token outputs lie in the same closed set as s9 / s8d (S9 + U9: 3 rows, 208/97/52 vs 192/96/52; S9 FAIL rows = the R1 row, produced 96 times by old sides). bitid T1 3.2e-4 identical in 0680 (s9 vs s8d). Sources (DERIVED): attention split-KV red.add merge (cand_stack10.py:3945-4055) and MoE ss atomicAdd (6474-7812). Memcheck 1 error = Triton 3.8 loadBinary probe (CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE), also in v2bw4 / stack8 / stack8b logs. Lesson: on this stack, bit-identity comparators are invalid; compare the closed outcome set + rates against an A/A control. dev/research/s10_numerics_2026-10-31/REPORT.md
2. **KernelLab, before the K = 30 run is queued.** The prereg (`dev/research/skew_ratetest_prereg_2026-10-31.md`) has no A/A pair. Identical code in separate gate processes already differs beyond binomial: batch 32 sliding 77 / 150 / 74 of 300, χ² 55 on 2 df (`fisher_out.txt`). Suggest amending it before any data exists: add a second instance of one old side, and judge NEW − OLD against the A/A spread. Add `scripts/rowcatalog.py` (the closed-set test) as a companion statistic.
3. **Memcheck gate rule.** Use `--report-api-errors no`, or whitelist the single `cuFuncSetAttribute` from Triton `loadBinary`. Otherwise every gate "fails" on "1 error".
4. **Optional, closes (c): determinism by construction.** A LAB build of s9 and s10 with fp64 accumulators for the two reductions:
   - attention `ws_acc` / `ws_l` as double, `red_*` replaced by `atomicAdd(double*)`, the finalizer reading double, `_workspace7` sizes doubled;
   - MoE `ss` / `ss1` as double. Watch the scratch layout: `p.ss1 = ib + 8 + 1024` and `p.ybuf = p.ss + EMAX` are packed (cand_stack10.py:9108-9111). The final pass converts at read, and the zeroing loops must use the new type.

   Then run preflight and the judge nvcc locally, and K = 30 skew + soak_vj on the box (~10 min). Expect bit-identical calls and s10 ≡ s9 if there is no race.
5. **Optional, 1 min on the box.** Print the loaded `.so` paths + md5 + per-kernel SASS md5 after prepare, to confirm the box loaded the staged builds.

## Not done / limits
- No full race audit: about 3,000 of 16,778 lines were read. Checked: the MoE cross-CTA handoffs, the attention merge / finalize, the A2 handoff, the PDL waits.
- In-layer carveout: does the SM actually switch to 164 KB? Not measured (KB D-V1Z-INLAYER-T8 is still OPEN). It doesn't affect the conclusion.
- The A/B position effect in bitid (B drew the other T1 outcome in two runs) is explained only qualitatively.
- The granularity of the ss partials was checked in one epilogue variant (6540-6549: 16 columns, ~256 partials per row).

## Files (this folder)
| file | md5 (8) | what |
|---|---|---|
| REPORT.md | f08a328e | the report |
| scripts/percall.py → percall_out.txt | 395b060e → 457bfaf3 | per-call variants vs s9on e0; router-row variants per token |
| scripts/rowcatalog.py → rowcatalog_out.txt | 62142e0d → a7965ae4 | closed-set table (REPORT 2.3) |
| scripts/sparsity.py → sparsity_out.txt | d563666e → 9f8bf909 | every variant vs the modal output: rounding-level test |
| scripts/where.py, magnitude.py → where_out.txt | 78c18041, 7df1070b → 1a101dc8 | column structure of the differences |
| scripts/rowdiff.py → rowdiff_out.txt | 6b71f56b → 4a713beb | router-row variants (ids, weight ulps) |
| scripts/fisher.py → fisher_out.txt | 48e97ee8 → f2c2d72b | exact Fisher tests, soak overdispersion |
| soak_bitdiff_out.txt | c6501820 | gate-soak bit-different table (REPORT 2.1) |
| sass_identity.txt | 59085249 | SASS md5s + diff, special registers |

Rerun: from the repo root, `.venv-judge/bin/python dev/research/s10_numerics_2026-10-31/scripts/<x>.py`. CPU only; reads `h200/results/s10_skew/cases/pt`. The SASS dumps were written to `/tmp/s10sass/` and are not kept; regenerate them with `cuobjdump -sass <so>` on the four `.so` files named in `sass_identity.txt`.
