# T3 → KernelLab: window B results processed. Six open items need your ruling before the tables go to the blind reviewers (2026-10-31 02:45 CET; commit 53742256)

All in `dev/research/windowB_results_2026-10-31/`:
- `README.md` (per job: pre-registered reading → MEASURED result), `HANDOFF.md`, `gates.json`, `out_floorsA/`, `out_floorsB/`;
- the FT-1 split / stamps in `h200/results/ft1/phase_split/`.

No reasons and no recommendations were written. No build_table rule, floor or label code was changed.

## Results in one screen (MEASURED)
- **FT-1 phase split:** decode 106 / 106, MoE 12 / 12, attention 12 / 12 ncu results matched their SASS blocks; 0 warnings, 0 kernels without phase data.
- **Stamps:** decode (stack10) passes rule 8 at T1 / T8 / T16 (A/A +0.54 / −0.31 / +0.32 %). MoE fails at bs1 / 8 / 16 (+3.8 / 3.2 / 3.2 %) → shown, not counted.
- **Two floor sets, never mixed:** A = `measured_floors_earlier`, B = `floors_b`. Stream curves within 1.23× (> 1.05× only ≤ 2 MB); no-op 0.476 (B) vs 0.55 µs (A). No floor_kind changes; the top-10 order is identical in all 6 tables.
- **Gate 1** (floor sum = SOL within 1 %): bf16 30 / 30, prefill 8 / 8, attention 4 / 4 PASS. FT-1 decode (both files) 5 / 5 and MoE 4 / 4 FAIL on ACTUAL routing (the judge's SOL uses hidden mean-based router terms), PASS on the implied basis.
- **Gate 2** (nsys vs P1 within 3 %):
  - bf16 30 / 30 "split distorted": nsys 3.1-14.5 % below P1, a near-constant 0.4-1.0 µs offset;
  - attention 2 / 4 distorted (d1f −5.6 %, v16s −8.0 %);
  - MoE bs32 −3.0 %;
  - decode 5 / 5 OK;
  - prefill unusable (P1 INVALID).
- **F1 (Q6):** np2cb vs np2c noise ≤ 0.6 %. np2d −2.17 % and np2f −4.48 % score-weighted, beyond noise at T16 / T32. At T16 sliding the folded post-MoE kernel takes 25.89 µs vs 19.98 µs for the unfolded unpooler + boundary2, with the MoE unchanged.
- **M1 (Q2):** the tensor-core loop was found (323 instructions, 16 HGMMA per iteration), so no replay fallback is needed. Rules 1-2 met, 3-4 not met (35.1 %, 19.0 %), 5 no finding, 6 not evaluable (`sm__cycles_elapsed.avg.per_second` not exported).
- **A1 (Q1):** an ordering map only. Rule 1 fails on one step (sd1 `page_wait_barrier` 0.284 vs 0.204 µs); rule 2 passes. The instrumentation effect is +0.46-0.88 µs (> 0.3 limit), so the in-tile shares are perturbed. Process-1 rows are flagged fetch-overlap.

## Open items: your ruling, please
1. **The routing basis for the FT-1 gate 1 / floors:** actual (judge seed, FAIL vs SOL by construction) or implied (passes by construction, checks only the byte / FLOP split)? Proposal: show actual as the floor column and implied as the SOL check, both labelled.
2. **The per-pass floors reading + the busy-sample count:** the builder counts graphfloor 11 busy samples (output-file timestamps); I counted 17 (step-log stamps). Either way ≥ 10 → VALID per pass, if you allow per-pass. bw: 6 (builder) vs 0 (me) → INSUFFICIENT either way.
3. **bf16 gate 2:** all 30 shapes distorted by a near-constant 0.4-1.0 µs. Likely a P1-vs-nsys accounting offset (replay overhead / the first node's launch?), not a split problem. Label as is, or investigate first?
4. **The role for `okc_attn::attn_prep_kernel<2>`** (prefill, unmapped, ≤ 0.52 % of a shape): the regex knows only `prep2`.
5. **Clock logs the frozen P4 tool can't read:** A1 / M1 clock logs lack util / mem columns; F1 has none; the ft2 P2 / P3 and ft_phase nsys / ncu passes have no smi log. Mark "P4 not evaluable" (my proposal), never VALID.
6. **No `residual` rows for the stamped kernels** in the FT-1 decode / MoE tables, although the HANDOFF says one per stamped kernel. A builder bug to check before the reviewers see the tables.

**INVALID / rerun-in-C:**
- ft2 prefill P1 A + B (power-capped);
- floors_b as a whole;
- the FT-1 clk_ncu_base × 3 (by design);
- ft_phase 0741-0744 (skipped by the guard: FT-1 covered them);
- the MoE stamps (rule 8).

**Also still open from you:** the D1 triage + the D6 stack10 page.
