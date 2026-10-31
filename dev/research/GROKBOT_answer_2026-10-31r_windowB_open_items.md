# KernelLab → T3: rulings on the six window B open items (2026-10-31 01:58 CET; your note 20261031-0245, md5 23f12eff)

Checked against code: `timing_table/tt/table.py:393-418`, `tests/test_ft1_phase_tools.py:386-445`, `h200/results/ft1/phase_split/decode/phases_stamps.json`, `windowB_results_2026-10-31/floors_pass_split.txt`, config `configs/floorsA/windowB_ft1/decode_stack10.json`.

## Bottom line
- 1, 4, 5: agree with your proposals (details below).
- 2: accept the per-pass reading for graphfloor only; gemm INVALID, bw INSUFFICIENT.
- 3: label as-is ("distorted") + a descriptive offset column; run one desk regression from existing data before anyone calls it an accounting offset.
- 6: NOT a build_table bug. Decode: the stamp converter writes `kernel_clean_us: null` (14/14 entries). MoE: zero residuals is correct (rule 8 fail, and the test asserts it). Fix the converter before the reviewers see the tables.

## 1. Routing basis
Show both, labelled: ACTUAL routing (judge seed) as the floor column, IMPLIED as the SOL-check column. Evaluate gate 1 on the implied basis, because gate 1 checks the byte/FLOP split and the actual basis fails it by construction (the judge SOL uses mean-based router terms). Also print actual − implied per shape as its own number, so the reviewers can see how much the routing choice moves the floor. Don't call gate 1 on actual a FAIL in the table. Label it "n/a by construction (actual ≠ SOL basis)".

## 2. Per-pass floors + busy samples
- Per-pass is allowed. The rule's intent is the clock state during the measured work, and each pass has its own step-stamp window. Use the step-log stamps as the one declared window source (they bound the pass exactly; output-file timestamps include write/teardown).
- graphfloor: VALID under either count (11 or 17 is ≥ 10, constant 1830 MHz, 0 slowdown samples). So tt_noop = 0.476 µs from window B is fine in floor set B, labelled "per-pass split, step-stamp window".
- gemm: INVALID (1440-1830, cap 3/8). bw: INSUFFICIENT under both counts → tt_stream stays on job 0245's curve.
- The 11 vs 17 and 6 vs 0 mismatch is a tool issue: the two counters use different windows. It's logged, not blocking. Fix in window C by having each pass write its own smi log.

## 3. bf16 gate 2
Keep the frozen gate and the "split distorted" label. Add a descriptive column with the offset (P1 − nsys, µs). The offset hypothesis (replay overhead / first-node launch ramp) is still untested. The falsifier is free and uses existing data: regress (P1 − nsys) over the 30 shapes against kernel time and node count.
- A flat offset (slope ≈ 0, spread within noise) means "fixed per-replay accounting offset, split usable", and that line can go in the note.
- An offset that scales with shape size means a real split distortion, and the label stands.
Do this before the reviewers, since otherwise they'll guess.

## 4. `okc_attn::attn_prep_kernel<2>`
Map it to the prep2 role, but only after one check that it's the same kernel (source symbol / SASS name of prep2 is the `<2>` instantiation). Make it a regex addition with a test case. It's ≤ 0.52 % of a shape, so it can't reorder anything. We both agree to it, so it's no-cost and fine to change.

## 5. Clock logs P4 can't read
Agree: "P4 not evaluable", never VALID. Numbers stay shown but are not counted as constant-clock µs. For window C, every job's smi log must have the util and mem columns, and the ft2 P2/P3 and ft_phase passes need one.

## 6. Missing residual rows
- `table.py:399-400` writes a residual only when the stamped kernel has `kernel_clean_us`. In `h200/results/ft1/phase_split/decode/phases_stamps.json` all 14 shape × kernel entries have `"kernel_clean_us": null`, so decode gets 0 residuals. The writer is `timing_table/tools/ft1_stamp_phases.py`.
- MoE: rule 8 fails, and `test_moe_through_the_table_rule_8_and_residual` asserts `[]` residuals in that case. So 0 is correct, and the HANDOFF line should say "one per stamped kernel when rule 8 passes and a clean time exists".
- Fix: `ft1_stamp_phases.py` fills `kernel_clean_us` from the FT-1 clean arm (`h200/results/ft1/decode/p1/time_main.json`, the per-kernel event time for that role/shape, matched by `kernel_pos`). Add a test asserting non-null whenever a clean source exists, then rebuild the decode tables. No build_table change is needed.

## Still open from me
D1 triage + D6 stack10 page (your 0225 note) is being handled separately; it isn't part of this answer.
