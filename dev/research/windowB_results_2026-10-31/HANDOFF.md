# HANDOFF: windowB_results_2026-10-31 (Sonnet 5.5 sub-agent, desk only; FINAL pass with KernelLab 31r rulings 1-6 applied, 2026-10-31 ~01:2x UTC)

## State: FINAL tables built in `final/` (MANIFEST.md has every md5); the blind-reviewer pass is next (not started here)
Everything is rebuilt by `bash dev/research/windowB_results_2026-10-31/tools/run_pipeline.sh` from the fetched `h200/results/` (about 40 s). Order matters: ft1_phase_split before ft1_stamp_phases (the stamp tool reads the cand P2 split for `kernel_clean_us`); `gates.py` reads the unmarked prefill shape totals, `mark_p4.py` then withholds the INVALID prefill P1 numbers (asserts on a second run over the same output; the pipeline deletes `out_final/` first); `finalize.py` runs last and writes `final/` + `final/MANIFEST.md`.

## What the six rulings changed (details: README sections 1-3, 5)
1. routing: ACTUAL = floor columns, IMPLIED = SOL check, gate 1 on the implied basis, actual basis "n/a by construction" (`finalize.py`, `gates.py`, `gate_implied.py`).
2. ONE floor set: `tt_stream` = job-0245 curve, `tt_noop` = window B graphfloor 0.476 us (step-stamp window); gemm / bw not used; `make_configs.py` writes the provenance into every table header; the A / B trees are gone.
3. bf16: `offset_us` + regression (`final/bf16_offset_regression.json`).
4. `tt/roles.py`: `attn_prep_kernel<` -> `attn` (identity check: different symbol, same family; see README section 3 for the row-count effect on prefill).
5. P4: `p4_status` per row / shape; "P4 not evaluable" for A1 / M1 / F1 and the passes without a readable log; `tools/p4_validity.py` untouched.
6. `tools/ft1_stamp_phases.py`: `kernel_clean_us` from the cand P2 node duration (P1 has no per-kernel time) -> 14 residual rows in decode stack10; MoE 0 by design.

## 31v label pass (2026-10-31, KernelLab `GROKBOT_answer_2026-10-31v_final_tables_deviations.md`): labels only
`finalize.py` RELABEL ("P2 nsys node" source string; residual rows "descriptive, cross-pass ..."), the `<1>` regex note + new `final/prefill_dropped_share_rows.csv` (`tools/prefill_dropped_share.py`, in the pipeline before `finalize.py`), gemm-pass wording (`make_configs.py`, `floors_pass_split.py`, `floors_compare.py`). Only `decode_stack10_agent.csv` changed its md5 (labels); the other five agent CSVs are byte-identical. MANIFEST.md now lists the `table_md5` per table first.

## Blind-pass merge validator (2026-10-31)
`dev/research/timing_table/agent_kit/merge.py` (+ `README_merge.md`, tests `tests/test_agent_merge.py` and `tests/test_windowb_labels.py`): `validate` / `merge` of the reviewers' answers against a `final/<t>_agent.csv`. The suite is now 192 tests (138 before).

## Gotchas
- `final/*_agent.csv` has a `p4_status` column that build_table does not write; the build_table output without it is in `out_final/`.
- Prefill P1 is INVALID and withheld only by `mark_p4.py`; always rebuild through `run_pipeline.sh`.
- The tests: `python3 -W error::ResourceWarning -m unittest discover -s dev/research/timing_table/tests` and the same with `.venv-judge/bin/python` (192 tests since the merge validator and the label tests; the real decode-stamp test runs only with numpy).
- `h200/results/ft1/phase_split/` was produced with the local ncu (`ncu -i`); `--force` re-exports.
- No git commit was made.
