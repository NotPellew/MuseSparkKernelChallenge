# HANDOFF: windowB_results_2026-10-31 (Sonnet 5.5 sub-agent, desk only; written 2026-10-31 ~01:4x UTC)

## State: DONE for the assigned scope; waiting for T3 / KernelLab on the open items in README section 6
Everything here is rebuilt by `bash dev/research/windowB_results_2026-10-31/tools/run_pipeline.sh` from the fetched `h200/results/` (MEASURED: a second run reproduced the FT-1 numeric CSVs and the prefill shape totals byte-identically). Order matters: `gates.py` reads the unmarked prefill shape totals, then `mark_p4.py` withholds the INVALID P1 numbers (it asserts if run twice on the same output).

## What was done / not done
- Done: FT-1 phase split + stamps (0 warnings, 0 kernels without phase data); floors_to_tt; build_table on all 10 window-B configs x floors A/B (6 + 4 FT-1 configs built, the 4 `windowB/{attention,decode,moe,stack10}` ones fail BY DESIGN: the ft_phase jobs were skipped by the FT-1 guard); gates; F1 / M1 / A1 / FT-2 readings.
- Changed outside this directory: `h200/results/ft1/phase_split/` (new, tool output). Nothing under `dev/research/timing_table/` (code, configs, tests), `h200/spec/`, no git commit, no box, no okc.
- NOT done on purpose: no "why lost" / recommendation text; no role-table change for `okc_attn::attn_prep_kernel<2>`; no extension of `p4_validity.py` (frozen d6ec8217); no interpretation of the floors_b per-pass reading (KernelLab's call).

## Gotchas for the next agent
1. The templates carry no floors wiring: `tools/make_configs.py` adds `achievable_source` + `latency_floor` per floors set and suffixes the table name `__floorsA/B`. A and B are always separate output trees; do not diff them as if one were the other's update.
2. Prefill P1 is INVALID (P4) and is withheld by a post-process (`mark_p4.py`), NOT by build_table (build_table has no P4 code). If someone rebuilds the prefill config with plain `build_table.py` the P1 µs reappear: always go through `run_pipeline.sh`.
3. `gates.json` nsys-vs-P1 values for prefill are against an INVALID P1 (`p1_valid` field says so).
4. FT-1 tables use ACTUAL routing of ONE input (the judge seed); their gate-1 (floor sum vs judge bound) FAILS by design; `gates_implied_basis.json` holds the IMPLIED-basis check (builds the same configs with `routing: false`).
5. `h200/results/ft1/phase_split/` was produced with the local ncu (`ncu -i`); `--force` re-exports. The FT-1 plan-name workaround (`plan_node.json`) was applied by T3 before this run.
6. F1 roll-ups exist only where role positions are unambiguous (T1, T16 decode, verify 1); everything else is in `f1_per_kernel.md`.
7. P4 supplement JSON is empty on purpose: those logs have no mem-clock / util columns.

## Next steps (owners as in the merged plan)
1. KernelLab: rule on O1-O6 (README section 6), read the gates.
2. T3: the submit page / Yannic update use `gates.json` + the INVALID list (README section 5); window C candidate list = section 5 + the plan's own list.
3. Blind reviewer pass (frozen PROMPT.md 341e38fb) on `out_floorsA/` and `out_floorsB/` tables separately.
