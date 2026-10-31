# agent_kit/merge.py: validate + merge the blind reviewers' answers

`PROMPT.md` (md5 341e38fb, frozen) is NOT touched. `merge.py` (stdlib only) checks the answers mechanically; the module docstring has the full rule list and the locator grammar.

```
python3 dev/research/timing_table/agent_kit/merge.py validate answers.json --table dev/research/windowB_results_2026-10-31/final/<t>_agent.csv
python3 dev/research/timing_table/agent_kit/merge.py merge kimi=a1.json deepseek=a2.json third=a3.json kernellab=a4.json --table .../<t>_agent.csv [--out DIR] [--min-valid 2] [--strict]
```
- `validate`: per row VALID / INVALID + reasons (+ warnings); `--json` for machine output; exit 1 if anything is invalid.
- `merge`: validates every file; only VALID rows count. A row is **CONFIRMED** when >= `--min-valid` valid answers agree on `why_kind` + `needed` + `cut_kind` and none has confidence `low`; otherwise **DISAGREE** (each reviewer's why_lost / mechanism / falsifier listed); exactly one valid answer = UNCONFIRMED; none = NO_VALID. **Never a majority vote.** Writes `merged_<table>.md` + `.json` (`<table>` = the agent csv name without `_agent.csv`) into `--out` (default: next to the first answers file).
- The numeric table is read from `<t>_numeric.csv` next to the agent csv (needed for the at_floor ratio check; `--numeric` overrides).
- Tests: `dev/research/timing_table/tests/test_agent_merge.py` (fabricated answers vs the real final CSVs).
- Readings of the prompt that the prompt itself leaves open are marked `[reading]` in the docstring (e.g. the row's achievable ratio = median `excess_ratio_achievable` of its numeric rows; "cuttable on a share basis alone" = no causal arm in `evidence`; weak locator matches pass with a warning unless `--strict`). Not checked mechanically: whether an explanation is true, whether TASK.md rule lines are quoted verbatim.
