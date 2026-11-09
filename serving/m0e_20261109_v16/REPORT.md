# M0e v16: the main job is stages 2b + 3 only on 8c74d628 (decision F) (written 2026-11-09, `date -u` 12:51 UTC; NOT RUN on the box; SEALED 12:50:25 UTC)

**Yannic's decision (F), 2026-11-09 about 12:35 UTC** (AskUserQuestion, relayed by T3; recorded in PREREG at `date -u`
12:36:36 UTC), verbatim as relayed:

> "Decision (F): the main box job runs ONLY stages 2b + 3 on the final patch 8c74d628. The decode rows and the companion GPU
> test move to a separate, later, report-only job on its own H200 start."

**Background.** Sol's re-check of v15 (`serving/m0e_20261109_v15/REVIEW_v15_sol.md`) was FIX FIRST again, with both
findings in the report-only machinery:
- a failed archive recovery deletes correct verdict inputs;
- the companion's optional setup has no time limit and can consume cleanup time.

Sol found no issue in the mandatory stage 2b + 3 path in v14 or v15.

**The GO** is recorded in PREREG as carried over under the standing rule and **decided** for md5
8c74d628c594bf6cc44854312005b360 (the same patch md5 and conditions). T3's stage 1 on 8c74d628 (2026-11-09T11:06:57Z)
stays valid; the patch bytes are unchanged.

**Scope:**
- dev-job session `20261109T124132-m0e-v16-build-0a0dc595aec0`, CPU only, `-I -B`;
- no GPU, VM, `vmctl`, `okc`, network, git writes or sub-agents;
- v1-v15, the reshape packets and the companion directory not modified (v15's seals verified unchanged).

## 1. v16 = v14's mandatory path (MEASURED by `tools/seal_v16.py` and `tests/out/list_removed.py`)

v16 was built from v14's bytes by deletions only, then sealed by a tool that recomputes every relation below.

| file (v16) | relation to v14 (the packet path read as v14's) | what was removed (report only) | v15 |
|---|---|---|---|
| 37 files (the patch, the manifests, the idle guard, `session.py`, `stop_plan.py`, the preflight, `detached.sh`, `verdicts.py`, `stage2b_score.py`, `strict_schema.py`, the stage 2b producers, PR_DESCRIPTION.md, DESIGN_m0e_selftest.md, `prove_device_code.py`, `fixtures_cpu.py`, `fixtures_stage2b.py`, `test_idle_guard.py`, `test_stop_plan.py`, `test_operator_paths.py`, `test_stage2b_arm.py`, `make_tree.sh`, the tools, ...) | **= v14's bytes** | nothing | = v15's bytes too |
| `box/m0e_score.py` | v14 with 13,682 characters deleted only (206 lines) | the report-only docstring paragraph and usage clause, v14's `strip` in `load` / `load_items` (`REPORT_ONLY_ITEM_KEYS`), the `write_report_only` call in `final`, and the whole report section (`decode_rows_schema`, `report_only`, `report_md`, ...). `load`, `load_items` and `final` are now **v13's code** (AST), as Sol reviewed in v15 | v15 differs (its decode-step report) |
| `box/m0e_probe.py` | v14 minus 3,152 characters (42 lines) | `DECODE_WIDTHS` / `DECODE_RESERVE_S` / `PART_B_END`, `decode_rows`, its call in `part_b_item`, the `PART_B_END` line in `stage_part_b`, one docstring clause. `STAGES` is v13's `{warm, part_b}` | v15 differs (its decode stage) |
| `box/run_m0e.sh` | v14 minus 633 characters (9 lines) | the two marked blocks (`source companion.sh`, `companion_report_only "$vrc"`); the rest differs from v13's only in comments and the CUDA pin | v15 differs |
| `box/flow.sh` | v14 minus 283 characters (4 lines) | the `companion_snapshot` block and a report-only comment on `final_verdicts`; = v13's code apart from comments | v15 differs |
| `tests/fixtures_scorer.py` | v14 minus 11,418 characters (178 lines) | `decode_rows()` in the items, the companion builders and the Z cases | v15 differs |
| `tests/dryrun_flow.py` | v14 minus 3,576 characters (41 lines) | the companion stub and checks S5-S8; = v13's apart from v14's S1b pin check | v15 differs |
| `tests/dryrun_probe_cpu.py` | v14 minus 1,760 characters (24 lines), **= the reshape builder's v4 copy** | the decode-row dry run | v15 differs |
| `tests/schema_vs_dryrun.py` | v14 minus 592 characters (8 lines), **= the builder's v4 copy** | the decode-row schema checks | v15 differs |
| `tests/mutation_scorers.py` | **= v13's bytes** (v14's change was report only; not a pure deletion, so v13's reviewed bytes are taken) | the report-only whitelist rules and checks, the companion records | v15 differs |
| `box/operator/SYNC_FILES.txt` | **= v13's bytes** (v14 minus its three companion lines) | the companion sync line | v15 differs |
| `PREREG_m0e.md`, `box/operator/SESSION_DIFF.md` | rewritten docs | v14's report-only text marked as history; decision F, the carried-over GO, v16's budget; SESSION_DIFF keeps the two prep steps | |
| removed | `box/companion.sh`, `box/companion.py`, `manifest/a55ab7d5_test_pytest.ini`, `tests/test_companion.py` | report only | |
| replaced | `tools/seal_v14.py` by `tools/seal_v16.py`; new outside the seal: `REPORT.md`, `REPORT_ONLY_JOB_PLAN.md` | | |

- **The deletion-only rule:** v16's text is a character subsequence of v14's, with exactly the pinned count removed.
  `tests/out/report_only_removed.txt` lists every removed line, 558 in 10 files. The seal also refuses any report-only
  token in a code file.
- **Labels kept:** comments and the SUMMARY.md title string still say "v14" where v14 said it. v16 keeps v14's bytes apart
  from the packet path and the report-only deletions.

## 2. Suites on the final bytes (MEASURED; `tests/out/RUN_STATUS.md`, 12:41:36-12:50:09 UTC)

| suite | result |
|---|---|
| stage 1 | 3/3 rc 0 |
| fixtures_cpu | 91/91 |
| prove_device_code | IDENTICAL (DIFFERENT on v12's and v13's trees, as required) |
| dryrun_probe_cpu | OK |
| schema_vs_dryrun | 8/8 |
| fixtures_scorer | 124/124 |
| fixtures_stage2b | 112/112 |
| mutation_scorers | s3 74,327 / 73,963 not PASS / 364 PASS whitelisted / **0 not whitelisted** / 0 crashes; s2 7,112 / 6,898 / 214 / 0 / 0 |
| test_stage2b_arm / dryrun_flow / test_stop_plan | 14/14 / 29/29 / 27/27 |
| test_idle_guard / test_operator_paths | 105/105 / 22/22 |
| Kimi's 4 scripts | 0 contract failures |
| fail-first on v13's scorer | 42/124 |
| s6 / seal-rules negative control | 2/2 / 52/52 |
| rehearsal-3 rescore | OK |
| syntax / ruff | 7 sh + 30 py / clean |

0 pycache; 0 files without o+r (directories o+rx). The packet md5s were unchanged across the run.

- **Report-only tests removed:** `test_companion.py`, v15's isolation fixtures, the Z cases, the report-only mutation
  rules.
- **The mutation counts** equal v14's before its additions: 364 + 214 whitelisted PASS, with v13's rules.

## 3. Budget (PREREG section 7; durations CLAIMED, arithmetic and v12 times MEASURED)

| row | GPU-min | $ at the $3/GPU-h ceiling |
|---|---|---|
| **expected** (stage 3 141-222 s, no report-only step) | **17.28 to 18.63** | 0.86 to 0.93 |
| v12's measured session minus the removed work | 16.40 | 0.82 |
| patched arm cold | 22.33 to 23.68 | 1.12 to 1.18 |
| **every arm cold** | **27.38 to 28.73** | 1.37 to 1.44 |
| bounded rows a-e (deadlines unchanged) | 78.25 to 84.67 | 3.91 to 4.23 |
| arithmetic ceiling | 86.17 | 4.31 |

These are v13's rows; v14 and v15 were 22.80-26.80 and 23.37-28.30 expected with the additions. All are under the
90 GPU-min cap.

## 4. Seals (`tools/seal_v16.py`, 2026-11-09 12:50:25 UTC; `tests/out/seal.log`)

```
d7eb8e2320302a198e324ac53503b805  serving/m0e_20261109_v16/PREREG_m0e.md
21a7e352b67796e80e12f47b5fbc2aad  serving/m0e_20261109_v16/PINS_m0e.md5
d5d155e1bfc41c862d1add51d4cc367e  serving/m0e_20261109_v16/MD5SUMS_m0e
```

- PINS 39 lines (v13's list); MD5SUMS 51 files. Both verified afterwards.
- Seals v1-v15 intact.
- For `check_pins.sh`: use these three values.

## 5. The separate report-only job

A plan only: `serving/m0e_20261109_v16/REPORT_ONLY_JOB_PLAN.md`. It is outside the seal and not built. T3 commissions the
build after the main job has run.

## 6. Remaining unverified

- **No GPU, real-weight or box run of these bytes:** the 32-row calls on the one build and Part B on real weights are
  measured only on CPU stand-ins. SASS identity is the builder's evidence.
- **Still pending:** Sol's narrow re-check of v16, the two operator-prep steps, the box state and the price at start.
