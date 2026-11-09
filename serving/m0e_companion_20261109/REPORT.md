# M0e companion job (decision G): built and sealed on the v16 harness (written 2026-11-09, `date -u` 19:26 UTC; NOT RUN)

**Where the job comes from.** It is v16's box job with only its stage step replaced. ONE container step runs the
companion SM90 GPU test file (141 cases), with pytest and a JUnit record, then GPU_RUN.md's CPU check, on v16's patched
tree.
- No decode rows (G2), no on-box summary or scorer.
- The PC desk parser judges the fetched records.

**Decision G and the GO** are recorded verbatim in PREREG_m0e.md section 0. The GO is recorded as DECIDED. v16, the
report-only packets v1-v3 and the companion packet are not edited; their seals verify.

## 1. Seals (`tools/seal_companion.py`, 2026-11-09 19:25:38 UTC; `--check` OK)

```
900fd9b4be72754a7abc366c6f8fd1a2  serving/m0e_companion_20261109/PREREG_m0e.md
80a7b3bda753d91a934d1b0818dc61be  serving/m0e_companion_20261109/PINS_m0e.md5
22baf651a376ff78ea266bbca2fdfec0  serving/m0e_companion_20261109/MD5SUMS_m0e
```

PINS covers 27 files (every input the launcher reads) and MD5SUMS 60 files.

## 2. v16 -> companion: every file, proven by the seal tool

- **v16's bytes:** 18 files (12 identical, 6 differing only in the packet path). They include `session.py` and the operator
  templates, `SYNC_FILES.txt`, `detached.sh`, `idle_guard.py`, the tree-build manifest, `patch.diff` (8c74d628),
  `make_tree.sh` and `test_operator_paths.py`.
- **The companion's bytes:** its 8 test files and a55ab7d5's `test/pytest.ini`.
- **Removed:** 22 v16 code and data files (the stage 2b / 3 producers, scorers, probe, offline qualifier, fetch plan,
  items, their tests) and 87 records. No kept box file names any of them.

**Changed** (diffs in `tests/out/diffs/`):

| file | diff | change |
|---|---|---|
| `box/run_m0e.sh` | -200 +71 | The stage step only (detailed below) |
| `box/flow.sh` | -20 +6 | `flow_main` = `comp_run; final_cleanup; final_verdicts` |
| `box/operator/stop_plan.py` | -8 +12 | AST-identical apart from `STAGE2B_CAP = 3520` / `BOX_HARD_END = 1050 + STAGE2B_CAP` -> `COMP_CAP = 1050` / `BOX_HARD_END = 90 + COMP_CAP` (1140). Also one docstring paragraph and the numeric comments |
| `box/operator/SESSION_DIFF.md` | +23 | one inserted section 17 |
| `tests/test_stop_plan.py` | -22 +28 | the stage 2b checks replaced by the companion window's |
| `tests/test_idle_guard.py` | -1 +1 | its stage marker string |
| `tests/dryrun_flow.py` | rewritten | the one-step flow |
| `PREREG_m0e.md` | rewritten | |

**The `run_m0e.sh` change.**
- **Ten segments are proven to be v16's text:** option parsing, the watchdog, sections 0-2 (pins, preflight, the
  exact-a55ab7d5 tree build, `git apply`, `tree_m0e.md5`), the container names, `stop_fetcher`, `cleanup`, the traps,
  the GPU lock, `final_cleanup` and the exit tail.
- **What is new:**
  - the header and the caps;
  - `HARD_END = START + COMP_CAP`;
  - the `comp_cap_s` key;
  - a 9-line copy of the companion files into the tree, md5-checked;
  - `comp_run` and `comp_stage`, replacing sections 3 and 4. They keep v16's stage 3 container start, the write probe,
    the CUDA pin b3a158ce and the build-directory check; the only change is `-w "$TREE"`. Each run uses v16's per-step
    pattern: `cap_for`, then inner TERM, outer KILL at cap + 25;
  - `final_verdicts`' first lines (exit 0 if the GPU run reached an exit code, else 21);
  - the unused `TINYT` line deleted.

**New files:**
- `tools/desk_companion.py` (the PC desk parser), `tools/seal_companion.py`;
- `manifest/companion_tests.md5` and the 141- and 72-case inventories;
- tests: `test_desk_companion.py`, `dryrun_launcher.py`, `test_seal_rules.py`, `check_prep_permissions.py`,
  `record_real_pytest.sh`, `run_suites.sh`, and `fixtures/real_pytest/` (real pytest 9.2.0 recordings).

## 3. Suites on the final bytes (MEASURED; tests/out/RUN_STATUS.md, 19:23:09-19:25:29 UTC)

| suite | result |
|---|---|
| stage1 / syntax / ruff | 3/3 CLEAN / 9 sh + 24 py / clean |
| dryrun_flow / test_stop_plan | 8/8 / 28/28 |
| test_operator_paths / test_idle_guard (v16's files) | 22/22 / 105/105 |
| test_desk_companion | 74/74 (44 fixtures, 23 mutants) |
| dryrun_launcher (real `detached.sh` + `run_m0e.sh`, stub docker) | 27/27 (E1-E10, 5 launcher mutants) |
| prep1_permissions (5,625 synced files) / test_seal_rules | OK / 16/16 |
| integrity / hygiene | 5 packets and v16's run records unchanged / clean |

A first run found an unused import and the dev-job umask, which had left 27 evidence files without o+r. Both were fixed.

## 4. Desk parser fail-first (MEASURED)

`tests/test_desk_companion.py` runs every fixture on two parsers: v15's report-only JUnit reader
(`serving/m0e_20261109_v15/box/companion.py` `junit()` + `findings()`, imported read-only) and the desk parser. Each
fixture is built so that one check is its sole reason.

**v15 calls these clean; the desk parser says INCOMPLETE** (24 defects the old code let through):

| check | fixture |
|---|---|
| J | the root is `<testsuite>` with no `<testsuites>` (J3); the suite is not named pytest (J4); two suites (J5); `<properties>` in the suite (J6); a case with no time (J7); an unexpected child element (J9) |
| T | declared failures=2 with none present (T1); `tests="141.0"` (T2) |
| I | a planned case replaced by an unplanned one, the totals consistent (I1) |
| L | the log missing (L1); the summary contradicting the JUnit (L2); a case line contradicting its JUnit case (L3); a line after the summary (L4); no header (L5); a repeated line (L6); an unknown summary word (L7); an unplanned case line (L8); truncated (L9); format drift (L10) |
| E | the cap missing (E3) or out of range (E4) |
| ID | another patch md5 (ID1), another CUDA sha (ID2), the test-file record missing (ID3) |

**Both reject** (13): J1, J2, J8, J10, D1, X1-X4, R1, R2, E1, E2. **Controls** (COMPLETE):

| fixture | headline |
|---|---|
| all passed | "141 passed" |
| 3 failed | "138 passed, 3 failed, 0 errors, 0 skipped" |
| the REAL GPU recording, all skipped (CUDA hidden) | "0 passed, 0 failed, 0 errors, 141 skipped" |
| the REAL CPU recording | "72 passed" |
| the REAL probe recording | "5 passed, 1 failed, 0 errors, 2 skipped" |

The REAL GPU recording is one v15 reports as skipped. No INCOMPLETE output says "<n> passed" (property P).

**Mutants: 23 of 23 caught**, each removing one check:

| mutant | check removed | caught by |
|---|---|---|
| M1 | the envelope | J4, J5 |
| M2 | the DTD refusal | J2 |
| M3 | duplicates | D1 |
| M4 | the totals | T1 |
| M5 | the inventory | I1 |
| M6 | the per-case log | L3, L10 |
| M7 | the summary counts | L2 |
| M8 | the summary is last | L4 |
| M9 | the exit code required | X1, X2 |
| M10 | the exit code is 0 / 1 | X3, X4 |
| M11 | the exit code agrees with failures | R1, R2 |
| M12 | identity | ID1-ID3 |
| M13 | not_run | E1 |
| M14 | the cap range | E4 |
| M15 | one outcome per case | J8 |
| M16 | INCOMPLETE prints counts | the property check |
| M17 | the header | L5 |
| M18 | repeated lines | L6 |
| M19 | unplanned lines | L8 |
| M20 | unknown words | L7 |
| M21 | the time attribute | J7 |
| M22 | unexpected children | J9 |
| M23 | skipped | E2 |

The launcher dry run also catches **5 launcher mutants**: the companion md5 check removed, `-w $REPO`, the CUDA pin not
enforced, the build check ignored, and the CPU check first.

## 5. Budget against the 30 GPU-min cap (durations CLAIMED; bases and arithmetic MEASURED)

**Structure: v16's.** `COMP_CAP = 1050` replaces `STAGE2B_CAP + 960`. The box hard end is S+1140; every offset after it
is v16's.

**MEASURED bases** (v16's run):

| step | time |
|---|---|
| the launch | S+104 |
| the tree | 1 s |
| a container start, the CUDA pin and the build check | 9 s |
| fetch to stop | 8 s |
| the stop attempt | 24.2 s |

**The GPU file's cap:** 780 s (GPU_RUN.md: 5-7 min cold), and the CPU check 120 s. At S+104 the GPU file gets its full
780 s; at the S+300 cutoff, 678 s.

| row | GPU-min | $ at $3/GPU-h |
|---|---|---|
| **expected** | **7.62 to 10.35** | 0.38 to 0.52 |
| every launcher step at its cap | 19.87 | 0.99 |
| bounded rows a-e | 21.08 / 23.23 / 23.98 / 26.50 / **27.50** | 1.05 to 1.38 |
| **arithmetic ceiling** (the last local command) | **29.00** | 1.45 |

Every row is below 30. No optional step was shrunk.

## 6. Not verified

- **No GPU, container, VM or image run.** Untested so far:
  - the image's pytest (version, output formats; another format makes the record INCOMPLETE, fail closed);
  - nvcc and the three cold builds;
  - the 141 GPU cases;
  - the CPU check against the real modules;
  - real durations;
  - real docker semantics (the dry run's docker is a stub).
- **The planned inventories** come from the companion's local collection. The real recordings match them (C3, C4).
- **Still pending:**
  - Sol's re-check (the GO's condition);
  - T3's operator preparation, with both required steps and their receipts;
  - `earliest_utc`;
  - the price, the box state and the start rate.
