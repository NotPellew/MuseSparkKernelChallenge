# M0e v15: the fix round for Sol's re-check of v14 (written 2026-11-09, `date -u` 12:03 UTC; NOT RUN on the box; SEALED 12:02:35 UTC)

**State.**
- **The patch is unchanged:** `8c74d628c594bf6cc44854312005b360` (156,623 B), the scored bytes, as in v14. Only the box
  job changes.
- **Sol's re-check of v14** (`serving/m0e_20261109_v14/REVIEW_v14_sol.md`, FIX FIRST) found two ways a REPORT-ONLY
  addition could move a verdict. Both are fixed (PREREG section 10, intro and 10.0-10.4).
- **The GO** is recorded in PREREG as carried over under the standing rule and **decided** for md5
  8c74d628c594bf6cc44854312005b360: the same patch md5 and conditions. T3's stage 1 on 8c74d628 (2026-11-09T11:06:57Z)
  stays valid, because the patch bytes are unchanged.
- **Scope:**
  - dev-job session `20261109T113751-m0e-v15-build-de192630f220`, CPU only, `-I -B` everywhere;
  - no GPU, VM, `vmctl`, `okc`, network, git writes or sub-agents;
  - v1-v14, the reshape packets and the companion directory not modified (v14's seals verified unchanged).

## 1. The fixes

**Finding 1: decode rows inside Part B.** v14 ran them in `part_b_item` before the item's meter and save. Sol's CPU
reproduction gave 0 items and INCOMPLETE on a sticky CUDA error.
- `part_b_item` no longer calls `decode_rows` (`tools/seal_v15.py` checks the AST).
- A new probe stage, `m0e_probe.py decode` (`stage_decode`), runs as its own process. `box/report_only.sh`
  `decode_report_only` starts it in `s3_run` only after Part B's process has exited, its records and exit code are on
  disk and the fetcher is stopped.
  - It reads Part B's saved items read only, and writes only `25_decode/`.
  - Per admitted item it rebuilds the layer, the banks (`build_fast`), the iso1024 inputs and the FP64 reference, then
    runs `decode_rows`.
- **One deadline:** the whole step, every part at its cap (cap + 145 s), ends by HARD_END - 360 s.
  - The **mandatory reserve of 360 s** is the summed caps of the cleanup (245 s) and both final scorers (90 s), plus 25 s
    for their short unbounded steps (PREREG 10.0).
  - The process cap is min(180 s, spare - 145 s). Below 60 s the step does not start (a finding).
- **Verdict inputs:** every record a verdict reads (`01_warm`, `02b_tiny`, `20_part_b`, `30_stage3`, `fetch`,
  `patch_md5.txt`, `cuda_sha256.txt`) is archived and md5-listed before the process and listed after. A difference
  restores the archive and is a prominent finding.
- **The scorer:** Part B's item records are strict again: `load` and `load_items` are v13's code, and v14's
  `REPORT_ONLY_ITEM_KEYS` strip is gone. The report reads `25_decode/` and the step's receipts. v14's duplicate-key
  exception is gone too.

**Finding 2: the companion's pre-cleanup snapshot spent the cleanup's time.** Sol's file-clock reproduction left the
cleanup unverified and gave INCOMPLETE.
- The snapshot is gone: `flow.sh` has no report-only line any more, and nothing optional runs before the cleanup except
  the reserved decode step.
- The companion runs after both verdicts, so after the mandatory cleanup. It builds its own tree copy by exactly the
  launcher's steps (`box/companion_tree.sh`) under one KILL timeout (process group):
  - the a55ab7d5 file list;
  - the originals' md5s;
  - `git apply`;
  - `tree_m0e.md5`.
- **The whole optional step has one deadline**, HARD_END - 90 s (its own teardown reserve). It does not start with less
  than 120 s left, and a cut tree build skips it, each with a finding.

**Unchanged:**
- both verdicts' rules, every deadline, the session, the sync line (only its comment);
- the patch docs (PR_DESCRIPTION.md, DESIGN_m0e_selftest.md);
- Sol's nonblocking note (a failed companion container removal) stays a report-only finding, as before.

## 2. Suites on the final bytes (MEASURED; `tests/out/RUN_STATUS.md`, `suite_summary.tsv`, 11:47:51-12:02:04 UTC)

| suite | result |
|---|---|
| stage 1 | 4/4 rc 0 (selftest PASS; CLEAN 156,623 B; applies; pytest.ini equal) |
| fixtures_cpu | 91/91 |
| prove_device_code | IDENTICAL (DIFFERENT on v12's and v13's trees, as required) |
| dryrun_probe_cpu | OK (defects 10/10, mixed, selftest, decode rows) |
| schema_vs_dryrun | 11/11 |
| fixtures_scorer | 146/146 |
| fixtures_stage2b | 112/112 |
| mutation_scorers | s3 84,370 / 73,963 not PASS / 10,407 PASS whitelisted / **0 not whitelisted** / 0 crashes; report-only 10,043, **0 changed**; s2 7,112 / 6,898 / 214 / 0 / 0 |
| test_stage2b_arm / dryrun_flow / test_stop_plan | 14/14 / 33/33 / 27/27 |
| test_idle_guard / test_operator_paths | 105/105 / 22/22 |
| test_companion / companion_sync_perms | 51/51 / 1/1 |
| test_report_only_isolation | **8/8** |
| Kimi's 4 scripts | 0 contract failures; under 90 GPU-min; price gate all_ok |
| s6 / seal negative control | 2/2 / 17/17 |
| rescore of rehearsal 3 | OK |
| syntax / ruff | 9 sh + 33 py / clean |

0 pycache; 0 files without o+r. The packet md5s were unchanged across the run.

**Whitelist change:**
- the `decode_rows*` field rule of v14 is replaced by a `25_decode/*` record rule (9,911 PASS);
- `40_companion/*` stays (132 PASS);
- both are justified as report only and verdict-free (all 10,043 left PASS and summary.json byte-identical);
- the other 364 (s3) + 214 (s2) whitelisted PASS are v14's.

## 3. Fail-first (MEASURED)

| fixture | v14's code | v15's code |
|---|---|---|
| D0 control: an ordinary caught exception in a decode launch | PASS, 20 items | PASS, 20 items |
| D1 a decode-row crash (the process aborts) | **FAIL**: Part B exit 134, 0 items, INCOMPLETE | PASS, 20 items, summary = control, finding "decode step ended abnormally" |
| D2 a decode-row hang | **FAIL**: Part B exit 124, 0 items, INCOMPLETE | PASS, finding "decode step TIMED OUT" |
| D3 a sticky CUDA error in a decode launch | **FAIL**: 0 items saved, INCOMPLETE (Sol's result) | PASS, finding per item |
| R1 Sol's numbers: HARD_END 1000, stage 3 ends at 850, report-only work slow to its caps | **FAIL**: cleanup unverified, scratch present, INCOMPLETE (Sol's result) | PASS: cleanup verified at 860, finding "decode rows NOT RUN" |
| R2 stage 3 ends at 300, report-only work slow to its caps | PASS | PASS: the decode step timed out at 509 (deadline 640), cleanup verified |
| R3 stage 3 ends at 780, then the companion with its tree slow to its cap | PASS | PASS: cleanup verified at 790; the companion's tree cut, a finding, done by 883 |
| scorer fixtures Z1-Z18 (v15's) | v14's scorer 130/146; v13's 43/146 | 146/146 |
| broken scorer F15a (the decode exit code in the verdict) | | 144/146 (Z8, Z15); mutation run 5 changed, FAIL |

## 4. Changed files versus v14 (MEASURED, by script)

- **Changed (12):**
  - `PREREG_m0e.md`, `box/operator/SESSION_DIFF.md`, `box/operator/SYNC_FILES.txt` (comment);
  - `box/run_m0e.sh` (marked lines: source `report_only.sh`, `decode_report_only`), `box/flow.sh` (the snapshot block
    removed);
  - `box/m0e_probe.py` (the decode stage), `box/m0e_score.py` (strict items, the report from `25_decode/`),
    `box/companion.py` (no snapshot);
  - `tests/fixtures_scorer.py`, `tests/mutation_scorers.py`, `tests/dryrun_flow.py`, `tests/test_companion.py`.
- **Replaced:** `box/companion.sh` by `box/report_only.sh`; `tools/seal_v14.py` by `tools/seal_v15.py`.
- **New:** `box/companion_tree.sh`, `tests/test_report_only_isolation.py`.
- **Path-only or identical (40):** among them the patch, the manifests, both patch docs, the stage 2b scorer and producers,
  `verdicts.py`, the idle guard, the session and stop plan.
- **Regenerated by the seal:** `PINS_m0e.md5`, `MD5SUMS_m0e`.

## 5. Budget (PREREG section 7; durations CLAIMED, arithmetic and v12 times MEASURED)

| row | GPU-min | $ at the $3/GPU-h ceiling |
|---|---|---|
| expected: v14's, with the decode step [30, 70] s after Part B and the companion [335, 510] s with its tree copy | **23.37 to 28.30** | 1.17 to 1.42 |
| v12-measured basis plus the additions | 22.48 to 26.07 | 1.12 to 1.30 |
| patched arm cold | 28.42 to 33.35 | 1.42 to 1.67 |
| every arm cold | **33.47 to 38.40** | 1.67 to 1.92 |
| bounded rows a-e (deadlines unchanged) | 78.25 to **84.67** | 3.91 to 4.23 |
| arithmetic ceiling (the last local command) | 86.17 | 4.31 |

Every row is under the 90 GPU-min cap. The expected schedule fits the 960-s stage 3 window (high end 942 s, including
the companion's 90-s reserve).

## 6. Seals (`tools/seal_v15.py`, 2026-11-09 12:02:35 UTC; `tests/out/seal.log`)

```
153e54c5291ca121375911e2e5062fa4  serving/m0e_20261109_v15/PREREG_m0e.md
b674e9aeae4ef7fd4177099a84853696  serving/m0e_20261109_v15/PINS_m0e.md5
841c3bbf4771634cdd4493210522fce7  serving/m0e_20261109_v15/MD5SUMS_m0e
```

- PINS 51 lines (including the companion's 8 files); MD5SUMS 57 files. Both verified afterwards.
- Seals v1-v14 intact.
- For `check_pins.sh`: use these three values.

## 7. Remaining unverified

- **No GPU, real-weight or container run:**
  - the decode stage's real CUDA path, its per-item time ([30, 70] s CLAIMED) and the library loads from the build cache;
  - the companion's tree build on the box ([5, 30] s CLAIMED), its GPU and CPU cases, and pytest in the image.
- **Fault and clock cases are host control-flow tests with stubs and a file clock** (as Sol's), not hardware
  measurements. Real docker timeout and removal semantics are unverified.
- **The 360-s reserve is the sum of the cleanup's and scorers' caps.** The cleanup's few unbounded short steps (`du`,
  `find`, the idle guard stop) are covered by a 25-s margin (CLAIMED).
- **A GPU hang that docker cannot kill quickly** would slow the cleanup's `docker rm -f` exactly as a Part B hang would.
  That is not new in v15 (CLAIMED).
- **Still pending:** Sol's narrow re-check of v15, the two operator-prep steps, the box state and the price at start.
