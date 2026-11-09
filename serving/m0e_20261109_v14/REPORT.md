# M0e v14: the box job re-pinned to the one-build patch 8c74d628, plus two report-only additions (written 2026-11-09, `date -u` 10:53 UTC; NOT RUN on the box; SEALED 10:52:19 UTC)

**State.**
- **What this is:** v13's sealed stage 2b + stage 3 harness, re-pinned to `serving/m0e_reshape_20261109_v4/patch.diff`:
  - md5 `8c74d628c594bf6cc44854312005b360`, 156,623 B, sha256 `c50d52cc...339b`;
  - CUDA sha256 `b3a158ce...`, extension tag `738f2613`;
  - one build, with the self-test's 32 x 32-row calls and the T8 empty-route launch restored, judged by the main bounds.

  It follows the builder's v3 and v4 `BOXJOB_HANDOFF.md`, v3's `REPORT.md` and `tests/README.md`.
- **Two report-only additions (Yannic, 2026-11-09 ~09:45 and ~09:55 UTC; PREREG section 10):**
  - the decode-width rows (T = 1, T = 8) and the t32 / t1024 margins (Opus's re-check, notes N2 and N3);
  - the companion SM90 GPU regression test after both verdicts (Sol's re-check, FIX FIRST on that item).

  Neither is a verdict input, and the job exit stays the verdicts' code.
- **Yannic's GO is recorded in PREREG as decided for md5 8c74d628c594bf6cc44854312005b360.** It covers one H200 start for
  stages 2b + 3, under the same conditions:
  - sealed;
  - a narrow Sol re-check finds nothing to fix;
  - stage 1 recorded by T3;
  - spot < $3/GPU-h, cap 90 GPU-min, the numerics-only exemption.

  The standing carry-over rule covers fixed versions of that md5. Decisions A-E stay.
- **Scope:**
  - dev-job session `20261109T091344-m0e-v14-build-f2665dd01c9f`, CPU only, `-I -B` on every Python run;
  - no GPU, VM, `vmctl`, `okc`, network, git writes or sub-agents;
  - v1-v13, `serving/m0e_reshape_20261109*/` and the companion directory not modified (read only).

## 1. What changed for the box job

**Re-pin to 8c74d628** (the v3 and v4 handoffs):
- **Identities:**
  - patch md5, size and sha256;
  - CUDA `b3a158ce` (v13: `2a541f34`) and tag `738f2613` (v13: `2f21aa7a`);
  - five file md5s of the 14-file inventory: `__init__.py`, `wgs_api.h` `691f40c1`, `wgs_pipeline.cuh`, `runner.py`,
    `selftest.py`;
  - stage 2b's `PATCH_MD5`.
- **Compiled input:** v4's is v3's byte for byte (`tests/prove_device_code.py` reads the builder's
  `compiled_input_v3_vs_v4.json` and checks it against the tree: IDENTICAL).
- **Records:**
  - the path sequence 32 x `["main", 32]` then main 384/384/256;
  - clean `{t32, main}`;
  - ten defect records per item;
  - all judged by `MAIN_BOUNDS` (probe `run_build("t32")`; scorer `SEQUENCE`, `clean_schema`, `item_schema`,
    `clean_problems`, `score_part_b`).
- **Fail-first of the re-pin:** v14's fixtures on v13's scorer give 43/142.
- **Comments only:**
  - `flow.sh` and `run_m0e.sh` lose their stale Part A mentions;
  - `test_idle_guard.py` explains its "v12" label in a comment, with its code AST-identical to v13's.

  The seal enforces this. Its negative control catches all 16 mutants and passes the 2 real files (18/18).

**Report-only addition 1, the decode rows and the margins** (Opus's N2 and N3; PREREG 10.1-10.2):
- **Where they run:** `m0e_probe.py` `decode_rows`, last in each admitted Part B item, after everything a verdict reads.
  - For T = 1 and T = 8: 32 runner calls, one per local expert, of its first T iso1024 rows. That is the 1-n-tile
    instance `wgs_seg<PB, 1>` that decode uses and no load-time launch reaches.
  - They are compared with the item's FP64 reference by `block_stats`, per expert and pooled.
  - They are skipped if less than 120 s of Part B's budget is left.
  - No patch byte and no admission or self-test step changes.
- **Where they are recorded:**
  - the item record's `decode_rows`;
  - `report_only.json` and SUMMARY.md's last section: values, fractions of the MAIN bounds, the worst expert, and
    [min, max] over items, together with the t32 / t1024 clean margins and weakest-defect multiples.
- **How the scorer ignores them:**
  - `load_items` removes `decode_rows` right after the item parses and before its schema check;
  - the report section runs after `summary.json` is written, under try/except.
  - The one exception: a raw duplicate JSON key inside `decode_rows` makes the item file not strict JSON (decision B,
    fixture Z14). `json.dumps` never writes one.

**Report-only addition 2, the companion SM90 GPU regression test** (Sol's FIX FIRST item; PREREG 10.3):
- **When:**
  - `flow.sh` copies the patched tree's `python/` (verified: the 14 md5s and the file list) right after stage 3, before
    the cleanup deletes the tree;
  - `final_verdicts` calls `companion_report_only` after `verdicts.py` and before the exit;
  - it runs only if the cleanup was verified, the job exit is 0 and verdicts.json says STAGE 2 PASS and PASS.
- **Where:**
  - its own container from the judge image;
  - the copy read-only, with the 8 companion files and a55ab7d5's `test/pytest.ini` added only now;
  - only `40_companion/` writable, no repo or results mount;
  - a fresh `TORCH_EXTENSIONS_DIR`, so the builds are cold;
  - nothing is installed (a missing pytest is a finding).
- **Commands:** GPU_RUN.md's two pytest commands with `--junitxml`: the CPU files with CUDA hidden (cap 120 s), then the
  GPU file (cap 600 s; not started with less than 300 s left).
  - Each cap is clipped to the stage 3 HARD_END minus 90 s.
  - Inner TERM, outer KILL.
- **Recorded:** full logs, JUnit, rc, seconds and caps; `companion.json` with the per-case counts and findings; then
  `REPORT_ONLY.md` (first line: the count), also printed to the launcher log.
- **How the scorers ignore it:** `m0e_score.py`, `stage2b_score.py` and `verdicts.py` name no companion path (source check
  S7).
  - `companion_report_only` has no `exit` (S8) and sits after `vrc` is set (S5).
  - A signal only stops it.
  - test_companion re-runs all three scorers after the companion: byte-identical verdict files and codes in all 8
    scenarios.
- **Sync and pins:**
  - `SYNC_FILES.txt` gains `serving/m0e_reshape_20261109_v4_companion/test/`;
  - PINS adds the 8 files (the companion's MD5SUMS, md5 `f5d92aed`), `box/companion.sh`, `box/companion.py` and the
    pytest.ini copy;
  - the permission rule holds (12 files o+r, 17 parent dirs o+rx).
  - A missing or changed companion file now refuses the whole job at its start, as every pin does.

**Opus's N4:** PR_DESCRIPTION.md and DESIGN_m0e_selftest.md now state the upstream tuner step for the phase-A cost
table (MEASURED in our copy, `problems/decode_layer/pubbase_20261102/keell/cand_keell_orig.py:5579-5581`).

## 2. Suites on the final bytes (MEASURED; `tests/out/RUN_STATUS.md`, `suite_summary.tsv`, run 2 10:35:36-10:51:29 UTC)

**Passing suites:**
- stage 1 4/4 rc 0 (selftest PASS; CLEAN, 156,623 B; applies to a55ab7d5; pytest.ini equal to a55ab7d5's);
- fixtures_cpu 91/91;
- prove_device_code IDENTICAL (DIFFERENT on v12's and v13's trees, as required);
- dryrun_probe_cpu OK: defects 10/10, mixed, selftest 37 launches, decode rows. In the decode rows, a defect on 1-token
  launches gave T=1 excess 0.0254 on its expert vs at most 1.3e-4 elsewhere, and T=8 at most 1.9e-4;
- schema_vs_dryrun 11/11;
- fixtures_scorer 142/142; fixtures_stage2b 112/112;
- test_stage2b_arm 14/14; dryrun_flow 33/33; test_stop_plan 27/27;
- test_idle_guard 105/105; test_operator_paths 22/22;
- test_companion 43/43; companion_sync_perms 1/1;
- Kimi's 4 scripts: 0 contract failures, under 90 GPU-min, price gate all_ok;
- s6 negative control 2/2; seal negative control 18/18;
- rehearsal-3 rescore OK;
- syntax 8 sh + 32 py; ruff clean;
- 0 pycache; 0 files without o+r.

**The mutation test:**
- s3: 83,129 mutations; 74,103 not PASS; 9,026 PASS whitelisted; **0 PASS not whitelisted**; 0 crashes.
- **Report-only: 8,802 mutations.** 8,662 left the verdict PASS and summary.json byte-identical, 140 are the duplicate-key
  INCOMPLETE, and **0 changed anything else**.
- s2: 7,112 / 6,898 / 214 / 0 / 0.
- **Whitelist change:** two rules, both justified as report only and checked to be verdict-free.
  - `decode_rows*`: 8,540 PASS.
  - `40_companion/*`: 122 PASS.
  - The 364 earlier whitelisted PASS are unchanged.

**Fail-first:**
- v14's fixtures on v13's scorer: 43/142.
- Broken scorer F14a (no strip): 45/142.
- Broken scorer F14b (decode rows schema-checked into the verdict): 140/142 (Z5, Z6). Its mutation run: 7,640
  report-only mutations changed the verdict, MUTATION_TEST FAIL.
- The builder's v4 copy is not informative: it has no `manifest/`, so every case errors.

**Run 1** (10:20-10:34 UTC) gave the same results. One scaffolding defect: Z12 raised on scorers without `report_only`, so
the fail-first runs stopped early. Z12 and Z13 now fail instead of crashing, with their expectations unchanged, and run 2
re-ran everything. The packet md5s were unchanged across run 2.

## 3. Changed files versus v13 (MEASURED, by script)

- **Changed (21):**
  - `patch.diff`, `manifest/tree_m0e.md5`;
  - `box/m0e_probe.py`, `box/m0e_score.py`, `box/verdicts.py`, `box/stage2b_score.py` (PATCH_MD5 only);
  - `PREREG_m0e.md`, `box/operator/SESSION_DIFF.md`, `box/operator/SYNC_FILES.txt`, `DESIGN_m0e_selftest.md`,
    `PR_DESCRIPTION.md`;
  - `tests/prove_device_code.py`, `tests/fixtures_cpu.py`, `tests/dryrun_probe_cpu.py`, `tests/schema_vs_dryrun.py`,
    `tests/fixtures_scorer.py`, `tests/dryrun_flow.py`, `tests/mutation_scorers.py`.
  - Of these, the seal holds three to tighter rules:
    - `box/flow.sh` and `box/run_m0e.sh`: comments, the CUDA pin, and marked report-only blocks only (3 code lines);
    - `tests/test_idle_guard.py`: one comment, the AST v13's.
- **New (4):** `box/companion.sh`, `box/companion.py`, `manifest/a55ab7d5_test_pytest.ini`, `tests/test_companion.py`.
- **Replaced:** `tools/seal_v13.py` by `tools/seal_v14.py`.
- **Path-only or identical (28):** everything else, among them the items and fetch plan, the idle guard, the operator
  session, stop plan, preflight, `detached.sh`, the schema module and the stage 2b producers.
- **Regenerated by the seal:** `PINS_m0e.md5`, `MD5SUMS_m0e`.

## 4. Budget (PREREG section 7; durations CLAIMED, arithmetic and v12 times MEASURED)

- **Expected:** 22.80 to 26.80 GPU-min ($1.14 to $1.34 at the $3 ceiling).
  - Stage 3 is [141, 222] s, as v13; v12's measured Part B already held the 32-row calls.
  - Plus the decode rows, [1, 10] s.
  - Plus the companion, [330, 480] s: container, CPU files 10-30 s, GPU file 300-420 s cold per GPU_RUN.md, teardown.
  - Before the additions: 17.28 to 18.63.
- **v12-measured minus the removed work, plus the additions:** 21.92 to 24.57.
- **Patched arm cold:** 27.85 to 31.85. **Every arm cold:** 32.90 to 36.90 ($1.65 to $1.85).
- **Bounded rows a-e:** 78.25 to 84.67, unchanged. The companion runs inside the stage 3 window and ends 90 s before its
  HARD_END, and the decode rows run inside Part B's cap.
- **Arithmetic ceiling:** 86.17 ($4.31). Every row is under the 90 GPU-min cap.
- **Per item (CLAIMED):** the decode rows add at most about 0.4 s.

## 5. Seals (`tools/seal_v14.py`, 2026-11-09 10:52:19 UTC; `tests/out/seal.log`)

```
befd4a0154824e6d01fdab46c1e175cb  serving/m0e_20261109_v14/PREREG_m0e.md
60d27c13be4ea05393512f9d4071dd3a  serving/m0e_20261109_v14/PINS_m0e.md5
139068f79847c060e51bfdc23955c3eb  serving/m0e_20261109_v14/MD5SUMS_m0e
```

- **PINS:** 50 lines, including the companion's 8 files. **MD5SUMS:** 55 files. Both verified afterwards (`md5sum -c`).
- **Seals v1-v13:** intact; v13's are `ef046c0f`, `93245710`, `f277c24f`.
- **For `check_pins.sh`:** use these three values.

## 6. Remaining unverified

- **No real-weight or GPU run of these bytes.**
  - The 32-row calls on the one build, the decode rows on the real kernel, and the companion's 141 GPU cases have never
    run.
  - SASS identity is the builder's evidence (local nvcc 13.0.88).
- **Stage 1 on 8c74d628 is T3's to record** (this packet's stage 1 commands passed).
- **Sol's narrow re-check of v14 is pending**, and so are the two operator-prep steps, the ops dir, the box state and the
  price at start.
- **Whether the judge image has pytest is unknown.** If it does not, the companion records "not run" as a finding (no
  install).
  - Its CPU count of 72 and GPU count of 141 are GPU_RUN.md's, CLAIMED from the builder's stand-in run.
  - Its JUnit layout is pytest's; the parser was tested on synthetic files only.
- **The companion's timeouts, container behaviour and 5-7 min runtime are CLAIMED.** Signals and timeouts were tested with
  a stub docker, which does not reproduce real docker exec semantics.
- **Decode rows:**
  - that they split units into three or more shares is CLAIMED, not simulated;
  - per-expert fractions above 1 at T = 1 or T = 8 are expected (1- and 8-row blocks) and would be reported as findings.
  - Residual coupling (PREREG 10.1): a real decode-width kernel fault could surface in the next item's verdict-relevant
    launch.
- **The tree copy in `/tmp`** is left behind only if the launcher dies between stage 3 and the companion. /tmp is cleared
  at boot (CLAIMED).
- **Opus's N5 (fixture J10's stale comment)** sits in the builder's test copy, not this packet: not changed.

