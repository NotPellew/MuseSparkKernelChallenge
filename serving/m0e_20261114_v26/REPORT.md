# M0e v26 box job: the single H200 start for v2e (stages 2b and 3 with DECISION section 4 as stage 3's extension) (NOT RUN)

## 0. Result

- **Sealed at 15:26:17 UTC (2026-11-14):** PREREG `fa6d7eb6475701c9878786ac734dce20`, PINS `917dba174bbb625e041f0e62c869800d` (53 lines), MD5SUMS `e4dbc3c351c3ebcad58464408ce3bc3d`
  (80 files). v25's seals still verify (251a51ec / b7c3c603 / 4fddb513), and v1-v24's.
- **The patch:** v2e `eaeb74070b41fcbaa84061d684799290` (180,364 B, 17 files: 5 modified base files, 12 new), from `serving/m0e_v2e_20261114/`
  (its MD5SUMS 4d08370809d31845f2a6f1e8c303171c). The seal read its STAGE 1 PASS (`STAGES.log`, `STAGE 1 PASS md5=eaeb7407… 2026-11-14T13:18Z`, written by T3).
- **Runner** `tools/run_tests_v26.sh`: **exit 0, `V26_SUITES PASS (64 of 64)`**. It ran from a private mirror of the repo
  paths (final3, 14:41:46-15:24:27 UTC), with TMPDIR under `/var/tmp`. Before the seal, the mirror's 81 packet files were
  byte-identical to the real packet's. After the seal, every file the runner read verifies against MD5SUMS_m0e. The
  only differences are `PINS_m0e.md5` (written by the seal) and `tools/seal_v26.py`, changed after the runner (two
  seal-only fixes, section 2b); the runner does not read either. The run logs, the runner's stdout, the seal logs and
  the mirror script are in `tests/out/run_final/`; final1's failing log is in `first_attempt_final1/`.
- **Seal negative control** (`tests/out/seal_negative_control/`): **23/23**. The clean mirror reproduces the three
  md5s, a 0600 file is made a+r with the same md5s, and all 17 mutants are refused, the 4 on re-pinned or unchanged files
  also with the recorded diff regenerated. M17 is a provisional re-pin (`REPIN_NFIX` set). The first attempt, 22/23, is
  kept in `seal_nc_v26_attempt1_22of23.log` (section 2b).
- **GO: none.** The H200 start needs Yannic's separate GO, which T3 asks for after Sol's QA of this sealed job (impact
  rule; after 2 FIX FIRST rounds Fable 5.2 decides). The two byte reviews of v2e (Sol, Opus) ran in parallel with this
  seal; if either forces a byte change, v26 is re-pinned as a new version.
- **GPU-min:** expected about 22-28 (CLAIMED: v25's 14.67 MEASURED plus the extension); worst case 59.0; **cap 60** (PREREG
  section 0). A missing judge image means exit 2 before any GPU work: a lost start, not a verdict.

## 1. What changed against v25 (`tools/v25_to_v26.diff`, 1,201 lines)

- **The extension (DECISION_fable.md section 4, all of it).**
  - It runs inside stage 3: after Part B, as `ext_part "$wrc" || true` in `box/run_m0e.sh` (new section 4x), and before
    the memory part. Every step is clipped to EXT_END = STAGE_END - 180 s.
  - Steps: the stock tree (the patch reversed and checked), the extension's own fetch (35 ranges, 5.46 GB), the probe
    stages `stock`, `num`, three Latin-square timing blocks each inside a P4 clock log, and a report-only `nsys` pass.
  - New files: `box/v2e_probe.py`, the stages, and `box/v2e_score.py`, which applies 4.3-4.6 to the raw records and
    writes `50_v2e/v2e_report.json` and `V2E.md`. The fetch plan and items come from `tools/make_plan_ext.py`.
  - **Stage 3 = Part B's verdict, or the extension's when Part B passes** (`box/verdicts.py`). SPEED (GO / STOP /
    BETWEEN / INVALID / INCOMPLETE) is reported in VERDICTS.md and never changes the exit code.
- **Rules as built:** see PREREG section 0.X. These differ from DECISION's text, each on T3's decision
  (`DECISIONS.log.t3`):
  - items are L59's six sampled ranks, L6.r3 and L38.r1, since v16's held-out items have no layer 59;
  - **B2** uses d <= 2^-10 against the eager forward, not bit identity, because stock Marlin is not bit-repeatable
    (MEASURED, local);
  - **M1** = 1.10 x the v2e builder's analytic bound, rounded down, capped at 600 MB (replacing 450 MB): U 405,996,032 ->
    **446,595,635 B**, all-local 305,346,304 -> **335,880,934 B**. The window excludes the caller's `out`;
  - S3 is checked in both directions;
  - K2 needs at least two plan passes.
- **Budget:** S3_WINDOW 960 -> 1,500 s and LAUNCH_WINDOW 1,890 -> 1,350 s, so BOX_HARD_END stays v24's 2,940 s. Every
  deadline and bound is unchanged (59.0 GPU-min). IMG_PULL 600 -> 120 s, and C3b proves the worst case of section 2a
  still leaves stage 3's window whole.
- **Re-pinned** (`tools/repin_v26.py`): the patch, the tree md5s, both scorers' patch md5 and stage 2b's five
  BASE_MODIFIED files, the stage-1 fixtures and the device-code proof from the v2e packet, the runner and PREREG
  section 0.
- **Hand changes (10):** the launcher, the stop plan and its test, verdicts.py, mem_report.py (`expected_tree` over 17
  paths), make_tree.sh (file set from a tree md5 list), dryrun_flow.py, test_mem_section.py (section 2b),
  SESSION_DIFF.md (title and section 26 only) and SYNC_FILES.txt.
- **Unchanged v25 bytes:** stage 2b's rules, Part B's probe and scorer rules, the session, and the memory part.

## 2. Evidence (MEASURED unless marked)

- **Local dry run** (`tests/v2e_dryrun_local.py`, dry7 on 2026-11-14, the frozen patch eaeb7407). It ran in the judge
  image on this PC's RTX 5070 Ti (sm_120), with the real v2e tree, synthetic slices and a stand-in WGS kernel
  (FakeExt), so it tests the plumbing only.
  - All six probe stages exited 0: stock 147 s, num 130 s, three timing blocks of 34 s each, nsys 18.5 s.
  - Re-scored with the sealed scorer (real M1 bounds): 0 INVALID, 0 INCOMPLETE. All 28 FAILs are expected from the
    stand-in: 24 N3 (the fake kernel against real Marlin) and 4 M1 (below). SPEED is INVALID because this PC's clocks
    are not locked (P4) and the A/A at 8,192 U came out at 1.031.
  - B1 at 8,192: 0 bit mismatches over 200 replays, eager A/A d = 0.
  - B2 at 8,192 (forced stock): the largest replay d is 4.62e-5, against the 2^-10 = 9.8e-4 bound; the eager A/A d is
    3.1e-5 to 4.7e-5. Stock Marlin is not bit-repeatable, which is why B2 is a distance rule. The per-token maximum
    (report only) is at most 1.4e-3.
  - K2: 8 plan passes on all-local routing (the split works). K1: 0 mismatches. N5's statistic is 0, and every planted
    defect applied.
- **M1's window matches the builder's** (arithmetic on the dry run's readings). L59.r0 at 16,384 tokens, set U:
  - The probe read a growth of 562,884,608 B.
  - The builder's analytic peak for this realisation (one pass, 17,472 rows; REPORT section 4b's formula) is
    402,653,184 + 72 x 17,472 + 524,288 + 1,048,576 = 405,483,032 B.
  - The excess, 157,401,576 B, is the stand-in kernel's own temporaries at 384 launch rows: `y`, `yn` and the gather
    (3 x 50,331,648 B), `acc` (6,291,456 B), and about 115 KB of index tensors, about 157.4 MB in all.
  - So the probe's window (`out` allocated, a warm-up call, empty cache, peak reset, one call) is the builder's window.
    The real kernel allocates nothing, so the H200 should read about 405.5 MB against the bound of 446,595,635 B
    (CLAIMED until the H200 run).
- **What is NOT tested before the box:**
  - the real WGS kernel on sm_90a (it runs only on the H200);
  - real H200 timing and clocks, and so the speed verdict;
  - M1 with the real kernel;
  - the extension's fetch against the bucket (only the plan is tested).

## 2b. Found while finishing (each fixed before the seal)

- **The v2e packet's own MD5SUMS was missing from `manifest/proof_dependencies.md5`.** The re-pin kept only files that
  MD5SUMS lists, and MD5SUMS does not list itself. PREREG section 0 says its full md5 is pinned there; it now is
  (`4d08370809d31845f2a6f1e8c303171c`). The fix is in `tools/repin_v26.py` `proof_deps`.
- **v25's `tests/test_mem_section.py` failed on the first full runner** (final1, 14:29 UTC; 63 of 64): it cuts
  s3_run's `S3_RAN=1` and the next line, expecting `mem_part || true`, but v26 puts the extension's call between them, so
  the cut ran `ext_part "$wrc"` with `wrc` unbound. The launcher is right; the test was not adapted. Now `call_site()`
  leaves out exactly the extension's call (which `tests/test_ext_section.py` runs), and S0 checks the order `S3_RAN=1` ->
  `ext_part "$wrc" || true` -> `mem_part || true`. It is declared a hand-changed file in the seal. 15/15 alone, then the
  full runner again. final2 was cut off by a T3 server restart a third of the way in, every suite it reached passing;
  final3 is the run of record.
- **The seal's PREREG term `**Stage 3 PASS needs both**` failed to match**, because the PREREG wraps it across a line
  (the first seal refused). The seal now matches the term as wrapped, as it does for its other wrapped terms. The
  PREREG is unchanged.
- **Negative control M2 (M1 unset) was refused with the re-pin's message**, not the seal's own `REFUSED:` line,
  because the seal calls the re-pin before its own M1 check (attempt 1: 22/23). The seal now reports any re-pin
  refusal as `REFUSED: tools/repin_v26.py refuses: ...`. Then it resealed (PREREG and PINS unchanged, MD5SUMS
  93fefff4 -> e4dbc3c3) and the control passed 23/23. The control itself is unchanged.

## 2c. Decisions I made (reversible; T3's values and the fixes are also in `DECISIONS.log.t3`)

- **M1 rounding:** `m1_bound` rounds 1.10 x the bound down to the byte, so the sealed values are exactly T3's
  (446,595,635 and 335,880,934 B; rounding up gave 1 B more). `M1_ANALYTIC` holds the builder's analytic **bounds**
  (405,996,032 and 305,346,304: any realisation of the routing set), not the seed-specific peaks, as T3's message says.
  Fixture M1t pins both values; M1g and M1a test growth exactly at each bound (PASS), and M1b one byte above (FAIL).
- **The `regroup:<stat>` token:** no scorer of this job pins a fast layer's line, so no allowance was added. Stage 2b
  pins only the stock refusal line and the ledger line, both unchanged, and the tiny model has no fast layer. Recorded in
  PREREG section 0.
- **Stage 2b's `[fast-moe]` rule stays v25's:** v2e's summary line cannot appear on the tiny model, so it would fail
  stage 2b if it ever did (T3 accepted this at ~13:20 UTC).
- **The runner's TMPDIR** has to be on `/var/tmp`'s filesystem for `ff_b2_symlink_on_v18`. The mirror script leaves it
  in place and does not delete it itself (`/var/tmp/m0e_v26_runner_tmp_*`); I remove it afterwards with a separate,
  literal-path command.

## 2d. Risks for the H200 run (CLAIMED)

- **The speed A/A gate:** locally, median L / median L2 at 8,192 U was 1.031, outside the +-2% band, so a run on the
  H200 could read SPEED INVALID. CLAIMED cause: this PC's clocks vary (2,662-2,820 MHz SM in the same blocks). If the
  H200's P4 log is flat, the two loads run the same code at the same clocks. SPEED never changes the exit code; an
  INVALID speed result goes to Yannic.
- **M1 on the real kernel:** CLAIMED about 405.5 MB against 446.6 MB (section 2). An allocation in the real WGS launch
  path that the stand-in does not have would show up only on the H200.

## 3. Suites (MEASURED, `tests/out/run_final/`)

| suite / control | pass line |
|---|---|
| fixtures_v2e_score (new) | `M0E_V2E_SCORE_FIXTURES 115/115 OK` (every 4.3-4.6 rule at both sides of its bound; M1t pins T3's values) |
| mutation_v2e_score (new) | 5,934 mutants, 0 false PASS, 0 false GO, 0 crashes |
| test_ext_section (new) | `M0E_EXT_SECTION_TESTS 13/13 OK` (the launcher's extension section under stubs) |
| v2e_dryrun_local (new) | `V2E_DRYRUN_LOCAL OK`: stages 6/6 exit 0, 0 unexpected INVALID / INCOMPLETE (plumbing only: stand-in kernel) |
| ext_plan_regenerates (new) | fetch_plan_ext.json and items_ext.json match the generator |
| ff_v25_scorer_refuses_v2e, ff_v25_stage2b_scorer_refuses_v2e (new) | v25's scorers on v26's fixtures: 127/129 and 106/118 (refused, as required) |
| ff_v25_tree_md5_refuses_v2e_tree, ff_v26_tree_md5_refuses_v2d_tree (new) | 6 md5s differ; 8 differ and 1 file is missing (refused, as required) |
| v2_stage1 | `STAGE1_SUITES PASS (23 of 23)` (the v2e packet's own stage 1, from its own private copy) |
| fixtures_cpu (v2e's) / prove_device_code | `M0E_FIXTURES 117/117 OK` / IDENTICAL |
| fixtures_scorer / fixtures_stage2b | `129/129` / `118/118` |
| dryrun_flow / test_stop_plan / test_mem_section | `38/38` / `29/29` / `15/15` |
| fixtures_mem_report / mutation_mem_report / mem_dryrun_local | `91/91` / 8,649 mutants, 0 false PASS / 3 arms usable |
| all others | v25's suites, unchanged results (`tests/out/run_final/SUMMARY.txt`, 64 rows) |
