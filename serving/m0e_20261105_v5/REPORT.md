# M0e v5: fixes for Kimi's FIX FIRST review of v4 (written 2026-11-08, `date -u` 10:28 UTC; NOT RUN on the box; SEALED 10:26 UTC)

**State.**
- **Sealed at 10:26 UTC** (section 6), after every suite passed on the final bytes (section 5).
- **Kimi's three blockers are fixed,** plus the one absent-versus-null sweep. Each fix has a fixture that failed on v4's
  code first (section 2). Nothing is left unfixed.
- **Patch unchanged:** md5 `6afbe2f6bdd6579f4c71f4873abf3877`, 245,128 B, byte-identical to v2's, v3's and v4's. Device
  code is IDENTICAL.
- **No fix touched the patch.** The stage 3 production constants and the finalizer core are AST-identical to v2's
  (`tools/seal_v5.py`).
- **History:** v5 was paused by Yannic on 2026-11-06 ~10:00 UTC with two fixture files written and nothing run. It was
  resumed on 2026-11-08 10:06 UTC.

**Yannic's decisions, 2026-11-08 ~10:12 UTC (AskUserQuestion), as given** (also in PREREG sections 7 and 9):
1. **"GO for ONE H200 start for stages 2b + 3 of patch 6afbe2f6 with the sealed v5 job."**
   - T3 starts it once v5 is sealed, a narrow re-check finds nothing to fix, and stage 1 is recorded.
   - Limits: up to 90 GPU-min for this start, and the eu-north1 spot price under $3/GPU-h (it was $0.79 at 10:05 UTC).
   - This replaces "33.28 left of 45" as the budget line for this start.
2. **"Numerics-only exemption (section 9): GRANTED for this job, exactly as requested there** (renamed A/A, balanced arm
   order, P4 clock gate, per-kernel nsys pass not applied)."
3. **A separate report-only add-on (the offline qualifier)** will be built by another agent in its own new directory. It
   is NOT part of v5. v5's operator, stop plan and fuse are unchanged for it, and nothing here waits for it.

**Are the 90 GPU-min and the price enforced in code? Yes, already; no bound was widened and none added.**
- **The 90 GPU-min:** the stop plan's absolute deadlines and the independent fuse, armed before the start, end every
  command of ours by S+5,080 s = 84.67 GPU-min (`stop_plan.py` `CONFIRM_END`; B4 tests).
- **The price:** `session.py:207-213` refuses unless there is exactly one eu-north1 `gpu-h200-sxm` quote, finite, in USD per
  GPU hour, with 0 <= price < 3. It must be used within 20 s (`:225`).
- **Not bounded by us:** a cloud that never honours a stop (then `STOP_NOT_CONFIRMED`, and the Nebius console).

**Scope:**
- Local and CPU only, in dev-job session `20261108T100758-m0e-v5-resume-9a43dc0453ff`.
- Not used: GPU, VM, Docker, box, `okc`, git writes.
- v1 to v4 were not modified; `seal_v5.py` verifies all four seals. Earlier dev-job scratch was not touched.

## 1. Kimi's findings and what was done

| # | Kimi's finding (`serving/m0e_20261105_v4/REVIEW_harness_kimi.md`) | v5 change | status |
|---|---|---|---|
| 1 | idle guard acquisition can strand the flag before any fallback exists (OWNER write on /dev/full or a directory; no operator release) | `start` is transactional: owner id, then the expiry releaser (verified running via `pgrep`, up to 5 s), then state and flag; any failure rolls back at once (`abort`: refresher and releaser stopped, the flag's prior state restored; the releaser is kept only if the rollback could not remove the state). Owner reads are bounded (`head -c 64`) so `/dev/full` cannot hang them | fixed |
| 2a | an absent `pythonpath` field reads as the recorded None | every process record must carry the key; absent = "no pythonpath field (incomplete record)" | fixed |
| 2b | any bundled `.so` satisfies the scheduler check | the scheduler's own maps must hold a `.so` under `srt/mem_cache/rust_tree_core/` that is in `so_image`, under the arm's root | fixed |
| 3 | an absent mutant value with a valid witness passes as null | the witness branch requires `m in mixed` and the value exactly None | fixed |
| sweep | one absent-versus-null pass over both scorers | also: `items_failed` absent is INCOMPLETE (stage 3); the tree `image` key and `pythonpath_given` are required (stage 2b). `tests/out/SWEEP.md` lists all 198 `.get()` calls: 146 decision calls on 115 lines and 52 message-only. 6 lines changed; every other decision site already failed closed or reads the scorer's own facts | done |

## 2. Fail-first (MEASURED; "v4" = v4's code, its md5 equal to v4's MD5SUMS, in `tests/out/fail_first/S_*_before.log`)

Expected outcomes come from the rule text: PREREG, v2's verdict table, and Kimi's contract for the guard. They do not
come from either scorer.

| fixture | expected (source) | v4 result | v5 result |
|---|---|---|---|
| V9a: mutant value key absent beside its exact witness | INVALID (a rejection is a recorded null, `m0e_probe.py:307`) | **PASS** | INVALID |
| V9b: control, the same witness with an explicit null | PASS | PASS | PASS |
| V10a: Part B stage record without `items_failed` | INCOMPLETE (probe always writes it, `:431`) | **PASS** | INCOMPLETE |
| V10b: Part A stage record without `items_failed` | INCOMPLETE | **PASS** | INCOMPLETE |
| K10: stock_b scheduler `pythonpath` key absent | STAGE 2 FAIL (rule (a), v5) | **STAGE 2 PASS** | STAGE 2 FAIL |
| K11: patched scheduler `pythonpath` key absent | STAGE 2 FAIL | **STAGE 2 PASS** | STAGE 2 FAIL |
| K12: scheduler maps another bundled `.so`, no TreeCore | STAGE 2 FAIL (rule (d)) | **STAGE 2 PASS** | STAGE 2 FAIL |
| K12b: control, another `.so` beside the TreeCore `.so` | STAGE 2 PASS | PASS | PASS |
| K13: a tree file's `image` key absent | STAGE 2 FAIL (rule (g)) | **STAGE 2 PASS** | STAGE 2 FAIL |
| K14: stock arm record without `pythonpath_given` | STAGE 2 FAIL (rule (g)) | **STAGE 2 PASS** | STAGE 2 FAIL |
| K15: control, explicit None `pythonpath` | STAGE 2 PASS | PASS | PASS |
| B3g: OWNER is a directory, no operator release | start fails, no flag, state or releaser | **flag and state left** | holds |
| B3h: OWNER on `/dev/full` (ENOSPC) | as B3g | **flag and state left** | holds |
| B3i: a failed state write | as B3g | holds (v4 wrote the state first) | holds |
| B3j: a failed pid-file write, pre-existing 2-h-old flag | start fails, prior mtime kept, no state or releaser | **start rc 0** | holds |
| B3j2: a failed pid-file write, flag created by the job | start fails, no flag, state or releaser | **start rc 0** | holds |
| B3k: the expiry releaser never starts (`setsid` fails) | start fails, nothing left | **rc 0; flag and state stranded** | holds |

**Suite counts:**
- v4's code: `fixtures_scorer` 76/79, `fixtures_stage2b` 62/67, `test_idle_guard` 34/39 (each exit 1).
- v5: 79/79, 67/67, 39/39.

**Kimi's own scripts** (`tests/out/kimi_adversarial/`). They were copied unchanged except for the packet path line,
diff-checked:

| script | on v4 | on v5 |
|---|---|---|
| `adversarial_scorers.py` (15 cases, controls included) | 4 contract failures (Kimi's 4) | **0** |
| `adversarial_idle.py` (2 cases) | 1 contract failure | **0** |
| `adversarial_idle_devfull.py` | `contract_ok` False (flag and state left) | **True** |

## 3. Rehearsal 3's real receipts rescored on a copy (MEASURED, `tests/out/rescore_rehearsal3/rescore.json`)

- **How:** v4's and v5's stage 2b scorers each ran the three arm gates and `final` on their own copy, in dev-job scratch.
- **The original receipts were only read:** all 75 files are md5-identical before and after.
- **No new finding** in any arm or the final score, and **no package finding**:
  - v5's findings equal v4's on the same copy;
  - without the 6 known copy-path `--save-ids` findings, v5's equal the original records exactly (6 final findings);
  - the label is unchanged: "STAGE 2 FAIL (output match: not informative; not agreement evidence)".
- **Every required key is present in the real records** (read-only check first): `pythonpath` on all 4 processes per
  arm, `image` on all 14 tree entries, `pythonpath_given` in every arm, and one TreeCore `.so` per scheduler.

## 4. Other changes

- **Path rename** `m0e_20261105_v4` -> `_v5`, in the same 19 files as v4's rename. The job labels in `run_m0e.sh`,
  `idle_guard.sh`, `flow.sh` and `verdicts.py` follow. `test_stop_plan.py`'s launcher-path check now also refuses
  `m0e_20261105_v4` (stricter).
- **`session.py`** differs from v4's only in its two path lines. `stop_plan.py` and `remote_preflight.sh` are v4's bytes.
  `SESSION_DIFF.md` gained a short v5 section.
- **`tools/seal_v5.py`** replaces `seal_v4.py` and adds v4's seal to the checked packets.
  - I removed `tools/seal_v4.py` from v5 before `seal_v5.py` existed (a chained command). I rebuilt `seal_v5.py` from
    v4's sealed copy; nothing was lost, and v4 is untouched.
- **`run_m0e.sh`'s exemption comment** now says granted.
- **PREREG:** the v5 changes, Yannic's decisions (header, sections 7 and 9), the 90 GPU-min column, and the v5 rescore.

## 5. Tests on the final bytes (MEASURED, 2026-11-08 10:19:59-10:26:33 UTC; `tests/out/RUN_STATUS.md`)

| suite | result | exit |
|---|---|---|
| stage 1 (selftest, `check_patch`, `make_tree`) | PASS; CLEAN, 245,128 / 409,600 B; applies | 0, 0, 0 |
| `fixtures_cpu.py` | 89/89 | 0 |
| `prove_device_code.py` | IDENTICAL | 0 |
| `dryrun_probe_cpu.py` | OK, 10/10 defects | 0 |
| `test_finalizer.py` | 21/21 | 0 |
| `fixtures_scorer.py` | 79/79 | 0 |
| `fixtures_stage2b.py` | 67/67 | 0 |
| `test_stage2b_arm.py` | 14/14 | 0 |
| `dryrun_flow.py` | 28/28 | 0 |
| `test_stop_plan.py` | 27/27 | 0 |
| `test_idle_guard.py` | 39/39 | 0 |
| `test_operator_paths.py` | 22/22 | 0 |
| `bash -n` (8), `ast.parse` (28) | clean | 0 |
| ruff 0.15.1 `check --select=F401,F821,F823,UP037` | all passed | 0 |

`ruff format --check` would reformat 25 of 28 files, as in v4. The packet's own Python was never ruff-formatted.

## 6. Seals (MEASURED, `tools/seal_v5.py`, 10:26 UTC; both verify with `md5sum -c`)

- PREREG `2523f47fb038840b88afc6ec0b94910c`
- PINS `f40488886bd4234300964d12718b6739` (39 lines)
- MD5SUMS `3ed19b0c6a14586763b1bae647e0851c` (50 files)
- v1, v2, v3 and v4 match their own seals.

## 7. Budget

- **No deadline, cap or duration changed in v5,** so the rows are v4's (PREREG section 7).
- **The new column is Yannic's 90 GPU-min for this start:**
  - expected 21.60-24.27, below by 68.40-65.73;
  - every arm cold 31.70-34.37, below by 58.30-55.63;
  - bounded rows 78.25-84.67, below by 11.75-5.33.
- The arithmetic is MEASURED; every future duration is CLAIMED.

## 8. Remaining unverified

- **The H200 run itself:**
  - the SM90 `_check_ep` refusal and summary lines from the scheduler;
  - every H200 duration and the cache carry-over;
  - the real stage 3 chain under this driver.
- **The live VM:**
  - which idle-check version is live (the session reads it first and stops on neither);
  - real SSH timing and the cloud's stop latency;
  - that a guest shutdown delivers SIGTERM to the releaser before `/home` unmounts;
  - that `pgrep` behaves on the box as here (procps; `rp_lib.sh` already uses `pgrep`).
- **The claim that a refused acquisition needs no fetch grace,** because it falls inside the boot grace (CLAIMED from the
  scripts' 15 and 60 min).
- **Whether the box's image matches the probed image id.**
- **T3's narrow re-check and the stage 1 record** that the GO requires before the start.
