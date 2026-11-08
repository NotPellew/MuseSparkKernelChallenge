# M0e v6: fixes for Kimi's narrow re-check of v5 (written 2026-11-08, `date -u` 11:31 UTC; NOT RUN on the box; SEALED 11:30 UTC)

**State.**
- **Sealed at 11:30 UTC** (section 6), after every suite passed on the final bytes (section 5).
- **Kimi's three findings are fixed,** plus one truthiness sweep across both scorers and the post-watch wording. Every
  fix has a fixture that failed on v5's code first (section 2). Nothing is left unfixed.
- **Patch unchanged:** md5 `6afbe2f6bdd6579f4c71f4873abf3877`, 245,128 B, byte-identical to v2-v5's. Device code is
  IDENTICAL.
- **No fix touched the patch.** The stage 3 production constants and the finalizer core are AST-identical to v2's
  (`tools/seal_v6.py`).

**Yannic's decisions, 2026-11-08 ~10:12 UTC (AskUserQuestion), as given.** They name the **v5** job, and **whether they
carry over to v6 is PENDING Yannic** (T3 is asking him). Recorded in PREREG header, section 7 and section 9.
1. **"GO for ONE H200 start for stages 2b + 3 of patch 6afbe2f6 with the sealed v5 job."**
   - T3 starts it once v5 is sealed, a narrow re-check finds nothing to fix, and stage 1 is recorded.
   - Limits: up to 90 GPU-min for this start, and the eu-north1 spot price under $3/GPU-h (it was $0.79 at 10:05 UTC).
   - This replaces "33.28 left of 45" as the budget line for this start.
   - **For v6: pending Yannic.**
2. **"Numerics-only exemption (section 9): GRANTED for this job, exactly as requested there** (renamed A/A, balanced arm
   order, P4 clock gate, per-kernel nsys pass not applied)." It was given for the v5 job; **carry-over to v6 is pending**
   with the GO.
3. **A separate report-only add-on (the offline qualifier)** is built by another agent in its own directory. It is not
   part of v5 or v6, changes nothing here, and nothing waits for it.

**Scope:**
- Local and CPU only, in dev-job session `20261108T110825-m0e-v6-fffe8875bc09`.
- Not used: GPU, VM, Docker, box, `okc`, git writes.
- v1 to v5 were not modified; `seal_v6.py` verifies all five seals. v5's prepared operator dir
  `h200/results/m0e_ops_20261108T104356Z/` was not touched (no file in it changed after 11:00 UTC, MEASURED). Earlier
  dev-job scratch was not touched.

## 1. Kimi's findings (`serving/m0e_20261105_v5/REVIEW_v5_diff_kimi.md`) and what was done

| # | finding | v6 change | status |
|---|---|---|---|
| 1 | the owner-id write is not verified: OWNER on `/dev/null` accepts the write, `start` returns 0, the releaser never matches, and FLAG and STATE outlive the expiry | the owner id must read back (`owner_id == id`) before the releaser starts. Also, as T3 asked me to consider: FLAG, STATE and OWNER must each be absent or a regular file, never a symlink or special file, checked before any write. Kimi's `/dev/null` case is now refused at that check; B3m2 tests the read-back itself | fixed |
| 2 | a partial rollback kills the last fallback: `release` removed OWNER beside a STATE it could not remove, then `abort` saw no owner and killed the releaser | `release` works in checked steps (the flag, then STATE, then OWNER) and stops at the first failure, so the record and its owner survive. While STATE survives, `abort` keeps (or rewrites) a valid owner and the releaser. The releaser retries a failed release every 60 s (`IDLE_GUARD_RETRY`) until it succeeds or owns nothing; it is stopped only once nothing of the guard is left | fixed |
| 3 | patched `pythonpath_given` of False or "" passes (`given and ...`) | explicit: patched = a str whose realpath is the overlay path; stock = exactly None; anything else is a package finding | fixed |
| note | "all commands end by 84.67" omits the post-watch commands (Kimi: 86.153) | PREREG section 7 now gives the session's last command: at most S+5,170 = 86.17 min by the 30-s timeouts, 86.153 MEASURED (Kimi's audit, reproduced on v6), below 90 by 3.85. These are local PC commands after STOPPED or `STOP_NOT_CONFIRMED`. No deadline changed | done |

**Truthiness sweep** (`tests/out/SWEEP.md` part A: every `x or default`, `not x`, `if x` and `x and ...` on a name,
subscript, attribute or `.get()`; 32 sites in `m0e_score.py`, 48 in `stage2b_score.py`, each with its handling). The
sweep changed every site where a malformed value of another type could be ACCEPTED:
- **stage 2b:**
  - the overlay record's `ok` must be exactly True (the string "false" passed in v5);
  - `so_image` and `so_overlay` must be equal, non-empty dicts (equal lists made v5's scorer crash later);
  - a process's PYTHONPATH must be a str or None (a list made v5 crash);
  - Kimi 3, above.
- **stage 3:**
  - the hook's `natives_freed` must be a list (a dict of the four names passed in v5);
  - `update_refusal` must be a str (a list holding the message passed);
  - the warm-up's `built` must be a list (a 2-character string passed).

All other sites either fail closed on a falsy value and crash (no PASS) on a truthy wrong type, compare exactly after a
default, or test the scorer's own internal values. Part B carries v5's absent-versus-null `.get()` sweep onto v6's line
numbers, with notes for the lines v6 changed.

## 2. Fail-first (MEASURED; "v5" = v5's code, its md5 equal to v5's MD5SUMS, `tests/out/fail_first/S6_*_before.log`)

Expected outcomes come from the rule text: PREREG and T3's brief for the guard; PREREG and the producer's types for the
scorers.

| fixture | expected | v5 | v6 |
|---|---|---|---|
| B3m (Kimi): OWNER on `/dev/null`, no operator release | start fails, nothing left | **rc 0; flag and state left** | holds |
| B3m2: the owner id does not read back from a regular OWNER | start fails, nothing left | **rc 0; flag and state left** | holds |
| B3o: FLAG is a symlink | refused before any write; target untouched | **rc 0; target touched** | holds |
| B3p: OWNER is a symlink | refused; target bytes untouched | **rc 0; id written into the target** | holds |
| B3n: control, prior mtime unreadable after the releaser started | rolled back | holds | holds |
| B3l (Kimi): partial rollback, removal fault cleared after the would-be expiry | owner and releaser kept, then the retry releases everything | **owner gone, no releaser; flag and state stranded** | holds |
| K16 (Kimi): patched `pythonpath_given` False | STAGE 2 FAIL | **STAGE 2 PASS** | FAIL |
| K17 (Kimi): patched `pythonpath_given` "" | STAGE 2 FAIL | **STAGE 2 PASS** | FAIL |
| K18: patched `pythonpath_given` a list | STAGE 2 FAIL | **scorer crash (TypeError)** | FAIL |
| K19: control, stock `pythonpath_given` "" | STAGE 2 FAIL | FAIL | FAIL |
| K20: a patched python process's PYTHONPATH a list | STAGE 2 FAIL | **scorer crash (TypeError)** | FAIL |
| K21: overlay `ok` = "false" | STAGE 2 FAIL | **STAGE 2 PASS** | FAIL |
| K22: `so_image`/`so_overlay` equal lists | STAGE 2 FAIL | **scorer crash (AttributeError)** | FAIL |
| V11a: hook `natives_freed` a dict of the four names | FAIL | **PASS** | FAIL |
| V11b: hook `update_refusal` a list holding the message | FAIL | **PASS** | FAIL |
| V11c: warm-up `built` = "ab" | INCOMPLETE | **PASS** | INCOMPLETE |

**Suite counts:**
- v5's code: `test_idle_guard` 40/45, `fixtures_stage2b` 68/74, `fixtures_scorer` 79/82 (each exit 1).
- v6: 45/45, 74/74, 82/82.
- Fixture housekeeping before any fix:
  - K16-K19 first named the wrong finding text. The verdict expectation was unchanged; I corrected the wording to v5's
    message and reran.
  - B3m2 was added because the symlink rule now stops B3m before the read-back.
  - The stage 2b runner now records a scorer crash as that case failing.

**Kimi's own scripts** (only the packet-path line changed, diff-checked; `tests/out/kimi_scripts/`):

| script | on v5 | on v6 |
|---|---|---|
| `extra_idle_devnull.py` | `contract_ok` False (rc 0, flag and state left) | **True** (rc 1, nothing left) |
| `extra_scorers.py` (False, "") | 2 contract failures | **0** |
| `extra_idle_rollback.py` (a PERMANENT removal fault) | owner gone, 0 releasers | owner kept, releaser alive after the expiry and retrying; `contract_ok` False because a permanent `rm` fault means no code can remove the flag (B3l shows the retry succeeding once the fault clears) |
| `adversarial_scorers.py` (15), `adversarial_idle.py` (2), `adversarial_idle_devfull.py` | 0 failures | 0 failures |
| `post_watch_audit.py` | last command S+5,169.2 = 86.153 min, under 90 | the same |
| `price_gate_audit.py` (12 cases) | all OK | all OK |

## 3. Rehearsal 3's real receipts rescored on a copy (MEASURED, `tests/out/rescore_rehearsal3/rescore.json`)

- v6's findings equal v5's in every arm and the final score.
- Without the 6 copy-path findings, they equal the original records exactly; there is no package finding, and the label
  is unchanged.
- All 75 original receipt files are md5-identical before and after.
- A receipt fix of mine: my first run of this comparison swapped the two arms in the summary (a `sed` slip). The fixed
  script's run is the one recorded here.

## 4. Other changes

- **Path rename** `m0e_20261105_v5` -> `_v6`, in 19 files. The job labels follow. `test_stop_plan.py` now also refuses
  `m0e_20261105_v5` (stricter).
- **`session.py`** differs from v5's only in its two path lines. `stop_plan.py` and `remote_preflight.sh` are v5's (= v4's)
  bytes. `SESSION_DIFF.md` gained section 6.
- **`tools/seal_v6.py`** replaces `seal_v5.py` and adds v5's seal. This time `seal_v5.py` was removed only after
  `seal_v6.py` was written and checked.
- **The launcher's exemption comment** now says granted for v5, pending for v6.

## 5. Tests on the final bytes (MEASURED, 2026-11-08 11:22:38-11:30:13 UTC; `tests/out/RUN_STATUS.md`)

| suite | result | exit |
|---|---|---|
| stage 1 (selftest, `check_patch`, `make_tree`) | PASS; CLEAN, 245,128 / 409,600 B; applies | 0, 0, 0 |
| `fixtures_cpu.py` | 89/89 | 0 |
| `prove_device_code.py` | IDENTICAL | 0 |
| `dryrun_probe_cpu.py` | OK, 10/10 defects | 0 |
| `test_finalizer.py` | 21/21 | 0 |
| `fixtures_scorer.py` | 82/82 | 0 |
| `fixtures_stage2b.py` | 74/74 | 0 |
| `test_stage2b_arm.py` | 14/14 | 0 |
| `dryrun_flow.py` | 28/28 | 0 |
| `test_stop_plan.py` | 27/27 | 0 |
| `test_idle_guard.py` | 45/45 | 0 |
| `test_operator_paths.py` | 22/22 | 0 |
| `bash -n` (8), `ast.parse` (28) | clean | 0 |
| ruff 0.15.1 `check --select=F401,F821,F823,UP037` | all passed | 0 |

`ruff format --check` would reformat 25 of 28 files, as in v4 and v5.

## 6. Seals (MEASURED, `tools/seal_v6.py`, 11:30 UTC; both verify with `md5sum -c`)

- PREREG `612a2c2b5203ea2e42c9440878888f27`
- PINS `d3514ac5234be0bcef6298d8368d71be` (39 lines)
- MD5SUMS `cce5b6cf79188588539cf79154e3db87` (50 files)
- v1, v2, v3, v4 and v5 match their own seals.

## 7. Budget

- **No deadline, cap or duration changed;** the rows are v4's.
- **Against Yannic's 90 (for v5; pending for v6):**
  - expected 21.60-24.27;
  - every arm cold 31.70-34.37;
  - the session stops watching at 84.67;
  - its last local command ends at 86.17 at most (86.153 measured).

  All are below 90.
- The arithmetic and the audits are MEASURED; every future duration is CLAIMED.

## 8. Remaining unverified

- **Yannic's decision whether the GO and the exemption carry over to v6.**
- **The H200 run:**
  - the SM90 `_check_ep` refusal and summary lines from the scheduler;
  - every H200 duration and the cache carry-over;
  - the real stage 3 chain.
- **The live VM:**
  - which idle-check version is live;
  - SSH and cloud stop timing;
  - SIGTERM delivery before `/home` unmounts;
  - `pgrep` on the box;
  - that the box's FLAG, STATE and OWNER are regular files. The new rule refuses otherwise and costs the start. On the
    live VM they have only ever been made by `touch` and `echo` (CLAIMED).
- **The releaser's retry loop** runs until it succeeds or the VM shuts down. Under a permanent fault it retries every
  60 s for the VM's life; that bounds nothing on billing, which is the stop plan's job.
- **The CLAIM that a refused acquisition needs no fetch grace,** because it falls inside the boot grace.
- **Whether the box's image matches the probed image id.**
- **T3's narrow re-check and the stage 1 record for v6.**
