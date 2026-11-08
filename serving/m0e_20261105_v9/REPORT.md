# M0e v9: the fixes for Sol's re-check of v8 (written 2026-11-08, `date -u` 15:10 UTC; NOT RUN on the box; SEALED 15:10:01 UTC)

**State.**
- **Sol's narrow re-check of v8 said FIX FIRST** (`serving/m0e_20261105_v8/REVIEW_v8_sol.md`), with three blocking
  findings. All three are fixed here, each with fixtures that fail on v8's code first (section 4):
  1. decision D's move aside could overwrite or delete another entry if the path was swapped during the sequence;
  2. its put-back of a directory could replace another owner's directory;
  3. stage 2b passed readiness at 601 s because the record's own cap said 602 s.
- **The GO carries over to v9** under Yannic's standing carry-over rule, with decision C's conditions: v9 sealed; Sol's
  narrow re-check finds nothing to fix; stage 1 recorded by T3; spot under $3/GPU-h; 90 GPU-min for ONE start; the
  numerics-only exemption granted. **Decided, not pending.**
- **Everything else is v8's:**
  - patch 6afbe2f6 (245,128 B);
  - deadlines, fuse, price gate, budget;
  - the stage 3 scorer, the schema module, `verdicts.py`, the producers, `flow.sh`, `stop_plan.py`, the operator
    preflight;
  - `session.py` (apart from its paths).

  `tools/seal_v9.py` refuses otherwise. It also checks that `box/stage2b_score.py` differs from v8's only in the new
  sealed limits, `arm_schema` and `arm_problems` (AST), and keeps v8's checks against v7, v6 and v2.
- **Scope:**
  - dev-job session `20261108T143910-m0e-v9-build-c67563b61f0f`, CPU only, `-B` on every Python run;
  - no GPU, VM, `vmctl`, `okc`, network, git writes or sub-agents;
  - v1-v8 not modified (`seal_v9.py` verifies all eight seals).

## 1. Findings 1 and 2: decision D's moves (`box/idle_guard.py` `stale_flag`, `rename_noreplace`, `remove_private_dir`)

**The contract:** no step ever overwrites or replaces an existing entry; nothing is deleted except the guard's own
private name whose inode it verified after the move; anything unexpected is left, reported, and the start refuses.

**As built** (under the guard's directory lock, before v7's refusal; PREREG section 1):
1. `lstat` the flag. Only a regular file with mtime strictly before btime goes on; anything else goes to v7's refusal.
2. **Reserve a private namespace:** `mkdir` a fresh directory `NO_IDLE_SHUTDOWN.m0e9-q-<pid>-<12 random hex>` beside
   the flag (mode 0700). `mkdir` is exclusive: on any existing name it fails and the start refuses. Hold it open
   (`O_DIRECTORY|O_NOFOLLOW`); it must be this user's and empty.
3. **Move:** `renameat2(flagdir, flag, privdir, "stale", RENAME_NOREPLACE)`. It moves exactly the entry at the path,
   never follows it, and fails with EEXIST rather than replace anything at the slot.
4. **Verify** through an `O_PATH|O_NOFOLLOW` fd of the slot: the very inode of step 1, still regular, still older than
   the boot.
5. **On a mismatch:** put it back with `renameat2(..., RENAME_NOREPLACE)`. If anything exists at the flag path by then,
   that fails, and the moved entry stays in the private directory, reported (`LEFT at <name>/stale`). Nothing is
   deleted; the start refuses.
6. **On a match:** unlink the slot `stale` relative to the held directory fd (never the flag path). Then `rmdir` the
   private directory, only while its name still holds the inode the guard created; `rmdir` itself refuses a non-empty
   directory. Otherwise the directory is left and reported.
7. **No replacing fallback.** A kernel or filesystem without `RENAME_NOREPLACE` (ENOSYS, EINVAL) moves nothing, and
   the start refuses (R11).
8. Log as v8, with the private directory, whether it was left, and the move used.

**Which no-replace primitive, and why it is atomic on the box's filesystem:** `renameat2(RENAME_NOREPLACE)`, through
glibc's `renameat2` symbol via ctypes, else the raw system call (316 x86_64, 276 aarch64).
- The kernel looks up both names, checks that the destination is absent and moves the entry in one rename operation,
  holding both parent directories' locks (`lock_rename`) throughout. No process can create the destination between the
  check and the move (CLAIMED, from the kernel's `fs/namei.c` `do_renameat2`).
- It moves an entry of any type (a directory too), so one primitive serves the move and the put-back.
- I did not use `os.link` + `unlink`: it cannot move a directory, and its second step deletes by name, which is
  exactly v8's hole (X4, X5 below).
- Support: ext4 since Linux 3.15; btrfs and tmpfs since 3.17; xfs since 4.0 (CLAIMED, `man 2 rename`).
- MEASURED on this PC (ext4, Linux 7.0): EEXIST onto an existing slot, success onto an absent one; glibc exports the
  symbol.
- The box's `/home` filesystem and kernel are CLAIMED (ext4, current Ubuntu), not inspected. If the flag is
  unsupported there, the start refuses (R11): the safe direction.

**Writer assumption (stated, as Sol's fix direction asks):** nothing else writes INSIDE the guard's fresh private
directory. A name-based unlink cannot be bound to an inode (Linux has no unlink-by-fd), so a same-user process that
replaces the slot between step 4 and step 6 would lose its entry, undetected (R12). `tests/test_idle_guard.py` E8
shows it. It is printed as a residual, not counted as a pass.

**What is not changed:** release's own `lstat` + `unlink` (R6). Sol treats it as the accepted single-writer
assumption of decision A, not a new blocker, and T3's fix direction covers D's moves only.

## 2. Finding 3: stage 2b's limits are sealed (`box/stage2b_score.py`)

- **New constants:** `HEALTH_MAX_S` 600, `HEALTH_MIN_S` 60, `CLIENT_S` 60, `STOP_S` 90, from `box/run_m0e.sh`
  (`S2B_HEALTH=600 S2B_CLIENT=60 S2B_STOP=90`).
  - The launcher clips the health window for a late arm, but runs no arm below 60 s:
    `(( s >= S2B_ARM_MARGIN + 2 * S2B_CLIENT + S2B_PROOF + S2B_STOP + 60 ))`.
  - It passes whole seconds; the driver parses them as floats (`stage2b_arm.py:180`).
  - `tests/fixtures_stage2b.py` H12 checks the constants against the launcher's source.
- **Schema:**
  - `caps.health_s` must be a whole number in [60, 600], so a clipped window is still genuine;
  - `caps.client_s` must be exactly 60, and `caps.stop_s` exactly 90.
  - A violation is a finding: STAGE 2 FAIL.
- **Decision:** healthy within the recorded window AND within the sealed 600 s.
- **Sol's full-scorer cases, through the full scorer (MEASURED):**
  - 601/602 FAIL (it was PASS on v8);
  - 601/600 FAIL;
  - 87/600 PASS;
  - 59/60 PASS;
  - 61/60 FAIL.
- **PREREG section 9's overbroad sentence is corrected** ("health seconds ... never a verdict input"; Sol's note):
  readiness within the window is a pass/fail cap; no verdict compares durations.

## 3. The limit sweep of both scorers (every limit, threshold, cap or expected value a verdict compares with)

Each site is either sealed (a constant in the scorer, the sealed plan or a manifest) or recomputed by a sealed rule.
A record value is accepted only where the rule itself defines it as a same-run reference.

**Stage 2b (`box/stage2b_score.py`), read from a record and fixed in v9 (finding 3):**

| site | v8 | v9 | fixtures |
|---|---|---|---|
| `caps.health_s`, the readiness limit | any positive float; readiness compared only with it | whole number in [60, 600]; readiness also <= sealed 600 | H1-H8, H11 (stock_a), H12 (source) |
| `caps.client_s` | any positive float (no verdict read it) | exactly the sealed 60 | H9 |
| `caps.stop_s` | any positive float (no verdict read it) | exactly the sealed 90 | H10 |

**Stage 2b, already sealed** (one fixture added for each site that had none):
- port 30000 (`PORT`; L1);
- vocabulary [0, 8192), 220 tokens, 3 turns (`VOCAB` / `TOKENS` / `TURNS`; L2 and v7's token cases);
- GPU memory <= 1,024 MiB before a start (`GPU_FREE_MIB`; L3);
- host MemAvailable (`MEM_AVAILABLE_MIB` 180,000);
- the patch md5 (`PATCH_MD5`; L4);
- the five tiny_muse tool md5s (`TOOLS`) and the tiny model's file set (`TINY_FILES`);
- the three modified base files' a55ab7d5 md5s (`BASE_MODIFIED`), the tree manifest and the required log lines.

**Stage 2b, same-run references by the rule's design (not changed):**
- `so_image` (the image's bundled `.so` inventory) and the image package path: the rule compares the overlay and the
  mapped files with *the image present* (STAGES.md, v4 (f)). No sealed inventory exists to compare with.
- Both are cross-checked: the launcher's `image_pkg.txt` against the overlay record, the image root against the
  package, `so_overlay` equal to `so_image`, and every mapped `.so` listed with its own md5.
- The image's three modified files must carry a55ab7d5's sealed md5s.
- Flagged for the reviewer as a judgement call; not a limit.

**Stage 2b, not decision inputs:**
- `never_healthy_within_s` (schema only; a never-healthy arm fails on its null `health_s`);
- client and stop seconds.

**Stage 3 (`box/m0e_score.py`): no limit is read from a record.**
- Sealed:
  - `MAIN_BOUNDS`, `MIXED_BOUND` 2^-4, `R`, the dose window (0.8-1.25 x 0.465), `REQUIRED`, `HOOK_WIDTHS`,
    `NATIVES`, `BUFFERS`, `SEQUENCE`, the CUDA identity and the patch md5;
  - the items against `manifest/items.json` (`items_planned` must equal the sealed plan);
  - the fetch state against `manifest/fetch_plan.json`;
  - the cleanup names.
- **Recomputed:**
  - Part A's small bounds come from the item records by the sealed rule (`sqrt(N x D)`). Part B is judged against that
    recomputation.
  - The frozen `small_bounds.json` must equal it and match its own sha256.
  - The stage record's `small_bounds` and `bounds_sha256` must equal it.
- **Display only:** the record's `mixed.bound` is never compared with. v9 adds L5-L7 to prove it: a record bound of
  1.0 or 0.01 does not move a verdict.
- The stage caps (warm 420 s, Part A 240 s, Part B 420 s) are the launcher's kill limits. No verdict reads a recorded
  cap.

## 4. Fail-first (MEASURED; expected outcomes from the contract and the rule text, never from a return value)

**Sol's own reproductions** (`tests/out/fail_first/sol_v8_rerun/`; his `review_attacks.py` and `extra_attacks.py`,
byte-identical to his, rerun on a v8 copy):

| Sol's case | on v8 |
|---|---|
| 1 `quarantine_created_after_existence_check` | returns None (start goes on); victim link count **0** |
| 1 `quarantine_swapped_after_checked_lstat` | returns None; victim link count **0**; the log names the stale inode |
| 2 `putback_overwrites_new_empty_directory` | "nothing deleted; put back"; the victim directory replaced (link count **0**) |
| 3 `health_plan_mismatch` (601 s, recorded cap 602 s) | **STAGE 2 PASS**, exit 0 (control 601/600: FAIL) |
| R6 release control, R8 live owner | damage reproduced; both are accepted residuals (R6, R8), not v9 fixes |

His scripts call v8's internals (`stale_flag(res)`, `put_back`), so they do not run on v9 as written. Their v9
equivalents are named fixtures, below.

**v9's fixtures on v8's code** (`tests/out/fail_first/F9_*_on_v8.log`):

| case | step | expected (contract / rule) | v8 | v9 |
|---|---|---|---|---|
| X0 control: stale flag, no competing writer | all | deleted and logged; no private name left | holds | holds |
| X1 (Sol 1a) another owner's file at the private destination name before the guard takes it | move | never overwritten; start refuses | **fails** (overwritten, link count 0; start went on) | holds (exclusive `mkdir` EEXIST) |
| X2 another owner's file at the flag path before the move | move, put-back | ends at the flag path, same inode; refuses | holds | holds |
| X3 (Sol 2) a directory swapped in, then a third owner's empty directory at the flag path before the put-back | put-back | the third directory stays; the moved one is kept and reported; refuses | **fails** (third directory replaced, link count 0) | holds (`LEFT at .../stale`) |
| X4 (Sol 2's note) the private name swapped for another owner's entry before the put-back's cleanup | put-back cleanup | not deleted | **fails** (link count 0) | holds (name holds another inode: left) |
| X5 (Sol 1b) the private name swapped for another owner's entry before the delete | delete | not deleted; the stale inode is the one deleted | **fails** (victim deleted; stale file kept) | holds (unlink through the held directory fd) |
| X6 another owner's file inside the private directory before its removal | `rmdir` | intact; directory reported left | N/A (no private directory) | holds |
| X7 the flag vanishes before the move | move | nothing created at the path; refuses | holds | holds |
| E1 the slot inside the private directory occupied before the move | move | both untouched; refuses | N/A (v9 hooks) | holds |
| E2 / E4 / E5 / E6 a file, a directory or nothing swapped in, or the same inode touched | move, put-back | put back or refused; nothing deleted | N/A | holds |
| E3 (Sol 2, as a process) a third owner's directory at the put-back | put-back | the newcomer kept; moved entry LEFT | N/A | holds |
| E7 `renameat2` unavailable | move | refuses "without replacing"; flag untouched | N/A | holds |
| E9 killed at `stale_qdir` / `stale_moved` / `stale_verified` / `stale_unlinked` | all | litter only; the next start proceeds | N/A | holds (4/4) |
| E10 the deletion log | log | private directory, move, rule recorded | N/A | holds |
| S1a a file at the private directory name before `mkdir` (as a process) | move | EEXIST, refuses, victim intact | N/A | holds |
| E8 a writer INSIDE the private directory between the check and the unlink | delete | R12: outside the writer assumption | N/A | the entry is deleted: printed as RESIDUAL, not counted |
| H1 (Sol 3) healthy at 601 s, recorded cap 602 s | stage 2b | STAGE 2 FAIL (`caps.health_s`) | **PASS** | FAIL |
| H2 601/600, H5 61/60 (controls) | stage 2b | FAIL | FAIL | FAIL |
| H3 87/600, H4 59/60 (controls) | stage 2b | PASS | PASS | PASS |
| H6 cap 59, H7 cap 599.5, H8 cap 700 | stage 2b | FAIL | **PASS** | FAIL |
| H9 client cap 61, H10 stop cap 91 | stage 2b | FAIL | **PASS** | FAIL |
| H11 a stock arm at 601/602 | stage 2b | FAIL | **PASS** | FAIL |
| H12 the scorer's constants = the launcher's source | stage 2b | equal | **fails** (no constants) | holds |
| L1 port 30001, L2 token 8192, L3 GPU 1,025 MiB, L4 another patch md5 | stage 2b sweep | FAIL | FAIL | FAIL |
| L5 / L6 a record mixed bound of 1.0 / 0.01 that would flip the verdict | stage 3 sweep | FAIL | FAIL | FAIL |
| L7 a record mixed bound of 0.01, all values within the sealed bound | stage 3 sweep | PASS | PASS | PASS |

Totals:
- `test_d_interleave` on v8: **3/7, exit 1** (X1, X3, X4, X5 fail; X6 N/A); on v9 8/8.
- `fixtures_stage2b` on v8: **104/112, exit 1** (H1, H6-H12 fail); on v9 112/112.
- `test_idle_guard` on v8: 74/74 with E1-E10 and S1a N/A; on v9 92/92.
- `fixtures_scorer` on v8: 111/111. L5-L7 already held on v8, because stage 3 never read a limit from a record; they
  are added as proof for the sweep.

No expected result was changed: every v8 case keeps its expectation.

## 5. v8 -> v9 changed files

| file | change |
|---|---|
| `box/idle_guard.py` | decision D's moves rebuilt: `rename_noreplace`, `remove_private_dir`, `stale_flag(res, pfd)` (private directory, no-replace move and put-back, verified unlink); `start` passes the locked directory fd; the pause hook takes several steps; one test hook (`IDLE_GUARD_TEST_NO_RENAMEAT2`); docstrings (166 changed lines, path-normalized) |
| `box/stage2b_score.py` | sealed limits, `arm_schema` caps, `arm_problems` readiness (15 lines) |
| `tests/test_idle_guard.py` | E1-E10 and S1a (`c13_no_replace`); D7 and D8 for v9's steps; the S5 source check for v9; `M0E_GUARD_IMPL=v8`; the litter matcher |
| `tests/test_d_interleave.py` (new) | X0-X7, in process; the same cases on v8's guard |
| `tests/fixtures_stage2b.py` | H1-H12, L1-L4 |
| `tests/fixtures_scorer.py` | L5-L7 |
| `tests/test_stop_plan.py` | the path, and it also refuses the v8 path |
| `box/run_m0e.sh` | comments only (header label, the exemption line, the guard's description) and the path |
| `box/detached.sh`, `box/operator/session.py`, `box/operator/check_pins.template.sh`, `box/operator/SYNC_FILES.txt`, `tests/dryrun_flow.py`, `tests/dryrun_probe_cpu.py`, `tests/fixtures_cpu.py`, `tests/make_tree.sh`, `tests/mutation_scorers.py`, `tests/prove_device_code.py`, `tests/schema_vs_dryrun.py`, `tests/test_finalizer.py`, `tests/test_operator_paths.py`, `tests/test_stage2b_arm.py`, `tools/line_counts.py`, `tools/make_plan.py` | the packet path v8 -> v9 only (MEASURED: path-normalized byte-identical) |
| `tools/seal_v9.py` (replaces `seal_v8.py`) | adds v8's seal, byte-identity against v8, the AST scope check of `stage2b_score.py`; keeps v8's checks against v7, v6 and v2 |
| `PREREG_m0e.md`, `box/operator/SESSION_DIFF.md`, `REPORT.md` | the three fixes, renameat2's atomicity, the residual table, the sealed limits, section 9's corrected sentence, the GO carry-over |
| `PINS_m0e.md5`, `MD5SUMS_m0e` | the new seal |

**Unchanged** (`seal_v9.py`):
- `box/m0e_score.py`, `box/strict_schema.py`, `box/verdicts.py`;
- the producers, the probe, `box/flow.sh`;
- `stop_plan.py`, `remote_preflight.sh`, `host_memory.sh`, `paths.template.json`;
- the finalizer, the manifests, the offline qualifier, the docs;
- `patch.diff`.

## 6. The residual table (PREREG section 1; R1-R8 as v8)

| case | left on the box | fallback |
|---|---|---|
| R1 `start` killed between its create and its record | a flag without a record | release refuses; stop sequence, fuse, `STOP_NOT_CONFIRMED`; deleted by D at the next boot |
| R2 the release fails or is skipped | the flag | stop sequence, fuse, `STOP_NOT_CONFIRMED`; deleted by D at the next start |
| R3 the PC session dies | the flag | the fuse; deleted by D at the next start |
| R4 launcher SIGKILL, box crash, power loss | the flag | the session's release, else R2 / R3 |
| R5 the release's unlink fails | the flag | as R2 |
| R6 (unchanged) another program swaps the path between release's `lstat` and `unlink` | their file is deleted | none; nothing else writes the path (decision A's single-writer assumption; Sol: accepted, not a blocker) |
| R7 a flag from an earlier session | a regular file older than this boot: deleted inode-bound and logged, then the start proceeds; anything else: untouched | the rest refuses (launcher exit 2); the start is wasted (CLAIMED 3-4 GPU-min) |
| R8 a flag of THIS boot whose mtime reads earlier than btime | deleted as stale | none in code; nothing of ours writes the flag before the guard or sets an old mtime. Sol reproduced it (`R8_live_owner_old_wall_mtime`) as inherent to decision D |
| **R9 (changed)** `start` killed after creating its private directory and before removing it | `NO_IDLE_SHUTDOWN.m0e9-q-*`, empty or holding the stale file as `stale`; no idle check reads it | litter only; the next start proceeds (E9 at four steps) |
| **R10 (changed)** the flag path swapped between D's check and its move | the swapped entry is put back with `RENAME_NOREPLACE`; if anything appeared at the path, that stays and the swapped entry stays in the private directory, reported | the start refuses; nothing deleted or replaced (X2, X3; E2-E6) |
| **R11 (new)** no `RENAME_NOREPLACE` on the box's kernel or filesystem | the stale flag, untouched | the start refuses (as R7's rest); no replacing fallback (E7) |
| **R12 (new)** a same-user process writes INSIDE the fresh private directory, replacing `stale` between the check and the unlink | its entry is deleted, undetected | none in code: outside the stated writer assumption. The directory lives for milliseconds, has a 48-bit random name and mode 0700, and nothing of ours writes there (E8 shows it, not counted) |

**Now closed (Sol's findings 1 and 2):**
- an entry at the private name before the move (X1, E1, S1a);
- the private name in the shared directory swapped before the put-back's cleanup (X4) or before the delete (X5);
- a third owner's directory appearing at the flag path before the put-back (X3, E3).

v8 deleted or replaced the other owner's entry in all four (section 4).

## 7. Suites on the final bytes (MEASURED, `tests/out/RUN_STATUS.md`)

Full run 14:55:57-15:08:29 UTC (`tests/out/run_suites_v9.sh`). Ruff found one unused import in the new
`tests/test_d_interleave.py`; that line was removed. Code md5 snapshots before and after the run show no other code
change. The suites that read that file, plus syntax and ruff, were rerun on the final bytes at 15:09:00-15:09:01 UTC
(`rerun_after_ruff_v9.sh`). No `__pycache__` or `.pyc` was left in the packet.

| suite | result |
|---|---|
| stage 1 | PASS / CLEAN / applies, 245,128 B |
| fixtures_cpu | 89/89 |
| prove_device_code | IDENTICAL |
| dryrun_probe_cpu | OK, 10/10 |
| schema_vs_dryrun | 8/8 |
| finalizer | 21/21 |
| scorer | 111/111 |
| stage 2b | 112/112 |
| mutation | 0 PASS outside the whitelist (stage 3: 87,298 mutations, 428 whitelisted; stage 2b: 7,112, 214), 0 crashes |
| stage 2b arm | 14/14 |
| flow | 28/28 |
| stop plan | 27/27 |
| idle guard | 92/92 (R12 shown, not counted) |
| D interleavings | 8/8 |
| operator paths | 22/22 |
| Kimi's scripts | 17 cases, 0 contract failures; post-watch 86.153 min; price gate 12/12 |
| fail-first on v8 | interleavings 3/7, stage 2b 104/112 (as expected); guard 74/74 and scorer 111/111 |
| rehearsal 3 rescore | 0 schema violations; v9 = v8 exactly; real caps 600.0 / 60.0 / 90.0 accepted |
| bash -n / ast.parse | clean (7 / 33) |
| ruff | clean (after the fix) |

## 8. Seals

`tools/seal_v9.py`, 15:10:01 UTC (`tests/out/seal.log`):
- PREREG `3917f61994166e8e04de39a28fab56ef`;
- PINS `7519e98ddf3cfcb37adc1bd135d6a972` (40 lines; `md5sum -c` from the repo root: 40/40 OK);
- MD5SUMS `e2fe7610f8ed2bab05e365220b2ff2f8` (54 files; `md5sum -c` in the packet: 54/54 OK).

Also checked:
- v1-v8 still match their own PINS and MD5SUMS (`seal_v9.py`, and `md5sum -c` on each: 0 mismatches);
- the patch is 6afbe2f6, 245,128 B, in v2-v9 alike;
- no `__pycache__` or `.pyc` exists in the packet.

## 9. Remaining unverified

- **On the box, not inspected:**
  - `renameat2(RENAME_NOREPLACE)` on its `/home` filesystem and kernel (CLAIMED ext4, current Ubuntu; R11 refuses if
    absent);
  - whether its flag is a regular file with a pre-boot mtime (CLAIMED from receipts);
  - its clock, NTP and `/proc/stat` btime (R8).
- **The host's `python3`** needs 3.6+ and a loadable libc for ctypes (CLAIMED: the box runs Ubuntu's python3).
- **R12 is not prevented,** only bounded by the writer assumption.
- **The stage 2b image `.so` inventory and image package path** are same-run references by the rule's design
  (section 3). They are not sealed values.
- **Everything v8 left unverified, unchanged:**
  - the stage 3 envelope schemas on real records;
  - the three SGLang overlap flags;
  - every H200 behaviour and duration;
  - the live idle-script version;
  - SSH and cloud stop timing.
- **Pending people:** Sol's narrow re-check of v9; T3's stage 1 record for v9.
