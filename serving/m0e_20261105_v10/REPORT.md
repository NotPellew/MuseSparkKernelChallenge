# M0e v10: decision E, a plain stale-flag unlink (written 2026-11-08, `date -u` 18:21 UTC; NOT RUN on the box; SEALED 18:20:57 UTC)

**State.**
- **Yannic's decision E, 2026-11-08 (AskUserQuestion; relayed by T3, received at `date -u` 18:03:27 UTC), verbatim:**
  "During a session nothing but this job writes in ~/okc_dev on our VM. The stale-flag step simplifies to: under the
  lock, if the flag is a regular file older than the current boot, delete it. Timing windows are judged against that
  rule; it also covers the end-of-job flag delete (residual R6)."
- **Why:** Sol's re-check of v9 said FIX FIRST (`serving/m0e_20261105_v9/REVIEW_v9_sol.md`), with two findings in
  decision D's private-directory handling:
  - a directory swapped between `mkdir` and `open` is adopted and deleted;
  - a directory swapped after the identity check is removed by `rmdir`.

  Both need another program renaming entries in `~/okc_dev` between two guard steps. Under decision E they are out of
  scope, and the private-directory code that had them is gone. Sol confirmed v8's readiness-cap fix and the limit
  sweep closed; both stay as v9 built them.
- **The GO carries over to v10** under Yannic's standing carry-over rule, with decision C's conditions: v10 sealed;
  Sol's narrow re-check finds nothing to fix; stage 1 recorded by T3; spot under $3/GPU-h; 90 GPU-min for ONE start;
  the numerics-only exemption granted. **Decided, not pending.**
- **Everything else is v9's bytes,** apart from the packet path:
  - both scorers, with v9's sealed stage 2b limits;
  - the schemas, the patch 6afbe2f6, every deadline, the fuse, the price gate and the budget.

  `tools/seal_v10.py` refuses otherwise (section 3).
- **Scope:**
  - dev-job session `20261108T180444-m0e-v10-build-b63831835833`, CPU only, `-B` on every Python run;
  - no GPU, VM, `vmctl`, `okc`, network, git writes or sub-agents;
  - v1-v9 not modified.

## 1. The guard under decision E (`box/idle_guard.py`, 411 lines; v7 345, v8 440, v9 510)

**Threat model (decision E, stated once in the guard's docstring, PREREG section 1 and here):** during a session nothing
but this job writes in `~/okc_dev` on our VM. The directory lock serializes the guard's own calls; it is not a defence
against another writer.

**Decision D as built now** (`stale_flag`, under the lock, before v7's refusal):
1. `lstat` the flag path. Absent, not a regular file, or an `lstat` error: go on to v7's refusal, unchanged.
2. A regular file: read btime (exactly one `btime <digits>` line of `/proc/stat`, else refuse; the file is left). If its
   mtime is not strictly earlier than btime x 10^9 ns, go on to v7's refusal.
3. `os.unlink(FLAG)`. A failed unlink refuses.
4. Log path, dev, inode, mtime, btime, their UTC, the deletion's UTC and the rule. The log goes to
   `RESULTS/idle_guard_stale.json` and as a plain line to `idle_guard.log`. A failed log write refuses (the deletion
   stands).

**Removed:**
- the private directory, `renameat2` / ctypes, `RENAME_NOREPLACE`, the put-back and `remove_private_dir`;
- v8/v9's pause hook (it served only the second-writer tests) and the `renameat2`-unavailable test hook.

`step()` is v7's again (SIGKILL only). Apart from decision D and its docstring, the guard is v7's code: 76 changed lines against v7 once
its version label is read as v10.

## 2. Tests

**Kept, expectations unchanged:**
- every v7 case: C1-C10, the kill-at-every-step cases, the lock, both real idle-check scripts;
- decision D's cases that need no second writer: D1, D1b, D2 (two), D3, D4, D5, D6 (four btime cases), D9, D10.

**Converted:** D8 (v8/v9: "killed after the move aside, litter only") becomes a SIGKILL just before and just after D's
unlink. These are kills, not writers:
- before the unlink: the stale flag is untouched, and the next start deletes it (logged);
- after the unlink: nothing is left, and the next start proceeds.

**Out of scope under decision E** (printed as `OUT OF SCOPE (decision E)` rows, not run, not counted; their evidence
stays where it was measured):
- v8/v9 D7 (three swaps between the check and the unlink);
- v9 E1-E6, E8, E10, S1a;
- v9 E7 (`renameat2` unavailable; the code is gone);
- v9 E9 (kills at v9's four steps; replaced by D8);
- v9 `tests/test_d_interleave.py` X0-X7 (dropped from v10; logs and fail-first in the v9 packet);
- Sol's v8 and v9 attacks;
- v7's R6.

**New source check S6** (AST over `box/idle_guard.py`):
- no `os.rename`, `os.renames`, `os.link`, `os.symlink`, `os.mkdir`, `os.rmdir`, `os.removedirs`, `shutil.move` or
  `shutil.rmtree` anywhere;
- no `renameat2`, `RENAME_NOREPLACE`, ctypes, private-name pattern or pause hook;
- `stale_flag`'s only filesystem change is one `os.unlink`.

v7's lock and record writer keep two calls, and S6 pins each at exactly one, inside v7's own functions:
- `lock()` keeps v7's `os.makedirs` of the flag's directory, only if it is absent;
- `write_atomic()` keeps v7's `os.replace` of the guard's own record, inside RESULTS.

**Negative control** (`s6_negative_control`): the same S5/S6 code does not pass on v9's guard (it raises at S5's
call-site check) or on v8's (S5 and S6 FAIL).

## 3. v9 -> v10 changed files

| file | change |
|---|---|
| `box/idle_guard.py` | decision D as a plain unlink under decision E; `rename_noreplace`, `remove_private_dir`, ctypes, the put-back and the pause hook removed; the threat model in the docstring (510 -> 411 lines; 159 changed lines against v9, path-normalized) |
| `tests/test_idle_guard.py` | D7 and v9's E1-E10 / S1a as OUT OF SCOPE rows; D8 as kills just before and after the unlink; S5 for v10; new S6; `M0E_GUARD_IMPL=v9` (1,002 -> 826 lines) |
| `tests/test_d_interleave.py` | removed (out of scope under decision E; its v9 logs stay in the v9 packet) |
| `box/run_m0e.sh` | comment lines only (label, the exemption line, the guard's description); code lines = v9's apart from the path (`seal_v10.py` checks it) |
| `PREREG_m0e.md`, `box/operator/SESSION_DIFF.md`, `REPORT.md` | decision E, the plain D, the residual table, the GO carry-over |
| `tools/seal_v10.py` (replaces `seal_v9.py`) | v9's seal; every other file must equal v9's apart from the packet path; v9's own checks kept |
| 19 other files | the packet path v9 -> v10 only (`session.py`, `detached.sh`, `check_pins.template.sh`, `SYNC_FILES.txt`, 13 test files, `line_counts.py`, `make_plan.py`) |
| `PINS_m0e.md5`, `MD5SUMS_m0e` | the new seal |

**Byte-identical to v9** (`seal_v10.py`): the remaining files, including both scorers, `strict_schema.py`, `verdicts.py`, the producers, the probe, `flow.sh`, `stop_plan.py`, the operator preflight, the finalizer, the manifests, the offline qualifier, the design docs and `patch.diff`.

## 4. The residual table (PREREG section 1)

| case | left on the box | fallback |
|---|---|---|
| R1 `start` killed between its create and its record | a flag without a record | release refuses (exit 1); stop sequence, fuse, `STOP_NOT_CONFIRMED` |
| R2 the release fails, times out or is skipped | the flag | stop sequence, fuse, `STOP_NOT_CONFIRMED` |
| R3 the PC session dies | the flag | the fuse |
| R4 launcher SIGKILL, box crash, power loss | the flag | the session's release, else R2 / R3 |
| R5 the release's own unlink fails | the flag | as R2 |
| R7 a flag from an earlier session | a regular file older than this boot: unlinked and logged, the start proceeds; anything else untouched | the rest refuses (exit 2); the start is wasted (CLAIMED 3-4 GPU-min) |
| R8 a flag of THIS boot whose mtime reads earlier than btime (a forward clock step, or `touch -d`) | deleted as stale | none in code; nothing of ours writes the flag before the guard or sets an old mtime |
| R9 (changed) `start` killed just before or just after D's unlink | before: the stale flag; after: nothing | the next start deletes it (logged) or proceeds (D8) |
| **E (new; replaces v7's R6 and v9's R10 and R12)** another program writes in `~/okc_dev` during a session, between two guard steps: D's `lstat` and `unlink`, release's `lstat` and `unlink`, or around the lock-free refresher and stop | another program's entry at the flag path may be deleted, or the guard acts on or refuses a changed entry | none in code: out of scope by decision E. The weekend keepalive, the only other writer on record, has been disabled since 2026-10-31. The cases that model such a writer are listed out of scope |

Gone:
- v9's R11 (no `RENAME_NOREPLACE` on the box): the code that needed it is removed;
- v9's R12 (a writer inside the private directory): there is no private directory;
- v9's R9 litter (`NO_IDLE_SHUTDOWN.m0e9-q-*`): there is no private name.

## 5. Suites on the final bytes (MEASURED, `tests/out/RUN_STATUS.md`)

Full run 18:11:21-18:20:34 UTC (`tests/out/run_suites_v10.sh`). Code md5 snapshots before and after it show no code
change; no rerun was needed, and no `__pycache__` or `.pyc` was left.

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
| idle guard | 78/78; 7 OUT OF SCOPE rows printed, not counted |
| operator paths | 22/22 |
| Kimi's scripts | 17 cases, 0 contract failures; post-watch 86.153 min; price gate 12/12 |
| S6 negative control | 2/2 (S5/S6 do not pass on v9's or v8's guard) |
| rehearsal 3 rescore | 0 schema violations; v10 = v9 exactly; real caps 600 / 60 / 90 accepted |
| bash -n / ast.parse | clean (7 / 32) |
| ruff | clean |

## 6. Seals

`tools/seal_v10.py`, 18:20:57 UTC (`tests/out/seal.log`):
- PREREG `69f8c6a5dfcee78b3e8de5cfa826dcc9`;
- PINS `95e3ee48852675bcab4e3a3dbe5f4018` (40 lines; `md5sum -c` from the repo root: 40/40 OK);
- MD5SUMS `901e59b266ed50fd04c97144c6a09b8a` (53 files; `md5sum -c` in the packet: 53/53 OK).

Also checked:
- v1-v9 still match their own PINS and MD5SUMS (0 mismatches);
- the patch is 6afbe2f6, 245,128 B, in v2-v10 alike;
- no `__pycache__` or `.pyc` exists in the packet.

## 7. Remaining unverified

- **On the box, not inspected:**
  - whether its flag is a regular file with a pre-boot mtime (CLAIMED from receipts);
  - its clock, NTP and `/proc/stat` btime (R8);
  - that nothing else writes `~/okc_dev` during a session. This is decision E's premise, Yannic's call, not a
    measurement. The weekend keepalive's disabled state is CLAIMED from `dev/research/T3_TASKS.md:27`.
- **The host's `python3`** needs 3.6+ (CLAIMED).
- **S6 is read as "D renames nothing and creates no directory".** v7's `lock()` (creates a missing `~/okc_dev`) and
  `write_atomic()` (renames its own record inside RESULTS) are kept unchanged and pinned. If T3 wants the literal "the
  guard calls no rename anywhere and creates no directory anywhere", those two v7 functions must change. That is a new
  behaviour change, and it was not made.
- **Everything v9 left unverified, unchanged:**
  - the stage 3 envelope schemas on real records;
  - the three SGLang overlap flags;
  - every H200 behaviour and duration;
  - the live idle-script version;
  - SSH and cloud stop timing.
- **Pending people:** Sol's narrow re-check of v10; T3's stage 1 record for v10.
