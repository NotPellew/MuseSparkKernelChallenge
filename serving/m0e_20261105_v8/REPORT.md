# M0e v8: Yannic's decision D, a stale-flag deletion in the guard's start (written 2026-11-08, `date -u` 13:50 UTC; NOT RUN on the box; SEALED 13:58:07 UTC)

**State.**
- **Decision D,** verbatim; relayed by T3, received at `date -u` 13:37:43 UTC: "Before the guard starts, delete the flag
  only if it is a regular file last modified before the VM's current boot, so no process alive now can own it, and log
  that. In every other case it still refuses, as now."
- **The GO carries over to v8** under Yannic's standing carry-over rule, with decision C's conditions (v8 sealed, Sol's
  narrow re-check finds nothing to fix, stage 1 recorded by T3, spot under $3/GPU-h, 90 GPU-min for ONE start, the
  numerics-only exemption granted). **Decided, not pending.**
- **Everything else is v7's:**
  - patch 6afbe2f6 (245,128 B);
  - deadlines, fuse, price gate, budget;
  - both scorers, the schema module, `verdicts.py`, the producers, `stop_plan.py`, the operator preflight;
  - `session.py` (apart from its paths).

  `tools/seal_v8.py` refuses otherwise, and keeps v7's checks against v6 and v2.
- **Scope:**
  - dev-job session `20261108T133750-m0e-v8-build-9c06ca784e3e`, CPU only, `-B` on every Python run;
  - no GPU, VM, `vmctl`, `okc`, network, git writes or sub-agents;
  - v1-v7 not modified.

## 1. Decision D as built (`box/idle_guard.py` `stale_flag`, called in `start` under the directory lock, before v7's refusal)

1. **Check.** `lstat(FLAG)`: absent goes on; an `lstat` error, a symlink, a directory, a FIFO or a device is left for
   v7's refusal below.
2. **Boot time.** For a regular file: btime from `/proc/stat`. It must be exactly one `btime <digits>` line, else the
   start refuses (the file is left). The mtime must be strictly earlier than btime (nanoseconds against btime x 10^9),
   else v7's refusal applies.
3. **Move aside.** Rename the path to `NO_IDLE_SHUTDOWN.m0e8-stale-<pid>-<us>` in the same directory. The rename moves
   exactly the entry at the path, and never follows it.
4. **Verify.** `lstat` the private name: the same `(st_dev, st_ino)`, still regular, still older than btime. On any
   mismatch the entry is put back without replacing anything (a hard link for a non-directory, a rename for a directory if
   the path is free), and the start refuses.
5. **Delete.** Unlink the private name, never the flag path.
6. **Log.** `RESULTS/idle_guard_stale.json` (path, dev, inode, mtime and its UTC, btime and its UTC, the deletion's UTC,
   the private name, the rule) and one plain line `IDLE_GUARD stale flag removed (decision D): ...` in
   `RESULTS/idle_guard.log`. The session's fetch returns both with the results; they are never a verdict input. A failed
   log write refuses the start (the deletion stands).
7. Then v7's start, unchanged.

**Why btime is a sound boot time on the box:** PREREG section 1.
- It is the boot instant on the current realtime clock (CLAIMED from the kernel source; MEASURED on this PC: btime +
  uptime - now = -0.03 s).
- A preemptible restart is a full boot, so every session's guard runs in a fresh boot.
- A clock still behind at boot only errs toward refusing; the unsafe direction is R8.

## 2. Fail-first for D (MEASURED; v8's tests on v7's guard, `tests/out/fail_first/F8_test_idle_guard_on_v7.log`)

Expected outcomes come from decision D's text and T3's spec.

| case | expected (D) | v7 | v8 |
|---|---|---|---|
| D1 a stale regular file (3 days old, before btime) | deleted, logged, start proceeds with a new flag | **refused (exit 1)** | holds |
| D1b both real idle checks with that new flag | box kept up | **fails (no flag)** | holds |
| D2 a regular file modified 1 h after btime | refused, untouched | holds | holds |
| D2 a regular file modified exactly at btime | refused (strictly earlier required) | holds | holds |
| D3 a symlink (lstat mtime before btime) to an old file | refused; link and target untouched | holds | holds |
| D4 a directory older than btime | refused, untouched | holds | holds |
| D5 a FIFO older than btime | refused, untouched | holds | holds |
| D6 btime unreadable: the stat file missing / no btime line / malformed / two lines | refused, file untouched | holds (4/4) | holds (4/4) |
| D7 a swap between the check and the unlink: a new regular file / a symlink / the same inode touched now | nothing deleted, the entry put back, refused | N/A (needs v8's pause hook) | holds (3/3) |
| D8 killed after the move aside | litter under the private name only; the next start proceeds | N/A | holds |
| D9 the stale log cannot be written | refused, says so; no flag, record or refresher | N/A | holds |
| D10 control: no flag and an unreadable btime | start proceeds as v7 | holds | holds |

Totals: on v7, 67/69 (D1 and D1b fail; D7-D9 N/A); on v8, 79/79 (all of v7's guard cases plus D1-D10 and S5).

**The one v7 fixture whose expectation D changes:** C1's "a pre-existing regular file 3 days old: refuse". Under D that
file is stale, so it moved to D1 with D's outcome. C1 now uses "a regular file 2 h old (this boot)", which still refuses.
Every case now runs against a fake `/proc/stat` (btime one day ago unless the case sets its own), so the PC's own uptime
no longer decides any case.

## 3. v7 -> v8 changed files

| file | change |
|---|---|
| `box/idle_guard.py` | decision D (`boot_time`, `stale_flag`, `put_back`, two test hooks, docstring) |
| `tests/test_idle_guard.py` | D1-D10, S5; C1's 3-day case moved to D1; fake `/proc/stat` per case; `M0E_GUARD_IMPL=v7`; `-B` on its guard runs |
| `box/run_m0e.sh` | comments only (header label, exemption line, the guard's description) and the path |
| `box/flow.sh` | comment label only |
| `tests/test_stop_plan.py` | the path, and it also refuses the v7 path |
| `box/detached.sh`, `box/operator/session.py`, `box/operator/check_pins.template.sh`, `box/operator/SYNC_FILES.txt`, `tests/dryrun_flow.py`, `tests/dryrun_probe_cpu.py`, `tests/fixtures_cpu.py`, `tests/fixtures_scorer.py`, `tests/fixtures_stage2b.py`, `tests/make_tree.sh`, `tests/mutation_scorers.py`, `tests/prove_device_code.py`, `tests/schema_vs_dryrun.py`, `tests/test_finalizer.py`, `tests/test_operator_paths.py`, `tests/test_stage2b_arm.py`, `tools/line_counts.py`, `tools/make_plan.py` | the packet path v7 -> v8 only |
| `tools/seal_v8.py` (replaces `seal_v7.py`) | adds v7's seal and the byte-identity checks against v7; v7's v6 / v2 checks kept |
| `PREREG_m0e.md`, `box/operator/SESSION_DIFF.md`, `REPORT.md` | decision D, the GO carry-over, the residual table, btime |
| `PINS_m0e.md5`, `MD5SUMS_m0e` | the new seal |

**Unchanged** (`seal_v8.py`): `box/m0e_score.py`, `box/stage2b_score.py`, `box/strict_schema.py`, `box/verdicts.py`, the
producers, the probe, `stop_plan.py`, `remote_preflight.sh`, `host_memory.sh`, the finalizer, the manifests, the
offline qualifier, the docs, and `patch.diff`.

## 4. The residual table (PREREG section 1; R1-R6 as v7)

| case | left on the box | fallback |
|---|---|---|
| R1 `start` killed between its create and its record | a flag without a record | release refuses; stop sequence, fuse, `STOP_NOT_CONFIRMED`. At the next boot that flag predates btime, so D deletes it |
| R2 the release fails or is skipped | the flag | stop sequence, fuse, `STOP_NOT_CONFIRMED`; deleted by D at the next start |
| R3 the PC session dies | the flag | the fuse; deleted by D at the next start |
| R4 launcher SIGKILL, box crash, power loss | the flag | the session's release, else R2 / R3 |
| R5 the release's unlink fails | the flag | as R2 |
| R6 another program swaps the path between release's `lstat` and `unlink` | their file is deleted | none; nothing else writes the path |
| **R7 (changed)** a flag from an earlier session | a regular file older than this boot: deleted inode-bound and logged, and the start proceeds; anything else (a file of this boot, a symlink, a directory, a FIFO, a device, an unreadable btime): untouched | the rest refuses (launcher exit 2) and the start is wasted (CLAIMED 3-4 GPU-min) |
| **R8 (new)** a flag of THIS boot whose mtime reads earlier than btime (a forward clock step after it was written, or a deliberate `touch -d`) | deleted as stale | none in code; nothing of ours writes the flag before the guard, which runs minutes after boot, or sets an old mtime |
| **R9 (new)** `start` killed between the move aside and the unlink | the stale file under `NO_IDLE_SHUTDOWN.m0e8-stale-*` (no idle check reads it); the path is free | litter only; the next start proceeds |
| **R10 (new)** a swap between D's check and its rename, with a newcomer at the path before the put-back | the swapped entry under the private name, reported | the start refuses; nothing deleted |

**The stale flag the box most likely holds** (regular, mtime about 2026-10-31 11:00 UTC; evidence in PREREG section 1,
CLAIMED) predates every later boot, so the next v8 start deletes and logs it, then proceeds.

## 5. Suites on the final bytes (MEASURED, `tests/out/RUN_STATUS.md`)

Run 13:45:08-13:57:34 UTC; no `__pycache__` or `.pyc` afterwards; no code byte changed after it started.

| suite | result |
|---|---|
| stage 1 | PASS / CLEAN / applies |
| fixtures_cpu | 89/89 |
| prove_device_code | IDENTICAL |
| dryrun_probe_cpu | OK, 10/10 |
| schema_vs_dryrun | 8/8 |
| finalizer | 21/21 |
| scorer | 108/108 |
| stage 2b | 96/96 |
| mutation | 0 PASS outside the whitelist (stage 3: 87,298 mutations, 428 whitelisted; stage 2b: 7,112, 214), 0 crashes |
| stage 2b arm | 14/14 |
| flow | 28/28 |
| stop plan | 27/27 |
| idle guard | 79/79 |
| operator paths | 22/22 |
| Kimi's scripts | 17/17, post-watch 86.153 min, price gate 12/12 |
| fail-first on v7 | 67/69 as expected |
| rehearsal 3 rescore | 0 schema violations; v8 = v7 exactly |
| bash -n / ast.parse | clean |
| ruff | clean |

## 6. Seals

`tools/seal_v8.py`, 13:58:07 UTC (`tests/out/seal.log`):
- PREREG `44ce641d60bc5fb0f7c146cbf857604b`;
- PINS `29c050f7a194291ebcb4452d2246e194` (40 lines, all OK);
- MD5SUMS `2981b75914682c11c2eed5acad067de3` (53 files, all OK);
- v1-v7 still match their own seals; the patch is 6afbe2f6, 245,128 B.

## 7. Remaining unverified

- **Decision D on the box.** Whether the box's flag is a regular file with a pre-boot mtime (CLAIMED from receipts; not
  inspected).
- **The box's clock and `/proc/stat` btime:** NTP sync there is CLAIMED, not inspected. R8's clock-step window is not
  measured.
- **`rename`, `link` and `lstat` semantics on the box's `/home` filesystem** (tested on this PC's filesystem only).
- **The host's `python3`** needs 3.6+.
- **Everything v7 left unverified, unchanged:**
  - the stage 3 envelope schemas on real records;
  - the three SGLang overlap flags;
  - every H200 behaviour and duration;
  - the live idle-script version;
  - SSH and cloud stop timing.
- **Pending people:** Sol's narrow re-check of v8; T3's stage 1 record for v8.
