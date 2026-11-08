# M0e v7: Yannic's method change (minimal idle guard, strict scorer schemas) (written 2026-11-08, `date -u` 13:17 UTC; NOT RUN on the box; SEALED 13:30:51 UTC)

**State.**
- **Sealed at 13:30:51 UTC** (section 7), after every suite passed on the final bytes (section 7; fail-first in section 5).
- **Yannic's three decisions of 2026-11-08** are implemented and recorded verbatim in PREREG's header:
  - (A) a minimal idle guard;
  - (B) strict schema validation at load in both scorers, plus a mutation test;
  - (C) the GO carries over to v7, with the same conditions. **Decided, not pending.**
- **Sol's six v6 findings:**
  - findings 1-4 lived in v6's owner / state / releaser machinery, which v7 removes; their attacks are rerun as contract
    fixtures on the new guard;
  - findings 5 and 6 are fixed, each with a named fixture that failed on v6's scorer first.
- **Patch unchanged:** md5 `6afbe2f6bdd6579f4c71f4873abf3877`, 245,128 B, byte-identical to v2-v6's. Device code
  IDENTICAL.
- **No producer, deadline, fuse, price gate or budget changed** (`tools/seal_v7.py` checks it).
- **Stale flag: the box most likely holds an old `NO_IDLE_SHUTDOWN`.** v7's guard would refuse on it and waste the start
  (section 4). T3 takes this to Yannic; no cleanup logic was added.

**Scope:**
- Local and CPU only, in dev-job session `20261108T120906-m0e-v7-build-fd84721211bd`.
- Not used: GPU, VM, `vmctl`, Docker, `okc`, external network, git writes, sub-agents.
- v1-v6 not modified (`seal_v7.py` verifies all six seals). `h200/results/m0e_ops_*` and `serving/m0e_offline_*` were not
  touched.
- `test_stage2b_arm.py` uses its local-loopback fake server, which the brief allows.

## 1. Decision A: the minimal idle guard (`box/idle_guard.py`; contract and residuals in PREREG section 1)

**What replaced what:**
- `box/idle_guard.sh` (v4-v6: owner id, state file, expiry releaser with retries, delayed release, transactional
  rollback) is gone.
- `box/idle_guard.py` (Python 3, standard library, about 280 lines) has three calls:
  - **`start RESULTS UNTIL JOB_PID`** (the launcher, `$$`): it takes the lock, then refuses on any entry at the flag
    path (`lstat`). Otherwise it creates the flag with `O_CREAT|O_EXCL|O_NOFOLLOW`, records `(st_dev, st_ino)` in
    `RESULTS/idle_guard.json` (exclusive, no-follow, renamed into place), forks the refresher and records it. A failure
    after the create deletes the flag again, but only while the path is that inode.
  - **The refresher** runs `futimens` on its own fd every 120 s, only while `lstat` is that regular-file inode. It ends
    at UNTIL, within 5 s of the job's death, when the path is not its inode, or on TERM. It closes every inherited fd.
  - **`stop RESULTS`** (cleanup and the early EXIT trap) ends the refresher, identity-bound, and leaves the flag.
  - **`release RESULTS`** (the session, after its final fetch) takes the lock, reads the record strictly, stops the
    refresher and deletes the flag only if `lstat` is still the recorded inode. It exits 0 deleted or absent, 1 cannot
    verify or delete, 3 not ours.
- **The lock** is `flock` on the flag's directory; it creates no file. **`run.lock` alone does not suffice:**
  - the session's release runs over SSH without it, and a direct `run_m0e.sh` takes none;
  - `flock(1)` passes its fd to every child, so holding it says nothing about which guard acts.

  It stays as the second layer that serializes the session's launches.
- **Why the flag is deleted by the session, not by the launcher's cleanup:** both idle checks count idle time from boot
  (`last=$boot` unless a `jobs/*/` file is newer). On a box up for more than IDLE_MIN, deleting the flag at cleanup lets
  the next 5-min check power the box off during the session's fetch (`h200/h100_cloud_init.yaml`).
- **Call sites:**
  - `run_m0e.sh` has 3 guard calls (start, early-trap stop, cleanup stop); its `release 900` lines are gone.
  - `session.py` has one changed line plus a skip event: `python3 -I .../idle_guard.py release <remote>/<results dir>`
    with the same 20-s cap and S+4,660 clip.
  - `stop_plan.py` is unchanged in code; two comment lines changed.
  - `tests/test_stop_plan.py` detects the new command shape; its 27 cases still drive the real cleanup.
- **The idle-script version check is unchanged** (`session.py` `idle_check_receipt`, `stop_plan.IDLE_CHECKS`).

**Residual cases and their fallbacks** (the contract's own; PREREG section 1 has the table):

| case | left | covered by |
|---|---|---|
| R1 `start` SIGKILLed between create and record (microseconds) | flag, no record | release refuses (exit 1); stop sequence, fuse, `STOP_NOT_CONFIRMED`; next start refuses |
| R2 release fails, times out, or is skipped (at/after S+4,660, or no results dir known) | flag | stop sequence (S+4,661), fuse (S+4,840), `STOP_NOT_CONFIRMED` (S+5,080) |
| R3 the PC session dies | flag | the fuse (armed before start) |
| R4 launcher SIGKILL, box crash, power loss | flag (refresher ends within 5 s if the box runs) | the session's release (record intact), else R2/R3 |
| R5 the release's unlink fails | flag | as R2 |
| R6 another program swaps the path between release's `lstat` and `unlink` | their file deleted | none; nothing else writes the path during a session |
| R7 a flag from an earlier session | that flag, untouched | start refuses, launcher exit 2, the start is wasted (CLAIMED 3-4 GPU-min); no cleanup logic (decision A) |

**After any leftover flag:**
- the creation-time check honours it at any age on later boots, so the VM never idles off by itself;
- the yaml check honours it within 90 min of its mtime;
- every session of ours stops the VM explicitly, and the next v7 start refuses.

## 2. Decision B: strict schemas at load, and Sol's findings 5 and 6

**Mechanism** (`box/strict_schema.py`, about 330 lines, standard library; loaded by path from both scorers and pinned):
- **Parsing.** Every JSON record is parsed once with `object_pairs_hook`, so a duplicate key at any depth rejects it; a
  byte that is not UTF-8 JSON rejects it too. NaN and Infinity parse, and each field says whether it admits them.
- **Typing.** Nodes check exact JSON types (`type(v) is int`, so a bool is never an int and an int never a float) and
  the domains: finite, bounds, 32-hex md5, sha256, absolute paths, UTC stamps, list counts, uniqueness, exact producer
  constants.
- **Closed records.** Objects allow no key the producer does not write; optional keys are modelled.
- **Violations.** Each violation carries the category the rule text gives it. A rejected unit (a subtree, or the whole
  record) is replaced by `REJ`, and every decision skips `REJ`. `REJ` raises if anything tests its truth, so a decision
  can never read it by accident.
- **Stage 2b** (`box/stage2b_score.py`): any violation is a finding, so STAGE 2 FAIL, and the record is withheld. Finding
  texts keep the old fixtures' wording, which the names in the schema supply.
- **Stage 3** (`box/m0e_score.py`):
  - INCOMPLETE by default; INVALID for path / defects / mixed / impossible norms / warm-up thresholds / Part B bounds and
    hash; FAIL for the hook (PREREG section 5).
  - The sealed production constants are AST-identical to v2's (`seal_v7.py`).
  - **Masking (stated, not hidden):** a withheld unit can hide only lower-ranked findings of the same unit. The schema
    reports every violation in that unit, and no withheld unit can turn a verdict into PASS.

**Schemas come from the producers, not the scorers:**
- stage 2b: `stage2b_arm.py`, `make_overlay_m0e.py`, `client.py`, `stage2b_handoff.py`, all byte-identical to v3-v6 and
  checked by `seal_v7.py`;
- stage 3: `m0e_probe.py` (v2's bytes), the pinned `hfrange.py` and `rp_lib.sh`, and the launcher's names and caps.

**Checks against real producer output (MEASURED):**
- rehearsal 3's 11 real stage 2b records: 0 violations (section 6);
- the real probe code's path, 10 defect and mixed records from the CPU dry run: 0 violations
  (`tests/schema_vs_dryrun.py` 8/8);
- the real fetch state of 2026-11-04 was used for the fetcher schema.

**Sol's v6 finding 5, fixed (fixtures J1-J5 fail on v6, pass on v7):**
- every mapped bundled `.so` must be listed in the image's inventory and carry its own md5 equal to the listed one, so
  the unlisted `.so` with an absent or null md5 no longer passes;
- the setup inventories must be `{relative .so path: md5}` with at least one entry, so null digests are rejected;
- a client exit must be exactly the int 0, so `rc=False` fails;
- `compare_error_count` must be an int, so `False` fails;
- GPU memory must be an int >= 0 or null, so `-1` fails.

**Sol's v6 finding 6, fixed (fixtures W1-W5 fail on v6, pass on v7):**
- `T=True` fails the hook check: FAIL;
- a warm-up `built` of `[null, {}]` is INCOMPLETE;
- `items_done` as a mapping is INCOMPLETE;
- boolean memory counts are INCOMPLETE;
- an admitted item's empty `inverse_s` or a phase time of `-1` is INCOMPLETE.

**Further producer certainties now enforced:**
- stage 3:
  - defect positions and constants (row 167, `group_start` % 16, K-scale16 on expert 5 with 16 k-blocks, doubled +
    halved = 16, share 0.465, factors 1 +/- 3.8e-3);
  - finite doses >= 0;
  - the probe's `items_planned` equal to the sealed plan;
  - a "complete" fetch state with every planned item and byte done;
  - the fetch plan's groups, item count, cap and mirror;
  - the cleanup receipt's container and scratch names;
- stage 2b:
  - the session leader (the `sglang.launch_server` process that `launch_tiny.sh` execs) among the recorded processes;
  - unique pids;
  - `mapped` sorted, unique and non-empty unless maps were unreadable;
  - the proof's roots equal the setup's;
  - the overlay's `image_root` its package's root;
  - strict md5 listings.

## 3. The mutation test (`tests/mutation_scorers.py`; MEASURED, final bytes, `tests/out/mutation_scorers.json`)

**Method:**
- Yannic's list on every field of every record of both passing fixtures: delete, null, true, false, "", [], {}, 0, -1,
  NaN, inf, a wrong-type string (a str field: value + "_x"), an extra element or key, and a duplicate key (raw JSON).
- Sampling: every element of lists of objects or lists; first, middle and last entry of long scalar lists. No-op
  mutations are not counted.
- Text records: delete, empty, garbage line, duplicate last line, drop last line.
- The full `final()` runs on each. Part A mutations replay the launcher's next step (part-a artifact; Part B skipped or
  re-bound).

| scorer | records | mutations | not PASS | PASS, whitelisted | PASS, NOT whitelisted | crashes |
|---|---|---|---|---|---|---|
| stage 3, v7 | 37 (30 JSON, 7 text) | 87,298 | 86,870 | 428 | **0** | 0 |
| stage 2b, v7 | 30 (11 JSON, 19 text) | 7,112 | 6,898 | 214 | **0** | 0 |
| stage 3, **v6** (fail-first) | 37 | 87,298 | 70,549 | 428 | **16,321** | 6,060 |
| stage 2b, **v6** (fail-first) | 30 | 7,112 | 5,642 | 214 | **1,256** | 386 |

**The whitelist** (explicit rules in `WHITELIST`; a survivor counts only if one rule matches its record, normalized
field, mutation and, where given, a test on the original value). Counts on v7:

| # | stage | fields | mutations | count | justification |
|---|---|---|---|---|---|
| 1 | 3 | `server.enable_*` (3 SGLang overlap flags) | any value | 90 | diagnostic; not read by any verdict; type from SGLang's runtime context, unverified, so unconstrained |
| 2 | 3 | `server.published`, `server.moe_runner_backend` | "_x" | 6 | diagnostic free text |
| 3 | 3 | `admission.log` | extra | 21 | diagnostic free text (last <= 4 log lines) |
| 4 | 3 | `throwaway.bounds_used` | "_x" | 1 | free-text note (the bounds themselves are checked) |
| 5 | 3 | `hook.update_refusal` | "_x" | 2 | still contains the patch's refusal text, which is the rule |
| 6 | 3 | `memory.*` | 0 | 75 | in-domain int >= 0; the rule needs the record, not a value |
| 7 | 3 | phase lists | extra element | 46 | diagnostic count of timed calls |
| 8 | 3 | phase list entries | delete (above the minimum) | 92 | diagnostic |
| 9 | 3 | `defects[].group_start`, `scale_change.channel` | 0 | 88 | in-domain data-dependent position |
| 10 | 3 | fetch `bytes_used`, `client.*` | 0 | 3 | fetcher diagnostics |
| 11 | 3 | fetch `items_failed` | extra | 1 | a retried id; "complete" requires all items done |
| 12 | 3 | `nvml_memory.csv` | garbage / dup / drop line | 3 | report only: one sample row is the rule |
| 13 | 2b | arm `before`/`after.gpu_used_mib`, handoff `gpu_used_mib` | 0 | 6 + 1 | in-domain and rule-satisfying (<= 1,024 MiB) |
| 14 | 2b | `proof.processes[]` that is neither the leader nor the scheduler | delete | 6 | no rule fixes the session's other processes; the detokenizer maps no package file |
| 15 | 2b | `processes[].cmdline` | "_x" | 12 | still readable; role unchanged |
| 16 | 2b | `processes[].mapped[]` outside every sglang package (producer's own PKG_RE) | delete, "_x" | 64 | rule (e) compares package files only |
| 17 | 2b | `stop.killed`, `stop.server_rc` | true; -1, null | 3 + 6 | diagnostics; the rule is that nothing is left |
| 18 | 2b | `client_*.out` | garbage line | 6 | free text beside the turn / summary lines |
| 19 | 2b | ids token entries | 0 | 90 | token id 0 is in [0, 8192) |
| 20 | 2b | `server.log` | garbage / dup / drop line; empty for stock arms | 9 + 2 | free text; a stock log's rule is no `[fast-moe]` line |
| 21 | 2b | handoff `clean`, `problems`; `dev_shm*` | false; extra; null/extra | 1 + 1 + 4 | the producer's own conclusions (never trusted); /dev/shm report only |
| 22 | 2b | overlay `patch` | "_x" | 1 | diagnostic (the patch md5 is the rule) |
| 23 | 2b | `verify_tiny.log` | garbage / dup line | 2 | free text; the rule is the PASS line |

## 4. Stale flag on the box (evidence only; no cleanup logic added; PREREG section 1)

- **Last recorded write:** the weekend keepalive's `touch /home/okc/okc_dev/NO_IDLE_SHUTDOWN` over SSH, every 15 min from
  2026-10-31T09:30 to **11:00:04Z** (`h200/results/vmctl.log:448-454`). `h200/weekend_keepalive.sh` only touches and
  never removes.
- **The revocation of 10-31 ~11:07 UTC** (`dev/research/T3_TASKS.md:27`) removes WANT_BOX and WEEKEND_GO on the PC and
  stops the keepalive timer. It names no removal of the VM's flag.
- **No later writer:**
  - the 2026-11-04 sessions (m0qual, realprobe, realprobe2, gate x2) used launchers without an idle guard: `grep` finds
    no `NO_IDLE_SHUTDOWN` / `okc-idle` / guard in `serving/m0_20261103/`, `m0_20261104_realprobe/`,
    `m0_20261104_gate/`, `release_m0d_20261104/` or their `h200/results/` receipts;
  - no m0e guard (v3-v6) ever ran on the box.
- **Last removal on record:** 2026-10-27 23:46 UTC (`problems/moe_w4a16/rebase/HANDOFF.md:65`).
- **Conclusion (CLAIMED, from the absence of a removal record):** the box most likely holds a regular-file flag with an
  mtime of about 2026-10-31 11:00 UTC. The live yaml check ignores it, since it is over 90 min old. **The v7 guard would
  refuse on it: launcher exit 2, the start wasted** (CLAIMED about 3-4 GPU-min). Not verified on the box: no remote
  inspection was made.

## 5. Fail-first (MEASURED; v7's final tests on v6's production bytes; `tests/out/fail_first/`)

Expected outcomes come from decision A, PREREG and the producers, never from the code under test.
- **Guard** (`M0E_GUARD_IMPL=v6`, an adapter: start without JOB_PID, release without RESULTS): 25/36 OK. All 13
  idle-check checks pass. Of the 23 applicable contract checks, **11 fail**; 8 are N/A (v7's record / kill hook / lock).
- **Stage 3 scorer:** 90/108. **Stage 2b scorer:** 76/96. **Mutation test:** section 3.
- **Sol's own v6 script,** rerun unchanged on copies of v5 and v6 (`fail_first/sol_v6_rerun/`), reproduces all his
  results on v6. On v7, findings 1-4 are N/A (no owner, state or releaser); their attacks run as the contract cases below.

| case | expected | v6 | v7 |
|---|---|---|---|
| C1 a pre-existing regular flag (fresh, and 3 days old) | refuse, nothing written | **rc 0, flag re-touched, records written** | holds |
| C1 a pre-existing symlink / dangling symlink / dir / FIFO | refuse | holds | holds |
| C2c stop leaves no guard process | refresher gone | **its expiry releaser lives** (machinery) | holds |
| C3 (Sol 4) FLAG swapped to a symlink after start | target untouched, release rc 3 | **target mtime touched (+7,201 s)** | holds |
| C4 the path replaced by another regular file | untouched, rc 3 | **touched and released** | holds |
| C5a eight concurrent starts | exactly one wins | holds (7 refused) | holds |
| C5b (Sol 1) a loser's release vs the winner's flag | flag untouched | **winner's flag removed** | holds |
| C6 (Sol 2, Kimi v5-1) release without a verifiable record (deleted; v7 also unreadable / truncated / mistyped / bool / duplicate key) | rc != 0, nothing removed | **rc 0, removed** (deleted case) | holds (6/6) |
| C7 write faults (record to /dev/full, pid file, dir not writable, dir unreadable, unlink denied) (Kimi v4-1, v5-2 analogues) | roll back or refuse, say so | N/A | holds (5/5) |
| C8 SIGKILL at each of 8 steps | the residual table | N/A | holds (8/8) |
| C9a (Sol 3) the launcher SIGKILLed: the refresher stops | within the check period | **keeps refreshing until UNTIL** | holds |
| C9b/c/d UNTIL passes; release while running; pid record unreadable | no guard process left | **releaser / refresher still alive** | holds |
| C10 the one lock | refuse while held | N/A | holds (3/3) |
| W1-W5 (Sol v6-6) | FAIL / INCOMPLETE | **PASS** (5) | holds |
| W6-W10, W12, W15-W18, W23 (duplicate keys, unknown keys, int-for-float, float token count, plan mismatch, malformed fetch / cleanup, empty phases, unknown hook key) | INCOMPLETE / INVALID / FAIL | **PASS** (11) | holds |
| W13 a list witness | INVALID | **scorer crash (TypeError)** | holds |
| W19 a refused item still carrying path / clean | INCOMPLETE | FAIL (wrong category) | holds |
| J1, J1b, J2-J5 (Sol v6-5) | STAGE 2 FAIL | **STAGE 2 PASS** (6) | holds |
| J6-J12, J14, J15, J17 (duplicate keys, unknown key, malformed listings, pid 0, int health_s, unsorted maps) | STAGE 2 FAIL | **STAGE 2 PASS** (10) | holds |
| J1c, J16, J19, J20 | STAGE 2 FAIL naming the field | FAIL, but without the named finding | holds |

All v4, v5 and v6 fixtures (82 stage 3, 74 stage 2b) still pass on v6 with the producer-complete inputs (90 = 82 + 8
controls or already-caught cases of the 26 new). Kimi's scorer scripts pass on v7 (17/17 `contract_ok`). His four guard
scripts target `idle_guard.sh`'s OWNER / STATE, which do not exist in v7: N/A, covered by C1-C9.

**Fixture inputs changed (expected verdicts unchanged), all to make fabricated records producer-shaped:**
- the passing records gained every producer key (envelopes, `server`, admission `seconds` / `log`, item `build` /
  `seconds` / `utc`, dose `moved` and each defect's own fields, Part A `inverse_s` = [], full fetch-state and cleanup
  records, `items_planned`; arm `started_utc` / `ended_utc` / `server_pid` / `gpu_wait_s`, overlay `patch` / `image_root`
  / `compare_errors`, handoff `utc` / `problems`; the process maps sorted);
- S7, S8, S18: a refused item is now written as `part_b_item` writes it (admission, meter, envelope only);
- V3b, V10b: complete stage records;
- the aborted fetch's kind is "budget" (a producer kind);
- K5b, K6, K9, K12b, N6f: their edits keep lists sorted, as the producer writes them;
- the runners record a scorer crash as a failed case;
- `tests/dryrun_flow.py` passes `-B` to its scorer and verdict subprocesses (no bytecode in the packet);
- `test_stop_plan.py` detects the new release command;
- `test_idle_guard.py` is rewritten from the contract.

## 6. Rehearsal 3's real receipts rescored on a copy (MEASURED, `tests/out/rescore_rehearsal3/`)

- **v7's strict schemas on all 11 real JSON records: 0 violations.** No field had to be loosened.
- **As multisets,** v7's findings equal v6's in every arm and the final score, and without the 6 copy-path findings they
  equal the original records (`multiset_comparison.json`). Only their order differs: v7 reads the server log before the
  arm record.
- **Unchanged:** no package or schema finding; the label is "STAGE 2 FAIL (output match: not informative; not agreement
  evidence)", as the original; all 75 receipt files are md5-identical before and after.

## 7. Suites on the final bytes, and the seals (MEASURED)

**The suites:** `tests/out/RUN_STATUS.md` and `suite_summary.tsv`, run 2, 13:19:29-13:30:01 UTC. Run 1
(13:04:22-13:15:29) gave the same results. It was repeated because a stray `box/__pycache__/strict_schema.cpython-314.pyc`
was in the packet while it ran: my dev run of `tests/dryrun_flow.py` wrote it at 13:02:59 UTC, because that test starts
the stage 2b scorer as a subprocess without `-B`. The fix is test-only: `-B` on its six subprocesses. Run 2 started with
no cache and wrote none.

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
| mutation | 0 outside the whitelist, 0 crashes |
| stage 2b arm | 14/14 |
| flow | 28/28 |
| stop plan | 27/27 |
| idle guard | 61/61 |
| operator paths | 22/22 |
| Kimi scripts | 17/17 contract_ok, post-watch 86.153 min, price gate 12/12 |
| bash -n / ast.parse | clean |
| ruff | clean |

No code byte changed after run 2 started (md5 snapshot). On the box, the launcher runs the scorers without `-B`, so
Python may try to cache `strict_schema.py` under `box/__pycache__/` there. That is harmless: it is not in PINS or
MD5SUMS, which list files explicitly; the session's sync excludes `__pycache__`; and Python reuses a cache only for the
same source mtime and size.

**The seals** (`tools/seal_v7.py`, 13:30:51 UTC; `tests/out/seal.log`):
- PREREG `14fd830fe3c7c2a78455960c7bb505bb`;
- PINS `a5b455c91d38d9a9ba2bd4f9444bd992` (40 lines, `md5sum -c` from the repo root: all OK);
- MD5SUMS `30b66fd799d959e7f94615cb2253396d` (53 files, `md5sum -c` in the packet: all OK);
- v1-v6 still match their own seals; the patch is 6afbe2f6..., 245,128 B.

## 8. Budget

No deadline, cap, fuse or duration changed. The rows are v4's:
- expected 21.60-24.27 GPU-min;
- every arm cold 31.70-34.37;
- watch end 84.67;
- last local command 86.17 at most (86.153 measured on v7).

All are below Yannic's 90. A stale-flag refusal costs about 3-4 GPU-min (CLAIMED).

## 9. Remaining unverified

- **The box's flag** (section 4): CLAIMED present, not inspected. If present, the start is wasted.
- **Stage 3 envelope schemas on real records.** The stage and item envelopes, `item_meter`, admission and the hook have
  never been written by the real probe: they need CUDA. Their schemas rest on `m0e_probe.py`'s source. A schema error
  there would make a genuine run INCOMPLETE (fail-closed, but it would waste stage 3). Path, defects and mixed are covered
  by the dry run.
- **The three SGLang overlap flags** in `server` are left unconstrained (type unverified).
- **The guard on the box:**
  - the host `python3`'s version, which needs 3.6+;
  - `flock` on `~/okc_dev` on the box's filesystem;
  - `O_NOFOLLOW` / `futimens` there;
  - the refresher's job-pid binding under `setsid nohup flock -n` (on the PC under `dev-job` it was tested).
- **Unchanged H200 unknowns from v6:**
  - the SM90 `_check_ep` refusal and summary lines;
  - every H200 duration and the cache carry-over;
  - the live idle-script version;
  - SSH and cloud stop timing;
  - SIGTERM delivery;
  - whether the box's image matches the probed image id.
- **Pending people:** Sol's narrow re-check of v7; T3's stage 1 record for v7.

