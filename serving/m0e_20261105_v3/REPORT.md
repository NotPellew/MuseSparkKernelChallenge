# M0e v3: the stage 2b + stage 3 box job (written 2026-11-06, `date -u` 00:40 UTC, final 07:40 UTC; NOT RUN on the box; SEALED 07:37 UTC)

**State.** **Sealed at 07:37 UTC** (section 9), after every suite passed on the final bytes (section 6).
- Yannic's three decisions of 2026-11-06 are recorded (section 4).
- The one local rehearsal of stage 2b ran on the RTX 5070 Ti. It found one bug in v3 code, now fixed, and two in my
  harness (section 7). It is **not** a stage 2b pass and is not in STAGES.log.
- The earlier 06:57 UTC seal was withdrawn when condition 2 changed.
- **Nothing starts on the box.** T3 asks Yannic for the GO after one script check.

**Scope:** local only. No box, no `okc`, no git writes, no 8-GPU test, no local GPU. `serving/m0e_20261105/` (v1),
`serving/m0e_20261105_v2/` and `serving/tools/` were not touched (section 8).

**Labels:** MEASURED = a named record or command. CLAIMED = an estimate, with its basis.

## 1. The patch

- `patch.diff` here is **byte-identical** to v2's (`cmp`) with md5 **6afbe2f6bdd6579f4c71f4873abf3877** (MEASURED,
  2026-11-06 00:06 UTC). `tools/seal_v3.py` refuses any other bytes.
- Stage 1 passed on these bytes (`serving/m0e_20261105_v2/STAGES.log`, T3).
- **No patch bug found.** The only bug found is in the box launcher (section 3), not in the patch.

## 2. What was built

| file | role |
|---|---|
| `box/flow.sh` | the job order: stage 2b; stage 3 only after `STAGE 2 PASS`, three arms and a clean handoff; cleanup and verdicts always |
| `box/run_m0e.sh` | v2's launcher, plus: the stage 2b steps (each clipped to the stage 2b end); `s3_run` holding v2's stage 3 code; the tree base fix; two containers in the cleanup; the verdicts. `STAGE2B_CAP` = 3,520 s is the sum of its step caps |
| `box/stage2b_arm.py` | one fresh tiny server per arm (STAGES.md's command), the two client runs, the package proof from `/proc/<pid>/maps` and `/environ`, the stop. It records and does not judge |
| `box/make_overlay_m0e.py` | the image's package + the patch (method of `serving/rehearsal_2026-10-30/make_overlay.py`, whose import check names the old port module), checked against the reviewed tree |
| `box/stage2b_score.py` | the fail-closed stage 2b scorer: `arm` (per-arm gate) and `final` |
| `box/stage2b_handoff.py` | host facts before and after stage 2b: container, SGLang processes, GPU memory and compute processes, MemAvailable, scratch, `/dev/shm` |
| `box/verdicts.py` | two verdicts, kept apart; the job's exit code |
| `box/operator/stop_plan.py` | v3 deadlines (v2's offsets moved out by `STAGE2B_CAP`) |
| `box/operator/session.py` | v2's, with three lines changed: the launcher path, and one bounded idle-flag release before the stop sequence; `SYNC_FILES.txt` adds the five tiny tools |
| `box/idle_guard.sh` | keeps the box's idle auto-shutdown away while the job runs, then hands it back (section 5) |
| `manifest/base_a55ab7d5/` (3 files), `base_a55ab7d5.md5`, `a55ab7d5_files.txt` (5,530 paths), `a55ab7d5_symlinks.tsv` | the pinned base for the tree fix (from `git show a55ab7d5:<path>`; blob ids equal the patch's `index` lines) |
| `tests/fixtures_stage2b.py`, `tests/test_stage2b_arm.py`, `tests/dryrun_flow.py`, `tests/test_stop_plan.py` (v3), `tests/test_idle_guard.py` | the new tests (section 6) |
| `tools/seal_v3.py` | seals only after the tests; refuses changed patch bytes, a stage 3 file that differs from v2's, changed v1/v2 seals, or tiny tools whose bytes differ from the pinned ones |
| `PREREG_m0e.md` | the rules, the handoff, the verdicts, the budget |

**Unchanged from v2, byte for byte** (MEASURED `cmp`; `seal_v3.py` enforces it):
- `box/m0e_probe.py`, `box/m0e_score.py`;
- `manifest/items.json`, `fetch_plan.json`, `tree_m0e.md5`;
- `tools/finalize_bounds.py`, `offline/qualify_offline.py`;
- `DESIGN_m0e_selftest.md`, `PR_DESCRIPTION.md`.

The tests were copied from v2 with path strings only changed (`m0e_20261105_v2` -> `_v3`).

## 3. A launcher bug inherited from v2 (found while building this; fixed in v3; v2 left as it is)

- **The cause.** v2's `run_m0e.sh` builds its tree with `cp -r serving/sglang/python/sglang`, then
  `git apply patch.diff`. The operator session syncs that directory from the PC's working tree, which still carries the
  M0d overlay (MEASURED, `git status` 2026-11-06):
  - `srt/environ.py`, `srt/layers/muse_spark_fp4_moe.py` and `srt/layers/quantization/muse_spark_nvfp4_moe.py` are
    modified;
  - `srt/layers/moe/muse_spark_fast_moe.py` is added.

  The gate's own `sync_files.txt` lists them as synced (MEASURED).
- **Why nothing caught it.** The pinned base list (`sglang_base_tree.md5`, 5,526 files) omits exactly these files, so the
  preflight's md5 check passes.
- **What would happen.** The M0e patch's hunks expect a55ab7d5's text in those three files. On the box, v2 would most
  likely stop at "the M0e patch does not apply to the base" (exit 2), or else fail `tree_m0e.md5` (CLAIMED from the hunk
  context; not run).
- **The cost.** It fails closed, with no numerics risk, but it would have spent a VM start for nothing.
- **The fix in v3:**
  - restore the three a55ab7d5 originals;
  - remove every file a55ab7d5 does not have (the box's copy also keeps files of earlier syncs, since rsync never
    deletes);
  - recreate a55ab7d5's one symlink under `python/sglang` (`multimodal_gen/.claude/skills`, never synced);
  - require the exact 5,530-path list before `git apply`.
- **For T3:** if v2 is ever started instead, it needs the same fix.

## 4. Stage 2b design, in short (full rules: PREREG sections 2 to 4)

- **Order:** one container, three servers each started fresh: stock_a, stock_b, patched.
- **Server and clients:** STAGES.md's command (`PY=python3`), then `client.py` at c=1 and c=4 with `--turns 3
  --save-ids`.
- **Overlay:** the image's own package with the patch.
- **Tiny model:** built fresh on the box, because that is cheaper than uploading (section 8).
- **Scorer conditions:**
  1. STAGES.md pass 1 (exit 0, 3 of 3 and 12 of 12 turns ok, 0 bad, 220 tokens and 220 ids per turn).
  2. Pass 2 as STAGES.md 423953bf now words it: identical(patched, the first stock run) >= identical(stock_a, stock_b) at
     each load. Both counts are always recorded. **If stock matched itself on no turn, that load is NOT INFORMATIVE**,
     never a pass on agreement (see below).
  3. Pass 3 as the exact refusal and summary lines M0e must print on tiny (`_check_ep`; a fast layer is a FAIL to be
     explained).
  4. The package proven by the servers' own memory maps and file md5s, not by any flag.
  5. Setup.
  6. Hygiene and handoff.
- **Fail fast:** a failed arm or gate ends stage 2b. Then the teardown, `STAGE 2 FAIL` as written, no fetch and no stage 3;
  the job exits 20 and the session stops the VM as for any exit code.
- **Separate verdicts:** stage 2b and stage 3 (`VERDICTS.md`).
- **Stage 3 isolation.** It runs in a new container, after host-side checks that no server, GPU memory, host KV pool or
  scratch is left. Before any fetch, the new container must hold no M0e build directory.

**Condition 2 on random weights (the 07:00 UTC evidence).**
- **What was measured** (MEASURED): stock matched itself on 0 of 3 (c=1) and 0 of 12 (c=4) turns on the RTX 5070 Ti
  (`serving/tools/verification_20261106/arms`), and on 0 of 80 on the H200 (`h200/results/serving_rehearsal/det/summary_det.json`).
  The cause is not established.
- **What the old scorer did on that exact input** (MEASURED, run on the verification run's saved ids): pooled rule
  0 + 0 >= 2 x 0, so **"pass" at both loads**, and `SUMMARY_2b.md` would have printed "pass". That read as agreement.
- **Now:**
  - the patched arm is compared with the first stock run, as STAGES.md's command says;
  - a load where stock matched itself on 0 turns is NOT INFORMATIVE, neither pass nor fail;
  - `score.json` has `agreement_status` and `agreement_note`;
  - `SUMMARY_2b.md` and `VERDICTS.md` print "Condition 2 (output match): NOT INFORMATIVE" with both counts, and "Stage 2b
    is not agreement evidence", on every verdict.
- **New fixtures** (MEASURED, 45/45; expected outcomes from STAGES.md's text):
  - **Z0** (0 >= 0, both loads): not informative, with both counts;
  - **Z1** (stock 0 of 12, patched 5): still not informative;
  - **CF**, a chance failure (stock 3 of 12, patched vs stock_a 2): **FAIL** as written;
  - P0, P1 and N7 now use the STAGES.md pairing. Their before and after are below.
- **Expected results changed, and why** (STAGES.md 423953bf now pins the pairing and the status words; nothing is taken
  from the scorer's output):
  - **P0:** before `pass: True` with key `patched_vs_stock_b`; after `status: "pass"` with key
    `patched_vs_stock_b_report_only`.
  - **P1:** before "12 + 10 >= 2 x 10"; after "patched vs stock_a 12 >= 10", status pass.
  - **N7:** before "patched-vs-stock 8 + 8 < 2 x stock-vs-stock 12"; after "patched-vs-stock_a 8 < stock-vs-stock 12",
    status FAIL.
  - Each case keeps its verdict.

**Yannic's decisions, 2026-11-06 (AskUserQuestion), each as recommended, now pinned in the scorer and the fixtures:**
1. **Stage 2b may PASS on its other conditions** (220 tokens, the correct package, the log counts) while condition 2 is
   NOT INFORMATIVE.
   - The verdict carries the label: `verdict_label` = "STAGE 2 PASS (output match: not informative; not agreement
     evidence)", also the title of `SUMMARY_2b.md` and the stage 2b line of `VERDICTS.md`.
   - Fixtures Z0 (0 >= 0) and Z1 assert that verdict and label.
2. **NOT INFORMATIVE is exactly 0 stock self-matches.** From 1 match up, patched below stock is **FAIL as written, even if
   it is chance**, and it goes to Yannic with no rerun (fixtures CF: 2 < 3; CF1: 0 < 1).
   - **Plainly: this can stop the job after a VM start.** Stage 2b would already be paid for: about 12 to 23 GPU-min of
     the session, CLAIMED. Stage 3 then does not run in that session, and the real-weight test waits for another start
     and another GO.
   - Random-weight stock has matched itself on 0 turns in every measurement so far, so the expected case is NOT
     INFORMATIVE. The chance FAIL needs stock to match itself on 1 or more turns.
3. **One local rehearsal** on the RTX 5070 Ti above the 8 GB cap (section 7).

## 5. The box's own idle auto-shutdown: the answer (step 1)

**Where it is defined:**
- **Live version:** `h200/h100_cloud_init.yaml` lines 20 to 39 hold `/usr/local/sbin/okc-idle-check`, and lines 47 to 56
  the timer (OnBootSec 10 min, then every 5 min). Its values are `IDLE_MIN=20 GRACE_MIN=15 FLAG_MAX_MIN=90` (line 24).
  NOTES.md:699 records that it was applied in place to the live VM (2026-10-27 23:39 UTC) as well as to the file.
- **Creation-time version:** the VM's user data at creation, read from its API record
  (`h200/results/rintv4_p7_i4obsv4_20261101T174647Z_control/api_final_close.stdout`, field `cloud_init_user_data`):
  - `IDLE_MIN=45 GRACE_MIN=60` (its line 19);
  - the flag honoured without an age limit (its line 21);
  - otherwise the same checks (its lines 23 to 33).
- Which version the box runs today is CLAIMED from NOTES.md:699 (live). The fix covers both.
- `h200/devbox_watchdog.sh` is the PC-side watchdog. Its timer stays disabled and was not touched.

**What keeps the box up:** the check powers the VM off unless one of these holds:
- `~/okc_dev/NO_IDLE_SHUTDOWN` exists (live: only while its mtime is < 90 min old; yaml line 27);
- a `~/okc_dev/jobs/*/state` reads queued or running, or a jobs file changed in the last IDLE_MIN (lines 29 to 32);
- a GPU compute process exists at that instant (line 34);
- a tty login exists (line 35);
- it is inside the boot grace (line 36).

**Does a held `/home/okc/okc_dev/run.lock` block it? No.** Neither version reads it; `run.lock` appears nowhere in either
script (MEASURED, `tests/test_idle_guard.py` I0b). With the lock held, the real scripts still power off (I2, both
versions, MEASURED). So in a session of 80+ min:
- from 15 min after boot plus 20 min of jobs-dir quiet (live; 60 + 45 in the creation version), any 5-min check that falls
  on a GPU-free instant stops the VM;
- GPU-free instants occur during stage 2b setup, between arms, during the builds, during fetch waits and between stage 3's
  processes;
- the job writes no jobs file, and SSH commands are not tty logins.

**The fix (`box/idle_guard.sh`; launcher, cleanup and session):**
- **Start:** right after the launcher creates its results dir, it records the flag's prior state, touches the flag, and
  starts a refresher that touches it every 120 s until HARD_END. It refuses to run (exit 2) if this fails.
- **Cleanup:** stops the refresher, leaving the flag fresh for the session's fetch, and starts a detached release 15 min
  later. The early-exit trap also stops the refresher.
- **The session:** one bounded `release` call after the final fetch and before the stop sequence. Release removes the flag
  if this job created it, or restores its prior mtime if it existed; it is idempotent.
- **Why not a fake jobs entry:** the remote_dev worker counts a `running` job dir as a GPU job (`h200/remote_dev.sh`
  `scan()`, lines 399 to 412), and a stale one would keep the box up on every later boot.

**Tested (MEASURED, `tests/test_idle_guard.py` 24/24, exit 0).** Both real check scripts were run with only these
substitutions: the okc_dev path, a stub for `/sbin/shutdown`, and stubs on PATH for `nvidia-smi`, `who` and `logger`. This
PC's real uptime of 70,137 s is past both grace periods.
- With nothing set, the check powers off; with `run.lock` held, it still powers off.
- A GPU process or a fresh flag keeps the box up. A 91-min-old flag does not in the live version, and does in the creation
  version.
- With the guard, a flag aged two hours is refreshed within 2.5 s, and the live check does not power off.
- After stop, the flag is still fresh.
- After release, the flag is removed and the check powers off again.
- A pre-existing flag gets its old mtime back.
- A release while the refresher runs is not undone.
- Source checks cover the launcher and session wiring.

**Not verified:** the box itself (its live script, its clock), and the systemd timer firing on the VM. Those were
substituted by the real script text run locally.

## 6. Tests on the final bytes (MEASURED, `tests/out/`, CPU only, 2026-11-06 07:32-07:36 UTC, one at a time)

| suite | count | exit |
|---|---|---|
| stage 1: `check_patch.py --selftest`; `check_patch.py patch.diff`; `tests/make_tree.sh` on a55ab7d5 | selftest PASS; CLEAN, 245,128 / 409,600 B; applies | 0, 0, 0 |
| `tests/fixtures_cpu.py` (full) | 89/89 | 0 |
| `tests/prove_device_code.py` | IDENTICAL (all six builds) | 0 |
| `tests/dryrun_probe_cpu.py` | OK, 10/10 defects | 0 |
| `tests/test_finalizer.py` | 13/13 | 0 |
| `tests/fixtures_scorer.py` (stage 3) | 53/53 | 0 |
| `tests/fixtures_stage2b.py` | **47/47**: 3 must-pass plus Z0 and Z1 (STAGE 2 PASS with the not-informative label), 42 must-fail, each naming its own finding (incl. CF, CF1, N6f) | 0 |
| `tests/test_stage2b_arm.py` | 10/10 | 0 |
| `tests/dryrun_flow.py` | 28/28 | 0 |
| `tests/test_stop_plan.py` | 18/18 | 0 |
| `tests/test_idle_guard.py` | 24/24 | 0 |
| `bash -n` (8 shell files), `ast.parse` (27 Python files) | no error | 0 |
| local 2b rehearsal (once, NOT a pass) | stopped after arm 1 as designed; one v3 bug found and fixed (section 7) | 20 (job exit; expected STAGE 2 FAIL here) |

**What was fixed during the runs, and why.**
- **One test bug in `test_stop_plan.py` C1.** Before: `c.CONFIRM_END == 1560`, v2's watching end, copied with the test.
  After: `== 5080`, from PREREG v3 section 7 ("watching ends at S+5,080" = fuse 4,840 + 180 + 60), not from the code's
  output.
  - Every ordering in C1 already held.
  - The check stays an exact equality; nothing was weakened.
  - The code was not changed.
- **The rehearsal found one v3 code bug, B3** (the over-broad package-file filter in `box/stage2b_arm.py`; section 7).
  It is fixed, a fixture and a test case were added, and every suite reran on the final bytes.
- **No other test failed, and no bug was found in the patch or the stage 3 probe, scorer or manifests** (all
  byte-identical to v2).

**Not run:**
- shellcheck: not installed.
- ruff on the packet's own Python: not my established check for these files. The patch's Python was checked with pinned
  ruff 0.15.1 in v2, on the same bytes.

## 7. Corrections for T3, the local rehearsal, the CPU check (STAGES.md not edited; re-read at md5 423953bf)


**Earlier corrections that STAGES.md 423953bf now contains:**
- cold against warm startup (job 0118 against 0119 / 0120);
- `PY=python3` in the command;
- the compare command printing counts and failing only on missing ids;
- `_check_ep` measured on CPU and CLAIMED for the H200;
- the `sglang_base_tree.md5` / working-tree overlay gap.

**Still open for T3:**
1. **The box's idle auto-shutdown ignores `run.lock`** (section 5). Any long box session needs the flag or a GPU process.
2. **The spot price is not about $2.20.** It was $1.40/GPU-h at 06:56 UTC and $0.79 at 00:14 UTC (MEASURED, read-only).
3. **The two stage 2 wording questions** (section 4).

**The local 2b rehearsal: run once (Yannic's GO 2026-11-06), NOT a stage 2b pass.** Receipts and the full result are in
`tests/out/local_rehearsal/` (README.md, `rehearsal.log`, `monitor.csv`, `results/`). In short (MEASURED):
- **What ran:** the real code: `flow_main`, the launcher's own stage 2b functions, `cleanup()`, `final_verdicts()` and
  tree lines, the arm driver, the overlay builder, the scorer, the handoff checks and the verdicts. It ran against real
  SGLang in the judge image, with the recipe's flags through a test-only launcher wrapper and a 16 GB container.
- **Base and tree:** the pinned base list passed. The v3 tree fix worked against this PC's real working tree, which
  carries the M0d overlay: 1 extra file removed, 3 originals restored, the exact list, the patch applied, `tree_m0e.md5`
  passed.
- **Setup:** `make_tiny` and `verify_tiny` passed. The overlay of the local judge image's real package plus the patch
  matched the reviewed tree with **0 differences** (CLAIMED for the box's copy of the same image tag).
- **Arm stock_a:**
  - healthy after 127 s, cold;
  - 3 of 3 and 12 of 12 turns of 220 ids;
  - the package proven by the server's own maps (the TreeCore `.so` under the image root);
  - stopped cleanly.
- **The stop:** its gate failed only on the rehearsal's own non-pinned launcher. By design no later arm started:
  teardown, STAGE 2 FAIL, stage 3 NOT RUN, job exit 20, container removed, no GPU process left. That is the real
  failure path, end to end.
- **Not exercised on real SGLang:** stock_b, the patched arm (the overlay on PYTHONPATH in a live server) and the
  agreement step (bug B2 below).
- **Memory:** MemAvailable stayed at or above 20,156 MiB. **GPU memory peaked at 12,489 MiB (about 12.2 GB for the
  server), above the about 9.8 GB the GO named.** No abort was needed.
- **Bugs found:**
  - **B1 (harness, mine):** the constant-extraction regex skipped names with digits. Attempt 1 stopped before any
    container or GPU use. Fixed.
  - **B2 (harness design, mine):** the rehearsal's own deviation trips the production gate, so fail-fast ends it after
    arm 1. A second rehearsal that tolerates only that finding would exercise the patched arm; that needs a new GO.
  - **B3 (v3 code):** `box/stage2b_arm.py` matched any path containing "/sglang/", so it also recorded 276 venv files
    under the image's `/opt/sglang/`. Fixed: package roots and `python|site-packages|dist-packages/sglang/` only. The
    scorer now also fails a server that maps a third sglang package (fixture N6f, arm test A3).
  - **Not a v3 bug:** SGLang leaves two small `/dev/shm` entries under `--ipc=host`. v3 records them (report only), and
    MemAvailable bounds them. I removed them on this PC.
  - **No bug in the patch or the stage 3 files.**

**Local rehearsal 2 (Yannic's GO 2026-11-06, once; NOT a stage 2b pass;** `tests/out/local_rehearsal_2/README.md`**):**
- **The tolerance:** harness-only, exact-match, tested 12/12 before the run. The real gate stops on a wrong package, a
  third sglang package or any second finding.
- **stock_a:** completed again. Package proof: 1 file, the B3 fix holding.
- **stock_b:** killed at 07:52:11 UTC by the harness's own disk abort. `/var/tmp` fell to 1,758 MiB free in about 6 s.
  That abort was the only reason the run stopped.
- **Not reached:** the patched arm and the output match.
- **No v3, patch or stage 3 bug found.** The seal is untouched, and `md5sum -c` passed before and after.
- **Peaks:** GPU 12,488 MiB; host MemAvailable at least 20,071 MiB.
- **The 4.3 GB burst:** not established. stock_a's identical startup used about 0.1 GB, and other writers (T3's database,
  OpenCode's database, a git repack) were active on the same disk.
- **A full run needs** at least about 5.7 GB free at its start, or about 14 GB if each server wrote 4.3 GB. Neither has
  margin at today's 6.0 GB.
- **Per T3: not rerun.**

**The CPU replacement check is not used as support anywhere** (`serving/tools/verification_20261106/cpu_check*.json`).
- Its noise does not track the hardware (iso1024 |bias|, CPU vs H200: L1.r0 1.9e-4 vs 0.034, L59.r6 0.016 vs 0.013).
- No bound, margin or budget figure in PREREG or here relies on it. PREREG section 2 says so.
- v2's own CPU stand-in values in `DESIGN_m0e_selftest.md` (byte-identical to v2) are labelled there as a stand-in, with
  real-weight margins CLAIMED until Part B.

## 8. Budget (PREREG section 7)

**What the job does about caches.**
- All three servers run in one container, one after another.
- stock_a starts **cold**; stock_b reuses its caches (**warm**).
- The patched arm imports from another path but changes nothing in attention, norm or the prefill graph, and on tiny it
  runs stock Marlin. **CLAIMED:** it starts warm.
- No cache survives between sessions.

| row | GPU-min | vs 33.28 left | vs Yannic's 9-12 | 11.72 + row, of 45 | $ at 1.40 (MEASURED 06:56 and 07:31 UTC) | $ at 0.79 (MEASURED 00:14) | $ at 2.20 |
|---|---|---|---|---|---|---|---|
| expected (stock_a cold, two warm) | **21.5 to 24.2** | below, by 9.1 to 11.8 | above, about twice | 33.2 to 35.9 | 0.50 to 0.56 | 0.28 to 0.32 | 0.79 to 0.89 |
| patched cold too | 26.6 to 29.2 | below, by 4.0 to 6.7 | above | 38.3 to 41.0 | 0.62 to 0.68 | 0.35 to 0.39 | 0.97 to 1.07 |
| every arm cold | **31.6 to 34.3** | below to above (by up to 1.0) | about three times | 43.4 to 46.0 | 0.74 to 0.80 | 0.42 to 0.45 | 1.16 to 1.26 |
| bounded worst (all caps, normal stop) | **78.25** | above by 44.97 | above | 89.97 | 1.83 | 1.03 | 2.87 |
| fuse timeout / watching bound | 83.67 / **84.67** | above by 50.39 / 51.39 | above | 95.39 / 96.39 | 1.95 / 1.98 | 1.10 / 1.11 | 3.07 / 3.10 |

**Backed by a test now (MEASURED on CPU):**
- the deadlines, the stop sequence and rows 4 to 5 as arithmetic (`test_stop_plan`);
- `STAGE2B_CAP` = the sum of the launcher's caps;
- no stage 3 after any stage 2b failure (`dryrun_flow`), so a failed stage 2b costs only the failure-path minutes (PREREG
  section 7);
- that the box's idle check cannot cut the session short while the guard runs (`test_idle_guard`);
- the arm mechanics (`test_stage2b_arm`).

**Still CLAIMED:**
- every H200 duration: cold arm 365 to 390 s, derived from MEASURED phases; warm 81 to 87 s and client 1.0 / 1.3 s,
  MEASURED 2026-10-27 with the image of that date;
- the patched arm's cache carry-over;
- setup 94 s and the overlay 45 s;
- stage 3's 400 to 560 s (v2);
- sync 30 s and preflight 10 s;
- the cloud stop latency of 29 s (MEASURED in three sessions; not guaranteed).

**Plainly:**
- the expected 21.5 to 24.2 GPU-min is about twice the 9 to 12 Yannic said yes to, which covered v2 without stage 2b;
- it fits the 33.28 left of the approved 45;
- every arm cold reaches the 33.28;
- the bounded worst case (78.25 to 84.67) is far past both.

No check was cut and no deadline shortened. T3 asks Yannic for the new number. Nothing starts on the box until then.

## 9. Seals (MEASURED, `tools/seal_v3.py`, 2026-11-06 07:37 UTC; both verify with `md5sum -c`)

| file | md5 |
|---|---|
| `PREREG_m0e.md` | 454716ed90c0d987a4d4e290f39772ef |
| `PINS_m0e.md5` (39 lines) | dc2c27b23cb0edc8ee637e4efe488022 |
| `MD5SUMS_m0e` (49 files: all here except REPORT.md, STAGES.log, tests/out/) | 7ea24060c49890ebd3e0c15c9e39ec5b |

- The 06:57 UTC seal (ad0c2101 / 60c72c2d / 4abbf226) was withdrawn.
- The seal tool re-checked:
  - the patch md5 6afbe2f6 and its byte identity with v2;
  - stage 3's files identical to v2's;
  - v1's and v2's seals;
  - the tiny tools at their pinned bytes (`client.py` 9d00f2b1);
  - the reused pins.
- STAGES.md is pinned by its md5 423953bf in PREREG and in the scorer record, not in PINS: the box does not read it.

## 10. Housekeeping

- **Untouched:** v1, v2 and `serving/tools/`. `devbox_watchdog.sh` and its timer were not touched.
- **Read-only actions:**
  - `git show` / `git ls-tree` / `git status`;
  - two read-only spot-price queries.
- **No local GPU:** all tests ran with `CUDA_VISIBLE_DEVICES` empty, and `nvidia-smi` was stubbed in the tests that call it.
- **Work dir:** `/tmp/m0e3_work.tTUwfx` is deleted after this report.

## 11. Remaining unverified

1. **Every H200 duration and the patched arm's cache carry-over** (CLAIMED, section 8). The budget needs Yannic's new
   number.
2. **That `_check_ep` is the first refusal on SM90** (CLAIMED from source). The scorer fails on any other reason.
3. **Condition 2 is expected to be NOT INFORMATIVE**: stock never matched itself on random weights. Stage 2b then passes
   on its other conditions, with the label (Yannic). A chance FAIL from 1 match up stops the job after a VM start
   (section 4).
4. **The idle guard is verified against the real script text locally, not on the box.** Which version the box runs is
   CLAIMED from NOTES.md:699. Both versions are covered.
5. **The patched arm and the agreement step have not run on real SGLang anywhere.** The local rehearsal ran the real
   setup, overlay, one stock arm, the gate, the teardown and the verdicts, then stopped as designed (B2, section 7). On
   the H200, the patched arm, its overlay import in a live server and `_check_ep`'s refusal lines are first seen in stage
   2b itself.
6. **The numerics-only exemption** is Yannic's call.
7. **v2 carries the same tree-base bug** (section 3) if it were ever run.
