# PRE-REGISTRATION: M0e v6 box job, stage 2b (tiny model) then stage 3 (real weights) (written 2026-11-08, `date -u` 11:22 UTC: v5's text of 10:18 UTC plus the fixes for Kimi's narrow re-check of v5; NOT RUN)

**What this is.** One sealed job for one VM session (one start) on one H200, following `serving/tools/STAGES.md`, pinned at md5
423953bf33c22c608fd038c094aba3ed:
- **Stage 2b runs first.** The job stops there if it fails.
- **Stage 3** is the v2 smoke test: bounds, items, order, caps and verdict rules unchanged. Its scorer now also rejects
  records that cannot be real (section 5). This is the first change to the stage 3 scorer since v2.
- **The patch** is `patch.diff`, md5 **6afbe2f6bdd6579f4c71f4873abf3877** (245,128 B), byte-identical to v2's, v3's and
  v4's and v5's (`tools/seal_v6.py` refuses otherwise). Stage 1 passed on these bytes (`serving/m0e_20261105_v2/STAGES.log`,
  T3, 2026-11-05 23:52 UTC; again for v3, v4 and v5 in their own `STAGES.log`).
- **v1, v2, v3, v4 and v5 stay unchanged** and must not be started.
- **What v4 changed against v3:** harness corrections for Sol's review (`serving/m0e_20261105_v3/REVIEW_harness_sol.md`):
  - B1: stage 3 record validation (section 5);
  - B2: stage 2b package proof (section 2, condition 4);
  - B3: idle-flag fallbacks and the live idle-script receipt (section 1);
  - B4: the stop envelope (section 7);
  - B5: the session's container inspection (section 4);
  - Sol's suggestions: the finalizer's preconditions, a separate Docker data root, the symlink branch, one silent `read`.
- **What v5 changed against v4:** the fixes for Kimi's FIX FIRST review
  (`serving/m0e_20261105_v4/REVIEW_harness_kimi.md`). Each has a fixture that failed on v4's code first
  (`tests/out/fail_first/S_*`):
  - Kimi 1: the idle guard's acquisition is transactional (section 1);
  - Kimi 2a and 2b: a process record needs its `pythonpath` key, and the scheduler must map the TreeCore `.so`
    specifically (section 2, condition 4);
  - Kimi 3: a rejected mixed mutant needs a recorded null value (section 5);
  - one absent-versus-null sweep across both scorers, which changed three more sites: stage 3's `items_failed`, and
    stage 2b's tree `image` key and `pythonpath_given` (`tests/out/SWEEP.md` lists every `.get()` site);
  - the path rename v4 -> v5.
- **What v6 changes against v5, and nothing else:** the fixes for Kimi's narrow re-check of v5
  (`serving/m0e_20261105_v5/REVIEW_v5_diff_kimi.md`). Each has a fixture that failed on v5's code first
  (`tests/out/fail_first/S6_*`):
  - Kimi 1: the owner id is read back before the releaser starts. FLAG, STATE and OWNER must be absent or regular
    files, never symlinks (section 1);
  - Kimi 2: a rollback that leaves the guard's state keeps a valid owner and the expiry releaser, which retries
    (section 1);
  - Kimi 3: `pythonpath_given` is checked explicitly: the patched arm records a str equal by realpath to the overlay path,
    a stock arm exactly None (section 2, condition 4);
  - one truthiness sweep across both scorers, which changed five more sites (sections 2 and 5;
    `tests/out/SWEEP.md` part A lists every truthiness test):
    - stage 2b: the overlay's `ok` must be True; `so_image`/`so_overlay` must be dicts; a process's PYTHONPATH must be a
      str or None;
    - stage 3: `natives_freed` must be a list, `update_refusal` a str, and the warm-up's `built` a list;
  - the post-watch wording of section 7 (Kimi's note);
  - the path rename v5 -> v6.

  The operator, the stop plan, the fuse, every deadline and the budget rows are v4's (= v5's).
- **Yannic's decisions, 2026-11-08 ~10:12 UTC (AskUserQuestion, three yes/no questions), as he gave them.** They named
  the **v5** job. **Whether they carry over to this v6 job is PENDING Yannic.** T3 is asking him, and until he answers,
  nothing here authorizes a start of v6.
  1. **GO for ONE H200 start** for stages 2b + 3 of patch 6afbe2f6 with the sealed v5 job. T3 starts it once v5 is
     sealed, a narrow re-check finds nothing to fix, and stage 1 is recorded. Limits: up to 90 GPU-min for this start,
     and the eu-north1 spot price under $3/GPU-h (it was $0.79 at 10:05 UTC). This replaces "33.28 left of 45" as the
     budget line for this start (section 7).
  2. **The numerics-only exemption was GRANTED** for that job, exactly as requested in section 9. Its carry-over to v6 is
     pending with the GO.
  3. **A separate, report-only add-on (the offline qualifier)** will be built by another agent in its own new directory.
     It is NOT part of v5, nor of v6. The operator, stop plan and fuse do not change for it, and nothing here waits for
     it.
- **Before a start of v6, it needs:**
  - Yannic's answer that the GO (and the exemption) carry over to v6;
  - the seal;
  - T3's narrow re-check finding nothing to fix;
  - stage 1 recorded;
  - a fresh price strictly under $3/GPU-h, which the session's price gate enforces in code.
- Seals: `PINS_m0e.md5` and `MD5SUMS_m0e` in this directory, made by `tools/seal_v6.py` only after every test has run on
  the final bytes.

**Labels:** MEASURED = a named record or command. CLAIMED = an estimate, with its basis.

## 1. Order of the job (`box/flow.sh`, run by `box/run_m0e.sh`)

1. **Preflight**, as v2: pins, the a55ab7d5 base list, H200, Docker, image, at least 30 GB free on `/var/tmp`, a fresh
   results dir, the patched tree. The tree is rebuilt from the pinned a55ab7d5 base (section 5). Then the GPU lock.
2. **Stage 2b** (section 2): setup, then the arms stock_a, stock_b and patched. Each arm is gated by the stage 2b scorer,
   and a failed gate ends stage 2b with no later arm. Then the teardown and handoff record, then the stage 2b final scorer.
3. **Stage 3 starts only if** the stage 2b scorer prints `STAGE 2 PASS`, all three arms ran, and the handoff check before
   stage 3 is clean (section 3). Otherwise:
   - no weights are fetched;
   - no stage 3 container starts;
   - there is no warm-up, Part A or Part B;
   - `30_stage3/not_run` holds the reason.
4. **Stage 3**: v2 sections 1 to 6, with section 5's record validation. Its position changes as listed in section 5.
5. **Cleanup**, as v2, covering both containers and the scratch; then **two separate verdicts** (`box/verdicts.py`, section 4).

**The box's own idle auto-shutdown (`box/idle_guard.sh`).** The VM runs `/usr/local/sbin/okc-idle-check` every 5 min
(`h200/h100_cloud_init.yaml` lines 20 to 56).
- **The yaml version** (20 idle min, 15 min grace after boot) was applied in place to the live VM (NOTES.md:699). It
  powers the VM off unless one of these holds:
  - `~/okc_dev/NO_IDLE_SHUTDOWN` is under 90 min old;
  - a `~/okc_dev/jobs/*/state` says queued or running;
  - a GPU compute process exists at that instant;
  - a tty login exists.
- **The creation-time version** (45 / 60, a flag of any age;
  `h200/results/rintv4_p7_i4obsv4_20261101T174647Z_control/api_final_close.stdout`) has the same routes.
- **Neither version reads `run.lock`.** `tests/test_idle_guard.py` runs both real scripts: a held `run.lock` does not stop
  the poweroff (MEASURED).
- **Why this job is exposed:** it runs up to about 76 min with GPU-free gaps (stage 2b setup, arm restarts, builds, fetch
  waits), and it creates no job file.
- **The live script is read, not assumed (v4, B3).** Right after SSH is up, before the sync and the launch, the session
  saves the VM's `/usr/local/sbin/okc-idle-check` into its ops receipts (`vm_idle_check.sh`, `vm_idle_check.json`).
  It goes on only if the script's normalized md5 (trailing blanks and blank end lines dropped) is one of the two known
  versions: yaml `11132f75...` or creation-time `152143b3...` (`box/operator/stop_plan.py` `IDLE_CHECKS`;
  `tests/test_operator_paths.py` recomputes both from their sources). Otherwise it **STOPS** before the sync, with no
  launch, and its cleanup stops the VM. That costs one start (a few billed minutes) by design; no variant is guessed.
- **What the launcher does:**
  - right after creating its results dir, it records the flag's prior state and touches the flag, refreshing it every
    120 s until HARD_END; it refuses to run (exit 2) if that fails;
  - **as part of that acquisition (v4, B3)** the guard starts its own expiry releaser, identity-bound and in its own
    session. Unless that already happened, it hands the flag back at HARD_END + 900 s (the fetch grace), or earlier if
    it gets SIGTERM, which is what a guest shutdown sends. "Hands back" means: removed if this job created it, else its
    prior mtime restored. A later guard's flag is never touched;
  - its cleanup stops the refresher, which leaves the flag fresh for the session's fetch;
  - the early EXIT trap (a tree, base or patch failure before cleanup exists) stops the refresher **and** starts the
    900-s delayed release, as cleanup does (v4, B3);
  - the operator session hands the flag back with one bounded call after the final fetch and before the stop sequence
    (section 7: it ends by S+4,660 and is skipped after it);
  - a detached release 15 min after cleanup does the same if the VM is still up.
- **What v4's tests show (MEASURED, CPU, both real check scripts, a private flag; `tests/test_idle_guard.py` B3a-f):**
  - an early EXIT with a failed operator release, and a launcher killed with its process group: both variants stay up
    through the grace, then power the idle box off, because the guard's own expiry released the flag;
  - a pre-existing flag keeps its prior state;
  - a guest shutdown before the expiry releases the flag.
- **v5: the acquisition itself is transactional (Kimi's v4 review, blocker 1).**
  - **Order:** `start` writes the owner id first. It then starts the expiry releaser and verifies that it is running (up
    to 5 s). Only then does it write the state and touch the flag.
  - **Rollback:** any failure from the first write on rolls the acquisition back at once:
    - a flag this job created is removed, and a pre-existing flag gets its prior mtime back;
    - the refresher and the releaser are stopped. The releaser stays only if the rollback itself could not remove the
      state; it is then the remaining fallback.

    The launcher then refuses (exit 2).
  - **No fetch grace is needed on that path (CLAIMED):** the launcher refuses within seconds of its own start, inside
    both scripts' after-boot grace (15 and 60 min), so the session's fetch of its logs needs no flag.
  - **MEASURED** (`tests/test_idle_guard.py` B3g-k, with no operator release in any case). Each of these exits non-zero
    and leaves no flag, state or releaser; the pre-existing flag keeps its prior mtime:
    - OWNER a directory (Kimi);
    - OWNER on `/dev/full`, ENOSPC (Kimi);
    - a failed state write;
    - a failed pid-file write, with and without a pre-existing flag;
    - a releaser that never starts.

    v4's guard failed five of these six. The failed state write passed on v4 too, because v4 wrote the state first.
    Kimi's own two idle scripts, run unchanged against v5, pass.
- **v6 (Kimi's narrow re-check of v5, findings 1 and 2):**
  - **Before any write,** FLAG, STATE and OWNER must each be absent or a regular file. A symlink, device, FIFO or
    directory refuses the acquisition with nothing written, and a symlink's target is left untouched.
  - **The owner id must read back** before the releaser starts. Only then does this guard own the flag.
  - **`release` works in checked steps:** the flag first (removed, or its prior mtime restored), then STATE, then OWNER.
    It stops at the first failure, so the record and its owner survive.
  - **While this guard's STATE survives a rollback,** abort keeps a valid owner id (rewriting it if needed) and the
    releaser. The releaser retries a failed release every 60 s until it succeeds, or until it no longer owns anything.
    It is stopped only once nothing of this guard is left.
  - **MEASURED** (`tests/test_idle_guard.py`, with no operator release in any case):
    - B3m, Kimi's `/dev/null` owner: refused, nothing left;
    - B3m2, an owner id that does not read back from a regular file: start fails, nothing left;
    - B3o and B3p, a symlinked FLAG or OWNER: refused, and the target is untouched;
    - B3n, control: a failed prior-mtime read after the releaser started is rolled back;
    - B3l, Kimi's partial rollback with the removal fault cleared after the would-be expiry: the owner and the releaser
      survive the rollback, and the releaser's retry then removes FLAG, STATE and OWNER.

    v5's guard failed B3l, B3m, B3m2, B3o and B3p.
  - **Kimi's own rollback script keeps its removal fault permanent,** so no code can remove that flag. On v6 its owner
    and releaser survive and keep retrying, where v5 lost both.
- **Residual, CLAIMED:** a VM powered off hard, without SIGTERM, before any release keeps the flag on `/home`. The
  creation-time version would then honour it on every later boot. The next guard on this VM keeps the stale record and
  its release restores the original state. The live-script receipt above shows which version is live.

## 2. Stage 2b (expectations written from STAGES.md; scorer `box/stage2b_score.py`)

**Container 2b.** Its own container from the judge image (`--gpus all --ipc=host --ulimit memlock=-1`, the flags of
the tiny runs of 2026-10-27), with no PYTHONPATH. The repo is mounted read-only. The tiny model and the overlay live in
`<weight scratch>/stage2b`, which is removed before stage 3.

**Setup:**
- **Tiny model, built fresh on the box:** `python3 serving/tools/tiny_muse/make_tiny.py --out <scratch>/tiny`, then
  `verify_tiny.py`, which must print `verify_tiny: PASS`. The model files' md5s are recorded, and must be unchanged after
  the three arms.
  - **Building on the box is cheaper than uploading:** 11 to 31 s for the write, plus 2 s for the verify (MEASURED, H200,
    session 3 jobs 0089, 0117, 0100). Uploading would mean 3.00 GiB over the PC's uplink while the VM bills (CLAIMED:
    minutes).
  - `~/tiny-muse` is not used; it fails `verify_tiny` (STAGES.md, MEASURED by T3).
- **Tool bytes:** the five tiny_muse tools must have the pinned md5s: `make_tiny.py` a7bb80bd, `st_io.py` 539a6f4b,
  `verify_tiny.py` e816f345, `launch_tiny.sh` 44852ff7, and `client.py` 9d00f2b1 (the uncommitted bytes of another
  thread). The box refuses others (PINS); the scorer checks them again.
- **Overlay** (`box/make_overlay_m0e.py`, the method of `serving/rehearsal_2026-10-30/make_overlay.py`):
  - a copy of the image's installed `python/sglang`, with its bundled `.so` files;
  - this patch applied with `git apply --whitespace=error-all`;
  - every other entry of the image's repo symlinked.

  It refuses unless all of these hold:
  - every file of the reviewed tree (a55ab7d5 + this patch) is byte-identical in the overlay;
  - the overlay adds only `.so` / `_version.py`;
  - its `.so` md5s equal the image's;
  - a fresh interpreter with only PYTHONPATH set imports `sglang` from the overlay, the Rust TreeCore bindings and
    `muse_spark_wgs.admission`.

  `pip install -e` is not used: the Rust `.so` files live only in the image's package (STAGES.md).

**Three servers, each started fresh, in this order: stock_a, stock_b, patched** (`box/stage2b_arm.py`, one call each):
- **Server:** `MODEL=<tiny> PY=python3 bash serving/tools/tiny_muse/launch_tiny.sh`, in its own process session, with cwd
  in its results dir. Stock arms run without PYTHONPATH (the image's package); the patched arm runs with
  `PYTHONPATH=<overlay>/python`.
  - `PY=python3` is used because `python3` is the interpreter v2's box runs use inside this image (MEASURED, gate run).
    `launch_tiny.sh` defaults to `python`, which is not known to exist there.
  - `H200_COMMANDS.md` is stale and not used.
- **Fresh start:** before it starts, port 30000 must be closed and GPU memory at most 1,024 MiB.
- **Health:** `/health_generate` is polled every 2 s; the window is 600 s (section 7). A server that exits first, or is
  not healthy within the window, fails the arm.
- **Clients:** `python3 -I serving/tools/tiny_muse/client.py --concurrency 1 --turns 3 --save-ids ids_c1.json`, then the
  same with `--concurrency 4` and `ids_c4.json`, 60 s each.
- **Package proof, while the server runs:**
  - every file mapped by every process of its session (`/proc/<pid>/maps`), with path and md5;
  - each process's PYTHONPATH (`/proc/<pid>/environ`);
  - the md5 of all 14 files of `manifest/tree_m0e.md5` under both package roots.
- **Stop:** TERM to the process group, KILL after 90 s; then no process of the session may be left, the port must be
  closed and GPU memory back at or under 1,024 MiB.

**PASS needs every one of these (anything else is `STAGE 2 FAIL`, as written, with the findings listed):**

| # | condition | from |
|---|---|---|
| 1 | every arm at both loads: `client.py` exit 0; its own summary says "3 of 3" / "12 of 12 turns ok, 0 bad"; every planned turn line says `tokens 220` and there is no other turn line; the ids file holds exactly the planned turns, each 220 ids in [0, 8192) | STAGES.md stage 2b pass 1 |
| 2 | at each load: identical(patched, stock_a) >= identical(stock_a, stock_b): the patched arm against **the first stock run** (STAGES.md's command). Both counts are recorded, and identical(patched, stock_b) as well, report only. **If stock matched itself on no turn, condition 2 is NOT INFORMATIVE at that load**: neither a pass nor a fail of this condition, never a pass on agreement | STAGES.md 423953bf, pass 2; Yannic 2026-11-06 |
| 3 | the patched log has exactly the two per-layer refusals `[fast-moe] experts@0: stock Marlin (AdmissionRejected: 32 global experts: the self-test needs experts outside the rank)`, exactly one summary `[fast-moe] EP rank 0 of 1: 2 experts layers prepared: 0 fast, 2 stock Marlin (reasons: precondition: 2)`, and no other `[fast-moe]` line. A fast layer is a FAIL to be explained, not a pass. Stock logs have no `[fast-moe]` line | STAGES.md pass 3; the patch source (`admission._check_ep`, `_record`, `_rank_label`) |
| 4 | **package, by file path and md5** (v4 rule a-f below): the stock servers map files only under the image's package, the patched server only under the overlay. The overlay holds tree_m0e.md5's bytes for all 14 patched files. The image holds a55ab7d5's bytes for the 3 modified ones (`environ.py` bd3fb344, `muse_spark_fp4_moe.py` dd41076f, `quantization/muse_spark_nvfp4_moe.py` 760f08d7) and none of the 11 new ones | the brief; Sol B2 and T3's additions; no producer flag is trusted |
| 5 | setup: tools, make_tiny, verify_tiny, the overlay (above); the model unchanged | STAGES.md 2a, 2b |
| 6 | hygiene: each server started fresh and was stopped (above). After the teardown the handoff record is clean: the container is gone, no `sglang.launch_server` / `sglang::` process is alive, GPU memory is at most 1,024 MiB with no compute process, MemAvailable is at least 180,000 MiB, and the stage 2b scratch is gone | the brief; section 3 |

**Condition 4, the package rule (v4, Sol B2; v5, Kimi 2 and the sweep; each part is a package finding when it fails):**
- **(a) Readable evidence.** Every recorded process needs a readable command line, environment and maps. An unreadable
  one proves nothing, so the arm fails closed. **v5 (Kimi 2a):** every process record must carry its `pythonpath` key.
  An absent key is an incomplete record, never the recorded None that (c) allows.
- **(b) Python processes.** In the patched arm, every python process carries exactly the overlay's PYTHONPATH. **v6:** a
  recorded PYTHONPATH must be a str or None (the producer's types); any other type is a finding, not a path to compare.
- **Stock arms:** no process of any kind carries a PYTHONPATH. Any recorded value is a finding, the overlay's included.
- **(c) Renamed SGLang workers** (`sglang::scheduler`, `sglang::detokenizer`). SGLang renames them with setproctitle
  (`scheduler.py:5882`), which overwrites the process's environ area. Their `/proc/<pid>/environ` therefore cannot show
  their environment after the rename. **MEASURED** in the judge image (image id `sha256:8cfc5a72...`, its own
  setproctitle 1.3.7, CPU only, `tests/out/setproctitle_image_probe/`): a spawned child's PYTHONPATH was in its
  `/proc` environ before the rename and gone after it, while its own `os.environ` kept it. So for a renamed worker:
  - None means "not readable after the rename" and is no evidence either way;
  - any other value that is not the arm's expected one is a finding.
- **(d) The scheduler.** There is exactly one `sglang::scheduler`. Its own maps hold the arm's **TreeCore** `.so` (a
  bundled `.so` under `srt/mem_cache/rust_tree_core/` that is in the image's `.so` md5 list) under the arm's root, and
  nothing of the other package. **v5 (Kimi 2b):** v4 accepted any bundled `.so` here.
- **(e) Aggregate equals raw.** The aggregate `mapped_package_files` equals the package files of the processes' own raw
  maps, selected as the producer selects them.
- **(f) Library hashes.** Every mapped bundled `.so` has the image's md5, in both arms.
- **(g) Complete records (v5 sweep).** Every `tree_m0e_files` entry carries its `image` md5 key; absent would read as
  "the image lacks the new file". Every arm record carries its `pythonpath_given` key; absent would read as stock's None.
  The producer always writes both. **v6 (Kimi 3):** `pythonpath_given` is judged explicitly, never by truthiness: on the
  patched arm a str whose realpath is the overlay's path, on a stock arm exactly None. False, "", a list or any other
  value is a finding.
- **Setup records (v6 sweep).** The overlay record's `ok` must be exactly True, and `so_image` / `so_overlay` must be
  equal, non-empty `{path: md5}` dicts (`make_overlay_m0e.py` writes a bool and dicts).

**What each piece proves, and what it doesn't:**
- **On the H200, (d) together with condition 3 is the proof that the patched Python ran in the scheduler.**
  - (d) shows that the scheduler process mapped the overlay's TreeCore `.so`, so it imported `sglang` from the overlay.
  - Condition 3's `_check_ep` refusal lines and summary line can only come from the patched code running there.
- **(b) shows** that the launcher and the resource tracker got the overlay's path.
- **(c) does not show** the renamed workers' environment.
- **The detokenizer maps no package file in either arm** (rehearsal 3, MEASURED). Nothing records which package it
  imported, and nothing here claims it. The patched code runs in the scheduler.
- **(d) assumes one scheduler** (stage 2b is TP1, DP1); another layout needs this rule revisited.

**Condition 2 on random weights: what it can and cannot show.**
- **The rule (STAGES.md 423953bf):** patched against the first stock run, at least stock against stock, never a bare
  bit-identity bar. "If stock matches itself on no turn, this rule gives no evidence; report it as not informative, never
  as a pass on agreement."
- **What was measured** (MEASURED): random-weight stock matched itself on **0 of 3** turns at c=1 and **0 of 12** at c=4
  (RTX 5070 Ti, `serving/tools/verification_20261106/arms`, and again in local rehearsal 3), and on **0 of 80** on the
  H200 (`h200/results/serving_rehearsal/det/summary_det.json`, image vs image, shard2). The cause is not established.
  **The expected case is therefore 0 >= 0: condition 2 NOT INFORMATIVE at both loads.**
- **No stage 2b verdict is agreement evidence.** The score record, `SUMMARY_2b.md` and `VERDICTS.md` always carry both
  counts, the per-load status, and the line "Stage 2b is not agreement evidence". Real output agreement is first
  evidenced at stage 4.
- **A chance failure stays a failure.** If stock matches itself on at least one turn, and a patched arm that behaves like
  a third stock server matches stock_a on fewer, the rule text gives FAIL. It goes to Yannic as written.
- **Decided by Yannic, 2026-11-06 (AskUserQuestion), each as recommended:**
  1. **Stage 2b may PASS on its other conditions** (220 tokens, the correct package, the log counts) while condition 2 is
     NOT INFORMATIVE. The label stays on the verdict: "STAGE 2 PASS (output match: not informative; not agreement
     evidence)". The verdict logic gives condition 2 no finding in that case. Fixtures Z0 and Z1 assert the verdict itself.
  2. **NOT INFORMATIVE is exactly 0 stock self-matches.** From 1 match up, patched below stock is **FAIL as written, even
     by chance**, and goes to Yannic with no rerun (fixtures CF and CF1). **This can stop the job after the VM has started
     and stage 2b has been paid for:** stage 3 then does not run in that session.
  3. **Local rehearsals of stage 2b on the RTX 5070 Ti**, each GO'd once by Yannic. None is a stage 2b pass, and none is
     recorded in STAGES.log (receipts: `serving/m0e_20261105_v3/tests/out/local_rehearsal*/`):
     - rehearsal 1 found v3's over-broad package filter, fixed in v3's reseal;
     - rehearsal 2 stopped on its own disk abort in stock_b;
     - rehearsal 3 ran all three arms.

**Local rehearsal 3 (2026-11-06 08:07 to 08:11 UTC; v3's code; RTX 5070 Ti with local deviations: a launcher wrapper
with `--mem-fraction-static 0.6` and the card's flags, a 16 GB container, the Triton fused-op backend): local-only
evidence.** It is no H200 evidence and no stage 2b pass.
- **What it shows (MEASURED, `serving/m0e_20261105_v3/tests/out/local_rehearsal_3/README.md`):**
  - **The full stage 2b flow ran:**
    - setup and the three arms;
    - the teardown and the final scorer;
    - stage 3 NOT RUN with no fetch, job exit 20, cleanup verified.
  - **Every arm served** 3 of 3 turns at c=1 and 12 of 12 at c=4, each of 220 ids.
  - **The verdict and its 6 findings were exactly those predicted beforehand:**
    - "STAGE 2 FAIL (output match: not informative; not agreement evidence)";
    - the local launcher wrapper on all 3 arms;
    - the patched arm's missing summary line and its 0 of 2 `_check_ep` refusals;
    - MemAvailable below 180,000 MiB.
  - **Output match:** stock vs stock 0 of 3 and 0 of 12, so not informative at both loads.
  - **Package:**
    - the patched scheduler mapped the overlay's TreeCore `.so`, md5 f9ad0301, equal to the image's;
    - the stock schedulers mapped the image's;
    - the patched python processes carried the overlay's PYTHONPATH;
    - the renamed workers read None in both arms.
  - **v4's rule a-f rescored these real receipts with no package finding**, the same as v3's scorer on the same copy
    (`serving/m0e_20261105_v4/tests/out/rescore_rehearsal3/comparison.md`).
  - **v6's scorer rescored them on a copy too (2026-11-08):** its findings equal v5's, and without the copy-path findings they
    equal the original records, with no package finding (`tests/out/rescore_rehearsal3/rescore.json`).
  - **v5's scorer rescored them again on a copy (2026-11-08), with no new finding** (`tests/out/rescore_rehearsal3/rescore.json`):
    - its findings equal v4's on the same copy;
    - without the 6 copy-path client findings, they equal the original records exactly;
    - there is no package finding;
    - every process carries its `pythonpath` key, and each scheduler maps its arm's TreeCore `.so`.
  - **The patched arm started warm,** healthy after 21 s against stock_a's 141 s cold, despite its other package path.
- **What it does not show:**
  - **Anything that needs SM90.** On this card `_fast_moe_may_run()` is false, so no `[fast-moe]` line was printed.
    Condition 3 and the patched half of the H200 proof above were not exercised.
  - **Any H200 duration.** 141 s cold, 23 s and 21 s warm are this card's numbers with local flags; they do not enter
    section 7.
  - **That the patched arm starts warm on the H200.** It supports the cache assumption in section 7; it does not
    establish it.
  - **The rest of the job:** the operator session, the idle guard on the box, the stop plan and stage 3 did not run.

**Not used as evidence anywhere in this plan:**
- the staged-rules thread's CPU replacement check (`serving/tools/verification_20261106/cpu_check*.json`). Its noise does
  not track the hardware (iso1024 |bias| CPU vs H200: L1.r0 1.9e-4 vs 0.034; L59.r6 0.016 vs 0.013), so it supports no
  bound or margin;
- the local rehearsals, beyond what is stated above.

## 3. The handoff from stage 2b to stage 3 (what a left-behind server could change)

| channel | how it is closed | asserted where |
|---|---|---|
| processes | every server is stopped by its arm (session empty); container 2b is removed | arm records; `handoff.json` (no `sglang.launch_server` / `sglang::` process on the host) |
| GPU memory | each arm waits until GPU memory is at most 1,024 MiB | arm records; `handoff.json` and, again right before stage 3, `30_stage3/handoff.json` (`--require-clean`): at most 1,024 MiB and no compute process |
| host memory | the tiny server allocates hierarchical KV host pools of 74.07 + 59.25 GB (MEASURED, session 3 job 0118) | MemAvailable at least 180,000 MiB; the box had 199,095 MiB available before the gate run (MEASURED, gate host_memory.log) |
| caches | stage 3 runs in a **new** container, so 2b's compile caches stay in the removed container. M0e builds nothing in 2b: `_check_ep` refuses before any build (patch source) | before the warm-up and before any fetch, torch's extension build root in the fresh stage 3 container (`get_default_build_root()`, where M0e's `load_inline` builds) must hold no `sgl_msfm_m0d_*` directory, and the check must complete (`30_stage3/m0e_build_dirs_before_warm.txt`); else stage 3 is not run (exit 21). v2's scorer still requires the warm-up's 2 builds |
| disk | the tiny model and the overlay are removed with the stage 2b scratch | `handoff.json`; at least 25 GB free before the fetch (v2's rule) |
| `/dev/shm` (`--ipc=host`) | new entries since the snapshot are recorded | report only: they hold host memory, which the MemAvailable check bounds, and cannot change numerics |

## 4. Verdicts (two, kept apart; `box/verdicts.py` writes `VERDICTS.md` and `verdicts.json`)

| stage 2b | stage 3 | job exit |
|---|---|---|
| STAGE 2 FAIL, or no record | NOT RUN (no fetch, no Part A or B) | **20** |
| STAGE 2 PASS | NOT RUN: the handoff checks or the free-space check refused | 21 |
| STAGE 2 PASS | v2's verdict: PASS (smoke) 0, FAIL 1, INCOMPLETE 3, FETCH FAILED CLOSED 4, NOT SEPARABLE 5, INVALID 7 | that code |
| STAGE 2 FAIL | stage 3 records present anyway | 7 (INVALID) |
| any | a stage 3 record that contradicts its scorer's exit code | 7 (INVALID) |

- Other exits, as v2: 2 = preflight refused; 143 = signal; 6 = cleanup not verified. Cleanup now also asks the daemon
  about container 2b.
- **The session keeps the launcher's verdict (v4, B5).**
  - **What the cleanup inspection checks:**
    - the receipt's container must be one the launcher recorded in `batch_env.txt`: `container_2b`, or `container` when
      stage 3 ran;
    - both names follow the launcher's exact scheme, `m0e2b_<pid>_<epoch>` and `m0e_<pid>_<epoch>`, with no wider
      pattern;
    - the daemon must report each recorded container gone.
  - **What this keeps:** a stage 2b negative stays exit 20, apart from an operator error (90). MEASURED with a
    real-shaped stage-2b-only receipt and a stub daemon (`tests/test_operator_paths.py` B5a-f).
- Stage 3's verdict table and the 13.9 % reading of a smoke PASS are v2's. Section 5 says where the new validation
  rules fall in it.

## 5. Stage 3: v2's rules, and what moved around them

**Byte-identical to v2** (MEASURED; `tools/seal_v6.py` refuses otherwise):
- `patch.diff`, `box/m0e_probe.py`;
- `manifest/items.json`, `fetch_plan.json`, `tree_m0e.md5`;
- `offline/qualify_offline.py`, `DESIGN_m0e_selftest.md`, `PR_DESCRIPTION.md`.

**Changed since v2 (first in v4; the scorer again in v5 and v6), rules kept:** `box/m0e_score.py` and `tools/finalize_bounds.py`.
`tools/seal_v6.py` refuses unless the following are AST-identical to v2's:
- the scorer's production constants: the patch and CUDA identities, R, MAIN_BOUNDS, MIXED_BOUND, the required defects
  and their statistics, the mutants, hook widths, launch sequence, defines, families, verdict codes and order;
- the finalizer's `finalize`, `new_file_text` and `blob_id`.

Bounds, items, calibration order, caps (warm 420 s, Part A 240 s, Part B 420 s), the fetch plan and the verdict table are
v2's PREREG sections 1 to 6 (md5 18c20788499d38620b383c73be8a4644). No bound, gate, item or order changes.

**Stage 3 record validation (v4, Sol B1 and suggestions; tests `tests/fixtures_scorer.py` V1-V8d):**
- **Impossible statistics are INVALID.** Excess (`selftest.block_stats`: the L2 of non-negative overshoots over a
  positive reference norm) and the mixed statistic (`selftest.mixed_statistic`: a norm over positive route weight times
  sqrt(H)) cannot be negative. A negative value is an impossible record, INVALID wherever it appears:
  - a clean block, in the warm-up or in Part A or B;
  - either statistic of a defect record;
  - a mixed clean or mutant value.
- **Excess detection is one-sided:** detected iff value >= bound, as the gate's `excess < bound`. Only bias, a signed
  statistic, uses its absolute value, in Part A's D and in Part B's detection.
- **Both statistics on every defect record.** The probe records both (`m0e_probe.py:254`), so a missing or nonfinite
  unselected statistic is INVALID.
- **The completed inventory must equal the planned one.** A tag in `items_done` that is not planned is an unplanned item,
  INCOMPLETE (v2's verdict table).
- **Mixed-mutant witness:** a mutant counts as rejected only if its value is recorded as null and its witness is
  exactly "AdmissionRejected: mixed routes: " plus one of `selftest.mixed_statistic`'s three messages (the runner raises
  none). Any other witness, or a witness beside a value, is INVALID. **v5 (Kimi 3):** the value key must be present. An
  absent value beside a valid witness is INVALID, because `m0e_probe.py:307` always writes the null.
- **v6 sweep:** the hook's `natives_freed` must be a list (V11a) and its `update_refusal` a str holding the refusal (V11b),
  else FAIL (the hook check). The warm-up's `built` must be a list of the two builds (V11c), else INCOMPLETE. These are
  the probe's types (`m0e_probe.py:332-334, :385`); in v5, a dict, a list or a 2-character string stood in for them.
- **v5 sweep:** a Part A or Part B stage record without its `items_failed` list is INCOMPLETE. The probe always writes it
  (`m0e_probe.py:431`); v4 read an absent list as "no failures".

**Finalizer preconditions (v4, Sol's suggestion; `tests/test_finalizer.py` F1, F2):**
- `finalize_bounds.py` now requires `--results <stage 3 results dir>`.
- **It refuses unless both bounds are finite and greater than 0.**
- **It refuses unless the run is a verified stage 3 PASS,** which means all three of:
  1. the artifact's bytes are exactly that run's `10_part_a/small_bounds.json`;
  2. the run's own `summary.json` says PASS, exit 0;
  3. this packet's sealed scorer (`m0e_score.py final`), rerun on a private copy of the results, also returns PASS.
- Hash equality alone is not that evidence.

**Launcher-level changes, none of them a stage 3 rule:**
1. **Tree base fix** (v3; also present in v2, never run there). The session syncs `serving/sglang`'s working tree, which
   still carries the M0d overlay:
   - `environ.py`, `muse_spark_fp4_moe.py` and `quantization/muse_spark_nvfp4_moe.py` are modified;
   - `moe/muse_spark_fast_moe.py` is added.

   The launcher:
   - restores the three a55ab7d5 originals (`manifest/base_a55ab7d5/`, blob ids equal to the patch's `index` lines);
   - removes every file a55ab7d5 does not have;
   - recreates its one symlink. **v4:** an existing symlink with a wrong target is replaced too
     (`tests/test_operator_paths.py` L2);
   - requires the exact a55ab7d5 file list (`manifest/a55ab7d5_files.txt`, 5,530 entries) before `git apply`.
2. **Window:** stage 3 gets `min(its start + 960 s, HARD_END)`, as v2's launch + 960 s.
3. **Order:** inside stage 3, the container and its CUDA check come before the fetcher and the NVML sampler, so the M0e
   build-cache check runs before any byte is fetched. The fetch still overlaps the warm-up.
4. **v4:** `stop_fetcher` reads a missing pid file silently. v3 printed one stray "No such file" line when stage 3 never
   started a fetcher; it was harmless (L1).
5. **v4, the operator's remote preflight:** if Docker's data root is on a filesystem none of the other checks covers, it
   needs at least 5 GiB free. That is a chosen floor, the same as the repo and `/tmp`, not a measured need of this job
   (P1). The other floors are unchanged: 50 GB on `/var/tmp`, and the launcher's 30 / 25 GB.

## 6. Data

- The tiny model has random weights and lives only in the stage 2b scratch.
- Real weights live only in `/var/tmp/m0e_weights_*`, as v2. No weight or scale value, and no digest of one, is recorded.
- The ids files hold token ids of random-weight outputs.
- The live idle-script receipt is a copy of a system script (no secret).

## 7. Time and budget (three numbers kept apart)

**Per-arm basis (H200 receipts only; the local rehearsals' times are this PC's card and do not enter here):**

| fact | value | label |
|---|---|---|
| cold tiny server, H200, judge image, same flags | prefill CUDA-graph capture 280.41 s, decode capture 6.95 s; not healthy when its 361-s wait ended (still allocating the host KV pools) | MEASURED, `h200/results/dev_20261027/session3/jobs/0118-srv-serve3/log` |
| warm tiny server, same container, minutes later | prefill capture 7.83 s, decode 0.88 s; healthy after 87 s | MEASURED, job 0119 |
| warm again | healthy after 81 s; client c=1 3 turns in 1.0 s, c=4 12 turns in 1.3 s | MEASURED, job 0120 |
| cold time to healthy | 365 to 390 s: 87 + (280.41 - 7.83) + (6.95 - 0.88) = 366 s by phases; 0118's timestamps extrapolated to the end of its host pool allocation give about 380 to 390 s | CLAIMED, derived from the MEASURED phases |
| STAGES.md's "healthy after more than 6 min" | the cold case only | correction for T3 (REPORT) |

**What this job does about caches.** All three servers run in one container, one after another. Arm stock_a starts cold
and writes the compile and JIT caches inside the container; stock_b reuses them, as 0119 reused 0118's. The patched arm
imports its package from another path (the overlay), with 14 changed files, none in attention, norm, sampling or the
prefill graph pieces. On tiny it runs stock Marlin.
- **Assumption (CLAIMED, not measured on the H200):** the Inductor, Triton and JIT caches key on generated code and graph
  structure, not on package paths, so the patched arm starts warm.
- If they key on paths, the patched arm starts cold; the second row below covers that.
- Local rehearsal 3 started its patched arm warm on the RTX 5070 Ti (21 s against 141 s cold, MEASURED there). That
  supports the assumption; it does not establish it for the H200.
- Nothing carries caches between sessions: the container is new, so stock_a is always cold.

**Expected stage 2b: about 743 s = 12.4 min (CLAIMED):**

| step | seconds |
|---|---|
| setup | 94: container 5, package probe 2, make_tiny 34, verify 2, model md5 6, overlay 45 |
| stock_a, cold | 413: health 390, clients 5, proof 3, stop 15 |
| stock_b, warm | 110: health 87, clients 5, proof 3, stop 15 |
| patched, warm | 110 |
| teardown, handoff, scorer | 16 |

**Session, counted from S** (the price-gate epoch):
- start to SSH: 63 s (MEASURED, gate start 2);
- sync, verify, pins and preflight: 30 s (CLAIMED; 12 s on the gate, MEASURED);
- launcher preflight and tree: 10 s (CLAIMED);
- stage 2b, as above;
- stage 3: 400 to 560 s (v2's CLAIMED estimate);
- fetch-back and stop: 46 s (MEASURED, gate start 2, which had no idle-flag release);
- v4's two extra SSH calls, the idle-script receipt and the release: about 4 s (CLAIMED, about 2 s each).

GPU-minutes are the arithmetic of the CLAIMED durations above (the arithmetic is MEASURED; the durations are not). Prices
are MEASURED spot quotes of eu-north1: 1.40 / GPU-h at 2026-11-06 06:56 and 07:31 UTC, 0.79 at 00:14 UTC; 2.20 is the
brief's figure.

| row | formula (s) | GPU-min | vs Yannic's 90 for this start (2026-11-08) | vs 33.28 left | vs Yannic's 9-12 (v2 without 2b) | 11.72 + row, of 45 | $ at 1.40 | $ at 0.79 | $ at 2.20 |
|---|---|---|---|---|---|---|---|---|---|
| **expected**: stock_a cold, stock_b and patched warm | (63+30+10+743+[400,560]+46+4)/60 | **21.60 to 24.27** | below, by 68.40 to 65.73 | below, by 11.68 to 9.01 | **above**, about twice | 33.32 to 35.99 | 0.50 to 0.57 | 0.28 to 0.32 | 0.79 to 0.89 |
| patched cold too (the cache assumption fails) | expected + 303 | 26.65 to 29.32 | below, by 63.35 to 60.68 | below, by 6.63 to 3.96 | above | 38.37 to 41.04 | 0.62 to 0.68 | 0.35 to 0.39 | 0.98 to 1.07 |
| **every arm cold** | expected + 606 | **31.70 to 34.37** | below, by 58.30 to 55.63 | below by 1.58 to **above by 1.09** | above, about three times | 43.42 to 46.09 | 0.74 to 0.80 | 0.42 to 0.45 | 1.16 to 1.26 |
| **bounded, a**: every stage 2b step at its cap, stage 3 to its hard end, stop attempt 1 succeeds in the measured 29 s, one 5-s status read | (4660+1+29+5)/60 | **78.25** | **below, by 11.75** | **above, by 44.97** | above | 89.97 | 1.83 | 1.03 | 2.87 |
| b: attempt 2 succeeds | (4790+29+5)/60 | 80.40 | below, by 9.60 | above, by 47.12 | above | 92.12 | 1.88 | 1.06 | 2.95 |
| c: the fuse's stop succeeds | (4840+29)/60 | 81.15 | below, by 8.85 | above, by 47.87 | above | 92.87 | 1.89 | 1.07 | 2.98 |
| d: the fuse's stop runs to its timeout | (4840+180)/60 | 83.67 | below, by 6.33 | above, by 50.39 | above | 95.39 | 1.95 | 1.10 | 3.07 |
| e: the session stops watching (`STOP_NOT_CONFIRMED` after that) | 5080/60 | **84.67** | **below, by 5.33** | above, by 51.39 | above | 96.39 | 1.98 | 1.11 | 3.10 |

- **Yannic's decision, 2026-11-08 ~10:12 UTC (AskUserQuestion), as given (it names the v5 job; its carry-over to v6 is
  PENDING Yannic):** "GO for ONE H200 start for stages 2b + 3 of
  patch 6afbe2f6 with the sealed v5 job. T3 starts it once v5 is sealed, a narrow re-check finds nothing to fix, and stage
  1 is recorded. Limits: up to 90 GPU-min for this start, and the eu-north1 spot price under $3/GPU-h (it was $0.79 at
  10:05 UTC)." **This replaces "33.28 left of 45" as the budget line for this start.** The 33.28 and 9-12 columns stay as
  the history of the earlier allowances.
- **Against the 90 (the arithmetic is MEASURED, the durations CLAIMED):** every row is below it.
  - expected: 21.60 to 24.27;
  - every arm cold: 31.70 to 34.37;
  - the session stops watching (row e) at S+5,080: 84.67, below by 5.33;
  - **the session's last command (v6, Kimi's note):** after the watch, up to three local commands may each take their
    default 30 s: the fuse disarm (only when STOPPED was observed) and two systemd timer checks (`session.py` cleanup).
    They end by S+5,080 + 90 = S+5,170 at most, 86.17 min (arithmetic). **MEASURED:** Kimi's audit with hanging
    commands ended at S+5,169.2 = 86.153 min, and the same script on v6 gives the same (`tests/out/kimi_scripts/on_v6/`).
    That is below 90, by 3.85.
  - **These three are PC-side commands, not VM work.** When they run, the VM is already STOPPED, or
    `STOP_NOT_CONFIRMED` was declared.
- **Both limits are enforced in code already; no bound was widened and none is added in v5 or v6:**
  - **The 90 GPU-min:** the session's absolute deadlines (`box/operator/stop_plan.py`: `CONFIRM_END` = S+5,080) and the
    independent systemd-user fuse, armed before the start (S+4,840, stop timeout 180 s), end every stop and status
    command by 84.67 GPU-min (B4; `tests/test_stop_plan.py`). The session's last local command ends by 86.17 at most
    (86.153 measured), above.
  - **The price:** `box/operator/session.py:207-213` refuses the start unless there is exactly one eu-north1 `gpu-h200-sxm`
    quote, finite, in USD per GPU hour, with 0 <= price < 3. It must be used within 20 s (`:225`).
  - **Not bounded from our side:** a cloud that never honours a stop. Then `STOP_NOT_CONFIRMED`, and Yannic stops the VM
    from the Nebius console.
- **v5 and v6 change no deadline, cap or duration:** `stop_plan.py` and `remote_preflight.sh` are v4's bytes, and
  `session.py` differs only in its two launcher-path lines. The rows are v4's.
- **The report-only offline qualifier add-on** (Yannic's decision 3) is not part of v5. It changes nothing in this
  section.
- **No check was cut and no deadline shortened to fit.**
- **v4 makes rows a and e enforced bounds on our own commands (B4), not on the cloud:**
  - the idle-flag release now fits inside the recovery deadline, so attempt 1 starts by S+4,661 even when the release
    times out;
  - no session stop starts at or after S+4,835, and no status read runs past S+5,080, also on a late entry.
  - **MEASURED** on fake clocks with the enclosing cleanup (`tests/test_stop_plan.py` C10-C13, F10-F12):
    - v3 started attempt 1 at S+4,680.2 in Sol's case;
    - v4 starts it at S+4,660.0.
- **What a test now backs (MEASURED on CPU, 2026-11-06):**
  - the deadline arithmetic, the stop sequence and the envelope rows, through the enclosing cleanup (`tests/test_stop_plan.py`);
  - `STAGE2B_CAP` = the launcher's step-cap sum (C3);
  - that no stage 3 step starts after any stage 2b failure (`tests/dryrun_flow.py`);
  - that the box's idle check cannot stop the job while the guard runs, and that the flag comes back on the early-exit,
    killed-launcher and shutdown paths (`tests/test_idle_guard.py`);
  - the arm driver's mechanics with the real `client.py` (`tests/test_stage2b_arm.py`).
- **Still CLAIMED:**
  - every H200 duration: cold 365 to 390 s, derived; warm 81 to 87 s and the client times, MEASURED on 2026-10-27 with the
    image of that date;
  - the patched arm's cache carry-over on the H200;
  - setup and overlay times;
  - stage 3's 400 to 560 s;
  - sync and preflight, and the two new SSH calls;
  - that a cloud stop takes the 29 s measured in three sessions.

**Stage 2b step caps (CLAIMED; their sum is `STAGE2B_CAP` = 3,520 s, which `tests/test_stop_plan.py` recomputes from the
launcher):**
- setup 650: snapshot 20, container 120, probe 30, make_tiny 120, verify 60, model md5 60, overlay 240;
- each arm 840 inside the driver (health 600, two clients 60 each, proof 30, stop 90), plus a 20-s outer KILL margin and
  a 20-s gate;
- teardown and handoff 200;
- final scorer 30.

The health window is about 1.5x the cold estimate. An arm that runs past its cap fails as written.

**Deadlines, from S** (`box/operator/stop_plan.py`; v2's offsets after the box hard end, moved out by `STAGE2B_CAP`):
- launch by S+300; the idle-script receipt, like every pre-launch step, by S+290;
- box hard end S+4,570;
- polls until S+4,600;
- recovery by S+4,660. v4: its retries end by S+4,640. The one idle-flag release (at most 20 s) is clipped to end by
  S+4,660, and skipped at or after it, when the box's own expiry releaser hands the flag back;
- stop attempt 1 by S+4,661 (120 s);
- attempt 2 by S+4,790, cut at S+4,835; no session stop command at or after S+4,835, also on entry;
- fuse at S+4,840 (stop 180 s, then status 60 s);
- watching ends at S+5,080, absolute, also on a late entry.

If the VM is not STOPPED by then: `STOP_NOT_CONFIRMED`, and Yannic stops it from the Nebius console. A cloud that never
honours a stop has no bound from our side.

**Cheaper failure paths (CLAIMED):**
- the live idle script is neither known version: the session stops before the sync, about 2 to 3 GPU-min;
- setup refused, e.g. the overlay differs from a55ab7d5: about 4.3 GPU-min;
- stock_a never healthy: about 14.5;
- a failed stock_b or patched arm: in between.

## 8. Pins

`PINS_m0e.md5` lists every input the launcher reads:
- this prereg and the patch;
- `box/run_m0e.sh`, `flow.sh`, `detached.sh`;
- the stage 2b scripts (`stage2b_arm.py`, `make_overlay_m0e.py`, `stage2b_score.py`, `stage2b_handoff.py`, `verdicts.py`)
  and the idle guard (`idle_guard.sh`);
- the stage 3 probe (v2's bytes) and scorer;
- the operator `session.py` and `stop_plan.py`;
- the finalizer;
- the manifests: items, fetch plan, tree, the a55ab7d5 file list, symlinks, base originals and their md5s;
- the five tiny_muse tools;
- the nine reused pinned files of v2.

`MD5SUMS_m0e` covers this directory except `REPORT.md`, `STAGES.log` and `tests/out/`. The operator files outside PINS
(`remote_preflight.sh`, `host_memory.sh`, `check_pins.template.sh`) are covered by MD5SUMS, and `check_pins.sh` compares
the ops copies with them.

## 9. Exemption: numerics only (GRANTED by Yannic for the v5 job, 2026-11-08 ~10:12 UTC; carry-over to v6 PENDING Yannic)

**Requested (v4's text, unchanged), and now granted:** that the standing rules for timing work are not applied to this job:
- renamed A/A;
- balanced arm order;
- the P4 clock gate;
- the per-kernel nsys pass on both arms.

**Yannic's decision, 2026-11-08 ~10:12 UTC (AskUserQuestion), as given:** "Numerics-only exemption (section 9): GRANTED
for this job, exactly as requested there (renamed A/A, balanced arm order, P4 clock gate, per-kernel nsys pass not
applied)." It was given for the v5 job and covers nothing beyond these four rules. **Whether it carries over to this v6
job is pending Yannic, together with the GO** (header).

**Basis (CLAIMED):**
- **Neither stage makes a timing, speed or performance claim,** and no verdict compares durations.
- **Stage 2b has stock controls, for output comparison only.** Two stock servers (stock_a, stock_b) are the controls of
  condition 2. The fixed order stock_a, stock_b, patched is part of that condition's definition (patched against the
  first stock run, STAGES.md), not a timing design. Its other conditions are token counts, package identity and log
  lines, none of which depends on clocks or order.
- **Stage 3 has no second arm.** Its verdicts are bit-level and statistical numerics on one GPU from deterministic builds
  (`-DOKC_DET=1`).
- **Seconds are diagnostics.** Admission seconds, phase times, and health and startup seconds are budget diagnostics,
  compared with nothing and never a verdict input.
- **An nsys pass** would spend box minutes without informing any verdict.
