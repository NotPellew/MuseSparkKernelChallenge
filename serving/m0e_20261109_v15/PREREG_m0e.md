# PRE-REGISTRATION: M0e v15 box job, stage 2b (tiny model) then stage 3 (real weights) on the one-build patch 8c74d628 with the restored self-test calls (written 2026-11-09, `date -u` 11:46 UTC: v14 fixed for Sol's re-check of v14, serving/m0e_20261109_v14/REVIEW_v14_sol.md; the patch unchanged; NOT RUN)

**What this is.** One sealed job for one VM session (one start) on one H200, following `serving/tools/STAGES.md`, pinned at md5
423953bf33c22c608fd038c094aba3ed:
- **Stage 2b runs first.** The job stops there if it fails.
- **Stage 3** is the v2 smoke test's Part B on the one-build patch (section 5): at least 20 held-out (layer, rank)
  items, no false fallback, every planted defect caught, no crash or nonfinite output (STAGES.md stage 3), with v2's
  main-build defects and bounds (0.130 / 2.70e-3) and mixed bound (2^-4) unchanged. Each item runs the iso1024 batch
  twice, as the patch's self-test does: as 32 runner calls of 32 rows (`t32`), then as one call (`main`); both runs and
  their planted defects are judged by the main bounds. There is no Part A and no finalizer (v13). Its scorer rejects
  records that cannot be real (section 5); v7 made that a strict schema check at load.
- **The patch** is `patch.diff`, md5 **8c74d628c594bf6cc44854312005b360** (156,623 B, sha256
  `c50d52cc14a45f87e28ca948c088f8136808250d13f01252ad8983bdc52b339b`), byte-identical to
  `serving/m0e_reshape_20261109_v4/patch.diff` (`tools/seal_v15.py` refuses otherwise). These are the scored bytes: no
  pre-run / finalized pair. Assembled CUDA sha256 `b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9`,
  extension-name tag `738f2613`. **Stage 1 on these bytes is T3's to record** (STAGES.md: new bytes restart at stage 1);
  T3 checked CLEAN and the apply to a55ab7d5 at 09:27 UTC, and this packet's own stage 1 commands passed (REPORT).
- **v1 to v14 stay unchanged** and must not be started.
- **What v15 changes against v14: the fix round for Sol's re-check of v14** (`serving/m0e_20261109_v14/REVIEW_v14_sol.md`,
  FIX FIRST, two findings, each a way a REPORT-ONLY addition could still move a verdict; section 10). The patch, its
  identities, both verdicts' rules and every deadline are v14's.
  - **Finding 1, decode rows:** they leave Part B. `part_b_item` no longer calls `decode_rows`. A separate `decode` probe
    stage, run as its own process after Part B's process has exited and its records and exit code are saved, observes them
    and writes only `25_decode/` (section 10.1). Part B's item records are strict again (v13's `load` / `load_items`, no
    `REPORT_ONLY_ITEM_KEYS`).
  - **Finding 2, the reserve:** the companion's pre-cleanup snapshot is gone. The only report-only work before the cleanup
    is the decode step, whose single deadline keeps the mandatory cleanup and scoring reserve (360 s, section 10.0).
    The companion builds its own tree copy after the verdicts by the launcher's steps (`box/companion_tree.sh`), inside
    its single deadline, and skips with a finding when the time is short (section 10.3).
  - **Files:**
    - `box/report_only.sh` replaces `box/companion.sh`; new `box/companion_tree.sh`;
    - in `box/run_m0e.sh`, the marked report-only lines are now the source line, `decode_report_only` and the companion;
      `box/flow.sh` has no report-only line any more;
    - `box/m0e_probe.py`, `box/m0e_score.py`, `box/companion.py` and the tests follow; new
      `tests/test_report_only_isolation.py`, Sol's two reproductions as fail-first fixtures.
  - **Fail-first:** that file fails D1-D3 and R1 on v14's code and passes on v15's. The scorer cases Z1-Z18 fail on v14's
    and v13's scorers and on a broken copy that reads the decode exit code into the verdict (REPORT section 2).
- **What v14 changed against v13: the re-pin to the one-build patch with the restored self-test calls** (Yannic's
  decision after Opus's final review of the reshape, 2026-11-09; the builder's handoffs
  `serving/m0e_reshape_20261109_v3/BOXJOB_HANDOFF.md`, REPORT.md, tests/README.md, and
  `serving/m0e_reshape_20261109_v4/BOXJOB_HANDOFF.md`):
  - **The patch:** v3 (cc8c9b82) restored the self-test's 32-row single-expert calls and the T8 empty-route launch on
    the one build, judged by the main bounds, and added an Apache section 4(b) notice to `runner.py`. v4 (8c74d628) adds
    three comment lines, a derivation notice, to the license header of `csrc/wgs_api.h`, which the build strips. v4's
    compiled input is byte-identical to v3's (CUDA text, stripped C++ text, extension names, `load_inline` calls;
    `serving/m0e_reshape_20261109_v4/evidence/compiled_input_v3_vs_v4.json`, checked by `tests/prove_device_code.py`).
  - **Identities:** the patch md5, size and sha256; the CUDA sha256 `b3a158ce...` (v13: `2a541f34...`); the sha1 tag
    `738f2613` (v13: `2f21aa7a`) and the extension names `sgl_muse_wgs_moe_738f2613_..._sm90a`; five md5s of the 14-file
    inventory (`manifest/tree_m0e.md5`: `__init__.py`, `csrc/wgs_api.h`, `csrc/wgs_pipeline.cuh`, `runner.py`,
    `selftest.py`); stage 2b's `PATCH_MD5`. Unchanged: the define tuples, the entry point `wgs_moe_forward`, the build
    child `wgs_build_child` / `WGS_BUILT`, the other nine file md5s.
  - **The self-test's launch order** (patch side): T8 and T40 without local routes, then 32 calls of 32 rows, then one
    call of 384/384/256, then (once per build) the mixed check. Admission log tokens `t1024:` (was `main:`) and `t32:`;
    new error texts (`iso1024 in one call, ...`, `iso1024 in 32-row calls, ...`).
  - **Records** (section 5): the path sequence 32 x `["main", 32]` then main 384/384/256 (one extension, so every launch
    is labelled `main`); the clean record `{t32, main}`; ten defect records per item (five defects x {main, t32}); all
    judged by `MAIN_BOUNDS`. The probe runs `t32` as 32 runner calls of the item's 32-row blocks.
  - **Comments only** (`tools/seal_v14.py` checks it): `box/flow.sh` and `box/run_m0e.sh` lose their stale Part A
    mentions (`run_m0e.sh` also carries the new CUDA pin and its message); `tests/test_idle_guard.py` explains its "v12"
    label (this packet's guard, v12's bytes) in a comment. Apart from that, the two shell files change only inside the
    marked report-only blocks below (three code lines in all).
  - **Docs:** `PR_DESCRIPTION.md` and `DESIGN_m0e_selftest.md` rewritten for the one-build patch with the restored checks,
    including the basis of the two width heuristics (the `p.M <= 64` pacing, from upstream; the cost tables fitted
    upstream at 96..256 tokens, the phase-A table then taken from an upstream tuner run).
  - **Two REPORT-ONLY additions (section 10; Yannic, 2026-11-09), neither a verdict input:**
    - the decode-width rows: T = 1 and T = 8 per Part B item against the item's FP64 reference, and the t32 / t1024
      margins reported apart (Opus's final re-check of 8c74d628, notes N2 and N3);
    - the companion SM90 GPU regression test, after both verdicts, in its own container (Sol's final re-check of
      8c74d628, FIX FIRST on that one item).
  - **Unchanged (`tools/seal_v14.py` refuses otherwise):** the items and fetch plan, the idle guard and its tests' code,
    the operator session, the stop plan, the deadlines, the fuse, the price gate, `detached.sh`, the schema module, the
    stage 2b producers and their tests; every other file is v13's apart from the packet path (REPORT section 3 lists the
    changed, marked, comment-only and new files).
  - **Operator preparation (SESSION_DIFF.md "Preparation"):** v13's two required steps, kept.
- **Yannic's GO for v14, recorded as decided for patch md5 8c74d628c594bf6cc44854312005b360** (relayed by T3 in the
  v14 brief and the final-md5 message of 2026-11-09, received before `date -u` 09:32 UTC), as relayed: "Yannic's GO
  applies to the reshaped one-build patch under the same conditions: sealed, a narrow Sol re-check finds nothing to fix,
  stage 1 recorded, spot < $3, cap 90 GPU-min, numerics-only exemption. The standing carry-over rule covers fixed
  versions for that md5." **Decided, not pending:** one H200 start for stages 2b + 3 of this job, once the job is
  sealed, Sol's narrow re-check finds nothing to fix and T3 has recorded stage 1 on 8c74d628; spot strictly under
  $3/GPU-h; cap 90 GPU-min; the numerics-only exemption (section 9). Decisions A-E of the v7-v12 harness stay (below).
- **Yannic's decisions on the report-only additions, 2026-11-09 (AskUserQuestion; relayed by T3), as relayed:**
  - about 09:45 UTC: "Opus's final re-check of 8c74d628 is SUBMIT-READY ... Its notes 2 and 3 become report-only additions
    to stage 3. Neither may change any verdict": decode-width rows at T = 1 and T = 8 per Part B item (values and fractions
    of the MAIN bounds, finiteness; never in the PASS/FAIL logic; a nonfinite or out-of-bound value is a finding for
    Yannic, never a verdict), and the t32 margins reported apart from t1024, per item and as a min/max summary;
  - about 09:55 UTC: "Sol's final re-check of 8c74d628 ... is FIX FIRST on one item: the companion SM90 GPU regression
    test has never run. Yannic wants it run in the same H200 session, as a REPORT-ONLY step, after stages 2b and 3", with
    the GPU_RUN.md CPU command too; no effect on verdicts; not run if stage 2b or stage 3 failed; inside the existing
    deadlines with its own hard timeout; within the 90 GPU-min cap.
  **Decided, not pending.** They add work inside the same GO (section 7 re-derives the budget; the deadlines do not move).
- **Yannic's GO for v15, recorded as decided for patch md5 8c74d628c594bf6cc44854312005b360:** the GO above carries over
  under the standing carry-over rule: the same patch md5 and the same conditions (sealed, Sol's narrow re-check finds
  nothing to fix, stage 1 recorded on 8c74d628, spot strictly under $3/GPU-h, cap 90 GPU-min, the numerics-only exemption).
  Stage 1 on 8c74d628 was recorded by T3 at 2026-11-09T11:06:57Z (`serving/m0e_20261109_v14/STAGES.log`) and stays
  valid, because the patch bytes are unchanged. **Decided, not pending.**
- **History, v14 (sealed 2026-11-09 10:52:19 UTC):** superseded by v15 before any start, after Sol's re-check (FIX FIRST)
  of 11:21 UTC. Its change list follows.
- **History, v13 (1f448599, sealed 2026-11-09 01:20 UTC):** superseded by v14 before any start (no v13 results dir
  exists under `h200/results/`). Its GO and change list are kept below.
- **History: what v13 changed against v12** (the re-pin to the one-build patch 1f448599; v13's own text follows):
  **What this is.** One sealed job for one VM session (one start) on one H200, following `serving/tools/STAGES.md`, pinned at md5
  423953bf33c22c608fd038c094aba3ed:
  - **Stage 2b runs first.** The job stops there if it fails.
  - **Stage 3** is the v2 smoke test's Part B on the one-build patch (section 5): at least 20 held-out (layer, rank)
    items, no false fallback, every planted defect caught, no crash or nonfinite output (STAGES.md stage 3), with v2's
    main-build defects and bounds (0.130 / 2.70e-3) and mixed bound (2^-4) unchanged. v13 removes Part A (the small-build
    calibration) and the finalizer: the patch has no small build and no `SMALL_BLOCK_BOUNDS`. Its scorer rejects records
    that cannot be real (section 5); v7 made that a strict schema check at load.
  - **The patch** is `patch.diff`, md5 **1f44859940ceed1bb555e70858339aac** (155,107 B), byte-identical to
    `serving/m0e_reshape_20261109_v2/patch.diff` (`tools/seal_v13.py` refuses otherwise). These are the scored bytes: no
    pre-run / finalized pair any more. Assembled CUDA sha256 `2a541f3405c19f8a09da6bca6407dd7f4b99b2bd67ec5c11d5c0c62350d344d7`.
    **Stage 1 on these bytes is T3's to record** (STAGES.md: new bytes restart at stage 1); this packet's own stage 1
    commands passed (REPORT).
  - **v1 to v12 stay unchanged** and must not be started.
  - **What v13 changes against v12: the re-pin to the one-build patch** (Yannic's reshape before the first scored run,
    2026-11-09; the builder's handoff `serving/m0e_reshape_20261109_v2/BOXJOB_HANDOFF.md`, REPORT.md and tests/README.md):
    - **Identities (handoff section 1):** the patch md5, the CUDA sha256 `2a541f34...` and sha1 tag `2f21aa7a`, the define
      tuples (SC6 `-DWGS_PRMT_SCALES=1 -DWGS_SC6_SCALES=1`, PRMT `-DWGS_PRMT_SCALES=1`, LUT none), the extension names
      `sgl_muse_wgs_moe_2f21aa7a_..._sm90a`, the entry point `wgs_moe_forward`, the build child `wgs_build_child` /
      `WGS_BUILT`, the 14-file patched inventory (`manifest/tree_m0e.md5`; `csrc/wgs_common.cuh` and `csrc/wgs_pipeline.cuh`
      renamed) and stage 2b's `PATCH_MD5`.
    - **Removed (handoff section 4):** Part A (stage `10_part_a`, `m0e_probe.py part_a`, `m0e_score.py part-a`, its
      artifact, the NOT SEPARABLE verdict and exit 5), the Part B bounds hand-off, the finalizer (`tools/finalize_bounds.py`,
      `tests/test_finalizer.py`) and the four Part A items with their 31 fetch entries (3,623,921,664 B).
    - **Records (handoff section 5):** one build per record (one define list, one name, sequence main 384/384/256, a
      `main`-only clean record, five `main` defect records, a warm-up `built` of one time, gates without `small`).
    - **Probe fix beyond the handoff's copy:** the build label uses a local mapping of the one define tuple. The builder's
      CPU-test copy passed `fast.defines[0]` (one define string, not the tuple) and would label every build LUT; v13 passes
      the tuple (`tests/prove_device_code.py` checks the label for all three families).
    - **Unchanged (`tools/seal_v13.py` refuses otherwise):** the idle guard and its tests, the operator session, the stop
      plan, the deadlines, the fuse, the price gate, `flow.sh`, `detached.sh`, the schema module, the stage 2b producers and
      their tests; every file but the 19 listed in REPORT section 3 is v12's apart from the packet path.
    - **Operator preparation (SESSION_DIFF.md "Preparation"):** two required steps added from the v12 session's lessons.
  - **Yannic's GO for v13, 2026-11-09 ~00:20 UTC (relayed by T3, received at `date -u` 00:43:56 UTC), as relayed:** "one
    H200 start for stages 2b + 3 of this patch. It applies once three things hold: the re-pinned job is sealed, a narrow
    Sol re-check finds nothing to fix, and T3 records stage 1 on these bytes. Limits: spot < $3/GPU-h, cap 90 GPU-min,
    numerics-only exemption as before." **Decided, not pending.** Decisions A-E of the v7-v12 harness stay (below).
- **Yannic's decision E, 2026-11-08 (AskUserQuestion; relayed by T3, received at `date -u` 18:03:27 UTC), verbatim:**
  "During a session nothing but this job writes in ~/okc_dev on our VM. The stale-flag step simplifies to: under the
  lock, if the flag is a regular file older than the current boot, delete it. Timing windows are judged against that
  rule; it also covers the end-of-job flag delete (residual R6)."
  It is the idle guard's threat model (section 1).
- **What v12 changes against v11, and nothing else: an exact byte grammar for btime** (Sol's re-check of v11,
  `serving/m0e_20261105_v11/REVIEW_v11_sol.md`, FIX FIRST, one blocker; the v10 issue confirmed closed):
  - **The finding:** v11 split `/proc/stat` with `str.splitlines()`, which also breaks lines at `\v`, `\f`, `\x1c`-`\x1e`,
    U+0085, U+2028 and U+2029. An extra field after such a character became a separate "line", so a three-field btime
    record looked like two fields. Sol's eight synthetic cases each deleted a flag of the current boot.
  - **The fix closes the class with one grammar, not more filters** (`box/idle_guard.py` `boot_time`, T3's spec):
    - read `/proc/stat` as bytes, and split ONLY on `b"\n"`;
    - a line is a btime candidate if its first ASCII-whitespace token (`bytes.split()`) is `b"btime"`;
    - exactly one candidate in the whole file;
    - that line must fullmatch `rb"btime [0-9]{1,20}"`: exactly one ASCII space, ASCII digits only, nothing else (no CR,
      tab, VT, FF, NUL or trailing space);
    - `int()` of the digits must be > 0;
    - any other condition, or any exception, is None: the start refuses with the flag untouched.
  - Tests: `tests/test_idle_guard.py` D6c (Sol's eight separators, CR, CRLF, NUL, a trailing space, an all-zero value, 21
    digits, two candidates of which one is valid) and D12 (positive controls: T3's real-format bytes, this PC's own
    `/proc/stat`). They fail first on v11's code where v11 is wrong (`REPORT.md` section 2).
  - **One v11 expectation changes, because the grammar reads only the btime record:** v11's D6b "a byte that is not
    UTF-8" (on another line) refused, because v11 decoded the whole file. v12 does not decode, so that byte no longer
    matters: the case now puts the byte inside the btime record (refuses), and D12 checks that a non-UTF-8 byte on another
    line parses.
  - Everything else is v11's bytes apart from the packet path; `tools/seal_v12.py` refuses otherwise. Only
    `box/idle_guard.py`, `tests/test_idle_guard.py` and the docs may differ (`box/run_m0e.sh` stays path-only, so its
    comment header still names v10).
- **What v11 changed against v10: ONE fix within decision E** (Sol's re-check of v10,
  `serving/m0e_20261105_v10/REVIEW_v10_sol.md`, FIX FIRST, one blocker):
  - **The finding:** v10's `boot_time()` kept only lines starting with the literal `btime ` (a space). A second btime
    record written with a tab, leading whitespace or no value was not seen, so "exactly one" passed on the wrong row.
    With Sol's bytes `b"btime 1794166548\nbtime\t1793964981\n"`, `start()` returned 0, took the wrong boot time and
    deleted a flag of the current boot.
  - **The fix** (`box/idle_guard.py`; Sol's smallest-fix direction, T3's spec):
    - every line whose first whitespace-delimited token is exactly `btime` is a candidate, also one with no value;
    - there must be exactly one, with exactly two fields;
    - its value must be ASCII digits only (`re.fullmatch(r"[0-9]+", v)`; `str.isdigit()` would also take Unicode
      digits) and greater than 0;
    - anything else, and any error reading or decoding the file, means no boot time, so the start refuses.
  - **No unexpected error escapes decision D.** `boot_time()` returns None on any error. `stale_flag()` builds its log
    record before the unlink, and turns any unexpected error into a refusal (the flag is untouched if the error came
    before the unlink).
  - Tests: `tests/test_idle_guard.py` D6b (Sol's three duplicates, two Unicode-digit values, a duplicate with extra fields,
    a non-UTF-8 byte) and D11 (an error injected inside D before its unlink); all fail first on v10's code where v10 is
    wrong (`REPORT.md` section 2).
  - Everything else was v10's bytes apart from the packet path; `tools/seal_v11.py` refused otherwise. Only
    `box/idle_guard.py`, `tests/test_idle_guard.py` and the docs may differ (`box/run_m0e.sh` is now path-only too, so its
    comment header still names v10).
- **What v10 changed against v9: decision E** (Sol's re-check of v9,
  `serving/m0e_20261105_v9/REVIEW_v9_sol.md`, FIX FIRST, found two more windows in decision D's private-directory
  handling; both need another program renaming entries in `~/okc_dev` between two guard steps, which decision E rules
  out of scope):
  - decision D is a plain unlink under the lock (section 1). The private directory, the `renameat2` / ctypes code and the
    put-back are gone; R11 goes away;
  - `tests/test_idle_guard.py`: the cases that need a second writer (v8's D7, v9's E1-E10 and S1a) become OUT OF SCOPE rows
    (printed, not counted); D8 becomes a SIGKILL just before and just after D's unlink; a new source check S6;
    `tests/test_d_interleave.py` is dropped (its v9 evidence stays in the v9 packet);
  - comment lines of `box/run_m0e.sh`, the path rename v9 -> v10, `tools/seal_v10.py`, and the docs.
  - Everything else is v9's bytes apart from the packet path: both scorers (with v9's sealed stage 2b limits, which Sol
    confirmed closed), the schemas, the patch, every deadline, the fuse, the price gate and the budget.
    `tools/seal_v10.py` refuses otherwise and keeps v9's checks against v8, v7, v6 and v2.
- **What v9 changed against v8: the fixes for Sol's narrow re-check of v8**
  (`serving/m0e_20261105_v8/REVIEW_v8_sol.md`, FIX FIRST, three blocking findings):
  - **Findings 1 and 2** (decision D's move aside and its put-back could overwrite, delete or replace an entry the job
    did not create): decision D now moves only with `renameat2(RENAME_NOREPLACE)` into a fresh private directory,
    verifies the moved inode through a held fd, puts a mismatch back only with `RENAME_NOREPLACE` (or leaves it in the
    private directory, reports it and refuses), and deletes nothing but the verified private slot (section 1). The
    contract: no step overwrites or replaces an existing entry.
  - **Finding 3** (stage 2b judged readiness against a cap read from the arm record): the stage 2b scorer now holds the
    launcher's limits as sealed constants (health window at most 600 s and at least 60 s, in whole seconds; clients 60 s;
    stop 90 s), and an arm record whose caps fall outside them is a finding (section 2). A sweep of both scorers for any
    other limit, threshold, cap or expected value read from a record found no other site that decides a verdict
    (`REPORT.md` section 3).
  - Tests: `tests/test_idle_guard.py` E1-E10 and S1a; the new `tests/test_d_interleave.py` X0-X7, which runs the same
    cases on v8's guard; `tests/fixtures_stage2b.py` H1-H12 and L1-L4; `tests/fixtures_scorer.py` L5-L7.
  - Comment lines of `box/run_m0e.sh`; the path rename v8 -> v9; `tools/seal_v9.py`.
  - The patch, every deadline, the fuse, the price gate, the budget, the stage 3 scorer, the schema module,
    `verdicts.py`, the producers, `flow.sh` and `stop_plan.py` are v8's bytes (`session.py` is v8's apart from its
    paths); `box/stage2b_score.py` differs from v8's only in its sealed limits, `arm_schema` and `arm_problems` (AST).
    `tools/seal_v9.py` refuses otherwise, and keeps v8's checks against v7, v6 and v2.
- **What v8 changes against v7, and nothing else: Yannic's decision D** (below), in the guard's start path
  (`box/idle_guard.py`), with its fixtures (`tests/test_idle_guard.py` D1-D10), the path rename v7 -> v8, comment lines of
  `box/run_m0e.sh` and `box/flow.sh`, and `tools/seal_v8.py`. The patch, every deadline, the fuse, the price gate, the
  budget, both scorers, the schema module, `verdicts.py`, the producers and `stop_plan.py` are v7's bytes (`session.py`
  is v7's apart from its paths); `tools/seal_v8.py` refuses otherwise, and keeps v7's checks against v6 and v2.
- **Yannic's decision D, 2026-11-08 (AskUserQuestion; relayed by T3, received at `date -u` 13:37:43 UTC), verbatim:**
  "Before the guard starts, delete the flag only if it is a regular file last modified before the VM's current boot, so
  no process alive now can own it, and log that. In every other case it still refuses, as now."
- **History: the GO carried over to v8 to v12** under Yannic's standing carry-over rule (decision C's conditions); v12
  ran once on 2026-11-08 (stages 2b and 3 PASS on 6afbe2f6, `serving/m0e_20261105_v12/STAGES.log`). v13 and v14 each
  have their own GO (above).
- **History, v4 to v6** (each a FIX FIRST round on the harness): v4 fixed Sol's v3 review (stage 3 record validation,
  the stage 2b package proof, idle-flag fallbacks, the stop envelope, the container inspection); v5 fixed Kimi's v4 review
  (a transactional idle guard, process-record keys, the TreeCore `.so`, a recorded null mutant, an absent-versus-null
  sweep); v6 fixed Kimi's v5 re-check (owner read-back, partial rollback, `pythonpath_given`, a truthiness sweep). Sol's
  narrow re-check of v6 (`serving/m0e_20261105_v6/REVIEW_v6_diff_sol.md`) found six more blocking holes: four in the
  guard's owner / state / releaser machinery, two in the scorers' handling of malformed records. Each round found new holes
  (3, 3, 6), so Yannic changed the method for v7.
- **What v7 changes against v6, and nothing else:**
  - **Decision A:** a minimal idle guard, `box/idle_guard.py`, replaces `box/idle_guard.sh` (section 1). The launcher
    and the session call it; the session's one release call names the results dir.
  - **Decision B:** strict schema validation at load in both scorers (`box/strict_schema.py`, used by
    `box/stage2b_score.py` and `box/m0e_score.py`; sections 2 and 5), with Sol's v6 findings 5 and 6 fixed, and an
    automated mutation test (`tests/mutation_scorers.py`).
  - Tests: `tests/test_idle_guard.py` rewritten from the new contract; new named fixtures in `tests/fixtures_scorer.py`
    and `tests/fixtures_stage2b.py`; new `tests/mutation_scorers.py` and `tests/schema_vs_dryrun.py`; the passing
    fixtures are now producer-complete; `tests/test_stop_plan.py` detects the new release call.
  - Two comment and docstring lines of `box/operator/stop_plan.py` name the new guard; its code is v6's (AST-identical
    apart from docstrings, `tools/seal_v7.py` refuses otherwise). `session.py` differs from v6's only in its paths and
    the release call.
  - The path rename v6 -> v7.

  No producer changes: `stage2b_arm.py`, `make_overlay_m0e.py`, `stage2b_handoff.py` and `m0e_probe.py` are v6's bytes
  (the probe v2's). The operator's deadlines, the fuse, the price gate and the budget rows are v4's (= v5's, v6's).
- **Yannic's decisions, 2026-11-08 (AskUserQuestion), recorded verbatim as T3 relayed them:**
  - **(A) Minimal idle guard.** "Replace the transactional guard with a minimal one: refuse if any flag already exists;
    create its own regular file; refresh it while the job runs; delete it at the end; no owner, state or releaser
    machinery. Any leftover flag then relies on the PC-side stop plan, the independent stop fuse (both of which stop the
    VM anyway) and the STOP_NOT_CONFIRMED alert."
  - **(B) Strict schema validation in both scorers** (`box/stage2b_score.py` and `box/m0e_score.py`). "Every record the
    verdict reads is checked ONCE at load against a strict schema: required keys; exact types (bool never counts as int
    or float); value domains: finite, nonnegative where the producer can only write that, 32-hex md5 strings, nonempty
    inventories, list element types, path strings, and so on; duplicate JSON keys rejected (object_pairs_hook). Anything
    else is INCOMPLETE, or FAIL where the rule text says FAIL. Decision code then reads only validated data. Take the
    schemas from the PRODUCERS (m0e_probe.py, stage2b_arm.py and the launcher) and from the rule text, not from the
    scorers. Add an automated mutation test. For every leaf and container field in every record of the passing fixtures,
    apply: delete, None, True, False, "", [], {}, 0, -1, NaN, inf, a wrong-type string, and an extra or duplicate element.
    Run the FULL scorer on each, and require that no mutation still scores PASS. The only exceptions are an explicit,
    justified whitelist (e.g. diagnostic-only fields). Report the counts per scorer and the whitelist. Include every
    reproduction from all three reviews as named fixtures, especially Sol's v6 findings 5 and 6."
  - **(C) GO for v7.** "Yannic's H200 GO carries over to v7 with the same conditions: v7 sealed; a narrow re-check by Sol
    finds nothing to fix; stage 1 recorded by T3; spot under $3/GPU-h; a cap of 90 GPU-min for ONE start; the
    numerics-only exemption (PREREG section 9) granted." **Decided, not pending.**
  - Earlier decisions stand as recorded: the GO of 2026-11-08 ~10:12 UTC for one H200 start (v5, carried to v6 at 11:05:16
    UTC, `serving/m0e_20261105_v6/DECISIONS.log`), the exemption (section 9), and the report-only offline qualifier add-on,
    which is not part of v7 and changes nothing here.
- **Before a start of v15, it needs:** the seal; Sol's narrow re-check finding nothing to fix; stage 1 on 8c74d628
  recorded by T3; the operator preparation steps (SESSION_DIFF.md, including v13's two); a fresh price strictly
  under $3/GPU-h, which the session's price gate enforces in code. The stale `NO_IDLE_SHUTDOWN` flag
  the box most likely holds (section 1, "Stale flag") is deleted by decision D on the next start, as it predates that
  boot; anything else at the path still refuses and wastes the start.
- Seals: `PINS_m0e.md5` and `MD5SUMS_m0e` in this directory, made by `tools/seal_v15.py` only after every test has run on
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
   - there is no warm-up or Part B (there is no Part A since v13);
   - `30_stage3/not_run` holds the reason.
4. **Stage 3**: the warm-up, then Part B on the one build, each item's iso1024 batch as 32 x 32-row calls and as one
   call (section 5), with section 5's record validation. v15: after Part B's process has exited and its records and exit
   code are saved, and the fetcher is stopped, the REPORT-ONLY decode step in its own process, under one deadline that
   keeps the mandatory cleanup and scoring reserve (section 10.1). Nothing else report-only runs before the cleanup.
5. **Cleanup**, as v2, covering both containers and the scratch; then **two separate verdicts** (`box/verdicts.py`, section 4).
6. **REPORT ONLY (v14; v15: with its own tree copy, section 10.3):** only if both verdicts passed and the cleanup was
   verified, the companion GPU test in its own container, under one deadline inside the stage 3 window; then
   `REPORT_ONLY.md`. The job's exit code is the verdicts' code.

**The box's own idle auto-shutdown and the v7 guard (`box/idle_guard.py`).** The VM runs `/usr/local/sbin/okc-idle-check`
every 5 min (`h200/h100_cloud_init.yaml` lines 20 to 56).
- **The yaml version** (20 idle min, 15 min grace after boot) was applied in place to the live VM (NOTES.md:699). It
  powers the VM off unless one of these holds:
  - `~/okc_dev/NO_IDLE_SHUTDOWN` is under 90 min old;
  - a `~/okc_dev/jobs/*/state` says queued or running;
  - a GPU compute process exists at that instant;
  - a tty login exists.
- **The creation-time version** (45 / 60, a flag of any age;
  `h200/results/rintv4_p7_i4obsv4_20261101T174647Z_control/api_final_close.stdout`) has the same routes.
- **Neither version reads `run.lock`, and both count idle time from boot** (or the newest `jobs/*/` file): once the flag
  is gone on a box that has been up longer than IDLE_MIN, the next check powers it off. `tests/test_idle_guard.py` runs
  both real scripts (MEASURED).
- **Why this job is exposed:** it runs up to about 76 min with GPU-free gaps (stage 2b setup, arm restarts, builds, fetch
  waits), and it creates no job file.
- **The live script is read, not assumed (v4, B3; unchanged in v7).** Right after SSH is up, before the sync and the
  launch, the session saves the VM's `/usr/local/sbin/okc-idle-check` into its ops receipts (`vm_idle_check.sh`,
  `vm_idle_check.json`). It goes on only if the script's normalized md5 is one of the two known versions: yaml
  `11132f75...` or creation-time `152143b3...` (`box/operator/stop_plan.py` `IDLE_CHECKS`). Otherwise it **STOPS** before
  the sync, with no launch, and its cleanup stops the VM.

**The guard's threat model (v10, Yannic's decision E, header):** during a session nothing but this job writes in
`~/okc_dev` on our VM. Every timing window that needs another writer there between two guard steps is judged against
that rule and is out of scope (row E of the residual table). The directory lock serializes this guard's own calls; it
does not defend against another writer.

**The guard contract (v7: Yannic's decision A and T3's design notes; v8 adds decision D to `start`; v10 makes it a plain
unlink under decision E):**
- **The calls.**
  - The launcher runs `start RESULTS HARD_END $$` right after its results dir exists, before the tree, and refuses (exit
    2) if it fails.
  - Its cleanup and its early EXIT trap run `stop RESULTS`.
  - The operator session runs `release <remote>/<results dir>` once, after its final fetch and before the stop sequence:
    at most 20 s, ending by S+4,660, skipped at or after it and when no results dir is known (`session.py` cleanup).
  - v6's expiry releaser, delayed release and owner / state files no longer exist.
- **One lock.** Every `start` and `release` takes an exclusive `flock` on the flag's directory (`~/okc_dev`; no file is
  created), waits at most 10 s, and otherwise refuses having done nothing.
  - **Does the launcher's `run.lock` suffice? No, not alone.** It serializes the session's launches (`flock -n` in the
    launch line), which stays as a second layer. But the session's release runs over SSH without it, a direct
    `run_m0e.sh` takes none, and `flock(1)` passes the lock's fd to its command and to every child that inherits it, so
    holding `run.lock` says nothing about which guard acts. The guard's own lock serializes the guard's own steps.
- **start.**
  - **v8, decision D (as built in v10, decision E), first, under the same lock:** if `lstat` shows a **regular file**
    whose mtime is **strictly earlier than the current boot** (`btime` of `/proc/stat`, compared in nanoseconds against
    btime x 10^9), the guard unlinks the flag path and logs it. No rename, no private directory, no put-back.
    - It logs the deletion in `RESULTS/idle_guard_stale.json` (path, dev, inode, mtime, btime, both in UTC too, the
      deletion's UTC, the rule) and as one plain line in `RESULTS/idle_guard.log`. The session's fetch brings both back
      with the results. Neither is ever a verdict input.
    - btime is read only beside a regular file, by an exact byte grammar (v12, Sol's v11 finding): `/proc/stat` is read as
      bytes and split only on `b"\n"`; a line is a candidate if its first ASCII-whitespace token is `b"btime"`; exactly one
      candidate, which must fullmatch `rb"btime [0-9]{1,20}"`, with a value > 0. Anything else, or any error, refuses
      (the file is left). The kernel writes the record as `btime <digits>` (MEASURED on this PC: `btime 1793964981\n`).
    - v11: the log record is built before the unlink, and any unexpected error inside D refuses; before the unlink it
      leaves the flag untouched.
    - A failed unlink refuses; a failed log write refuses (the deletion stands).
    - Anything else at the path (a file of this boot, a symlink, a directory, a FIFO, a device) or a failed `lstat` goes
      on to v7's refusal below, exactly as in v7 to v9.
  - **Then, as v7,** it `lstat`s the flag path again. Any entry (a regular file of this boot, a symlink, also a dangling
    one, a directory, a FIFO, a device) or an `lstat` error other than "absent" **refuses before anything is written**,
    and the existing entry is left exactly as it is.
  - It creates the flag with `O_CREAT|O_EXCL|O_NOFOLLOW` (never through a link, never over an entry) and records the
    new inode (`st_dev`, `st_ino`) with the job's pid and start time in `RESULTS/idle_guard.json`. The record is written
    exclusively, without following a link, then renamed into place.
  - It forks the refresher and records its pid and start time in `RESULTS/idle_guard.pid`.
  - Any failure after the create deletes the flag again, but only while the path is still that inode, and refuses.
- **The refresher.**
  - It holds an fd of the flag and every 120 s touches the inode through that fd (`futimens`, never a path), and only
    while `lstat` still shows that same regular-file inode.
  - It ends at HARD_END, within 5 s of the launcher's death (pid and start time), when the path is not its inode any more,
    or on SIGTERM.
  - It closes every inherited fd (no `run.lock`, no pipe, no guard lock).
  - It never creates, deletes or follows anything.
- **stop** ends the refresher, identity-bound (TERM, then KILL after 5 s). The flag stays, at most 120 s old, for the
  session's fetch: deleting it in the launcher's cleanup would let the next 5-min check power the box off during that
  fetch (see the boot-based idle count above).
- **release.**
  - Under the lock it reads the start record strictly: exact keys and types, a bool is not an int, this guard's flag path.
  - It stops the refresher, then deletes the flag only if `lstat` still shows the recorded inode, and verifies that it is
    gone.
  - Exit codes: 0 deleted or already absent; 1 cannot verify or delete (record missing, unreadable or malformed, lock
    busy, unlink failed), nothing removed; 3 the path holds something that is not this job's flag, left untouched.

**Residual cases and the fallback that covers each (the contract's own, by decision A; nothing on the box retries):**

| case | left on the box | fallback |
|---|---|---|
| R1 `start` killed (SIGKILL, crash) between its create and its record, a window of microseconds | a flag without a record | release cannot verify it (exit 1); the session's stop sequence (attempt 1 by S+4,661), the independent fuse (S+4,840), `STOP_NOT_CONFIRMED` (S+5,080); the next start refuses |
| R2 the session's release fails, times out, is skipped at or after S+4,660 or without a results dir | the flag, a few minutes old | the same stop sequence, fuse and `STOP_NOT_CONFIRMED` |
| R3 the PC session dies | the flag | the fuse (a systemd-user timer, armed before the start); without the session nobody prints `STOP_NOT_CONFIRMED`, so the fuse's own log is the record |
| R4 the launcher killed with SIGKILL, a box crash or power loss | the flag (the refresher ends within 5 s if the box still runs) | the session's release still deletes it (its record is intact); otherwise as R2 or R3 |
| R5 the release's own unlink fails (EIO, EACCES) | the flag | as R2 |
| R7 (v8, decision D) a flag from an earlier session | a regular file last modified before this boot: deleted (v10: a plain unlink under the lock, decision E) and logged, then the start proceeds; anything else (a regular file of this boot, a symlink, a directory, a FIFO, a device, an unreadable btime): untouched | the deletion needs nothing; for the rest the start refuses (launcher exit 2) and the start is wasted (CLAIMED about 3-4 GPU-min) |
| R8 (new) a flag written in THIS boot but stamped with an mtime before btime: written before the clock was stepped forward (an NTP correction early after boot), or given an old mtime on purpose (`touch -d`) | deleted as stale although it is of this boot | none in code. Nothing of ours writes the flag before the guard, which runs minutes after boot (after SSH, CLAIMED synced by then), and nothing of ours sets an old mtime (v6's mtime-restoring release never ran on the box) |
| R9 (v10: changed) `start` killed just before or just after decision D's unlink | before: the stale flag, untouched; after: nothing (the path is free, no stale log) | the next start deletes the stale flag (logged) or proceeds (`test_idle_guard.py` D8) |
| **E (v10, decision E; replaces v7's R6 and v9's R10 and R12; v9's R11 is gone with its code)** another program writes in `~/okc_dev` during a session, between two guard steps: between decision D's `lstat` and its `unlink`, between release's `lstat` and its `unlink`, or anywhere in the lock-free refresher and stop | another program's entry at the flag path may be deleted, or the guard acts on or refuses a changed entry | none in code: out of scope by decision E, nothing but this job writes there during a session (the weekend keepalive, the only other writer, has been disabled since 2026-10-31, `dev/research/T3_TASKS.md:27`). The cases that model such a writer (v8 D7, v9 E1-E10, S1a, X0-X7, Sol's v8 and v9 attacks) are listed OUT OF SCOPE; their evidence stays in the v8 and v9 packets |

**After any leftover flag:**
- the creation-time check honours it at any age on every later boot, so the VM no longer idles itself off;
- the yaml check honours it only within 90 min of its mtime;
- every later session of ours stops the VM explicitly. On the next boot a v12 start deletes a leftover regular flag (it now
  predates the boot, R7), and refuses on anything else.

**What `tests/test_idle_guard.py` shows (MEASURED, CPU, both real check scripts, a private flag):**
- a pre-existing flag of each type refuses with nothing written;
- a symlink swapped in, or another file put in its place, is never touched, and release answers 3;
- eight concurrent starts give exactly one winner;
- an unreadable, truncated, mistyped, duplicate-key or deleted record makes release refuse;
- each write fault rolls back or refuses;
- a SIGKILL at each of the eight steps of start and release leaves the state of the residual table;
- the refresher stops with its job, at HARD_END, after a release, and without its pid record;
- the lock serializes;
- **v8, decision D as v10 builds it (D1-D6, D8-D10):** a regular file older than the boot is deleted, logged and the
  start proceeds; a file of this boot (also one exactly at btime), a symlink, a directory or a FIFO older than the boot,
  and a missing, lineless, malformed or duplicated btime all refuse with the entry untouched; a SIGKILL just before D's
  unlink leaves the stale flag for the next start, just after it leaves nothing; an unwritable log refuses; with no flag,
  btime is not needed.
- **v11, D6b and D11:** a second btime record with a tab, leading whitespace or no value; a value in Arabic-Indic digits
  or a superscript digit; a duplicate with extra fields; a byte that is not UTF-8 inside the btime record (v12: moved
  there from another line): each refuses with the guard's own message, the flag left. An error injected into D's time formatting or into `boot_time`'s value conversion: D returns
  a refusal, no exception escapes, the flag is untouched.
- **v12, D6c and D12:** one btime record with Sol's eight separators (`\x0b`, `\x0c`, `\x1c`, `\x1d`, `\x1e`, U+0085,
  U+2028, U+2029) before a third field, CR before a third field, a CRLF record, NUL before a third field, a trailing space,
  an all-zero value, 21 digits, and two candidates of which one is valid: each refuses with the guard's own message, the
  flag left. Positive controls: T3's bytes `cpu ...\nbtime 1794000000\nprocesses 9\n`, this PC's own `/proc/stat`, and a
  non-UTF-8 byte on another line all parse to the record's value.
- **v10, decision E:** v8's D7 (three swaps between the check and the unlink), v9's E1-E10 and S1a and v9's
  `tests/test_d_interleave.py` X0-X7 need a second writer in `~/okc_dev`. They are printed as OUT OF SCOPE rows, not run
  and not counted; their logs stay in the v8 and v9 packets.
- **v10, S6 (source):** no rename, `renameat2`, link, or directory creation or removal anywhere in the guard; no ctypes;
  decision D's one filesystem change is `os.unlink`. The guard's only `os.replace` is v7's `write_atomic` (its own record,
  inside RESULTS), and its only `os.makedirs` is v7's `lock()` (the flag's directory, only if absent).

v7's contract run against v6's guard failed 11 of its 23 applicable checks (`serving/m0e_20261105_v7/tests/out/fail_first/`).
History, out of scope under decision E: v9's interleavings failed on v8's guard
(`serving/m0e_20261105_v9/tests/out/fail_first/F9_test_d_interleave_on_v8.log`), and Sol's v9 re-check found two more
windows in v9's private-directory handling (`serving/m0e_20261105_v9/REVIEW_v9_sol.md`). All of them need another
writer in `~/okc_dev`.
**v8's D cases run against v7's guard** (`serving/m0e_20261105_v8/tests/out/fail_first/F8_test_idle_guard_on_v7.log`, MEASURED): D1 and D1b fail
there (v7 refuses the stale file); the refusal cases D2-D6 and the control D10 pass unchanged; D7-D9 need v8's hooks and
are N/A.

**Why `/proc/stat` btime is a sound boot time here:**
- **What it is.** The kernel reports btime at read time as the realtime clock minus the time since boot
  (`getboottime`; CLAIMED from the kernel's `fs/proc/stat.c`). So it is the boot instant on today's clock, and it follows
  any clock correction made since.
  MEASURED on this PC at 13:43 UTC: btime + uptime - now = -0.03 s.
- **The file's mtime is on the same clock** (`CLOCK_REALTIME`, stamped when written).
- **A preemptible restart is a full guest boot,** so it sets a new btime. Every session starts the VM from STOPPED, so the
  guard always runs in a fresh boot, a minute or more after it (start to SSH 63 s, MEASURED in gate start 2).
- **A flag from any earlier boot** was written before that boot ended, so its mtime is earlier than the new btime,
  provided the clock did not run backwards across the reboot.
- **Clock sync on the box is CLAIMED, not inspected:** the cloud guest's NTP. A clock that was still behind at boot and
  only corrected later makes an earlier boot's flag look newer, which is refused: the safe direction. The unsafe
  direction is R8.
- **btime is whole seconds, rounded down,** and the rule is strictly earlier, so a file written in the boot's first
  fraction of a second is never taken for stale.

**Stale flag (evidence for T3, read-only; no cleanup logic added):**
- The last recorded write to the box's `NO_IDLE_SHUTDOWN` is the weekend keepalive's `touch` at 2026-10-31T11:00:04Z
  (`h200/results/vmctl.log:448-454`, every 15 min from 09:30). `h200/weekend_keepalive.sh` only ever touches the flag and
  never removes it. The weekend GO was revoked and the box stopped at 11:07 UTC (`dev/research/T3_TASKS.md:27`); that
  record removes WANT_BOX and WEEKEND_GO on the PC and disables the keepalive timer, and names no removal of the VM's flag.
- The 2026-11-04 sessions (m0qual 00:16; realprobe 13:59; realprobe2 14:14; gate 18:51 and 19:03 UTC) used launchers with
  no idle guard: `grep` finds no `NO_IDLE_SHUTDOWN`, `okc-idle` or idle guard in `serving/m0_20261103/`,
  `serving/m0_20261104_realprobe/`, `serving/m0_20261104_gate/`, `serving/release_m0d_20261104/` or their receipts under
  `h200/results/`. They neither created, removed nor restored the flag.
- No m0e guard (v3 to v6) has ever run on the box.
- The flag's last earlier removal on record is 2026-10-27 23:46 UTC (`problems/moe_w4a16/rebase/HANDOFF.md:65`).
- **So the box most likely still holds a regular file `NO_IDLE_SHUTDOWN` with an mtime of about 2026-10-31 11:00 UTC**
  (CLAIMED, from the absence of any later removal record; it was made by `touch` over SSH, so a regular file). The live
  yaml check ignores it (over 90 min old). v7's guard would have refused on it. **v8, decision D: it predates every later
  boot, so the next start deletes it (logged) and proceeds.** If it is not a regular file, or its mtime is not older than
  that boot, the start still refuses.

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
  - **v9 (Sol's v8 finding 3): the scorer's limits are sealed, never read from a record.** `box/stage2b_score.py` holds
    the launcher's values as constants: `HEALTH_MAX_S` 600, `HEALTH_MIN_S` 60, `CLIENT_S` 60, `STOP_S` 90
    (`box/run_m0e.sh` `S2B_HEALTH=600 S2B_CLIENT=60 S2B_STOP=90`; the launcher clips the health window for a late arm but
    runs none with less than 60 s, and passes whole seconds).
  - The arm record's `caps` must agree: `health_s` a whole number in [60, 600] (a clipped window is genuine), `client_s`
    exactly 60, `stop_s` exactly 90. Anything else is a schema finding, so STAGE 2 FAIL.
  - Readiness must be within the recorded window AND within the sealed 600 s. Sol's reproduction (healthy at 601 s with
    a recorded cap of 602 s, which v8 scored STAGE 2 PASS) is FAIL, as are 601 s against 600 s and 61 s against a
    clipped 60 s; 87 s against 600 s and 59 s against a clipped 60 s still PASS (`tests/fixtures_stage2b.py` H1-H12).
  - Health is a verdict input in this sense (healthy within the window or not); its seconds are compared with nothing
    else.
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

- **v7: strict schemas at load (Yannic's decision B; `box/stage2b_score.py`, `box/strict_schema.py`).**
  - **Which records.** Every JSON record the verdict reads (`overlay.json`, each `arm.json`, each ids file,
    `handoff.json`) is checked once at load against its producer's schema. The producers are `make_overlay_m0e.py`
    (a success and a refusal shape), `stage2b_arm.py` (a healthy, an exited and a never-healthy shape, per arm),
    `client.py --save-ids` and `stage2b_handoff.py check`.
  - **What the schema requires:**
    - the producer's exact keys, required and optional;
    - exact types, so a bool is never an int and an int is never a float;
    - the domains: 32-hex md5s, absolute paths, ints >= 0 where they are counts or MiB, pids >= 1, a port in 1..65535,
      `mapped` sorted and unique as `sorted(set(...))` writes it and non-empty unless maps were unreadable, unique
      process pids, the session leader (`server_pid`, the `sglang.launch_server` process that `launch_tiny.sh` execs)
      among the recorded processes;
    - no duplicate JSON key.
  - **A violation is a finding, so STAGE 2 FAIL, and the record is withheld:** no decision reads it.
  - **The md5 listings** (`tools_md5.txt`, `tiny_md5_before.txt` / `_after.txt`) are parsed strictly: a malformed line
    or a name listed twice is a finding.
  - **Real records:** all 11 JSON records of local rehearsal 3 (v3's producers, byte-identical to v7's) pass these
    schemas with no violation (MEASURED, `tests/out/rescore_rehearsal3/`).
- **v7, Sol's v6 review finding 5 (each reproduced as a named fixture, J1-J5, and failing on v6's scorer first):**
  - (f) is now "every mapped bundled `.so` is LISTED in the image's inventory and carries its own md5 string equal to
    the listed one". An unlisted `.so` whose md5 is absent or null no longer matches a missing expectation (None ==
    None).
  - The setup inventories must be `{relative .so path: 32-hex md5}` with at least one entry.
  - A client's exit must be exactly the int 0; the producer writes an int or "timeout", never a bool.
  - `compare_error_count` must be an int (0 on success); a bool is not.
  - GPU memory must be an int >= 0 or null.
- **v7, two record checks the producers make certain:**
  - the proof's package roots must be the setup's (the driver's own `--image-pkg` / `--overlay-pkg`);
  - the overlay record's `image_root` must be its package's repo root.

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
  - **v7's scorer rescored them on a copy (2026-11-08, `tests/out/rescore_rehearsal3/`, MEASURED):**
    - all 11 JSON records pass v7's strict schemas with no violation;
    - as multisets, v7's findings equal v6's in every arm and the final score, and without the 6 copy-path findings they
      equal the original records; only their order differs (v7 reads the server log before the arm record);
    - there is no package or schema finding, the label is unchanged, and all 75 receipt files are md5-identical before
      and after.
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
| STAGE 2 FAIL, or no record | NOT RUN (no fetch, no Part B) | **20** |
| STAGE 2 PASS | NOT RUN: the handoff checks or the free-space check refused | 21 |
| STAGE 2 PASS | the stage 3 verdict: PASS (smoke) 0, FAIL 1, INCOMPLETE 3, FETCH FAILED CLOSED 4, INVALID 7 (since v13: no NOT SEPARABLE 5; a record that says it is INVALID) | that code |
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
- Stage 3's verdict table is v2's without NOT SEPARABLE, and the 13.9 % reading of a smoke PASS is v2's (20 held-out
  items). Section 5 says where the validation rules fall in it.
- **v14: the report-only additions (section 10) are not in this table.** Neither verdict reads them, and the job exit is
  the code above whatever they record (`REPORT_ONLY.md` lists their findings apart).

## 5. Stage 3 on the one-build patch (v14, v15): Part B on the one build, two iso1024 runs per item

**The verdict (STAGES.md stage 3):** Part B on the one build, unchanged in its rules: at least 20 held-out (layer, rank)
items (`manifest/items.json`: the 20 Part B items of v2, sealed selection unchanged), no false fallback, every planted
defect caught against the main build's bounds `MAIN_BOUNDS` = (0.130, 2.70e-3), every mixed-route mutant caught and the
clean mixed statistic below `MIXED_BOUND` = 2^-4, no crash or nonfinite output, one real hook path with finite,
runner-equal forwards at T = 1, 8, 33, 400. A smoke PASS bounds the per-item false-fallback rate only at 13.9 %
(one-sided 95 %, 0 of 20).

**v14: both iso1024 runs of the patch's self-test, under the same bounds** (Yannic, 2026-11-09). Every item runs the
batch as 32 runner calls of 32 rows (`t32`) and then as one call (`main`), the production order of `selftest._check_blocks`.
Every clean block of both runs must lie inside `MAIN_BOUNDS`, and each of the five planted defects must be caught in both
runs (ten defect records per item). Applying the main bounds to the 32-row calls is Yannic's decision, not a new
calibration: v12's real-weight run measured the same 32-row arithmetic (then on a second build) with its clean maxima at
0.27 (bias) and 0.09 (excess) of these bounds and every planted defect at least 3.58x outside (CLAIMED to carry over to
the one build; this job is its first real-weight measurement).

**What v13 removed, and why (BOXJOB_HANDOFF.md section 4):**
- **Part A** existed only to calibrate `SMALL_BLOCK_BOUNDS` for the small build. The one-build patch has no small build
  and no `SMALL_BLOCK_BOUNDS`, so there is nothing to calibrate: no stage `10_part_a`, no `m0e_probe.py part_a`, no
  `m0e_score.py part-a`, no frozen artifact, no NOT SEPARABLE verdict (exit 5).
- **Part B takes no bounds:** no `--bounds` / `--bounds-sha256`, no "Part A scorer exit" gate; Part B runs after a clean
  warm-up (`run_m0e.sh`). Its stage record has no `small_bounds` / `bounds_sha256`.
- **The finalizer** rewrote `SMALL_BLOCK_BOUNDS = None` into the calibrated tuple; that line does not exist, so the run's
  patch is the scored patch with no post-run byte change. STAGES.md's "reviewed finalizer" exception does not apply.
- **The four Part A items** (L1.r0, L31.r3, L59.r2, L59.r6) and their 31 fetch entries are dropped (the handoff's
  recommended option; their layers 1, 31, 59 are used by no Part B item): `tools/make_plan.py` with `PART_A = []`
  regenerates the plan; it equals v12's minus those entries, every other entry and key equal (`tools/seal_v13.py` checks
  it): 110 entries, 18,119,479,296 B (was 141, 21,743,400,960 B).

**What changed in the records (handoff section 5) and the scorer's schemas, only where the producer's record changed:**

| record | field | v12 | v13 | v14 |
|---|---|---|---|---|
| `01_warm/run/stage_warm.json` | `built` | 2 times | 1 time (schema `n=1`) | as v13 |
| same | `bounds_before`, `bounds_after` | `{small: null, main, mixed}` | `{main, mixed}`; the warm-up opens and restores two gates | as v13 |
| item `path` | `defines`, `names` | 2 lists, 2 names | 1 list (empty for LUT), 1 name (`n=1`) | as v13 |
| item `path` | `sequence` | 32 x `["small", 32]` then main 384/384/256 | main 384/384/256 only; choices `{main}` | 32 x `["main", 32]` then main 384/384/256 (one extension, so every launch is `main`); choices `{main}` |
| item `path` | `cuda_sha256` | `2db4a3d2...` | `2a541f34...` | `b3a158ce...` |
| item `clean` | | `{small, main}` | `{main}` | `{t32, main}`, both judged by `MAIN_BOUNDS` |
| item `defects` | | 10: 5 defects x {main, small} | 5, build `main` | 10: 5 defects x {main, t32}, all judged by `MAIN_BOUNDS` |
| item `build` | | `realprobe.build_of` | a local mapping of the one define tuple (section header) | as v13 |
| `20_part_b/run/stage_part_b.json` | `small_bounds`, `bounds_sha256` | present | absent | absent |
| `summary.json`, `SUMMARY.md` | `part_a`, the "Small-build bounds" line | present | absent | absent |

The record keys `t32` and `main` name the two runs of the one build, not two builds: `path.names` and `path.defines`
hold one entry. The scorer recomputes the expected sequence and rejects any other (`tests/fixtures_scorer.py` Y6-Y8:
v13's sequence, the runs labelled `t32` in `path`, 31 calls: INVALID).

**REPORT ONLY, not part of this verdict (section 10):** the decode-width rows (T = 1 and T = 8) and the t32 / t1024
margins. v15: the decode rows are their own step's records in `25_decode/`, after Part B is saved; Part B's item records
carry none, and their schema is v13's strict one again (a `decode_rows` field there is malformed: INCOMPLETE).

**Kept (MEASURED by `tools/seal_v15.py`, AST-identical to v2's, v12's and v13's):** `MAIN_BOUNDS`, `MIXED_BOUND`, `REQUIRED`,
`MUTANTS`, `NATIVES`, `BUFFERS`, `HOOK_WIDTHS`, and the per-item rules on the main build. `R` (Part A's separation
ratio) is gone. **Pinned to the handoff:** `EXPECTED_PATCH_MD5`, `CUDA_SHA256`, `CUDA_SHA1_TAG`, `SEQUENCE` (v14: the
32 x 32-row calls first), `MAIN_DEFINES`
(empty: the constant defines are fixed in the source), `FAMILIES`, `CODES` / `ORDER` without NOT SEPARABLE.

**The run identity check moved:** v2-v12 checked `patch_md5.txt` and `cuda_sha256.txt` inside Part A's scoring; v13
checks them in `final()` directly (`run_identity`, INVALID on a mismatch; `tests/fixtures_scorer.py` R23, R24, X6, X7).

**Caps:** warm-up 420 s and Part B 420 s inside the stage 3 window of min(start + 960 s, HARD_END), as before; the Part A
cap of 240 s is gone. No deadline changed.

**Stage 3 record validation (v4, Sol B1 and suggestions; tests `tests/fixtures_scorer.py` V1-V8d):**
- **Impossible statistics are INVALID.** Excess (`selftest.block_stats`: the L2 of non-negative overshoots over a
  positive reference norm) and the mixed statistic (`selftest.mixed_statistic`: a norm over positive route weight times
  sqrt(H)) cannot be negative. A negative value is an impossible record, INVALID wherever it appears:
  - a clean block, in the warm-up or in Part B;
  - either statistic of a defect record;
  - a mixed clean or mutant value.
- **Excess detection is one-sided:** detected iff value >= bound, as the gate's `excess < bound`. Only bias, a signed
  statistic, uses its absolute value, in Part B's detection.
- **Both statistics on every defect record.** The probe records both (`m0e_probe.py:254`), so a missing or nonfinite
  unselected statistic is INVALID.
- **The completed inventory must equal the planned one.** A tag in `items_done` that is not planned is an unplanned item,
  INCOMPLETE (v2's verdict table).
- **Mixed-mutant witness:** a mutant counts as rejected only if its value is recorded as null and its witness is
  exactly "AdmissionRejected: mixed routes: " plus one of `selftest.mixed_statistic`'s three messages (the runner raises
  none). Any other witness, or a witness beside a value, is INVALID. **v5 (Kimi 3):** the value key must be present. An
  absent value beside a valid witness is INVALID, because `m0e_probe.py:307` always writes the null.
- **v6 sweep:** the hook's `natives_freed` must be a list (V11a) and its `update_refusal` a str holding the refusal (V11b),
  else FAIL (the hook check). The warm-up's `built` must be a list of the builds' times (V11c; v13: one), else
  INCOMPLETE. These are the probe's types; in v5, a dict, a list or a 2-character string stood in for them.
- **v5 sweep:** a Part B stage record without its `items_failed` list is INCOMPLETE. The probe always writes it
  (`m0e_probe.py:431`); v4 read an absent list as "no failures".

- **v7: strict schemas at load (Yannic's decision B; `box/m0e_score.py`, `box/strict_schema.py`).**
  - **Which records.** Every record the verdict reads is checked once at load against its producer's schema:
    - `box/m0e_probe.py`: the warm-up and Part B stage records (DONE or CRASH), each item record (Part B in two
      shapes: admitted, or refused with only its admission, meter and envelope, as `part_b_item` returns early);
    - the pinned fetcher `hfrange.py` (`fetch_state.json`, with this packet's fetch plan's groups, items and mirror);
    - `rp_lib.sh` (`cleanup_receipt.json`, with the launcher's container and scratch names).
  - **The category of a violation is the rule text's:**
    - INCOMPLETE by default: a missing or malformed record, memory, phases, clean inventory, admission or stage record;
    - INVALID for path records, defect records (with their inventory), mixed-mutant records, impossible negative norms,
      the warm-up thresholds (v13: Part B has no bounds or hash);
    - FAIL for the hook record (the hook check, v6 rule);
    - a required defect without its record is INCOMPLETE.
  - **The rejected unit is withheld from every decision.** A unit is one subtree of a record, such as its path, clean,
    defects, mixed, hook, admission, memory or phases. A violation outside every unit rejects the whole record, which is
    then counted as present but rejected, never as missing.
  - **The schema reports every violation in a unit,** so a withheld unit can hide only a lower-ranked finding of that
    same unit, never raise the verdict to PASS.
  - **Producer certainties now checked:**
    - the defect positions (`row` 167, `group_start` a multiple of 16 up to 4080, K-scale16 on expert 5 with 16
      k-blocks, doubled + halved = 16);
    - the planted constants (share 0.465, factors 1 +/- 3.8e-3);
    - finite doses >= 0;
    - each phase list's minimum (an admitted item ran verify_banks and `_reference`);
    - the probe's `items_planned` equal to the sealed plan;
    - a "complete" fetch state with every planned item and byte done.
  - **Real records:** the CPU dry run of the real probe code (`tests/dryrun_probe_cpu.py`) writes path, defect and mixed
    records that pass these schemas with no violation (`tests/schema_vs_dryrun.py`, MEASURED). The stage and item
    envelopes, `item_meter`, admission and the hook need CUDA and rest on the probe's source alone (REPORT, unverified).
- **v7, Sol's v6 review finding 6** (each reproduced as a named fixture, W1-W5, and failing on v6's scorer first):
  - a hook forward width `true` is FAIL;
  - a warm-up `built` of `[null, {}]` is INCOMPLETE;
  - `items_done` as a mapping is INCOMPLETE;
  - boolean memory counts are INCOMPLETE;
  - an admitted item's empty `inverse_s` or a negative phase time is INCOMPLETE.
- **The mutation test** (`tests/mutation_scorers.py`) applies Yannic's mutation list to every field of every record of
  both passing fixtures and runs the full scorer on each. No mutation scores PASS outside its explicit, justified
  whitelist; the counts and the whitelist are in REPORT section 2 (v14: the report-only fields are counted apart and must
  leave the verdict and summary.json unchanged, section 10.4).

**Finalizer:** removed in v13 (above). v4-v12's finalizer preconditions are history (`serving/m0e_20261105_v12/PREREG_m0e.md`).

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
3. **Order:** inside stage 3, the container and its CUDA check (v14: `b3a158ce...`) come before the fetcher and the NVML
   sampler, so the M0e build-cache check (since v13: no `sgl_muse_wgs_moe_*` directory) runs before any byte is fetched. The
   fetch still overlaps the warm-up.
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

**v15: the budget, re-derived as v14's with the decode rows in their own step and the companion's own tree copy
(durations CLAIMED; the arithmetic and the v12 times MEASURED):**
- **MEASURED, v12's H200 stage 3 of 2026-11-08** (`h200/results/m0e_20261108T210612Z/raw_results/`, stage records and
  `batch_env.txt`):
  - stage 3 started 21:56:07Z; warm-up 154 s, with `built` at 67.7 s and 131.9 s, so the second (small) build took 64.2 s;
  - Part A 15 s (4 items, 6.3 s of item time); Part B 39 s (20 items, 30.3 s of item time); Part B ended 21:59:49Z, so
    stage 3 ran 222 s up to Part B's end;
  - the fetch (21,743,400,960 B) completed in 74.9 s, inside the warm-up;
  - the launcher started at 21:44:11Z, so preflight, tree and stage 2b with its handoff took 716 s;
  - the whole session, per T3's `serving/m0e_20261105_v12/STAGES.log`: 21:42:53-22:00:38Z, 1,065 s = 17.75 min.
- **v14's stage 3 (CLAIMED):** 222 s minus the second build (64 s), Part A (15 s) and its scorer (about 2 s), about
  141 s; at most v12's 222 s if none of that saving shows. v12's measured Part B (39 s) already contained the 32-row
  calls per item (then on the small build), so restoring them on the one build adds nothing to this estimate: v13's
  estimate had not subtracted them either. Their time on the one build is not measured yet; the estimate assumes it is
  close to v12's small build (CLAIMED). The fetch is 3.6 GB smaller than v12's and stays inside the warm-up.
- **The report-only additions (section 10; CLAIMED):**
  - v15, the decode step, after Part B: its process start and imports, the libraries from the container's build cache,
    then per admitted item the layer from the scratch, the banks, the FP64 reference and 64 launches. v12's Part B item
    took 1.5 s (30.3 s / 20, MEASURED) for its admission, reference and roughly 250 launches, so about 1-2 s per item:
    [30, 70] s in all, under its own cap of 180 s and its deadline 360 s before HARD_END (v14 had [1, 10] s inside Part B);
  - the companion: v15 adds its own tree copy (the launcher copies the same 84 MB in seconds; [5, 30] s). Then its
    container (about 5-10 s), the pytest probe (seconds), the CPU files (10-30 s; GPU_RUN.md: "takes seconds") and the
    GPU file (300-420 s cold, GPU_RUN.md's 5-7 min; three cold builds about 3.3 min), the teardown and the report
    (5-15 s): [335, 510] s, after the verdicts and inside the stage 3 window (it ends 90 s before HARD_END).
  - The expected schedule fits the 960-s stage 3 window: at the high end, stage 3 222 + the decode step 70 + the cleanup
    and verdicts 50 + the companion 510 + its reserve 90 = 942 s; the GPU file's cap is then still 430 s (above the 420-s
    upper estimate).
- **Rows against the 90 GPU-min of Yannic's GO** (v14's, carried over to v15; one H200; $ at the $3/GPU-h price
  ceiling, the most the price gate lets through):

| row | formula (s) | GPU-min | vs 90 | $ at the $3 ceiling |
|---|---|---|---|---|
| **expected**: section 7's v4 durations, stage 3 re-derived, plus the decode step and the companion | (63+30+10+743+[141,222]+46+4+[30,70]+[335,510])/60 | **23.37 to 28.30** | below, by 66.63 to 61.70 | 1.17 to 1.42 |
| v12's measured session minus the removed work, plus the additions | (1,065 - 81 + [365,580])/60 | 22.48 to 26.07 | below, by 67.52 to 63.93 | 1.12 to 1.30 |
| patched arm cold too | expected + 303 | 28.42 to 33.35 | below, by 61.58 to 56.65 | 1.42 to 1.67 |
| **every arm cold** | expected + 606 | **33.47 to 38.40** | below, by 56.53 to 51.60 | 1.67 to 1.92 |
| (v14: expected, every arm cold) | v14's rows | 22.80 to 26.80; 32.90 to 36.90 | | 1.14 to 1.34; 1.65 to 1.85 |
| (before the additions: expected, every arm cold) | as v13 | 17.28 to 18.63; 27.38 to 28.73 | | 0.86 to 0.93; 1.37 to 1.44 |
| bounded rows a-e (unchanged deadlines, below) | stop_plan.py | 78.25 to **84.67** | below, by 11.75 to 5.33 | 3.91 to 4.23 |
| the session's last local command (arithmetic ceiling) | S+5,170 s | 86.17 | below, by 3.83 | 4.31 |

- **The bounded rows do not move:** they come from the deadlines (`stop_plan.py`, `run_m0e.sh`'s HARD_END and stage 3
  window), which v13, v14 and v15 leave unchanged (`run_m0e.sh` differs from v13's in comments, the CUDA pin and the
  marked report-only lines, none of which sets a deadline). v15: the decode step ends by HARD_END - 360 s, and the
  companion runs after the verdicts and ends 90 s before HARD_END. So the worst case was already the launcher running
  to HARD_END. Removing Part A shortens the expected run, not the worst case; the report-only additions lengthen it.
- **v12 and earlier, with Part A (history, kept below):** the v4 table with stage 3 at v2's CLAIMED 400 to 560 s.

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

- **Yannic's decision, 2026-11-08 ~10:12 UTC (AskUserQuestion), as given (it named the v5 job; carried over to v6 at
  11:05:16 UTC, and to this v7 job by decision C, with the same conditions; decided, not pending):** "GO for ONE H200
  start for stages 2b + 3 of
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
    **The ceiling is arithmetic:** they end by S+5,080 + 90 = S+5,170 s at most, 86.167 min, below 90 by 3.833.
    **MEASURED, one scenario, not the bound:** Kimi's fake-clock audit with hanging commands ended at S+5,169.2 s =
    86.153 min (`tests/out/kimi_scripts/on_v12/post_watch_audit.json`; the same script on v7 is in
    `serving/m0e_20261105_v7/tests/out/kimi_scripts/on_v7/`). Neither number shows that the cloud actually stopped
    billing; that rests on the stop sequence, `STOP_NOT_CONFIRMED` and the manual stop.
  - **These three are PC-side commands, not VM work.** When they run, the VM is already STOPPED, or
    `STOP_NOT_CONFIRMED` was declared.
- **Both limits are enforced in code already; no bound was widened and none is added in v5, v6 or v7:**
  - **The 90 GPU-min:** the session's absolute deadlines (`box/operator/stop_plan.py`: `CONFIRM_END` = S+5,080) and the
    independent systemd-user fuse, armed before the start (S+4,840, stop timeout 180 s), end every stop and status
    command by 84.67 GPU-min (B4; `tests/test_stop_plan.py`). The session's last local command ends by S+5,170 s =
    86.167 min at most (arithmetic ceiling; 86.153 is one measured scenario), above.
  - **The price:** `box/operator/session.py:207-213` refuses the start unless there is exactly one eu-north1 `gpu-h200-sxm`
    quote, finite, in USD per GPU hour, with 0 <= price < 3. It must be used within 20 s (`:225`).
  - **Not bounded from our side:** a cloud that never honours a stop. Then `STOP_NOT_CONFIRMED`, and Yannic stops the VM
    from the Nebius console.
- **v5, v6 and v7 change no deadline, cap or duration:** `remote_preflight.sh` is v4's bytes; `stop_plan.py` is v4's code
  (v7 changes two comment / docstring lines; AST-identical apart from docstrings, `tools/seal_v14.py`); `session.py`
  differs from v6's only in its paths and the one release call (decision A). The rows are v4's. v8 to v13 change no
  deadline, cap or duration either (`tools/seal_v13.py`: `session.py`, `stop_plan.py`, `remote_preflight.sh`, `flow.sh`
  and the launcher's deadline lines are v12's apart from the packet path; v13 removes only Part A's stage cap of 240 s
  inside the unchanged stage 3 window). Nor do v14 and v15 (`tools/seal_v14.py`, `tools/seal_v15.py`: `session.py`, `stop_plan.py` and
  `remote_preflight.sh` are v13's bytes apart from the packet path; `flow.sh` and `run_m0e.sh` differ from v13's only in
  comments, the CUDA pin and the marked report-only lines, none of which sets a deadline).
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
  - that the box's idle check cannot stop the job while the guard runs, and v7's guard contract with its residual cases
    (`tests/test_idle_guard.py`, section 1);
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
  S+4,660, and skipped at or after it (v7: the flag then stays, covered by the stop sequence and the fuse, section 1 R2);
- stop attempt 1 by S+4,661 (120 s);
- attempt 2 by S+4,790, cut at S+4,835; no session stop command at or after S+4,835, also on entry;
- fuse at S+4,840 (stop 180 s, then status 60 s);
- watching ends at S+5,080, absolute, also on a late entry.

If the VM is not STOPPED by then: `STOP_NOT_CONFIRMED`, and Yannic stops it from the Nebius console. A cloud that never
honours a stop has no bound from our side.

**Cheaper failure paths (CLAIMED):**
- the live idle script is neither known version: the session stops before the sync, about 2 to 3 GPU-min;
- a flag on the box that decision D does not delete (section 1, R7: of this boot, not a regular file, or btime
  unreadable): the guard refuses, the launcher exits 2 seconds after its start, and the session fetches and stops: about
  3 to 4 GPU-min;
- setup refused, e.g. the overlay differs from a55ab7d5: about 4.3 GPU-min;
- stock_a never healthy: about 14.5;
- a failed stock_b or patched arm: in between.

## 8. Pins

`PINS_m0e.md5` lists every input the launcher reads:
- this prereg and the patch;
- `box/run_m0e.sh`, `flow.sh`, `detached.sh`;
- the stage 2b scripts (`stage2b_arm.py`, `make_overlay_m0e.py`, `stage2b_score.py`, `stage2b_handoff.py`, `verdicts.py`)
  and the idle guard (v7: `idle_guard.py`) with the scorers' shared schema module (`strict_schema.py`);
- the stage 3 probe and scorer (v13: re-pinned to the one-build patch; v14: to 8c74d628 with the 32-row calls);
- v14/v15 REPORT ONLY: `box/report_only.sh`, `box/companion_tree.sh`, `box/companion.py`, `manifest/a55ab7d5_test_pytest.ini` and the companion's 8 test
  files (`serving/m0e_reshape_20261109_v4_companion/test/...`, the md5s of its MD5SUMS; synced by `SYNC_FILES.txt`'s new
  line). They are pinned because the launcher reads them: a missing or changed one refuses the whole job at its start,
  like any other pin;
- the operator `session.py` and `stop_plan.py`;
- the manifests: items, fetch plan, tree, the a55ab7d5 file list, symlinks, base originals and their md5s;
- the five tiny_muse tools;
- the nine reused pinned files of v2.

`MD5SUMS_m0e` covers this directory except `REPORT.md`, `STAGES.log` and `tests/out/`. The operator files outside PINS
(`remote_preflight.sh`, `host_memory.sh`, `check_pins.template.sh`) are covered by MD5SUMS, and `check_pins.sh` compares
the ops copies with them.

## 9. Exemption: numerics only (GRANTED by Yannic, 2026-11-08 ~10:12 UTC; carried over to v6 to v12; granted for v13 by its GO, 2026-11-09 ~00:20 UTC; for v14 by its GO for md5 8c74d628; carried over to v15, the same md5)

**Requested (v4's text, unchanged), and now granted:** that the standing rules for timing work are not applied to this job:
- renamed A/A;
- balanced arm order;
- the P4 clock gate;
- the per-kernel nsys pass on both arms.

**Yannic's decision, 2026-11-08 ~10:12 UTC (AskUserQuestion), as given:** "Numerics-only exemption (section 9): GRANTED
for this job, exactly as requested there (renamed A/A, balanced arm order, P4 clock gate, per-kernel nsys pass not
applied)." It was given for the v5 job and covers nothing beyond these four rules. **It carries over to v7 (decision C),
to v8, to v9, to v10, to v11 and to v12 with the GO. Yannic's v13 GO granted it for v13 ("numerics-only exemption as
before"); Yannic's v14 GO (header) grants it for this job, md5 8c74d628c594bf6cc44854312005b360 ("numerics-only
exemption"). Decided, not pending.**

**Basis (CLAIMED):**
- **Neither stage makes a timing, speed or performance claim,** and no verdict compares durations.
- **Stage 2b has stock controls, for output comparison only.** Two stock servers (stock_a, stock_b) are the controls of
  condition 2. The fixed order stock_a, stock_b, patched is part of that condition's definition (patched against the
  first stock run, STAGES.md), not a timing design. Its other conditions are token counts, package identity and log
  lines, none of which depends on clocks or order.
- **Stage 3 has no second arm.** Its verdicts are bit-level and statistical numerics on one GPU from deterministic builds
  (v2-v12: `-DOKC_DET=1`; the one-build patch fixes its former constant defines in the source, CLAIMED from the
  builder's REPORT).
- **Seconds are diagnostics, except one cap.** Admission seconds, phase times and startup seconds are budget
  diagnostics, compared with nothing and never a verdict input. The one exception (v9, Sol's v8 finding 3 note): a
  stage 2b server must be healthy within its window (section 2, at most the sealed 600 s), a pass/fail cap on readiness;
  no verdict compares durations between arms or runs.
- **An nsys pass** would spend box minutes without informing any verdict.

## 10. Report-only additions (v14; Yannic, 2026-11-09 ~09:45 and ~09:55 UTC; v15: Sol's re-check of v14): never a verdict input

**The rule:** nothing in this section enters either verdict or the job exit, and nothing in it may cost a verdict its
inputs or its mandatory time. The reasons are structural, not promises:
- the decode rows run in their own process only after Part B's records and exit code are saved, write only `25_decode/`,
  and end before the mandatory reserve; every verdict input is archived before them and restored if anything changed it;
- the companion runs after both verdicts are written, so after the mandatory cleanup, in a container that cannot write
  them, with its own tree copy and one deadline;
- every scorer is shown, by fixtures and source checks, not to read either addition.

A finding here goes to Yannic and both reviewers, in `REPORT_ONLY.md` (first line: the count), in SUMMARY.md's last
section and in the launcher's log, and is never a verdict.

**v15: Sol's re-check of v14 (`serving/m0e_20261109_v14/REVIEW_v14_sol.md`, FIX FIRST) found two ways a report-only
addition could still move a verdict; both are fixed here.**
1. **Decode rows inside Part B.** In v14 they ran inside `part_b_item`, before the item's meter synchronized and before
   the item was saved. A sticky CUDA error there lost every item: Sol's CPU reproduction gave 0 saved items and
   INCOMPLETE, against 20 and PASS for the control. v15 moves them to their own process after Part B (10.1).
2. **The companion's pre-cleanup snapshot.** In v14 it ran before the cleanup, with caps clipped only to HARD_END. Sol's
   file-clock reproduction (HARD_END 1000, stage 3 ends at 850) spent the cleanup's time: cleanup unverified with the
   scratch present, INCOMPLETE. v15 has no snapshot: the companion builds its own tree copy after the verdicts (10.3).

The fail-first fixtures are `tests/test_report_only_isolation.py` (Sol's two reproductions through the producer chain and
the real cleanup; on v14 they fail D1-D3 and R1, on v15 they pass) and the scorer cases Z1-Z18 (10.4).

### 10.0 The mandatory reserve (v15)

What the cleanup and the two final scorers may take, summed from their own caps (`box/run_m0e.sh` cleanup and
final_verdicts, the pinned `rp_lib.sh`):
- `stop_fetcher` 30 s; two `docker exec rm` 2 x 20; the scratch removal 40 + 10 (sudo); two chowns and two `docker rm`
  4 x 20; `sudo chown` 15; the tree removal 10; the stage 2b `docker ps` 10; `rp_verify_cleanup` 10: 245 s;
- `m0e_score.py final` 60 and `verdicts.py` 30: 90 s;
- 335 s in all, plus 25 s for their unbounded short steps (`du`, `find`, the idle guard's stop): **MANDATORY_RESERVE =
  360 s** before HARD_END (CLAIMED as an upper bound; v12's measured cleanup took tens of seconds).

The decode step must end by HARD_END - 360 s at the latest, every one of its steps at its cap. With less spare time it
does not start, and that is a report-only finding. The companion runs only after the cleanup and the verdicts, so it
cannot take their time.

### 10.1 Decode-width rows (Opus's final re-check of 8c74d628, note N2; v15: their own step)

- **What runs** (`box/m0e_probe.py` `decode` stage, `stage_decode`, calling `decode_rows`):
  - its own process (`m0e_probe.py decode` in the stage 3 container), started by `box/report_only.sh` `decode_report_only`
    in `s3_run` after Part B's process has exited, its records and exit code are on disk and the fetcher is stopped;
  - for each item Part B admitted (read from Part B's saved record, read only), in plan order: the real layer from the
    fetched scratch, the FastMoe without checks (`build_fast`, as for the planted defects; the library from the
    container's build cache), the item's iso1024 inputs and FP64 reference, then `decode_rows`;
  - `decode_rows`: for T = 1 and T = 8, 32 runner calls, one per local expert e, each of iso1024 block e's first T rows.
    One local route per row, so T tokens of one expert, one n-tile: the 1-n-tile per-segment instance `wgs_seg<PB, 1>`
    that decode uses at 1-8 tokens and no load-time launch reaches (the load-time self-test runs 4 n-tiles and wider);
  - CLAIMED, not simulated here: with one expert's work spread over the whole grid, these launches split stream-K units
    into three or more shares, as the 32-row calls do;
  - the admission path and the patch's self-test are untouched (no patch byte changes; Part B no longer calls
    `decode_rows` at all, `tools/seal_v15.py` checks it).
- **Statistics:** `selftest.block_stats` (the block check's statistics) against the item's FP64 reference rows, per expert
  (blocks = 32: 1 row per block at T = 1, 8 rows at T = 8) and pooled over all 32 experts (blocks = 1).
- **Recorded in `25_decode/`** (Part B's item records carry nothing of it):
  - `run/items/<item>.json`: `{item, decode_rows, seconds, utc}`, written as soon as the item is done;
  - `run/stage_decode.json`: the planned, done, failed and skipped items;
  - the launcher's receipts: `cap`, `exitcode`, `seconds`, `decode.log`, `verdict_inputs_before.md5`,
    `verdict_inputs_after.md5` and `verdict_inputs.txt`, or `not_run` with the reason.
- **Reported** in `report_only.json` and SUMMARY.md's last section: per item and width, the values and fractions of
  (0.130, 2.70e-3), the worst expert, [min, max] over the items, and the step's own receipts.
- **Findings:**
  - not run (and why), a timeout or an abnormal exit, an item's error;
  - a nonfinite output or statistic; a per-expert or pooled value at or above a MAIN bound;
  - a missing or malformed record (its own schema, `decode_rows_schema()`);
  - a verdict input that the step changed (restored from the archive, or a failed restore).

  The MAIN bounds were set for 32-row blocks. Single-row common-mode shifts up to 1.35 grid steps were measured earlier
  (DESIGN_m0e_selftest.md section 5), so a per-expert fraction above 1 at T = 1 or T = 8 is expected to occur and is not
  by itself a defect; the pooled rows and the excess are the comparable figures.
- **Its time** (`box/report_only.sh`, CLAIMED bases):
  - one deadline: the step ends by HARD_END - MANDATORY_RESERVE (10.0) at the latest;
  - worst case at every cap: archive 20 + list 20, the process cap + 25 (outer KILL), a `pkill` 10, the after-list 20,
    a restore 50: cap + 145 s. So the process cap is min(180 s, the spare time - 145 s), and the step does not start
    with a cap below 60 s;
  - the process: TERM inside the container at its cap, KILL 15 s later, KILL from outside at the cap + 25 s, then a
    `pkill` of any leftover decode process in the container. Its `--budget-s` (cap - 20 s) stops it starting new items.
- **Isolation (why it cannot move a verdict):**
  - Part B is finished: its process has exited, its records and exit code are written, and nothing verdict-relevant runs
    on the GPU after the decode step. A crash, hang or CUDA error ends in the decode process; the cleanup then removes
    the container, as for any stage (residual coupling of v14's 10.1 is gone);
  - every record a verdict reads (`01_warm`, `02b_tiny`, `20_part_b`, `30_stage3`, `fetch`, `patch_md5.txt`,
    `cuda_sha256.txt`) is archived and listed with md5s before the process, and listed again after. If anything differs,
    those paths are deleted and the archive put back, and the result is a prominent finding;
  - the step ends before the mandatory reserve, so the cleanup and both scorers keep their full time;
  - it has no `exit`; a TERM during it is handled by the launcher's existing signal path, as during any stage.

### 10.2 The t32 / t1024 margins (note N3)

- From the records the verdict already reads (`clean.t32`, `clean.main`, and the defects of both runs), the report gives
  per item and as [min, max] over items:
  - each run's clean max |bias| and max excess as fractions of the MAIN bounds;
  - the weakest planted defect of each run as a multiple of its bound.
- The record keys stay `t32` and `main`; the report names the one-call run t1024, as the admission log does.

### 10.3 The companion SM90 GPU regression test (Sol's final re-check of 8c74d628, FIX FIRST on this item)

- **The test:** `serving/m0e_reshape_20261109_v4_companion/` (README.md, GPU_RUN.md):
  - the GPU file `test/registered/kernels/ops/moe/test_muse_spark_wgs.py`, 141 cases, sm_90a;
  - the seven CPU files, which run against the real SGLang modules in the image, closing the "16 stand-in modules" gap.
- **When:** `final_verdicts`, after `verdicts.py` has written VERDICTS.md and verdicts.json, so after the mandatory
  cleanup, and before the launcher exits. It runs only if all of these hold (`box/companion.py eligible`):
  - the cleanup was verified;
  - the job exit is 0;
  - verdicts.json says STAGE 2 PASS and PASS (job_exit 0).

  So it never runs after a failed stage 2b or stage 3. When it does not run, `40_companion/not_run` holds the reason; a
  not-run after both verdicts passed is a finding.
- **One deadline for the whole step** (v15): HARD_END - COMP_RESERVE (90 s; the reserve is for its own teardown, record
  and report). With less than 120 s left before that deadline it does not start (a finding). Every part below is clipped
  to it.
- **Where:**
  - **Its own tree copy** (v15; v14's pre-cleanup snapshot is gone). `box/companion_tree.sh` builds it in
    `/tmp/m0e_ctree_*` by exactly the launcher's steps:
    - `serving/sglang/python/sglang`;
    - the three a55ab7d5 originals restored;
    - every file a55ab7d5 does not have removed, its symlinks recreated;
    - the exact a55ab7d5 file list required, and the originals' md5s;
    - `git apply` of this packet's patch, then `manifest/tree_m0e.md5`.

    It runs under ONE `timeout --signal=KILL` (its process group) of min(180 s, the time left - 30 s). A copy not built
    and verified in time means the step does not run (a finding).
  - **The test files.** Only then are the companion's 8 files and a55ab7d5's `test/pytest.ini` (the one config on their
    paths, `asyncio_mode = auto`; `manifest/a55ab7d5_test_pytest.ini`) copied into that copy. The tree of stages 2b and
    3 never holds them.
  - **The container.** It is its own, started from the judge image `lmsysorg/sglang:dev-muse-spark-open` with
    `--pull=never --gpus all`:
    - the copy is mounted read-only, with `PYTHONPATH=<copy>/python`;
    - only `40_companion/` is writable;
    - the repo and the results dir are not mounted;
    - `TORCH_EXTENSIONS_DIR` is fresh inside the container, so the builds are cold, as in CI.
  - **Nothing is installed:** a judge image without pytest is a finding ("not run: pytest is not importable").
- **Commands** (GPU_RUN.md, `-p no:cacheprovider`, from the copy's root):
  1. `env CUDA_VISIBLE_DEVICES= python3 -m pytest -v -p no:cacheprovider --junitxml=40_companion/cpu_companion.xml
     test/registered/unit/layers/moe/muse_spark_wgs test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py`;
  2. `env CUDA_VISIBLE_DEVICES=0 python3 -m pytest -v -p no:cacheprovider --junitxml=40_companion/gpu_companion.xml
     test/registered/kernels/ops/moe/test_muse_spark_wgs.py`.
- **Time limits (CLAIMED bases; GPU_RUN.md "Runtime and cost"):**
  - each command has its own hard timeout: TERM inside the container at the cap, then KILL 15 s later; KILL from outside
    at the cap plus 25 s;
  - GPU cap 600 s: the companion's own estimate is 5-7 min cold, so this is 7 min x 1.43 (`est_time=360` is registered);
  - CPU cap 120 s; pytest probe 30 s; container start 120 s; tree copy 180 s;
  - the GPU run does not start with less than 300 s left (the lower estimate): that is a finding, "not started".
  - HARD_END here is stage 3's (its start + 960 s, or earlier). The companion therefore adds no deadline, and the bounded
    budget rows do not move (section 7).
- **Recorded in `40_companion/`:**
  - `cpu_companion.log` / `gpu_companion.log` (the full pytest output), the `.xml` JUnit files, and per run `.rc`,
    `.seconds` and `.cap`;
  - `tree.rc`, `tree.seconds`, `tree.cap`, `tree.log`, `tree_files_before_patch.txt`, `tree_patch_md5.txt` and
    `tree_removed.txt` (v15);
  - `pytest_version.*`, `files.md5` (the copied bytes), the container name and its removal check;
  - `companion.json` (`box/companion.py record`): the facts, the per-case counts from JUnit (cases, passed, failed,
    errors, skipped, the non-passing names) and the findings;
  - then `REPORT_ONLY.md` (`box/companion.py report`).
- **Findings:**
  - not run although both verdicts passed (no time, the tree copy, the container, no pytest);
  - the GPU run not started for time;
  - a nonzero pytest exit, a timeout (exit 124 or 137) or a signal;
  - a missing or unreadable JUnit file;
  - failures or errors;
  - GPU cases other than 141 or any skipped (on SM90 none should skip), or CPU passed other than 72 (GPU_RUN.md
    "Expected");
  - the container not confirmed removed, the copy not removed, or a copied md5 not the pinned one. A container left
    running after a failed removal is a report-only cleanup finding (Sol's note); the session's stop path still stops the
    VM.

  Per GPU_RUN.md: report a failure as written; no bound or expectation is widened.
- **Isolation of the exit code:**
  - `companion_report_only` has no `exit` and returns 0 on every path;
  - a TERM or INT during it only stops it: the container is removed and the copy deleted, then `final_verdicts` exits with
    the verdicts' code (6 if the cleanup was not verified, as before).
  - The idle flag stays honoured: the guard stops refreshing at the cleanup, and the box's check honours the flag for
    90 min after its last refresh (`box/idle_guard.py`). The companion's caps sum to about 20 min, and it never runs past
    the stage 3 window's end.
  - The GPU lock stays held. The watchdog has already ended at the verified cleanup, so the companion's own clipped
    timeouts bound it.
- **Not before the cleanup, and not in the tree of stages 2b and 3:** the companion's tree is built only after the
  verdicts, and the test files go only into that copy (`tests/dryrun_flow.py` S5, S6, S8).

### 10.4 How the scorers ignore both additions (MEASURED by the suites, REPORT section 2)

- **`box/m0e_score.py`:**
  - v15: Part B's item records are strict again: `load` and `load_items` are v13's code (no report-only field; a
    record with v14's `decode_rows` is malformed, INCOMPLETE, fixture Z18). The decode rows come only from `25_decode/`;
  - `report_only()` runs after `summary.json` is written, under try/except (`write_report_only`), and writes only
    `report_only.json` and SUMMARY.md's last section;
  - no code string of `stage2b_score.py` or `verdicts.py` names `25_decode/` or `40_companion/`, and none of
    `m0e_score.py`'s verdict functions names them (`tests/dryrun_flow.py` S7).
- **Fixtures:**
  - `tests/fixtures_scorer.py` Z1-Z18;
  - `tests/test_companion.py` C1-C9;
  - `tests/test_report_only_isolation.py` D0-D3 and R1-R3: the producer chain and the enclosing flow with the real
    cleanup.

  Every bad decode row and every decode-step outcome must leave three things unchanged and appear as findings. The
  outcomes:
  - not run, timed out, crashed, hung, a CUDA error, a changed verdict input;
  - every companion outcome: pass, a GPU-test failure, a timeout, a missing JUnit file, no pytest, a signal, a cut tree
    build, not run;
  - a report section that raises.

  The three things:
  - the exit code;
  - a byte-identical summary.json, with the same verdict on PASS, FAIL and INCOMPLETE runs;
  - stage 2b's score.json, verdicts.json and VERDICTS.md (all three scorers re-run).
- **The mutation test** (`tests/mutation_scorers.py`): every mutation of `25_decode/` and of `40_companion/`, the
  duplicate key included, must leave the verdict PASS and summary.json byte-identical. They are counted apart and
  whitelisted by two justified rules (REPORT section 2). v14's duplicate-key exception is gone with the decode rows'
  move.
