# LOCAL REHEARSAL 2 of stage 2b on the RTX 5070 Ti: NOT a stage 2b pass

Yannic's GO, 2026-11-06 (AskUserQuestion): a second local rehearsal, once only, to run all three arms; a 16 GB container,
about 12.5 GB VRAM, nothing else on the GPU. It is never recorded in `STAGES.log` as a stage result.

**Same as rehearsal 1** (`../local_rehearsal/README.md`: v3's real code, the same five local deviations), plus one
harness-only tolerance:
- an arm whose real, sealed gate fails **only** on the rehearsal's own launcher-wrapper finding, matched exactly
  (`tolerant_gate.py`), continues to the next arm;
- any other finding stops it, as in production.

`test_tolerant_gate.py` checks this: 12/12, MEASURED, before the run. A wrong package, a third sglang package, another
md5, a start that isn't fresh, or a missing record is not tolerated.

The sealed packet is checked with `md5sum -c MD5SUMS_m0e` before the run (it refuses to start otherwise) and after it.
GPU memory above 13,500 MiB, or host MemAvailable below 4 GiB, aborts the run.

## What the scorer should say, stated before the run

- **stock_a and stock_b:** each real gate fails on exactly one finding, the rehearsal launcher wrapper; tolerated.
  Healthy; 3 of 3 and 12 of 12 turns of 220 ids; package proof under the image's root; no `[fast-moe]` line.
- **patched:** the overlay on PYTHONPATH, live.
  - **Package proof:** the server's own maps show the TreeCore `.so` under the overlay's root, with the image's md5, and
    nothing of the image's package. PYTHONPATH is the overlay's on every python process. The overlay's 14 patched files
    have `tree_m0e.md5`'s bytes; the image has a55ab7d5's 3 originals and none of the 11 new files.
  - **Its gate fails on exactly three findings:**
    1. the launcher wrapper;
    2. "patched: want exactly one per-rank summary '[fast-moe] EP rank 0 of 1: 2 experts layers prepared: 0 fast, 2
       stock Marlin (reasons: precondition: 2)', found []";
    3. "patched: want 2 per-layer refusals by _check_ep, found 0".

    Findings 2 and 3 are expected because on a non-SM90 card `_fast_moe_may_run()` is false, so the hook never calls
    M0e and no `[fast-moe]` line is printed (KB, MEASURED in the verification run). These are not tolerated, so the
    flow stops after the patched arm, which is the last arm anyway.
- **Output match:** real ids from all three arms. Stock matched itself on 0 of 3 and 0 of 12 turns in the other thread's
  verification run (MEASURED), so the expected result is **not informative at both loads**. If stock does match itself
  at a load, the comparison applies: patched against stock_a.
- **Final verdict:** "STAGE 2 FAIL (output match: not informative; not agreement evidence)".
  - The expected findings are exactly: the launcher wrapper on all three arms, the two patched log findings, and the
    handoff's MemAvailable below 180,000 MiB.
  - Stage 3 NOT RUN, job exit 20.
- **Any other finding, crash or wrong record is a bug.**

## Result (MEASURED, 2026-11-06 07:49:01 to 07:52:22 UTC; this run counts as the one GO'd run, per T3)

**What ran:**
- **Seal and tree:** the sealed packet verified with `md5sum -c` before the run and after it. The base list and tree
  lines passed: 1 extra file removed, the exact list, the patch applied.
- **Setup:** passed. The overlay matched the reviewed tree; the tiny model was built and verified.
- **stock_a:**
  - cold, healthy after 129 s;
  - c=1 3 of 3 and c=4 12 of 12 turns of 220 ids;
  - package proof: exactly 1 mapped package file, the TreeCore `.so` under `/sgl-workspace/sglang-muse-spark/python/sglang`
    (the B3 fix: no venv files recorded);
  - stopped in 6 s.

  Its real gate failed on exactly the one rehearsal-wrapper finding, and `tolerant_gate.py` tolerated it, as stated in
  advance.
- **stock_b:** started at 07:51:55. **Killed at 07:52:11 by this harness's disk abort** (`ABORTED_DISK`): `/var/tmp`
  free space fell from 5,985 MiB (07:52:05) to 1,758 MiB (07:52:11), below the 2-GiB limit, while its server was loading
  weights and starting prefill graph capture. Driver exit 137, no arm record. **This abort was the only reason the run
  stopped.** The server log shows no error up to the kill.
- **patched:** not run (fail-fast after stock_b). **The output match was not reached.**

**The flow on this abort path behaved as designed:**
- no later arm;
- teardown;
- STAGE 2 FAIL;
- stage 3 NOT RUN;
- cleanup not verified (exit 6), because the killed container could no longer delete its root-owned tiny model;
- `rp_verify_cleanup` reported the scratch as present instead of passing.

Every final finding is an expected local deviation (the launcher wrapper; MemAvailable below the box's threshold) or a
consequence of the abort:
- stock_b's missing record;
- the patched arm not run;
- no comparison;
- the model not listable after the kill;
- the scratch left.

**No v3 code bug** was found in this run, and no bug in the patch or the stage 3 files. The seal is untouched.

**Peaks:**
- GPU memory 12,488 MiB (desktop baseline 306 to 319 MiB);
- host MemAvailable never below 20,071 MiB;
- `/var/tmp` free space down to 1,758 MiB;
- no GPU or memory abort.

**What wrote the 4.3 GB: not established.**
- **Against the server:** stock_a's identical cold startup in the same container used about 0.1 GB of disk (6,073 to
  5,954 MiB free).
- **Other writers on the same root disk at the time:**
  - `~/.local/share/opencode/opencode.db` (1.1 GB, written 07:51:54 UTC);
  - T3's `~/.t3/userdata/statev2.sqlite` (17.9 GB, written continuously; its WAL was 30 MB at 07:53);
  - two new git pack files of this repo (341 and 389 MB, 07:53:17 UTC).
- **Either way:** free space came back to 6.0 GB by 07:53:01 and 9.2 GB by 07:54, after `docker rm`. That fits the
  container's writable layer and an external temp file alike.
- T3 reports 183 GB of disk growth since 21:47 UTC yesterday, mostly not from this run.

**Disk needed for a full run:**
- **MEASURED for one arm:** about 3.4 GB of `/var/tmp` for the tiny model (3.2 GB), the overlay and the tree, plus about
  0.1 GB per arm. That is about 3.7 GB for three arms, if the burst was not the server's (CLAIMED).
- **With the 2-GiB abort floor:** a run needs at least about 5.7 GB free at its start. This run started with 9.4 GB.
- **If the 4.3 GB was per server:** the remaining two arms would add about 8.6 GB, so the start would need about 14 GB.
- **Either way, the current 6.0 GB free (T3) leaves no margin.**

**Teardown:**
- the container is removed;
- no GPU process of mine;
- the work dir's root-owned leftovers were removed with a one-off container (exact path), and the result files were
  returned to my user;
- 4 SGLang `/dev/shm` entries were removed (`dev_shm_removed.txt`);
- nothing else was deleted.
