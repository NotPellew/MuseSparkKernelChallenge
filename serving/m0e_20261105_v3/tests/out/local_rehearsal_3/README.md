# LOCAL REHEARSAL 3 of stage 2b on the RTX 5070 Ti: NOT a stage 2b pass

Yannic's GO, 2026-11-06 (AskUserQuestion): a third local rehearsal, once only, to reach all three arms and the output
match; a 16 GB container, about 12.5 GB VRAM, nothing else on the GPU, at least 14 GB free on the root disk at start.
It is never recorded in `STAGES.log` as a stage result. No sealed file was modified; everything is written in this
directory.

**Same harness as rehearsal 2** (`../local_rehearsal_2/`):
- the same exact-match tolerance (`tolerant_gate.py`, byte-identical; `test_tolerant_gate.py` 12/12 against this
  harness's wrapper, MEASURED);
- the same 2-GiB disk floor;
- the same GPU (13,500 MiB) and host memory (4 GiB) aborts.

It adds a 14-GB start requirement and a disk logger:
- `disk_fast.csv` every 2 s: root free space, the work dir, T3's state db and WAL, OpenCode's db, the repo's git packs;
- `disk_slow.csv`: the container's writable layer every 4 s, and `/var/tmp` every 12 s.

## What the scorer should say, stated before the run

- **stock_a and stock_b:** each real gate fails on exactly one finding, the rehearsal launcher wrapper; tolerated.
  - 3 of 3 and 12 of 12 turns of 220 ids;
  - package proof: 1 file under the image's package root;
  - no `[fast-moe]` line.
- **patched** (overlay on PYTHONPATH, live):
  - **Package proof:** the TreeCore `.so` under the overlay's root, with the image's md5; nothing of the image's package;
    PYTHONPATH the overlay's on every python process; the overlay holds `tree_m0e.md5`'s bytes; the image holds
    a55ab7d5's 3 originals and none of the 11 new files.
  - **Its gate fails on exactly three findings:**
    1. the launcher wrapper;
    2. "patched: want exactly one per-rank summary '[fast-moe] EP rank 0 of 1: 2 experts layers prepared: 0 fast, 2
       stock Marlin (reasons: precondition: 2)', found []";
    3. "patched: want 2 per-layer refusals by _check_ep, found 0".

    Findings 2 and 3 are expected because non-SM90 makes `_fast_moe_may_run()` false, so the hook never runs M0e. These
    are not tolerated, and the flow stops after the last arm.
- **Output match**, real ids from all three arms:
  - expected **not informative at both loads**: stock_a vs stock_b 0 of 3 and 0 of 12, as in the verification run
    (MEASURED);
  - patched vs stock_a is recorded either way;
  - if stock matches itself on 1 or more turns at a load, the comparison applies (patched vs stock_a must be at least
    as high), and a shortfall is a FAIL finding.
- **Final verdict:** "STAGE 2 FAIL (output match: not informative; not agreement evidence)".
  - The expected findings are exactly: the launcher wrapper on all three arms, the two patched log findings, and the
    handoff's MemAvailable below 180,000 MiB.
  - Stage 3 NOT RUN, job exit 20.
  - Cleanup verified, since the teardown deletes the root-owned files from inside the live container.
- **Disk:** about 3.4 GB for the tiny model, overlay and tree, plus about 0.1 GB per arm (rehearsal 2, MEASURED for
  stock_a).
- **Any other finding, crash or wrong record is a bug.**

## Result (MEASURED, 2026-11-06 08:07:20 to 08:11:43 UTC; the one GO'd run)

**Every prediction above matched. No other finding, crash or wrong record.** No abort fired.

**What ran:**
- **Pre-check** (`precheck.txt`): no GPU compute app, no container, no other job of mine, MemAvailable 24,465 MiB,
  27 GB free, GPU at 306 MiB.
- **Seal, base and tree:** the sealed packet passed `md5sum -c` before and after the run. Base list ok; tree ok (1 file
  removed, list exact, patch applied, `tree_m0e.md5` ok).
- **stock_a:** cold, healthy after 141 s; driver exit 0. The gate failed on the wrapper finding alone; tolerated.
- **stock_b:** healthy after 23 s; driver exit 0. The gate failed on the wrapper finding alone; tolerated.
- **patched:** healthy after 21 s; driver exit 0. The gate failed on exactly the 3 predicted findings; not tolerated,
  so the flow stopped (it was the last arm).
  - **Package proof:** the overlay's TreeCore `.so` is mapped, md5 equal to the image's. PYTHONPATH is the overlay's
    on all 4 python processes. The overlay holds `tree_m0e.md5`'s bytes, and none of the 11 new files is in the image.
  - The stock arms map only the image's `.so`, with no PYTHONPATH.
- **Turns:** every arm had 3 of 3 turns at c=1 and 12 of 12 at c=4, each of 220 ids.
- **`[fast-moe]` lines:** 0 in every server log.
- **Output match** (`score.json`, condition 2: not informative):
  - c1: stock_a vs stock_b 0 of 3; patched vs stock_a 0; patched vs stock_b 0 (report only).
  - c4: stock_a vs stock_b 0 of 12; patched vs stock_a 0; patched vs stock_b 0 (report only).
- **Verdict:** "STAGE 2 FAIL (output match: not informative; not agreement evidence)". The findings are exactly the
  predicted 6:
  - the launcher wrapper on each of the 3 arms;
  - the patched arm's missing per-rank summary, and its 0 of 2 `_check_ep` refusals;
  - the handoff's MemAvailable 25,872 MiB < 180,000.
- **After stage 2b:** stage 3 NOT RUN, with no weights fetched; job exit 20, `cleanup_verified=1`.

**Peaks** (`monitor.csv`, 129 rows at 2 s):
- GPU memory 12,514 MiB at 08:10:45;
- lowest MemAvailable 19,321 MiB at 08:09:08;
- lowest `/var/tmp` free space 17,939 MiB at 08:09:42.

**What wrote the disk:** free space fell 27,047 to 18,070 MiB (8,977 MiB). It breaks down as follows:

| writer | MiB | evidence |
|---|---|---|
| this run's work dir: tiny model, overlay, tree | +3,220 (84 to 3,304) | `disk_fast.csv`; most of it by 08:07:47 |
| the stage 2b container's writable layer | at most 200 (08:09:41); 78 at the end | `docker ps -s`, `disk_slow.csv` |
| other `/var/tmp` content | +5,221 net | `du /var/tmp`: 184,835 at 08:07:22, 193,332 at 08:09:15, 190,056 at 08:15 after this run's work dir was deleted |
| this repo's git packs | +358 at the end; swings of up to +416 that come back | `disk_fast.csv` |
| T3 state db + WAL, OpenCode db | 0 | 17,084 + 29 and 1,045, unchanged |

**The other `/var/tmp` content is Rust build output, not this run's.** Files written under `/var/tmp` between 08:07:00
and 08:12:30 UTC total 8,575.6 MiB in 7,667 files, all owned by my user:
- 5,613 MiB in `/var/tmp/thalvi-hold-target/debug/` (08:07:09 to 08:08:19);
- 2,962 MiB in `/var/tmp/m203/target-final/debug/` (08:08:17 to 08:09:13).

Part of this overwrote older files, so the net growth was the 5,221 MiB above. That a Thalvi session's cargo builds
wrote them is CLAIMED: it rests on the paths, and on `cargo test -p thalvi-desktop` running at 08:14 UTC. The server
itself wrote at most about 0.2 GB.

**Rehearsal 2's 4.3 GB burst:** no file from its window (07:51:30 to 07:53:30 UTC) survives under `/var/tmp`, so the
cause is still not established. The same pattern is CLAIMED, not measured.

**Teardown:**
- the container was removed;
- the work dir was removed by the flow's own cleanup;
- 6 `/dev/shm` entries this run created were removed (`dev_shm_removed.txt`);
- postcheck: no container left, no GPU compute app, 306 MiB;
- the shared GPU lock was released, and T3 was told the GPU was free (08:12 UTC).

Nothing else was deleted.

**One cosmetic defect in v3, not a correctness bug.** It was in every rehearsal's log, and rehearsals 1 and 2 missed
it.
- **Where:** `box/run_m0e.sh:140` (`stop_fetcher`) runs `read -r pid st < "$RESULTS/fetch/fetcher.pid" 2>/dev/null || true`.
- **Why it prints:** bash applies redirections left to right, so the missing-file error is printed before `2>/dev/null`
  applies. Each run where stage 3 never started a fetcher gets one stderr line: `funcs.sh: line 3: .../fetch/fetcher.pid:
  No such file or directory`.
- **No effect:** the pid is empty, so `same_proc` is false and nothing is signalled (`rp_lib.sh:84-85`), and
  `cleanup_verified=1`.
- **Proposed fix, only if a reseal happens anyway:** `{ read -r pid st < "$RESULTS/fetch/fetcher.pid"; } 2>/dev/null || true`.
  It is silent and exits 0 (MEASURED in bash). It changes `run_m0e.sh`'s md5, so PINS and MD5SUMS would change. Not
  applied: the sealed files are untouched while Sol reviews.

**No bug in the scorer, the gates, the flow, the patch or the stage 3 files.**

**Secondary, local only:** the patched arm started warm (21 s, against 141 s cold) despite its other package path. That
supports the cache carry-over assumption on this card (MEASURED here, not on the H200).
