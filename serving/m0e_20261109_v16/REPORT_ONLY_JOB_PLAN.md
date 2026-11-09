# Plan: the separate report-only job for patch 8c74d628 (decision F) — a plan only, nothing built

Written 2026-11-09 (`date -u` 12:41 UTC) beside the sealed main job v16. **Not built, not sealed, not authorized to start.**
T3 commissions the build after the main job (v16) has run. This file sits outside v16's MD5SUMS and PINS (like REPORT.md),
so it can be amended without touching the main job's seal.

**Labels:** MEASURED = a named record or command. CLAIMED = an estimate or a design intent.

## 1. Why a separate job

**Yannic's decision (F), 2026-11-09 about 12:35 UTC** (relayed by T3, verbatim): "Decision (F): the main box job runs ONLY
stages 2b + 3 on the final patch 8c74d628. The decode rows and the companion GPU test move to a separate, later,
report-only job on its own H200 start."

In v14 and v15, both observations ran inside the main job as report-only steps. Sol's re-checks found four ways they could
still move a main verdict:
- v14: a decode fault inside Part B lost the items;
- v14: the companion's pre-cleanup snapshot spent the cleanup's time;
- v15: a failed archive recovery deleted correct verdict inputs;
- v15: the companion's optional setup was not time-bounded.

(`serving/m0e_20261109_v14/REVIEW_v14_sol.md`, `serving/m0e_20261109_v15/REVIEW_v15_sol.md`.)

A separate job removes that whole class: it has no other job's verdict, records or cleanup time to protect, only its
own. Its findings are reports for Yannic and the reviewers, never a verdict on the patch.

## 2. What it observes (the same contents as v15's report-only steps)

1. **Decode-width rows (Opus's re-check of 8c74d628, note N2).**
   - **Items:** the same 20 held-out Part B items (`manifest/items.json` of v16, read only) and the same mirror pins.
   - **Per item:**
     - the real layer from the fetched weights;
     - the FastMoe built without checks (as `build_fast`; the libraries built once at the start of this job);
     - the item's iso1024 inputs and FP64 reference;
     - `decode_rows`: T = 1 and T = 8, 32 runner calls each, one local expert per call. That is the 1-n-tile instance
       `wgs_seg<PB, 1>`, which the load-time self-test does not reach.
   - **Statistics:** `selftest.block_stats` per expert and pooled.
   - **Reported:** values, fractions of the MAIN bounds (0.130, 2.70e-3), finiteness, errors and [min, max]. A per-expert
     fraction above 1 at T = 1 or 8 is expected (1- and 8-row blocks; DESIGN section 5) and is not by itself a defect.
   - **Code to start from:** v15's `stage_decode` / `decode_rows` and its report functions (`decode_rows_schema`,
     `_decode_item`, `report_md`), moved into this packet's own probe and summarizer.
2. **The t32 / t1024 margins (note N3).** These need no box time.
   - They come from the main job's verdict records (`20_part_b/run/items/*.json`: `clean.t32`, `clean.main`, the defects
     of both runs).
   - A desk script in this packet reads the main job's **fetched** results on the PC, read only, and writes its table
     into this packet's own output directory, never into the main job's results directory.
   - It can run as soon as the main job's results are fetched, before this job's start.
3. **The companion SM90 GPU regression test (Sol's FIX FIRST item on 8c74d628).**
   - The source is `serving/m0e_reshape_20261109_v4_companion/` (GPU_RUN.md): its GPU file (141 cases, sm_90a) and its
     seven CPU files, run against the real modules in the judge image.
   - **The tree:** a patched tree built by the launcher's steps (as v15's `companion_tree.sh`): the a55ab7d5 list, the
     originals' md5s, `git apply` of 8c74d628, then `tree_m0e.md5`.
   - **The test files:** the 8 test files and a55ab7d5's `test/pytest.ini`, copied into that tree.
   - **The container:** the judge image, `--pull=never`, with a fresh `TORCH_EXTENSIONS_DIR` (cold builds, as in CI).
   - **Recorded:** JUnit, rc, seconds, per-case counts, the full logs.
   - **Nothing is installed:** a missing pytest is a finding.

## 3. The packet, built like the offline add-on (`serving/m0e_offline_20261108_v4/`)

A new directory, for example `serving/m0e_report_only_20261110_v1/`. It shares no file with v16 by reference: what it
reuses is copied in and pinned. It is laid out like the offline add-on:
- `PREREG.md` (the fixed inventory, the report rules, the budget, the decisions);
- `PINS.md5`, `MD5SUMS`, and a detached `SEAL.json` receipt;
- `DECISIONS.log` beside the seal (operator-side, outside MD5SUMS).

**Box side** (`box/`):
- `run_report_only.sh`: the launcher, under one absolute deadline;
- `detached.sh`;
- a watchdog, as the offline add-on's `box/watchdog.py`, armed before any container exists;
- the idle guard (v12's `idle_guard.py` bytes, pinned);
- its own probe (decode rows) and summarizer (the report, plus `companion.py`'s JUnit record and report);
- its own tree builder.

**Operator side** (`box/operator/`): the offline add-on's pattern, prepared by a `tools/prepare_operator.py`:
- its own `session.py`, `stop_plan.py`, `fuse_fetch.sh`, `bounded.py`, `emergency_stop.py`, `remote_preflight.sh` and
  `host_memory.sh`;
- its own fuse unit name and its own ops dir pattern `h200/results/m0e_ro_ops_<UTC>`;
- its own results pattern `h200/results/m0e_ro_<UTC>_<id>` and scratch `/var/tmp/m0e_ro_weights_*`.

**Inputs:**
- the patch is byte-identical to `serving/m0e_reshape_20261109_v4/patch.diff`, md5 8c74d628c594bf6cc44854312005b360,
  checked by its seal;
- the pinned helpers (`realprobe.py`, `rp_lib.sh`, `hfrange.py`, `gate_lib.py`) by md5;
- the companion's 8 files by md5 (the companion's MD5SUMS `f5d92aed...`);
- a fetch plan that is the exact subset for the 20 items, with the same mirror and pins.

**Nothing shared with the main job:**
- not the ops dir, the results dir, the scratch, the container or the fetch state;
- it never mounts, reads on the box, syncs or writes any `h200/results/m0e_<UTC>_*` directory of the main job;
- the margins script (2.2) is the one reader of the main job's results, on the PC, read only.

## 4. Its main path is its own: the lessons of Sol's v14 and v15 reviews, applied from the start

- **One supervisor for the whole job.** Every step, including directory and temp-file creation, copies, comparisons and
  receipt I/O, runs under an absolute deadline outside the step (the offline add-on's `bounded.py` and watchdog pattern,
  not per-command caps that are summed).
  - Caps are recomputed after any setup.
  - A step that cannot fit is skipped promptly and reported INCOMPLETE.
- **Its own cleanup and its record first.** It reserves its cleanup and summary time before its observations, as Sol
  asked for v15.
- **No archive / restore machinery.** It has no other job's inputs, so there is nothing to protect by restoring. It
  never deletes anything it did not create.
- **Fixed order and inventory**, as the offline add-on: build, decode rows, then the companion. The report verdict
  (COMPLETE / INCOMPLETE plus findings) is recomputed by its own summarizer from strict records, never from a producer
  string.
- **Tests carried over and extended:**
  - v15's `tests/test_report_only_isolation.py` part D (decode faults) and `tests/test_companion.py`, re-targeted;
  - Sol's v15 reproductions (`independent_archive.py`, `independent_reserve_extended.py`) as fail-first fixtures: slow
    setup, failed inventory and extraction, a stale cap after setup;
  - a strict schema and a mutation test for its own records.

## 5. Start, cap and gates (to be decided by Yannic; CLAIMED proposals)

- **Its own H200 start:**
  - after the main job (v16) has run, its results are fetched and its VM is stopped;
  - at least one hour after the main job's start attempt (the one-start-per-hour rule);
  - its own fresh spot price check strictly under $3/GPU-h.
- **Budget (CLAIMED).** Expected 15-20 GPU-min:
  - boot and preflight, about 3 min;
  - its fetch of the 20 items, about 18 GB, about 75 s (v12 MEASURED 74.9 s for 21.7 GB);
  - its builds: SC6 68 s MEASURED earlier, PRMT if needed;
  - the decode rows, [30, 70] s;
  - the companion, [335, 510] s with its own three cold builds;
  - cleanup, fetch and stop, about 3 min.

  **Proposed cap: 30 GPU-min**, as the offline add-on, with its bounded rows derived from its own stop plan. The add-on's
  pattern was: work cut at S+1380 s, fetch by S+1500, fuse at S+1680, observation ends at S+1800.
- **Gates before a start:**
  - sealed;
  - a different-vendor review (Sol or Opus) finds nothing to fix;
  - Yannic's separate GO for this job, its cap and its start window;
  - the numerics-only exemption, if Yannic extends it (no timing claim is made);
  - the operator preparation steps (the two v13 lessons) for its own sync list.

## 6. Questions for Yannic (yes / no, recommendation first)

1. Should the cap be 30 GPU-min, as the offline add-on's? (Recommended: yes.)
2. Should the margins (2.2) be a desk script in this packet, run on the PC from the main job's fetched results, with no box
   time? (Recommended: yes.)
3. Should a judge image without pytest be a finding only, with nothing installed? (Recommended: yes, as v14 and v15.)
4. Should the numerics-only exemption extend to this job? (Recommended: yes; it makes no timing claim.)
