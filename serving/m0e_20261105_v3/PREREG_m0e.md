# PRE-REGISTRATION: M0e v3 box job, stage 2b (tiny model) then stage 3 (real weights) (written 2026-11-06, `date -u` 00:35 UTC, idle guard and budget 06:58 UTC, condition 2 per STAGES.md 423953bf 07:07 UTC, Yannic's decisions 07:25 UTC; NOT RUN)

**What this is.** One sealed job for one VM session (one start) on one H200, following `serving/tools/STAGES.md`, pinned at md5
423953bf33c22c608fd038c094aba3ed (re-read 2026-11-06 07:00 UTC; earlier drafts used 4427a987...):
- **Stage 2b runs first.** The job stops there if it fails.
- **Stage 3** is the v2 smoke test with every rule unchanged: bounds, items, order and scorer.
- **The patch** is `patch.diff`, md5 **6afbe2f6bdd6579f4c71f4873abf3877**, byte-identical to v2's (`tools/seal_v3.py`
  refuses otherwise). Stage 1 passed on these bytes: `serving/m0e_20261105_v2/STAGES.log`, T3, 2026-11-05 23:52 UTC.
- **v1 and v2 stay unchanged** and must not be started. v2's launcher also has the base-tree bug fixed here (section 5).
- **Nothing here authorizes a start.** A start needs:
  - Yannic's GO for stage 2b's H200 part and for stage 3;
  - his ruling on the numerics-only exemption (v2 PREREG section 6, text unchanged);
  - reviews of this exact packet;
  - a fresh price strictly under $3/GPU-h.
- Seals: `PINS_m0e.md5` and `MD5SUMS_m0e` in this directory, made by `tools/seal_v3.py` only after every test has run on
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
4. **Stage 3**: v2 sections 1 to 6, unchanged. Only its position changes, listed in section 5.
5. **Cleanup**, as v2, covering both containers and the scratch; then **two separate verdicts** (`box/verdicts.py`, section 4).

**The box's own idle auto-shutdown (`box/idle_guard.sh`).** The VM runs `/usr/local/sbin/okc-idle-check` every 5 min
(`h200/h100_cloud_init.yaml` lines 20 to 56).
- **The live version** (20 idle min, 15 min grace after boot) was applied in place to the live VM (NOTES.md:699). It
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
- **What the launcher does:**
  - right after creating its results dir, it records the flag's prior state and touches the flag, refreshing it every
    120 s until HARD_END; it refuses to run (exit 2) if that fails;
  - its cleanup stops the refresher, which leaves the flag fresh for the session's fetch;
  - the operator session hands the flag back with one bounded call after the final fetch and before the stop sequence
    (removed if the job created it, else its old mtime restored);
  - a detached release 15 min after cleanup does the same if the VM is still up.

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
| 4 | **package, by file path and md5:** the stock servers map files only under the image's package, the patched server only under the overlay. The overlay holds tree_m0e.md5's bytes for all 14 patched files. The image holds a55ab7d5's bytes for the 3 modified ones (`environ.py` bd3fb344, `muse_spark_fp4_moe.py` dd41076f, `quantization/muse_spark_nvfp4_moe.py` 760f08d7) and none of the 11 new ones. PYTHONPATH is absent in the stock processes and the overlay in the patched ones | the brief; no producer flag is trusted |
| 5 | setup: tools, make_tiny, verify_tiny, the overlay (above); the model unchanged | STAGES.md 2a, 2b |
| 6 | hygiene: each server started fresh and was stopped (above). After the teardown the handoff record is clean: the container is gone, no `sglang.launch_server` / `sglang::` process is alive, GPU memory is at most 1,024 MiB with no compute process, MemAvailable is at least 180,000 MiB, and the stage 2b scratch is gone | the brief; section 3 |

**Condition 2 on random weights: what it can and cannot show.**
- **The rule (STAGES.md 423953bf):** patched against the first stock run, at least stock against stock, never a bare
  bit-identity bar. "If stock matches itself on no turn, this rule gives no evidence; report it as not informative, never
  as a pass on agreement." v3 earlier pooled both stock runs (rule D5's pooling); it now follows STAGES.md's pairing and
  adds nothing to it.
- **What was measured** (MEASURED): random-weight stock matched itself on **0 of 3** turns at c=1 and **0 of 12** at c=4
  (RTX 5070 Ti, `serving/tools/verification_20261106/arms`, the same tiny model and client), and on **0 of 80** on the H200
  (`h200/results/serving_rehearsal/det/summary_det.json`, image vs image, shard2). The cause is not established. **The
  expected case is therefore 0 >= 0: condition 2 NOT INFORMATIVE at both loads.**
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
  3. **One local rehearsal of stage 2b on the RTX 5070 Ti** above the 8 GB cap: a 16 GB container and about 9.8 GB VRAM,
     once only. It is not a stage 2b pass and is not recorded in STAGES.log (receipts: `tests/out/local_rehearsal/`).

**Not used as evidence anywhere in this plan:**
- the staged-rules thread's CPU replacement check (`serving/tools/verification_20261106/cpu_check*.json`). Its noise does
  not track the hardware (iso1024 |bias| CPU vs H200: L1.r0 1.9e-4 vs 0.034; L59.r6 0.016 vs 0.013), so it supports no
  bound or margin;
- the local 2b rehearsal on the RTX 5070 Ti, which is not a 2b pass.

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
- Stage 3's verdict rules, fixtures and the 13.9 % reading of a smoke PASS are v2's.

## 5. Stage 3: v2 unchanged, and what moved around it

**Byte-identical to v2** (MEASURED; `tools/seal_v3.py` refuses otherwise):
- `box/m0e_probe.py`, `box/m0e_score.py` (its `EXPECTED_PATCH_MD5` is this patch);
- `manifest/items.json`, `fetch_plan.json`, `tree_m0e.md5`;
- `tools/finalize_bounds.py`, `offline/qualify_offline.py`;
- `DESIGN_m0e_selftest.md`, `PR_DESCRIPTION.md`.

Bounds, items, calibration order, caps (warm 420 s, Part A 240 s, Part B 420 s), fetch plan and scorer are v2's
PREREG sections 1 to 6 (md5 18c20788499d38620b383c73be8a4644).

**Launcher-level changes, none of them a stage 3 rule:**
1. **Tree base fix** (also present in v2, never run there). The session syncs `serving/sglang`'s working tree, which still
   carries the M0d overlay:
   - `environ.py`, `muse_spark_fp4_moe.py` and `quantization/muse_spark_nvfp4_moe.py` are modified;
   - `moe/muse_spark_fast_moe.py` is added (git status, 2026-11-06; the gate's `sync_files.txt` shows them synced).

   The pinned 5,526-file base list omits exactly those files. So v2's `cp -r` plus `git apply` would have refused at
   preflight (exit 2) or failed `tree_m0e.md5`. v3 fixes it:
   - it restores the three a55ab7d5 originals (`manifest/base_a55ab7d5/`, blob ids equal to the patch's `index` lines);
   - it removes every file a55ab7d5 does not have, and recreates its one symlink;
   - it requires the exact a55ab7d5 file list (`manifest/a55ab7d5_files.txt`, 5,530 entries) before `git apply`.
2. **Window:** stage 3 gets `min(its start + 960 s, HARD_END)`, as v2's launch + 960 s.
3. **Order:** inside stage 3, the container and its CUDA check come before the fetcher and the NVML sampler, so the M0e
   build-cache check runs before any byte is fetched. The fetch still overlaps the warm-up.

## 6. Data

- The tiny model has random weights and lives only in the stage 2b scratch.
- Real weights live only in `/var/tmp/m0e_weights_*`, as v2. No weight or scale value, and no digest of one, is recorded.
- The ids files hold token ids of random-weight outputs.

## 7. Time and budget (three numbers kept apart)

**Per-arm basis (the receipts):**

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
prefill graph pieces. On tiny it runs stock Marlin. **Assumption (CLAIMED, not measured):** the Inductor, Triton and JIT
caches key on generated code and graph structure, not on package paths, so the patched arm starts warm. If they key on
paths, the patched arm starts cold; the second row below covers that. Nothing carries caches between sessions: the
container is new, so stock_a is always cold.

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
- fetch-back and stop: 46 s (MEASURED, gate start 2).

| row | GPU-min | vs 33.28 left | vs Yannic's 9-12 (v2 without 2b) | 11.72 + row, of 45 | $ at 1.40 / GPU-h (MEASURED spot, eu-north1, 2026-11-06 06:56 and 07:31 UTC) | $ at 0.79 (MEASURED 00:14 UTC) | $ at 2.20 (the brief) |
|---|---|---|---|---|---|---|---|
| **expected**: stock_a cold, stock_b and patched warm | **21.5 to 24.2** | below, by 9.1 to 11.8 | **above**, about twice | 33.2 to 35.9 | 0.50 to 0.56 | 0.28 to 0.32 | 0.79 to 0.89 |
| patched cold too (the cache assumption fails) | 26.6 to 29.2 | below, by 4.0 to 6.7 | above | 38.3 to 41.0 | 0.62 to 0.68 | 0.35 to 0.39 | 0.97 to 1.07 |
| **every arm cold** | **31.6 to 34.3** | below to **above** (upper end by 1.0) | above, about three times | 43.4 to 46.0 | 0.74 to 0.80 | 0.42 to 0.45 | 1.16 to 1.26 |
| **bounded worst case**: every stage 2b step at its cap, stage 3 to its hard end, attempt 1 stops the VM at the measured 29 s | **78.25** | **above, by 44.97** | above | 89.97 | 1.83 | 1.03 | 2.87 |
| the fuse's stop runs to its timeout / the last read by which the session stops watching (`STOP_NOT_CONFIRMED` after that) | 83.67 / **84.67** | above, by 50.39 / 51.39 | above | 95.39 / 96.39 | 1.95 / 1.98 | 1.10 / 1.11 | 3.07 / 3.10 |

- **The plain statement:** the expected session (21.5 to 24.2 GPU-min) is about twice the 9 to 12 Yannic said yes to,
  which covered v2 without stage 2b. It fits the 33.28 left of the approved 45. The all-cold case reaches the 33.28. The
  bounded worst case (78.25 to 84.67) is far past both.
- **No check was cut and no deadline shortened to fit.** T3 will ask Yannic for the new number.
- **What a test now backs (MEASURED on CPU, 2026-11-06):**
  - the deadline arithmetic, the stop sequence and the envelope rows (`tests/test_stop_plan.py`, fake clock);
  - `STAGE2B_CAP` = the launcher's step-cap sum (C3);
  - that no stage 3 step starts after any stage 2b failure (`tests/dryrun_flow.py`);
  - that the box's idle check cannot stop the job while the guard runs (`tests/test_idle_guard.py`);
  - the arm driver's mechanics with the real `client.py` (`tests/test_stage2b_arm.py`).
- **The local rehearsal (2026-11-06, RTX 5070 Ti, other flags) is no H200 evidence.** Its cold health time of 127 s does
  not enter this budget. What it does back is in REPORT section 7.
- **Still CLAIMED:**
  - every H200 duration: cold 365 to 390 s, derived; warm 81 to 87 s and the client times, MEASURED on 2026-10-27 with the
    image of that date;
  - the patched arm's cache carry-over;
  - setup and overlay times;
  - stage 3's 400 to 560 s;
  - sync and preflight;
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
- launch by S+300;
- box hard end S+4,570;
- polls until S+4,600;
- recovery by S+4,660;
- stop attempt 1 by S+4,661 (120 s);
- attempt 2 by S+4,790, cut at S+4,835;
- fuse at S+4,840 (stop 180 s, then status 60 s);
- watching ends at S+5,080.

If the VM is not STOPPED by then: `STOP_NOT_CONFIRMED`, and Yannic stops it from the Nebius console. A cloud that never
honours a stop has no bound from our side.

**Cheaper failure paths (CLAIMED):**
- setup refused, e.g. the overlay differs from a55ab7d5: about 4.3 GPU-min;
- stock_a never healthy: about 14.5;
- a failed stock_b or patched arm: in between.

## 8. Pins

`PINS_m0e.md5` lists every input the launcher reads:
- this prereg and the patch;
- `box/run_m0e.sh`, `flow.sh`, `detached.sh`;
- the stage 2b scripts (`stage2b_arm.py`, `make_overlay_m0e.py`, `stage2b_score.py`, `stage2b_handoff.py`, `verdicts.py`)
  and the idle guard (`idle_guard.sh`);
- v2's probe and scorer (identical);
- the operator `session.py` and `stop_plan.py`;
- the finalizer;
- the manifests: items, fetch plan, tree, the a55ab7d5 file list, symlinks, base originals and their md5s;
- the five tiny_muse tools;
- the nine reused pinned files of v2.

`MD5SUMS_m0e` covers this directory except `REPORT.md`, `STAGES.log` and `tests/out/`.
