# M0e report-only job for patch 8c74d628: preregistration (written 2026-11-09, `date -u` 14:33 UTC; NOT RUN)

**What this is.** A separate job on its own H200 start, REPORT ONLY. It observes the final patch
`8c74d628c594bf6cc44854312005b360` in three ways and gives no verdict on it:
- the decode-width rows on real weights (section 2.1);
- the companion SM90 GPU regression test (section 2.3);
- the main job's t32 / t1024 margins, read on the PC with no box time (section 2.2).

The patch's stages 2b and 3 already passed in the main job (serving/m0e_20261109_v16/STAGES.log). Nothing here changes
those verdicts, and this job is not a stage of serving/tools/STAGES.md. A FAIL or a finding goes to Yannic and the
reviewers as written.

**Labels:** MEASURED = a named record or command. CLAIMED = an estimate or a design intent.

## 0. Decisions (verbatim as relayed by T3)

**Decision F**, recorded in serving/m0e_20261109_v16/PREREG_m0e.md at 12:36:36 UTC: "Decision (F): the main box job runs ONLY
stages 2b + 3 on the final patch 8c74d628. The decode rows and the companion GPU test move to a separate, later,
report-only job on its own H200 start."

**This job.** Yannic decided via AskUserQuestion. T3 relayed it on 2026-11-09 and gave the time as "~14:45 UTC". The
message reached this builder at `date -u` 13:42 UTC, so the relayed time is probably CET (about 13:45 UTC). It is
recorded here as relayed:

> - build the separate report-only job from your plan (serving/m0e_20261109_v16/REPORT_ONLY_JOB_PLAN.md);
> - run it on its own H200 start once it is sealed and Sol's re-check finds nothing to fix;
> - spot < $3/GPU-h, numerics-only exemption.

His answers to the plan's four questions are all YES:

> 1. the cap is 30 GPU-min;
> 2. the margins report is a desk script in this packet, run on the PC from the main job's fetched results, with no box time;
> 3. a judge image without pytest is a finding only, and nothing gets installed;
> 4. the numerics-only exemption extends to this job.

**What follows for this job:**
- **No timing claim.** The numerics-only exemption applies: no A/A arm, balanced order, P4 clock gate or nsys pass
  (h200/spec/RUN_TEMPLATE.md).
- **The start's conditions:** the seal, Sol's re-check with nothing to fix, and the session's price gate strictly under
  $3/GPU-h (section 8).
- **Kept by T3, not by this packet:** the `DECISIONS.log`. It sits outside MD5SUMS and outside the sync list (section 6).

## 1. Inputs (pinned; `tools/seal_ro.py` recomputes every relation)

| input | what | relation checked by the seal |
|---|---|---|
| `patch.diff` | the final patch, 156,623 B | md5 8c74d628c594bf6cc44854312005b360 = serving/m0e_reshape_20261109_v4/patch.diff |
| `manifest/items.json`, `fetch_plan.json` | the same 20 held-out Part B items; the same plan (110 entries, 18,119,479,296 B), mirror and pins | = the main job's (v16) bytes |
| `manifest/tree_m0e.md5`, `a55ab7d5_files.txt`, `a55ab7d5_symlinks.tsv`, `base_a55ab7d5(.md5)` | the tree's base and patched md5s | = v16's bytes |
| `manifest/a55ab7d5_test_pytest.ini` | a55ab7d5's `test/pytest.ini` | md5 1bbb1cdb = v15's copy = `git show a55ab7d5:test/pytest.ini` |
| `companion/test/**` | the companion PR's 8 test files | = serving/m0e_reshape_20261109_v4_companion/, md5s = its MD5SUMS (itself f5d92aed...) |
| `manifest/tree_tests.md5` | the 8 test files + `test/pytest.ini` | the md5s above |
| `box/idle_guard.py` | decision E's minimal guard | v12's bytes, md5 456a9e61 (= v16's) |
| external, by md5 in PINS.md5 | `rp_lib.sh` (229f9acb), `realprobe.py` (29f0846e), `hfrange.py`, `PINNED_MANIFEST.json`, `sglang_base_tree.md5` | = the md5s in v16's PINS |

## 2. What it observes (fixed inventory)

### 2.1 Decode-width rows (Opus's re-check of 8c74d628, note N2), box step `10_decode`

**What.** The load-time self-test runs the per-segment code at 4 n-tiles (the 32-row calls) and wider. Decode at 1-8
tokens runs the 1-n-tile instance `wgs_seg<PB, 1>`, which no load-time launch reaches.

**How** (box/ro_probe.py, one process in its own container). It builds the SC6 library first: the main job's 20 items
were all SC6, MEASURED in h200/results/m0e_20261109T130658Z/raw_results/20_part_b/run/items/*.json, `build`. So the
build overlaps the weight fetch. Then, per item in plan order:
- the real layer from the fetched scratch;
- the FastMoe built WITHOUT its load-time checks (`build_fast`, the main job's code);
- the iso1024 inputs and the FP64 reference;
- `decode_rows`: for T = 1 and T = 8, 32 runner calls, one per local expert e, each of iso1024 block e's first T rows.

The statistics are `selftest.block_stats`, per expert (blocks = 32) and pooled (blocks = 1).
- **Admission is not re-run.** The main job admitted all 20 items FAST (MEASURED, same records).

**Reported per item and T:**
- finiteness, and any error text;
- the per-expert max |bias| and max excess, and the pooled bias and excess;
- each as a value and as a fraction of the MAIN bounds (0.130, 2.70e-3);
- [min, max] over the items.

`block_stats`' bias is signed and its excess is an L2 ratio (never negative), MEASURED in patch.diff, `def block_stats`.

**Not a defect by itself:** a per-expert fraction above 1 at T = 1 or 8. Those are 1- and 8-row blocks (DESIGN section 5).

**Findings:** a non-finite row; an error; a pooled fraction above 1; a library not of tag 738f2613; a CUDA source
other than b3a158ce; a fetch that did not complete; a missing item.

### 2.2 The main job's t32 / t1024 margins (note N3): DESK, no box time (answer 2)

`desk/margins.py` reads the main job's FETCHED records on the PC, read only (it refuses an output inside them):
h200/results/m0e_20261109T130658Z/raw_results/20_part_b/run/items/*.json, keys `clean.t32`, `clean.main` and `defects`.

It reports the two runs separately into `desk/out/margins.{md,json}`:
- **clean:** the largest per-expert |bias| and excess over the bound;
- **defect:** the smallest planted-defect statistic over its bound, with its item and defect.

It can run before this job's start, and has: section 9.

### 2.3 The companion SM90 GPU regression test (Sol's FIX FIRST item on 8c74d628), box step `20_companion`

**Source.** serving/m0e_reshape_20261109_v4_companion/GPU_RUN.md, with its two commands, run from the tree root in the
judge image (`--pull=never`) in a fresh container:
- the seven CPU files with `CUDA_VISIBLE_DEVICES=` (expected 72 passed);
- the GPU file `test/registered/kernels/ops/moe/test_muse_spark_wgs.py` (141 cases, sm_90a). It runs with a fresh
  `TORCH_EXTENSIONS_DIR` inside the container, so the three builds are cold, as in CI.

**Recorded:** each run's exit code, seconds and cap, the full log, and the JUnit file with per-case counts and
non-passing cases.

**pytest.** It is probed first. If it is missing, that is a finding only, and nothing is installed (answer 3).

**Findings:**
- a nonzero exit, a timeout, a missing or unreadable JUnit file;
- failures or errors;
- GPU cases other than 141, or any skipped;
- CPU passed other than 72;
- a container not confirmed removed.

## 3. The tree (box/ro_tree.sh, one for both steps)

It is built by exactly the main job's launcher steps (run_m0e.sh section 2; v15's companion_tree.sh):
1. serving/sglang's python/sglang;
2. the three a55ab7d5 originals restored;
3. every file a55ab7d5 does not have removed, its symlinks recreated;
4. the exact a55ab7d5 file list required, and the originals' md5s;
5. `git apply --whitespace=error-all` of this packet's patch, then `tree_m0e.md5`;
6. the 8 test files and `test/pytest.ini` installed (it refuses to overwrite), and `tree_tests.md5` required.

Both containers mount the tree read only. The CUDA source is checked in the decode container (sha256 b3a158ce...).

## 4. Isolation and supervision (the lessons of Sol's v14 and v15 reviews, as required steps)

**Nothing is shared with the main job:**
- not its results directory (this job's is `h200/results/m0e_ro_<UTC>_<id>`), ops dir (`m0e_ro_ops_<UTC>`), scratch
  (`/var/tmp/m0e_ro_weights_*`), tree (`/tmp/m0e_ro_tree_*`), containers (`m0e_ro_dec_*`, `m0e_ro_comp_*`), fuse unit
  (`m0e-ro-stop-<stamp>`) or fetch state;
- no box file names the main job's results, scratch, containers or ops dirs (the seal checks this);
- the decode container mounts this packet and the pinned realprobe directory read only, NOT the repo, so the box's other
  results (the main job's among them) are not visible to it. The companion container mounts only the tree and its own
  record dir (tests/test_ro_lib.py K8 and mutant M11);
- the desk script (2.2) is the one reader of the main job's results, on the PC, read only.

**Rules** (box/ro_lib.sh header):
- **R1 Every external command is bounded by an absolute deadline.** This includes mkdir, mktemp, cp, md5sum, docker and
  the tree build. Each runs under a KILL timeout computed from the clock right before it, never from a value computed
  before an earlier step.
- **R2 The cleanup and summary are reserved first.**
  - No observation step runs past CLEAN_AT = HARD_END - 200 s.
  - The companion's minimum window (455 s) is reserved before the decode step starts.
  - Each step's teardown is reserved inside its own window.
- **R3 A step that cannot fit is not started.** It is recorded, it is a finding, and the job is INCOMPLETE. Nothing is
  retried.
- **R4 Nothing is deleted that this job did not create.** Only its own scratch, tree and containers, by recorded name.
  There is no archive and no restore.
- **R5 A TERM or INT goes straight to the cleanup.** Long commands run in the background and are waited for. During the
  cleanup a signal is only recorded.

**Order.** Setup, then 10_decode, then 20_companion, then the cleanup and the summary.
- **Setup:** pins, the base tree, the GPU and docker preflight, the results dir, the idle guard, the GPU lock, the
  fetcher (host side, tokenless, the pinned hfrange.py), then the tree.
- **The companion step** starts only if the decode container is confirmed removed (the GPU might still be held). After
  its container is removed, the decode step's teardown also stops the fetcher and deletes the weight scratch.

**Caps (s; CLAIMED):**

| step | caps |
|---|---|
| setup | 150 in all |
| decode | container 30, two checks 15 each, the process 240 (minimum 90), teardown 85 |
| companion | container 30, pytest probe 20, CPU 120 (it leaves the GPU run its minimum), GPU 600 (minimum 300), teardown 45 |
| cleanup | 177 s at every cap, inside the 200-s reserve |

The bases are MEASURED in the main job: the SC6 build 53.5 s; Part B 1.3 s per item with all its checks; the fetch
62.1 s for 18.1 GB. The GPU file is 5-7 min cold (GPU_RUN.md, CLAIMED).

**A late launch** leaves the decode step less than its minimum: after about S+250 to S+290, depending on how long the
setup takes (the session's cutoff is S+300). It is then not run (a finding), and the companion keeps its window
(tests/test_ro_lib.py S1 at S+240 runs both; S2 at S+300 runs the companion only).

**The watchdog** is the pinned rp_lib.sh one. It TERMs at CLEAN_AT + 5 unless the cleanup is verified, and KILLs at
HARD_END - 15.

## 5. The report (box/ro_summary.py; no verdict)

**Status, recomputed from strict records:**
- **COMPLETE:** every planned observation ran to its end and left valid records, and the cleanup was verified. The
  records needed are the decode rows of all 20 items (no error) and the companion's CPU and GPU runs (an exit code and a
  readable JUnit file each).
- **INCOMPLETE:** anything else.

Findings are listed in both cases. A test FAIL is COMPLETE with a finding.

**A verified cleanup** requires all of:
- the launcher's own flag;
- rp_lib's receipt, with exactly its keys, naming the last container made and this job's scratch, both absent;
- the final daemon inventory listing every container this job made as absent.

**Exit code** (not a verdict): 0 COMPLETE, 3 INCOMPLETE, 2 refused before any container, 6 cleanup not verified,
143 signal.

## 6. Operator side (box/operator/)

**The session.** `session.py` is the main job's v16 session, which ran on the H200 twice (2026-11-08, and 2026-11-09
13:18:45-13:34:38Z). Only these change: the ops / results / remote-op name patterns, the fuse unit name, this packet's
idle-guard and detached paths, and the cleanup inspection (this job's container and scratch names). SESSION_DIFF.md
lists them, and tests/test_operator_ro.py O1 and the seal prove nothing else changed.

**Kept as is:**
- **Locks:** the three locks.
- **HOLD_START:** copied, moved and restored, with its fuse restoration.
- **Start window:** `earliest_utc`, set by T3 only after the GO; the session refuses without it.
- **Start rate:** `.last_start_attempt` at least 3,600 s old.
- **Pins:** check_pins twice before the start and once after the launch, and the sync sha256 twice.
- **Price gate:** one eu-north1 gpu-h200-sxm quote, finite, strictly under 3 USD per GPU hour, at most 20 s before the
  start.
- **Fuse:** systemd-run at S + FUSE_AT.
- **Stop:** the bounded stop sequence.
- **Idle flag:** the one idle-flag release.

**The stop plan** (`stop_plan.py`, v16's functions unchanged, BOX_HARD_END = 1170):

| poll end | recovery end | attempt 2 | session stop end | fuse | watching end | last local command |
|---|---|---|---|---|---|---|
| S+1200 | S+1260 | S+1390 | S+1435 | S+1440 | S+1680 | S+1770 = 29.5 min |

**Unchanged from the main job:** `remote_preflight.sh` and `host_memory.sh` (byte-identical), and decision E's guard
(v12's bytes).

**Operator preparation** (`tools/prepare_ops.py`, the main job's two prep lessons as required steps). It refuses
unless all of these pass:
- **Fresh dirs:** a fresh ops dir and a fresh, empty, write-probed results dir, neither in the main job's name scheme.
- **Operator copies:** compared byte for byte.
- **check_pins.sh:** the template with only its three seal md5s filled.
- **paths.json:** `earliest_utc` empty.
- **The sync list:** this packet = exactly its MD5SUMS files + PINS.md5 + MD5SUMS. It never contains `DECISIONS.log`,
  REPORT.md, reviews or tests/out (the offline add-on's start was refused because a synced DECISIONS.log changed). It
  never contains an h200/results path or a main-job packet.
- **Permissions:** every synced file o+r, every parent dir o+rx. It lists what is missing and never chmods.
- **Local paths:** every local path the session names, with its line, checked fresh.

It never contacts the VM.

## 7. Budget against the 30-GPU-minute cap (durations CLAIMED; bases and arithmetic MEASURED)

| row | GPU-min | $ at the $3 ceiling |
|---|---|---|
| expected: S to launch 104 s + launcher 455-650 s + launcher end to STOPPED 32 s | **9.85 to 13.10** | 0.49 to 0.66 |
| every launcher step at its cap (the launcher ends at S+1170) + 32 s | 20.03 | 1.00 |
| bounded row a: recovery to its deadline, attempt 1 at the measured latency | 21.58 | 1.08 |
| b: attempt 1 to its timeout, attempt 2 succeeds | 23.73 | 1.19 |
| c: both session attempts fail, the fuse succeeds | 24.48 | 1.22 |
| d: the fuse's stop to its 180-s timeout | 27.00 | 1.35 |
| e: last fuse status read (STOP_NOT_CONFIRMED beyond: billing continues until a manual stop) | 28.00 | 1.40 |
| arithmetic ceiling (the session's last local command) | **29.50** | 1.48 |

**Bases (MEASURED):**
- S to launch: 104 s (h200/results/m0e_ops_20261109T130658Z/events.jsonl, `launch_once` at S+104).
- Launcher end to STOPPED: 32 s (same file, S+921 to S+953).
- The SC6 build 53.5 s; the fetch 62.1 s; Part B 1.3 s per item (the main job's records).

**Launcher (CLAIMED):** setup 20-60 s; decode 90-110 s; companion 315-450 s; cleanup and summary about 20 s.

## 8. Gates before the start

1. **Sealed:** SEAL.json; `tools/seal_ro.py --check` OK.
2. **Sol's re-check finds nothing to fix** (Yannic's condition).
3. **Operator preparation by T3:** `tools/prepare_ops.py`, which refuses on any failed check. Then T3 sets
   `earliest_utc` in paths.json.
4. **The session's own gates:**
   - VM STOPPED, and the keeper / watchdog units inactive and their timers disabled, twice;
   - pins and sync hashes twice;
   - `.last_start_attempt` at least 1 h old;
   - the price strictly under $3/GPU-h, at most 20 s before the start;
   - the fuse armed and read back.

## 9. Desk margins (MEASURED: `desk/margins.py` on the main job's fetched records, 2026-11-09 ~14:00 UTC; main results' md5s unchanged)

| run | clean max bias / bound | clean max excess / bound | smallest defect / bound | defects below bound |
|---|---|---|---|---|
| t32 | 0.270 (L17.r5) | 0.088 (L17.r5) | 3.58x (L17.r0, Q-expert) | 0 of 100 |
| t1024 | 0.607 (L24.r5) | 0.130 (L52.r7) | 3.38x (L17.r2, Q-expert) | 0 of 100 |

These equal T3's cross-check in serving/m0e_20261109_v16/STAGES.log: t1024 min 3.38x on L17.r2, t32 min 3.58x on
L17.r0, and clean max t1024 bias 0.607, t32 0.27, excess 0.13 and 0.088.
