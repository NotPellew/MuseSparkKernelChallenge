# PRE-REGISTRATION: ev4 (serving/m0e_20261112_ev4), a REPORT-ONLY companion-test job for the v2c patch 75f5bab8 on SGLang 297e54fd, one H200 (NOT RUN)

Written 2026-11-12 by the implementation sub-agent (Opus 5.5) for T3: ev1's text 09:25-10:10 UTC, ev4's changes
12:10-12:40 UTC. MEASURED = run or read here (file named); CLAIMED = inferred (basis given).

**ev4 against ev3** (`serving/m0e_20261112_ev3/`, sealed PREREG 13e8c942 / PINS efa3c2eb / MD5SUMS e36e8b3e; never
edited). Sol's re-check of ev3 (`serving/m0e_20261112_ev3/REVIEW_ev3_sol.md`) was FIX FIRST again, and only in the memory
scorer. Yannic decided (~12:05 UTC) to SPLIT the job: **ev4 is ev3 with the memory part removed.** Only the companion
tests run (Part 1).

**The memory question is out of scope for ev4** and paused until today's stage 4 result shows whether the judge reports or
enforces GPU memory. ev4 states no memory result of any kind.

- **Removed:** the memory probe (`box/ev1_mem.py`), its scorer, the realprobe copy it imported, the 54.36-GB fetch plan
  and its generator, the fetch itself, the memory container, their sync entries, fixtures and tests.
- **Kept byte-identical to ev3** (`tools/seal_ev1.py` P11: equal after the packet name's rename): the companion part (the
  tests, inventories, NC, parser and its fixtures and mutation test), v23's process control, the default-deny cleanup and
  create gate, `session.py`, `stop_plan.py` and `remote_preflight.sh`.
- **Changed only because of the removal** (REPORT.md section 1 lists each with its reason): the launcher, flow, summary,
  sync list, SESSION_DIFF, this file, the tests that expected a memory part, and the seal and runner tools.
- **Deadlines: unchanged.** The stop plan's windows are upper bounds; the session ends when the launcher does, so nothing
  forces a change, and keeping them keeps every reviewed deadline.
- **Disk:** the launcher's /var/tmp floor goes back to v23's 30 GB (ev1-ev3 needed 80 for the fetch).
  `remote_preflight.sh`'s 155-GiB floors are unchanged: conservative, and nothing in ev4 needs more.

The memory history (ev1-ev3) is in those packets.

## 0. Why, what it may decide, and the GO

**Why.** The final-bytes reviews of v2c (`serving/m0e_v2c_20261111/`, md5 `75f5bab8c5508f7b3e2645d2ce5fa42a`) are split:
Opus SUBMIT-READY, Sol NOT READY (`REVIEW_final_sol.md`). Sol's two blockers are evidence gaps, not defects:
- **B1:** the companion GPU test has never run. Sol requires retained, non-skipped device results against these bytes,
  the current base and toolchain, for the intended formats, plus a negative control; and the CPU quantization companion's
  old import paths ported.
- **B2:** the +2 GB per GPU rule. Sol requires a judge verdict, or matched stock-vs-patched per-GPU accounting (or
  conservative bounds) over load, admission, CUDA-graph capture and serving under the submitted flags. **ev4 does not
  address B2:** out of scope, and paused until today's stage 4 result shows whether the judge reports or enforces GPU
  memory.

**What it decides: nothing by itself.** Decision F: ev4 (as ev1) is its own job, report only; it gates no stage. Its results go
to the two reviewers. Decision G: it is built on v23's CLEAN harness (`serving/m0e_20261111_v23/`).

**The GO (Yannic, 2026-11-12 ~08:08 UTC, for ev1; carried over to ev2 and ev3, and then carried over to ev4 under the
standing rule: the same patch md5 75f5bab8c5508f7b3e2645d2ce5fa42a and the same conditions; `DECISIONS.log.t3`).** ONE
H200 start of this sealed job, only after:
- Sol's review of the sealed ev4 job is CLEAN;
- the operator prep passes;
- the eu-north1 spot price is under $3/GPU-h.

Cap 45 GPU-min. Report only. The image is already on the VM (section 2a refuses rather than pulls). T3: the start will be
after 18:00 UTC.

## 1. Process control: v23's, unchanged in substance

- `box/run_ev1.sh` keeps v23's preflight, pinned `rp_lib.sh` (229f9acb: clip, bounded, cap_for, identity-bound signals,
  watchdog, `rp_verify_cleanup`), the create gate with its default-deny records (v20-v22), section 2a's helpers under
  C2B with `helper_gone`, `cleanup()`, the traps and the idle guard (`box/idle_guard.py`, v23's bytes).
- **The only gate change:** the starts are labelled `helper | companion | memory` (were `helper | stage2b | stage3`), in
  `create_resolved`'s pattern; ev4 never starts a memory container (the label stays, unused, so the gate is ev3's
  bytes). The companion container is C2B (`m0e2b_<pid>_<ts>`) and, with no second container, also the receipt's
  container (CNAME = C2B). `session.py`'s cleanup inspection (`container_2b`, the receipt's container) is unchanged.
- **The operator session** is v23's (`box/operator/session.py`) with two paths re-pointed (`detached.sh`, the idle-flag
  release). `stop_plan.py`: only `LAUNCH_WINDOW` changes (section 5). The sync list (`box/operator/SYNC_FILES.txt`)
  follows v22's rule: no `tests/out`, and it expands to exactly MD5SUMS_ev1's files plus MD5SUMS_ev1 and REPORT.md
  (`tools/seal_ev1.py` checks it).
- **The flow** (`box/flow.sh`): the companion setup, its three runs, its teardown, then the cleanup and the verdicts,
  always in that order. A failing pytest run is a result, never a stop (`comp_run ... || true`).

## 2. Section 2a: the trees (no pull)

From the image's own package (`/sgl-workspace/sglang/python/sglang`), copied out by a helper, cut to 297e54fd's file list
and md5-checked against `manifest/base_297e54fd.md5` (v23's), three trees under one root:
- **stock:** that base, unchanged (re-checked after the others are made);
- **patched:** the base plus the v2c patch, checked against `manifest/tree_m0e.md5` (v23's = v2c's `evidence/tree_v2c.md5`);
- **NC:** the patched tree plus `manifest/nc_mutation.diff`, checked against `manifest/nc_tree.md5` (the 14 lines of
  `tree_m0e.md5` with the one mutated file's md5).

The companion tests (`companion/test/`, md5s in `manifest/companion_tests.md5`) are copied into the patched and NC trees.
The pinned image must already be present (its digest and config read back, as v23); absent means exit 2, no pull.

## 3. What each part measures

### Part 1: the companion tests (one container, all inside the companion window)

The companion is the separate test set planned for the companion PR (`serving/m0e_reshape_20261109_v4_companion/`), not
part of the patch. Its 8 files plus 297e54fd's `test/pytest.ini` (`asyncio_mode = auto`) are copied in. pytest runs with
cwd = the tree and rootdir = its `test/`. The arguments are in `box/companion_args.sh`, shared with
`tools/collect_inventory.sh`, so the box runs exactly what the inventories were collected from.

| run | what | planned cases (`manifest/`) | env |
|---|---|---|---|
| cpu | the seven CPU files | 72 (`companion_cpu_cases.txt`) | CUDA hidden, patched tree |
| gpu | `kernels/ops/moe/test_muse_spark_wgs.py`: LUT, PRMT, SC6, 47 cases each (widths 1..1024, decode widths with live local routes, graph replays incl. new inputs, the in-test corrupted-bank control, banks unchanged after) | 141 (`companion_gpu_cases.txt`) | GPU 0, patched tree, fresh `TORCH_EXTENSIONS_DIR` (cold builds) |
| nc | **the negative control:** the same GPU file's SC6 cases (`-k sc6`) on the NC tree | 47 (`companion_nc_cases.txt`) | GPU 0, NC tree, its own fresh build dir |

Each run is `pytest -v -p no:cacheprovider --junitxml=...` in `docker exec`, with a TERM cap inside and a KILL cap
outside.

**The two port changes to the quantization companion file** (`unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py`;
the other 7 files are the reshape packet's bytes):
1. **Sol's import port:** line 24 is now `from sglang.srt.layers.muse_spark import muse_spark_nvfp4_moe as hook`, and
   line 353 is now `from sglang.srt.layers.muse_spark import muse_spark_fp4_moe`. 297e54fd moved these modules there.
2. **A fixture port (my decision, flagged for both reviewers).** With only the import port, 6 of its cases fail on v2c in
   the judge image (MEASURED: `tests/fixtures/real_cpu_fail6_importonly.{xml,log}`, 66 passed, 6 failed, exit 1).
   - The cause: v2c's C1 policy `_fast_moe_eligible` reads the layer's model configuration: geometry 32 / 4096 / 4096 /
     top-8, BF16 `params_dtype`, `moe_runner_config.is_gated`, EP size.
   - The file's fake `_Experts` layer (4 experts, 64 wide, no config) is therefore ineligible, so v2c raises "admission
     took a layer the update policy calls ineligible", and an ineligible layer is never marked.
   - The port gives the fake layer the configuration that `MuseSpark1xFp4Experts` sets for Muse Spark at EP8. Its
     tensors stay small, and no assertion changes.
   - Result: **72/72 pass** in the judge image (MEASURED: `tests/fixtures/real_cpu_pass.{xml,log}`).
   - The diff against the reshape packet's file is lines 24 and 353 plus 6 added lines in `_Experts.__init__`
     (`tools/seal_ev1.py` checks exactly this).

**The negative control** (Sol's "a deliberately broken build or format that must FAIL"):
- **The break:** `manifest/nc_mutation.diff` changes one line of `wgs_common.cuh`'s `dq4`, the E2M1 decode every build
  uses, to `r0 = (q & M) ^ 0x80008000u`. Two of every 8 FP4 codes then decode with the wrong sign.
- **Why this break:** it is non-uniform within every expert, so Muse Spark's post-expert RMS norm cannot cancel it. A
  uniform per-expert scale (for example a doubled global scale) would be cancelled by that norm exactly and could PASS.
  That was my first idea, and I rejected it for that reason.
- **It cannot hang:** it changes values only, never control flow, routing or synchronisation.
- **Identity:** the NC tree's assembled CUDA has sha256 `c7966bbe…` and tag `aab91cd6` (MEASURED; the clean tree's are
  `b3a158ce…` and `738f2613`). Its library therefore has a different name, so a clean cached build can never stand in
  for it.
- **It builds:** both sources compile for sm_90a with the image's nvcc 13.0 and torch's flags (MEASURED:
  `tools/compile_check.sh`; objects of 2,603,328 B and 2,639,168 B). A failure on the H200 can therefore only come from
  the numerics.
- **Expected (CLAIMED):** 33 failed, 14 passed. The failing cases are the 17 reference widths with a local route, the 15
  decode widths and the corrupted-bank control. The passing cases are T=1, which has no local route, and the 13
  graph-vs-eager cases, which compare the broken kernel with itself.

### Memory: out of scope for ev4

ev1-ev3's Part 2 (matched stock-vs-patched memory accounting) is removed. The memory question is out of scope for ev4 and
paused until today's stage 4 result shows whether the judge reports or enforces GPU memory. Nothing here measures,
bounds or asserts anything about GPU memory. The host NVML samplers still run (v23's harness), but nothing judges them.

## 4. Verdict rules (report only; nothing gates on them)

**Part 1** (`box/ev1_companion.py`). The authority is the JUnit XML, the recorded exit code, the run's records and the
job's identity (companion v3's decision A). The text log must exist and be non-empty; it is attached, not parsed.

A run is INCOMPLETE unless every rule E, X, J, D, T, I, R, K, L holds (the parser's docstring has them in full).
Sol's four parser blockers (companion v3 review, issue 4; report-only v3 review, issue 2) are fixed:
- **Root totals:** the `<testsuites>` root may carry only `name="pytest tests"`. Aggregate totals that could contradict
  the suite are refused.
- **Text-only leaves:** every leaf (`failure`, `error`, `skipped`, `system-out`, `system-err`) must be text only; a
  nested element is refused.
- **Encoding-independent DTD refusal:** the bytes must start with pytest's exact UTF-8 declaration and decode as strict
  UTF-8. expat then refuses any DOCTYPE, entity, PI or comment.
- **Container evidence reconciled:** the container name equals `batch_env.txt`'s `container_2b`, `create_state.txt`
  records exactly one companion start (pending, then resolved), `container_run.rc` is 0 and the id is well-formed. The
  cleanup is reported as findings.

Run verdicts:
- cpu and gpu: **PASS** (exit 0, every planned case passed), **FAIL** (consistent, ≥1 failed or errored, exit 1), or
  **INCOMPLETE** (anything else, including any skip).
- nc: **CAUGHT** (a consistent FAIL with at least one `<failure>`), **NOT_CAUGHT** (a PASS), or **INCOMPLETE** (errors
  only, or anything else).

**Part 1 is PASS iff cpu PASS, gpu PASS and nc CAUGHT**; FAIL if no run is INCOMPLETE; otherwise INCOMPLETE.

**Summary** (`box/ev1_summary.py`): exit 0 when Part 1 is PASS or FAIL, 3 when it is INCOMPLETE; it states the memory part
as out of scope. The launcher
exits 6 when its cleanup is not verified, 2 on a refused preflight, image or tree.

## 5. Time and budget (cap 45 GPU-min)

**Stop plan.** `stop_plan.py` changes only `LAUNCH_WINDOW`, 3520 → 990. Every offset after the box hard end is v2's and
v23's:

| deadline | S + s |
|---|---|
| BOX_HARD_END | 2040 |
| POLL_END | 2070 |
| RECOVERY_END | 2130 |
| STOP2_AT | 2260 |
| STOP_SESSION_END | 2305 |
| FUSE_AT | 2310 |
| CONFIRM_END | 2550 |

Envelope rows a-e: **36.08 / 38.23 / 38.98 / 41.50 / 42.50 GPU-min**. The last local command (the fuse service's 90-s stop
grace) is by S+2640 = **44.0 GPU-min ≤ the 45 cap** (`tests/test_stop_plan.py` C2b, E1, E2).

**Launcher windows.** HARD_END = launch + 1950, lowered to S+2040. STAGE_END = HARD_END − 120. The companion window ends
at min(launch + 960, STAGE_END).

**Caps (CLAIMED):**

| step | cap (s) |
|---|---|
| section 2a: inspect / write / tree / md5 | 30 / 60 / 180 / 120 |
| companion: container start / identity | 120 / 60 |
| companion: cpu / gpu / nc | 120 / 600 / 240 |

Section 2a's worst case (every step at its cap), plus a launch at S+300 and the 120-s reserve, stays inside S+2040 (C3b).
A run left with under 60 s is skipped and recorded, and its verdict is INCOMPLETE.

**Expected use: about 12-18 GPU-min (CLAIMED).** v23's clean session took 12.53 GPU-min with a 7-min box run (MEASURED
by T3). ev4's box run is about 8-10 min:
- section 2a: about 1 min;
- Part 1: about 6-9 min (three cold builds at about 65 s each, MEASURED in v23's warm stage; the file's own estimate is
  360 s; the NC is one more build plus 47 cases).

The cap and the bound are unchanged: 45 and 44.0.

## 6. Exemptions

No timing claim: no A/A, no balanced order, no P4 clock gate, no nsys pass. This is a report-only test job. The run is not
a 2,000-replay soak.

## 7. Offline proof

`tools/run_tests_ev1.sh` runs every suite from a private copy (REPORT.md section 3). ev4 keeps ev3's suites minus the
memory ones (the memory scorer's fixtures and mutation test, the sampler test, the memory dry run and the fetch-plan
check). Its additions:
- seal P13: nothing memory-related in the packet, the sync set, the pins or the launcher's code;
- P11 against ev3, with the removed files listed;
- a seal_nc mutant that puts a memory file back.

## 8. Risks (CLAIMED)

- **The GPU companion has never run on an H200.** A FAIL there is a finding for the reviewers, not a job failure.
- **The memory question (Sol's final-review B2) stays open:** out of scope here and paused until today's stage 4 result.
- **The NC's 33 / 14 split is CLAIMED.** CAUGHT needs only at least one `<failure>` in a consistent FAIL.
