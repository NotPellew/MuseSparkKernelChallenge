# PRE-REGISTRATION: ev3 (serving/m0e_20261112_ev3), a REPORT-ONLY evidence job for the v2c patch 75f5bab8 on SGLang 297e54fd, one H200 (NOT RUN)

Written 2026-11-12 by the implementation sub-agent (Opus 5.5) for T3: ev1's text 09:25-10:10 UTC, ev2's changes
10:20-11:00 UTC. MEASURED = run or read here (file named); CLAIMED = inferred (basis given).

**ev3 against ev2** (`serving/m0e_20261112_ev2/`, sealed PREREG e5f0594b / PINS 4c8c2a9c / MD5SUMS 0975b1bf; never
edited; written 11:10-11:40 UTC). Sol's re-check of ev2 (`serving/m0e_20261112_ev2/REVIEW_ev2_sol.md`) closed B2 and
B3 and left ONE item, B1. ev2's scorer accepted contradictory P2/P3 phase peaks as COMPLETE, and one control flipped
OVER to WITHIN. ev3 changes only that:
- **What `box/ev1_mem_score.py` now does:**
  - it reconciles every phase's aggregate with the per-layer, per-capture and byte records it summarises (section 4);
  - it applies the same rules to both arms;
  - a mismatch means INCOMPLETE;
  - it judges WITHIN / OVER only from reconciled, complete records; otherwise every row and derived value reads "not
    judged";
  - it reads nothing but the two records, and its CLI takes no override.
- **Its tests:** the positive fixture is now cross-consistent, and the fixtures and mutation test have new cases
  (section 7).
- **Everything else:** ev2's bytes, with the packet name re-pointed (`tools/seal_ev1.py` P11 now against ev2).

**ev2 against ev1** (`serving/m0e_20261112_ev1/`, sealed PREREG 537e4afb / PINS 19017acc / MD5SUMS 227b912a; never
edited). Sol's QA of ev1 (`serving/m0e_20261112_ev1/REVIEW_ev1_sol.md`) was FIX FIRST on three items, all in Part 2. The
companion part held; Sol judged the CPU fixture port faithful. ev2 changes only:
- **B1:** `box/ev1_mem_score.py`. Part 2's records are COMPLETE only when every required record is present and
  consistent: identity (each arm's tree by the md5s of the 14 patch-touched files as imported, the device, rank, layers,
  sizes); the exact capture inventory; byte totals that add up and match across the arms; finite outputs with their
  count; every phase's measures consistent; sampler health. Anything else is INCOMPLETE, never an exception. The
  probe (`box/ev1_mem.py`) now records what this needs: the files' md5s, the native bytes per layer, the number of
  finite checks (whose keys no longer collide where a size is in both lists).
- **B2:** NVML numbers are named and reported as sampled maxima, never judged. The torch measures are the allocator's
  true peaks, reset per phase. Failed samples are counted, no longer dropped. Non-torch true peaks are INCOMPLETE: no
  conservative bound exists. The interval stays 50 ms.
- **B3:** the other ranks and the memory outside the MoE layers are UNKNOWN (section 3). No compliance is asserted for
  anything not measured.
- **Added:** `box/operator/SESSION_DIFF.md` (v23's, updated for ev2).
- **The seal tool** (`tools/seal_ev1.py`) sets a+r / a+rX before sealing, and checks it.
- **New controls** for all of the above (section 7).

Everything else is ev1's bytes with the packet path re-pointed (`tools/seal_ev1.py` P11). The file names keep ev1's,
as v17-v23 kept m0e's.

## 0. Why, what it may decide, and the GO

**Why.** The final-bytes reviews of v2c (`serving/m0e_v2c_20261111/`, md5 `75f5bab8c5508f7b3e2645d2ce5fa42a`) are split:
Opus SUBMIT-READY, Sol NOT READY (`REVIEW_final_sol.md`). Sol's two blockers are evidence gaps, not defects:
- **B1:** the companion GPU test has never run. Sol requires retained, non-skipped device results against these bytes,
  the current base and toolchain, for the intended formats, plus a negative control; and the CPU quantization companion's
  old import paths ported.
- **B2:** the +2 GB per GPU rule. Sol requires a judge verdict, or matched stock-vs-patched per-GPU accounting (or
  conservative bounds) over load, admission, CUDA-graph capture and serving under the submitted flags.

**What it decides: nothing by itself.** Decision F: ev2 (as ev1) is its own job, report only; it gates no stage. Its results go
to the two reviewers. Decision G: it is built on v23's CLEAN harness (`serving/m0e_20261111_v23/`).

**The GO (Yannic, 2026-11-12 ~08:08 UTC, for ev1; carried over to ev2 and then carried over to ev3 under the standing rule:
the same patch md5 75f5bab8c5508f7b3e2645d2ce5fa42a and the same conditions; `DECISIONS.log.t3`).** ONE H200 start of
this sealed job, only after:
- Sol's review of the sealed ev3 job is CLEAN;
- the operator prep passes;
- the eu-north1 spot price is under $3/GPU-h.

Cap 45 GPU-min. Report only. The image is already on the VM (section 2a refuses rather than pulls).

## 1. Process control: v23's, unchanged in substance

- `box/run_ev1.sh` keeps v23's preflight, pinned `rp_lib.sh` (229f9acb: clip, bounded, cap_for, identity-bound signals,
  watchdog, `rp_verify_cleanup`), the create gate with its default-deny records (v20-v22), section 2a's helpers under
  C2B with `helper_gone`, `cleanup()`, the traps and the idle guard (`box/idle_guard.py`, v23's bytes).
- **The only gate change:** the starts are labelled `helper | companion | memory` (were `helper | stage2b | stage3`), in
  `create_resolved`'s pattern. The container names keep v23's schemes: the companion container is C2B (`m0e2b_<pid>_<ts>`),
  the memory container CNAME (`m0e_<pid>_<ts>`), named only after the companion one is verified gone (v23's rule for
  stage 3). So `session.py`'s cleanup inspection (`container_2b`, the receipt's container) is unchanged.
- **The operator session** is v23's (`box/operator/session.py`) with two paths re-pointed (`detached.sh`, the idle-flag
  release). `stop_plan.py`: only `LAUNCH_WINDOW` changes (section 5). The sync list (`box/operator/SYNC_FILES.txt`)
  follows v22's rule: no `tests/out`, and it expands to exactly MD5SUMS_ev1's files plus MD5SUMS_ev1 and REPORT.md
  (`tools/seal_ev1.py` checks it).
- **No gating between the parts** (`box/flow.sh`): Part 2 runs whatever Part 1 found. The memory container starts only
  after the handoff check (v23's `stage2b_handoff.py check --require-clean`: the companion container gone, no server, GPU
  idle); otherwise Part 2 is recorded as not run. A failing pytest run is a result, never a stop (`comp_run ... || true`).
  The cleanup and the verdicts always run, in that order.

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

### Part 2: matched memory accounting (one container, two fresh processes)

`box/ev1_mem.py` runs once per arm in a fresh process:
- **stock:** `PYTHONPATH` = the stock tree;
- **patched:** `PYTHONPATH` = the patched tree, with `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE` unset, so its default (on)
  applies, as on the judge.

Both arms run the same code. Each builds the REAL `MuseSpark1xFp4Experts` for all 60 NVFP4 experts layers (1..60; layers
0 and 61 are excluded from NVFP4 in `hf_quant_config.json`) of **EP8 rank 0**: 32 local experts at offset 0 of 256.
- **The data:** rank 0's real checkpoint slices, `manifest/fetch_plan_ev1.json` (540 ranges, 54,359,040,000 B of which
  60 × 905,969,664 B are the experts' codes and block scales).
- **The fetch:** v23's pinned `hfrange.py`, started on the host after section 2a, so it overlaps Part 1 (MEASURED
  301.55 MB/s in v23, so about 3 min, CLAIMED).
- **The run context:** the judge's MoE flags are published (`--quantization modelopt_fp4 --moe-runner-backend marlin`;
  `realprobe_297e54fd.py publish_judge`, v23's byte copy), and the EP8 rank context is stubbed as in v23's probe.

The phases follow the server's order (297e54fd: `load_model`, the quantization hooks, graph capture, then the KV pool is
sized):

| phase | state |
|---|---|
| P0 | CUDA context only |
| P1 | every layer's native tensors resident (the checkpoint layout, as the loader leaves it) |
| P2 | each layer's `process_weights_after_loading` in layer order. Stock: the Marlin repack. Patched: admission (build, bank repack, self-test) or stock Marlin. The peak is the maximum over the per-layer peaks. |
| P2e | after `torch.cuda.empty_cache()`; the KV sizing reads free memory after an empty_cache |
| P3 | the 60-layer MoE chain captured as CUDA graphs into ONE shared pool (297e54fd's global graph pool, `runner_utils/pool.py`), largest first in each phase. Prefill: the 74 breakable-graph token sizes 4..16384 that this image captured (MEASURED, v23's stage 2b server log). Then decode / verify: 8 tokens per request × the speculative batch sizes 1..8, 10..32 step 2 = 8..256 (CLAIMED from `cuda_graph_hook.py`; no judge log). |
| P4 | every graph replayed, then one eager chain at 16384 tokens |

Inputs: seeded uniform top-8 of 256 experts and random BF16 hidden states.

Per phase the probe records:
- **torch:** allocated and reserved now, and their **true peaks** over the phase (`torch.cuda.max_memory_allocated` /
  `max_memory_reserved`, reset at the phase's start; P2's is the maximum of its per-layer resets). These are the caching
  allocator's own high-water marks, so they miss no torch allocation, but they cover torch-managed memory only.
- **NVML:** device memory used now, plus its **sampled maximum** and sampled minimum over the phase (a 50 ms sampler),
  its source, sample count, failed samples, and the number of processes NVML lists. These are sampled values, not peaks:
  an allocation that lives between two samples is not seen (Sol's modelled control; `tests/test_meter.py` T1).
- **per layer:** in P1 its native bytes; in P2 seconds, outcome, allocated after, the hook's torch peak, and the layer's
  exact held bytes;
- **after P2:** the shared scratch (patched).
- **identity:** the md5 of each of the 14 patch-touched files as the process imported them, and the device.

The host also samples `nvidia-smi` memory and compute-apps every 500 ms, for the whole job.

`box/ev1_mem_score.py` reports **patched minus stock** for each phase and measure:
- the torch measures against LIMIT = 2,000,000,000 B (WITHIN below, OVER at or above);
- the NVML values reported only, never judged. A difference of two sampled maxima bounds nothing.

It also derives, judged as the torch measures:
- **persistent:** layer bytes + shared scratch;
- **transient:** the P2 torch peak minus P1 allocated;
- **graphs:** P3 reserved minus P2e reserved.

**What this job does not measure (ev2, Sol's ev1 QA B2 / B3).** These are not bounded here, and no compliance is
asserted for them:
- **Non-torch true peaks: INCOMPLETE.** Out of torch's allocator: CUDA contexts (including any build child's),
  cuBLAS / NCCL workspaces and driver allocations. NVML sees them only at its samples, and nothing here bounds what
  falls between samples. If NVML lists a second process during admission, that is reported. If it lists none, a build
  child's context is not excluded.
- **The other 7 EP ranks: UNKNOWN.** Only rank 0's experts are built. Another rank can take a different scale format,
  fallback or build path, so rank 0's transient and outcome do not bound another rank's.
  - **Persistent-layout estimate** (an estimate with its assumptions, not a bound): IF a rank's layers are admitted with
    the same layouts as the arithmetic in Sol's `REVIEW_final_sol.md` B2, its persistent delta is 60 × (bank − stock)
    per layer plus the 164,685,344-B shared scratch: −1,344,764,896 B with SC6 on all layers, +165,184,544 B with SC6
    on none (MEASURED there as tensor sizes).
  - That assumes no other persistent allocation differs, which is not measured.
- **Memory outside the MoE experts layers: UNKNOWN.** That is attention, dense layers, embeddings, the DFlash draft
  model, communication buffers, whole-model graphs, and the allocator's and libraries' lifetimes across the whole model.
  - The patch's file list (14 files) does not establish a zero delta there.
  - Whether the draft model has NVFP4 experts layers that the hook would take is not checked.
- **What follows:** these results alone leave the complete-serving-memory part of Sol's final-review B2 unresolved. They
  measure rank 0's MoE layers under the stated phases. The torch peaks are true peaks of torch-managed memory; the NVML
  values are sampled.

**How the judge most likely measures (CLAIMED).** The rule (`llms.txt:189`): "Your build can use at most 2 GB more GPU
memory per GPU than stock SGLang". No accounting interval is stated. 297e54fd sizes the KV pool after graph capture
(`kv_pool_runtime.py:60-77,141-157`): free memory after an empty_cache, minus a headroom of 15 % of the pre-load memory
at `--mem-fraction-static 0.85`. So after startup both builds fill each GPU to about the same total. A persistent weight
or graph delta then moves the KV token count, not the GPU's used memory.

My reading (CLAIMED, unverified): the judge most likely compares an NVML / `nvidia-smi` used-memory reading per GPU,
sampled during the serve check. Under that reading the steady state shows about 0 delta. A load-phase peak, P2 here, is
reached while the KV pool does not yet exist. It would matter if the judge sampled the whole startup and compared that
peak with stock's. ev2 measures rank 0's torch true peak there; it does not measure the node.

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

**Part 2** (`box/ev1_mem_score.py`; ev2, Sol's B1; the scorer's docstring has the rules in full). The records are
**COMPLETE** only when every required record is present and consistent:
- **run:** exit 0, complete, no error, the right arm.
- **identity:** rank 0; an H200 device record, the same in both arms; sglang from the arm's own tree; the 14
  patch-touched files' md5s as imported = `manifest/tree_m0e.md5` (patched) or 297e54fd's (stock, 11 absent); the switch
  on (patched).
- **layers:** 1..60 planned, loaded and prepared in order, each entry consistent; fast_layers = its count; no fast stock
  layer.
- **bytes:** 60 native entries, each ≥ 905,969,664 B, summing to the total and equal across the arms; the held bytes
  summing to `layers_bytes_after_P2`; a consistent shared scratch.
- **captures:** exactly the 94 pre-registered (phase, T) in order, with consistent bytes.
- **finite:** all true, no nonfinite entry, 189 checks.
- **phases:** P0 to P4 each with exactly the recorded keys and consistent integer measures (now ≤ peak, allocated ≤
  reserved, NVML now inside its sampled range, CUDA's total constant and ≤ NVML's).
- **sampler:** NVML source at 50 ms, no failed sample, at least one sample in each lasting phase. A phase where NVML
  lists no process is a finding.

**reconciled** (ev3). Every phase's aggregate must agree with the per-item records it summarises. These relations follow
from `box/ev1_mem.py`'s order of operations: nothing is allocated or freed between the reads each relation joins. The
same rules apply to both arms; the scorer's docstring has them in full.
- **P1:** allocated ≥ the native storages.
- **P2:** its peaks are the maximum of the per-layer peaks, and its allocation is the last layer's. The first layer's
  peak is ≥ P1's allocation, and every layer's peak ≥ the previous layer's allocation. The allocation is ≥ the layers'
  live bytes + the scratch.
- **P2e:** its allocation is P2's; its reserved ≤ P2's; its peaks equal its readings.
- **P3:** its peaks are ≥ every capture's readings and ≥ P2e's; its readings are the last capture's; the first capture
  is ≥ P2e's allocation.
- **P4:** its peaks and allocation are ≥ P3's allocation and reservation.

Anything else is **INCOMPLETE** with its reasons, never an exception. Judged against +2 GB, and ONLY when the records are
COMPLETE: the torch true peaks and the derived torch quantities, whose headline names every OVER one. On INCOMPLETE
records, every row and derived value reads "not judged (records INCOMPLETE)". No CLI option or other input sets any of
them. NVML values are reported as sampled maxima. The
NOT COVERED items (section 3) are printed with every score.

**Summary** (`box/ev1_summary.py`): exit 0 when Part 1 is PASS or FAIL and Part 2 is COMPLETE, 3 otherwise. The launcher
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
| memory: stock / patched | 420 / 600 |

Section 2a's worst case (every step at its cap), plus a launch at S+300 and the 120-s reserve, stays inside S+2040 (C3b).
A run left with under 60 s is skipped and recorded, and its verdict is INCOMPLETE.

**Expected use: about 18-30 GPU-min (CLAIMED).** v23's clean session took 12.53 GPU-min with a 7-min box run (MEASURED by
T3). The box run is about 15-20 min (ev2 changes no step):
- section 2a: about 1 min;
- Part 1: about 6-9 min (three cold builds at about 65 s each, MEASURED in v23's warm stage; the file's own estimate is
  360 s; the NC is one more build plus 47 cases);
- Part 2: about 6-9 min (stock about 2-3 min; patched about 4-6 min with a cold SC6 build, then about 2.7 s per layer of
  admission, MEASURED in v23's items).

## 6. Exemptions

No timing claim: no A/A, no balanced order, no P4 clock gate, no nsys pass. This is a report-only test and memory job;
allocator byte counts are not timings. The run is not a 2,000-replay soak.

## 7. Offline proof

`tools/run_tests_ev1.sh` runs every suite from a private copy (REPORT.md section 3). ev2 adds:
- `tests/mutation_mem_score.py`: every required record dropped or contradicted must read INCOMPLETE, neutral changes
  must stay COMPLETE. Its `--ff-ev1` mode is the fail-first: Sol's record cases through ev1's scorer.
- `tests/test_meter.py`: the sampler's B2 controls.
- `tests/fixtures_mem_score.py`: now 36 cases, including Sol's eight. Its real records come from ev2's probe on this
  PC's GPU.
- The seal's P11 (ev2 = ev1 but the listed files) and P12 (permissions), and their seal_nc mutants.

ev3 adds (Sol's ev2 re-check B1):
- `tests/mutation_mem_score.py`: 28 cross-record mutants, one aggregate each contradicting its per-item records while
  every single-record rule holds. They cover P1, P2 (incl. Sol's flip and his zero-P2 control), P2e, P3 (incl. Sol's
  capture control) and P4, in both arms. Each must be INCOMPLETE here; with `--ff-ev2` each must leak (COMPLETE) on
  ev2's scorer, which is the fail-first.
- `tests/fixtures_mem_score.py`: a cross-consistent positive fixture; Sol's three controls (M35-M37); M38 (an
  unreconciled record is judged nowhere); M39 (the CLI refuses overrides).

## 8. Risks (CLAIMED)

- **The GPU companion has never run on an H200.** A FAIL there is a finding for the reviewers, not a job failure.
- **The patched arm may hit stock Marlin** for some layers: an admission rejection is recorded per layer, and the
  persistent delta then moves towards +0.165 GB.
- **The P2 torch true-peak delta will most likely be OVER +2 GB.** Admission's self-test held up to 4.82 GB allocated
  per item in v23 (MEASURED), against stock's repack transient. Whether the judge counts a load-phase peak is unknown
  (section 3).
- **Non-torch true peaks, other ranks and outside-MoE memory stay INCOMPLETE / UNKNOWN** after this job (section 3).
- **The decode / verify sizes come from source, not from a judge log** (section 3).
- **The fetch is 3x v23's bytes.** If HF throttles it, Part 2's later layers wait, and Part 2 is INCOMPLETE at its budget.
