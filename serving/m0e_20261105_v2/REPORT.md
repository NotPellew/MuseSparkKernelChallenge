# M0e v2: review round 2 fixes, patch and sealed box plan (written 2026-11-05, `date -u` 23:30 UTC; NOT RUN)

**Scope:**
- Everything in this directory is new.
- `serving/m0e_20261105/` (v1) is byte-identical, including both review reports. Its own seals still verify, and the
  review md5s were recorded before and after this round (section 9).
- No box, no `okc` check or submit, no git write, no 8-GPU test. No existing file outside this directory was touched.

**Labels:** MEASURED = a named record, command or log in `tests/out/`. CLAIMED = an estimate, with its basis.

## 1. The patch

| quantity | value |
|---|---|
| file | `patch.diff`, md5 **6afbe2f6bdd6579f4c71f4873abf3877**, **245,128 B** (MEASURED) |
| `check_patch.py` (409,600-byte limit) | CLEAN (MEASURED, fixture J9) |
| added lines | 4,772 across 14 files, 0 removed (MEASURED, `tests/out/line_counts.json`) |
| change from v1 | 5 files, **+92 / -63** (net +29): `__init__.py` +5/-5, `admission.py` +34/-23, `runner.py` +8/-0, `selftest.py` +23/-29, `quantization/muse_spark_nvfp4_moe.py` +22/-6 (MEASURED, `git diff --cached --numstat` in the scratch repo, whose files equal the v2 tree byte for byte) |
| change from M0d | +4,772 vs M0d's +4,218 (+554). Package host Python 1,611 physical lines (1,161 code) vs M0d's 1,114 (665 code); v1 was 1,598 (1,160 code). Integration files: environ 3, `muse_spark_fp4_moe.py` 16, `muse_spark_nvfp4_moe.py` 53 (v1: 37) lines (MEASURED, same json; v1 and M0d figures from the v1 REPORT, reproduced by both reviewers) |
| device code | **IDENTICAL** to M0d for all six builds (LUT / PRMT / PRMT+SC6, main and small): CUDA SHA256 `2db4a3d2...ec527`, C++ text, child source, `load_inline` arguments, defines and names (MEASURED, `tests/out/prove_device_code.log`). The four csrc files, `build.py` and `packing.py` have the same md5s as in v1 (MEASURED, `manifest/tree_m0e.md5` vs v1's) |
| ruff 0.15.1 (the pinned pre-commit version) | `ruff format --check` and `ruff check --select=F401,F821,F823,UP037` clean on all 9 changed Python files (MEASURED). The wheel was downloaded into the work dir with `pip download --no-cache-dir` (sha256 `4ab06405...`) and run from there: nothing installed, no pip cache written. SGLang has no ruff config at a55ab7d5, so the defaults are what its hook uses |

**Host growth.** The +29 lines are:
- the three-state mixed latch;
- the rank-uniform refusal (`_fast_moe_may_run`, the shared error text, the restore refusal);
- the 5-line device-move guard;
- the narrowed docstrings.

Removed: the old marker code in `admission._own_banks` and the withdrawn mixed rationale.

## 2. Patch fixes (in the requested order)

| # | fix | where | fixtures (MEASURED, `tests/out/fixtures_cpu.log`) |
|---|---|---|---|
| 1 | **Exactly-once mixed check:** `_MIXED[(device, main defines, small defines)]` is `attempted` / `passed` / `failed`. An attempted check is never repeated. After a failure, later layers of the pair keep stock with the reason "the mixed-route check failed earlier for this build pair", checked before builds or packing, so they cannot skip it. A per-layer failure before the attempt sets no state. **Admitted layers:** no layer of a pair is admitted before its mixed check passes (the first passing layer runs it). Layers of other pairs stay fast. Nothing is recalled, and this is not called a safety fix for admitted layers | `admission.py` | M1 (failed first layer, then another layer of the pair), M2 (per-layer failure before the check: no attempt), M3 (any non-pass exit records `failed`) |
| 2 | **Rank-uniform update refusal**, decided from facts every rank shares (switch on, CUDA available, capability (9, 0)) before local admission, on every Marlin experts layer. This includes the import-failure and build-failure paths. `restore_weights_before_loading` refuses under the same condition. Nothing is refused on setups that can never take the fast path | `quantization/muse_spark_nvfp4_moe.py`; `admission._own_banks` no longer sets it | K1 (SGLang's **real** `_unsupported_derived_weight_cache_error`, loaded from a55ab7d5's `weight_updater.py`, refuses identically on simulated fast, partial-stock, all-stock and import-failure ranks; natives freed only on fast layers), K2 (switch off / non-SM90 / no CUDA: updates and restore allowed), K3, G1b, F12 to F14 |
| 3 | **Mixed rationale corrected everywhere:** 2^-7 + 2^-7 + 2^-9 = 0.0176 > 2^-6; cancellation is not bounded by "4x"; a normalized route's norm is at most sqrt(H); the retained 7.5e-3 is a different statistic; 2^-4 is an engineering threshold, with the three mutants as required negative controls on every held-out item | `selftest.MIXED_BOUND` comment; PREREG section 2; DESIGN section 3; PR description | D1 to D4, D7 |
| 4 | **Narrowed claims:** only CUDA errors raised as `torch.AcceleratorError` stop loading; others (a launcher `TORCH_CHECK`) keep stock. The inverse proves a lossless bijection, not correct GPU interpretation. Device moves and offload after admission are unsupported: `FastMoe.forward` raises if the layer's bank buffer is no longer the runner's (5 lines, `runner.owner_buffers`). The weight-lifecycle text no longer says "Fixed" and states exactly what is refused and why | `admission.py`, `packing.py`, `runner.py` docstrings; PR description | G4 (a `layer.to(...)` after admission is refused at forward) |
| 5 | **Editorial:** `__init__.py` "no synthetic tests" removed. The four M0e change bullets moved after the changes list, so the NathenFernandes NOTICE sentence is contiguous again. The "cannot be done in this diff" claim is removed. `python/sglang/test/`: **no test added, companion PR kept**; the reason is below | `__init__.py`, PR description | J4 (every license / NOTICE line retained), J4b (NOTICE contiguous), J4c |
| 6 | **Host growth:** +29 net lines from v1 (section 1); ruff 0.15.1 clean | | |

**Why no test in `python/sglang/test/` (checked at a55ab7d5, MEASURED by `git ls-tree` and the hook source):**
- The directory holds shipped test helpers (`test_utils.py`, `test_marlin_utils.py`, `test_deterministic_utils.py`, …)
  and three unregistered GPU end-to-end tests under `manual/disaggregation/`.
- The pre-commit hook `check-no-registered-tests-in-package` rejects any CI-registered test under `python/sglang/`. Its
  docstring says such a file "would be shipped to users AND silently dropped by run_suite.py".
- So the only permitted form is an unregistered manual file that CI never runs. It would add up to 150 host lines
  against the instruction to keep host growth down, and give no regression protection.
- The CPU coverage stays outside the patch (89 fixtures), and registered tests go to the upstream companion PR under
  `test/registered/`.
- If Yannic wants a manual CPU test anyway, it fits the `manual/` convention. That is a one-line decision for him.

## 3. Box plan fixes (in the requested order)

| # | fix | where | tests (MEASURED) |
|---|---|---|---|
| 1 | **Fail-closed scorer, rewritten.** Every expectation is recomputed from sealed constants. It requires: the warm stage's exit, record, path and finiteness; a complete fetch (refused or aborted is FETCH FAILED CLOSED, never PASS); defines, names and the launch sequence recomputed; complete finite clean inventories on both builds, within bounds on admitted items; mixed clean < 2^-4 on every item; the consumed artifact hash; exact hook natives, buffers, refusal and widths T = {1, 8, 33, 400}; exactly one record per (defect, build) with no duplicates; finite mutant values or an `AdmissionRejected` witness; memory and phase records; NVML samples; the run's patch md5 and CUDA SHA256. Precedence: FETCH FAILED CLOSED > INCOMPLETE > INVALID > NOT SEPARABLE > FAIL > PASS | `box/m0e_score.py` | `tests/fixtures_scorer.py` **53/53**: S0, the reviewers' fabricated cases R1 to R25 (with R4b to R4e for the warm thresholds), and the carried S1 to S22. Expected verdicts are written in the fixture, not taken from the scorer |
| 2 | **Calibration order = production order.** `path_record` runs small (32 x T32) then main (T1024 -> 384 / 384 / 256), as `selftest._check_blocks` does, in Part A, Part B and the warm-up. The scorer asserts the exact 35-launch sequence | `box/m0e_probe.py` | CPU dry run: the scorer's own `path_problems` accepts the producer's record; sequence equal (MEASURED, `tests/out/dryrun_probe_cpu.log`) |
| 3 | **Warm-up and memory.** The throwaway process runs full production admission and the real hook on synthetic layers. It sets the small, main and mixed thresholds to synthetic-only infinity, restores small to `None` and the others to their sealed values, and is scored (before == after == sealed). Also: a bounded NVML sampler (500 ms); per item, torch allocated / reserved peaks; per call, inverse and reference times. Missing records are INCOMPLETE | `box/m0e_probe.py`, `box/run_m0e.sh`, scorer `warm` | scorer fixtures R1 to R5, R4b to R4e, R21, R22, R25 |
| 4 | **Path to final bytes:** `tools/finalize_bounds.py`, described in PREREG section 5 | `tools/` | `tests/test_finalizer.py` **13/13** |
| 5 | **Stop bound:** `box/operator/stop_plan.py`, wired into `session.py` | `box/operator/` | `tests/test_stop_plan.py` **16/16** |
| 6 | **PREREG text:** the zero-noise edge case (N = 0: bound D / R, separable iff D > 0); the numerics-only exemption with its reason; the dominant-disagreement witness claim removed (it was never implemented) | `PREREG_m0e.md` sections 2 and 6; launcher header | |

**One change beyond the brief, and why.** The brief said "synthetic-only bounds, restore `SMALL_BLOCK_BOUNDS=None`". v2
also opens the main block gate and the mixed gate during the warm-up, and restores both.
- Otherwise the real-weight thresholds (0.130 / 2.7e-3 and 2^-4) would judge synthetic numerics.
- A synthetic layer outside them would make the warm-up INCOMPLETE and waste the session. It could never cause a false
  PASS.
- The warm-up's job is plumbing.
- If Yannic prefers only the small gate opened, it is a three-line revert, then reseal.

**The finalizer (item 4).** It refuses unless all of these hold:
- the pre-run patch md5 matches;
- the artifact SHA256 matches;
- the artifact says separable;
- the artifact is bound to that patch md5 and to M0d's CUDA SHA256. The scorer now writes both into
  `small_bounds.json`.

It changes exactly two patch lines: the `None` line, to the repr-exact tuple, and that file's index line. It then writes
the new patch, `FINAL_IDENTITY.json` (both identities, the artifact hash, the bounds, the changed lines) and `MD5SUMS`.

On a fabricated artifact (MEASURED, `tests/out/test_finalizer.log`):
- it refuses each of 5 bad inputs;
- the final patch applies with whitespace errors fatal;
- the trees differ in exactly one source line;
- `check_patch.py` is clean (245,155 B);
- the device proof on the final tree is IDENTICAL.

**What carries over to the final bytes** (PREREG section 5):
- the smoke results. Part B set exactly those values at run time, the scorer checks they equal the artifact, and
  `selftest` reads the constant only at call time;
- device identity, which is proven again;
- the patch rules.

**What does not carry over:** the CPU fixtures that rely on `None`. They must be rerun on the final tree.

**The stop bound (item 5).** Three things are now kept apart:
- **Expected latency:** `vmctl stop` took 28.809 / 28.896 / 28.978 s, and STOPPED showed on the first status read
  (MEASURED, `events.jsonl` of `gate_ops_*1851`, `gate_ops_*1903`, `realprobe2_ops`).
- **Bounded attempts:** every command has a timeout and a latest start. The deadlines are listed in PREREG section 7.
  The main change is that every recovery command, and the status read inside a retry, now ends by S+1140. Before, a
  retry could end at S+1200, plus its own 30 s status read.
- **Confirmed stop time:** the cloud decides it. We bound only when we stop watching.

The fake-clock fixtures cover:
- a slow vmctl (attempt 1 hangs to 120 s, attempt 2 at S+1270);
- a failing vmctl (the fuse's stop observed by S+1355);
- a raising vmctl;
- a never-stopping cloud (STOP_NOT_CONFIRMED by S+1560, still exactly two attempts);
- a hanging status (each read <= 20 s);
- early and late cleanup;
- no session stop overlapping the fuse.

**Cloud-failure contingency.** If the VM is not STOPPED by S+1560:
- the session writes `STOP_NOT_CONFIRMED` and prints that Yannic must stop the VM from the Nebius console;
- the fired fuse is left as it is;
- HOLD_START is already restored.

A cloud that never honours a stop has no bound from our side. Not implemented: a box-side `shutdown -P` as a third
stop. Whether a guest poweroff stops billing on Nebius is unverified (CLAIMED unknown).

**New worst case: 26.0 GPU-min** (row e, the watching bound; row d, the fuse's stop timing out, is 25.0). Measured
against the 33.28 GPU-min left of 45 (MEASURED, 11.72 used): 11.72 + 26.0 = **37.72**, leaving 7.28. Row a, the
expected bounded path, is 19.58. The full table is in PREREG section 7.

## 4. Offline script: SCAFFOLDING, NOT COVERAGE (fixed, not run)

`offline/qualify_offline.py`, all eight reported defects:
1. `norm.weight` is now set from a given effective gain through the real norm class, never `torch.empty`. The exact gain
   is asserted.
2. The offset comes from `layer.local_expert_offset` everywhere, not 64.
3. `global-scale` passes the norm's own effective BF16 gain to `ref_models`, not w'. The artifact contract is written
   down: tensors and ints only, loadable with `weights_only=True`.
4. All-empty widths check exact zero and are recorded as `all_empty`. The production `mixed_statistic` returns 0 there
   (D7).
5. `library-id --compare` needs exactly `--ranks` records, one per rank, each with the six expected define tuples. The
   names are recomputed independently, the hashes must be 64-hex and the CUDA must be M0d's. An empty inventory fails.
6. `soak` captures a CUDA graph and replays it: 2,000 queued replays compared on device, plus 48 synced, per width. That
   is the retained M0d shape, without its default/swapped pairing.
7. The global-scale mutant uses distinct gate / up scales. It includes a kernel-only positive control (must reject) and
   records the shared-semantics blind spot.
8. The width docstring no longer promises iso gates it does not run.

It parses (MEASURED, `ast.parse`), and nothing more: no line has executed. It needs its own review before any run.

## 5. Evidence: what still applies, what has none

**Retained M0d qualification results that still apply, because the device code, build inputs and banks are identical.**
Basis:
- the device proof (MEASURED);
- fixtures B1 and B2: bank layout and bytes equal M0d's on the fixture layers (MEASURED, CPU);
- Sol's 174 ABI traces (MEASURED by Sol).

The transfer itself is CLAIMED by identity. Source: `h200/results/m0qual_20261104T001640Z/OPERATOR_REPORT.md`, all
MEASURED there.

| result | value | applies to |
|---|---|---|
| kernel numerics vs stock Marlin (synthetic) | worst batch rel L2 1.0260e-3, worst row 2.871e-3, lowest bit-identical share 0.930, 453/453 cases | the same kernel on the same inputs |
| determinism | soak 28,000 queued + 672 synced + 2,000 mixed + 308 prefill replays, 0 differing; 8 sixty-layer chains bit-exact | the kernel; M0e's host runner under graph capture is not separately measured |
| speed (MoE op, graph replay, clean clocks) | m0d/stock median T8 0.529, T32 0.608, T128 0.367, T256 0.335 | the kernel launch; not end-to-end |
| startup pieces | builds 168.2 s for the two SC6 libraries; scratch 0.1534 GiB; banks 49.219 GiB over 60 layers | the build and memory of the kernel state, not M0e's new checks |
| real-weight block margins (gate batch, 21 items) | clean maxima 3.57x (bias) / 8.99x (excess) below the main bounds | the main build's statistics on those inputs |
| hook and refusal controls | switch off, bad group size, eps, permuted map, expert TP, overlap modes keep stock | **only partly:** the same preconditions exist, but admission and the hook are new host code (fixtures F, H, K) |

**Fine-grained checks with no evidence on M0e (offline, scaffolding only):**
- device-decode known answers per scale family;
- the width and routing matrix (T = 1..64, 8..256 step 8, 385, 400, 768, 1024) and the chunk handoffs (383 to 1152);
- library identity across 8 ranks (needs the 8-GPU node);
- guard pages around banks and scratch;
- a graph soak of M0e's own runner;
- the independent global-scale reference on real items;
- the mutant matrix (including the global-scale blind spot);
- the LUT and PRMT builds on real weights. Part B qualifies only the scale families that occur.

**GPU-min for a later separate run of just those. A decision for Yannic, not part of this smoke run. CLAIMED, about 20
GPU-min:**

| part | minutes |
|---|---|
| VM start, sync, fetch-back, stop | about 2.4 (MEASURED shape, gate start 2) |
| six builds | about 8.4 (84 s per build, from the MEASURED 168.2 s for two) |
| widths and handoffs | about 2: 113 runs with FP64 references, about 1 s each (CLAIMED) |
| guards and soak | about 1: 7 widths x 2,048 replays, plus 400 guarded calls |
| global-scale on about 8 real items | about 2, including a 7-GB fetch |
| decode-ka and mutants | about 1 |
| margin | about 3 |

Its worst case would need its own launcher cap and stop plan, like this one (about 26). Two consequences:
- After this smoke run's worst case (37.72), the 45-min approval cannot also hold it. After the expected smoke time
  (about 9 to 12), it would only just fit.
- The 8-rank library identity needs the serving node, not one H200.

## 6. Findings from both reviews and what was done

Sol = `serving/m0e_20261105/REVIEW_sol.md`, Kimi = `.../REVIEW_kimi.md`.

| finding | source | done |
|---|---|---|
| Scorer PASS on warm exit 137, empty launch arrays, missing clean, NaN clean, mixed clean 100, no bounds hash, fictitious hook | Sol R1 | **fixed**; each case is a fixture (R1, R8, R11, R12, R14, R15, R17) |
| Scorer PASS on warm CRASH, refused fetch, swapped launch arrays, wrong natives/buffers/T999, inf mutants without witness | Kimi B1 | **fixed**; fixtures R2, R6, R9, R10, R17, R18 |
| Later admitted layers' mixed clean ignored | Sol R1 | **fixed**: every Part B item's clean mixed value is required and judged (R14); clean blocks too (R13) |
| `path.ok` was a producer conclusion | Sol R1, Kimi B1 | **fixed**: recomputed from the defines, names, sequence and CUDA (R8 to R10, R23, R24, S20) |
| Duplicate or unplanned defect records collapsed | Sol R1 | **fixed**: INVALID (R19, R20) |
| Update refusal not rank-uniform | Sol R2, Kimi P2 | **fixed** (section 2, item 2); tested through the real base guard |
| Mixed check repeated until a layer passes | Sol R3, Kimi P1 | **fixed** (item 1; M1 to M3) |
| Worst-case VM time not enforced by the fuse | Sol R4, Kimi 3.5 | **fixed** as described: separate quantities, envelope 19.58 to 26.0, contingency. **Not fixed: no bound exists for a cloud that ignores stops** (stated) |
| 2^-4 presented as derived; arithmetic; "4x"; "at least sqrt(H)"; 7.5e-3 is another statistic | Sol, Kimi P1 | **fixed** (item 3) |
| No universal mutant lower bound; CPU mutants share the reference | Sol | **fixed in wording**: mutants are measured negative controls on real weights; CPU numbers labelled as a stand-in |
| `AcceleratorError` wording too broad | Sol, Kimi 2.2 | **fixed** (item 4) |
| Inverse overclaim (bijection vs GPU interpretation) | Sol, Kimi 2.2 | **fixed** in wording; the shared-layout risk is in DESIGN section 5 |
| `.to()` / offload replaces buffers while `FastMoe.weights` keeps the old ones | Sol, Kimi 2.2 | **fixed**: refused at forward (5 lines, G4) |
| Parameter-only exporters, `state_dict`, `weight_checker`, offloader treat the banks differently | Sol, Kimi 2.2 | **documented as unsupported, not changed**: no export or offload contract is claimed |
| Summary ledger is logging, not a coverage certificate | Sol | **noted**, no change (it is logging only) |
| No GPU peak memory record | Sol, Kimi B3 | **fixed in the plan** (torch peaks, NVML, phase times). **Still unmeasured** until a run; the 60-layer startup also |
| Calibration order differs from production | Kimi B2 | **fixed** (box item 2) |
| Warm-up did not run admission or the hook, and was not scored | Sol R1, Kimi B3 | **fixed** (box item 3) |
| No path to final bytes; artifact not bound to patch / CUDA | Sol, Kimi B4 | **fixed** (finalizer; artifact carries both identities) |
| Pre-run patch rejects every layer; must not be presented as runnable | Sol | **stated** (PREREG section 5, PR description) |
| Numerics-only exemption not stated | Sol, Kimi 3.6 | **fixed** (PREREG section 6, launcher header). Needs Yannic's acceptance |
| Dominant-disagreement witness claimed but not implemented | Kimi 2.6 | **claim removed** |
| Offline code: 8 defects | Sol | **fixed, not run**, labelled scaffolding (section 4) |
| Offline coverage is placeholders only | Kimi | **unchanged in substance**: still no evidence (section 5) |
| `__init__.py:8` "no synthetic tests" | Kimi 2.4 | **fixed** (J4c) |
| Change bullets split the NathenFernandes sentence | Kimi 2.4 | **fixed** (J4b) |
| "cannot be done in this diff" too broad | Kimi 2.4 | **removed**; `python/sglang/test/` checked; companion PR kept (section 2) |
| J4 checks membership, not placement | Kimi 3.1 | **fixed** (J4b) |
| G2 was a string search | Sol | **replaced** by K1 to K3 through the real guard |
| Fixture limits: B1 / B2 compare to the packer and M0d, F stubs, D shares the reference | Sol, Kimi 3.1 | **stated**, not changed: they are unit tests, not GPU certification |
| Host growth; no size reduction; custom JIT; 609 inactive CUDA lines; `OKC_*` names; no upstream tests; `SMALL_T=(4,32)` is load-shaped | Sol, Kimi 2.4 | **not fixed**: each changes GPU code or build inputs, which the identity decision forbids in this round. Measured growth is in section 1 |
| Expected 8.6 GPU-min only CLAIMED | Kimi 3.5 | **restated** as CLAIMED, about 9 to 12; the deadlines, not the estimate, enforce spend |
| Agreement with stock, 220 tokens, TTFT, the PR-readability judgment | Sol, Kimi 2.5 | **UNKNOWN**, unchanged: needs serving runs |

## 7. Fixture and test counts (all MEASURED, on the sealed bytes, `tests/out/`)

| suite | result |
|---|---|
| `tests/fixtures_cpu.py` (full, on a fresh v2 tree) | **89/89 OK** (`fixtures_cpu.log`) |
| `tests/fixtures_scorer.py` | **53/53 OK** |
| `tests/test_finalizer.py` | **13/13 OK** |
| `tests/test_stop_plan.py` | **16/16 OK** |
| `tests/dryrun_probe_cpu.py` | **DRYRUN OK**: path problems none; 10/10 defects caught; mixed clean 9.5e-4 < 2^-4, mutants 0.375 / 0.726 / 1.443 |
| `tests/prove_device_code.py` | **IDENTICAL** (all six builds) |
| `box/operator/check_pins.template.sh`, filled into a scratch ops dir | ALL_PINS_VERIFIED; a tampered ops copy of `stop_plan.py` is refused ("ops copy differs from the sealed stop_plan.py") |

One docstring fix in `box/m0e_probe.py` (the warm stage now names all three opened gates) came after the first sealed
batch. The packet was resealed. The dry run, the seal checks and `check_pins` ran again on the final seals; the other
suites do not read that file.

## 8. Seals

| file | md5 |
|---|---|
| `PREREG_m0e.md` | 18c20788499d38620b383c73be8a4644 |
| `PINS_m0e.md5` (21 lines) | 596fb3efb60efb00c2abf73d7f95b5e4 |
| `MD5SUMS_m0e` (32 files: all here except REPORT.md and `tests/out/`) | a9cf4c0fdc7e7835b068e760c5a572e3 |

Made by `tools/seal_v2.py`, which also:
- filled the scorer's `EXPECTED_PATCH_MD5`;
- wrote `manifest/tree_m0e.md5` (14 files) from the fresh tree;
- asserted the nine reused pins and v1's PREREG / PINS / MD5SUMS.

The operator's `check_pins.sh` takes these three values. It now also compares the ops-dir copies of `session.py`,
`stop_plan.py`, `remote_preflight.sh` and `host_memory.sh` with the sealed ones.

## 9. Housekeeping

- v1: `MD5SUMS_m0e` and `PINS_m0e.md5` verify. The review reports' md5s are unchanged: Sol `83dcfb6a...`, Kimi
  `28a3d1a4...`, recorded at 23:16 UTC and rechecked at the end. Their mtimes are 22:03 and 22:36 UTC, before this
  round.
- One work dir from `mktemp`, `/tmp/m0e2_work.j6dOnn`, largest size 39 MB. It is deleted at the end; nothing else was
  created outside this directory.

## 10. Left unfixed, and decisions for Yannic

**Left unfixed:**
- No stop bound exists for a cloud that ignores stop requests; a manual console stop is the contingency.
- Peak GPU memory and the 60-layer startup stay unmeasured until a run.
- The offline checks have no evidence, and the offline script itself is unrun.
- Mergeability items that change GPU code or build inputs: inactive CUDA, `OKC_*` names, custom JIT, `SMALL_T`.
- Agreement with stock, TTFT and 220 tokens are UNKNOWN.

**Decisions for Yannic:**
- Accept the numerics-only exemption (PREREG section 6). Without it the packet must not run.
- Keep the warm-up's opened main and mixed gates, or revert to the small gate only.
- Add a manual CPU test under `python/sglang/test/manual/` (default: no).
- A later separate offline run of about 20 GPU-min, which needs more budget than the 45-min approval leaves after this
  smoke run's worst case.
- A start of this packet: reviews of these exact bytes first, then his GO and a fresh price.
