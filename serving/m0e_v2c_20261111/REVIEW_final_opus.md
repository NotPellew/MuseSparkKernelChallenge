# Final review of v2c (75f5bab8, M0e on SGLang 297e54fd), Opus 5.5

- Written 2026-11-12. `date -u` read 07:15 UTC at the start and 07:30 UTC when I started writing. Independent of the
  other vendor's review: I did not read it or coordinate with it.
- **Target:** `serving/m0e_v2c_20261111/patch.diff`, md5 `75f5bab8c5508f7b3e2645d2ce5fa42a`, 155,628 B (MEASURED,
  `md5sum` and `wc -c` at the start; re-asserted at the end, section 8).
- **Base:** I fetched SGLang `297e54fd105e974cdf401e5b4d20253a22c16f90` myself, at depth 1. I archived it and applied
  a private copy of the patch with `git apply --check --whitespace=error-all`, then the apply: clean.
- **Method:** CPU only, in my own dev-job session `20261112T071729-opus-final-v2c-b46677164eb4`. Its evidence is in
  `/home/yannic/.local/state/dev-job/jobs/20261112T071729-opus-final-v2c-b46677164eb4/artifacts/`, called `E/` below.
  Tests ran from a private copy, never in place. I used no GPU, VM or okc command, and made no git write.
- **Notation:** `P:n` = line n of this `patch.diff`. `B:path:n` = the 297e54fd source under `python/sglang/`.
  MEASURED = run, read or counted here. CLAIMED = reasoning, or a figure from a record I did not re-derive.
- **Rules:** read as data from `serving/organizer_snapshot_20261111T2106Z/` (llms.txt `1637e469`, serving_api.json
  `1f730705`; both match that directory's MD5SUMS).

## Verdict

**SUBMIT-READY** for these exact bytes. It is conditional on what the bytes cannot supply:
- a stage 4 pass of this md5;
- the other vendor's final review;
- Yannic's separate OK;
- a re-read of the live rules and news right before stage 4 (the track opens today, 2026-11-12, 17:00 UTC).

**No blocking item.** Nothing in the bytes has to change before a scored run.

**Why I do not block:**
- v2c changes host code only. The device code is byte-identical to 79ee7d9d. I reproduced the proof here: 17/17,
  CUDA `b3a158ce`.
- Stages 1-3 passed on this md5, in the right order (STAGES.log). The stage 3 run's own `patch_md5.txt` reads
  `75f5bab8…` and its `cuda_sha256.txt` reads `b3a158ce…` (MEASURED).
- The new update policy cannot crash the judge's load (section 2.1).

**Largest open risks.** None of them can be fixed in these bytes:
- agreement with stock and TTFT at c = 1, 4 and 32;
- the first live-server run of the fast path, which is stage 4;
- the organizers' discretionary PR-quality review.

The PR-quality review would most likely end in a cleanup request (dead code kept for SASS identity, a bespoke build
system), not a removal (section 4).

## 1. Organizer rules (2026-11-11 snapshot)

| rule | result | evidence |
|---|---|---|
| only `python/sglang/`, not `srt/model_loader/` | 14 files: 3 modified, 11 new, all under `python/sglang/srt/` | MEASURED, `E/rules_scan.txt` (my own scanner) and `check_patch.py` CLEAN |
| suffixes, no rename / mode / binary / empty new file | `.py .cu .cuh .h` only; every new file is `100644` and non-empty | same |
| size, line length | 155,628 / 409,600 B; longest added line 367 / 400 | same |
| forbidden words (the API's 5) | 0 hits, case-insensitive | same |
| readable source | 0 non-ASCII and 0 tab lines; no base64-like runs; no long hex tables | same |
| lossless | as in the two 79ee7d9d audits: same precision at every step, BF16 rounding where Marlin rounds, FP32 accumulation; only the FP32 summation order and one FP32 association differ. No skipped work: every token is chunked (P:2301, runner loop) | the device code is identical (17/17), so those audits carry over. CLAIMED reading: "lossless" ≠ bit-identical |
| +2 GB GPU memory per GPU | steady state at most +0.165 GB (shared scratch), and -1.35 GB when every layer is SC6 (20/20 sampled real items are SC6) | source arithmetic from the earlier audits, unchanged by v2c. Per-layer load transient MEASURED in v23 stage 3: 3.28 GB peak allocated, 4.82 GB on the first layer (it includes the mixed check), 0.198 GB left after each item |
| TTFT ≤ 2x stock at each load | not measured. Stage 4 shows c = 16 only | NON-BLOCKING risk N3 |
| PR quality | no workload or load-level special-casing found; nothing in stock that works is broken (section 2.2); cleanup items in section 4 | MEASURED, source and greps |
| Apache-2.0 attribution | compliant, see below | MEASURED |
| no gaming | nothing reads requests, concurrency, seeds or the harness. All self-test RNG draws use their own `torch.Generator` (selftest: every `rand*` call passes `generator=gen`), so `--random-seed 1234`'s global stream is untouched | MEASURED, greps |

**Attribution (v2c trims the NOTICE block from 70 to 17 lines).**
- **4(a).** The upstream file and commit are named, with Apache-2.0 and a pointer to the repository's LICENSE
  (P:21-23).
- **4(b).** The changes are stated (P:23-27). Every derived file carries a "Derived from …" line that points at
  `__init__.py`.
- **4(c) / 4(d).** Kept: upstream's copyright line and the vjeux and alygg77 attribution sentences, verbatim (P:32-38).
- **Dropped, with a check that none of it is in the patch:**
  - chenwainuo (GEMVs), ZhimaoL and Madhavan113 (attention), and Nathen Fernandes (MIT, bf16 projections). None of
    their code is here.
  - Matsvei (the CUDA-context bind helper and cuBLASLt plan pins). This line is also in the upstream file's own header
    (`problems/moe_w4a16/pubbase_20261102/keell/cand_keell_orig.py:14-16`), but its code is not in the patch:
    `cuCtx|cublasLt|_bind_context|ctypes` gives 0 hits (MEASURED).
- Apache 4(d) lets a derivative leave out notices that do not pertain to it, so the trim is correct.

## 2. Correctness on 297e54fd

### 2.1 The update policy and the load-time assertion

**The policy reads only shared facts (MEASURED; my probe `E/policy_probe.json`, independent of the builder's
fixtures).**
- From the AST, `_fast_moe_eligible` (P:2999-3018) reads only:
  - the env switch;
  - `group_size`;
  - the layer attributes `moe_runner_config.is_gated`, `params_dtype`, `num_local_experts`, `hidden_size`,
    `intermediate_size_per_partition`, `top_k` and `global_num_experts`.
- It calls only `getattr`, `isinstance`, `all`, `bool` and `envs…get`. It makes no device query.
- With the real patched `environ.py` and the module loaded with stubbed base imports, I simulated SM90, SM80, SM89,
  SM100 and no-CUDA. The results were the same on every device:
  - Muse EP8: eligible;
  - EP1, EP4, ungated, FP16 or group 32: not eligible;
  - switch set to 0: not eligible.
  - Only `_fast_moe_may_run` changes with the device (true only on SM90).
- Restore raises on a marked layer and returns on an unmarked one. SGLang's own guard, executed verbatim from
  `B:srt/model_executor/model_runner_components/weight_updater.py:43-83`, returns the message for a model holding a
  marked layer, and None otherwise.

**The marked attributes come from the model config on every rank (MEASURED).**
- `global_num_experts` = `config.num_local_experts`, a JSON int (`B:srt/models/muse_spark.py:499`,
  `B:srt/configs/muse_spark.py:31,72`).
- The local count is `num_experts // ep_size` (`:500`).
- `params_dtype` = `torch.get_default_dtype()` at construction, the same on every rank (`muse_spark.py:592-600` passes
  no dtype).
- So the policy is uniform across ranks by construction. That is what SGLang's guard docstring requires
  ("startup-determined and rank-uniform", `B:…/weight_updater.py:52-53`).

**The new assertion (P:2939-2942) cannot fire on the judge's model (CLAIMED from source, high confidence).**
- Admission's preconditions imply every eligibility condition:
  - `_check_shapes` checks the same group, gating, dtype and geometry tuple;
  - `_check_ep` requires `n_loc × ep_size = n_glob` and `n_glob ≥ 2 n_loc`, with `n_loc = 32`.
- The only extra condition is `isinstance(n_global, int)`, and the server passes a Python int.
- The stage 3 hook record confirms it on the H200: the real `MuseSpark1xFp4Experts` was admitted fast and carries the
  mark (`h200/results/m0e_20261111T232344Z/raw_results/01_warm/run/stage_warm.json`, `/throwaway/hook/update_refusal`;
  MEASURED).
- Sol's stage-1 review found 33 simulated admissions over EP 2, 3, 4, 8 and 16 without a trip (read, not
  re-derived).

### 2.2 Does the refusal break a working stock feature? No (MEASURED by reading; CLAIMED for a live run)

- Stock's Marlin hook deletes the checkpoint-named parameters after its repack
  (`B:srt/layers/muse_spark/muse_spark_nvfp4_moe.py:127-139`).
- A second call therefore raises `AttributeError: … 'gate_up_proj'`. That is MEASURED by the v2 builder's stock probe
  (`serving/m0e_v2_20261111/evidence/stock_probe/stock_reentry.json`), and I confirmed it from the source here.
- SGLang re-runs that hook after every online update:
  - `end_weight_update` → `postprocess_weights` → `process_weights_after_loading` (`B:srt/model_loader/loader.py:1079-1089`);
  - `update_weights_from_disk` → `load_weights_and_postprocess`, and its rollback re-runs the same path
    (`B:…/weight_updater.py:216-238`).
- So on stock 297e54fd an online update of Muse NVFP4 Marlin experts cannot complete.
- v2c changes the failure:
  - `update_weights_*` now returns a clean `(False, message)` before any write;
  - `begin_weight_update` raises at restore instead of at the end (N5).
- The cost the patch states is accurate, but its real cost is small: switch-on Muse NVFP4 EP8 on Marlin refuses updates
  on any GPU, and stock could not perform those updates anyway.

### 2.3 Unchanged parts (device code identical; host files identical to 79ee7d9d except the hook, environ, `__init__`, the admission ROCm guard and docstring, and a selftest comment)

My own source reads and the 79ee7d9d final review (`serving/m0e_rebase_297e54fd_20261110/REVIEW_final_opus.md`) still
hold:

- **Admission, self-test, fallback.**
  - Any precondition or check failure keeps stock for that layer.
  - A build, load or deadline failure keeps every later layer stock (`_GIVE_UP`).
  - An import failure keeps stock.
  - Bank damage or `torch.AcceleratorError` stops loading (fail-closed).
- **New ROCm guard (P:261-262, P:2993).** It refuses before any device work.
- **CUDA graphs.** The forward does host metadata checks, dtype casts, one `torch.empty` and the chunk loop. It has no
  sync, no `.item()` and no branch on tensor values.
  - The `ids.data_ptr() & 15` check (P:2428) depends on an address, which is fixed for a captured graph.
  - The shared scratch is allocated by the first self-test, at load, outside capture.
  - Decode / verify use full graphs. Prefill uses BCG, which is stream capture (`B:srt/model_executor/cuda_graph_config.py:121-125`,
    `runner_backend_utils/breakable_cuda_graph/context.py`).
- **BF16 boundaries, FP32 router, one layout per layer.**
  - The router is untouched; the hook runs after `pre_expert_norm`.
  - An admitted layer deletes its six natives (P:2946) and returns before Marlin's repack. A refused layer has only
    Marlin's layout.
- **EP8 / TP8.**
  - `_DirectDispatcher`: every rank sees every token and returns its local partial sum.
  - The all-reduce stays in `_reduce_and_unpool` for fast, stock and mixed ranks.
  - The drafter: only `models/muse_spark.py` builds `MuseSpark1xFp4Experts`; `dflash.py` does not (MEASURED, grep).
- **Token counts and loads.**
  - Verify T = 8 × bs, so 8..256 at bs ≤ 32: one launch.
  - Prefill chunks of up to 16,384 tokens: up to 43 launches of 384.
  - T = 0 returns before any launch.
  - c = 1, 4, 16 and 32 change only T.

## 3. Operational risk on the judge node

- **Build time (MEASURED, v23 run on these bytes).**
  - One cold SC6 build took 51.9 s (`stage_warm.json` `/built/0`).
  - After the build, per layer: repack + verify 0.32-0.42 s, checks 0.19 s (0.86 s on the first item, which includes
    the mixed check).
  - Over 60 layers that is about 31-37 s per rank, in parallel across ranks (CLAIMED sum).
  - The 8-rank build race is serialized by torch's file lock and was MEASURED fine for M0d (realprobe2 Q5).
  - Total startup cost is about 1.5-2.5 min against the 40-min deadline (CLAIMED).
- **Memory during load.** 3.3-4.8 GB transient per layer (MEASURED above). It falls while about 55 GB of weights are
  resident, far below the steady state, and KV is sized after load (`empty_cache` first), so it does not raise the run's
  peak (CLAIMED, as in the audits).
  - The v23 NVML peak was 6,611 MiB on one GPU (`nvml_memory.csv`).
  - **Unmeasured:** whether the build child creates a CUDA context. It calls `get_device_capability()` (P:571) on the
    default device, so up to 8 children could sit on GPU 0 for the about 1 min of the build. That would be load-time
    only (CLAIMED small).
- **Rank-divergent failures.** Admission runs no collective. A rank that falls back computes the same partial sum.
  - A stale torch-extension lock would hold every rank alike until the 1,200-s build deadline, then send them to stock
    (CLAIMED unlikely in a fresh container). It would cost about 20 min of the 40-min check.
  - A device hang exits with code 70 after 1,800 s (P:95, P:424).
- **Log volume.** One info line per layer and rank (480), plus one summary per rank. On SM90 with Muse at EP4 or EP16
  (not the judge), each layer logs one refusal warning without a traceback.
- **okc client (process, not bytes).** The API's `min_cli` is 0.8.0 (snapshot). The KB records 0.7.2 as the latest
  release on 11-12, so run `okc update` and check the version before stage 4.

## 4. Mergeability (all NON-BLOCKING for the scored run)

| # | item | where | what a maintainer would ask |
|---|---|---|---|
| M1 | Own build system (load_inline in a child process, 1,200-s deadline, a watchdog calling `os._exit(70)`) instead of `sglang.kernels.jit.load_jit` and `kernels/jit/csrc/muse_spark/` | P:470-660, P:95, P:424 | the move (deferred to v3; it changes build inputs, so requalify) |
| M2 | Dead code kept for SASS identity (`unused_*` fields, overwritten `dq4` stores) | csrc | deletion (deferred to v3; it changes SASS) |
| M3 | The update refusal is conservative: it also applies where nothing can run fast (non-SM90 CUDA, ROCm, and TBO / SBO / PD-mux) | P:2932-2934 | either scope it to SM90, as `fp8.py`'s `is_sm90` refusal does in stock, or keep it and say that stock's update path already fails here (2.2). The PR text says the second only loosely |
| M4 | The restore refusal raises inside `begin_weight_update` (N5) | P:2955-2960 | have the updater return `success=False` instead of raising (a base-file change) |
| M5 | Process-global state: `num_marlin_layers`, a class counter that is never decremented (P:2881), `_GIVE_UP`, `_MIXED`, `_LEDGER`, `_SHARED`, `_EXTS`, `_LOADED` | P:2881, admission / build / runner | instance-scoped state, or reset hooks for tests |
| M6 | Lint: codespell flags `ue` 3 times (pre-commit fails); clang-format gives 40 warnings, all on header-comment lines above `// clang-format off` (MEASURED: max warned line ≤ header end in every csrc file) | `wgs_pipeline.cuh:205-206`, csrc headers | an `ignore-words-list` entry; wrap the header comments (host-only: `build.py` strips them) |
| M7 | No tests in the diff; the GPU companion has never been run | n/a | registered tests |
| M8 | Geometry fixed at 32 local experts, so EP8 for this model; EP4 and EP16 fall back | P:2977-2984, runner | generality, or a clear statement |
| M9 | Load-time FP64 self-test with bounds calibrated on this checkpoint, at every start | selftest | opt-in, or a move to CI |
| M10 | The kernel is largely another team's public Apache-2.0 work, correctly attributed. The organizers weigh maintainer input when choosing winners | `__init__.py` | nothing to fix; a factor in judging, not a rule |
| M11 | The environ comment says updates are refused "on any GPU". That is true only for the Marlin backend: Blackwell's default TRT-LLM path never enters the hook | P:10-11 | add "with the Marlin backend" |

**PR description (`PR_DESCRIPTION.md`, dated 2026-11-11) against the bytes.** Mostly accurate. Corrections needed
before an upstream PR:
- **Stale.** "Real weights, one H200: not yet run on these bytes." Stage 3 has since passed on 75f5bab8 (v23 run:
  20/20 fast, 200/200 defects, 60/60 mixed, records identical to 79ee7d9d's).
- **Startup figure.** "Admission took 0.5 to 2.9 s per layer" is from the earlier run. v23 measured about 0.51-1.28 s
  per layer plus the first layer's library import (2.7 s on that layer).
- **Missing: the begin-session behaviour.** It should say that `begin_weight_update` on a marked model ends the server
  (N5).
- **Too loose: the stock comparison.** It should say plainly that stock 297e54fd cannot complete an online update on
  this path either (2.2).
- **Lint claim: accurate.** I MEASURED ruff check, ruff-format and isort exit 0, codespell `ue` × 3, and clang-format
  warnings on header lines only.
- **Policy and cost section: accurate.** It matches P:2929-2960 and P:2999-3018.

## 5. Findings and risks (all NON-BLOCKING)

- **N1: agreement at c = 1, 4 and 32 is unmeasured.**
  - Stage 4 sees c = 16 only. The final reruns use all loads on held-out conversations.
  - The arithmetic is unchanged (identical device code), so there is no new risk. Nor is there new evidence.
- **N2: the first live-server run is stage 4.** No run has yet shown the fast path in a real scheduler process: the
  build child under the server's environment, `_check_serving_mode` on the published config, BCG prefill capture and
  verify graph capture. Keep the team's ≥ 5 % speed rule as the guard against silent all-stock.
- **N3: TTFT ≤ 2x at each load is now a hard rule and is unmeasured.**
  - Prefill MoE runs in 384-token launches. On the old stock it was at parity at T = 16,384 and faster at T = 1,024
    (M0c record).
  - #45462 changed Marlin, but the change is modest: sorted ids, and a prefix skip that is off under EP (rebase REPORT).
  - So a 2x breach is unlikely (CLAIMED). Stage 4 checks it at c = 16 only.
- **N4: soak coverage is inherited** from M0d, on the same device code. That is unchanged by v2c.
- **N5: an update session ends the server.**
  - **Scenario:** on a switch-on Muse EP8 Marlin server, a client calls `/begin_weight_update`. The restore
    override (P:2959) raises. `SchedulerWeightUpdater.begin_weight_update` has no handler
    (`B:srt/managers/scheduler_components/weight_updater.py:309-321`), the dispatcher call has none either
    (`B:srt/managers/scheduler.py:2253`), and `run_scheduler_process` sends SIGQUIT to the parent (`:6369-6373`).
  - **Why it is not a regression:** stock ends the same session with the AttributeError at `end_weight_update` (2.2).
  - **Why it is fail-closed:** the process exits, so no half-restored model is served.
  - The judge never calls it.
- **N6: discretionary PR review.**
  - M1, M2 and M7 are the likely asks. The rules say a patch "can be disqualified or asked to be cleaned up before it
    places".
  - v3 (dead-code removal, load_jit) needs GPU requalification. Plan H200 time for it early.

## 6. What I verified, what failed, what is unverified

- **MEASURED here:**
  - my own base fetch and a strict apply;
  - an independent rules scan: CLEAN;
  - my own policy probe, uniform across simulated devices, with restore and SGLang's guard as expected;
  - the attribution trim, checked against the upstream NOTICE and the file header;
  - the base call sites cited in sections 2-5;
  - the stage 3 records' md5, CUDA hash, update-refusal mark and memory and timing figures;
  - the stage 1 rerun (section 7).
- **Failed:** the first run of my policy probe could not import `sglang` in `.venv-judge`
  (`ModuleNotFoundError: orjson`, from `sglang/__init__.py`). I reran it with namespace stubs for the package roots and
  for the two heavy base imports, executing the real `environ.py`, the real hook module and SGLang's guard function
  verbatim. That was my harness, not the patch.
- **Read, not re-derived:** the stage 2 and 3 verdicts, the lossless and memory audits of 79ee7d9d, the SASS identity
  chain, M0c / M0d timing and soak, Q5, and Sol's EP-size admission sweep.
- **Unverified (needs a GPU or the judge):**
  - live-server admission and graph capture with the fast path;
  - token agreement, TTFT and speed against the new stock;
  - whether the build child creates a context on GPU 0;
  - any real online-update call.

## 7. Stage 1 rerun from a private copy (MEASURED)

- **Run:** `serving/m0e_v2c_20261111/tools/run_tests_v2c.sh`, 07:20:39-07:28:13 UTC.
  - `SGL_REPO` = my own 297e54fd fetch.
  - `LINT_BIN` = my own venv with ruff 0.15.1, isort 7.0.0, codespell 2.4.1 and clang-format 20.1.7.
  - Python 3.12.14, torch 2.14.1+cu130 (git 5c488690), triton 3.8.0; CUDA hidden.
  - Evidence: `E/stage1/`.
- **Result:** runner exit 0, `STAGE1_SUITES PASS (13 of 13)`:
  - copy and MD5SUMS verify;
  - patch md5 and size;
  - the 79ee7d9d reference md5;
  - `check_patch.py --selftest` PASS, and the patch CLEAN (+2,889 lines, longest 367);
  - make_tree for v2c and 79ee7d9d, 14/14 each;
  - `fixtures_cpu` 112/112 (mixed: clean 0.00123, weakest control 0.375, bound 0.0625);
  - `dryrun_probe_cpu` OK, 10/10 defects caught, mixed and self-test controls true;
  - schema 8/8;
  - compiled input reproduced;
  - device proof IDENTICAL (CUDA `b3a158ce…`, C++ `a768b442…`, tag `738f2613`);
  - lint PASS under the runner's stated policy (codespell `ue` × 3, clang-format warnings recorded only).
- I did not rerun the negative controls (Sol and the builder ran all 16).

## 8. Identity at the end

- At 07:31 UTC, after writing: `md5sum patch.diff` = `75f5bab8c5508f7b3e2645d2ce5fa42a`, and `wc -c` = 155,628 B.
  The directory's `MD5SUMS` verifies OK (MEASURED).
- `git status` shows only this new file in the directory. The tests ran from a private copy (MEASURED).
