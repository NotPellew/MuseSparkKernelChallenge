# Pre-submit review of the M0e final serving patch (Opus 5.5)

- Written 2026-11-08, `date -u` 22:35 UTC. Independent review; the parallel Sol review was not read.
- Target: `serving/m0e_final_20261108/patch.diff`, md5 `b40bb0c604e9512c285965d8f0f7b1e2`, 245,167 B (MEASURED: `md5sum`, `wc -c`).
- Method: read the whole patch, the a55ab7d5 base it touches (stock Marlin path, finalize kernel, model wiring,
  runtime context, loader), the organizer snapshot, and the stage 2b / 3 raw results. CPU-only checks ran in dev-job
  session `20261108T222615-opus-final-review-5205bff477e4`; scripts and outputs are in its artifacts directory.
- `P:n` = line n of `patch.diff`. MEASURED = I ran or counted it here; CLAIMED = reasoning, or a figure taken from an
  earlier report that I did not re-run.

## VERDICT: SUBMIT-READY: no blocking issue

What this verdict covers: the rules, legality, correctness and safety of these exact bytes, and whether they can go to
stage 4. It does not replace stage 4 or Yannic's OK, which `serving/tools/STAGES.md` still requires. Three things
only stage 4 and the scored run can settle:
- token agreement with stock (N1);
- the false-fallback rate on all 480 (layer, rank) items (N2);
- behaviour under real 8-GPU load (N4).

Mergeability is not blocking for a scored run. I list it as later cleanup, with one strong recommendation: do the
reshape (M1 to M6) before the organizers' final review. The rules say a sprawling patch "can be disqualified or asked to
be cleaned up before it places", and as it stands about half of the CUDA in this patch never runs (M1).

## Blocking issues

None found.

## 1. Rules and legality

Mechanical rules, checked independently with my own script against `serving_api.json`, not `check_patch.py` (MEASURED):

| rule | result |
|---|---|
| size | 245,167 / 409,600 B (59.9 %) |
| files and paths | 14 files, all under `python/sglang/`, none under `srt/model_loader/` |
| suffixes | only `.py`, `.cu`, `.cuh`, `.h` |
| renames, mode changes, binary hunks | none |
| non-ASCII and CR bytes | none |
| lines | +4,772 / -0; longest added line 367 characters (P:2190), limit 400 |
| forbidden words | 0 hits for all 8, even case-insensitive |
| applies to a55ab7d5 | `git apply --whitespace=error-all --check` passes on a scratch tree built from `git show a55ab7d5:` |
| difference from the tested patch | vs 6afbe2f6, exactly P:4376 (git index header) and P:4408 (the bounds); `FINAL_SEAL.md5` verifies |

**Precision (MEASURED by reading the code against stock).** Every rounding point matches stock's NVFP4 Marlin path,
and nothing is computed below stock's precision.

| step | stock (Marlin path) | fast path (WGS kernel) |
|---|---|---|
| x into GEMM1 | BF16 | BF16, straight into wgmma |
| GEMM1 accumulation | FP32 | FP32; the stream-K partials are also FP32 |
| GEMM1 output | Marlin's `write()` rounds at its 2^-119 accumulator scale (`nvfp4_marlin_process_global_scale`), then multiplies by the BF16 global scale, giving BF16 | the same: `okc_stock_first`, then the BF16 global scale, then BF16 (P:2110-2119, P:2392-2394) |
| SiLU x up | BF16 | BF16 (`__expf`, `__fdividef`: fast math, allowed) |
| GEMM2 output | BF16, same rounding as GEMM1 | the same (P:2421-2423) |
| weight-first norm multiply | FP32 (triton or torch finalize) | FP32 (`OKC_YBF 0`, P:2379), stored FP32 in `ybuf` |
| RMS, `rsqrt`, top-k weighted sum | FP32, then BF16 | FP32, then BF16 (P:1027-1113) |

Further points:
- Stock Marlin takes w13's global scale from the gate column of `[E, 2]` as BF16; the fast path does the same
  (P:301-304).
- The router and the routing op are untouched, so router logits and top-k weights stay FP32. The weights reach the
  kernel as FP32 (P:4353).
- "Parameter names and shapes SGLang registers":
  - On success the hook deletes the six checkpoint-layout parameters (P:4864-4865). Stock Marlin deletes the same six
    names after its own repack (base `muse_spark_nvfp4_moe.py`, `_process_weights_for_marlin`).
  - The banks are lossless (`verify_banks` inverse) and are registered as non-persistent buffers. This is the rules'
    "repack weights after loading".
  - Input scales stay registered, as in stock.
- Workload or harness gaming: none found.
  - MEASURED scan: no 220, no judge seed, no request or load detection. The only `1234` is `1234.5f` under the dev-only
    `OKC_WGSX & 8` (P:2696, compiled out).
  - `SMALL_T = (4, 32)` (P:4236) is a generic token-width dispatch. However, it maps the scored widths 8 and 32 (c = 1, 4)
    to one build and 128 and 256 (c = 16, 32) to the other, and its own comment says no serving measurement backs it.
    This is the line a reviewer is most likely to read as load-level tuning (M6).
- Team portability rules: no norm work before the TP all-reduce beyond what stock does locally (the per-expert
  post-norm is per rank in stock too), and one MoE layout per layer (the bank replaces Marlin's).

## 2. Correctness and safety in serving

**Fallback granularity (MEASURED by reading P:107-274 and P:4855-4918).** The fallback is per layer and fails closed:

| event | outcome |
|---|---|
| precondition refused, lossy repack, failed block / norm / empty-route check, OOM, or any other error | stock Marlin for that layer |
| build or load failure, or the per-layer deadline | stock Marlin for that layer and every later layer of the process |
| mixed-route check fails | stock for the first passing layer of that build pair, and for every later layer of the pair. That check runs exactly once, before any layer of the pair has been admitted |
| bank or checkpoint bytes changed while the kernel ran, or `torch.AcceleratorError` | `FastMoeIntegrityError`: loading stops |
| hang during startup | the watchdog exits with code 70 |
| import failure | stock (P:4907-4911) |

Real-server evidence that the reject path works: stage 2b ran the patched SGLang in the judge image. It logged
`experts@0: stock Marlin (AdmissionRejected: ...)` and the summary `reasons: precondition: 2` (MEASURED,
`02b_tiny/patched*`). So `torch.AcceleratorError` exists in that torch: the `except` chain evaluated it without
error. That run exercised `check_layer` up to `_check_ep` with the real runtime context. In stage 3,
`_check_serving_mode` ran against a published real `ServerArgs` (the `scheduler` role reads every namespace).

**TP8 / EP8 (MEASURED by reading; CLAIMED for live behaviour).**
- The kernel masks routes to `[offset, offset + 32)`, and `_check_ep` proves that block equals the EP rank's own
  experts and the expert map (P:374-398).
- An expert id of -1 or out of range counts as non-local (P:3211-3216).
- Ranks may admit different layers. That is safe because each rank's output is a BF16 partial sum before the
  all-reduce, the same contract as stock.
- `route()` gives one warp lane per local expert (P:3240). A layer can therefore have at most 32 local experts: EP8 or
  more for this model. Other layouts are refused by `_check_shapes`.

**CUDA graphs and capture (MEASURED by reading; soak CLAIMED).**
- At replay there is no host sync or branch on data. The only host checks are on metadata and pointer alignment
  (P:4317-4352), and the chunk loop depends only on the shape.
- Function attributes and occupancy are set on the first, eager call at load (P:1290-1302).
- The cooperative launch uses `cudaLaunchKernelEx` on the current stream and checks its return code.
- Scratch state is generation-parity based and lives in device memory, so the order of graph replays does not matter.
- This CUDA is byte-identical to M0d's (`checks/prove_device_code.log`). M0d was soaked with 28,000 queued + 672 synced
  + 2,000 mixed + 308 prefill replays, 0 differences (CLAIMED from `dev/kb/serving.md:213`; synthetic weights, one GPU).
  That meets the team's soak-before-submit rule for async / mbarrier / split-K code.

**Widths.**
- Decode with DFlash: bs x 8 = 8..256 tokens, one launch per layer.
- Chunked prefill up to 16,384 tokens: chunks of 384 (`CHUNK_TOKENS`), the tail uses the small build when it has 4..32
  tokens. M = 0 returns early.
- Breakable prefill CUDA graphs are the CUDA default at this base (`arg_groups/cuda_graph_hook.py`); the runner is safe
  to capture.
- The model's side stream only runs the router and joins before the experts run (base `muse_spark.py:834-876`). So no
  other kernel shares the GPU with the cooperative kernel inside a layer, and two-batch overlap, single-batch overlap
  and PD-mux are refused (P:427-446).
- The DFlash drafter (`models/dflash.py`) does not use `MuseSpark1xFp4Experts` (MEASURED by grep; CLAIMED that the
  released DFlash2 checkpoint loads through that class).

**Memory (MEASURED from source arithmetic, unless marked).**
- The shared scratch is 164.7 MB per GPU: 32.8 KB + 71.3 MB + 93.3 MB.
- SC6 banks are about 25 MB per layer smaller than the native or Marlin bytes (880.8 MB against 906.0 MB). The per-layer
  Marlin workspace is gone.
- Net: about 1.3 GB per GPU more room for the KV cache (CLAIMED from that arithmetic).
- Peak during admission: 5.73 GB allocated / 6.21 GB reserved on the first layer, 3.3 / 4.5 GB on later layers
  (MEASURED, `01_warm/run/stage_warm.json`, `20_part_b/run/items/*.json`).

**Startup (MEASURED on one H200 in the judge image unless marked).**
- Cold JIT: main 67.7 s, then small 64.2 s (`stage_warm.json` `built`).
- Admission: 0.54 s per layer once warm; the first layer takes 4-7 s, including the mixed check.
- With 8 ranks sharing torch's build lock, about 3 minutes are added to server start (CLAIMED).
- This is not TTFT, but `okc serve check` has a 35-minute deadline (`serving_api.json`, `check.deadline_min`), so
  startup eats into that slack.

**Can the self-test admit a wrong kernel silently?** Yes, by design, within the blind spots it documents (P:4383-4386):
- errors confined to one row;
- errors that are balanced in both directions;
- widths it does not run: its arithmetic checks run only 16, 32, 256 and 384 tokens per launch;
- mistakes shared by the kernel and the reference.

It is a screen, not a proof. The stronger evidence is that the CUDA is identical to M0d's, plus M0d's numerics and
soak.

**Are the final bounds used exactly as designed? Yes (MEASURED).**
- The tuple is (bias, excess) and is compared as `|bias| < b` and `excess < e` for every expert block (P:4536-4548).
- Both values equal the Part A artifact bit for bit, and each is the geometric midpoint of N and D
  (sqrt(0.008804 x 0.4661) = 0.06405; sqrt(1.928e-4 x 0.03754) = 2.690e-3).
- See N2 for how thin the clean margin is on held-out items.

## 3. Agreement and TTFT risk

**Agreement.**
- The fast path is not bit-identical to stock: a different FP32 summation order, rounded to BF16, in every GEMM. It
  can therefore flip greedy tokens at near-ties (N1).
- No model-level evidence exists yet.
- Operator level (CLAIMED from `dev/kb/serving.md:260`): on real weights, stock against itself was exact in all 1,196
  cases, while M0d against stock had a bit-identical share of min 0.892, median 0.990.

**TTFT.**
- The startup cost does not count toward TTFT.
- No JIT runs at request time.
- MoE op time against stock at large widths (MEASURED for M0d, `release_m0d_20261104/MANIFEST.md:35`): T1024 0.715,
  T16384 1.0007. Prefill is therefore no slower, and the 2x TTFT limit is not at risk from this patch (CLAIMED).

## 4. Mergeability as a PR: what a maintainer would demand

**Measured composition.**
- The CUDA has 2,338 code lines in total. 621 of them are compiled out in both shipped builds (MEASURED: `cpp` with the
  exact define sets, `active_lines.txt`).
- Of the 1,715 that survive the preprocessor, about 591 sit in functions that nothing reachable references (MEASURED,
  approximate name-based call graph from `moe_fused` and the host entry points, `reachable_main.txt`). Examples:
  `skinny_ring` (200), `fat_stream` (173), `fat_compute_wg`, `run_phase`, `skinny_split`, `epi_A`, `epi_B`.
- So about 1,212 of the 2,338 CUDA code lines (about 52 %) never run.
- The main and small builds differ in 6 lines.

| # | Change a maintainer would demand | Evidence | Status |
|---|---|---|---|
| M1 | Remove the dead code: about 52 % of the CUDA, i.e. the `OKC_WS` / `TINY` / `FAST1` / `SPLIT` / fat / skinny-ring paths, the debug timers, and the stale roadmap comment that claims "dead branches pruned" (P:2878-2889) | counts above | LATER, but do it before the final review. Use a cuobjdump SASS-identity proof (main and small) so the GPU evidence carries over; under STAGES.md a byte change still restarts at stage 1 unless Yannic decides otherwise |
| M2 | Make each csrc file a standalone translation unit or header. Today `ss_cur()` begins in `wgs_pipelines.cuh` (P:2857) and its closing `}` is line 1 of `wgs_kernel.cuh` (P:761) | P:761, P:2857-2864 | LATER |
| M3 | Rename the challenge-branded identifiers (`OKC_*` on 298 added lines, `okc_run` / `okc_set_pdl` / `okc_attrs`, `namespace okc`, the extension prefix `sgl_msfm_m0d` at P:547). Strip process jargon from comments: "the box", "Part A artifact", "finalizer", "gate batch 2026-11-04", "NotPellew Arm A (make_wgs_armA.py)", "M0b/M0c/M0d" (P:2105, 2110, 2123, 4402-4414) | rules script pattern counts | LATER |
| M4 | Build through SGLang's own JIT (`python/sglang/kernels/jit/`, sources under its `csrc/`) instead of a private `load_inline` child process with `killpg`, and drop the `os._exit` watchdog (P:457-468) | base tree listing | LATER (it changes the build path, so it needs requalification) |
| M5 | Tests in a companion PR under `test/registered/`: a CPU round trip of the packing, GPU kernel against the reference at widths 1..512, graph replay | the pre-commit hook `check-no-registered-tests-in-package` forbids them in the package (MEASURED, base `.pre-commit-config.yaml:121`) | LATER: the diff cannot carry them; the PR description should link the companion |
| M6 | Back `SMALL_T` with a width sweep (1..64 tokens, CUDA-graph replays) or drop the second build. Dropping it also removes `SMALL_BLOCK_BOUNDS`, one JIT (64 s) and one calibration | P:4233-4236 | LATER, but the first one to fix: the most likely to be read as load-level tuning |
| M7 | Production FP64 oracle and planted-defect-calibrated bounds. A maintainer will ask for an opt-in, or for the checks to move into tests | P:4380-4780 | LATER |
| M8 | Default-on refuses online weight updates for every Muse NVFP4 Marlin layer on SM90, even when every layer falls back (P:4856-4858, 4874-4877) | read | LATER (upstream: decide admission rank-uniformly, or default to off) |
| M9 | Module-level mutable state (`_GIVE_UP`, `_MIXED`, `_LEDGER`, `_SHARED`, `_EXTS`, `_LOADED`); a class counter added to the model class only to time a log line (P:4789-4807) | read | LATER |
| M10 | Comment accuracy: `_WGS_XROWS` is called a "mirror" of the CUDA value, but Python allocates 4,160 rows against CUDA's 3,776 (`EMAX // 32` against `EMAX / FT_T`; harmless, about 6.3 MB extra, P:4243). `_check_blocks` says the main build is "one launch" where it is 384 + 384 + 256 (P:4522). The scratch[0] docstring omits the 4,096-int flag region (P:4252). `#define OKC_YBF 0` sits between `template <bool PB>` and its function (P:2378-2380) | read | LATER |
| M11 | An 80-line retained NOTICE in `__init__.py`, naming files that are not in the patch (`kernels/muse_bf16_proj.py`). Keep the NOTICE (Apache-2.0) but move it to a third-party-notice file | P:21-88 | LATER |
| M12 | 195 CUDA lines over 120 characters (19 over 200) under `clang-format off`. I did not run pre-commit (no ruff, isort or codespell here, and no network) | MEASURED counts | LATER |

**What is now good** (unlike M0d's reviews):
- Split by responsibility: `admission`, `build`, `packing`, `runner`, `selftest`, and real `.cu` / `.cuh` files.
- The registration and update lifecycle (non-persistent buffers, `_derived_weight_cache_error`,
  `restore_weights_before_loading`) uses SGLang's own patterns.
- The fault policy is explicit and documented.
- The env switch has an SGLang-style name.

## 5. Upstream-ability and portability

- **GPU:** SM90 only (sm_90a wgmma, TMA, cooperative launch, 1 CTA per SM with about 200 KB of shared memory, checked
  at the first launch). Any other GPU keeps stock (two capability checks, P:310 and P:4901).
  - H100 / H200 / GH200: fine. A 114-SM H100 PCIe also passes, because the grid is the SM count.
  - Under MIG or MPS the cooperative launch can fail. That raises a `TORCH_CHECK`, so the layer keeps stock (CLAIMED).
- **Model:** hard-coded hidden size 4096, intermediate size 4096, top-8, group size 16, the weight-first post-norm with
  eps 1e-8, and at most 32 local experts. It serves Muse Spark at EP8 or more; any other shape keeps stock.
  Generalizing it needs a templated kernel and a redesigned routing prologue. It is not a drop-in Marlin replacement
  for other models.

## Notes (non-blocking, ranked)

- **N1 — agreement is the largest open risk, and stage 4 tests only c = 16.**
  - At c = 1 (T = 8), stock is probably bit-repeatable (CLAIMED: M0d's soak found stock bit-repeatable at T 1/4/8
    only). So stock's self-agreement there is near-perfect, while the fast path adds 1-ulp BF16 differences in every
    MoE layer.
  - If the organizers judge agreement per load, c = 1 and c = 4 are where it could fail, and `okc serve check` (c = 16
    only) does not cover them.
  - Nothing in this patch can be tuned to fix that, short of matching Marlin's summation order. A scored run is the
    first c = 1 evidence. Never widen a bound in response.
- **N2 — false fallbacks and the EP straggler effect.**
  - Clean held-out maxima in Part B, as fractions of their bounds (MEASURED, `20_part_b/run/items`): main bias 0.61
    (L24.r5, 0.0789), small bias 0.55 (L17.r5, 0.0351).
  - Part A's small-build noise N was 0.0088 on 4 items. Held-out items reach 4.0x that, so the clean-side margin is
    1.8x, not the 7.3x that Part A suggests.
  - 0 fallbacks in 20 items only bounds the rate at 13.9 %.
  - Under EP8 every rank waits at the all-reduce, so one stock rank makes its whole layer about as slow as stock
    (CLAIMED). The share of fully fast layers is then (1 - p)^8.
  - Read the per-rank summary lines (`[fast-moe] EP rank r of 8: N fast, M stock`) in stage 4's logs.
- **N3 — hangs.** The mbarrier and flag waits have no bound. After startup, a protocol hang under real load (NCCL,
  hierarchical-cache copies, the scheduler's streams) would kill the run; the watchdog covers only startup. M0d's soak
  ran on one GPU with no NCCL (`release_m0d_20261104/OPENING_CHECKLIST.md:105`). Stage 4 is the first real-load
  exposure.
- **N4 — startup slack.** About 3 extra minutes per server start (above) count against the 35-minute check deadline.
  Read the time to ready in stage 4's log.
- **N5 — integrity edge.** If `verify_banks` itself raises inside the `finally` block (for example an OOM), that
  exception replaces the original one. The layer then keeps stock without a completed integrity check (P:256-262). This
  is unlikely at load.
- **N6 — the build child queries the device.** `_ext` calls `torch.cuda.get_device_capability()` in the build child
  (P:640) without setting a device. All 8 ranks' children may therefore create a context on GPU 0 during load (CLAIMED;
  transient). Passing the arch from the parent would avoid that.
- **N7 — scratch stays allocated.** The 165 MB scratch is allocated at the first admission attempt (P:282) and kept
  even if every layer later falls back.
- **N8 — the "mixed" gate has wide margin.** Clean values are 0.0012-0.0052 against a bound of 0.0625, and the
  negative controls range from 0.38 to 1.9 (MEASURED, Part B).

## What I did not verify

- No GPU, network, okc or pre-commit runs.
- I did not compile the CUDA: the reachability count is a name-based approximation on the preprocessed source.
- I did not check the DFlash2 checkpoint's architecture.
- I did not check SGLang's KV-pool sizing path end to end (whether the allocator cache is emptied after this hook;
  `get_available_gpu_memory` defaults to `empty_cache=True` in the platform code I read).
- I did not judge the soundness of the keell0renz license chain beyond the retained NOTICE.
