# v2e final review (Opus 5.5, independent; not the builder)

Written 2026-11-14, `date -u` 13:39 UTC at the start and 13:59 UTC at the end. This was a read-only review: no okc job, no box or VM, no GPU job, no git write. The only file written in the repository is this one.

- **Reviewed:** `serving/m0e_v2e_20261114/patch.diff`, md5 `eaeb74070b41fcbaa84061d684799290`, 180,364 B (MEASURED by `md5sum` and `wc -c` at the start). The packet's `MD5SUMS` verifies clean (MEASURED by `md5sum -c`).
- **Base:** a fresh depth-1 fetch of SGLang `297e54fd105e974cdf401e5b4d20253a22c16f90` in dev-job `20261114T133955-v2e-final-review-opus-4b3523120b15`. `git rev-parse HEAD` returned that commit.
  - v2e applied with `git apply --whitespace=error-all` and no error.
  - v2d (`11cb23e8`) was applied to a second worktree of the same base, so the two trees could be compared.
- **Labels:**
  - MEASURED: run or read here, with the file or log named.
  - DERIVED: read from source, or arithmetic on measured numbers.
  - CLAIMED: an inference or estimate, with its basis.
- **Line references:** `P:n` is line n of this directory's `patch.diff`. Base paths are relative to `python/sglang/srt/` at 297e54fd.

## Verdict: SUBMIT-READY

I found no finding tagged VERDICT, SCORE, RULES or HANG. All findings below are notes for v2f, or for this md5 if its bytes change anyway.

This verdict covers the bytes only. It is not a pass of any stage. By design, the WGS kernel under the regrouped launch pattern has not yet run anywhere. Stage 3's H200 rules (DECISION 4.3-4.6) and stage 4 still gate this md5 as written.

## Blocking findings

None.

## What I checked

### 1. Rank-uniform breaks (F8; HANG)

**No: every rank takes the same number of breaks.** DERIVED from source.

- **The predicate** (`_takes_large_call_node`, P:3346-3358) reads only four things:
  - `self._fast_moe_eligible`;
  - `num_tokens`, which during capture is the bucket size, the same on every rank;
  - `top_k` and `global_num_experts`, both configuration;
  - three process flags.
- **The eligibility bit** is set at P:3426 from v2d's `_fast_moe_eligible` (`muse_spark_nvfp4_moe.py`). That function reads only the switch, the group size, gating, dtype, geometry and the EP size. It reads no device, build, tensor or admission fact.
  - The class default is `False` (P:3285).
  - The hook sets the bit before admission.
  - v2d's function body is byte-unchanged: `diff -ru` of the v2d and v2e trees shows only the two added lines in that file (MEASURED).
- **The flags:**
  - `is_in_breakable_cuda_graph()` returns a module flag (`model_executor/runner_backend_utils/breakable_cuda_graph/context.py:28-51`).
  - `get_is_capture_mode()` returns `is_capture_mode or is_in_breakable_cuda_graph()` (`model_executor/runner_utils/capture_mode.py:44-45`).
  - `is_in_tc_piecewise_cuda_graph()` returns a module flag.
- **The barrier.** Every break calls `capture._barrier_fn()` only under an active capture (`breakable_cuda_graph.py:273-285`). The prefill backend passes `barrier_fn=self._tp_group.barrier` (`model_executor/runner_backend/breakable_cuda_graph_backend.py:143-148`). Equal predicates therefore mean equal barriers.
- **Fallbacks keep the node.** Neither a stock (fallen-back) layer nor a failed regroup check skips the node:
  - `_forward_marlin` takes the node (P:3309) before it reads `self.fast_moe`.
  - `_large_call_impl` (P:3366-3382) branches inside the node.
  - `REGROUP_FAILED` is read only inside `forward_regrouped`.
- **Capture setup.** The warm-ups run inside `capture_session`, which enters `enable_breakable_cuda_graph()` (`breakable_cuda_graph_backend.py:96-106, 269-272`; `model_executor/runner/prefill_cuda_graph_runner.py:1699`). So the warm-ups execute the real body inline, because no capture context is active (`breakable_cuda_graph.py:273-275`). The capture pass runs the stub.
- **Method binding.** The decorator returns `_EagerOnGraphCallable`, whose `__get__` binds the instance (`breakable_cuda_graph.py:224-244`). The stub and the inner function then receive `self` as their first positional argument, and `self` is kept as a strong reference in `captured_args`. The node returns `None`, and `_copy_output(None, None)` returns `None`. This matches ep_moe's precedent (`layers/moe/ep_moe/layer.py:199-228`).
- **No collective at replay.** The node has no collective, and replay bypasses the barrier. Its host sync waits only on the rank's own stream. On each rank, that stream's earlier collectives were launched before the sync at the same program point, so no circular wait exists (DERIVED). The pattern is the same as DeepEP's eager node.
- **The judge's configuration** (`serving/organizer_snapshot_20261111T2106Z/serving_api.json`, `launch.args`) is `--tp-size 8 --ep-size 8 --moe-runner-backend marlin --chunked-prefill-size 16384`, with no `--enable-layernorm-sp`. So prefill reaches `_forward_marlin` and not the SP dispatch path (`models/muse_spark.py:858-862`). Target verify and draft decode use the full backend: `backend=full` in the v2d stage 4 log, lines 94-120 (MEASURED). There the predicate is false and the token counts are at most 256.

### 2. `plan_routes`, the `ybuf` row order and padding (VERDICT)

**Correct.**

- **Kernel side** (DERIVED from csrc, byte-identical to v2d's; MEASURED by `diff -ru`):
  - `route()` marks an id outside `[lo, lo + 32)` as non-local, so `-1` is non-local (`csrc/wgs_common.cuh:188`).
  - It sorts local entries by expert, stable in entry order. Each warp takes a consecutive entry range, the per-warp offsets are laid out in warp order, and the in-warp rank is `popc(peers & lanemask)` (`:242-244`).
  - Jobs start at sorted positions in steps of `FT_T` (`:230`).
  - Phase B writes route rows at `ybuf + (jst + tk) * HD` (`csrc/wgs_pipeline.cuh:375-376`), and `p.ybuf = p.ss + EMAX` (`csrc/wgs_launch.cu:41`), which equals the runner's `scratch[1][_EMAX : ...]`.
- **Plan side.** Rows are sorted by (expert, token, slot), with one local entry per row in slot 0. A launch window is a multiple of 384 = 6 x 64, so it holds whole 64-row single-expert slots. Hence:
  - every local expert's count in a launch is a multiple of 64, which is above `SK_T`, so every job is a full `FT_T` job;
  - the sorted position of row r is r, so the `ybuf` rows equal the launch rows, for full and for last partial launches alike.
- **Padding rows** run token 0 through their slot's expert, and no entry of `pos` points at them.
- **The row-buffer bound** `regroup_rows_cap` (P:2703) is at least `min(24,576, 8m + 32 x 63)`, which is at least `rows` for every pass that is not split. The builder's correction of DECISION 3.3 (REPORT deviation 1) is right and necessary.
- **The split** halves the tokens until a pass fits. A pass of at most 2,820 tokens always fits, so the split terminates.
- **Independent test (MEASURED).** I wrote my own CPU check: dev-job artifacts `rowmap_check.log` and `rowmap_check_negative.log`. It runs v2e's real `runner._regroup_pass` with a launch emulation I wrote from `route()` (stable sort by expert, `ybuf` row = sorted position), not the builder's `standin_wgs.py`.
  - It checks that every pass's `Y[pos[t, k]]` equals that route's row exactly, that `pos` rows are unique, that tokens without a local route are exactly 0, and that the full output equals the same finalize on a directly built route table.
  - **42 of 42 cases pass:** lo = 0 / 96 / 224; T = 1 to 3,500; uniform, skewed, all-local (split into 2 passes, 78 launches), no local route, and ids of `-1` / `999`. The final line is `ROWMAP_CHECK PASS`.
  - **Negative control:** with `pos[entry] = row.flip(0)` planted, the check exits 1 with 36 FAIL lines.

### 3. The finalize against stock's `fused_post_expert_norm_weighted_sum` (VERDICT)

**Same operations, per token, in slot order.** DERIVED.

- **Stock's call** (`_marlin_finalized`, unchanged tail; base `layers/muse_spark/muse_spark_fp4_moe.py`) is:
  - `APPLY_NORM`, `HAS_WEIGHT`, `WEIGHT_FIRST` (admission requires the weight-first norm), `HAS_IDS`, and `ROUND_PRODUCT=False`;
  - always the Triton kernel, because `slot_expert_ids` is given;
  - the sequence `y = x * w; var = sum(y*y)/H; y *= rsqrt(var + eps); acc += y * s` (`kernels/ops/moe/muse_spark_post_expert_finalize_triton.py:36-64`).
- **v2e's kernel** (P:2009-2034) runs the same sequence. Its `y` is the kernel's FP32 row `bf16(down) * bf16(1 + w')`. That is an exact product of two BF16 values, and admission requires `1 + w' == eff` exactly (`_kernel_norm_weight`). So it equals stock's `x * w` bit for bit.
- **Settings:** the same `BLOCK_H`, `num_warps` and `num_stages`, and the same eps (1e-8 in both).
- **Masking:** `q < 0` is skipped, as stock skips `ids < 0`.
- **Result:** given identical per-route rows, the per-token sum is now bit-identical to stock's. That is closer to stock than v2d's in-launch pass, which reduces in a different order.
- **The one remaining difference from v2d** is stream-K's FP32 grouping inside the GEMMs, because the jobs differ. Stage 3's N1 and N2 measure it. The bit identity of the finalize was MEASURED on sm_120 (T3); on sm_90 it is CLAIMED from the same source and Triton version.

### 4. A stock (rejected) layer

- It still takes the node. Inside, it runs `_marlin_finalized` eagerly, then `output.copy_` (P:3376-3381). The stock tail was moved into the helper unchanged: the diff against 297e54fd only splits the `def` (MEASURED).
- The arithmetic equals stock's captured run, since the kernels and inputs are the same (DERIVED). Stage 3's B2 measures it.
- Memory placement changes for such a layer: see note N2.

### 5. The edits to `muse_spark.py` and `scheduler.py`

- **`scheduler.py`** (P:3542-3544): three lines with an optional `getattr` hook, after the post-capture KV sizing block. Every other model gets `None` and nothing happens.
- **`muse_spark.py`** (P:3556-3570): `log_startup_summary` is on `MuseSparkTextForCausalLM`, which the judge's `MuseSparkForConditionalGeneration` inherits (`models/muse_spark_omni.py:140`). No name clash in the base (MEASURED by grep). Behaviour:
  - It finds the first eligible experts module.
  - It guards the package import.
  - It logs `SUMMARY_FORMAT` once per rank, or nothing if no layer was prepared.
- **Placement in the judge's log.** In v2d's stage 4 log, the per-rank "Post-capture KV sizing" lines are at log lines 191-232, the elision line at 93, and the first request at 289 (MEASURED, `../m0e_v2d_20261113/stage4_check_392431a0710c44cd_20261113T221734Z.log`). So the new lines land about 57-97 lines before the first request, inside the kept last 204 lines with room on both sides (DERIVED). The 8 added lines shift the window by at most 8.

### 6. Graph capture of all prefill buckets

- **Buckets under 8,192 tokens:** byte-identical to v2d.
- **The 17 buckets of 8,192 tokens and up (8,192 to 16,384):** 60 more breaks each, the same on every rank (section 1).
  - **Warm-ups** run the real regrouped call, including host syncs, outside capture. That is legal.
  - **The capture pass** runs the stub, `output.zero_()`, eagerly between segments.
  - **Replay** runs the real body with the weak-referenced capture-time tensors. `output` is the graph's static address, allocated in segment N and read by segment N+1.
  - **The node's own allocations** (`Y`, the plan and the sort) come from the default caching allocator, not from the graph pool. Graph-pool borrowing happens only inside explicit `borrow_graph_pool(...)` scopes (logprob, DFLASH verify; `model_executor/runner_utils/pool.py:324-390`), and the node opens none.
  - **No stale request state is captured:** `REGROUP_FAILED` and `self.fast_moe` are read at execution time.
- **Startup time** (R6) is unmeasured; `startup_s` at stage 4 will show it.

### 7. Memory bound (RULES)

- **Persistent:** `xbuf` / `obuf` take 2 x 3 MiB, which sit in one 20 MiB allocator segment, so 14 MiB are stranded (REPORT, MEASURED by M4).
- **Transient at 16,384 tokens:** `Y` is 403 MB, plus at most about 4 MB of plan tensors. The analytic bound is 407 MB for any routing; the measured growth was 405.6 MB under U on the local GPU (REPORT §4b). I checked the formula (DERIVED).
- **Headroom:** v2d's judge log shows `available_gpu_mem=20.72 GB` after KV sizing (log line 196, MEASURED). The transient fits easily.
- **KV impact (CLAIMED):** the warm-up's pre-carve measurement (`pool.py:135-150`) may include `Y`. Worst case is about 0.4 GB less KV, roughly 1 % of 38.6 GB, which is still above C3's 1,936,000 tokens.
- **Rule check (CLAIMED):** at most about +0.8 GB over stock in the worst case when every layer is fast, against the +2 GB limit. Stage 4 measures `gpu_memory.over_stock_gb`.

### 8. Rules and team rules

- **Organizer rules** (`serving_api.json` rules), all MEASURED:
  - 17 files, all under `python/sglang/`, all with allowed suffixes, none under `model_loader/`;
  - no rename, mode change or binary patch lines;
  - longest added line 367 characters, against a limit of 400;
  - no forbidden word;
  - 180,364 B, against 409,600.
- **Lossless:** no rounding point or precision changes. Padding adds work and skips none.
- **One MoE layout:** only the two banks; the new buffers hold activations.
- **BF16 boundaries:** gate/up, the SiLU product and the down output are rounded where stock rounds them (kernel unchanged). The router is untouched. Each rank's per-route norm and weighted sum still happen before the TP all-reduce, as in stock.
- **Portability:** this is serving code itself.

## Non-blocking notes (tag: none)

**N1 (performance; PR text accuracy). `torch.bincount` on a CUDA tensor syncs too** (P:2716).
- **Effect.** As I understand PyTorch's `_bincount_cuda_template`, it reads `self.min()` and `self.max()` back to the host (CLAIMED from the PyTorch source as I know it; not verifiable on CPU here). A pass therefore has about 3 host syncs, not the "one sync" stated in the docstring (P:2713) and in `PR_DESCRIPTION.md:67`.
- **Cost (CLAIMED):** about 2 extra GPU bubbles per layer, roughly 2-5 ms per 16,384-token forward, or about 0.3-0.6 % of prefill. That is below the c16 check spread.
- **It gets measured anyway.** The H200 timing (4.3) times G including these syncs, and its nsys pass should count the D2H syncs per layer.
- **Fix (one line, if the bytes change for another reason):** `torch.zeros(33, dtype=torch.int64, device=dev).scatter_add_(0, le.view(-1), torch.ones_like(le.view(-1)))`.

**N2 (memory; conditional on a fallback). A stock layer inside the node allocates stock Marlin's buffers outside the graph pool.** It runs Marlin eagerly at replay, so `cache13` (2 GiB) and `cache2` (1 GiB) at 16,384 tokens (base `layers/muse_spark/muse_spark_fp4_moe.py:440-449`) come from the default allocator. Stock and v2d serve them from the pre-carved graph pool.
- **When it happens:** only when a layer falls back on some rank. v2d's identical admission produced none on the judge (stage 4 memory -0.1 GB; scored run).
- **How it would show:** one rank about +3 GB over stock. That could cross the +2 GB rule if the judge measures peak device memory; stage 4's own `gpu_memory` verdict would show it.
- **Before a scored run:** if the summary line shows any stock layer, read `gpu_memory.over_stock_gb` first.
- **For v2f:** take the node only for layers every rank admitted, using one load-time all-reduce of the per-layer result. That also removes the eager-stock body.

**N3 (PR quality). On SM80, SM89 and SM90 Marlin GPUs where no layer can be admitted, the node still runs, with stock inside.** This is because the switch defaults on (`environ.py`, P:12). Those users get 60 more breaks per large bucket and N2's memory shift, with no gain. The PR text says so (`PR_DESCRIPTION.md:86-87`), and DECISION 3.2 accepted it.
- **For v2f:** also require `_fast_moe_may_run()` in the eligibility the predicate reads. It is device-uniform in any real TP group, though not uniform "by construction".

**N4 (PR quality). The stock experts module now imports `muse_spark_wgs.runner` at the top** (P:3259), and through it `finalize` and Triton. v2d kept the optional package lazy and guarded.
- **Risk:** small. Both modules import only `torch`, `typing` and `triton`, and the file already imports a Triton module at the top. A maintainer may still prefer a local constant or a lazy import.

**N5 (PR quality). The post-expert eps 1e-8 is defined three times:** `admission._POST_NORM_EPS` (P:100), `runner.POST_NORM_EPS` (P:2501) and `selftest._POST_NORM_EPS` (P:2837). Admission enforces its own copy, and the finalize uses the runner's. Use one constant.

**N6 (log meaning). The summary's "on" states configuration, not engagement.** It would read "on" even if no call ever reached the node, for example under SP. Stage 4's C2 (first-turn TTFT) is the engagement check, as DECISION 5 already says.

**N7.** `log_startup_summary`'s call to `admission.log_summary` is outside the `try` (P:3569-3570). An exception there would stop startup. The code is trivial and was exercised by T4b in the release image, so the risk is negligible.

## Unverified here (first seen on the H200 or at stage 4, as REPORT section 6 says)

- **The kernel:** the compiled sm_90a kernel under 64-row single-expert slots; the six-expert launches; about 45 back-to-back launches with a `ybuf` read between them (K1).
- **Numerics:** regrouped against stock on real weights (N1-N5), and the load-time regroup statistic.
- **Speed:** S1 and S2. The host-sync cost includes N1.
- **The real server:**
  - capture of all 74 buckets on 8 ranks with a barrier per break;
  - the pre-carve with `Y` in the warm-ups;
  - startup time;
  - replay alongside HiCache's layer-transfer waits and the overlap scheduler. The source reading shows no circular wait (section 1); it is not run.
- **Triton's code for the finalize on sm_90.**

## Method, jobs

- **dev-job `20261114T133955-v2e-final-review-opus-4b3523120b15`** (light lane), which I own and will finish:
  - the base fetch;
  - the two patched worktrees;
  - `diff -ru` of the v2d and v2e trees: 9 files differ, with `csrc/`, `build.py`, `packing.py` and `environ.py` identical;
  - the static rule checks;
  - the CPU row-map check and its negative control, run with `.venv-judge` Python 3.12 (torch CPU, `CUDA_VISIBLE_DEVICES` empty).
- **No GPU was used.**
- **Read in full:** v2e's `runner.py`, `finalize.py`, the admission and selftest diffs, the `muse_spark_fp4_moe.py`, `muse_spark_nvfp4_moe.py`, `scheduler.py` and `muse_spark.py` diffs, and the csrc parts named above.
- **Read for context:** SGLang's breakable graph (`breakable_cuda_graph.py`, its backend, `context.py`, `capture_mode.py`, `pool.py`), ep_moe's eager node, the prefill runner's capture flow, and stock's finalize kernel.
