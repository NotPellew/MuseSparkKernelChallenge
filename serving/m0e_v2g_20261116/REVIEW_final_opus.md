# M0e v2g: independent final review (Opus 5.5)

Written 2026-11-16, 18:41-19:05 UTC, by an independent review sub-agent (Opus 5.5, Anthropic). I did not build v2g. I made no git write and ran no okc command, VM, box or GPU job. The only file I wrote is this one.

- **Reviewed:** `serving/m0e_v2g_20261116/patch.diff`, md5 **`047ddc3bebe3e41e4b6b57b5e1781580`**, 191,232 B. I checked the md5 at the start and again at 18:53 UTC.
- **Base:** SGLang `297e54fd105e974cdf401e5b4d20253a22c16f90` and upstream main `48e35583bd0ebf251637d5b670a615145ce85564`. Both came from fresh sparse depth-1 fetches (`python/sglang/srt/`, plus `python/sglang/kernels/` for the base) in dev-job `20261116T184154-v2g-final-review-opus-34bedb73bbda`.
- **Labels:** MEASURED means I ran or read it here. DERIVED means read from source or worked out by arithmetic, with file:line. CLAIMED means inferred, with the basis given.
- **Line references:** `B:` is the base at 297e54fd, `M:` is main 48e35583, and `T:` is the base with the patch applied. `P:n` is line n of `patch.diff`.

## Verdict: SUBMIT-READY

No finding is tagged VERDICT, SCORE, RULES or HANG. Every finding below is a non-blocking note for the PR text or the next version.

This verdict covers the bytes only. It is not a stage pass. The 8-rank NCCL behaviour (rate, memory, capture next to v2e's eager node) has not run anywhere. The judge check is its first measurement, as `DECISION_fable.md` 4.1 and Yannic's No-H200 record (`dev/research/T3_TASKS.md:1847`) say.

## What I checked, with results

### 1. Bytes and provenance
- **MEASURED:**
  - `git apply --whitespace=error-all` of the patch onto the fresh 297e54fd tree succeeds. It touches the 6 modified base files and the new `layers/moe/muse_spark_wgs/` package.
  - `serving/tools/check_patch.py` gives **CLEAN**: +3,555 / -3 lines, 18 files, longest added line 367 of 400.
  - My own awk pass finds the same longest added line, 367. Every `+++` path is under `python/sglang/`, and nothing is under `model_loader/`. The only "renamed" hit (P:816) is a comment.
- **MEASURED, the backport is exact:** an AST extraction of `_group_size_rank`, `shard_token_rows`, `all_gather_token_rows` and `reduce_scatter_token_rows` from the patched `layernorm_sp.py` is byte-equal to main's (main's file md5 `c43855454a2275357b9ea99381c622e0`, as the REPORT says).
  - Their imports exist at the base: `ceil_align` and `get_parallel` (B:`layers/layernorm_sp.py:42-47`). The patch adds `import torch.distributed as dist`, as main does (M:41).
- **MEASURED, v2g against v2e:** `diff` of the two patches shows hunks only in `environ.py` (+3 lines), `layernorm_sp.py` (new) and `models/muse_spark.py`. The other 15 v2e files are unchanged, which matches REPORT T5.

### 2. Per-row math, BF16 boundaries, the flag (VERDICT and RULES questions): no finding
- **Pooler** (T:874-882):
  - shard → `_row_shard_gemm` (BF16 out) → all-gather → trim to T → experts (pre-expert norm inside). DERIVED.
  - Each output row is one rank's GEMM of the same BF16 weight. The gather copies bytes. The router keeps the full `hidden_states` on the side stream, so the FP32 router policy is untouched (N1 and B2 hold).
- **Unpooler** (T:776-781):
  - expert partials (BF16) → reduce-scatter (the complete cross-rank sum per row) → `_row_shard_gemm` → all-gather → the FFN boundary norm on complete, replicated rows. DERIVED.
  - No norm or nonlinearity runs between the partial sums and the completed reduction (O1 and N2 hold). Every BF16 boundary of stock stays (B2 holds).
- **Same routes as stock:** at T ≥ 4096 on any GPU, stock takes `bf16_gemm_dispatch` for both projections, never `gemm_ag`/`gemm_local`. `gemm_ag_supported` needs `m <= MAX_TOKENS = 512` (B:`kernels/ops/communication/muse_spark_all_gather.py:34,69`). DERIVED.
  - So the row-shard branch replaces exactly the plain GEMM plus all-reduce path.
  - The FFN boundary decides "sliced or full" from the output shape (T:`models/muse_spark.py:1106`). A full `[T, 8192]` return takes the normal boundary. DERIVED.
- **The shard GEMMs reach cuBLAS on H200:** on SM90, `bf16_gemm_dispatch` reaches `F.linear` (B:`layers/quantization/unquant.py:421-463`). DERIVED.
  - Split-K and CuTe-DSL need the `cutedsl` backend, and init raises on non-SM100 (B:`unquant.py:331-339`).
  - The Hopper GEMV needs `--bf16-gemm-backend gemv` plus its size test. REPORT T3d (m == 1) agrees.
  - So the PyTorch flag governs these GEMMs on the judge.
- **The flag helper** (T:113-127): `try`/`finally` restores the flag on return and on exception. Fable's argument holds that the choice made at capture is what replays, and T3c measured it (REPORT 3, CLAIMED by builder evidence). This is invariant I9.
  - Process-global flag, thread question (Fable's open item 4): I grepped `managers/`, `model_executor/` and `model_executor/runner/` at 297e54fd. The only threads are the async D2H copy worker, the HiCache controller threads, and the DP controller and tokenizer loops. None issues BF16 GEMMs (DERIVED, by grep; CLAIMED complete).
  - Only the forward thread calls the helper, so no two calls can interleave. If any other GEMM did land in the window, it would get an FP32 reduction, which is more precise.
- **Lossless:** the helper only removes a BF16 rounding stock *may* have. The cross-rank sum is still a BF16 NCCL sum.
  - Whether NCCL serves the reduce-scatter with the same algorithm as stock's all-reduce (Ring vs NVLS) is NCCL's choice at the base too. Upstream's own SP prefill reduce-scatters the same expert sums with these same helpers (M:`layers/layernorm_sp.py:136-190`). Fable's C3 covers it. Note 3 below.

### 3. Hang / deadlock on 8 ranks: no finding
- **Same collectives on every rank:**
  - `_runs_row_sharded` (T:757-767) reads the static `_row_shard_projections` (T:643-649: env switch, `_is_cpu`, pooler present, `tp_size`, `moe_tp_size`), the forward mode, T, the dtype, `sp_active` and `is_compiling()`. All of these are shared by every TP rank in `_forward_tp`. DERIVED.
  - It never reads the rank, admission, `fast_moe` or tensor contents.
  - `ar_workspace` is always `None` in EXTEND: the decode/verify condition at T:716-722 forces it. So `row_shard = ar_workspace is None and ...` (T:742) cannot split ranks (I7).
- **T is the same on all ranks:** stock's all-reduce already needs it. Stock also relies on every rank making the same graph-or-eager choice: eager uses the c10d `device_group` comm, graphs use PyNccl, so a split would deadlock stock too. v2g adds no new rank-local input to that choice. DERIVED from B:`distributed/parallel_state.py:1065-1077` and `prefill_cuda_graph_runner.py:1423-1470`.
- **Capture:**
  - The prefill capture runs inside `graph_capture()`, which enables PyNccl (B:`prefill_cuda_graph_runner.py:1690-1698`, `parallel_state.py:657-671`). Its dummy batch is `ForwardMode.EXTEND` (`:398`, `:1600`), so the per-bucket gate is frozen as EXTEND. MIXED replays the EXTEND graphs (`:1953-1961`).
  - `GroupCoordinator.all_gather_into_tensor` and `reduce_scatter_tensor` go through registered custom ops to PyNccl in graphs (`:1116-1151`, `:1289-1372`). That is the same communicator and stream as stock's captured all-reduce.
- **Eager and warm-up:**
  - Warm-up runs before `graph_capture()`, so the new collectives use c10d `reduce_scatter_single`/`all_gather_single` on `device_group`.
  - Stock's eager large all-reduce resolves to method `None` → `inplace_all_reduce` → `torch.distributed.all_reduce(device_group)` (`:949-993`, `:1065-1077`). So that c10d communicator already exists in stock, and v2g adds no new communicator. DERIVED.
  - The ROCm aiter branch is `is_hip()`-only (`:1170-1178`).
- **v2e's eager large-call node:**
  - The pre-expert all-gather sits in the segment before the node, and the reduce-scatter, unpool GEMM and all-gather sit in the segment after it, where stock's all-reduce was. The order on the stream is all-gather → experts → reduce-scatter, so no NCCL kernel runs on another stream next to the cooperative WGS kernel.
  - The router's side-stream kernels can overlap the all-gather, but they wait on nothing across ranks. DERIVED.
- **Padding:** both helpers pad by `ceil_align(T, W)` and the gather trims to T, the same arithmetic on every rank. Every op in the region works row by row, so pad rows and graph-padding rows cannot leak into real rows. DERIVED.
- **Which passes take the branch:**
  - DFLASH verify (TARGET_VERIFY), DRAFT_EXTEND, MIXED-eager, decode and EXTEND below 4,096 tokens keep the old path (`== ForwardMode.EXTEND`, `>= 4096`).
  - The DFLASH drafter is `models/dflash.py`. Only `muse_spark.py` and its subclass in `muse_spark_omni.py` hold `MuseSpark1xMoE` (DERIVED, grep).
  - `_forward_dp_attention` calls `_forward_experts` without the keyword.
- **The startup line:** it runs after `init_all_cuda_graphs()` (T:`managers/scheduler.py:1146` before `:1184`), so the size set is filled when it prints. It issues no collective. DERIVED.

### 4. Organizer rules: no finding, and the live rules re-read (closes REPORT 7's open item)
- **MEASURED, 18:50 UTC:** I fetched `https://openkernelchallenge.dev/llms.txt` (md5 `c839bb8c6d8916ddcd2c525dabcd4066`, 23,308 B) and `GET /api/v1/serving` (md5 `311803d1…`). Both are kept in the dev-job's `artifacts/live_rules/`.
  - Against `organizer_snapshot_20261111T2106Z/llms.txt`, only three hunks differ: an install-dir line, and the API docs on submission format and rate limits. The rule text is unchanged: lossless, +2 GB/GPU, 400 KB and 400 characters, `python/sglang` only, PR quality.
  - The API gives base `297e54fd…`, `max_patch_bytes` 409,600, `max_line_chars` 400, allowed prefix `python/sglang/`, `model_loader/` forbidden, suffixes `.py .cu .cuh .h .hpp .c .cc .cpp .json`, and the serving track open until 2026-11-20T00:00-08:00. `check_patch` is CLEAN against these.
- **Lossless:** section 2. **Memory:** at most 64 MiB of shard buffers (DERIVED; REPORT T7 +16 MiB MEASURED locally). v2d's judge run sat at -0.1 GB against stock (`m0e_v2e_20261114/REVIEW_final_opus.md:144`). NCCL's own memory for the captured all-gather and reduce-scatter on 8 ranks is not measured (note 4).
- **Not special-cased:** one constant for every shape. Its reason is the custom all-reduce's 16 MiB cap, not the judge's buckets.
- **Attribution:** PR text lines 54-56 and 131 name main `48e35583`, Apache-2.0, same project.

### 5. Team rules (`AGENTS.md`): no finding
- Portability: this is serving code. N1, O1/N2, B2 and B3 hold (no new weights or layouts). N2b does not apply.
- Stage 3 is replaced under Yannic's 16:55:52Z record by local T1-T7 "real-GEMM numerics" (`dev/research/T3_TASKS.md:1847`). T3 ran the real cuBLAS kernels on synthetic weights. Fable_t3 6's argument holds: equality comes from the kernel choice, which depends on shapes and flags, not values.
- The 2,000-replay soak does not apply: no async copy, mbarrier or split-K change in v2g's delta.
- The two-vendor rule applies before a scored run. This is the Anthropic review; one from another vendor is still needed.

## Non-blocking notes (tag: none)

1. **The flag restore drops PyTorch's split-K half** (T:121-127).
   - **MEASURED** in `.venv-judge` torch 2.14.1 (`torch/backends/cuda/__init__.py:139-153, 173-177, 202-209`): the getter returns only the first element of `(allow_reduced_precision, allow_splitk)`, and a bool setter writes `(value, True)`.
   - So a process that had set `(x, False)` comes out of the helper as `(x, True)`.
   - Nothing in `python/sglang/srt` or `kernels` sets the flag at 297e54fd (DERIVED, grep). The default `(True, True)` is therefore restored exactly, with no judge impact.
   - For the PR: save and restore both halves, e.g. `allowed = (matmul.allow_bf16_reduced_precision_reduction, matmul.allow_bf16_reduced_precision_reduction_split_k)` and `finally: matmul.allow_bf16_reduced_precision_reduction = allowed`.
   - Also inside the window the flag is `(False, True)`, so split-K with FP32 reduction stays allowed. On the H200, a 2,048-row shard could therefore differ from the replicated row by FP32 summation order: rare 1-ulp cases, at full precision (CLAIMED). The PR sentence "does not depend on the shard's row count" is a little strong there.
2. **PR text scope** (PR_DESCRIPTION 115-123):
   - The bit-identity claim holds where `bf16_gemm_dispatch` reaches cuBLAS. On SM100 the `auto` backend is `cutedsl` (B:`unquant.py:310-314`), and the PyTorch flag does not reach those kernels.
   - The row-shard path is on for every non-CPU device, unlike the fast MoE's "CUDA only, 9.0" paragraph.
   - Suggest one sentence: "on Blackwell the shard GEMMs take the CuTe-DSL route at T/8 rows, as upstream's SP prefill does".
3. **Reduce-scatter vs all-reduce algorithm:** if NCCL 2.30.7 picks a different algorithm per collective (Ring vs NVLS), the number of BF16 roundings in the expert sum can differ from stock's, in either direction (CLAIMED).
   - This is the same class as stock's own size-dependent choice: the custom all-reduce at 2,048 tokens or fewer, NCCL above, and upstream SP's reduce-scatter.
   - The judge's agreement gate measures it. Worth one clause in the PR text next to C3.
4. **What the judge check is first to measure:** the rate of all-gather and reduce-scatter against the all-reduce (Fable's case B vs C), NCCL memory for the new captured collective kinds, and the startup line on all 8 ranks with 25 sizes. No local test can cover these (REPORT 7). That is why the GO / GREY / NO bars of `DECISION_fable.md` 4.2 are the right gate.
5. **Style:** `MuseSpark1xMoE._row_shard_sizes` is a process-global mutable class set, filled in `forward` only for a log line. In eager prefill it gets 60 `set.add` calls per pass: cheap, and bounded by the number of distinct T. A maintainer may prefer a per-model attribute, or logging the capture sizes from the runner.
6. **For the stage 1 line:** REPORT 7 says the live rules were not re-read. Section 4 above re-read them (rule text unchanged). T3 may add "live rules re-read 2026-11-16T18:50Z by the final reviewer, llms.txt `c839bb8c…`" to the proposed STAGE 1 line, or copy the artifact into the packet.

## Not verified by me
- I ran no test. Stage 1's 31 of 31 and the 45 negative controls are the builder's evidence (`evidence/stage1/suites/SUMMARY.txt`, MEASURED as a file read only).
- NCCL on 8 ranks, sm_90 cuBLAS choices, real weights: as REPORT 7 says.
- PyTorch's C++ mapping of the flag to cuBLAS / cuBLASLt: it rests on the builder's T3 / T3c measurements with the judge's torch build.
- The whole 3,555-line package: I reviewed only the v2g delta in depth. The other 15 files are byte-identical to v2e `eaeb7407`, whose final review was SUBMIT-READY (`m0e_v2e_20261114/REVIEW_final_opus.md:15`).

**Verdict: SUBMIT-READY. Blocking findings: none. md5 `047ddc3bebe3e41e4b6b57b5e1781580`.**
