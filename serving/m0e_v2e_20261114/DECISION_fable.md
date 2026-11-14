# v2e design decision: the large-M prefill MoE path (Fable 5.2, 2026-11-14, 11:47 UTC)

Answer to `BRIEF_fable.md`. Design only: no patch, no okc job, no box, no GPU job, no git write.
SGLang was read at `297e54fd` from a fresh fetch in dev-job `20261114T111034-fable-v2e-design-14bf31e955a7` (paths below are relative to `python/sglang/`).

Labels: **MEASURED** = copied from a judge, box or source file (named). **DERIVED** = arithmetic on measured numbers or a fact read from source. **CLAIMED** = a model or estimate.

---

## 1. Decision

1. **Mechanism: neither (A) nor (B) as written. v2e regroups routes by expert in front of the unchanged WGS kernel** (below: "regrouping"). It is Sol's idea (B), built without touching the kernel:
   - For a large call, the runner sorts this rank's (token, route) pairs by local expert and launches the kernel on rows packed as **64-row single-expert slots, six slots per 384-row launch**. Every job then carries 64 tokens, so an expert's weights stream once per 64 routes instead of once per 384-token chunk.
   - Each row carries one route, so the per-token sum can no longer happen inside a launch. The runner reads each launch's per-route FP32 rows from the kernel's `ybuf` scratch and combines them per token in a small Triton kernel that mirrors stock's finalize.
   - The path needs the route counts on the host. It therefore runs as an **eager node of SGLang's breakable prefill graph**, the same way stock runs attention and the DeepEP MoE. Everywhere else the 384-token chunk loop stays, byte for byte.
   - No CUDA change, no new build, one bank layout, no persistent scratch, the same rounding points.
2. **(A) is not dropped, it is deferred to v2f.** It is the faster mechanism at large M (CLAIMED 2.0-2.3x over the loop, against 1.3-1.9x for regrouping), but it cannot be built and qualified in v2e's window. v2e's eager node is the infrastructure a lean form of (A) needs. Decide v2f after v2e's stage 4 result (section 8).
3. **T_big = 8,192 tokens, from a rule, not a fit:** regroup when the call gives each local expert four full jobs on average, `num_tokens * top_k >= 4 * JOB_TOKENS * global_num_experts` (4 x 64 x 256 / 8).
   - Why four: with uniform routing regrouping should win from about 1,000 tokens, but with board-like skew the loop already forms large jobs and the estimated break-even is near 4,000 (CLAIMED). The constant has to be fixed before the one H200 start, so it sits one factor of two above the worst estimate.
   - The H200 start must confirm that regrouping is not slower than the loop at 8,192 and above, and it reports the measured crossover (section 4). Lowering the constant to that crossover is v2f material. The cost of waiting is small: calls below 8,192 tokens (later turns, and first-turn remainders under 8,192) carry little of the wall (CLAIMED under 0.3 % of the score).
4. **Scope of v2e:** v2d + regrouping + the fast-layer summary line, logged again after graph capture and KV sizing. Nothing else is stacked.
5. **One H200 start** measures loop vs stock vs regrouping on real weights, the numerics of regrouping against stock, the eager node inside a real breakable graph, a soak and memory. Pass rules are in section 4, the stop rule in section 7.

Expected effect (CLAIMED): prefill MoE at 16,384 tokens about 1.5x faster than v2d's loop (range 1.3-1.9x), first-turn TTFT about 0.84x stock (range 0.76-0.90), score about +6 to +12 % (1.19-1.26). Opus's +15-19 % belongs to mechanism (A).

---

## 2. Reasons

### 2.1 Facts the decision rests on

| # | fact | label and source |
|---|---|---|
| F1 | v2d's loop is as fast as stock Marlin in prefill on the judge node: first-turn TTFT 1.01x stock. | MEASURED, check 392431a0 |
| F2 | The loop launches `ceil(M/384)` times and each launch streams every expert it touches. At 16,384 tokens with uniform EP8 routing that is 43 launches x 32 experts = 37.9 GB of weight traffic per layer; regrouped, it is 256-272 jobs = 7.0-7.5 GB. In the kernel's own cost units (`WGS_CA` / `WGS_CB`, `wgs_pipeline.cuh`) the loop costs 131.7 M and regrouping 38.5-41 M: 3.2-3.4x. | DERIVED (cost tables are upstream's H200 fit at 96-256 tokens per launch) |
| F3 | A 64-token job costs 1.81x an 8-token job; 55 % of a full job is the per-job weight pass. The kernel cannot take more than 64 tokens per pass: its x ring holds 64 tokens per stage and shared memory is full (about 231 KB of 232,448 B). | DERIVED from `wgs_common.cuh`, `wgs_pipeline.cuh`, `wgs_launch.cu` |
| F4 | Regrouping never runs more jobs than the loop: `sum_e ceil(n_e / 64)` against the loop's `sum over chunks`. It is the same block count stock Marlin has at these sizes (`_MARLIN_BLOCK_SIZE_M_CANDIDATES` ends at 64, `layers/muse_spark/muse_spark_fp4_moe.py:53,410-412`). | DERIVED from source |
| F5 | With routing as skewed as the prefill board's (23.7 k local routes at 16,384, top expert 15.4 k, `problems/prefill_layer/NOTES.md:148`) the loop already forms large jobs, so regrouping gains only about 1.3-1.5x. The real EP8 skew is not measured anywhere. | CLAIMED |
| F6 | (A)'s kernels measured 5.1 ms against Marlin's 11.6 ms at 16,384 on that board's routing (`NOTES.md:221-222`), with dequant of 11 touched experts; all 32 cost 1.26 ms instead of 0.44 ms. | MEASURED (older image, board weights) |
| F7 | Prefill on the judge runs as a **breakable CUDA graph**: 74 token buckets up to 16,384 (`srt/arg_groups/cuda_graph_hook.py:480-497`; the maximum follows `--chunked-prefill-size`, `memory_hook.py:232-237`), replay pads to the bucket. Attention is an eager node in every layer (`srt/layers/radix_attention.py:187`), and SGLang's EP MoE runs as an eager node with a capture stub (`srt/layers/moe/ep_moe/layer.py:199-228`). Contexts beyond the attention backend's graph limit run plain eager prefill (`prefill_cuda_graph_runner.py:375-384`); which of the judge's chunks do is not visible in the kept log. The design covers both. | DERIVED from source |
| F8 | During capture every eager break calls `tp_group.barrier()`, a collective over all ranks (`breakable_cuda_graph.py:284-285`, `srt/distributed/parallel_state.py:2053-2060`). **Ranks must therefore take the same number of breaks.** | DERIVED from source |
| F9 | v2d deletes the checkpoint-layout tensors of an admitted layer; only the two banks remain. Any BF16 path must decode from the bank layout (bit-scattered code words, K and row permutations, 6-bit scales: `packing.py`). | MEASURED, `serving/m0e_v2d_20261113/patch.diff:2964-2966, 1975-2110` |
| F10 | The tiny model cannot take the fast path (EP1), and several ranks cannot share one GPU (`gpu_id_step >= 1`, `srt/arg_groups/validation_hook.py:205`). No single-H200 server can run the fast path. | DERIVED from source |
| F11 | The judge's log keeps the first 66 and the last 204 startup lines before the first request; 779 lines between are elided. v2d's `[fast-moe]` lines fall in the elided part. | MEASURED, `scored_run_d491aa67...log:29-299` |

### 2.2 The three candidates

| criterion | (A) dequant + BF16 grouped GEMM | (B) extend the WGS kernel | **chosen: regroup, kernel unchanged** |
|---|---|---|---|
| speed at 16,384 vs v2d's loop | 2.0-2.3x (CLAIMED from F6 and F1) | up to about 2.5x (CLAIMED, never built) | 1.3-1.9x, central 1.5x (CLAIMED from F2-F5) |
| speed evidence | kernels MEASURED, on another image, routing and weight layout | none | cost tables only; structure guarantees fewer or equal jobs (F4) |
| agreement with stock | a second arithmetic (new accumulation order, new epilogue, new SiLU) to qualify from zero; the board only checked it to 5e-3 | same kernel family, new work split | same kernel, banks and rounding points as v2d (prefill KL 0.055 vs bound 0.11, MEASURED); only FP32 grouping and the finalize's operation order change |
| memory | 0.8 GB scratch + GEMM intermediates, about 1 GB | larger shared scratch | about 0.4 GB transient at 16,384, bounded for any routing; nothing persistent |
| startup | several Triton kernels, one new CUDA kernel | a second kernel build (about 2 min, 8 ranks racing) | one 40-line Triton kernel (1-3 s) |
| patch | +40-70 KB (CLAIMED, Opus) | large CUDA diff | about +12-18 KB, Python only (CLAIMED) |
| one layout (B3) | yes, but needs a new exact decoder for the bank layout (F9) | yes | yes |
| new code that can hang or race | new kernels | cooperative kernel with unbounded waits, 96-register budget, new soak | none in CUDA |
| builder-days | 3-5 (Opus's own estimate) | 2-5 (Sol's) | about 1 |
| first check result | about Nov 18, no retry left | about Nov 18 | about Nov 16 |

### 2.3 Why this choice

- **Time decides between (A) and regrouping.** (A) needs a bank-layout decoder (F9), GEMM kernels with stock's first-rounding emulation, a fresh real-weight qualification of new arithmetic, and reviews of new CUDA. Its first stage 4 result would arrive on about Nov 18 with one scored run left and no retry. Regrouping can pass stage 1 today, use the H200 on Nov 15 and return from the queue on about Nov 16.
- **Regrouping is the low-risk half of the gain.** The kernel binary, the banks, the admission checks and every BF16 rounding point stay as qualified. What is new is host logic that can be tested bit for bit on CPU.
- **It is not the ceiling.** F3 caps regrouping: half of every full job is spent decoding the same expert again. Only decoding an expert once per call removes that, which is (A). So (A)'s core follows as v2f on the eager node v2e brings.
- **(B) as written is out.** The routing tables sit in shared memory, which is full (F3). A larger launch means moving them to global memory in a kernel whose comments record that removing two dead lines changes nvcc's schedule. That is a new kernel with a new soak, not an extension.
- **Why an eager node, and why it is acceptable.** A captured graph cannot size work from data, and a static worst case (8 local routes per token) would need 8x the launches. SGLang already breaks its prefill graph for attention and for DeepEP (F7), so the pattern is the framework's own. The cost is one host sync per MoE layer per large call (CLAIMED 0.1-0.2 ms of GPU idle per layer, about 1 % of a 16,384-token forward).
- **The merge's 1.6x bar** was set for a lever expected to give 2x. For this patch I set a two-part bar (section 4.3): 1.6x on uniform routing and 1.25x on the skewed set. At 1.25x the first turn still shortens by about 10 % (CLAIMED +6 % score), far above the c16 check spread of 0.3-0.7 %.

---

## 3. Build spec (for Opus)

Base: v2d, `serving/m0e_v2d_20261113/patch.diff` (md5 11cb23e8...). **`csrc/` stays byte-identical**; stage 1 proves it by md5 against v2d.

### 3.1 Files

| file | change |
|---|---|
| `srt/layers/moe/muse_spark_wgs/runner.py` | constants `JOB_TOKENS = 64`, `REGROUP_JOBS_PER_EXPERT = 4`, `REGROUP_MAX_ROWS = 24576`; `regroup_min_tokens(top_k, global_experts)`; `plan_routes()`; `run_regrouped()`; two 384-row launch buffers in `shared_state`; `FastMoe.forward_regrouped()` |
| `srt/layers/moe/muse_spark_wgs/finalize.py` (new) | Triton kernel `_route_norm_weighted_sum_kernel` and its wrapper |
| `srt/layers/moe/muse_spark_wgs/selftest.py`, `admission.py` | one loose regroup-vs-loop check per process and build; `log_summary()`; summary text |
| `srt/layers/muse_spark/muse_spark_fp4_moe.py` | `_fast_moe_eligible` attribute; `_takes_large_call_node()`; `_large_call_node` (eager node with capture stub); dispatch in `_forward_marlin` |
| `srt/layers/muse_spark/muse_spark_nvfp4_moe.py` | store `layer._fast_moe_eligible = eligible` (the value v2d already computes) |
| `srt/models/muse_spark.py` | `log_startup_summary()` on the top-level model: calls `admission.log_summary()` |
| `srt/managers/scheduler.py` | three lines after the post-capture KV sizing block (`:1172-1181`): call the model's optional `log_startup_summary()` |
| `test/` (as v2d) | the tests of section 3.8 |

### 3.2 Dispatch (rank-uniform by construction)

In `MuseSpark1xFp4Experts._forward_marlin`, after `pre_expert_norm`:

```python
if self._takes_large_call_node(hidden_states.shape[0]):
    output = torch.empty((hidden_states.shape[0], self.hidden_size),
                         dtype=hidden_states.dtype, device=hidden_states.device)
    self._large_call_node(hidden_states, topk_scores, topk_ids, post_expert_norm, output)
    return output
# unchanged from here: v2d's chunk loop if self.fast_moe is not None, else stock Marlin
```

Imports as in `ep_moe/layer.py:35-43` (`eager_on_graph`, `is_in_breakable_cuda_graph`, `is_in_tc_piecewise_cuda_graph`) plus `get_is_capture_mode` (`srt/model_executor/runner_utils/capture_mode.py:43`).

`_takes_large_call_node(num_tokens)` is true only if all hold:
1. `self._fast_moe_eligible` (v2d's `_fast_moe_eligible`: the switch and model configuration only);
2. `num_tokens * self.top_k >= REGROUP_JOBS_PER_EXPERT * JOB_TOKENS * self.global_num_experts` (8,192 tokens for Muse EP8);
3. `is_in_breakable_cuda_graph()` or not (`get_is_capture_mode()` or `is_in_tc_piecewise_cuda_graph()`), i.e. a breakable prefill graph or a plain eager forward. Under any other capture the chunk loop runs, as in v2d.

**It must not read `self.fast_moe`, admission results, `_GIVE_UP`, the device, or any tensor value.** Reason: F8. A rank whose layer fell back to stock still takes the break; the node then runs stock inside.

The node mirrors `ep_moe/layer.py:199-228`:

```python
def _large_call_capture_stub(self, hidden_states, topk_scores, topk_ids, post_expert_norm, output) -> None:
    output.zero_()      # capture pass only; warm-up and replay run the real body

def _large_call_impl(self, hidden_states, topk_scores, topk_ids, post_expert_norm, output) -> None:
    if self.fast_moe is not None:
        self.fast_moe.forward_regrouped(hidden_states=hidden_states, topk_ids=topk_ids,
                                        topk_weights=topk_scores, post_expert_norm=post_expert_norm,
                                        out=output)
    else:   # this rank kept stock Marlin for this layer: the stock body, run eagerly
        output.copy_(self._marlin_finalized(hidden_states, topk_scores, topk_ids, post_expert_norm))

_large_call_node = eager_on_graph(capture_stub=_large_call_capture_stub)(_large_call_impl)
```

`_marlin_finalized` is stock's tail of `_forward_marlin` (`:541-561`, expert outputs then the finalize) moved into a helper without change, so the captured stock path and the node share one body.

Notes:
- With no active capture the wrapper calls the body inline, so the same code serves plain eager prefill and the two warm-up forwards of each bucket.
- `forward_regrouped` falls back to the chunk loop inside the node if the process's regroup check failed (3.6). The break count never changes.
- On a GPU where no layer can be admitted (not SM90) an eligible configuration still gets the node, with stock inside. The PR text must say so; `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0` removes it.

### 3.3 Data flow of `run_regrouped(fast, x, ids, tw, out)`

Inputs: `x [M, 4096]` BF16, `ids [M, 8]` global ids, `tw [M, 8]` FP32, `out [M, 4096]` BF16 (written in place).

1. **Count (device), then one sync.** `local = ids - lo`, `is_local = (local >= 0) & (local < 32)`, `cnt = torch.bincount(torch.where(is_local, local, 32).view(-1), minlength=33)[:32]` (static shapes up to here), then `cnt.tolist()`: the one sync. If the total is 0: `out.zero_()`, return.
2. **Fit or split.** `rows_e = 64 * ceil(cnt_e / 64)`, `rows = sum(rows_e)`. If `rows > REGROUP_MAX_ROWS`, split the token range in half and recurse on each half (each half writes its slice of `out`). A range of at most 2,820 tokens always fits, so the depth is at most 3 at 16,384 tokens. Uniform routing at 16,384 fits in one pass (16,384 rows + padding against 24,576).
3. **Plan (device, `plan_routes`).** Keys `local * (8 * M) + entry` for local entries (entry = `t * 8 + slot`), a sentinel above for the others; one `torch.sort`; the first `R` keys are the routes ordered by (expert, token, slot). With `start_e` = prefix sum of `rows_e` and `first_e` = prefix sum of `cnt_e`: `row = start_e + (g - first_e)` for the route at sorted position `g`.
   - `row_token [rows]`: the route's token; padding rows point at token 0.
   - `row_ids [rows, 8]` int32: column 0 = `lo + e` of the row's slot, **also on padding rows**; columns 1-7 = -1.
   - `row_tw [rows, 8]` FP32 zeros (the kernel's own output is not used).
   - `pos [M, 8]` int32: the row of each local (token, slot), -1 otherwise.
   Padding rows are real work for the kernel (a finite x row through the slot's expert) and are never referenced by `pos`. They make every launch's `ybuf` rows equal its input rows, which removes all per-launch bookkeeping. Cost: each expert's last job is padded to 64 tokens, at most 32 partly wasted jobs per pass (CLAIMED about 2 % at 16,384, about 4 % at 8,192).
4. **Launch loop.** For `a` in steps of 384 (`b = min(a + 384, rows)`, a multiple of 64):
   - `torch.index_select(x, 0, row_token[a:b], out=xbuf[: b - a])` (`xbuf`: persistent `[384, 4096]` BF16);
   - `ext.wgs_moe_forward(fast.weights, scratch, xbuf[: b - a], row_ids[a:b], row_tw[a:b], obuf[: b - a], lo, 32, grid)` (`obuf`: persistent `[384, 4096]` BF16, ignored);
   - `Y[a:b].copy_(ybuf[: b - a])`, where `ybuf = scratch[1][_EMAX : _EMAX + 384 * HIDDEN].view(384, HIDDEN)` and `Y = torch.empty((rows_cap, 4096), float32)`.
   Why row order equals `ybuf` order: the kernel sorts a launch's local entries by expert, stable in entry order (`route()`, `wgs_common.cuh`), and rows are already in that order; `wgs_epi_tile<true>` writes row `jst + tk` (`patch.diff:1594-1595`).
5. **Finalize.** `finalize.route_norm_weighted_sum(Y, pos, tw, out, eps)`.

`rows_cap` depends only on M: `min(REGROUP_MAX_ROWS, 384 * ceil(8 * M / 384))`, so the allocator sees one size per bucket.

### 3.4 Numerics contract

- **Per route, unchanged:** `ybuf` holds `bf16(stock_first_round(acc) * gs2) * bf16(1 + w')`, an exact FP32 product, from the same kernel code as v2d. Gate/up, the SiLU product and the down output are rounded to BF16 where stock rounds them.
- **Per token, in the new Triton kernel, in slot order 0..7**, the operations of stock's `_post_expert_norm_weighted_sum_kernel` (`kernels/ops/moe/muse_spark_post_expert_finalize_triton.py:11-63`) with `APPLY_NORM`, weight already applied:
  `var = tl.sum(y * y) / H; yn = y * tl.rsqrt(var + eps); acc += yn * s`; store `acc` as BF16. Same `BLOCK_H`, `num_warps=8`, `num_stages=2`, one program per token. Rows come through `pos` (`q = pos[t, k]`; skip if `q < 0`).
  This is a deliberate change from the kernel's in-launch final pass (`r = w * rsqrtf(ss / H + eps); acc += r * y`): both are FP32 evaluations of the same expression, and stock's order is the reference in this repository.
- **A token without a local route** gets exactly +0, as in the kernel and in stock.
- **Not bit-identical to the chunk loop:** stream-K split points depend on a launch's jobs, so FP32 partial sums group differently. This is the same class of difference v2d already has between widths. It is measured against stock in section 4.4.
- **Determinism:** `torch.sort` on unique keys, index writes without duplicate targets and the slot-ordered kernel make the path bit-repeatable; the soak checks it.
- Lossless rule: no precision, rounding point or work is removed. Padding rows add work.

### 3.5 Memory

| item | size | when |
|---|---|---|
| `xbuf`, `obuf` | 2 x 3.1 MB per device | persistent, allocated with the scratch at load |
| `Y` | 16 KB per row: 403 MB at the 24,576-row cap (DERIVED) | transient inside the node, freed on return |
| sort keys, `pos`, row tensors | under 10 MB at 16,384 tokens | transient |

- Nothing is carved before KV sizing except 6 MB. At replay the transient comes from the allocator's headroom, as stock's eager attention does.
- The two warm-up forwards of the largest bucket run under `GraphPoolPrecarve.measure()` (`runner_utils/pool.py:135-150`), which sizes the pre-carve from reserved-memory growth. `Y` may or may not add to that peak. v2d dropped stock's 3.2 GB of Marlin caches at this point and the prefill graph number moved only from 15.791 to 15.748 GB (MEASURED), so the peak lies elsewhere and no growth is expected (CLAIMED). Worst case the KV pool loses about 0.4 GB (1 %). Stage 4 checks `token_capacity`.
- Rule check: v2d is at -0.1 GB against stock (MEASURED); v2e stays under +1 GB (CLAIMED), limit +2 GB.

### 3.6 Graph capture and startup

- No new build. `finalize.py` compiles at load: admission of the first admitted layer runs a **regroup check**, once per process and build: 1,536 synthetic tokens with mixed local and non-local routes, `run_regrouped` against `run`, on `check_mixed`'s statistic and bound (2^-4). It catches plumbing errors (wrong row map, wrong expert) and compiles the Triton kernel inside the layer deadline.
  - Fail or exception: log a warning, set a process flag; the node then runs the chunk loop. The fast path itself stays on.
- Capture per bucket (`runner_backend/breakable_cuda_graph_backend.py:113-172`): two warm-ups run the real node inline; the capture pass runs the stub. 17 of the 74 buckets (8,192 and up) get 60 more segments each. CLAIMED +5-15 s on v2d's 61 s of prefill capture (MEASURED).
- The node allocates nothing from the graph pool and borrows nothing (`graph_pool_replay_scope` is unaffected).
- `_check_serving_mode` is unchanged: one forward lane per device still holds.

### 3.7 The summary line

- `admission.log_summary()` logs the ledger line once more. Text without the rank (the log prefix has it, and identical lines collapse in the judge's log):
  `[fast-moe] 60 experts layers: 60 fast, 0 stock Marlin (reasons: none); calls of 8192 tokens or more regroup routes by expert: on`
- Called from `scheduler.py` right after the post-capture KV sizing block through an optional model method. In v2d's judge log that point is 80-105 lines before the first request, inside the 204 kept lines with about 100 lines of slack on each side (DERIVED from F11). The end of `init_cuda_graphs` would be only about 10 lines inside the window.
- The line at load stays as it is.

### 3.8 Tests (stage 1; every one must exit 0)

| # | test | where |
|---|---|---|
| T1 | `plan_routes` invariants on uniform, skewed, hot, empty, one-route and all-local routing, M from 1 to 16,384: every local (token, slot) appears once; rows sorted by expert; slots of 64; `pos` correct; padding rows carry the slot's expert; the split bounds rows by the cap and terminates | CPU |
| T2 | the whole `run_regrouped` pipeline with a stand-in launch function (exact, order-independent per-route arithmetic that also writes the `ybuf` rows): result equals the direct per-token formula bit for bit, including calls that split | CPU |
| T3 | the finalize kernel equals stock's kernel bit for bit on the equivalent dense input; rows with `pos = -1` give +0 | local GPU through `dev/gpurun` |
| T4 | predicate audit: `_takes_large_call_node` reads only configuration, the switch, the shape and the capture mode (AST and attribute audit, as v2c's J12); break counts are equal for an admitted and a fallen-back layer | CPU |
| T5 | the node inside a real `BreakableCUDAGraphCapture` with the stand-in launch: one break per call, the stub in the capture pass, replays with fresh inputs equal the eager result; a non-breakable capture takes the chunk loop | local GPU |
| T6 | couplings parsed from `csrc`: `JOB_TOKENS == FT_T`, `CHUNK_TOKENS == MMAX`, the `ybuf` offset equals `EMAX`; `csrc` md5s equal v2d's | CPU |
| T7 | all v2d tests, `check_patch.py`, `make_tree.sh` | CPU |
| T8 | negative controls: T2 fails with a shifted `pos`, a skipped `ybuf` copy and a swapped expert slot | CPU |

T1, T2 and T8 run on CPU: the launch function and the finalize are injected, with a torch reference of the finalize standing in for the Triton kernel (T3 covers the kernel itself).
Local GPU tests cannot run the WGS kernel (sm_90a). The kernel's behaviour under this launch pattern is first seen on the H200.

### 3.9 Review focus

- F8: can any rank take a different number of breaks? (configuration, switch, shape, mode: nothing else)
- Row order = `ybuf` order, for full and for last partial launches.
- No path where a failed regroup check or a stock layer skips the node.
- The 2^-4 check bound is a plumbing bound, not an agreement claim.

---

## 4. The H200 start

One start, one VM session, sealed under `h200/spec/RUN_TEMPLATE.md` on the v25 harness, unchanged except for the new stage 3 parts. Expected about 25 GPU-min (CLAIMED), cap 45. Stages 2b and 3 need Yannic's GO as always.

### 4.1 Order

1. Stage 2b on the tiny model (stock, stock, patched), as for v2d. It shows the patch loads, captures and serves on the stock path. It does **not** exercise the node (F10).
2. Stage 3 as for v2d: 20 held-out (layer, rank) items, planted kernel defects. Expected identical to v2d, since kernel and banks are.
3. Stage 3 extension (4.4-4.6) and the microbenchmark (4.3), on real weights.

### 4.2 Inputs

- 8 of the held-out items, including all sampled ranks of layer 59 and one early layer.
- Shapes: T = 753, 3,012, 4,096, 6,144, 8,192, 8,704, 12,288, 16,384 (the brief's three, the threshold and its neighbours).
- Three routing sets, global ids with the rank's 32 experts local:
  - **U** uniform top-8 over 256 experts (about one local route per token);
  - **S** skewed, with the per-expert route counts measured for the prefill board's judge-like routing (`problems/prefill_layer/NOTES.md:322-325`: at 16,384 about 22.5 k local routes, 11,059 / 3,799 / 3,496 / 1,748 / 1,004 / ...), scaled to T;
  - **R** the real router weights of the item's layer on the proxy activations (report only: proxy activations are not real ones).
- Arms: **L** v2d's chunk loop (`runner.run`), **G** regrouping, **M** stock Marlin from the stock tree.

### 4.3 Speed (clean, unprofiled; A/A arm L vs L; balanced order; flat-clock gate; a separate nsys pass on L and G)

- L and M are timed as CUDA-graph replays. G is timed as a replay of a real `BreakableCUDAGraphCapture` (two captured copies around the node) and also eagerly with a sync on each side.
- Decision ratio `s(T, set) = median L / median G`.

| rule | condition |
|---|---|
| S1 GO | `s(16384, U) >= 1.60` and `s(16384, S) >= 1.25` |
| S2 no jump at the threshold | `s >= 0.97` at T = 8,192, 8,704, 12,288 and 16,384 on U, S and R |
| S3 dispatch | at T = 753, 3,012, 4,096 and 6,144 the patched module takes the chunk loop (launch counts) |
| S-STOP | `s(16384, U) < 1.30`, or `s(16384, S) < 1.10`, or S2 fails |
| between GO and STOP | to Yannic with the table; no check until he decides |

- Report M at every shape. `M(16384)` is the missing input of the headroom round (v2d's and stock's prefill MoE time on this image).
- Time G directly at the shapes below 8,192 as well (report only). The report states the measured crossover per routing set next to the rule's 8,192.
- Report per launch: jobs, kernel time, the copy, the sync wait, sort and finalize, from the nsys pass, as the per-operation table and lane diagram the timing rule asks for.

### 4.4 Numerics against stock (per item, T = 8,192 and 16,384, sets U and S)

`d(a, b)` = relative L2 of a against b over the whole output (FP64); `rowmax` = the largest per-token value.

| rule | condition |
|---|---|
| N1 same distance to stock as the loop | `d(G, M) <= 1.25 * d(L, M)` and `rowmax(G, M) <= 1.5 * rowmax(L, M)`, every case |
| N2 plumbing | `d(G, L) <= 2.5 * d(L, M)`, every case |
| N3 planted defects | a shifted `pos`, one skipped `ybuf` copy and one swapped expert slot each give `d(G, L) >= 25 * d(L, M)` |
| N4 | no nonfinite value; tokens without a local route are exactly +0 |
| N5 load-time check | the regroup check function, run on every item, passes with its statistic at most half the bound |

Stock's own A/A (`d(M, M')`) and bit shares are report only. N1 ties v2e to the one thing known about agreement: v2d's distance to stock passes the judge.

### 4.5 The eager node in a real breakable graph

- B1: capture `[captured op -> node -> captured op]` with SGLang's `BreakableCUDAGraphCapture` on the shared pool and capture stream, at T = 8,192 and 16,384: 2 segments, 1 break; 200 replays over 3 alternating inputs, each bit-identical to the eager node on the same input.
- B2: the same with a layer forced to stock inside the node: output bit-identical to stock's eager result.

### 4.6 Soak and memory

- K1: 2,000 queued regrouped calls at 8,192 and 300 at 16,384 (set U), every output bit-identical to the first synced call. This is the replay-race check for the new launch pattern (about 45 back-to-back launches with a read of `ybuf` between).
- K2: all-local routing (8 local routes per token) at 16,384: completes through the split, output within N2 of the loop.
- M1: `max_memory_allocated` growth of one regrouped call at 16,384 is at most 450 MB on U and on all-local routing.

Any failed rule in 4.4-4.6 is a stage 3 FAIL for this md5. It goes to Yannic as written.

---

## 5. Stage 4 (`okc serve check --users 16`) and the scored run

`STAGES.md`'s four conditions, plus for v2e:

| rule | condition | basis |
|---|---|---|
| C1 | `at_stock_point >= 1.16` | v2d 1.119 (MEASURED); +4 % is far above the c16 spread |
| C2 | `ttft_first_p90 <= 0.95` x stock and no `ttft_over` key | v2d 1.01 (MEASURED); the lever acts on the first turn |
| C3 | `token_capacity >= 1,936,000` and GPU memory at most +1.0 GB over stock | v2d 1,976,310 and -0.1 GB (MEASURED) |
| C4 | the kept log shows the `[fast-moe]` summary of all 8 ranks | F11 |
| C5 | report prefill KL and top-1 next to v2d's 0.055 and 0.84 | bound 0.11, floor 0.62 |

- C1-C3 all met: scored run with Yannic's OK and the two reviews.
- C2 above 0.97: the path did not engage or gave nothing. No scored run; read the summary line first.
- Correctness failed: v2e is dropped (section 7).

---

## 6. Risks

| # | risk | size | answer |
|---|---|---|---|
| R1 | The eager node first runs in a real server at stage 4 (F10). A capture hang or crash costs a check and about 15 h. | the largest | the ep_moe pattern copied exactly; rank-uniform predicate (T4); B1/B2 on the H200; T5 locally |
| R2 | Real routing is skewed and the gain is near 1.3x. | likely enough to plan for | S1 uses the skewed set; stage 4's first-turn TTFT shows it; v2f is the answer, not more regrouping |
| R3 | Break counts differ between ranks and capture deadlocks (F8). | fatal if it happens | by construction; reviewers check 3.2 |
| R4 | `Y` raises the pre-carved graph pool and the KV pool loses about 1 %. | small | C3 |
| R5 | Host sync per MoE layer blocks the forward thread; GPU idle about 0.1-0.2 ms per layer (CLAIMED). | about 1 % of a 16,384-token forward | measured in 4.3 (replay against eager) |
| R6 | 17 buckets x 60 more graph segments under `SGLANG_ENABLE_CUDA_GRAPH_DEDUP`: startup time and behaviour not measured before stage 4. | unknown, probably seconds | `startup_s` in the check result |
| R7 | The kernel under about 45 back-to-back launches with a scratch read between has never run. | low: the job shape (64 tokens of one expert) is one the soak covered, the six-expert mix is not | K1 |
| R8 | PR quality: a host sync in a forward; the runner reads the kernel's scratch layout; a node with stock inside on GPUs that can never admit a layer. | medium | documented couplings with test T6; the PR text states the eager-node precedent and the off switch |
| R9 | The finalize's operation order differs from the kernel's in-launch pass. | low | it equals stock's (T3); N1 |
| R10 | The threshold of 8,192 is conservative: if the measured crossover is far lower, calls of 1,000-8,191 tokens stay on the slower loop. | low (CLAIMED under 0.3 % of the score) | the report states the crossover; lowering it is v2f material |
| R11 | Timeline: any FIX FIRST round or a lost start moves the check past Nov 16. | medium | the stop rule's dates |

The board's align race (`problems/prefill_layer/NOTES.md:213-216`) does not apply: there is no new CUDA and no kernel that counts and clears in one pass; the plan uses `torch.sort` and index writes with unique targets.

---

## 7. Stop rule: drop v2e and keep v2d when

1. **Build:** stage 1 has not passed by Nov 15, 12:00 UTC, or a review finding tagged "can change a stage verdict, the score or rules compliance" needs a redesign of the node. Two FIX FIRST rounds on the same point come back to me, per the review-gate rule.
2. **H200:** S-STOP, or any rule of 4.4-4.6 fails, or stage 2b / 3 fails. No re-run to turn it into a pass. Between GO and STOP is Yannic's call.
3. **Stage 4:** correctness fails, a `ttft_over` appears, the server does not start, or C1 is missed. One retry only for a failure the judge attributes to its own infrastructure. A patch fix means a new md5 and all stages again; do that only if its stage 4 can still be queued by Nov 17, 18:00 UTC.
4. **Clock:** no stage 4 pass of a v2e md5 by Nov 18, 18:00 UTC. The last scored runs are then v2d's.

v2d stays the scored patch throughout; nothing in v2e's path touches it.

---

## 8. After v2e: v2f (outline only, for the next decision)

- If stage 4 shows first-turn TTFT near 0.75x, routing is close to uniform and regrouping has taken most of what (A) would. v2f then goes to the other levers of the merge.
- If it shows 0.85-0.92x, routing is skewed and the remaining cost is repeated decoding of hot experts (F3). v2f = inside the same node, experts above a route threshold are decoded once per call from the bank into a BF16 scratch and multiplied with a BF16 GEMM; the rest stay on regrouped WGS. Open points to settle then: an exact bank-layout decoder (F9), whether a library GEMM reproduces Marlin's first rounding when weights carry Marlin's 2^-119 scale (testable locally first), about 1 GB of transient memory, and a real-weight qualification of that arithmetic. Any probe for it on the H200 belongs in a separate report-only job, not in v2e's gating job.

---

## 9. What I did not verify

- Any speed number of regrouping: no GPU was used. F2 rests on upstream's cost tables.
- The eager-node mechanics (F7, F8, section 3.2): read from source at `297e54fd`, not run. In particular that the breakable flag is set during the warm-up forwards (`breakable_cuda_graph_backend.py:100-111`) and that a stub returning `None` replays cleanly, as it does for `ep_moe`.
- The real EP8 routing skew, and the split of first-turn time on the judge node.
- That `Y` leaves the graph pool pre-carve unchanged (3.5).
- Triton 3.8.0's code for the new kernel; T3 covers it locally, the load-time check on the H200.
- The exact rule by which the judge shortens the log (F11 is read from one log).
