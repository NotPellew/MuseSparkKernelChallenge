<!-- Draft, 2026-11-16, for patch md5 b74ab50871dffaa5ac1d7f9aef3d05f4 (serving/m0e_v2g_20261116/patch.diff, base SGLang
297e54fd = v0.5.23). Not submitted. Not part of the patch. -->

## Motivation

On SM90 with `--moe-runner-backend marlin`, Muse Spark Open's NVFP4 routed experts run on stock Marlin, followed by a
separate post-expert norm and top-8 weighted sum (`layers/muse_spark/muse_spark_fp4_moe.py`, the Triton finalize in
`kernels/ops/moe/muse_spark_post_expert_finalize_triton.py`).

This PR adds a fused path for one EP rank (32 local experts): an SM90 WGMMA NVFP4 W4A16 kernel that runs GEMM1, SiLU,
GEMM2, the weight-first post-expert norm and the top-8 weighted sum in one cooperative launch.
- **Numerics:** the same precision as stock at every step. BF16 x BF16 products accumulate in FP32; completed gate/up,
  SiLU-product and down outputs are rounded to BF16 where Marlin rounds them (including Marlin's first rounding at its
  own accumulator scale); the norm, the route weights and the slot sum stay FP32 with one final BF16 rounding. The SiLU
  uses the same fast exp / divide approximations that stock's `silu_and_mul` gets from `--use_fast_math`. What differs
  is FP32 summation order (the K permutation inside a stage, the stream-K split and its fixed-order merge) and one FP32
  multiply's association in the finalize. Outputs are therefore close to stock, not bitwise equal.
- **Lossless weights:** the codes and FP8 block scales are only permuted into one bank per layer, never requantized. An
  independent inverse proves the repack byte-exact at load and again after the load-time checks.
- **Load-time checks:** every layer is checked against an FP64 reference before it uses the fused path. A layer that
  fails keeps stock Marlin.
- **Large calls (prefill):** at 8,192 tokens or more the same kernel runs on this rank's routes regrouped by expert,
  as one eager node of SGLang's breakable prefill graph (below). Every job then carries 64 tokens of one expert, so an
  expert's weights stream once per 64 routes instead of once per 384-token chunk.
- **Row-sharded projections (prefill):** in TP prefill passes of 4,096 tokens or more, the MoE's pooler and unpooler
  (the two replicated `[*, 8192] <-> [*, 4096]` projections around the experts) run once per token row instead of on
  every rank (below).

## Modifications

- **`srt/layers/moe/muse_spark_wgs/`, a new package:**
  - `csrc/`: the kernel in four `.cuh` / `.cu` parts plus the C++ declaration (`wgs_api.h`). `build.py` joins them into
    one source and compiles it with torch's `load_inline`.
  - `build.py`: source assembly; one define tuple per layer scale format (LUT, PRMT, SC6); the build runs in a child
    process under a 1,200-s deadline, then the module is imported; extension names carry a hash of the CUDA text.
  - `packing.py`: the bank layout and its independent inverse. The inverse proves the repack is a lossless bijection of
    the native bytes; it does not prove the GPU reads that layout correctly (only the arithmetic checks test that).
  - `runner.py`: the forward, in chunks of at most 384 tokens on a shared scratch. It refuses to run if the layer's bank
    buffers were replaced after admission (a device move or offload is not supported). For large calls,
    `run_regrouped` (below).
  - `finalize.py`: the per-token sum of a regrouped call, a Triton kernel with the operations of stock's finalize.
  - `selftest.py`: the load-time checks (below). `admission.py`: preconditions, the fault policy, orchestration, and one
    summary log line per rank, repeated after graph capture and KV sizing with the large-call state.
- **`srt/layers/muse_spark/muse_spark_nvfp4_moe.py`:** the Marlin branch tries the fused path first (an import or
  preparation failure keeps stock; detected damage stops loading); the online-update rule below.
- **`srt/layers/muse_spark/muse_spark_fp4_moe.py`:** `fast_moe` dispatch in `_forward_marlin`, a count of Marlin
  experts layers for the summary line, and the large-call node (`_takes_large_call_node`, `_large_call_node`; stock's
  tail of `_forward_marlin` moved unchanged into `_marlin_finalized`, which the node also runs).
- **`srt/models/muse_spark.py`:** `log_startup_summary()` on the model, which repeats the summary line.
- **`srt/managers/scheduler.py`:** after the post-capture KV sizing block, three lines call the model's optional
  `log_startup_summary()`.
- **`srt/environ.py`:** `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE` (default on; `0` disables the path) and
  `SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ` (default on; `0` keeps stock's projections).
- **`srt/layers/layernorm_sp.py`:** `shard_token_rows`, `all_gather_token_rows`, `reduce_scatter_token_rows` (and
  `_group_size_rank`), backported byte for byte from upstream main `48e35583` (`layers/layernorm_sp.py:136-190`, Apache-2.0,
  same project), plus `import torch.distributed as dist`. Nothing else in the file changes.
- **`srt/models/muse_spark.py` (row-sharded projections):** `_ROW_SHARD_MIN_TOKENS = 4096`; `MuseSpark1xMoE`'s
  configuration flag `_row_shard_projections`, the gate `_runs_row_sharded`, the sharded branches in `_forward_experts`
  (pooler) and `_reduce_and_unpool` (unpooler), `_row_shard_gemm` (the shard GEMM with FP32 reductions), and one
  `[row-shard]` startup line per rank.

**Where it runs.** CUDA only, compute capability 9.0 (ROCm reports gfx90a as 9.0 too and is refused before any
attempt), Muse Spark's NVFP4 experts at their native shapes, EP with a contiguous expert block per rank, and no server
mode that can run two MoE forwards at once (two-batch overlap, single-batch overlap, PD multiplexing). Everything else,
including Blackwell's TRT-LLM path, other models and other quantization methods, is untouched.

**One build per scale format.** The same compiled kernel serves every token count. Two schedule heuristics are kept
from the upstream kernel this code derives from (`keell0renz/muse-open-kernel-challenge`, `kernels/muse_moe_w4a16.py`
at commit 34352903): weight-ring pacing at `p.M <= 64` tokens, and per-stage cost tables that decide where stream-K
splits the work, which upstream fitted at 96..256 tokens per launch. Both are copied unchanged and are not refitted
here. They change the schedule and the FP32 grouping, never which work is done.

**Large calls: routes regrouped by expert, as an eager graph node.**
- **Why:** the chunk loop launches `ceil(M / 384)` times and each launch streams every expert it touches, so a
  16,384-token prefill streams each local expert's weights about 43 times. Regrouped, a launch of 384 rows holds six
  slots of 64 rows of one expert each, so every job is a full 64-token job (the kernel's largest) and an expert's
  weights stream once per 64 of its routes.
- **Data flow (`run_regrouped`):** count the routes per local expert (one host sync per pass); sort this rank's
  (token, slot) routes by (expert, token, slot) (`plan_routes`) into rows padded to whole 64-row slots, padding rows
  running token 0 through their slot's expert; launch the unchanged kernel on 384 rows at a time, one route per row in
  slot 0 with route weight 0; keep each launch's per-route FP32 rows from the kernel's `ybuf` scratch
  (`copy_route_rows`), which the kernel writes in its own expert-sorted entry order, here the row order; then sum per
  token in slot order (`finalize.route_norm_weighted_sum`). A pass holds at most 24,576 rows (403 MB of FP32 route
  rows, transient); a larger call is split in half until it fits.
- **Numerics:** per route the same kernel arithmetic and BF16 rounding points as the chunk loop. The per-token sum
  uses stock's finalize operations (`_post_expert_norm_weighted_sum_kernel`: weight-first norm, then the weighted sum
  in slot order); the kernel's in-launch sum is an FP32 evaluation of the same expression in another order. Not
  bit-identical to the chunk loop: stream-K splits differ with the job mix.
- **When:** `_takes_large_call_node` is true for an eligible layer (the fast MoE's switch and model configuration, the
  same fact the update policy uses) when `tokens x top_k >= 4 x 64 x global experts` (8,192 tokens for Muse at EP8),
  inside a breakable prefill graph or a plain eager forward. Under any other capture the chunk loop runs.
- **Why a graph node, and why rank-uniform:** the plan sizes work from the routing, which a captured graph cannot do.
  SGLang already breaks its prefill graph for attention and the EP MoE's all-to-all; this node copies the all-to-all's
  pattern (`eager_on_graph` with a capture stub, `ep_moe/layer.py`). Every break synchronizes all ranks during
  capture, so the predicate reads only the switch, the model configuration, the token count and the capture mode,
  never whether this rank's layer was admitted: a rank whose layer kept stock Marlin still takes the node and runs
  stock inside it. On a GPU where no layer can be admitted (not SM90), an eligible configuration therefore still gets
  the node, with stock inside; `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0` removes it.
- **Load-time check:** on the first admitted layer of each build, `run_regrouped` is compared with the chunk loop on
  1,536 mixed-route tokens (the mixed check's statistic and bound, a plumbing check). It also compiles the Triton
  kernel inside the layer deadline. A failure or error keeps the fast path and turns regrouping off for the process:
  large calls then run the chunk loop inside their node, and the summary line says so.
- **Memory:** two persistent 384-row launch buffers per device (6 MiB); the per-pass route rows, sort keys and row
  maps are transient (about 0.4 GB at 16,384 tokens).
- **Summary line**, logged after graph capture and KV sizing, without the rank (the log prefix has it), for example:
  `[fast-moe] 60 experts layers: 60 fast, 0 stock Marlin (reasons: none); calls of 8192 tokens or more regroup routes by expert: on`

**Row-sharded projections in prefill.**
- **What:** stock computes the pooler (`[T, 8192] -> [T, 4096]`) and the unpooler (`[T, 4096] -> [T, 8192]`) on every
  TP rank for all T rows, after an all-reduce of the expert outputs. In an EXTEND pass of 4,096 tokens or more, each
  rank now pools its T/8 rows and all-gathers `[T, 4096]`; the experts run exactly as before (every rank sees every
  token); the expert all-reduce becomes a reduce-scatter by rows; each rank unpools its T/8 rows and all-gathers
  `[T, 8192]` before the MoE returns. Everything outside the MoE (the FFN boundary, residual, decode, verify, the
  drafter) is unchanged, and the MoE still returns the full replicated `[T, 8192]`.
- **Lossless reading:** no row's work is skipped and no precision changes; only the 8-fold replication of the two GEMMs
  goes, as upstream's sequence-parallel prefill does. Each row is computed once, by one rank, with the same weights and
  `bf16_gemm_dispatch`; the gathers copy bytes, so all ranks hold identical tensors. Differences from stock are of the
  kind stock already has between batch shapes: the BF16 order of the cross-rank expert sum (NCCL picks it for the
  all-reduce too), and cuBLAS's choice of algorithm for T/8 rows instead of T (with PyTorch's default reduced-precision
  BF16 reduction, cuBLAS may pick split-K with BF16 partial sums for some row counts). Where the shard GEMMs reach
  cuBLAS, they disallow its reduced-precision reduction: `_row_shard_gemm` saves PyTorch's two-field BF16 policy
  (reduced precision, split-K), runs the GEMM with (False, the caller's split-K) and restores both fields exactly, also
  after an exception. The shard's reductions are then in FP32, as the replicated GEMM's are; measured bit-identical to
  the replicated GEMM at all 25 sizes on an RTX 5070 Ti (sm_120), also under CUDA-graph capture and replay. Split-K
  with FP32 reductions stays allowed, so another GPU may differ from the replicated rows by FP32 summation order, at
  full precision. On Blackwell the shard GEMMs take the CuTe-DSL route at T/8 rows, as upstream's SP prefill does; the
  PyTorch flag does not reach those kernels. NCCL may also choose another algorithm for the reduce-scatter than for
  stock's all-reduce, which changes the expert sum's BF16 order the way stock's own size-dependent choices do.
- **Gate:** `forward_mode == EXTEND`, at least 4,096 tokens, BF16, TP > 1 with expert TP 1, a pooler present, no SP, not
  under `torch.compile`; read only from values every rank shares. Unlike the fused experts (CUDA SM90 only), this path
  runs on every non-CPU device. Below 4,096 tokens the expert reduction stays on the
  custom all-reduce or stock's NCCL all-reduce. Under the breakable prefill graph the choice is fixed per captured
  bucket; the three collectives are captured as graph nodes through `GroupCoordinator`, where stock's all-reduce is.
- **Memory:** at most 64 MiB of shard buffers at 16,384 tokens (measured graph pool: +16 MiB on a local GPU).
- **Startup line,** one per rank, e.g. `[row-shard] MoE pooler and unpooler on token-row shards for prefill passes of
  4096 tokens or more: on (60 layers, TP8, taken at 25 sizes from 4096 to 16384 tokens)`, or `off (<reason>)`.
- **Attribution:** the three row helpers are upstream main's (`48e35583`), backported unchanged.

**Weight lifecycle and online weight updates.**
- The banks, the derived global scales and the norm weight are non-persistent buffers of the experts layer. The
  checkpoint-layout parameters are freed after packing, as stock frees them after its Marlin repack. GPU memory per
  GPU: one shared scratch of 164,685,344 B; SC6 banks are 25,165,824 B per layer smaller than Marlin's repack, other
  formats the same size (source arithmetic, not a measured whole-server figure).
- **Allocator placement.** SGLang counts weight memory as the drop in the device's free memory across the load, after
  `torch.cuda.empty_cache()`, and sizes the KV pool from the same reading. PyTorch's caching allocator carves a new
  tensor out of the smallest cached block that fits and keeps the rest of that block reserved for as long as the
  tensor lives. A layer's down bank (280 MiB) fits the previous layer's freed 512 MiB gate/up code block, so without
  care each layer strands 232 MiB. This PR therefore:
  - allocates what a layer keeps (its two banks and, once per device, the scratch) first, on an emptied cache, before
    any packing or self-test temporary;
  - calls `torch.cuda.empty_cache()` once after a layer's checkpoint tensors are freed, and once on a rejected layer
    before the stock repack.
  The bank bytes, `verify_banks` and the kernel are unchanged.
  - **Measured on a local GPU** (4 real-shape layers through this hook and admission, the kernel stubbed): 3.9 MiB
    reserved but unallocated after the load, against 796.9 MiB with the previous placement. The free-memory drop is
    66 MiB against 858 MiB, with 61 MiB of tensors. Hook time per layer is unchanged: 1.372 s against 1.369 s.
  - Not yet measured on the full 60-layer load.
- **Online weight updates: one policy for every rank, from the switch and the model configuration only.** SGLang
  requires such refusals to be rank-uniform (`_unsupported_derived_weight_cache_error`, `weight_updater.py`). Admission
  is per rank (the GPU, a self-test, build, import or EP-context read can differ between ranks), and SGLang does not
  agree on one GPU architecture across ranks before load. So the policy reads none of that:
  - `_fast_moe_eligible`: the switch, the NVFP4 group size and the layer's configured geometry and EP size (gated,
    BF16, 32 local experts of at least 64, 4096 / 4096, top-8). No device, build, tensor, runtime-context or
    admission fact;
  - an eligible layer gets `_derived_weight_cache_error` before admission, on every rank and every GPU, and nothing
    later changes it;
  - admission alone checks the device (CUDA, not ROCm, SM90) and everything else; a fused layer the policy calls
    ineligible fails loading;
  - `restore_weights_before_loading` refuses on a marked layer and runs stock's restore on any other (this also covers
    update sessions: `begin_weight_update` restores without asking the update guard).
  **The cost, by design:** with the switch on, Muse Spark NVFP4 at EP8 refuses online updates on every GPU, also where
  nothing can run fused (non-SM90 CUDA, ROCm) and under two-batch overlap, single-batch overlap or PD multiplexing;
  `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0` allows them. Setups the policy does not cover (EP1, other shapes, switch off)
  keep stock's update behaviour exactly. Stock's own Marlin path frees the checkpoint-layout names after its repack,
  so loading checkpoint-named expert weights into a Marlin layer fails in stock too; re-admitting fused layers after
  an update would add a lifecycle the stock Marlin path does not have, so this PR refuses instead.

**Load-time checks, per layer** (details in the design note):
- preconditions (above); the inverse repack, before and after the kernel runs;
- a norm known answer against stock's own finalize (the Triton kernel);
- exact zeros for rows without local routes, at T = 8 and T = 40;
- per-expert block gates on a 1,024-token isolation batch (signed bias and excess against an FP64 reference), run as
  32 runner calls of one expert's 32 rows and as one call (384 + 384 + 256), both with the bounds (0.130, 2.70e-3);
- once per build and process, a loose mixed-route check: T = 784 (384 + 384 + 16), rows with 0 to 3 local routes, and a
  threshold of 2^-4. A failed check is never repeated: later layers of that build keep stock, with the reason.

**Faults:** a failed check keeps stock for that layer; a build or load failure or the startup deadline keeps every later
layer stock; detected memory damage, or a CUDA error raised as `torch.AcceleratorError`, stops loading; a device hang
during load exits the process after the deadline plus 300 s. The kernel's waits have no timeout: the cooperative launch
guarantees that every CTA is resident, and a hang after load is bounded by SGLang's `--watchdog-timeout`.

**License:** the derived files carry Apache-2.0 derivation notices pointing at the package's `__init__.py`, which names
the upstream file and commit, states the changes, and keeps the upstream NOTICE's attribution notices that pertain to
this code (Apache-2.0 section 4(d) lets a derivative leave out the ones that do not; the others cover upstream kernels
this PR does not contain).

## Accuracy Tests

- **Large calls, outside this diff:** the plan's invariants on uniform, skewed, hot, empty, single-route and all-local
  routing from 1 to 16,384 tokens, including the split; `run_regrouped` with a stand-in kernel equal bit for bit to
  the direct per-token formula, also across splits, and failing when `pos` is shifted, one `ybuf` copy is skipped or
  two slots' experts are swapped; the Triton finalize bit-identical to stock's kernel as stock Marlin calls it; the
  predicate's reads audited (configuration, switch, shape and capture mode only), equal break counts for an admitted
  and a fallen-back layer under SGLang's own `eager_on_graph`, and the node inside a real `BreakableCUDAGraphCapture`
  (replays bit-identical to the eager forward); the kernel's couplings (job size, launch rows, `ybuf` offset) parsed
  from its source. The kernel itself under the regrouped launch pattern runs first on an H200.
- **Row-sharded projections, outside this diff:** the helpers under an 8-rank lockstep stand-in group for every residue
  of T mod 8 (bit-identical to the replicated pipeline, padding rows zero, five planted defects caught); the patched
  forward on 8 lockstep ranks equal bit for bit to stock's path on exact data, and the gate's truth table; capture and
  replay in a real `BreakableCUDAGraphCapture` with a loopback group (three inputs, buckets 4,096 and 8,192, with v2e's
  eager node in between); the sharded GEMM's numerics against the replicated rows on a local GPU (see the gate note
  above). Nothing local runs NCCL with 8 ranks: the first 8-rank run is a serving check.
- **CPU, outside this diff:** 117 fixtures, and a GPU allocation replay. They cover packing round trips and mutants; statistics equal to the
  reference definitions; fault injection and the once-per-build mixed check; the weight lifecycle; online updates
  through SGLang's real update guard on stock-only, mixed and all-fast layer sets and 14 kinds of simulated rank, each
  local failure paired with a healthy rank of the same model, and ranks on different GPU architectures; the ROCm
  refusal; the allocation order (banks before temporaries, the empty_cache calls) and the banks' bytes against the
  previous packer. A CPU dry run with a stand-in kernel checks the load-time launch order. Negative controls (mutants of
  each new rule, and the previous version) must fail them, and do.
- **Where the tests go:** registered tests belong under `test/registered/`, which this change does not touch. A
  companion PR with registered tests is planned (`test/registered/kernels/ops/moe/` and `test/registered/unit/layers/`).
  - Its 141 GPU cases passed on one H200 for the previous version (same compiled kernel), and its corrupted-decode
    negative control failed as intended.
  - Its 72 CPU cases pass on this version in the release image; one stub was added for the earlier scratch allocation,
    and the dispatch test's stand-in gained the two new dispatch helpers.
- **Blind spots of the load-time checks:** an error confined to one row; balanced one-step errors; token widths not run
  at load; anything the kernel and the FP64 reference get wrong in the same way. Listed in `selftest.py`.
- **Real weights, one H200:** not yet run on these bytes. The compiled CUDA and C++ input of this version is
  byte-identical to the previous version's (same sha256, same extension names), and that version passed on the real
  checkpoint: 20 of 20 held-out (layer, EP rank) items took the fused path, 200 of 200 planted block defects and 60 of
  60 mixed-route mutants were caught, clean statistics at most 0.61 of the bounds. This version changes host code only,
  so that run is the closest evidence; it is not a run of these bytes.
- **End-to-end agreement with stock at serving scale:** not measured yet.

## Speed Tests and Profiling

- **Row-sharded projections, pending:** prefill TTFT on 8 ranks; the net depends on NCCL's reduce-scatter and
  all-gather rates against its all-reduce's on the node.
- **Pending:** a full TP8 / EP8 serving run with TTFT at each load, and a startup and memory measurement over 60 layers
  and 8 ranks.
- **Large calls, pending:** the regrouped path against the chunk loop and stock Marlin at 753 to 16,384 tokens on real
  weights, and the crossover against the 8,192-token threshold. The threshold comes from a rule (four full jobs per
  expert on average), not from a fit.
- **Startup per rank:** one cold build of the SC6 library took 53.0 s on one H200 in the v0.5.23 image; admission took
  0.5 to 2.9 s per layer on 20 real-weight items (previous version, same compiled kernel).

## Checklist

- [x] Format code according to pre-commit, for the changed files: ruff (F401, F821, F823, UP037), ruff-format and isort
  pass. codespell reports `ue` (a variable in `csrc/wgs_pipeline.cuh`, three times): renaming it would change the
  compiled CUDA text, so the upstream PR would add `ue` to `.codespellrc`'s `ignore-words-list` (a repository-root
  file). clang-format is disabled in the CUDA bodies by the line `build.py` uses as its header delimiter; it flags
  only the header comments above it.
- [ ] Add unit tests (companion PR; CPU fixtures exist outside the diff).
- [ ] Update documentation.
- [ ] Provide accuracy and speed benchmark results (pending, above).
- [x] Follow the SGLang code style guidance for the new Python: files under 2k lines, keyword arguments, no new
  dataclasses. Deviations: module-level registries for the shared scratch, the build latch, the mixed-check states and
  the summary ledger, the large-call path's process flag. The large-call node syncs with the host once per MoE layer
  and pass (the route counts), as SGLang's other eager prefill nodes do work outside the graph.

**Later work** (each changes GPU code or build inputs, so each needs the GPU checks again):
- remove the layout-preserving unused fields and assignments in the CUDA (kept so the compiled kernel stays identical);
- move the CUDA to `kernels/jit/csrc/muse_spark/` and the build to `sglang.kernels.jit.load_jit`;
- refit the cost tables at serving widths, if measurements call for it.
