# R-S / Sol review: serving M0 and M0b

Written after `date -u`, 2026-11-03 UTC. Scope: the frozen artifacts below, SGLang
`a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f`, the supplied TP8/EP8 judge flags, and the
Rank-A port. Read TASK.md, AGENTS.md, serving/RULES.md, SERVING_PLAN_20261103.md,
PORT_PLAN_moe.md, README.md and MD5SUMS_ALL. This is an independent source/CPU review.

| Artifact | Verdict | Reason |
|---|---|---|
| M0 | **BLOCKED** | B1: parent re-enters the JIT build/lock path outside the child deadline. |
| M0b | **BLOCKED** | Same B1. The additional rounding is confined correctly, with the numerical qualifications below. |

These are source-admission verdicts. Fixing B1 would leave **CLEAN-WITH-RISKS** for
bounded H200 validation, assuming the regenerated patch otherwise retains these
contracts. Neither artifact has native serving, replay-soak, performance or full-model
matching qualification from this review. No additional kernel correctness blocker was
established by inspection.

Evidence labels throughout: **MEASURED(source/CPU)** is inspection or a check run in
this review; **MEASURED(retained)** is a previously recorded result read here, not
rerun; **CLAIMED(arithmetic)** is a calculation from source; **UNKNOWN** is untested.
No git/okc command, VM/box operation, install, compiler launch, GPU execution or child
agent was used. The only repository write is this file. CPU subprocesses and scratch
files were confined to `/tmp`.

## Blocker

### B1 — the bounded build falls through to an unbounded parent JIT (both artifacts)

**MEASURED(source):** `port_tail_m0.py:68-89`, especially **:89**, calls `_ext(defines)`
in the parent after the successful child has exited. The child's `_EXTS` cache does
not populate the parent's cache. M0's generated `_ext` at
`out/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:3147-3171` therefore
calls `load_inline` again. M0b has the identical host logic at **:3160-3184**.
Only `child.communicate()` at `port_tail_m0.py:80` has the deadline. `_BUILT.add()`
does not turn the subsequent parent call into an import-only operation.

**Concrete trigger:** after the child succeeds, another rank/process owns the shared
extension build lock and stalls or dies while holding it; alternatively the parent's
ninja/cache validation itself stalls or needs rebuilding. The parent can wait without
a deadline. It never returns an exception to `prepare_layer`, so the promised stock
fallback is not reached. This matters on the declared multi-rank startup; it is not a
claim that a live H200 startup hang was observed.

**Cheapest proof, MEASURED(CPU):** executing the real `_build_module` AST with an inert
successful child and a bounded blocking stand-in for the parent `_ext` allows the
parent call to exceed `_BUILD_TIMEOUT_S`. See
`/tmp/rs_m0_review_ukg2ldof/deadline_proof.py` and `.log`. The installed local PyTorch
source also confirms the mechanism: `.venv/lib/python3.12/site-packages/torch/utils/`
`cpp_extension.py:2234-2286` acquires a `FileBaton`, may enter ninja, or calls
`baton.wait()`; `file_baton.py:48-62` has no termination deadline. The exact image
dependency was not executed here; the unchecked parent JIT call is directly present
in both frozen artifacts regardless.

**Concrete fix:** have the bounded child return the exact extension module name and
shared-library path, then perform an **import-only** load in the parent and populate
the normalized `_EXTS` key, including DQ7 and PDL initialization. Do not call
`load_inline`/ninja in the parent. Preserve the child's process-group kill on timeout.
Add an inert test where the child succeeds but the build lock is unavailable before
the parent import; the parent must not consult that lock. Regenerate both artifacts
and manifests and recheck their exact bytes. Increasing the child timeout does not
fix the uncovered parent path.

## Risks and qualifications

1. **Startup is not globally bounded even after B1.**
   `port_tail_m0.py:397-407` launches a native self-test and synchronizes in the server
   process. A GPU hang is not caught by `except Exception`; a fatal CUDA error can
   leave the context unusable for Marlin. Use an external finite startup/batch
   watchdog that fails the process on those failures. The safe per-layer fallback
   claim applies to completed checks and recoverable exceptions, not device hangs.
   Cold multi-rank JIT, FP64 oracle/repack cost across the real model, and startup
   memory peak remain **UNKNOWN**. The child also does not explicitly select the
   parent's device before `_ext` queries capability; on homogeneous H200 hardware
   its architecture is correct, but device-zero context overhead should be checked
   or avoided by passing/selecting the rank device.

2. **One serialized forward lane is a real precondition.**
   `port_tail_m0.py:27-45` keys scratch only by device. It does not enforce rejection
   of concurrent forwards, PDMux or two-batch overlap. The supplied judge flags use
   neither optional mode: pinned `srt/arg_groups/fields/exec_.py:930-936` and
   `fields/disagg.py:170-173` default them off. Ordinary scheduler overlap submits
   forwards under `srt/managers/scheduler.py:4395-4403` on its forward stream; the
   model's router side stream joins before the expert call
   (`srt/models/muse_spark.py:862-875,899-908`). This supports the declared lane,
   not general concurrency safety. Refuse unsupported concurrent modes before
   deleting weights, or provide scratch per execution lane before expanding scope.

3. **M0b is closer to stock; it is not a proof of exact stock arithmetic.**
   The source identity argument for power-of-two rescaling requires the relevant
   rounding to remain in the normal range. Stock explicitly scales BF16 globals by
   `2^119` (`srt/layers/quantization/marlin_utils_fp4.py:47-59`), while WGS uses
   `2^62`. Subnormal/overflow behavior can therefore differ. **MEASURED(CPU)**:
   with an unscaled accumulator `2^-20` and global scale `1`, M0b's scaled
   double-rounding expression returns `2^-20`; the corresponding stock `2^-119`
   rounding model returns zero. This is an arithmetic counterexample, not an
   executed Marlin/WGS observation. See `cpu_checks.py` in the scratch directory.
   It does not violate a BF16 activation boundary or show lower-than-stock
   precision, but disproves unconditional bit-equivalence. Keep near-zero,
   late-layer-scale and real-weight comparisons in the H200 admission battery.

4. **The self-test measures consistency with an oracle, not serving agreement.**
   `port_tail_m0.py:286-320,338-364` uses the variant's own rounding, FP64 intermediate
   arithmetic and a global relative-L2 bound. It does not call stock Marlin and has
   no per-row/max-error acceptance gate. M0's bound cannot reject its known
   single-rounding gap from stock. M0b's tighter bound is a reasonable conservative
   provisional kernel/oracle gate, but its H200 acceptance rate is **UNKNOWN**;
   stock-oracle fixture error does not measure WGS-oracle error. Do not loosen the
   bound just to admit layers. Diagnose accumulation, scale range and actual stock
   differences first. Record which layers are active versus stock so an all-stock
   run cannot be mistaken for a fast-path pass.

5. **The retained compiler matrix does not cover every selectable build.**
   **MEASURED(source/retained):** all retained preflight JSON `flags` include
   `-DOKC_PRMTSC=1`. The generic LUT path selected by non-PRMT scales is absent;
   M0b also lacks a retained Arm-A-off/plain build in this packet. Token identity
   supports inheritance, but does not supply those compile/runtime results.
   Gate every scale regime actually present in real weights, both Arm A states,
   graph transitions and chunk tails. The default-on Arm A's serving benefit is
   **UNKNOWN**, and a board result does not settle its in-chain cost.

## What checked cleanly

### Frozen bytes and patch application

**MEASURED(CPU):** all **54** entries in MD5SUMS_ALL matched, as did the asserted board
source `feadf4d131e9fd2d72dc5813c1e927a2`, generator and tail. I authenticated the pinned
commit and tree objects directly from the read-only object store, without running git;
tree SHA1 is `3707be17130277401c015a167b37829160a98bd1`. Extracted files are under
`/tmp/rs_m0_review_ukg2ldof/base`. Each patch applied to its own scratch copy using
`patch --batch --fuzz=0 -p1`, with no offsets or fuzz, and reproduced every overlay
file byte for byte. Generator regeneration was performed in memory with its base
reader replaced by the authenticated scratch files; all generated outputs matched.

| Variant | Module MD5 — MEASURED | Patch MD5 — MEASURED | Patch bytes — MEASURED |
|---|---|---|---:|
| M0 | `5453ff5a867766b302044c4b38dd9d66` | `aa615b1a2d57be36dd9978613785ce4e` | 208671 |
| M0b | `e90eed55f46c6bc2f66b48912273c6bc` | `ca83947827bc86073e2f8acca684e4ea` | 209695 |

Both `python3 -I serving/tools/check_patch.py <patch>` runs returned CLEAN. Each changes
only the intended source files; longest added line is **MEASURED 367** characters.
All overlay Python syntax compiled in memory. No board/reference import, harness
mutation, model-loader edit or changes to attention, router, drafting or collectives
are introduced by either patch.

### Ownership, graph lifetime and launch state

- `port_tail_m0.py:236-264` allocates only the WGS gate/up and down banks. Inactive
  ABI slots alias those banks. There is one retained layout for each tensor, not
  multiple tuned layouts per layer. Per-expert packing avoids the list-plus-cat
  transient. **CLAIMED(source arithmetic):** plain/SC6 total bank size is
  **864/840 MiB per layer**; shared scratch is **164685344 bytes** per device.
  These are allocation arithmetic, not measured H200 memory peaks.
- The load hook, identical between variants, is
  `out/overlay/python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py:129-145`:
  preparation finishes before attaching `fast_moe` and deleting checkpoint
  parameters. Successful state keeps strong references to the banks, scales and
  norm; `_SHARED` keeps scratch alive. The output and converted inputs use torch
  allocations inside capture, matching SGLang's graph-pool lifetime model
  (`srt/model_executor/runner_backend/full_cuda_graph_backend.py:177-195,204-212`).
- The extension uses the current CUDA stream and a cooperative launch; PDL remains
  off (M0 generated module **:171,3102-3122**). No new NCCL dependency or collective
  is inserted. Co-residency/progress alongside real communication is **UNKNOWN**.
- Launch parity is device-resident: `MF_EXIT` advances once per CTA, modulo twice
  the fixed grid; the opposite parity's expert/route/ready flags are cleared on
  each launch (M0 **:1903-1917,2715-2740**). Split accumulators and their counters
  are consumed/reset at **:2273-2286**. Replays do not capture a Python parity
  value. Under serialized successful launches with a fixed device grid, no
  adapter-specific stale-state path was found. Eager/captured transitions,
  alternating layer weights, mixed builds, empty routes and queued replay still
  require native stress; source identity is not race-freedom evidence.

### EP8 and fallback

The contiguous-block assumption is correct for the pinned source, including loading:
`srt/models/muse_spark.py:536-538` computes local count and `rank * local_count`;
**:627-634** passes the offset to the expert module; **:1451-1454** slices checkpoint
stacks with the same rank range. `srt/layers/muse_spark_fp4_moe.py:174-181` constructs
the exact contiguous expert map, and **:471-474** is stock's global-to-local mapping.
The port verifies that map at `port_tail_m0.py:190-202`, packs local tensor indices,
and subtracts the offset once in routing (M0 **:532-546**). It does not remap twice.
**MEASURED(CPU):** the real `_check_ep` accepted every EP8 rank block and refused an
in-block permutation for each rank.

`prepare_layer` checks device, shapes, group size, dtype, gating, expert TP, EP map,
norm type/epsilon and exact norm gain before committing state. Ordinary build errors,
failed finite/numerical checks and exceptions return `None`; the untouched stock
Marlin repack follows. **MEASURED(CPU, inert dependencies):** refusal, build exception,
numerical miss and launch-exception injection all returned `None` with original
parameter identities and bytes retained. These controls did not launch CUDA and do
not prove recovery from a sticky CUDA error. Once weights are freed, unsupported
forward metadata raises at `port_tail_m0.py:113-123`; there is deliberately no
runtime Marlin fallback. The adapter is not a reversible live-switch mechanism.

### BF16, scales, norms and router

Stock Marlin's BF16 cache and SiLU boundary are explicit in
`srt/layers/muse_spark_fp4_moe.py:500-546,547-574`. Its write epilogue converts the
accumulator to the output dtype before the global-scale BF16 multiply:
`python/sglang/kernels/jit/csrc/gemm/marlin_moe/marlin_template.h:1533-1549`.
The port preserves the gate/up BF16 conversion before SiLU, the BF16 SiLU product,
and the completed down BF16 conversion before the FP32 weight-first norm (M0
**:2193-2215**; M0b **:2196-2228**). M0's single rounding differs from stock, but
does not remove the completed-GEMM BF16 boundary. M0b changes only the extra
epilogue conversions toward stock's normal-range rounding; the dead `OKC_YBF`
branch is unchanged.

Global scales use the gate column and BF16-rounded values
(`port_tail_m0.py:147-156`), matching stock's collapse and Marlin preparation.
`_kernel_norm_weight` requires exactly reconstructible BF16 effective gain
(**:226-233**); no approximate norm gain is silently admitted. The kernel retains
FP32 norm multiplication/reduction and local top-k combine, followed by BF16 output,
matching the boundaries of
`python/sglang/kernels/ops/muse_spark_v12/fused_post_expert_norm_weighted_sum_triton.py:41-60,85-99`.
Reduction/association order still differs. The router and its FP32 input/weights are
untouched, and `srt/models/muse_spark.py:750-760` retains the real reduction before
unpooling. No norm is moved across that collective.

**MEASURED(retained, script-extracted from `tests/out/image_check_m0*.json`):** the
oracle-vs-Marlin nonempty fixture ranges are M0 **5.6623e-3–5.9892e-3**, M0b
**2.2535e-4–5.9556e-4**. Element equality ranges are M0 **28.30–30.28%**, M0b
**96.96–99.63%**. These compare the oracle with Marlin on sm_120, not the native WGS
kernel. Each JSON has **17** nonempty cases, an exact-zero no-local case, and **28**
successful B checks. The README's abbreviated ranges/check count are imprecise;
use the raw JSON. Its FP32/FP64 range describes M0; M0b's retained spot errors are
**1.0323e-4** and **2.6256e-4**. None of these results establish output-token matching.

### Hot path and provenance proofs

`FastMoe.forward -> _run -> _shared/_ext -> okc_run` contains no `.item()`, `.cpu()`,
host synchronization or value-dependent host branch. Conversions/contiguous copies
and output allocation use torch; chunking depends only on shape. `.data_ptr()` checks
alignment, not tensor contents. Startup populates scratch, extension and launch
attributes through the self-test, so those caches are hits during capture/forward.
Env reads occur at layer preparation and the once-per-process Arm A selection,
not in the admitted hot path (`port_tail_m0.py:51-65,126-143`).

**MEASURED(CPU, independently of generator assertions):** C/C++ tokenization retaining
string literals confirms M0 CUDA equals the board CUDA; CPP_SRC is byte-identical.
Selecting M0b's MRND `#else` branches and removing only the guarded default definition
recovers M0 CUDA byte for byte. The extra define defaults off and the serving tail
alone enables it for M0b. **MEASURED(retained):** SC6/plain M0 preflight reports identify
both device entry points as identical to the Arm A build; MRND-off M0b SC6 is identical
to M0. MRND-on reports show the expected conversion-instruction increase without
changed listed barrier/memory instruction counts. I inspected flags and wrapper
source, but did not recompile or independently regenerate SASS. These are device-code
claims for the recorded compiler/configurations, not whole-adapter equivalence.

## What the H200 batch must settle

- Exact repaired-artifact cold build/load, actual resident-CTA/smem checks, graph
  capture and cooperative-launch success next to the real communication streams.
  Include build failure/stale-lock and active/stock path logs; apply a finite
  external watchdog to GPU preparation and startup.
- Real weights/scales and norm eligibility across all NVFP4 layers and EP offsets:
  lossless bank checks, plain/SC6/generic build coverage, active-layer counts,
  per-layer error versus the variant oracle **and actual stock Marlin**, max/row
  errors, near-zero outputs, hot/empty routes and late-layer scale extremes.
- At least **MEASURED(requirement) 2000 queued graph replays** per serving shape
  versus synchronized controls, both Arm A states, multiple different layers on
  shared scratch, alternating graph buckets/builds, fresh input values, and chunk
  tails. Compare outcome/error rates with A/A; do not infer determinism from bits.
- Real startup/repack/oracle time and peak memory across the model, including
  graph pools, scratch, per-expert transients and checkpoint-to-bank overlap.
  The quoted per-bank arithmetic does not prove that startup fits.
- M0 versus M0b versus stock timing under graph replay, Arm A on/off in-chain
  effects, separate profiling and the communication critical path. The claimed
  epilogue cost has not been measured by this reviewer.

A single-H200 shard/full-depth synthetic batch can resolve only its local portions.
Actual TP8/EP8 collective behavior, released target+DFLASH full-model token matching,
acceptance, complete requests and TTFT/throughput require the full node/official
serving check. Stock-self controls must remain separate from candidate agreement.

Review receipts: `/tmp/rs_m0_review.py` (authenticated extraction, patch/hash/generation
checks); `/tmp/rs_m0_review_ukg2ldof/receipt.json`, `cpu_checks.py`,
`cpu_checks_venv.log`, `deadline_proof.py`, `deadline_proof.log`. The system Python
lacked torch; the successful CPU tensor checks used the existing `.venv/bin/python -I`
with `CUDA_VISIBLE_DEVICES=''`. No dependency was installed.
