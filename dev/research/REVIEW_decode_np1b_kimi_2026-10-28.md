# Independent correctness review — decode np1b K6/K7

**Verdict: CLEAN.** No blocker or nit found in the requested np1 → np1b fix. Both inherited findings are real source-level defects, and the generated fix covers their publication paths and zero-job control flow without changing the arithmetic.

Reviewed on 2026-10-28 for Team NotPellew, H200 / sm_90a, CUDA-graph replay. Candidate: `problems/decode_layer/rebase/cand_vj_np1b.py`, MD5 **5e530be356b7a493b1953cf029dce453**. Base: `cand_vj_np1_frozen.py`, MD5 **eb7250df366ed351cb548c64618dfbe0**. Line numbers below refer to the complete np1b Python file, including embedded CUDA.

Scope: critical review of Astra findings 1–2, byte-exact regeneration and diff, K6 PTX and publication coverage, K7 empty-chunk progress, and a scan for other same-kernel generic-global → bulk-async/TMA handoffs. No okc command, candidate edit, kernel launch, or runtime correctness test was performed. The only repository file written is this report. A fresh compile-only check used `dev/gpurun` and `compile_sm90.py`.

## 1. Generation and diff: PASS

I ran the generator functions in memory, without executing their file-writing `__main__` block: `build`, `build_h1b`, the frozen-header replacement, and `build_np1b` from `problems/decode_layer/rebase/make_h1.py:30–358`, `:410–685`, `:698–733`, with the output sequence at `:736–756`.

Both generated strings were byte-identical to the files on disk:

- `cand_vj_np1_frozen.py`: **eb7250df366ed351cb548c64618dfbe0**.
- `cand_vj_np1b.py`: **5e530be356b7a493b1953cf029dce453**.

The complete unified diff has ten hunks. Four are non-functional naming/provenance changes: the header and three extension-name prefixes. The executable delta is exactly:

- K6 macro definition at `cand_vj_np1b.py:5629–5634` and its four invocation sites at `:7934`, `:7991`, `:8053`, and `:8107`.
- K7's one early return at `:8288`.

An AST comparison also found changes only in `_att7`, `_ma_ext`, `bfp__get_ext`, and `MOE_CUDA_SRC`; `ATT7_CUDA_SRC` is byte-identical. The first three changes are extension renaming, while the MoE source delta is K6 + K7. There is no hidden numerical or dispatch change.

## 2. K6 proxy handoff: PASS

### PTX form

`cand_vj_np1b.py:5631` emits `fence.proxy.async.global` for `__CUDA_ARCH__ >= 900`, with a compiler memory clobber. This is the correct state-space-qualified generic ↔ async proxy fence for global activations later consumed by bulk TMA reads. PTX specifies that the async proxy fence orders generic and async proxy accesses, that a state-space qualifier restricts it to that state space, and that its per-thread effect composes with other synchronization; see [PTX fence semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-membar-fence). The fence requires sm_90 or later, matching this build.

The existing release/acquire counters remain necessary and are retained. K6 adds the missing proxy-ordering edge rather than substituting for cross-CTA synchronization.

### xA: every writer and the TMA issuer are covered

- Generic global xA stores occur in both gather implementations at `cand_vj_np1b.py:7967–7974` and `:7982–7987`.
- Every compute thread converges on the new fence at `:7991`, then the NT-thread CTA barrier at `:7992`; only after that barrier does thread 0 publish row counts with `red.release.gpu.global.add.s32` at `:7993–7999`.
- The x-producer acquires `xready` at `:7928`. Its lane 0 executes the consumer fence at `:7934` before `mbarrier.arrive.expect_tx` and the xA `cp.async.bulk` at `:7935–7937`.

Thus each writing thread fences before the barrier that orders its stores before publication, and the actual TMA-issuing thread fences after acquire and before the async-proxy read.

### xB: both release sites are covered

The only xB epilogue store is at `cand_vj_np1b.py:8011–8024`, reached directly from `:8228–8231` or through the split-unit finisher at `:8087–8103`.

- **Direct / `pd.kind == 1` release:** every warpgroup thread executes the fence at `:8053`, then its 128-thread warpgroup barrier at `:8054`, before lane `wt == 0` releases `doneAs` at `:8058`.
- **Split-unit finisher release:** after the finisher's xB stores at `:8092–8103`, every thread executes the second fence at `:8107`, then the warpgroup barrier at `:8108`, before the second `doneAs` release at `:8109`.

Non-finishing split shares do not publish `doneAs`; the first fence/barrier still preserves their fixup protocol. Phase-B instantiations do not write xB and correctly omit these fences with `if (!PB)`.

For phase B, the same sole x-producer TMA site acquires `doneAs` at `:7931`, then fences at `:7934` before the copy at `:7936–7937`. The fence is executed per stage in both phases, including phase-A stages that reuse an earlier job-level acquire; that is harmless extra ordering, not a skipped path.

### No other missed same-kernel global handoff found

I enumerated every `cp.async.bulk` / bulk-tensor source and the generic-global stores in the file.

- The other MoE bulk copies read prepare-time weight buffers: skinny ring at `cand_vj_np1b.py:6097–6107`, fat ring at `:6828–6835`, WGS weights at `:7877–7890`, and FAST1 at `:8493–8497`. They do not read activations written earlier by the same kernel.
- Attention's page-table bulk read at `:2044–2053` consumes an input table. Its K/V TMA path explicitly limits `nv` to rows before the current sequence position at `:2227–2235`; fresh K/V rows are supplied from shared-memory staging instead, so the generic cache stores at `:2768–2775` are not consumed by those TMA reads.
- The bf16-projection TMA helpers consume their input activation/weight tensors, not output or scratch written earlier in the same kernel. Generic shared-memory writes consumed by WGMMA use the existing shared-memory proxy fences; those are a different state-space handoff.

xA and xB are therefore the only in-kernel generic-global-write → bulk-async/TMA-read publication paths requiring this new global fence.

## 3. K7 empty ranges and progress: PASS

The new guard at `cand_vj_np1b.py:8288` returns `g0 = g1 = 0` before either call to `wgs_stage_at`. This removes the uninitialized `S.jC[0]` read at `:8284` and the subsequent cost shift/division. With `nj == 0`, `wgs_prefix` executes no job loop and initializes both prefix entries and totals to zero at `:8269–8277`; both phase ranges then return empty at `:8294–8298`.

The rest of the empty-chunk path remains structured to finish:

- Routing sets `njF = njS = 0` at `:5909` and marks every nonlocal route `S.pos[i] = -1` at `:5927–5937`.
- The row-prefix code writes `S.jrow[0] = 0` at `:8572–8585`. Gather consequently has `R = q0 = q1 = 0` at `:7944–7949`, skips all row loops, and still executes the common fence/CTA barrier at `:7991–7992`; thread 0's publication loop is empty.
- Barrier 7 and the final `WS_JOIN` still run in the x-producer at `:7898–7906`. `WS_JOIN` covers all `NTL = NT + 64` threads at `:5612–5618`, and both producer warps reach it before their non-leader lanes return.
- Weight and x-producer stage loops have zero trip count at `:7881` and `:7919`. Consumer phase loops immediately break through the empty-range condition at `:8239–8243`; `wgs_flush` returns on `pd.kind == 0` at `:8048–8049`, so no stage or finisher barrier is awaited.
- Every CTA still reaches the common grid barrier at `:8636–8644` and the counter resets at `:8646–8654`. The final pass initializes accumulators to zero, reads no `ybuf` route with `pos == -1`, and writes zero output at `:8656–8715`.

K7 therefore removes the undefined read without introducing an early return that bypasses a required join or the grid barrier. Nonempty job ranges execute the original code unchanged.

## 4. New-risk and compile check: PASS

There is no new arithmetic, precision, routing, output, or scratch-lifecycle behavior. Nonempty WGS launches gain only the required proxy fences; K7 affects only `nj == 0`. The added fence instructions can affect performance, but that is not a correctness regression, and the extension names are refreshed to prevent stale binary reuse.

Fresh compile-only command:

```bash
TORCH_EXTENSIONS_DIR=/tmp/vjx/review_np1b_kimi_20261028 \
OKC_MEM=12G OKC_NOLOCK=1 dev/gpurun timeout 1800 \
.venv-judge/bin/python problems/decode_layer/rebase/compile_sm90.py \
problems/decode_layer/rebase/cand_vj_np1b.py moe
```

Result: **COMPILE OK** for all four MoE extensions with local CUDA 13.4 targeting `compute_90a/sm_90a`; no kernels were launched. Both WGS `moe_fused<BIG>` instances use **96 registers, 16 barriers, and zero spill loads/stores**. Only pre-existing unused-variable warnings appeared. This checks compilation and resources, not runtime behavior; I did not independently rerun the H200 gate, changing-input soak, empty-chunk regression, or sanitizers reported in `NOTES_np1b_np2.md`.
