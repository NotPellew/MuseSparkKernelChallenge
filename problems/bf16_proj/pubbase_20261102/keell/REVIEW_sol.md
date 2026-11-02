# G3 review — Sol

**Verdict: BLOCKED — do not run an okc check of this md5.**

Reviewed 2026-11-02 11:20:42 UTC. Target: `cand_keell_p.py`, problem `muse_bf16_proj`.
**MEASURED:** md5 `f1d6e029069fe3278576d3658e0f8147` matched before review and after the CPU checks.
All candidate line references below refer to that exact file.

The FP32 router fix passes this source/CPU review. The two BF16 split-K mechanisms below are **BLOCKERS under the conservative precision reading required by the brief**. I disagree with `AUDIT_sonnet.md`'s classification of them as merely SHOULD-FIX. This is a policy conclusion from source-proven intermediate rounding, not a claim that the organizers have issued a specific ruling or that the judge must reject the outputs.

## Blockers

### B1 — BF16 atomic reduction of unpooler split-K partials

**Location:** `cand_keell_p.py:653-655`, `:664-669`, `:1162-1168` (same epilogue in the second gv body at `:1616-1622`).

Each CTA computes an FP32 partial, then `reda2()` executes `__floats2bfloat162_rn(a, b)` **before** `red.global.add.noftz.bf16x2`. Other K-split CTAs subsequently add to a BF16 destination. This rounds incomplete GEMM results and reduces at BF16 precision. BF16 inputs/outputs do not make this equivalent to FP32 accumulation with conversion at the completed GEMM boundary.

**Affected paths in this exact configuration:**

- `GRD` registers `uk-s4z`, `uk-s4x`, `uk-s4w4x`, each with **S = 4**, for the sliced unpooler (`N=1024, K=4096`): `:2391-2395`.
- With `_PRUNE=True` and the current `_TABLE`, the scored cell is **unpooler m=8**. `FORCE_GX` / `PROVEN_GX` (`:2257-2259`) and `:3898-3901` force `uk-s4x` whenever that candidate validates, even if the timing pick differed.
- **Nearby m=2..7** can also inherit this same unpooler m=8 selection through the default chenwainuo dispatch: `_bk()` at `:2523-2524`, `kernel_fn` at `:4869-4874`, and top-level default at `:11635-11640`. The output width still matches 1024. The top-level **m=1** unpooler is vjeux, so its current timed path is not this defect.
- The router's `redemit<float>` branch uses FP32 atomics (`:661-663`); it is not implicated by this BF16 reduction finding. CPU enumeration found no additional non-router high reduction bits in the base `GVC` inventory.

**Minimal fix:** remove the non-router `GRD/GXP` entries with `(V >> 26) & 15 != 0` before building `GVI` and before the bake; let the FP32-reducing gv/r6 fallback serve these shapes. Remove the corresponding forced/proven picks for clarity. Alternatively, retain FP32 partials and perform the cross-CTA reduction in an FP32 workspace or the existing FP32 DSMEM/last-arriver path, converting once when emitting the final output. A BF16 partial buffer followed by an FP32 sum does **not** repair the initial rounding.

### B2 — RS128 **and RS32** pack split-K partials to BF16 before TMA reduction

**Location:** `cand_keell_p.py:5445-5448`, `:5943-5954`, `:6008-6029`, `:6072-6073`.

The accumulators `D` are FP32, but `rq_pk()` converts them with `cvt.rn.bf16x2.f32` before `stmatrix...b16`. The output tensor map is explicitly `CU_TENSOR_MAP_DATA_TYPE_BFLOAT16`. Thus `cp.reduce.async.bulk.tensor...add` reduces already-rounded BF16 partials into a BF16 output. This is the same precision deviation as B1, including for NT=16/32 instances; it is not limited to m=128/256.

**MEASURED CPU/source inventory:** applying the actual `_NC`, `_TABLE`, `RQBAKE_L`, `RQSBAKE`, and `RQV` metadata yielded the following reachable scored candidates. These are source-reachable selections, not claims that a particular H200 prepare selected them.

| Scored cell | Family | K splits in eligible candidates | Selection evidence |
|---|---|---|---|
| qkv_gate m=32 | RS32 | 7 | `:6522-6523`; `t32s6hzw-k7` forced at `:3093`, `:6659-6676` when validation succeeds |
| o m=16 | RS32 | 2 | `:6538`; all four listed candidates |
| pooler m=16 | RS32 | 3, 4, 5 | `:6543`; all six listed candidates |
| qkv_gate m=128 | RS128 | 7 | `:6265`, `:6283`; `d2s5hzwP` override at `:3088`, `:6487-6493` |
| pooler m=128 | RS128 | 4 | `:6265`, `:6282`; same override |
| unpooler m=128 | RS128 | 2 | `:6265`, `:6281`; same override |

All listed active candidates have PRB=0, BF16 output, and neither FL plain-store mask 4 nor skip-output mask 8 set. Their partial conversion and reduce-add are active. The public chenwainuo entry uses retained `state["rq"]` plans first (`:4864-4868`).

**Nearby-shape reachability:** `_v6_cands` (`:11439-11442`) forwards a retained higher-m rq plan whenever `m>8`, the plan's token limit exceeds m, and N matches. Consequently the retained m=128 plans can also serve off-table m=9..127 (excluding scored m=16 and 32, which take their own table entries); the qkv_gate m=32 plan can additionally serve off-table m=9..31, and o m=16 can serve m=9..15. These are eligible routes, subject to the v6 budget, validation and timing selection. They must be excluded along with the scored routes.

**Current-scope exclusions:** m=256 BF16 projections route to ag, and `_NC` prunes their RS128 m=256 bakes. RS32 table entries for qkv_gate m=16, o m=32, pooler m=32, and unpooler m=16/32 are likewise pruned from this exact configuration. Do not list those dormant entries as measured active defects.

**Minimal fix:** set chenwainuo `RQ=False` at `:6291`, which suppresses both RS128 and RS32 construction/bakes (`:2985-2986`, `:3033`, `:3049`) and leaves `state["rq"]` empty, also removing the v6 rq candidates. Use the existing FP32-reducing/custom or cuBLAS fallbacks. Keeping these kernels requires an FP32 partial workspace and FP32 final reduction before the single BF16 conversion. Merely changing the final reducer after `rq_pk()` is insufficient. FL=8 skips output; FL=4 changes to a plain store and cannot safely replace reduction for KS>1.

**Shared precision proof:** in the CPU reproducer below, FP32 split results `[1.00390625, -1.0]` give BF16 output **0.0** after early partial rounding, versus **0.00390625** after FP32 summation and final rounding. These partials are realizable with BF16 operands: split 0 computes `1*1 + (1/16)*(1/16)`; split 1 computes `(-1)*1`. This proves a mathematical precision change, not a reassociation of FP32 adds. One-hot probes and relaxed relative-L2 checks cannot authorize it: a one-hot input contributes through only one split and misses this cancellation case. The conservative basis is the organizers' lower-precision prohibition (`AGENTS.md:28`), the brief's precision instruction, and the required completed-GEMM activation boundary (`AGENTS.md:65`, `TASK.md:99-100`).

## Router and attribution results — no additional blocker found

**READ + CPU-verified router indexing:** `:8963-9022`, host launch `:9215-9229`.

- For m=2..8, 128 CTAs each own two complete router rows: `r0=2*blockIdx.x`. The original m=1 launch remains `<1,1>`.
- For each row, `j*2048 + tid*8 + e`, with j=0..3, tid=0..255, e=0..7, covers K=8192 exactly once. Both float4 weight loads and the uint4 BF16 activation load end within the same row; their required vector alignment follows from the contiguous prepared weights and generated activations.
- The token guard precedes every activation load. Accumulators for inactive tokens remain zero. All 256 threads reach the full-mask warp shuffles and CTA barrier.
- Each of the eight warps writes `red[r][t][warp]`. The five XOR stages reduce all 32 lanes once; the final loop sums eight warp results in FP32. The first 16 threads map `r=tid/8, t=tid%8` and write exactly the valid `out[t*256+r0+r]` elements. No missing/duplicate output or cross-token alias was found.
- The exact-in-FP32 integer CPU fixture passed all m=1..8, including every m=2..7. It validates index/reduction math, not GPU execution or random-input FP32 accuracy.

**READ + source-extracted CPU route checks:** `router_f32` is always installed by vjeux prepare (`:10124-10130`). Both `_static_choice` and `_candidates` return only rgemv for m<=8 (`:10390-10391`, `:10411-10412`). Since the candidate list has length one, autotune skips that cell (`:10470-10472`) and cannot create a hi+lo choice. `_nearby_choice` then has no saved router m=8 choice to inherit. `_TABLE` sends m=1/8 to vjeux (`:11386`); top-level dispatch forces m=2..7 to vjeux **before** consulting v6/default (`:11633-11638`); the v6 builder skips these router cells (`:11549-11550`). An injected stale v6 default route was ignored in the CPU dispatch test. No public timed path to the hi+lo router remains at m=1..8 for states produced by this prepare. The private nb backend still supports hi+lo at small m and warms it on synthetic zeros during prepare (`:11136-11137`); that is unreachable from the small-m public timed router dispatch.

**MEASURED attribution:** the original file's md5 is `e5d3e0a890fbc38b265a6ac0f0eaf276`; it is byte-identical to the local upstream clone's `kernels/muse_bf16_proj.py`. The target's full MIT grant and warranty/disclaimer (`:40-51`) match the local upstream NOTICE after whitespace/comment normalization. Nathen Fernandes' copyright and source pin are retained (`:37-38`, `:10561-10562`). The keell copyright, source/commit, Apache-2.0 declaration, change notice and all NOTICE project attributions remain in `:3-38`; the CUTLASS BSD notice also remains. No attribution blocker found. The diff has seven hunks: the header, rgemv wrapper, two candidate-choice guards, table change, v6 guard, and public dispatch guard; no other CUDA body changes.

## Residual risks

- **GPU runtime UNKNOWN:** `rgemv_kernel<2,8>` was not executed here. The CPU proof does not validate generated machine code or random/outlier FP32 error. The builder's compile-only result was not rerun or promoted to runtime evidence.
- **Selftest failure is not a fallback:** `_selftest` can record rgemv as disabled (`:10276-10278`), but the new early guards ignore that set. A failed router selftest still leads to rgemv being used; it never silently falls back to hi+lo. A robust failure response would abort prepare or use `F.linear(x.float(), router_f32)`.
- **Prepare/whole-run limits UNKNOWN:** no target import, prepare, judge check or compilation was run. Prepare-time timing choices and budget expiry also make actual selections unknown until a live log exists.
- **Replay safety UNKNOWN:** this focused review does not prove the inherited async/mbarrier/self-zeroing protocols race-free. The final-push rule permits a check before the soak; the required replay soak remains a pre-submit obligation. The absent soak is not one of this check's blockers.

## Evidence and scope

Read the full G3 brief, TASK.md, root AGENTS.md, reference.py, checks.py, baseline.py, builder audit, original diff, and the cited CUDA/control-flow paths. Only this report was written. No kernel fixes, judge commands, GPU execution, compilation, box operations, installs or child agents were performed. An initial read-only `git status --short` was inadvertently issued before reading the brief's no-git constraint; it changed no Git state, and no subsequent Git commands were used.

The following CPU program was run via `.venv/bin/python` without importing or executing the candidate module. Its AST execution is limited to the selected pure Python dispatch definitions. It is included here because the brief permits only one output file.

### CPU reproducer

```python
import ast
import hashlib
from pathlib import Path
import numpy as np

path = Path("problems/bf16_proj/pubbase_20261102/keell/cand_keell_p.py")
source = path.read_text()
assert hashlib.md5(path.read_bytes()).hexdigest() == "f1d6e029069fe3278576d3658e0f8147"
tree = ast.parse(source)
vjeux = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_make_vjeux")
names = {"_static_choice", "_candidates", "_nearby_choice"}
defs = [n for n in vjeux.body if isinstance(n, ast.FunctionDef) and n.name in names]
top_dispatch = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "kernel_fn" and n.lineno == 11630)
table = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_TABLE" for t in n.targets))
ns = {"_TABLE": table, "_DEFAULT": "chenwainuo",
      "_K": {name: {"kernel_fn": (lambda data, state, name=name: name)} for name in ("vjeux", "chenwainuo", "nb", "ag")}}
exec(compile(ast.Module(body=defs + [top_dispatch], type_ignores=[]), str(path), "exec"), ns)
for m in range(1, 9):
    state = {"router_f32": object(), "disabled": {("router", "rgemv", m)}, "choice": {}}
    assert ns["_candidates"]("router", m, state) == [("rgemv",)]
    assert ns["_static_choice"]("router", m, state) == ("rgemv",)
    assert ns["_nearby_choice"]("router", m, state) is None
    assert len(ns["_candidates"]("router", m, state)) < 2  # autotune skips, no saved choice
    # Even a pre-existing unsafe v6 route cannot override this router dispatch.
    public_state = {"vjeux": state, "routes": {("router", m): ("def",)}}
    assert ns["kernel_fn"]({"config": {"layer": "router", "m": m}}, public_state) == "vjeux"
print("PASS: source-extracted router dispatch/static/candidates/nearby choice for m=1..8")

K, N, nth = 8192, 256, 256
ks = (np.arange(nth)[:, None, None] * 8
      + np.arange(4)[None, :, None] * 2048 + np.arange(8)[None, None, :]).reshape(nth, 32)
assert sorted(ks.flatten().tolist()) == list(range(K))
# Symbolic butterfly: each lane starts with one distinct thread tag.
sets = [frozenset([lane]) for lane in range(32)]
for offset in (16, 8, 4, 2, 1):
    prev = sets
    assert all(not (prev[lane] & prev[lane ^ offset]) for lane in range(32))
    sets = [prev[lane] | prev[lane ^ offset] for lane in range(32)]
assert all(tags == frozenset(range(32)) for tags in sets)
# An exact-in-FP32 integer fixture: all products and intermediate sums fit 24 bits.
w = ((np.arange(N)[:, None] * 13 + np.arange(K)[None, :] * 7) % 17 - 8).astype(np.float32)
x = ((np.arange(8)[:, None] * 3 + np.arange(K)[None, :] * 5) % 11 - 5).astype(np.float32)
for m in range(1, 9):
    rows, mmax = (1, 1) if m == 1 else (2, 8)
    # Validate every float4/uint4 vector's scalar footprint, not just its starting address.
    for block in range(N // rows):
        r0 = block * rows
        for r in range(rows):
            assert r0 + r < N
            assert 0 <= (r0 + r) * K + int(ks.min())
            assert (r0 + r) * K + int(ks.max()) < N * K
        for t in range(mmax):
            if t >= m:
                break
            assert t * K + int(ks.max()) < m * K
    acc = np.zeros((N, mmax, nth), dtype=np.float32)
    for t in range(mmax):
        if t >= m:
            break
        for j in range(4):
            for e in range(8):
                col = ks[:, j * 8 + e]
                acc[:, t, :] += w[:, col] * x[t, col][None, :]
    red = np.zeros((N, mmax, 8), dtype=np.float32)
    lanes = np.arange(32)
    for warp in range(8):
        v = acc[:, :, warp * 32:(warp + 1) * 32].copy()
        for offset in (16, 8, 4, 2, 1):
            v = v + v[:, :, lanes ^ offset]
        red[:, :, warp] = v[:, :, 0]  # lane 0 writes each shared red slot
    got = np.empty((m, N), dtype=np.float32)
    writes = np.zeros((m, N), dtype=np.int32)
    for block in range(N // rows):
        for tid in range(rows * mmax):
            r, t = tid // mmax, tid % mmax
            if t < m:
                value = np.float32(0)
                for warp in range(8):
                    value += red[block * rows + r, t, warp]
                got[t, block * rows + r] = value
                writes[t, block * rows + r] += 1
    ref = x[:m].astype(np.float64) @ w.astype(np.float64).T
    assert np.array_equal(got.astype(np.float64), ref)
    assert np.all(writes == 1)
    if m < mmax:
        assert np.all(acc[:, m:, :] == 0)
    print(f"PASS m={m}: rows={rows} mmax={mmax}, {m*N} unique writes, exact integer dot products, all vector footprints in bounds")

def bf16(value):
    a = np.array(value, dtype=np.float32)
    b = a.view(np.uint32)
    return ((b + np.uint32(0x7fff) + ((b >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32).item()

partials = [1.00390625, -1.0]  # exactly representable FP32 partial sums
early = bf16(bf16(partials[0]) + bf16(partials[1]))
late = bf16(sum(partials))
assert (early, late) == (0.0, 0.00390625)
# This is realizable using BF16 x and W: 1*1 + (1/16)*(1/16) in split 0, (-1)*1 in split 1.
print(f"BF16 partial-rounding counterexample: early={early}, FP32 sum then BF16={late}")
print("CPU/source proof only; no target import, compile, GPU execution, or runtime/performance qualification.")

```

### CPU output

```text
PASS: source-extracted router dispatch/static/candidates/nearby choice for m=1..8
PASS m=1: rows=1 mmax=1, 256 unique writes, exact integer dot products, all vector footprints in bounds
PASS m=2: rows=2 mmax=8, 512 unique writes, exact integer dot products, all vector footprints in bounds
PASS m=3: rows=2 mmax=8, 768 unique writes, exact integer dot products, all vector footprints in bounds
PASS m=4: rows=2 mmax=8, 1024 unique writes, exact integer dot products, all vector footprints in bounds
PASS m=5: rows=2 mmax=8, 1280 unique writes, exact integer dot products, all vector footprints in bounds
PASS m=6: rows=2 mmax=8, 1536 unique writes, exact integer dot products, all vector footprints in bounds
PASS m=7: rows=2 mmax=8, 1792 unique writes, exact integer dot products, all vector footprints in bounds
PASS m=8: rows=2 mmax=8, 2048 unique writes, exact integer dot products, all vector footprints in bounds
BF16 partial-rounding counterexample: early=0.0, FP32 sum then BF16=0.00390625
CPU/source proof only; no target import, compile, GPU execution, or runtime/performance qualification.
```

### CPU/source metadata output

This second probe AST-evaluated only the constants, loops building the candidate inventories, and pure helpers; it did not instantiate a backend or import the target.

```text
BF16 redemit GXP candidates with S>1, and retained scored m:
('uk-s4z', 'unpooler', [8], 4)
('uk-s4x', 'unpooler', [8], 4)
('uk-s4w4x', 'unpooler', [8], 4)
PASS: no additional non-router redemit high bits in base GVC
RS128 unpooler:128: splits=[2]; all 6 candidates use BF16 reduce-add
RS128 pooler:128: splits=[4]; all 5 candidates use BF16 reduce-add
RS128 qkv_gate:128: splits=[7]; all 5 candidates use BF16 reduce-add
RS32 qkv_gate:32: splits=[7]; all 6 candidates use BF16 reduce-add
forced pick: t32s6hzw-k7
RS32 o:16: splits=[2]; all 4 candidates use BF16 reduce-add
RS32 pooler:16: splits=[3, 4, 5]; all 6 candidates use BF16 reduce-add
PASS: metadata reachability agrees with CUDA BF16 conversion/reduction sites
```

