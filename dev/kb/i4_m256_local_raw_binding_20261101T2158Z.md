# I4 M128/M256 dual — REAL pybind retained-record capture (2026-11-01T21:58Z)

TRIED once (one measurement job, real GPU path) to close the SPECIFIC missing data from the
v1 local host-API run: whether the actual CPython profiler event argument of the real
class-bound pybind method **is** the record the frozen entry retains. **Yes, on both classes.**

Entry context (read-only, unchanged): entry `cf8e03ea…`, release `b63dce76…`, independent
Terra entry PASS `d44096e7…`; v1 host result `HOST_LOADER_AND_REFUSAL_MEASURED`.

## What v1 got wrong (now measured, not inferred)

v1 kept only profiler events whose `arg.__self__` was the native instance and counted the rest
as "7 non-target C events". CPython 3.12.14 reports the pybind11 C callable as a
`builtins.builtin_function_or_method` owned by the shared **function record**
(`pybind11_builtins.pybind11_detail_function_record_…`), not by the instance, so v1's filter
discarded the two real events per call (the other five were 2×`perf_counter` call/return and
the `sys.setprofile(None)` teardown). The v2 collector keeps **every** C event in exactly each
call window (cap 128/call, no `__self__`/name filter) and classifies afterwards.

## MEASURED (`.venv-judge`, CPython 3.12.14, torch 2.14.1+cu130, one `dev/gpurun` job)

Pinned LOCAL SO `68ce9dd9…` (1 660 376 B) imported under `PyInit_i4_m128_m256_cxx20_4d4341b93ce7cfe4`;
`make`/`make256(base=54)` both returned **status −1**, `resources() == []`,
`plan_facts [0,0,0,<ctx>,0]`, buffers == passed. All 14 entry pins, the 60-payload source
manifest `83196fba…`, the owner-intake seal `346a234f…`, build TU `495ed424…`, and the
worker/contract helper bytes were re-hashed in-process before the calls; hashes unchanged
after. RTX 5070 Ti cap 12.0 (not Hopper), free VRAM 15 658 188 800 B, cgroup `MemoryMax=8 GiB`,
`swap=0`, `OKC_NOLOCK` unset, `MAX_JOBS=1`, 0 compilers/builds.

| variant | call | target events (arg = retained record) | other |
| --- | --- | --- | --- |
| m128 | `status()` → `-1` | `c_call` + `c_return`, arg id 140522401772736, owner = function record 140522401797040 | + 1 teardown `setprofile` event |
| m128 | `launch()` | `c_call` + `c_exception`, arg id 140522402332896, owner = record 140522401797168; **no** `c_return` | `RuntimeError: I4 unprepared binding` |
| m256 | `status()` → `-1` | `c_call` + `c_return`, arg id 140522402333376, owner = record 140522401797264 | + 1 teardown `setprofile` event |
| m256 | `launch()` | `c_call` + `c_exception`, arg id 140522402333696, owner = record 140522401797456; **no** `c_return` | `RuntimeError: I4M256 unprepared binding` |

`__func__` chain length 1 (`builtins.builtin_function_or_method`, name `status`/`launch`); the
record id is stable across repeated attribute access and across `Observe.bind_slot`'s own
re-resolution — the class-level record is shared, the instance lives only in the bound
`method.__self__` that the frozen helper retains separately.

Exact frozen helpers executed (AST definitions only, exact frozen `need`/`callable_facts`/
`types` globals): `pybind_binding` PASS `method_func` on all four bound callables, retained ==
`bound.__func__`; `Observe.bind_slot` PASS on both real shapes (m128/m256), correct instance
retained, staged buffers real, `_i4_execute.__code__` (candidate `84736934…`, line 8698,
`co_code` `07dfcd14…`) passed but **never executed**. `torch.cuda.synchronize()` clean after
both refusals; **completed native launches 0, I4 kernels 0** (source-proven: `launch()`'s first
statement is `TORCH_CHECK(rc==0)`; prepare cannot launch; binding has no `<<<`).

Verdict: **LOCAL_RAW_BINDING_RETAINED_RECORD_MEASURED**. It closes host-call identity/protocol
compatibility only. H200 completion/ABI, numerics, occupancy, graphs, timing, BOARD/serving,
READY stay UNRUN; which admission conjunct returned −1 is still uninstrumented.

Evidence: `dev/research/problem_owners_2026-10-31/bf16/i4_m256_local_raw_binding_v2/`
(`README.md`, `SAFETY.md`, `FACTS.json`, `SEAL.json` manifest `a1c29814…`,
`results/raw_binding_r2.json`, `results/source_dominance_r2.json`, `results/run_r2.log`,
`commands/raw_binding_r2.*`). The r1 record there is a tooling abort **before** torch import
and before any native call (only env+pins steps); it is preserved, not reused.

Do-not-retry: filtering profiler events by `__self__`/name again, substituting a synthetic
callable or a resolver rewrite, re-labeling `status()` as a native launch, importing the
candidate/BOARD/full prepare, calling `launch()` when status is 0 or any safety premise
differs, or reading this into H200/numerics evidence.

REVISIT only on H200: the same identity question is not the open item there; occupancy,
TMA/descriptor validity, numerics, CUDA-graph and 2 000-replay stress are.
