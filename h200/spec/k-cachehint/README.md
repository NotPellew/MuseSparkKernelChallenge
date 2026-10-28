# k-cachehint — K-16: weight-stream cache hints in vjeux's bf16 small-m GEMV kernels

**Hypothesis.** At m = 1 the published 12-bit path (`cgemv`, plus `sgemv`/`rgemv`) streams every weight byte with
plain `__ldg` (`ld.global.nc`), which allocates in L1. x is tiny there, so the whole cache is available to a stream
that is read exactly once: L1 bypass (`no_allocate`), an L2 256 B sector prefetch and `evict_first` are all plausible
small wins on the 5 decode-1 shapes (o 5.2 µs, router 4.0 µs, unpooler 3.9 µs at m = 1 in the vjeux trace).

**What is measured.** `vj_bf16_hint_lab.py` is a copy of `h200/vjeux_cmp/vjeux/muse_bf16_proj.py` (Apache-2.0,
commit 3fa2f6b, edits marked `k-cachehint lab`) that templates the three GEMV kernels on a runtime-selected HINT:
0 `__ldg` (published), 1 `L1::no_allocate`, 2 `L1::no_allocate + L2::256B`, 3 `L1::evict_first`, 4 `L2::256B`.
`hint_sweep.py` builds once (under its own extension name, `okc_bf16proj_v141_hintlab_<arch>`, so a cached
unpatched `.so` can never be reused) and prepares once with the m = 256 CUTLASS route disabled (`CUTLASS_LAYERS =
set()`, ~80 s of nvcc this sweep never uses). For every scored shape it captures one graph per hint, checks numerics
through `reference.py`, and times the six graphs (hint 0 captured twice → `0b` = A/A noise floor) interleaved with
the replay order alternating. The headline geomean is over the **m = 1** shapes, the only ones the hint touches; the
m > 1 shapes run the TMA/wgmma path and are reported separately as an untouched control (they must sit at 1.0000).
Output: `h200/results/spec/k-cachehint/hint_sweep.{json,md}`.

**What result changes our plan.** A hint whose ratio is below the 0/0b spread on every m = 1 shape is a candidate for
the bf16 rebase (then one judge check; bf16 threshold 1%). All hints inside the spread closes weight-side cache-hint
tuning, leaving the m ≥ 8 TMA-bulk path (`.L2::cache_hint` policy operand) as the only cache-side question left.

**Legality.** Within-call load hints only: no L2 persistence carried between calls, no access-policy window, no
cross-call state, no precision change. Dequant, reduction order and stores are the published ones.

**Run.** `python3 h200/spec/k-cachehint/hint_sweep.py --out h200/results/spec/k-cachehint` (repo root, `okc_dev`,
≈6–10 min incl. the 94 s prepare). Local box: sm_90a-only (wgmma) → `h200/spec/k-ring/compile_sm90_lab.py`
compile-check only.
