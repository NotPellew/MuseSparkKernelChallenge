# k-cachehint — K-16: weight-stream cache hints in vjeux's bf16 small-m GEMV kernels

**Hypothesis.** At m = 1 the published 12-bit path (`cgemv`, plus `sgemv`/`rgemv`) streams every weight byte with
plain `__ldg` (`ld.global.nc`), which allocates in L1. x is tiny there, so the whole cache is available to a stream
that is read exactly once: L1 bypass (`no_allocate`), an L2 256 B sector prefetch and `evict_first` are all plausible
small wins on the 5 decode-1 shapes (o 5.2 µs, router 4.0 µs, unpooler 3.9 µs at m = 1 in the vjeux trace).

**What is measured.** `vj_bf16_hint_lab.py` is a copy of `h200/vjeux_cmp/vjeux/muse_bf16_proj.py` (Apache-2.0,
commit 3fa2f6b, edits marked `k-cachehint lab`) that templates the three GEMV kernels on a runtime-selected HINT:
0 `__ldg` (published), 1 `L1::no_allocate`, 2 `L1::no_allocate + L2::256B`, 3 `L1::evict_first`, 4 `L2::256B`.
`hint_sweep.py` builds once, prepares once, then for every m ≤ 16 scored shape captures one graph per hint, checks
numerics through `reference.py`, and times all six graphs (hint 0 is captured twice → `0b` = A/A noise floor)
interleaved, judge-style cold-L2 replays. Output: `h200/results/spec/k-cachehint/hint_sweep.{json,md}`.

**What result changes our plan.** A hint whose ratio is below the 0/0b spread on every m = 1 shape is a candidate for
the bf16 rebase (then one judge check; bf16 threshold 1%). All hints inside the spread closes weight-side cache-hint
tuning, leaving the m ≥ 8 TMA-bulk path (`.L2::cache_hint` policy operand) as the only cache-side question left.

**Legality.** Within-call load hints only: no L2 persistence carried between calls, no access-policy window, no
cross-call state, no precision change. Dequant, reduction order and stores are the published ones.

**Run.** `python3 h200/spec/k-cachehint/hint_sweep.py --out h200/results/spec/k-cachehint` (repo root, `okc_dev`,
≈6–10 min incl. the 94 s prepare). Local box: sm_90a-only (wgmma) → `h200/spec/k-ring/compile_sm90_lab.py`
compile-check only.
