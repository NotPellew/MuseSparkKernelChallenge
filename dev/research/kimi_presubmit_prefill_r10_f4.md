CLEAN — no submission-blocking correctness, CUDA-graph, freshness, precision, build, synchronization, or rules issue found.

# Independent pre-submit review — `cand_r10_f4.py`

Scope: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f4.py`, SHA-256 `0f8e64e44d43d46235a520d8143b37e0809fca4129cfef192b26ead066e633b1`, reviewed against `problems/prefill_layer/r9/cand_r9_f2.py` and its prior CLEAN review. The supplied H200 result is judge check `06a520c982fd47fa`: 5/5 tests, 1.483830x [1.461573, 1.506088], content hash MATCH, prepare 95.754 s; the stated board candidate scored 1.393x. I did not run `okc` or change the candidate.

## Issues

None. There are no severity/`file:line`/fix entries to report. The completed evidence is below; local coverage limitations are listed separately and are not observed defects.

## Diff and live plan

The exact diff is 624 insertions and 11 deletions, all in the ck/ckw path and `TUNED`.

- `TUNED` (`problems/prefill_layer/r10/cand_r10_f4.py:5170`) selects `('w', 0, 1, 1048576)` at 753, `('w', 0, 1, 256)` at 3012, and leaves `(0, 1)` at 16384. The 3012 non-ckw fallback is `(0, 1, 256)`. `TUNE=False` and `LAB=False`.
- At 753, `thr >= T` sends every local expert through ckw (`:4042-4046`), except that `T <= 512` retains fx all-fused (`:4200-4203`). At 3012, experts with 1..256 routes use ckw and hotter experts retain dequant + quack. The 16K path is unchanged.
- A ckw pair is selected only when present in `ckw_good`; otherwise `_ck_choice` uses the bucket's non-ckw entry or fx (`:4011-4021`).

## CUDA graphs, freshness, and scheduling

`_ckw_y` allocates plan/cursors/counters/position and activation buffers from shapes only (`:3977-4001`). `P = min(T*8, 32*thr)` bounds total cold routes because every included expert has at most `thr` routes. `ck_setup` writes all plan metadata and resets both task counters on every call (`:3261-3291`, called at `:3993`); K1 and K2 use separate counter elements. Scatter bounds every route and writes every `posc` entry (`:3295-3310`). Empty and hot-only plans need no ckw output rows.

The fixed launch grid uses prepare-time occupancy (`:3995-4000`). The timed C++ wrapper only launches on the current stream (`:3875-3890`). The 3012 side stream waits for the split and joins before the weighted sum (`:4054-4071`). An AST scan of the timed Python path found no host scalar reads, synchronizations, timing calls, or input-value branches. Capture-time traps for `.item()`, `.cpu()`, `.numpy()`, `.tolist()`, and `torch.cuda.synchronize()` recorded none.

A CPU property test modeled the ckw scheduler on 5,009 count distributions and 53,749,152 tasks, including zero routes, multi-chunk experts, 32-expert spread, and 255/256/257. Every expected `(expert, row group, token chunk)` appeared exactly once and every output interval was in bounds.

## Precision and weight storage

The repack (`:3929-3956`) keeps eight four-bit codes per int32 and the original scale bytes. An independent inverse checked all 32 experts of both w13 and w2: every nonzero-scale code and every scale byte matched, `q.nbytes == w.nbytes`, and `s.nbytes == sf.nbytes`. Zero-scale groups are canonicalized to zero codes, which is value-lossless because their decoded weight is zero. Synthetic zero-scale cases also matched exactly.

A separate exhaustive fragment test decoded 65,536 values covering all 256 packed byte values and every A-register position bit-for-bit. The fast scale encoding matched `sf * 2^118` for all 119 allowed positive-normal E4M3 bytes. Another 16 graph replays with one seventh of scale groups zeroed passed, worst relative L2 5.310e-3 and worst row 6.016e-3.

No new BF16 or FP32 weight copy is created. Decoded weights exist only in kernel registers; activations remain BF16/FP32 as in ck. The temporary reference to the caller's weights is removed after repack (`:5321`, `:5333`).

## Async ordering and build

The S=8 loop uses `P=6` (`:3649`). Each step performs `cp.async.wait_group 5`, `fence.proxy.async.shared::cta`, then `__syncthreads` (`:3700-3705`), before current-stage reads or refilling slot `(k+6)%8`, i.e. k-2 modulo S. The previous step's `wgmma.wait_group 1` has completed group k-2 before that refill (`:3731-3733`). A0/A1 alternate every step (`:3752-3762`), with compiler fences for the older A buffer and a final `wgmma.wait_group 0` before the epilogue. Task boundaries synchronize before stage reuse (`:3802-3816`). Token input loads require `n < cn` (`:3663-3667`) and stores require `idx < cn` (`:3773-3785`).

The exact source cross-compiled for sm_90a with CUDA 13.4: both ckw kernels used 147 registers, zero spills. It also passed `-Werror=narrowing` and `-Werror=all-warnings`. The supplied H200 build used 199 registers, zero local bytes, occupancy 1. SASS contains 16 matching `DEPBAR.LE 5` / `FENCE.VIEW.ASYNC.S` sites, each followed by `BAR.SYNC` before wgmma, plus 64 HGMMA instructions across N=16/32/64/128 and the expected warpgroup waits. A separate structural check confirmed four slices and `wait<1>` per group, alternating A buffers, and eight final `wait<0>` sites.

## Runtime replay evidence

Every graph was captured once and replayed on fresh inputs with a 512 MiB cold-L2 read and a reference check on every replay. Floating scratch was NaN-poisoned and integer scratch sentinel-poisoned during capture.

- Direct ckw: 32/32 replays passed across token classes, multi-chunk experts, zero routes, one expert, 255/256/257, 32-expert spread, and T=5000. Route positions were exact, outputs finite, and unused poisoned tails untouched. Worst relative L2 5.315e-3, worst row 6.222e-3.
- Literal S=8 small-token ring: 16/16 replays passed at NTMAX=32 (N=16/32), including multi-chunk and 32-expert spread. Worst relative L2 5.301e-3, worst row 6.054e-3.
- Full layer: 28/28 replays passed `reference.check_implementation` at T=1, 8, 300, 512, 513, 753, 1000, 1505, 1506 (2x753), 1507, 3012 (also 4x753), 4096, and 5000. This includes page 64, non-unit KV scale, bucket edges, and ckw without compaction above 4096. Two further T=8192 replays passed on the unchanged 16K-bucket ck path.
- Routing extremes: 14/14 hybrid graph replays passed at zero routes, all routes on one expert, exactly 255/256/257, and mixed 255/256/257. Histograms matched exactly; outputs were finite, worst relative L2 5.567e-3.

## Sanitizers

All sanitizer execution uses the frozen source with local capacity-only variant overrides and mma.sync emulation on sm_120.

- S=4, T=300, thresholds 128 and all-experts: racecheck 0 hazards (0 errors, 0 warnings), memcheck 0 errors, synccheck 0 errors.
- S=4, T=40, N=16/32: racecheck 0 hazards and memcheck 0 errors. S=4 synccheck was already covered by the T=300 run; small-token synccheck is covered by the literal S=8 run.
- Literal S=8, NTMAX=32, T=40: racecheck 0 hazards, memcheck 0 errors, synccheck 0 errors.
- Positive race control: removing the stage barrier produced 100 reported RAW hazards; the run was stopped after detection to avoid runaway reporting.
- Positive memcheck control: an intentional out-of-bounds token row produced invalid 16-byte global reads and the expected sanitizer exit code 91.
- Positive synccheck control: `__syncwarp(0)` in the zero-route ckw path produced `Barrier error detected. Invalid arguments` and the expected sanitizer exit code 93.

## Coverage limitations

- The literal ckw S=8/NTMAX=128 configuration needs 169 KiB and cannot execute on the local card's 101,376-byte opt-in limit. Local all-class runs use S=4; literal S=8 was exercised at NTMAX=32. sm_120 executes mma.sync, not wgmma, so Hopper wgmma and async-proxy behavior is not locally sanitized. The exact source was cross-compiled and SASS-audited, and the supplied H200 check built and executed it.
- quack 0.6.5 was unavailable locally. Full-layer tests use the candidate's existing graph-safe dequant + Triton grouped GEMMs as an explicit hot-side stand-in; ckw itself is real. FA3 also uses a graph-capturable stand-in. Both are outside the functional diff, and the supplied H200 check covers the real paths.
- T=8192 was the largest local full-layer case. Full 16K execution is covered by the supplied H200 check, not this local run.
