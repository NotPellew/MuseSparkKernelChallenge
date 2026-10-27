# PRESUBMIT review (Opus): cand_r8_frozen_a.py (round 8)

- **Check:** job 4f2b53078a224cf9, done: 1.8586x [1.831, 1.897], 16/16 passed.
- **Board file:** cand_r4_frozen_d.py (1.852x).
- **Reviewed:** 2026-10-24, ~21:30 UTC. No checks were spent. Scripts and logs are in /tmp/r8rev/.

**Verdict: CLEAN.** No blockers. There are four minor items and one process caveat, listed under Issues. None of them needs a change before submitting.

## Proof that the file is what the check ran
- `dev/okc_hash.py 4f2b53078a224cf9 problems/attention_decode/cand_r8_frozen_a.py` -> **MATCH** (status=done).
- md5 f465fa96... is the same for this file and h200/candidates/attention_decode/round8/30_r8_frozen_a.py. The file's mtime (20:31:59 UTC) is before the job's created_at (21:03:10 UTC).
- The judge log prints the same table that a local import prints: `fB1L8:wv8/s132/v25089`, with every other entry identical to the board.
- The second judge sample, b04798743e354161 (1.8647x), ran r8/cand_r8_rob.py, and `okc_hash` -> MATCH for that file. A diff against cand_r8_frozen_a.py shows only:
  - a header comment on line 2;
  - an appended lab block, which runs at import on sm_90 only.
  So `kernel_fn` is byte-identical, and the full v1 time of 21.23 us is a valid second sample of this file.

## What changed vs the board file (diff read line by line)
`diff cand_r4_frozen_d.py cand_r8_frozen_a.py` has 6 hunks. Everything else is byte-identical: K1, C1, SL, the board WV, the hybrid/h128 paths, the table and `_init` order.
1. A new `_TABLE` entry: `(False, 1, 8, 16, 2, 1) -> ('wv8', (132, 25089))`. This is full verify at B1, page 1, tp8 only. The span guard is unchanged at 0.8-1.25 x 83000, so the entry covers ctx of about 66.4K-103.7K.
2. `_choice`: the wv8 route falls back when `_wv_ok`, CUDA or the wv8 build fails. It is the same pattern as the wv fallback.
3. `kernel_fn` dispatches `wv8` to `_run_wv8`, and `_fmt` gets a wv8 format.
4. A new WV8 section: `_WV8_CU`, `_WV8_DECL`, `_wv8_module` and `_run_wv8`. Its own extension is `ad_wv8_<sha>`, which compiled in 36.5 s on the judge.
5. `_init` builds `_wv8_module()` at import, right after `_wv_module()`.

**Diff of the WV8 CUDA against the board's `_WV_CU`.** I extracted both sources from the file.
- `_WV_CU` is identical to r8/wv_board.cu.
- `_WV8_CU` differs from r8/wv8.cu only in the case list, which is now `WV8_CASE(25089)` alone.

Variant 25089 is bits 1 + 512 + 8192 + 16384:
- DEFER: unchanged from the board.
- **FP8PV**: P is rounded to E4M3. V^T stays FP8 as one [64 dims][128 B] buffer for both heads, double-buffered with DEFER. PV runs as `wgmma m64n64k32 e4m3` x 2.
- **COAL**: thread (key `tid>>3` and +32, chunk `tid&7`). It is the same 4 cp.async per thread per tile as the board.
- **XWG**: warpgroup 1 runs QK -> wait -> softmax -> issue -> V^T -> PV.

The other template paths are compiled as code but never instantiated: LAZY, INTV, poly-exp, the D_* diagnostics and PROF. PROF is off, so `p.prof` is nullptr, and the `ws` tensor passed as `prof` is ignored. The merge kernel matches the board's apart from the namespace.

### Hand-check of FP8PV's index math (it has to match key by key)
- **Accumulator layout.** The S accumulator (m64n64, f32) holds keys `8nt + 2t + {0,1}`, for rows g and g+8.
- **Packing into A.** P is packed into the A fragment of k-step `nt>>2`, register `2((nt>>1)&1) + {0,1}`, bytes `2(nt&1)..+1`.
  - With the 8-bit A layout (a0/a1 = k `4t..4t+3`, rows g / g+8; a2/a3 = k `16+4t..`), slot `16h + 4t + i` holds key `16h + {2t, 2t+1, 2t+8, 2t+9}[i]`.
  - That is the key permutation the comment states.
- **Transpose side.** Each thread of the transpose job loads the words for exactly those keys: `f8_ld`, key = `32ks + 16hh + 8(i>>1) + 2tq + (i&1)`.
  - The prmt pair `f8_sa/f8_sb` then `0x5410/0x7632` produces dim `x_q = q ^ dl` for 4 keys.
  - The result is stored at row `n = 8dq + (r ^ dq) = 8dq + 4(rh^dh) + (q^dl)`, the same dim that was loaded, and column `64kh + 32ks + 16hh + 4tq`.
  - That column is exactly what the B descriptor `vtb + 64kh + 32ks` reads.
- **No overlap between warpgroups.** Each warpgroup writes only logical chunks 4kh..4kh+3, and per row the swizzle is a bijection, so the two warpgroups' bytes never overlap.
- **Check on H200.** The round-8 lab check 89a0f4a1 (lab4 log, `fB1 L8`) ran `_self_check` against an FP32 attention with the same E4M3 queries:

  | route | err |
  |---|---|
  | board wv/s132/d | 0.0019 |
  | wv8 fp8/coal/xwg | 0.00223 |
  | board FA3 h128, B16 shape | 0.005 |

  The H200 wgmma path is therefore correct. A wrong permutation would give errors that are orders of magnitude larger, since attention is peaked: logit std is about 3.6 on soft and coherent keys. The extra error from FP8 P stays below FA3's own error.

## Rules and integrity: OK
- **Frozen.** `TUNE = False`, `TUNE_SL = False` and `FORCE = None`. `LAB_SL` and `_lab_wv` are not defined, so no lab or tune code runs. Import builds four extensions: c1 45.0 s, sl 38.3 s, wv 37.3 s and wv8 36.5 s, about 157 s in total. The judge job took 8 min of its 15.
- **Precision.**
  - q is `rms(q)` rounded to E4M3 (FA3/SGLang).
  - **P is rounded to E4M3, which is exactly FA3's FP8 path.** baseline.py calls `flash_attn_with_kvcache` with `q.to(FP8)` and an E4M3 cache, and FA3 converts P to the element type (e4m3) for its PV GEMM.
  - P carries a 2^8 offset (P <= 256 < 448, SATFINITE). That keeps small probabilities out of E4M3 subnormals, so it is finer than FA3 there.
  - l is summed in FP32 from the unrounded p, as FA3 does. Accumulation, the partials and the merge are FP32. The cache stays FP8 and the output is bf16.
- **Lesson 1 (never store a weight wider than given): not applicable.** This problem has no weights, and nothing input-derived is cached. `ws`/`wsl`/`out` are `torch.empty` per call (graph pool). `invf` is keyed by config theta.
- **Every key is attended.** Splits partition [0, ntile) with `t_lo = sp*ntile/nsplit`, and tiles cover [0, seq+L). Masking is causal per row (`i > seq + j`). There is no skipping.
- **No forbidden constructs.** I grepped for reference/checks imports, subprocess, os.system, sockets, frame inspection and timing patches, and found none. The judge's static checks were `flags: []`.
- **Graph capturable.** There are no host syncs and no branching on input values.
  - Capture-first (fresh process, first wv8 call inside `torch.cuda.graph`; /tmp/r4rev/capfirst.py) passed 5/5 replays each on ctx 80000 coherent and ctx 100000 edges.
  - The first call's `cudaFuncSetAttribute` inside capture is fine.

## Lesson 2 (PDL): OK, verified in sm_90a SASS
- **Build.** `nvcc -O3 -gencode=arch=compute_90a,code=sm_90a -cubin -Xptxas -v` of the extracted device code, with an explicit `wv_kernel<25089>` instantiation, then `cuobjdump -sass` (/tmp/r8rev/wv8.sass).
- **`wv_merge`.** The only loads before `ACQBULK` (griddepcontrol.wait) are two `LDG.E.64` of the bf16 gate. The gate lives in `qkv`, an input that neither predecessor writes.
  - Every `ws`/`wsl` load is `LDG.E(.128).STRONG.GPU` after `ACQBULK`.
  - `v_scale` (`LDG.E.CONSTANT`, an input) also comes after it.
- **`wv_kernel<25089>`.** `PREEXIT` (launch_dependents) is at the start, and there is no `ACQBULK`.
  - It is launched with `<<<>>>` (no PDL attribute), so it is stream-ordered after the `_pre` kernel that writes q8 and the new K/V rows.
  - The only global write of `wv_merge` is `out`, which nothing upstream touches.

## Lesson 3 (cp.async and wgmma ordering, racecheck): OK
- **cp.async group accounting under XWG.** Every thread commits exactly one group per tile: `issue_row` commits even when it is empty. The late warpgroup commits its tile-k group inside iteration k, after its softmax.
  - So at the top of tile k, `cp.async.wait_group ST-2` still means "tile k and older have landed" for both warpgroups.
  - Then `fence.proxy.async` -> `__syncthreads` comes before any wgmma or V^T read, which covers cross-thread visibility. The rows are loaded by both warpgroups.
- **Ring reuse.** In tile k, either warpgroup refills slot (k-1)%ST. It can do so early (WG0, right after the barrier) or late (WG1, after its softmax).
  - Every reader of tile k-1 finished before tile k's `__syncthreads`: QK(k-1) was waited for in tile k-1, and V^T(k-1) was done before the barrier.
  - Neither warpgroup can be in tile k+1 while the other refills, because of the top-of-tile barrier.
- **V^T double buffer (DEFER + FP8PV, shared by both heads).**
  - Tile k writes buffer k&1 while PV(k-1) reads (k-1)&1.
  - PV(k-1) is waited for at tile k's `wgmma.wait_group 0` before tile k+1 rewrites that buffer.
  - The two warpgroups' halves are disjoint, and each named barrier `bar.sync 1+kh, 128` is per warpgroup.
- **Registers (SASS).**
  - ptxas reports 127 registers and 0 spills, with no wgmma serialization warning.
  - The PV `QGMMA ... R92/R88 (A regs) ... R56 (acc), gsb0` is left in flight across the loop back-edge.
  - I scanned the SASS from the loop top to the `WARPGROUP.DEPBAR` on both paths (non-late 0x1d80-0x3180, late 0x45d0-0x4610) and found **no writes to R56-R95** (o accumulators and P A-fragments) before the wait.
  - `FENCE.VIEW.ASYNC.S` comes before each `BAR.SYNC` that guards smem the wgmma reads.
  - The late path is specialized by the compiler: `BAR.SYNC 0x2, 0x80` sits on WG1's path, and both paths join at the PV `WARPGROUP.ARRIVE`.
- **compute-sanitizer**, run on the local emulation build (sm_120, same non-MMA code, STAGES 3) with /tmp/r8rev/san8.py.
  - The driver runs 8 launches of wv8 25089 plus the merge:
    - nsplit 132 on ctx 3000 (most splits empty);
    - nsplit 24 (1-2 tiles per split) and 5;
    - B2 with kv_scale 1/64;
    - ctx 300 with one split, and ctx 10 (a single partial tile);
    - page 16;
    - q_len 5 (zero Q rows).
  - **racecheck: 0 hazards**, both with the wv8 kernel filter and with every kernel instrumented. **memcheck: 0 errors. synccheck: 0 errors.**
  - All 8 outputs also pass the reference check.

## Lesson 4 (span guard, nearby shapes, judge-like replays): OK
- **Span guard.** It is unchanged. wv8 is reachable only for full, B1, q_len 8, tp8, page 1 with span 66.4K-103.75K. Every other key or span routes exactly as the board does. The judge's 16 tests never route to wv8; only the scored shape does, and every timed call is checked.
- **Judge-like replays** (/tmp/r8rev/jl8.py). The graph is captured once. Every replay gets fresh inputs, a 256 MB L2 flush, the replay and a full `reference.check_implementation`. **0 failures in 828 replays.**

| shape (B1, full, L8, page 1) | replays | max err | max err / bound | board WV err (same input) |
|---|---|---|---|---|
| ctx 80000 coherent (scored) | 121 | 0.042 | 0.35 | 0.0324 vs wv8 0.0321 |
| ctx 80000 soft | 101 | 0.082 | 0.55 | 0.0744 vs 0.0743 |
| ctx 80000 edges, kv_scale 1/64 | 101 | 0.111 | 0.74 | 0.0946 vs 0.0946 |
| ctx 66400 edges (bottom of guard) | 101 | 0.104 | 0.69 | 0.1011 vs 0.1011 |
| ctx 70000 normal | 101 | 0.102 | 0.68 | 0.0948 vs 0.0948 |
| ctx 75000 coherent | 101 | 0.037 | 0.34 | 0.0332 vs 0.0332 |
| ctx 90000 coherent, kv_scale 1/64 | 101 | 0.037 | 0.34 | 0.0303 vs 0.0306 |
| ctx 103700 soft (top of guard) | 101 | 0.082 | 0.55 | 0.0732 vs 0.0732 |

  - Worst row, divided by 5x the bound, is at most 0.21.
  - The errors match the board's WV to within 3e-4. They are dominated by the E4M3 query rounding that FA3 shares, so FP8 P adds nothing visible against the bound.
- **`harness_ad.py --set all --graph`:** ALL OK (39 shapes, 78 graph checks).
- **Nearby-shape speed.** H200 can't be measured here.
  - Local emulation graph timing of wv8 vs the board WV at B1 L8 full, ctx 66.4K / 80K / 92K / 103.7K: 43.0 / 49.2 / 53.3 / 57.3 us vs 47.1 / 53.3 / 59.4 / 65.5 us.
  - It is linear in ctx with no cliff, and wv8 is faster everywhere in the guard.
  - The smem (91 KB, 2 CTAs per SM) and the grid (132 x B) don't depend on ctx. The tile count per split grows from 7.9 to 12.2 across the guard.

## Issues
1. **Minor, accuracy of a claim about the fallback.** The implementer's summary and NOTES say "fallback to the board's WV if the wv8 build fails". The code does something else.
   - `_choice` falls back to `_TABLE_OLD[(False,1,8,16,2,1)] = ('hyb', (0, None))`, the FA3 64-dim hybrid. In round 4 that route took about 35 us against the board WV's 22 us.
   - This matters only if the wv8 build fails on the judge. It built in 36.5 s in both runs with the same toolchain, so the risk is low.
   - Next revision: when `_wv_module()` is available, fall back to `('wv', (132, 1))`.
2. **Minor, compile budget.** A fourth extension adds about 37 s, for about 157 s of builds per run. The judge job took 8 of its 15 minutes, so there is margin, but each extra build eats into it.
3. **Minor, size of the gain.** The geomean gain is +0.4% (1.852 -> 1.8586 / 1.8647), inside the ±1.5% interval. The per-shape gain did reproduce: full v1 judge 20.99 and 21.23 us, against the board's 22.00 and 22.17 us.
   - Submitting spends one daily run for about +0.3-0.4% on attention.
   - Whether that is worth a run is the orchestrator's decision. It is not a correctness issue.
4. **Cosmetic, also relevant for upstreaming.**
   - The `.cu` carries the round-8 lab paths: LAZY, INTV, poly-exp, the D_* diagnostics and PROF. They are not instantiated, because the switch compiles only 25089.
   - `_run_wv8` passes `ws` as the unused `prof` tensor.
   - Strip all of this before upstreaming. No change is needed for submission.
5. **Process caveat.** The wgmma, FP8-PV and XWG paths can't run locally, so the local tests used the mma.sync emulation, which shares every non-MMA line. The H200 path is covered by:
   - the SASS checks above;
   - the H200 lab `_self_check`: err 0.00223 vs board WV 0.0019;
   - two judge runs in which every timed call was reference-checked.
