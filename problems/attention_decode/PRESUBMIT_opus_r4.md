# PRESUBMIT review (Opus): cand_r4_frozen_b.py (round 4)

Job 4f8f533659094838 (check, done): 1.8462x [1.818, 1.874], 16/16. Board file: cand_r3_frozen_sync.py (run 3c5aa617, 1.737x).
Reviewed 2026-10-24 ~12:00 UTC. Scripts and logs: /tmp/r4rev/.

**Verdict: CLEAN.** No blockers. Four minor items and some notes are below. None of them needs a change before submitting.

## Proof that the file is what the check ran
- `dev/okc_hash.py 4f8f533659094838 problems/attention_decode/cand_r4_frozen_b.py` -> MATCH (status=done).
- `dev/okc_hash.py 4f8f533659094838 h200/candidates/attention_decode/round4/22_r4_frozen_b.py` -> MATCH.
- sha256 c4824ba2... is the same for both files and matches the round-4 notes. mtime 11:00:58 UTC is before created_at 11:04:43 UTC.
- The judge log prints the same table as a local import:
  `fB1L1:sl/n2/c132/p; fB1L8:wv/s132/d; ... sB1L1:sl/n16/p; sB1L8:wv/s33/d/f; ...`.

## What changed vs the board file (diff read line by line)
Lines 1-1813 are unchanged: K1, C1 and hybrid. The changes:
1. **SL kernel**
   - Any cluster size (r_lo/rpc by division instead of shifts).
   - `ncl > 1` (SL-full): the key range is split over ncl clusters, partials go to the `ws`/`wsl` workspace, and a new
     `sl_merge` kernel is launched with PDL.
   - `push` decode merge: st.async plus an mbarrier complete_tx, instead of cluster barrier plus DSMEM pull.
   - Page-table loads of the first 3 tiles hoisted.
   - Merge loop grouped by 4 ranks.
   - The MINB template parameter.
   - The r3 race fix is present: `cp.async.wait_group 0; __syncthreads(); store; __syncthreads()`.
2. **WV**: a new WGMMA verify kernel (`wv_kernel<DEFER, FUSE>`) plus `wv_merge` (PDL), with host code, `_wv_ok` and `_run_wv`.
3. **Routing**
   - Table entries: full d1 -> `sl (2,0,8,132,1)`, full v1 -> `wv (132,1)`, sliding v1 -> `wv (33,3)`; sliding d1/d16/d32
     get push; d16 n6, v16 n6/w16, d32/v32 n7.
   - `_choice` falls back to `_TABLE_OLD`/hyb if WV can't build. Pre/post/hybrid/h128 code moved but is unchanged.
4. **Lab code**: the `_tune_sl` config lists were extended (never called). `_init` builds WV at import.

## Rules and integrity: OK
- **Frozen.** `TUNE = False` and `TUNE_SL = False`. `LAB_SL` and `_lab_wv` are not defined, so no lab or tune code runs.
  Import builds three extensions (c1/sl/wv, about 100 s on the judge) and prints the table.
- **Allowed host work.** `_sl_geom` runs cudaOccupancyMaxActiveClusters and cudaFuncSetAttribute once per shape key.
  These are deterministic feasibility queries, not timing, and were accepted in r3.
- **Lesson 1 (no derived-precision weight copies): not applicable.** This problem has no weights. Nothing
  input-derived is cached:
  - `_SL_GEOM` is keyed by config and page-table shape.
  - `_STATE["invf"]` is keyed by rope_theta, which comes from config.
  - `ws`/`wsl`/`out` are `torch.empty` inside the call (graph pool).
- **Graph-safe.** There are no host syncs and no branching on input values. Capture-first (no eager warm-up, fresh
  process; `capfirst.py`) passes on all four new routes.
- **Precision**
  - SL keeps q in f16 (finer than E4M3).
  - WV rounds rms(q) to E4M3 before the qk factor. This is exactly the reference's FP8 path and FA3/SGLang's. K/V
    e4m3->f16 is exact, P is f16 (FA3 uses FP8 P), and accumulation and partials are FP32.
  - The cache stays FP8. Output is bf16.
- **Every key.** SL-full tiles cover [0, seq+L). WV covers [lo, seq+L) with per-row window masks.
- **No forbidden constructs.** No imports of the reference, no processes, no network, no harness access, no timing
  patches.

## Correctness and robustness
### Lesson 2 (PDL): OK, verified in sm_90a SASS
- Build: `nvcc -O3 -arch=sm_90a -cubin` of the extracted sources, then `cuobjdump -sass`.
- `sl_merge`: the only loads before `ACQBULK` (griddepcontrol.wait) are the bf16 gate, an input (`LDG.E.64`), and v_scale
  (`LDG.E.CONSTANT`). Every ws/wsl load is `LDG.E.STRONG.GPU` after `ACQBULK`.
- `wv_merge`: the same. The gate load comes before `ACQBULK`; all partial loads come after it.
- The primaries (`sl_kernel`, `wv_kernel`) are launched without the PDL attribute. The SL kernel has a cluster
  attribute only, and wv is launched with `<<<>>>`. They contain no `ACQBULK`; they only trigger (`PREEXIT`).
- The secondary launches only after every primary CTA has triggered, so it cannot deadlock waves. Its only global
  write is `out`, which the primary never touches: the `ncl > 1` SL path returns before the output store.
- The pre-kernel -> wv_kernel edge is an ordinary stream dependency.

### Lesson 3 (cp.async, barriers and proxies): OK
- **SL**: unchanged from r3_sync (wait_group 0 -> `__syncthreads` -> new-token store -> `__syncthreads`).
- **WV**: each tile runs `cp.async.wait_group STAGES-2` -> `fence.proxy.async.shared::cta` -> `__syncthreads` before
  any wgmma read or FUSE patch. The FUSE new-token rows are zero-filled by other threads' cp.async. The owner
  patches them only after that barrier, then fences and runs `__syncthreads` again.
  - V^T writes use fence.proxy.async plus a per-warpgroup named barrier.
  - Slot reuse is safe: QK of tile k is waited for (`wgmma.wait_group 0`) before the barrier that precedes refilling
    slot k.
  - With DEFER, V^T is double-buffered. The in-flight PV(k-1) reads the other buffer, and `o`/`pa` are touched only
    after the wait.
  - SASS: QGMMA/HGMMA with WARPGROUP.ARRIVE and DEPBAR, `FENCE.VIEW.ASYNC.S` before each `BAR.SYNC`. ptxas printed no
    wgmma-serialization warning. 118-128 regs, no spills.
  - This is the CUTLASS cp.async+GMMA pattern.
- **Push merge**: mbarrier init -> `fence.mbarrier_init.release.cluster` -> arrive.relaxed. Pushers start only after
  the phase-1 cluster wait. The receiver waits with `try_wait.parity.acquire.cluster` before reading its staging, and
  the final cluster wait keeps every CTA alive until all pushes have landed.
  - The expect_tx count was checked by exhaustive simulation (`sim` in this review) for R 16/128, NS 1..16 and L 1..8.
    The owner is always correct, slots are unique and below R+16, and expected bytes equal received bytes.
  - A complete_tx that arrives before expect_tx is legal, because tx-count may go negative while one arrival is still
    pending.
- **compute-sanitizer** (`san4.py`, 57 launches):
  - SL push decode at n16/8/6/7/4 (page 1/16, kv 1/64, short contexts).
  - SL-full push and pull + sl_merge at ncl 132/40/12/8 (including ctx 300, where most clusters are empty, and page 64).
  - SL-full verify.
  - WV emulation, variants 0-3, nsplit 5..132, sliding and full + wv_merge.
  - Results: **racecheck 0 hazards, memcheck 0 errors, synccheck 0 errors.** All 57 also pass the reference check.
  - Caveat: the wgmma instructions and descriptors are H200-only. Locally WV runs as the WV_EMU mma.sync build, which
    shares every non-MMA line (loads, masks, FUSE, merge). The wgmma path is covered by the judge, which passed
    16/16 plus every timed call on both WV shapes.

### Lesson 4 (span guard, nearby shapes, judge-like replays): OK
- **Span guard.** `_table_choice` keeps the 0.8-1.25 guard.
  - WV is reachable only for B=1, q_len 8, page 1, tp8. Full layers need a span of 66.4K-103.75K; sliding layers need
    ctx >= ~1640.
  - Push and SL-full are reachable only from the four page-1 decode table keys. Other batch sizes, pages and q_lens
    take the r3 heuristics (no push) or the old routes.
- **`harness_ad.py --set all --graph`**: 39 shapes x (eager + 2 fresh-input graph replays): ALL OK (78/78).
- **Judge-like replays** (`jl.py`): capture once, then for every replay fresh inputs, an L2 flush, replay and a full
  reference check. **0 failures in 2,380 replays (24 shapes)**:

| route | shapes (replays) | worst err |
|---|---|---|
| sl/n2/c132/p (full d1) | ctx 80000 coherent (120), 66500 soft, 103000 soft, 80000 edges + kv 1/64 (100 each) | 0.0087 |
| wv/s132/d (full v1, emu) | ctx 80000 coherent (120), 66500 edges, 103000 soft kv 1/64 (100 each) | 0.104 (bound 0.15) |
| wv/s33/d/f (sliding v1, emu) | ctx 80000 (120), 1640, 2041, 2047, 2049 edges, 2100 edges kv 1/64, 5000 (100 each) | 0.096 |
| sl/n16/p (sliding d1; runs as n8 locally) | ctx 80000 (120), 1640 edges, 2048 edges kv 1/64, 5000 (100 each) | 0.0085 |
| sl/n6/p, sl/n7/p (d16, d32) | B16/B32 agentic ctx 1700 edges, 6000 (+kv 1/64) (100 each) | 0.0062 |
| sl/n6/w16, sl/n7 (v16, v32) | B16 ctx 1700 edges, B32 ctx 6000 (50 each) | 0.0055 |

WV's errors (0.03-0.10) are the FP8-query rounding. They track the reference's own E4M3 error (for example 0.069 vs
0.069 on sliding v1, against a bound of 0.15), as FA3's would.

## Issues
1. **Minor, performance on nearby shapes, H200 estimate: full d1 near the top of the span guard.**
   - Where: `_TABLE` full B1 L1 `sl (2,0,8,132,1)` and `_sl_geom`.
   - Evidence: smem = 8192·maxt + 10384 B. Two CTAs per SM need smem <= 115712, so maxt <= 12, which means
     ctx <= ~101.4K. For ctx 101.4K-103.75K (the top ~2% of the guard), maxt = 13 and the kernel runs at 1 CTA/SM:
     264 CTAs in 2 waves. That is probably about 1.5x the kernel time there, but still clearly faster than SGLang
     (about 41 us extrapolated). It is correct (ctx 103000 passed 100 replays; locally it uses n4 because of the
     99 KB smem limit).
   - Fix (next revision only): cap the full-layer upper guard at about 1.2, or let `_sl_geom` raise ncl until
     2 CTAs/SM fit.
2. **Minor, robustness: SL-full is the first path that reads the zero `invf` tensor (theta 0).**
   - Where: line 2860, `_inv_freq(..., 0.0)`. It is created lazily; C1, K1 and pre gate RoPE on a flag and never read it.
   - Evidence: if the first full-layer call of a process happened inside a graph capture and a *different* graph
     replayed before that one, the zeros would not yet have been written (the memset only runs as a node of the
     first graph).
   - This doesn't happen in practice: the judge's tests run full-layer shapes first, and capture-first replays pass.
   - Fix (next revision): add `_inv_freq(_dev_state(dev), 0.0, dev)` to `_init`, next to the 500000 one.
3. **Minor, speed: push merge on sliding d1 and full d1 measured slower on the judge, 2 of 2 times each.**
   - Judge timings (us):

     | shape | push (5e8f950e, 4f8f5336) | no push (b3dde664/a653b762, bc0a28ca) |
     |---|---|---|
     | sliding d1 | 6.62, 7.23 | 6.19, 6.60 |
     | full d1 | 18.50, 17.86 | 15.86, 16.33 |

   - With the d1 load weights (46 sliding / 16 full), 23_ (no push on those two shapes) would score about +1.5% to
     +2.3% overall.
   - 23_ is unchecked. Submit 22_ now; A/B 23_ on the H200, or run one judge check of 23_ before swapping. This is not
     a correctness issue.
4. **Minor, process: parts of the H200 code can't be executed locally.**
   - Where: the wgmma descriptors/instructions and SL n16 push (16-CTA clusters fall back to n8 here).
   - They are covered by the judge (scored shapes, every timed call checked), by the push index simulation, and by
     the shared-code tests above.
   - If the H200 session runs, `r4/test_wv.py` and a cold-L2 replay loop like `jl.py` on the WV and n16/p routes
     would close this.
- Nit: `TORCH_CHECK(ncl <= 32*MG_MAXP)` in `sl_launch` runs after the sl_kernel launch. It is unreachable, because
  `_sl_geom` returns None for ncl > 192.
- Nit: `sl_kernel<false,8,3>` (nw=3) spills 20 B on sm_90a. No table entry or heuristic uses it.
- Nit: the frozen file still carries about 900 lines of lab and tune code that never runs (`_tune`, `_tune_sl`,
  `_sgl_replica`, ...). This is harmless, but a cleaner file is easier for the final reviewers to read.

## Evidence index (/tmp/r4rev)
`harness_all.log` (78/78), `jl.py` + `jl1.log` (2,380 cold-L2 replays), `san4.py` + `san_{racecheck,memcheck,synccheck}.log`,
`capfirst.py`, `sl_dev.cu`/`wv_dev.cu` -> `sl90.cubin`/`wv90.cubin` (sm_90a SASS: `slm.sass`, `wvm.sass`, `k.sass`).
