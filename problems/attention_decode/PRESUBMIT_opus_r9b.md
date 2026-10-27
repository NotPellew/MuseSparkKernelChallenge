# PRESUBMIT review (Opus): cand_r9_frozen_b.py (round 9, WV9)

- **Check:** job c94d30f8ae544244, done: **1.9850x [1.955, 2.025], 16/16 passed**, checks flagged [] / rejected [].
- **Board file:** cand_r4_frozen_d.py (1.852x). Previous lead: cand_r8_frozen_a.py (Opus + Kimi CLEAN, never submitted).
- **Reviewed:** 2026-10-25, 03:15-05:10 UTC. No okc check or submit was spent; only read-only `okc status`. The reviewed
  file was not modified. Scratch: /tmp/r9brev/ (extracted sources, sm_90a SASS, scanners, drivers; logs in run/).

**Verdict: CLEAN for correctness and rules (lessons 1-3 and 5-9 clean, lesson 4 correctness clean), with one MAJOR
nearby-performance item under lesson 4 (M2).** Nothing in the file is wrong and nothing has to change for it to be a
legitimate submission. But the judge has already measured
(round-10 lab R10-2, job 41c942ba86d041fe, r9b's exact WV9 path) that on **mixed-length full-verify batches**
(B16/B32, ctx ~16.6K-26K, which the span guard cannot tell apart from the scored agentic shapes) r9b's static split
runs **1.32-1.52x slower than the board's FA3 h128 route**, an estimated 0.84-0.96x of SGLang. On every other measured
nearby shape it is 1.18-1.22x faster than the board route (B16/B32 ctx 64K/96K, kv 1/64, fixed lengths) and
1.11-1.18x faster than wv8 at B1 (ctx 67K/103K), all with 0 bad replays.
- **Recommendation:** if cand_r10_frozen_d.py (check 4a2709e2, 2.034x; full v16/v32 on the token-uniform TU split,
  which R10-4 measured 1.87-2.77x faster than r9b's static split on the mixed band) passes its own pre-submit
  review, submit that instead. r9b remains a safe fallback: correct, rules-clean, +7.2% on the scored shapes, with
  M2 as a known weakness that a "closer look" would see as a static-split limitation, not gaming.
- The other items (section 6) are minor: the real-path sanitizer run is still owed (M1), import builds take 195 s
  (M3), a pre-existing fallback nit (M4), dead code for upstreaming (M5), and invariants to keep (I1).
- Kimi's independent review of the same file is CLEAN as well (dev/research/kimi_presubmit_attention_r9b.md, 03:52 UTC).

What was checked, in one line each:
- hash MATCH; the r9 delta = 4 small routing hunks + the WV9 section, on top of r8a (byte-identical lines 1-3104).
- WV9 read in full: barrier counts 64 / 64 / 320 match the arrivals, parity cannot alias, every consumer and
  transposer thread releases each stage once, cp.async -> mbarrier -> transposer -> consumer visibility with the
  consumer-side proxy fence, V^T WAR through empty -> landed, wgmma wait placement in SYNC and OVL.
- sm_90a SASS (nvcc 13.4): 168 regs, 0 spills, no C7514; no non-wgmma access to in-flight accumulator/P registers;
  merge: only gate loads before ACQBULK; wv9_kernel has no ACQBULK and is not PDL-launched.
- Sanitizers (emulation build, 10 launches incl. empty splits, partial tiles, page 16, q_len 5): racecheck 0
  (sync-load build and cp.async build), memcheck 0, synccheck 0.
- 1,212 judge-like replays on 12 WV9 shapes (scored, guard edges, kv 1/64, mixed spread): 0 bad; out-of-guard
  neighbours route to the board's code; harness all ALL OK; capture-first PASS.
- H200, r9b's exact path at 15 nearby shapes (R10-2 41c942ba, read from its log): 0 bad replays; 1.11-1.22x faster
  than the board route except the mixed band (0.66-0.75x, M2).
- Import builds 194.7 s; job 512 s of 900 s; there is no prepare_s for this problem.

## 1. Proof that the file is what the check ran
- `python3 dev/okc_hash.py c94d30f8ae544244 problems/attention_decode/cand_r9_frozen_b.py` ->
  **MATCH** job=c94d30f8ae544244 problem=muse_attention_decode status=done.
- md5 4a8212c5d073138cba5fb2c85060dde5 is identical for the file and the pin
  h200/candidates/attention_decode/round9/41_r9_frozen_b.py. File mtime 23:28:54 UTC (10-24) < job created_at 23:43:37 UTC.
- The judge log prints the table a local import prints: `fB1L8:wv9/s132/bn64/st6/ld2/ovl`,
  `fB16L8:wv9/s8/bn128/st4/ld2/sync`, `fB32L8:wv9/s4/bn128/st4/ld2/sync`, every other entry as the r8 file;
  `[wv9] built in 37.0s (wgmma)`. The judge profile shows `wv9_kernel<128,4,2,0,0>` (fB16 120.3 us, fB32 226.0 us) and
  `wv9_kernel<64,6,2,1,0>` (fB1 12.3 us), each with `_pre_kernel` + PDL `wv9::wv_merge`.

## 2. What changed against the board file (diff read line by line)
`diff cand_r4_frozen_d.py cand_r9_frozen_b.py` = r8a's 6 hunks (reviewed CLEAN by Opus 21:30 and Kimi 00:11; lines
1-3104 of r9b are byte-identical to r8a) + the r9 hunks:
1. `_TABLE_R8 = dict(_TABLE)` then three `wv9` entries: full verify B16 -> (8, (128,4,2,0,0)) BN128 ST4 NLD2 SYNC,
   B32 -> (4, same), B1 -> (132, (64,6,2,1,0)) BN64 ST6 NLD2 OVL. Keys are exact (full, B in {1,16,32}, q_len 8,
   tp8, page 1) and the unchanged span guard 0.8-1.25 x 83000 of page-table capacity.
2. `_choice`: wv9 + `not _wv9_ok` -> `_TABLE_R8` entry (B16/B32: FA3 h128 ns16/ns8 = the board's routes; B1: wv8
   s132/25089 = r8a's route, which falls back to `_TABLE_OLD` hyb if the wv8 build fails), then the existing wv8/wv/sl
   guards. A `wv9` result from `_choice0` cannot survive (explicit hyb/k1 net).
3. `kernel_fn` dispatch and `_fmt`.
4. The WV9 section (`_WV9_CU`, `_WV9_DECL`, `_wv9_module`, `_cid9`, `_wv9_ok`, `_run_wv9`) and `_wv9_module()` in
   `_init`. Its own extension `ad_wv9_<sha>`, flags `-O3 -gencode=arch=compute_90a,code=sm_90a`.
- `_WV9_CU` = r9/wv9_lab3.cu (the source R9-2 measured) minus the XU microbench, the occupancy helper and the lab config
  list (`diff`: only those 3 blocks + the 2-entry `WV9_CFGS`). Instantiated: `(64,6,2,1,0)`, `(128,4,2,0,0)` (VAR 0:
  no PROF / FUSE / TU / diagnostics). `wv_merge` = wv8's merge plus a `p.tu_bn` branch that is dead at tu_bn = 0
  (`diff` of the two merges).

## 3. WV9 read in full (independent of the o9h review)
Roles (384 threads, 1 CTA/SM): WG0 warp 0 and warp 3 = loaders (lw 0/1), warps 1-2 = V transposers, WG1/WG2 =
consumers (kv head wg-1, M = 64 rows = 8 tokens x 8 q heads).

| barrier | init | arrivals per tile | waiters (parity) |
|---|---|---|---|
| landed[s] | 32 x NLD = 64 | 64 x `cp.async.mbarrier.arrive.noinc` (one per loader lane, after its 16-B copies of the tile; the Q tile's copies precede tile 0's arrive) | transposers, `(k/ST)&1` |
| full[s] | 32 x NTR = 64 | 64 transposer threads, after V^T STS + `fence.proxy.async` | 256 consumers, `(k/ST)&1`, then `fence.proxy.async` |
| empty[s] | 256 + 64 = 320 | 256 consumers (once per tile, after the PV `wgmma.wait_group 0`) + 64 transposers (after their Vraw reads) | loader, for k >= ST, `((k/ST)-1)&1` |

- **Phase parity / no aliasing.** landed(s) round r+1 needs empty(s) round r, which needs the transposers' arrive after
  their landed(s) round-r wait; full(s) round r+1 needs landed round r+1, hence empty round r, hence every consumer's
  release after its full round-r wait; empty round r+1 needs full round r+1. So no barrier can run a phase ahead of
  any of its waiters: the 1-bit parity is sufficient for any ST (ST-generic `k % ST`, `(k/ST)&1`).
- **Release by ALL consumers incl. transposers.** Every consumer thread arrives once per tile in SYNC (after
  `wait<0>` of PV(k)) and in OVL (release(k-1) after `wait<0>` inside the loop, release(nt-1) in the epilogue,
  prologue tile 0 released at k = 1). Transposers arrive empty after `full`. 256 + 64 = init count.
- **cp.async -> mbarrier visibility.** Loader copies complete-before the noinc arrive; transposer acquires landed,
  releases full; consumers acquire full (transitive release/acquire chain) and execute `fence.proxy.async` before
  the wgmma (generic cp.async writes -> async-proxy reads). V^T is additionally fenced writer-side by the
  transposers. SASS: `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` right after every consumer `SYNCS.PHASECHK` on full.
- **WAR on stages.** K[s]/Vraw[s] are refilled only after empty(s) (all 256 consumers past `wgmma.wait_group 0` of
  the tile's PV and QK, and all 64 transposers past their Vraw reads). V^T[s] is rewritten by the transposers only
  after landed(s) of the next round, i.e. after that same empty(s) -> no consumer still reads V^T[s].
- **wgmma fence/commit/wait.** SYNC: `wgmma.fence` -> 2 QK -> commit -> wait 0; softmax; fence -> BN/32 PV -> commit
  -> wait 0 -> release. OVL: QK(k) commit, PV(k-1) commit, `wait<1>` retires QK(k) (groups retire in order),
  softmax(k), `wait<0>` retires PV(k-1), then release(k-1), rescale, pack P(k). `static_assert(MODE==0 || ST>=2)`;
  the OVL consumer holds at most stages k-1 and k, the loader needs k-ST released -> no deadlock for ST >= 2.
  SASS register scan (sm_90a, below): no instruction other than QGMMA reads or writes the in-flight accumulators or
  P fragments between issue and the matching `WARPGROUP.DEPBAR`.
- **Empty splits.** `nt = 0` (ntile < nsplit) in every role from the same `seq` load -> no waits, no arrives;
  consumers write o = 0, wsl = -inf (`l > 0` guards `rcp`/`log2`); the merge weights them 0. A split whose only tile
  starts after `seq + j` gives the row m = -inf, P = ex2(-inf) = 0, l = 0 -> the same empty partial, no NaN.
- **Page-table walk and tails.** Entries are loaded 2 tiles ahead (`ptload`) with `tv` (tile < nt) and
  `idx < seq + L`; rows past the request end get `pv = -1` -> src-size 0 zero-fill at row 0 (valid address), so a
  zero K row gives S = 0 (then masked) and a zero V row cannot inject an E4M3 NaN into PV. The row mapping (erow,
  `rb + 4 NLD i`, swizzle `c ^ (r & 7)`) was checked by hand for NLD 1/2, BN 64/128, any power-of-two page.
- **Masks.** Per row `hi = seq + j` (causal), window `lo` (unused on full layers); the mask is applied when
  `i0 + BN - 1 > seq` or `i0 < lomax`, i.e. on every tile that can hold a key outside some row's range. Every key in
  [0, seq + j] of every row is attended (splits partition [0, ntile), tiles cover [0, seq + L)).
- **Layouts.** Q/K/V^T tiles are 1024-aligned (stage strides 24576 / 49152, Q at 147456 / 196608, V^T at +2 TB and
  kh x 8192); SW128 K-major descriptors with SBO 1024 and +32 B k-steps. The FP8PV transpose key permutation equals
  the P A-fragment order for BN 128 (`cu = 2 ks + hh`, per-head V^T tiles) as for wv8's BN 64.
- **Smem / regs.** BN64 ST6 156,840 B, BN128 ST4 205,944 B (<= 227 KB, 1 CTA/SM). ptxas sm_90a: 168 regs
  (= 65536/384 rounded to 8; setmaxnreg 56 x 128 + 224 x 256 = 64,512 = 168 x 384, so the `inc` can always be
  satisfied), 0 spills, no C7514. Invariant: the 56/224 split relies on the 384-thread launch bound giving 168.
- **Merge.** One CTA per (b, j, h); <= 192 splits (`MG_MAXP` 6, TORCH_CHECK and `_wv9_ok`); all `ws`/`wsl` slots of
  rows j < L are written by every CTA of every call (no stale reads from the graph pool).

## 4. Lessons 1-9
- **L1 (weights): n/a, clean.** No weights in this problem; nothing input-derived is cached. New allocations are
  per-call `ws`/`wsl` (FP32 partials) and `out` in the graph pool, q8 is E4M3 (as FA3). `_WV9` caches only the module
  and its compiled config ids; `_dev_state` only the theta-keyed RoPE table (created in `_init`).
- **L2 (PDL): clean, verified in sm_90a SASS** (nvcc 13.4, `-O3 -gencode=arch=compute_90a,code=sm_90a -cubin`, explicit
  instantiations of both configs; /tmp/r9brev/wv9.sass).
  - `wv9::wv_merge`: before `ACQBULK` only 2 x `LDG.E.64` of the gate rows (from `qkv`, an input no predecessor writes)
    and, inside the dead `tu_bn` branch, one `LDG.E.CONSTANT` of `seq` (input). All 12 `ws` / 6 `wsl` loads are
    `LDG.E(.128).STRONG.GPU` after `ACQBULK`; even `v_scale` (`__ldg`) was sunk after it.
  - `wv9_kernel` (both configs): no `ACQBULK`; `PREEXIT` right after the mbarrier-init `BAR.SYNC`. It is launched with
    `<<<>>>` (no PDL attribute), so it is stream-ordered after `_pre_kernel` (Triton, writes q8 and the new K/V rows).
    Invariant (as o9h i3): the merge's pre-wait gate loads are correct only while wv9_kernel itself is never
    PDL-launched.
  - Grid sizes 128 / 128 / 132 CTAs at 1 CTA/SM with 64,512 registers per CTA: early-launched merge CTAs (80 regs x
    256) cannot co-reside on a WV9 SM; they can only wait, and PDL launches them only after every primary CTA has
    triggered, so no starvation either way.
- **L3 (async copies, barriers, wgmma, sanitizers): clean.** Protocol in section 3. SASS (both configs): QGMMA
  64x128x32 x2 + 64x64x32 RS x4 (BN128 SYNC), 64x64x32 x2 + RS x2 per tile (BN64 OVL, loop + prologue + epilogue = 8),
  `WARPGROUP.DEPBAR.LE gsb0 0x1` then `0x0` in the OVL loop, `USETMAXREG` DEALLOC 0x38 / TRY_ALLOC 0xe0,
  `ARRIVES.LDGSTSBAR.64.ARVCNT` after the tile's 32/64 `LDGSTS`, which all sit after the loader's empty
  `SYNCS.PHASECHK`; the consumers' empty `SYNCS.ARRIVE` follows the PV `DEPBAR.LE 0x0` in SYNC, OVL loop and OVL
  epilogue. 0 LDL/STL. Register-hazard scan (/tmp/r9brev/regscan.py): between each QGMMA issue and its DEPBAR no
  non-wgmma instruction reads or writes the accumulators (o R56-R87 / R88-R119, S R24-R55 / R24-R87) or the P
  A-fragments (R88-R95 / R24-R39): 0 hits in all 6 windows.
  compute-sanitizer (CUDA 13.4, RTX 5070 Ti, the exact file's `_WV9_CU`, `--kernel-name kns=wv9` = wv9_kernel and
  wv9::wv_merge; driver /tmp/r9brev/san9.py, 10 launches, each output reference-checked and passing): B16 ctx 3000
  s8 (BN128), B32 ctx 2000 mixed s4 (skewed lengths, empty splits), B16 ctx 20000 edges s8, B2 ctx 10 s8 (one
  partial tile, 7 empty splits per request), B2 ctx 5000 page 16 kv 1/64 s4, B1 ctx 3000 s132 BN64 OVL (85 of 132
  splits empty), B1 ctx 20000 edges s132, B1 ctx 4000 q_len 5 (zero Q rows), B1 ctx 1000 s3 (5-6 tiles per CTA, ring
  wraps), and `kernel_fn` on the routed B1 ctx 70000 s132.

  | tool | build | result |
  |---|---|---|
  | racecheck | `-DWV_EMU -DWV9_SYNC_LOAD` (sync 16-B copies + plain mbarrier arrive: the sanitizer can follow the ordering) | **0 hazards** |
  | racecheck | the file's own cp.async emulation build, `--racecheck-memcpy-async no` | **0 hazards** |
  | memcheck | the file's own cp.async emulation build | **0 errors** |
  | synccheck | the file's own cp.async emulation build | **0 errors** |
  | racecheck positive control | cp.async build, async-copy tracking on | the implementer's runs with the same `kns=wv9` filter reported the known cp.async.mbarrier class (/tmp/r9lab/all1.log 570 errors, all2.log 17 / 8), so the filter does instrument WV9; my own control OOM'd at the 8 GB cap with all 10 cases and a 2-case rerun was still queued on the GPU lock at return (/tmp/r9brev/run/run3.log) |

  The emulation shares every non-MMA line (roles, mbarriers, cp.async ring, transposer, masks, merge) but runs
  mma.sync instead of QGMMA, no setmaxnreg, and ST 3/1 instead of 6/4 (`_cid9`; the 5070 Ti has 99 KB of smem).
  The real sm_90a path is covered by the SASS checks above and by the judge (every timed call reference-checked).
- **L4 (span guards, nearby shapes, judge-like replays):** guards unchanged from the board (0.8-1.25 x 83000 of
  page-table capacity, exact (full, B, q_len 8, tp8, page 1) keys) plus `_wv9_ok` (tp8 heads, head_dim 64, q_len 1-8,
  window <= 4096, power-of-two page, 1 <= ns <= 192, a compiled config).
  Local evidence (emulation route `_cid9`: BN128 ST1 SYNC / BN64 ST3 OVL; same split, masks, page walk, merge):
  - **Judge-like replays** (/tmp/r9brev/jl9.py: `kernel_fn` captured once per shape with r9b's own routing; every
    replay = fresh inputs from `reference.generate_input` copied into the captured buffers + 256 MB L2 flush +
    replay + full `reference.check_implementation`): **12 WV9 shapes x 101 = 1,212 checked replays, 0 bad.**

    | route | shape (full, q_len 8, page 1) | bad | max err / bound | max worst-row / (5 bound) | seq range seen | replays with empty WV9 splits |
    |---|---|---|---|---|---|---|
    | wv9 s8 BN128 SYNC | B16 agentic 80K coherent (scored) | 0/101 | 0.341 | 0.231 | 74.0K-86.0K | 0 |
    | wv9 s4 BN128 SYNC | B32 agentic 80K coherent (scored) | 0/101 | 0.340 | 0.210 | 74.0K-86.0K | 0 |
    | wv9 s132 BN64 OVL | B1 80K coherent (scored) | 0/101 | 0.345 | 0.129 | 80.0K | 0 |
    | wv9 s8 | B16 agentic 80K soft, kv_scale 1/64 | 0/101 | 0.507 | 0.164 | 74.0K-86.0K | 0 |
    | wv9 s4 | B32 agentic **62K** edges (low guard edge, span 0.803) | 0/101 | 0.607 | 0.212 | 57.4K-66.6K | 0 |
    | wv9 s8 | B16 agentic **96K** normal (high edge, span 1.243) | 0/101 | 0.626 | 0.220 | 88.8K-103.2K | 0 |
    | wv9 s132 | B1 **66,392** edges (span exactly 0.8) | 0/101 | 0.675 | 0.182 | 66,392 | 0 |
    | wv9 s132 | B1 **103,742** soft kv 1/64 (span exactly 1.25) | 0/101 | 0.562 | 0.143 | 103,742 | 0 |
    | wv9 s8 | B16 **mixed** 20K coherent | 0/101 | 0.362 | 0.172 | 299-80,000 | 8 |
    | wv9 s4 | B32 **mixed** 22K soft | 0/101 | 0.485 | 0.174 | 330-88,000 | 2 |
    | wv9 s132 | B1 **mixed** 20K normal | 0/101 | 0.683 | 0.195 | 992-80,000 | 32 |
    | wv9 s8 | B16 agentic 70K edges kv 1/64 | 0/101 | 0.611 | 0.213 | 64.8K-75.2K | 0 |

    The higher err/bound rows are the soft/normal/edges distributions (FP8-query level, as the board's routes on
    the same dists); no row approaches the bound.
  - Out-of-guard neighbours route away from WV9 as intended (5 shapes x 11 replays, 0 bad): B16 agentic 100K
    (width 107.5K > 1.25 x 83K), B24 80K, B1 60K, B16 page 64, B16 q_len 7 -> the board's code (locally C1, on the
    judge FA3 h128 / hyb as on the board).
  - `harness_ad.py --set all --graph` (16 judge tests + 12 scored + nearby, eager + 2 graph replays each): ALL OK.
  - **Capture-first** (/tmp/r9brev/capfirst9.py, fresh process, the first `kernel_fn` of the route inside
    `torch.cuda.graph`, i.e. `cudaFuncSetAttribute` + first launch in capture, then 5 fresh-input replays checked):
    B1 80K s132 PASS 5/5, B16 80K s8 PASS 5/5.
  - H200 (judge): the 3 scored shapes with 58-60 reference-checked timed calls each in c94d30f8 (plus F1's OVL
    variant and decode o9h in-layer), and r9b's exact WV9 path at 15 nearby shapes in the round-10 lab R10-2
    (41c942ba, 60-100 checked replays each, 0 bad; section 5). **Speed at the mixed band is the one lesson-4 finding
    (M2).**
- **L5 (rules): clean.** Frozen: `TUNE = TUNE_SL = False`, `FORCE = None`, no `LAB_SL` / `_lab_wv`; VAR 0 everywhere.
  Grep of the file: no reference/checks import, subprocess, os.system, socket, frame access, env reads or timing
  patches; `torch.cuda.synchronize`/`Event` appear only in the dead TUNE helpers (as on the board). Graph-capturable:
  no host syncs, no branching on values (seq lengths are read on the device); capture-first passes (L4).
  Precision: q = rms(q) -> E4M3 (FA3), P = E4M3 x 2^8 SATFINITE (FA3's FP8 PV; <= 256 < 448), l from the unrounded
  FP32 P, FP32 accumulation/partials/merge, FP8 cache unchanged, BF16 output. Every key attended (section 3).
  Native code only via load_inline. Upstreamable: a real kernel (paged FP8 GQA verify, both kv heads per 128-B row
  gather, page-table ring, warp specialization), nothing judge-specific.
- **L6 (build-failure fallbacks): clean.** wv9 build fails or `_wv9_ok` false -> B16/B32: FA3 h128 ns16/ns8 (the
  board's route); B1: wv8 s132 (r8a's route, reviewed CLEAN, judge-checked twice), and if wv8 is also unusable,
  `_TABLE_OLD` hyb (r8 review item 1: the board's `wv` would be the faster net; pre-existing, cosmetic).
- **L7 (noise): the gain is real.** The three WV9 shapes moved far outside their earlier samples, the 9 unchanged shapes
  sit within noise of the board:

  | judge median us | board r4d b33a05d0 (scored) / 1c880d5c | r8a 4f2b5307 | r9a F1 bfec3e8c | **r9b F2 c94d30f8** |
  |---|---|---|---|---|
  | full v16 | 161.46 / 162.47 (h128) | 160.88 (h128) | 135.76 (WV9 OVL) | **133.62** (WV9 SYNC) |
  | full v32 | 297.38 / 298.52 (h128) | 296.44 (h128) | 256.09 (WV9 OVL) | **249.67** (WV9 SYNC) |
  | full v1 | 22.00 / 21.48 (wv) | 20.99 (wv8) | 21.31 (wv8) | **18.10** (WV9 BN64 OVL) |

  (NOTES and ROUND9_REPORT call r8a's 4f2b5307 numbers "board"; the scored board numbers are b33a05d0's.)

  The R9-2 lab measured the same configs paired against the board route in one run on two seeds (-18%/-17%/-12%).
  Judge run-to-run spread of WV9 calls is tight: worst/median 1.016 (fB16), 1.010 (fB32), 1.048 (fB1) over 58-60
  timed calls each, every one reference-checked.
- **L8 (prepare/import time): ok, minor.** attention_decode has no `prepare()`; the builds run at import and count
  toward the 15-minute run. c94d30f8: c1 45.3 + sl 38.7 + wv 37.1 + wv8 36.6 + wv9 37.0 = **194.7 s** (r9 labs
  167.7-205.8 s); the whole job (tests, 12 timed shapes, profile) took 512 s of 900 s. There is no `prepare_s` in this
  problem's result JSON. On a slow node (+15%) the builds reach ~225-235 s, still far from any limit seen.
  Concatenating wv/wv8/wv9 (and sl) into one load_inline module, as decode o9i did, would save ~110 s (M3).
- **L9 (judge nvcc front end): clean.** This exact file built on the judge (`[wv9] built in 37.0s (wgmma)`); its
  only brace-inits are same-type (`float ivs[4]`, `cudaLaunchConfig_t cfg = {}`).

## 5. Nearby-shape evidence: what exists, what is missing, and a one-check lab
**Which nearby shapes take WV9.** The route key is exact (full layer, B in {1, 16, 32}, q_len 8, tp8, page 1) and
the span guard reads page-table capacity, not lengths:

| class | routed to WV9 when | split |
|---|---|---|
| B16 / B32, agentic +-7.5% | ctx ~61.8K-96.5K (width 1.075 ctx + 8) | static s8 / s4 per request, 128 CTAs |
| B1, fixed length | ctx 66,392-103,742 | s132 BN64, 7.9-12.3 tiles per CTA |
| B1 / B16 / B32, **mixed** spread (log-normal, up to 4 ctx; the tests use it) | ctx ~16.6K-25.9K (width 4 ctx + 8) | the same static splits under heavy length skew; B1: ~36% of draws leave splits empty |
| any of the above with kv_scale 1/64, dist soft/normal/edges | same | same |

Everything else (B 2-15/17-31/33+, q_len != 8, page 16/64, dp heads, sliding, spans outside the guard) runs the
board's code (r8a's wv8 at B1 only inside the guard), byte-identical to the reviewed r8a.

**H200 evidence that exists for r9b's exact path.** Besides the 3 scored shapes (c94d30f8, bfec3e8c, decode o9h),
the round-10 lab R10-2 (41c942ba86d041fe, log r10/profiles/cand_r10_lab3.41c942ba86d041fe.log) ran r9b's route
`wv9/s8|s4/bn128/st4/ld2/sync` + wv_merge (the r10 agent's `wv9=` rows; same sm_90a SASS, r10/build_cmp.py) and
r9b's B1 route `wv9/s132/bn64/st6/ld2/ovl` + wv_merge, paired against the board route, 60-100 fresh-input replays per
shape, each checked against an FP32 reference (`_lab10_check`, kv scales applied): **0 bad in all of them**, err equal
to h128's. Times are the lab's graph medians incl. ~4.5 us replay overhead (so B1 reads 22.6, judge 18.1).

| shape (full, q_len 8, page 1) | r9b route us | board route us | board / r9b |
|---|---|---|---|
| B16 agentic 80K | 134.85 | h128 ns16 162.69 | 1.21 |
| B16 agentic **64K / 96K** | 113.47 / 155.78 | 136.16 / 189.54 | 1.20 / 1.22 |
| B32 agentic 80K | 250.18 | h128 ns8 298.18 | 1.19 |
| B32 agentic **64K / 96K** | 207.58 / 290.91 | 245.38 / 353.09 | 1.18 / 1.21 |
| B16 80K kv 1/64 | 134.30 | 163.84 | 1.22 |
| B16 80K fixed lengths | 129.50 | 156.93 | 1.21 |
| B1 80K / **67K / 103K** | 22.59 / 20.99 / 24.64 | wv8 25.60 / 23.23 / 29.12 | 1.13 / 1.11 / 1.18 |
| **B16 mixed ctx 16.6K** | 90.94 | 68.64 | **0.75** |
| **B16 mixed ctx 25.9K** | 135.90 | 96.00 | **0.71** |
| **B32 mixed ctx 20K** | 226.94 | 149.60 | **0.66** |
| B1 mixed ctx 20K | 15.94 | wv8 15.49 | 0.97 |

Mixed-spread times depend on the draw (the longest request, up to 4 x ctx, sets the time of its ns CTAs while the
other SMs idle). R10-4 (67d1cefb) drew a heavier tail where FA3 at its own heuristic split (ns0) took 109/160/275 us
against static-split WV9 (+merge_t) 83/122/208 us, but ns0 is not the board's route (ns16/ns8), so R10-2 is the
relevant comparison. The fix is not a guard (a mixed draw at ctx 20K and an agentic draw at ctx 74.4K have the same
page-table width) but the token-uniform split: TU + merge_tu measured 42.6 / 53.6 / 67.2 us on those three shapes
(R10-4), and cand_r10_frozen_d.py ships it at B16/B32.

**Still missing on the H200:**
1. compute-sanitizer on the real sm_90a path (QGMMA, setmaxnreg, ST 4/6, real cp.async.mbarrier): memcheck/synccheck at
   fB16 and fB1, racecheck on a small forced shape. Impossible inside a check (no processes): rental item
   `attention.nx.r9.san.wv9`.
2. More draws of the mixed band paired against h128 ns16/ns8 (R10-2 is one draw per shape) if r9b rather than F-d is
   the submit candidate.
3. Out-of-guard shapes are the board's code and need nothing new.

**One-check import-time robustness lab, if r9b stays the candidate and the rental slips.** R10-2 already is most of
it; what a dedicated r9b lab (`cand_r9b_rob.py` = cand_r9_frozen_b.py byte-identical + an appended sm_90-only block
after `_init()`, as r8's cand_r8_rob.py; hard budget 200 s with a per-shape `time.time()` guard, since the base run
is ~490 s of 900 s) should add:
- **Inputs:** a local generator mirroring the public length laws (no reference import): agentic +-7.5%, fixed,
  mixed = `ctx * exp(z - 0.5)` clamped to [16, 4 ctx]; page-table width from the longest possible length;
  scattered pages; randn caches / kv_scale -> E4M3; qkv width 2304 (the R10-1 lab died on 2560); a pool of 6 input
  sets per shape copied into the captured buffers in turn.
- **Correctness:** capture `kernel_fn` once (r9b's own `_choice`), 100 replays per WV9 shape: copy the next set,
  512 MB flush, replay, FP32 check with the kv scales applied on the longest and shortest request; count err > 0.03,
  NaN/Inf, kerr != 0; print the number of empty WV9 splits.
- **Speed:** r9b's route vs the board route (`_TABLE_R8`: h128 ns16/ns8, wv8 s132) on the same inputs, 3 x 25
  alternating cold-L2 graph replays, medians and the paired ratio, **over 8 seeds for the mixed shapes** (B16 ctx
  16.6K / 20K / 25.9K, B32 ctx 20K / 25.9K, B1 ctx 20K) plus one seed each for the anchors (B16/B32/B1 at 80K) and
  the edges (64K / 96K, B1 67K / 103K, kv 1/64).
- **Rule (pre-registered):** any bad replay / NaN / kerr != 0 -> NEEDS FIX (tell decode: o9i has the same kernel).
  Median mixed ratio < 0.97 over the 8 seeds -> M2 stands and the TU route (F-d) is the fix; >= 0.97 -> M2 drops to
  minor. Edges < 0.97 -> narrow the WV9 span window and re-check.

## 6. Issues
No blocker; no correctness or rules defect. Ordered by severity (MAJOR, minor, info). The M-numbers are labels only.

1. **M2 (MAJOR, nearby performance; listed first) - static per-request splits lose to the board's h128 on
   mixed-length batches.** cand_r9_frozen_b.py:5838-5844 (`seg_of`: `t_lo = (sp * ntile) / p.nsplit`, a fixed ns = 8
   / 4 CTAs per request) with the table entries at :3106. A mixed-spread draw (log-normal lengths, longest up to
   4 x ctx) at ctx ~16.6K-25.9K has the same page-table width as the agentic scored shapes, so it routes to WV9, and
   the longest request's 8 (B16) or 4 (B32) CTAs set the time while most SMs idle. **How confirmed:** judge-measured
   in R10-2 (41c942ba86d041fe; rows `wv9=wv9/s8|s4/bn128/st4/ld2/sync` = r9b's route vs `nowv9=h128/ns16|ns8` = the
   board's): B16 ctx 16.6K 90.94 vs 68.64 us, B16 ctx 25.9K 135.90 vs 96.00, B32 ctx 20K 226.94 vs 149.60, i.e.
   1.32-1.52x slower than the board route, an estimated 0.84-0.96x of SGLang (FA3 64-dim ~1.27x slower than h128 at
   the scored shapes); correct (0 bad of 100 each). B1 mixed is a tie with wv8 (15.94 vs 15.49). Locally the same
   class passes 303 judge-like replays (section 4). **Fix:** the token-uniform split (WV9 VAR 32 + a TU-aware merge),
   already shipped in cand_r10_frozen_d.py at B16/B32 (R10-4: 42.6 / 53.6 / 67.2 us on those shapes, 2-3x faster than
   r9b and faster than h128). A guard cannot do it (same shapes). Not a blocker: the scored shapes and every
   agentic/fixed nearby shape gain 1.18-1.22x, and the loss is a static-split limitation, not gaming.
2. **M1 (minor, evidence) - no compute-sanitizer run on the real sm_90a path yet.** Locally only the emulation build
   (mma.sync, no setmaxnreg, ST 3/1) ran under racecheck/memcheck/synccheck (all 0). **How confirmed:** every r9/r10
   check is a judge run (no processes allowed), and the rental has not happened. **Fix:** rental item
   `attention.nx.r9.san.wv9` (memcheck + synccheck at fB16 and fB1, racecheck on small forced shapes). The H200
   correctness evidence otherwise covers the scored shapes and 15 nearby shapes (section 5), 0 bad.
3. **M3 (import time) - 5 load_inline builds = 194.7 s** (judge, c94d30f8; 167.7-205.8 s across r9 runs). No prepare
   limit applies to this problem and the run took 512 s of 900 s, so it is not a blocker. Next revision: concatenate
   sl + wv + wv8 + wv9 into one load_inline module as decode o9i did (SASS unchanged, ~-110 s).
4. **M4 (fallback quality, pre-existing from r8) - B1 full verify with both wv9 and wv8 unusable falls to hyb**
   (:3162-3165 -> `_TABLE_OLD`), not the board's faster `wv` (132, 1). Only reachable if two judge-proven builds fail.
5. **M5 (cosmetic / upstreaming)** - `_WV9_CU` still carries the non-instantiated TU, FUSE, PROF, LOADONLY/LOADVT and
   NOFC paths, the merge has the dead `p.tu_bn` branch, and `_run_wv9` passes `ws` as the unused `prof` tensor.
   Strip before upstreaming; no change for submission. NOTES/ROUND9_REPORT label r8a's 4f2b5307 times as "board"
   (the scored board is b33a05d0: 161.46 / 297.38 / 22.00 us); the gain vs the scored board is therefore slightly
   larger than quoted (-17.2% / -16.0% / -17.7%).
6. **I1 invariants to keep in any edit:** (a) wv9_kernel is launched without PDL; the merge's gate loads precede
   `griddepcontrol.wait` (o9h i3). (b) setmaxnreg 56/224 needs exactly 168 launch registers, i.e. the
   `__launch_bounds__(384, 1)` 384-thread CTA. (c) OVL needs ST >= 2 (static_assert present). (d) Every consumer and
   transposer thread must arrive on empty exactly once per tile (init 320); a future early-exit or per-warp elected
   arrive breaks the count.
