# CLEAN — delta review, `problems/prefill_layer/r10/cand_r10_f5.py`

Verdict: **CLEAN**. No blocking defect. The file regenerates byte-for-byte from
`r10/mk_r10.py`, the two shipped rows are the only functional change relative to the lab-4
kernel block, both new rows are exercised by the judge's own run (`b3a3a19af0664650`, 5/5,
1.4946x, prepare 114.6 s), and the `KPS=1` kernels it carries are machine-code identical to the
board row's. The findings below are about how the delta is *described* (P2/P2) and two small
accuracy nits (P3). One planned check — the local twin gate — could not be completed because the
shared GPU stayed saturated by other sessions' jobs; see (d) for what that leaves open.

Read: `problems/prefill_layer/TASK.md`, `problems/prefill_layer/AGENTS.md` (the root `AGENTS.md`
is stale — it still describes `muse_bf16_proj`), `cand_r10_f5.py`, `cand_r10_f4.py`,
`cand_r10_lab4.py`, `cand_r10_f5_twin.py`, `r10/mk_r10.py`, `r10/ckw_block.py`, F4's and f5's
check profiles, `dev/gpurun`, `dev_harness.py`, `r10/t_poison10.py`. No `okc`, no source edits.

## Issues

### P2 — "3 hunks vs F4" is not true of the board row
`diff -u cand_r10_f4.py cand_r10_f5.py` is **11 hunks / 217 lines**, and five top-level AST nodes
change: the docstring, `CKW_VARIANTS`, `TUNED`, `_CKW_CUDA`, and `_ckw_source`. The extra hunks
are the ckw kernel refactor: `ckw_pass`/`ckw_gemm` gain `HINT`/`PR`/`KPS`/`MINB`, the ring is
re-indexed by stage/sub-block (`SUB`, `NST`, `stage_begin`, `issue(stg,slot)` over `KPS` k64),
and the inline-L2-hint helpers (`cp_async16h`, `pol_first`, `pol_last`) are added.
`ckw_smem` becomes `s*kps*stb+1024`; `_ckw_source` learns the 9-tuple.

`_CKW_CUDA` is **not** byte-identical to the board row's: F4's block is 14,648 B
(sha256 `bb6a48f708059783…`), f5's is 16,663 B (sha256 `3d29b3aa4bc4ed41…`). It *is*
byte-identical to `cand_r10_lab4.py`, `cand_r10_lab4_local.py`, `cand_r10_f5_twin.py` and the
current `r10/ckw_block.py`.

The 3-hunk claim holds only against `cand_r10_lab4.py`, and only because lab 4's `TUNED` is
identical to F4's (verified): f5 = lab-4 kernel block + F4 table + the two rows. The risk is
nonetheless covered — lab 4 passed the judge with this exact block (`726958798bee436b`, 1.479x,
5/5), and `KPS=1` compiles to F4's SASS (Evidence b) — but the sentence "`_CKW_CUDA` is
byte-identical to the board's" must not be repeated in the notes or an upstream write-up.

### P2 — "+2.0% over the row" is not what this check shows
`1.4946 [1.4722, 1.5170]` vs the row's `1.465 [1.443, 1.487]` sits inside run-to-run drift, and
F4's other check sample is `1.4838 [1.4616, 1.5061]`. The clean calibration is the
four **untouched** 16K shapes: their paired ratios moved 1.701→1.638, 1.671→1.684, 1.524→1.474,
1.412→1.427 between F4 and f5 — i.e. 2–4% on code that did not change. A single check cannot
resolve +2%.

What this check *does* show is consistent with the lab: the 753 loads improved, the rest is
noise. Per-shape paired ratios, F4 (two samples) → f5: t1 sliding 1.388/1.405 → **1.458**;
t1 full 1.243/1.281 → 1.295; t4 sliding 1.526/1.557 → 1.551; t4 full 1.320/1.336 → 1.332;
16K 1.701/1.662 → 1.638, 1.671/1.687 → 1.684, 1.524/1.498 → 1.474, 1.412/1.424 → 1.427.
That matches LAB 10d's −2.8/−3.8/−2.8% in-layer at 1x753 and −3.7/−3.3% MoE-alone at 3012. Quote
the lab numbers; treat 1.4946 as "the delta did not regress anything and passed", not as a 2%
gain.

### P3 — "same 8 k64 in flight" is loose
The ring storage is identical (169 KiB, 8 k64 slots) but the prefetch distance is not:
`P = S-2` stages ahead is **6 k64** for F4's `S=8,KPS=1` and **4 k64** for `S=4,KPS=2`. The
slot-reuse argument still holds (a slot is refilled two stages after it is consumed, and
`wg_wait<1>` retires the consumer one step later, so no overwrite of live data), and the lab
measured it as a win; but the motivation should read "same smem, half the barriers, shorter
prefetch", not "same 8 k64 in flight".

### P3 — "201 regs" is one toolchain's number
The judge's build reports `#2/#3 201r 0L 169KB occ1`; my independent `nvcc 13.4 -arch=sm_90a`
build of the same block gives 151 (K1) / 153 (K2) regs, 0 spills, and 147 for the KPS=1 pair.
Occupancy cannot depend on it: 2 CTAs would need 346,112 B of smem against 232,448 B/SM, so it
is 1 CTA/SM either way and 256 threads × 255 regs still fits. Only matters if the number is
quoted as toolchain-independent.

### P3 (suggestion, not a defect) — `KPS` has no divisibility assert
`static_assert(S >= 4 && NK64 % 2 == 0)` does not check `NK64 % KPS == 0`. KPS=1/2 are fine
(64 % 2 == 0 and the main loop steps k by 2); a future KPS=3 would silently read a stage that
was never issued. Worth adding beside the existing assert the next time `ckw_block.py` moves.

## Evidence

### (a) Provenance, literal diff, AST diff, generator
- `md5 a69669d4383494feddc27fce6fa79bed`, `sha256 98c4188a1920b930…cbd02a` — matches the brief
  and the notes.
- Regenerated with the exact command in `NOTES.md` (base `r9/cand_r9_f2.py`, current
  `r10/ckw_block.py`; `--ckwv "[(2,1,128,8,1),(2,1,128,8,0),(2,1,128,4,1,0,0,2,1),(2,1,128,4,0,0,0,2,1)]"`,
  `--ckw2v "[]"`, `--tuned "{(ck,753):(w,2,3,1048576),(ck,3012):(w,0,1,512),(ck_nw,3012):(0,1,256)}"`,
  and the 4-line `--doc`): `cmp` says **identical**, same md5, same length (260,917 B).
- f5's `_CKW_CUDA` == `r10/ckw_block.py`'s block, byte for byte (sha256 `3d29b3aa…`), i.e. the
  build really used the current r10 tooling.
- `TUNED`: 15 keys, equal to F4's except exactly `('ck',753) ('w',0,1,1048576)→('w',2,3,1048576)`
  and `('ck',3012) ('w',0,1,256)→('w',0,1,512)`; `('ck',16384)=(0,1)` and
  `('ck_nw',3012)=(0,1,256)` unchanged; lab 4's table is identical to F4's. The judge's
  `[plan]` line reproduces f5's `TUNED` exactly, so nothing was dropped in prepare.
- f5 vs F4 hunk starts: 1 (doc), 3544, 3659, 3695, 3728, 3761, 3840, 3873, 3898, 3964, 5222.
  Everything outside `_CKW_CUDA`/`_ckw_source`/`CKW_VARIANTS`/`TUNED`/docstring is untouched;
  no new imports, no env reads, no harness access, no host branching on data.

### (b) The `w=(2,3)` variant (753 bucket)
- Compiled on the judge, `sm_90a`, 4 variants:
  `[ckw] sm_90a #0(2,1,128,8,1):199r0L/169KB/occ1 #1(2,1,128,8,0):199r0L/169KB/occ1
  #2(2,1,128,4,1,0,0,2,1):201r0L/169KB/occ1 #3(2,1,128,4,0,0,0,2,1):201r0L/169KB/occ1`.
- Geometry: `stb = ceil((128·128 + 8·576)/1024)·1024 = 21,504 B`;
  `smem = 4 stages × 2 k64 × 21,504 + 1,024 = 173,056 B = 169 KiB`, identical to F4's
  `S=8,KPS=1` footprint. Occ 1 on H200 (2 CTAs = 346 KB > 227 KB). Descriptor alignment holds:
  `sbase` is 1024-aligned and every stage/sub-block offset is a multiple of 1024.
- Self-tested in prepare: `pairs = {('w',0,1), ('w',2,3)}` derived from `TUNED`, each at
  T=1100 and 3000 × thr {128, 2^20}, vs the torch reference, `err < 2e-2`, finite, route counts
  exact. Judge log: `[ckw] self-test ok [('w',0,1), ('w',2,3)], worst rel err 4.96e-03;
  ckw_ok=True`. The lab counts hit every NTC class (16/32/64/128).
- Fallback on failure: `_ck_choice` uses a `w` row only if `tuple(c[:3]) ∈ ckw_good`. On failure
  bucket 753 has no `ck_nw` row, so it degrades to the fx cold path; bucket 3012 degrades to
  `('ck_nw',3012)=(0,1,256)`. A whole-build failure is caught in `_ck_prepare`
  (`ckw_ok=False`, same fallback). Note it is all-or-nothing: one bad `w` pair disables ckw for
  both buckets.
- KPS=1 is bit-identical to F4: I compiled both `_CKW_CUDA` blocks for `sm_90a` with the same
  nvcc and diffed SASS instruction by instruction — `ckw_gemm<2,1,128,8,true>` 7,488
  instructions and `<…,false>` 4,512, **0 differences** in both (register use 147 vs 147). So
  the 3012 bucket's kernel is literally F4's machine code, and the new knobs are inert at
  HINT=0/PR=0/KPS=1/MINB=1.

### (c) `thr 512` at the 3012 bucket
- Route: `_ck_choice(state,T)` → `TUNED[('ck',3012)]=('w',0,1,512)` → `_moe_hybrid_fx` →
  `_moe_hybrid_ck`; `thr = ckv[3]` feeds the `thr >= T` test, `_hsplit_kernel`/`_hcnt_kernel`
  (cold iff `cnt <= thr`, hot iff `cnt > thr`, disjoint by construction) and `_ckw_y`'s
  `P = min(n_routes, 32·thr)`.
- Range: `T_BUCKETS=(753,3012,16384)`, nearest in log; 3012 covers **T ∈ [1507, 7024]**
  (1506 is an exact tie and goes to 753; 7025 goes to 16384). Every T there is > 512, so the
  `thr >= T` all-ckw branch is unreachable in this bucket and no nearby T crosses a branch: the
  change only moves experts with 257…512 routes from the quack hot path to the ckw cold path.
- No silent drops: `ck_setup` gives slots only to experts with `0 < cnt <= thr`, so cold routes
  ≤ 32·512 = 16,384 = `P` for T ≥ 2048 — the `cap` test in `ck_scatter` (which would silently
  drop a route) can never bite. `plan`/`pe` still rank by count desc.
- Exercised on the real file: judge tests are T=300/753/1506/600/4096 → buckets 753/753/753/753/3012;
  T=753, 1506 and 600 go all-ckw through the KPS2 pair, T=4096 goes hybrid at thr 512 through
  variants 0/1 — and all 5 tests pass. `[validate] moe T3012 … 4.8e-03 … layer replay 4.2e-03
  ids_equal=True` covers T=3012 itself (2 rounds × 3 skews, then a whole-layer replay vs the
  default plan).
- Cost note: at T=3012 the cold buffer grows from `P=8192` (thr 256) to `P=16384` rows —
  +134 MB bf16 `inter` and +268 MB fp32 `y`, captured in the t4 graphs. Harmless on H200 (the
  scored t4 shapes ran it), but it is a real change in captured memory.

### (d) Local run on the RTX 5070 Ti — **not completed**
- The twin exists (`cand_r10_f5_twin.py`) and differs from the shipped file in exactly three
  places: the doc line, `CK_VARIANTS` S 8→4, and `CKW_VARIANTS` (entries 0/1 S 8→4; entries 2/3
  `(2,1,32,4,KPS2)` instead of `(2,1,128,4,KPS2)`). It therefore emulates the KPS2 stage code on
  `mma.sync` with a different NTMAX, not the shipped `wgmma` kernel (169 KiB does not fit the
  99 KiB local limit). 16K does not run locally (validate OOM, as recorded for lab 4).
- Attempt 1 (`dev/gpurun`, `OKC_MEM=10G NO16K=1 NREP=4`, the 8 author cases plus 4x753=T3012,
  1x4096 and 1x753 page 64): started 18:20:36, reached prepare (6.4 GB GPU), then sat at ~1% GPU
  / 2.6 s CPU for four minutes with no output. Killed. The card was already ~7.4 GB in use by
  other work at the time; the cause was not established (ptrace is disabled, so no stack).
- Attempt 2 (unbuffered, faulthandler dump every 180 s, `CASES=0,1,2,3,8,9 NREP=3`): never left
  the OKC GPU queue — five jobs ahead of it, several with long `timeout`s from other sessions.
  Cancelled after five minutes queued so as not to hold a slot.
- Net: **no local result**. What is left uncovered here is (i) the `mma.sync` KPS2 path on odd
  `cn` (a path that never ships) and (ii) an independent poisoned-replay pass on nearby shapes
  (T=1507/1999/2048); the author's recorded gate (notes line 15: 8 cases × 20 replays, 0 bad,
  prepare ok, including 1x1507) is the only such evidence for the twin and I could not
  corroborate it. The shipped path's replay safety is covered better by the judge's own
  `[validate]` (graph capture + 3 fresh replays × 2 rounds at T=3012/753/16384, route counts
  exact). Rigorous local evidence would be `no-ship` only if the sm_120 emulation were the
  product; it is not.

### (e) Judge log `b3a3a19af0664650`
- New rows ran in the timed paths: profile 0/1 (t1, T=753) list
  `ckw_gemm<2,1,128,4,{true,false},0,0,2,1>` at 302.3 µs + 152.9 µs (39.0% + 19.7% of t1
  sliding); profile 2/3 (t4, T=3012) list `ckw_gemm<2,1,128,8,…,1,1>` at 352.1 µs + 194.8 µs
  beside `_dequant_p_kernel` and the quack GEMMs.
- Self-tests: `[ck] self-test ok, worst rel err 4.96e-03`; `[ckw] self-test ok [('w',0,1),
  ('w',2,3)] 4.96e-03; ckw_ok=True ckw2_ok=False` (ckw2 is not built in this file — expected).
- Fallbacks: **none**. No `FAIL`, `unavailable`, `nofit`, `-> FALLBACK`, `-> default`,
  `ck dropped` anywhere in the log tail; `[plan]` equals `TUNED`.
- Run: 5/5 tests, speedup 1.494602566, CI [1.47218, 1.51702], score 259,202 µs, prepare 114.6 s
  (limit 300 s). Per-shape (sglang → ours, ratio): t1 s 1080→741 1.458 | t1 f 1528→1180 1.295 |
  t4 s 3390→2186 1.551 | t4 f 4928→3698 1.332 | ft 1.638/1.684/1.474/1.427.
- The 753 kernel swap itself is visible in the profiles: t1 sliding's ckw pair is 471.9 µs in
  F4 (315.5 + 156.4, `<2,1,128,8,{true,false}>`) and 455.2 µs here (302.3 + 152.9, the KPS2
  names) — −3.5%, same direction and size as LAB 10d's MoE-alone −4.8/−5.5%. The layer total in
  that profile is 788.8 → 775.6 µs.

## Residual risk (what a later reviewer should keep in mind)
1. The bucket edge T=1507…2048 with realistic skew is validated at T=3012 (judge validate) and
   T=4096 (judge test) only; the low edge appears only in the author's twin gate. If an expert
   lands at 400–512 routes at those sizes, that is ckw work that F4 would have sent to quack —
   the lab measured thr 512 as a win at 3012, but not at the edge.
2. The captured-memory increase at t4 (+~400 MB) is fine on H200; it would matter on a
   small-memory judge GPU, which this problem does not use.
3. `ckw` is all-or-nothing per prepare: any single `w` pair failing its self-test moves both
   buckets to their non-ckw paths (753 → fx, 3012 → ck `(0,1,256)`). Safe, but it would silently
   give up the gain — the log line to watch for on any future run is `ckw_ok=True` plus
   `[plan] ('ck', 753):('w', 2, 3, …)`.
