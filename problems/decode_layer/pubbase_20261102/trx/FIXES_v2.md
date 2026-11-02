# cand_trx_p2.py: v2 fixes for the G3 BLOCKED review (REVIEW_sol.md, cand_trx_p.py fe8f62f2)

Written 2026-11-02 11:27 UTC (`date -u`) by the builder (Sonnet 5.5, Anthropic). Scope: exactly B1 and B2 of REVIEW_sol.md, nothing else.
`cand_trx_p.py` (fe8f62f2a77fd5fdcea1367f3ebad804) is untouched. `cand_trx_p2.py` = `python3 -I make_trx_p.py` (deterministic: two runs
gave the same md5; the generator rebuilds p in memory, asserts fe8f62f2, then applies `V2_EDITS` and writes only p2).

**cand_trx_p2.py md5 05cad7d23c91660eba19b672a84203e3** (831,537 bytes). Diff vs p: 1 header block (5 lines) + 9 inserted/changed source sites, all in
`MOE_CUDA_SRC`. The escaped non-WGS `_MA_ALT_SRCS['moe_helper0']` string (OKC_WGS defaults to 0 there; no tiny/tiny2/mid define sets it) is untouched.

## B1: empty local route set (nj == 0)

| # | Site (line in p2) | Change | Why |
|---|---|---|---|
| B1.a | `wgs_split` (p2:5906) | `if (g1 <= g0) return g0;` before `((g1 - 1) >> 4) << 4` | `wgs_split(pb,0,0)` left-shifts -1 (UB in C++17). All three callers (weights producer, x producer, consumer `wgs_phase` x2) hit it for an empty range. |
| B1.b | `wgs_range` (p2:6317) | `if (nj == 0) { g0 = g1 = 0; return; }` before `tot`/`wgs_stage_at` | Defence in depth: `wgs_stage_at` reads unwritten `S.jC[0]` and indexes the cost table with `((0+7)>>3)-1 = -1`. |
| B1.c | `wgs_ranges` (p2:6325) | for `nj == 0`: `S.wgr[0..3]=0; S.wtot=S.wtotB=0; S.wcp[0]=S.wcpB[0]=0; return;` before `wgs_prefix` | Explicit zero ranges and totals before any search or division. Run by the x-producer lane 0 (the whole warp is released after it by `WS_JOIN`), so the result is CTA-uniform. |

Protocol kept (no early return of anything else): `bar.sync 7`, both `WS_JOIN`s, `wgs_gather` (q0=q1=0: no stores, no `xready` adds), both producers
(loop `i < g1-g0` = 0 iterations), both consumer phases (`wgs_phase`: 0 stages, `wgs_flush` with `pd.kind == 0` returns), the grid barrier
(`p.ctr` arrive/wait), the flag and counter zeroing, and the final pass. With nj == 0 every `S.pos` is -1, so the final pass (B4FIN and
FINSS) accumulates nothing and writes the zero output for every token. `S.jrow[0]` = 0 (written by the warp scan).
`wgs_cta_of` (division by `tot`) is only called for a split unit; with nj == 0 there is none, so it is not changed.

Byte-for-byte meaning for nj > 0: `wgs_range`/`wgs_ranges` guards are not taken; `wgs_split`'s guard returns g0 for g1 <= g0, which the old
expression also returned (g1 = 0: `(g1&15) != 0` false; 0 < g1 <= g0: `ue <= g1-1 < g0` so `ue > g0` false).
CPU proof: `cpu_proof_empty_route.py` / `.log` (MEASURED on this host, real helper text extracted from both files, g++ 17 + UBSan, an
instrumented `S.jC` that aborts on a read of an entry not written for the current nj):
- nj in {1,2,31,32,33,64,88} x G in {1,7,64,132} x 6 random job-size sets x every c: 168 configurations, new == old for all, and the ranges tile
  [0, nj<<9) (A) and [0, nj<<8) (B) in order with `wgs_phase`'s loop processing exactly those stages.
- `wgs_split` exhaustive, pb in {0,1}, 0 <= g0 <= g1 <= 1200, g1 >= 1: 1,443,600 cases, old == new.
- nj = 0, G in {1,7,132}: OLD aborts (exit 7, "read of unwritten S.jC[0]"); NEW: all ranges/totals/split results 0, no UBSan report.
- `wgs_split(0,0,0)`: OLD UBSan "left shift of negative value -1"; NEW returns g0 = 0.
This is a host proof of the range arithmetic only; the GPU empty-route path stays UNMEASURED (an H200 run with a zero-local-route batch is still needed).

## B2: generic-global writes of xA / xB read by async bulk copies

PTX model: a generic-proxy write to global memory followed by a cp.async.bulk (async proxy) read of the same location needs
`fence.proxy.async.global` between them (writer side: after the stores, before the publication; reader side: after the acquire, before the issue).
Added `asm volatile("fence.proxy.async.global;\n" ::: "memory");` at:

| # | Site (line in p2) | Who executes it | Position | Publication it covers |
|---|---|---|---|---|
| B2.a | `wgs_gather`, after the store loop (p2:6025) | every consumer thread (the xA writers) | after `*d[k] = v[k]`, before `CTA_SYNC()` and the `red.release xready` | xA -> x producer |
| B2.b | `wgs_xproducer` phase A (p2:5967-5970) | lane 0 | inside `if (j != curj)`, after the `ld_acquire(xready) < npad` spin, before any bulk copy of the job | acquired xA (one fence per job; later stages of the same job reuse that acquire) |
| B2.c | `wgs_xproducer` phase B (p2:5973-5976) | lane 0 | after each `ld_acquire(doneAs) < 8` spin, before the bulk copy of that stage | acquired xB (one fence per stage; the acquire is per stage) |
| B2.d | `wgs_flush<false>`, `pd.kind == 1` (p2:6103) | every thread of the warpgroup (xB writers of the deferred direct-unit epilogue) | before the warpgroup `bar.sync` and the lane-0 `red.release doneAs` | xB direct-unit epilogue stores (`wgs_epi_tile<false>` called from `wgs_seg`) |
| B2.e | `wgs_flush<false>`, split completion tail (p2:6157) | every thread of the finishing warpgroup (they ran `wgs_epi_tile<false>` on the summed partials) | before the `bar.sync` and the `red.release doneAs` | xB split-unit epilogue stores, phase A (the only xB-writing phase) uses OKC_WGSDFIN bit0 = 0, i.e. the atomic last-arriver variant; the designated-finisher variant would share the same tail |

Checked and needing nothing: the phase-A epilogue stores are the only xB writers (`wgs_epi_tile<false>`, 2 call sites = B2.d, B2.e); `ybuf`/`sspart`/the fix-up
buffer/`out` are read only by generic loads (`ld.global`/`__ldcg`) and generic `red`; `xready`/`doneAs` are generic counters; the weight reads (wAs/wBs) are read-only
data written by `prepare`, a previous kernel; zeroing of `xready`/`doneAs` after the grid barrier is generic. Cross-launch (graph replay) ordering is by kernel boundary / PDL wait.
The fences sit before the barrier (not after) so every writing thread orders its own stores; the lane-0 release is then cumulative over them.

Differences to the MoE port (p:2166/2215/2272): the port fences every stage in the x producer and after every phase-A epilogue tile; v2 fences once per acquire
(phase A: per job) and once per unit per thread, which is the same ordering with fewer fences (CLAIMED equivalent; the reader fence is after each new acquire, the writer fence
before each release).

## Preflight (MEASURED, nvcc 13.0.88, MAX_JOBS=1, `--jobs 1`, via dev/gpurun, MemAvailable 18.3 GiB checked, OKC_SKIP_STALE_LOCK_CLEANUP=1)
`.venv/bin/python dev/tools/preflight.py cand_trx_p2.py --base cand_trx_p.py`, 11:24:07-11:25:26 UTC. Log `preflight_p2.log`, JSON `cand_trx_p2.preflight.json`.
**VERDICT WARN** (compile PASS in all 6 TUs, 94 kernels). 92 kernels identical to base. `moe_fused<false>` and `moe_fused<true>` (moe_main only):
regs 96 -> 96, spill 0/0 -> 0/0, stack 0, instr 23,429 -> 23,417 (-12; scheduling noise, MEASURED), MBAR 113 -> 113, BAR 61 -> 61, HG 512, LDS 506, LDG 293, STG 405 unchanged,
war 2 -> 1, **FENCE.VIEW.ASYNC 1 -> 22** (the only WARN, expected).
Explanation of 22: +21 SASS fences = B2.a 1 + B2.b 1 + B2.c 1 + (B2.d + B2.e) x 9 copies of the inlined `wgs_flush<false>` (8 `wgs_seg<false,NTT>` switch instantiations + the phase-end flush) = 3 + 18.
Executed per launch per thread this is much smaller: gather 1, flush 1 per unit per thread (units/CTA ~ 4-8 at bs32, fewer at T <= 16), x producer lane 0 once per job (A) / per stage (B).
Not accepted: no new spill, no register change, no MBAR/BAR change. Not covered by preflight (as for p): the b4 build (-DOKC_B4FIN=1), tvm glue, router-FP32, gle, DE-qkv, Triton/Gluon.
Sibling non-WGS kernels (att7 etc.) are byte-identical to p.

## CLAIMED cost (no GPU measurement)
- Writer fences: `fence.proxy.async.global` is a membar-like wait for the thread's outstanding generic global stores (CLAIMED ~1 L2 store round trip, order 0.5-1 us worst case, once per unit per thread).
  B2.d sits where the release already waits for those stores (the deferred flush at WGS_FCI group of the next segment), so most of the cost is expected to overlap; CLAIMED <= 0.5 % of a MoE call.
- Reader fences: lane 0 of the x warp only, off the consumers' critical path unless the x ring runs dry; phase B has one per stage (16 per unit) on a warp that otherwise only spins on `ld_acquire`.
- B1 guards: 2-3 uniform compares in the prologue (x warp lane 0, before the stage search), nothing in the stage loop. CLAIMED unmeasurable.
- The sol report calls out that the nj == 0 path and the fences are UNMEASURED on the GPU. They must be judge-timed (okc check) and the 2,000 queued-vs-synced soak still applies before a submit.

## Unresolved / observed, not fixed (outside the two blockers)
1. The weight-stage release (`mbar_arrive1(S.bars + BW_E + ws)` after the code/scale LDS in `wgs_seg`) has no `fence.proxy.async.shared::cta` + `__syncwarp` before lane 0 arrives.
   The MoE port (AUDIT_sol.md "BLOCKER - shared WAR", p:2409) added one. Sol did not raise it for trx; it is inherited from the judged trxphxle file (which passed the judge). Flag for the reviewer.
2. `wgs_cta_of` divides by `tot`; it is unreachable with nj == 0 (no split unit). Left unguarded on purpose.
3. GPU behaviour of the nj == 0 launch and of the fences is unmeasured.
