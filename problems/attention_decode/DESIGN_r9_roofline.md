# attention_decode R9 design: roofline-first (2026-10-25 UTC, design only; no checks, no submits)

Baseline: `cand_r8_frozen_a.py`, judge check 4f2b53078a224cf9, 1.8586x (board row 1.852x, rank 112 of 611; leader 2.844x).
Every number is tagged **[M]** (measured on the judge H200 or in a judge lab check, with its source), **[L]** (measured
locally), **[D]** (derived from [M] by arithmetic), or **[A]** (assumed, still to be tested; see section 6).
Scripts for every table: `/tmp/r9design/{budget,pipes,final}.py` (pure arithmetic over the profile JSON).

## 0. Summary

- The judge time of a shape is (raw graph time) - 4.1..4.5 us. A one-node graph adds **1.15 us** on top of that [M,
  replay_overhead of every 4f2b5307 benchmark: 2*one - two]. Every extra kernel costs about 1 us unless PDL hides it.
- **Practical floor** per shape = 1.1 us node + 0.6 us per dependent cold DRAM trip (3 trips sliding: seq -> page table
  -> KV; 2 trips full) + max(bytes / 3.74 TB/s measured 128-B gather ceiling, XU time) + last-tile tail + merge.
  All 12 shapes at this floor give **2.99x**. The leader's 2.844x is 95% of that, so a leader-level entry is near the
  floor on almost every shape. No single trick gets there.
- **Where the remaining gap is** (log-score share, section 1): verify loads **70%** (sliding v1 16.3, full v16 16.0,
  full v32 15.2, full v1 10.6, sliding v16 6.5, sliding v32 5.7). Sliding d1 is 11.7%, full d1 10.7%, sliding d16/d32
  6.0%. Full d16/d32 (C1) are 98% of floor: **1.4% of the gap, leave them alone**.
- **In-SM bound on verify:** at L=8 each key costs 128 exponentials plus 64 packs (P to FP8). The XU work
  (MUFU + F2FP, 16 lanes/clk/SM) is **66% of the memory time** on full v16/v32 (59/118 us vs 89/178 us).
  Tensor work is 22% (FP8). The issue estimate is 36% for a lean kernel, but the board WV runs about 2.3x that
  instruction count [M, r8 PROF]. FA3 h128 and WV add their phases up instead of overlapping them, which is why they
  run at 2.1-2.3 and 1.9 TB/s.
- **The one design, GV:** a warp-specialized GQA verify/decode kernel for sm_90a, 1 CTA per SM.
  - Warp roles: 1-2 producer warps gather 128-byte K and V rows (page table -> cp.async ->
    `cp.async.mbarrier.arrive`) into a 4 x 32 KB mbarrier ring. Two transposer warps byte-transpose V into the FP8
    V^T operand layout. Two consumer warpgroups, one per KV head, each own M=64 rows (8 tokens x 8 query heads).
  - Consumer pipeline: QK uses FP8 wgmma, SS, m64n128k32. S is double-buffered, so QK(k+1) runs during
    softmax(k). PV uses FP8 wgmma, RS, with keys permuted as in WV8.
  - Registers: `setmaxnreg` 56 for the producer warpgroup, 224 for the consumers.
  - Splitting: a token-uniform persistent split over 132 CTAs balances the agentic lengths without atomics.
  - Merge: a PDL merge kernel, or a cluster-16 DSMEM merge on sliding B1. The epilogue (RMSNorm x sigmoid(gate)) is
    fused into the merge. The new-token prologue (norm, RoPE, E4M3, cache store) is fused into the main kernel.
- **Why it should work:** the per 128-key tile budget per SM is memory 2,445 cycles (at C1's 3.5 TB/s), XU 1,536,
  tensor about 512, lean issue about 840. Every piece fits under the memory time once the phases overlap. GV mainly
  reorganizes judge-proven WV8 parts: SS QK, FP8 PV with byte transpose, fused prologue, PDL merge, and the
  emulation build.
- **Predicted times** (mid estimate, with pessimistic and optimistic bounds):
  - full: v16 161 -> 108 us [98-125], v32 296 -> 208 [192-240], v1 21.0 -> 12.5 [10.5-15], d1 18.0 -> 12.0
  - sliding: v1 10.0 -> 6.0 [5-7.5], v16 17.2 -> 9.0, v32 25.9 -> 11.5
  - sliding decode on GV L=1, A/B against SL: d1 7.2 -> 6.2, d16 9.4 -> 8.3, d32 13.5 -> 12.0
- **Predicted score: mid 2.47x (rank about 7 on today's board), pessimistic 2.21x, optimistic 2.73x.** The verify
  shapes plus full d1 alone reach 2.41x mid.
- **Staged plan:** S0 tests the three risky assumptions in one lab check before the core kernel is written.
  Then S1 full v16/v32 (+9.8%), S2 B1 full v1/d1 (+6.1%), S3 sliding v16/v32 (+4.0%), S4 sliding v1 on cluster-16
  DSMEM (+4.5%), S5 sliding decode A/B against SL (+2.0%). Each stage is an import-time A/B against the board route
  in the same run, then a frozen file whose build failure falls back to the board route. About 7-9 checks in all.
- **Top risks:**
  - R1: can 1-2 producer warps per SM sustain C1's about 3.5 TB/s? WV's consumer-issued ring reached only 2.8 TB/s
    with no compute at all.
  - R2: is ex2 + pack 1.5 XU lane-ops per score at 16/clk/SM? A local sm_120 probe ran ex2 + pack at ex2-alone
    speed, so it may be only 1.0.
  - R3: are there 224 registers for 2 S buffers with no spills, and does the async wgmma overlap actually happen?
  - Cheapest tests: one S0 lab check (GV-LOADONLY against C1, an XU microbench, a cluster occupancy query), a local
    sm_90a ptxas/SASS inspection, and rental ncu for pipe use and stall reasons.

## 1. Per-shape table (judge 4f2b53078a224cf9) and share of the remaining gap

"%/us" = score gain per us saved on that shape at today's times (= 100 * weight / load time / 6). "gain to floor" =
score gain if only this shape reached its practical floor. "share" = that gain's log as a share of the sum over all 12.

| shape | w | SGLang us | ours us | TASK floor (4.8 TB/s) | practical floor [D] | %/us | gain to floor | share |
|---|---|---|---|---|---|---|---|---|
| sliding v1 | 46 | 22.74 | 10.02 | 0.12 | 4.34 | 0.962 | +6.84% | **16.3%** |
| full v16 | 16 | 204.75 | 160.88 | 63.39 | 93.1 | 0.079 | +6.70% | **16.0%** |
| full v32 | 16 | 389.66 | 296.44 | 126.78 | 182.1 | 0.045 | +6.34% | **15.2%** |
| sliding d1 | 46 | 20.34 | 7.17 | 0.11 | 3.84 | 1.241 | +4.86% | 11.7% |
| full d1 | 16 | 31.20 | 17.99 | 4.27 | 9.16 | 0.432 | +4.42% | 10.7% |
| full v1 | 16 | 36.11 | 20.99 | 4.28 | 9.66 | 0.335 | +4.40% | 10.6% |
| sliding v16 | 46 | 29.33 | 17.21 | 1.86 | 6.49 | 0.228 | +2.68% | 6.5% |
| sliding v32 | 46 | 34.34 | 25.85 | 3.72 | 9.27 | 0.129 | +2.32% | 5.7% |
| sliding d16 | 46 | 26.58 | 9.36 | 1.65 | 5.98 | 0.395 | +1.40% | 3.4% |
| sliding d32 | 46 | 31.06 | 13.49 | 3.29 | 8.76 | 0.213 | +1.05% | 2.6% |
| full d32 | 16 | 384.98 | 185.87 | 126.35 | 181.6 | 0.074 | +0.32% | 0.8% |
| full d16 | 16 | 199.94 | 94.33 | 63.18 | 92.6 | 0.137 | +0.24% | 0.6% |

Load speedups today: D1 2.32, D16 2.28, D32 2.11, V1 2.04, **V16 1.37, V32 1.32**. SGLang geomean step 3760 us; ours
2023; leader 1322. All shapes at the practical floor = 2.99x. All shapes at the TASK floor = about 6.7x (not reachable:
random 128-B rows top out at 3.74 TB/s [M, b1c44eac], and the dependent-trip chain alone is about 2 us).

### 1.1 Where every microsecond goes today (measured)
Sources: profile and JSON of 4f2b5307 (the profile kernel times are warm-L2, the judge is cold), and the SL LAB
globaltimer phases (R4-1 b3dde664, R4-2 a653b762; resolution 0.256 us, min/max over CTAs, measured from the first
CTA start). Also the WV PROF of R8-1/R8-2 (08cc367c, 7f83279f).

| shape | judge us | breakdown | main sink |
|---|---|---|---|
| sliding d1 | 7.17 | launch / first CTA about 1.8 (judge - kernel span); seq 0.5-0.8; page table +0.8; KV landed 1.8-2.05; tiles 2.8-3.3; partial 3.3-3.6; cluster barrier 3.84; DSMEM gather 4.35; merge + norm + gate + store 5.38 | post-landing tail 3.3 us (tiles 1.0-1.3: mma.sync with e4m3->f16 conversion of K and V; merge and store 1.5) |
| full d1 | 17.99 | SL-full n2/c132: cold kernel about 13: seq/PT 1-1.5, cp.async issue throttled 3.6-6.4, first landing 5.6-7.4, tiles done 8.5-11.3, exit 10.8-13.1; sl_merge 2.5 (PDL); warm profile 13.1 | 20.8 MB moved at about 1.9 TB/s (the small-size ramp plus a page-table trip per tile group) |
| sliding d16 | 9.36 | kernel 7.6; LAB n6: KV landed 3.6-4.4, tiles 6.1-6.9, cluster barrier 7.4-7.9, exit 8.5-9.0 | 8.5 MB at about 1.1 TB/s effective, plus the tail |
| full d16 | 94.33 | C1 dec_kernel 95.1 = 3.47 TB/s KV | at floor |
| sliding d32 | 13.49 | kernel 11.3; LAB n7: cp.async issue throttled 3.1-6.4, KV landed 5.1-7.9, tiles 7.7-10.8, exit 11.3-13.1 | 17 MB at about 1.5 TB/s effective |
| full d32 | 185.87 | C1 186.0 = 3.53 TB/s | at floor |
| sliding v1 | 10.02 | wv s33/d/f 6.1 + wv_merge 2.5 (serial, not overlapped) + node | 33 one-tile CTAs (latency chain) + merge kernel |
| full v1 | 20.99 | pre 1.1 + wv8 s132 25089 14.2 (warm) + wv8_merge (PDL); 17.9 busy warm, about 3 more cold | 9.5 sequential 64-key tiles per CTA at about 2,146 cycles each (r8 PROF fB1) |
| sliding v16 | 17.21 | sl<true,16,1> 15.9; LAB n6/w16: KV landed 3.3-4.4, tiles 10.2-11.8, merge 14.1-15.1, exit 15.1-15.9 | about 7 us of mma.sync compute: XU spends 2/3 of its time on e4m3->f16 conversion of K/V |
| full v16 | 160.88 | FA3 h128 main 154.8 (2.12 TB/s) + combine 6.8 + prepare 3.0 + pre 1.8 + post 1.6 (PDL overlap, 165.0 busy) | FA3 runs at 29 cycles/key/SM against 18 for memory (r8 analysis) |
| sliding v32 | 25.85 | sl<true,8,0> 24.6; LAB n7: KV landed 5.1-9.5, tiles 11.8-20.7, merge 18.2-24.3, exit 19.2-25.6 | 7-11 us of conversion-heavy compute + 6 us of cluster skew |
| full v32 | 296.44 | FA3 main 288.7 (2.27 TB/s) + combine 6.6 + prepare 3.5 + pre/post 3.6 | as v16 |

Notes:
- The full d1 profile (warm L2) is 13.1 us against 18.0 on the judge. The 20.8 MB cache fits in the 60 MB L2, so the
  profile hides about 5 us of cold-DRAM time on B1 full. Profile kernel times on B1 full shapes are not the judge's
  times.
- WV diagnostics at fB16 [M, R8-1 08cc367c, us incl. 4.74 graph]: /d 180.4, LOADONLY 122.3, NOEXP 168.1, NOVT 152.2,
  NOSOFT 144.1, NOVT/NOSOFT 128.3. At fB32: 341.1 / 233.8 / 320.2 / 286.1 / 280.1 / 258.8.
  - **The WV ring alone (no math) moves only 2.8 TB/s.** C1 decode moves the same bytes at 3.5 TB/s with 8
    independently streaming warps per SM (2 CTAs x 4 warps, 3 stages x 8 KB each).
  - In WV's PROF, the 613-cycle "issue" phase per WG-tile is the consumers stalling on LSU backpressure while
    issuing cp.async. It is not instruction cost. This is the decisive argument for a dedicated producer warp.

## 2. Hardware floors per pipe (1980 MHz, 132 SMs) [D]

Per SM per clock: FP8 dense wgmma 8,192 FLOP (2.14 PF/s chip), MUFU 16 lanes (4.18 T/s), issue 4 warp-instr
(1.045 T/s), L1/smem 128 B. Memory: random 128-B rows at 3.74 TB/s [M, ceiling]; C1 reaches 3.47-3.53 [M].
SASS facts [L, sm_90a nvcc 13.4, /tmp/r9design/xu]: `ex2.approx.ftz.f32` = 1 MUFU.EX2; `cvt.rn.satfinite.e4m3x2.f32` =
1 F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C per 2 values (f16x2: 1 F2FP.F16.F32.PACK_AB).

Local pipe probe [L, RTX 5070 Ti sm_120, /tmp/r9design/xu/out.txt; 32 warps/SM, 16 independent chains]:

| loop body per iteration | time | SM-cycle units |
|---|---|---|
| 16 ex2 | 1.754 ms | 34.0 |
| 8 e4m3x2 packs + 16 FFMA | 0.622 ms | 12.1 |
| **16 ex2 + 8 e4m3x2 packs** | **1.787 ms** | **34.6** |
| 16 ex2 + 8 f16x2 packs | 1.777 ms | 34.5 |

- MUFU.EX2 measured about 15 lanes/clk/SM.
- **On sm_120 the pack overlaps MUFU almost completely** (+2%, not +36%), so F2FP does not run on the MUFU pipe
  there.
- If sm_90 behaves the same, the in-SM floor on verify is ex2 only (44% of memory time, not 66%). The tables below
  keep the conservative 1.5 lane-ops per score until the H200 confirms it: **R2**.

| shape | scores | mem @3.74 | FP8 tensor (true FLOPs) | MUFU ex2 | XU (ex2 + 0.5 pack) | lean issue (about 3,370 warp-instr / 16K scores) |
|---|---|---|---|---|---|---|
| full v32 | 328 M | 178.0 | 39.2 | 78.4 | **117.6 (66%)** | 64.5 (36%) |
| full v16 | 164 M | 89.0 | 19.6 | 39.2 | **58.8 (66%)** | 32.2 |
| full v1 | 10.2 M | 5.56 | 1.22 | 2.45 | 3.67 | 2.0 |
| sliding v32 | 8.4 M | 4.57 | 1.0 | 2.0 | 3.0 | 1.7 |
| sliding v16 | 4.2 M | 2.29 | 0.5 | 1.0 | 1.5 | 0.8 |
| sliding v1 | 0.26 M | 0.14 | - | - | 0.09 per chip (0.78 per CTA-tile, see 4.6) | - |
| decode (all) | 16 x keys | as decode | <3% | <6% | <9% | - |

The h128 trick doubles FA3's tensor work (block-diagonal Q over 128 dims): 2 x 39 = 78 us at v32. At WV's measured
instruction count (about 7,680 warp-instr per 16K scores, 480 per warp per 64-key tile) the issue time at v32 is 147
us. That is still under memory, but only if it overlaps. **Conclusion:** verify is memory-bound in principle, with
XU as the closest in-SM pipe at 63-66%. Any design that adds phases serially (WV: wait -> issue -> QK -> V^T ->
softmax -> PV per tile, CTA barrier) or doubles tensor work and keeps only 2 stages (FA3 h128) ends up at 1.6-1.9x
the floor.

## 3. Why not something else (from measurements)
- More FA3 h128 tuning: the split count is flat to within +-1% over 16 seeds [M, R8-6]. WV8 variant bits are closed
  [M, R8-1..4: best +5% / +11% over h128]. Poly-exp loses in WV (+3/+6%: issue-bound). Per-row TMA is 2.1x slower
  [M, r7]. Triton verify is gather/convert-limited (K1 516 us at v32).
- mma.sync verify (C1 vf, SL): sm_90 has no native e4m3 mma.sync, so ptxas converts every operand. That is
  issue/XU-bound (vf 306/581 us at v16/v32; SL verify tiles 7-11 us). FP8 tensor work on sm_90 needs wgmma.
- Not considered: speculatively loading the page-table tail on B1, which works only because the generator sizes the
  pool to seq + L (benchmark-specific, not upstreamable), and anything that skips keys, caches across calls, or
  computes coarser than E4M3 Q / FP8 P.

## 4. The design: GV (GQA warp-specialized verify/decode, sm_90a)

### 4.1 Kernel structure
`gv_kernel<L in {1, 8}, BN in {64, 128}, MERGE in {PDL, CLUSTER}, WINDOW in {full, sliding}>`. 384 threads = 3
warpgroups, 1 CTA per SM (`__launch_bounds__(384, 1)`: 168 registers at launch, rebalanced with `setmaxnreg`:
56 x 128 + 224 x 256 = 64,512 <= 65,536). The local compile check passes: `setmaxnreg.dec/inc` -> USETMAXREG,
`cp.async.mbarrier.arrive.noinc` -> ARRIVES.LDGSTSBAR, mbarrier try_wait -> SYNCS.PHASECHK on sm_90a; setmaxnreg does
not exist on sm_120, so the emulation build omits it.

| warp(s) | role | per 128-key tile (both KV heads) |
|---|---|---|
| WG0 w0 (+w1 knob) | **gather producer**: page-table slice -> row addresses; wait `empty[s]`; cp.async.cg 16 B x 8 lanes per 128-B row (4 whole rows per LDGSTS, the C1/COAL pattern), K rows then V rows; `cp.async.mbarrier.arrive.noinc full[s]` | 64 LDGSTS + about 150 address/PT/mbarrier instrs; absorbs the LSU backpressure stalls that cost WV 613 cycles per WG-tile |
| WG0 w2-w3 | **V transposer**: wait `full[s]`; 16 KB V tile -> V^T[j] (per head 64 dims x BN keys, K-major, 128B swizzle, keys permuted to the P register-fragment order as WV8 FP8PV); `fence.proxy.async`; arrive `vt_full[j]` and `empty[s]`. Prologue duty: the new tokens' K/V (see 4.4) | 64 LDS.32 + 128 PRMT + 64 STS.32 per thread = 512 warp-instr per tile |
| WG1, WG2 | **consumers**, WG h = KV head h, M = 64 rows (row = token*8 + q head; L=1: rows 0-7 valid, softmax only in warp 0) | QK: 2 x wgmma m64n128k32 e4m3 SS (Q tile in smem, K descriptor + 64h B head offset); softmax over 64 scores per thread; PV: 4 x wgmma m64n64k32 e4m3 RS (P in registers, V^T from smem) |

Consumer loop (FA3 intra-warpgroup pipelining; there is no CTA-wide barrier in the loop, only mbarriers):
```
wait full[s0]; issue QK(0) -> S[0]
for k in tiles:
    wait full[s(k+1)]; issue QK(k+1) -> S[(k+1)&1]       // async, overlaps the softmax below
    wgmma.wait_group(<= 1 outstanding QK)                  // S[k&1] ready
    arrive empty[s(k)] (K half done)
    softmax(S[k&1]): m = max(m, rowmax); p = ex2(s*c - m*c) (1 FFMA + 1 MUFU); l += p; P8 = e4m3x2(p * 2^8)
    rescale O by ex2(m_old - m) (lazy-rescale knob)
    wait vt_full[k&1]; issue PV(k): O += P8 x V^T[k&1];  arrive vt_empty after PV completes (wait_group 1 next iter)
```
The two consumer WGs run the same tile on different heads without sharing a barrier. FA3's WG ping-pong is a knob
(named barriers), off by default because the tensor pipe is not the bottleneck.

### 4.2 Tiles, shared memory, registers
- BN=128 (full B16/B32/B1): ring 4 stages x (K 16 KB + V 16 KB) = 128 KB, V^T 2 x 16 KB, Q 2 WGs x 2 segment buffers x
  4 KB = 16 KB, new-token tile 4 KB, mbarriers. **About 180 KB**, 1 CTA/SM, **128 KB in flight per SM**. The lab
  measured that 32 KB/SM in flight already gives 4.2+ TB/s streaming.
- BN=64 (sliding, B1 balance): 6 x 16 KB ring + 2 x 8 KB V^T + Q, about 130 KB.
- Consumer registers at BN128: S0 + S1 64 + 64, O 32, P8 16, row stats 8, addressing about 20, about 205 of 224
  [A, R3]. The fallback if it spills is a single S buffer with QK(k+1) issued after softmax(k) (the WV /d ordering,
  minus the consumer-issued loads).

### 4.3 Work split and merge (token-uniform, deterministic, no atomics)
Each CTA, and the merge kernel, reads `cache_seqlens[0..B)` (one coalesced load; B <= 64). It computes per-request
tile counts T_b = ceil(n_b / BN) + 1 (cached keys + one new-token tile; sliding: n_b = 2047 window keys) and their
prefix sum (one warp scan). It then takes global tiles [floor(c T / G), floor((c+1) T / G)), with G = #SMs. Each key
is attended exactly once. The partition is recomputed from fresh lengths on every call, so it is graph-safe and has no
cross-call state. Agentic +-7.5% lengths are balanced to one tile.
- Per CTA: segments = (request, tile range). A segment boundary writes a partial (O / l, lse) to the workspace slot
  (b, c - c_first(b)), with slots per request <= ceil(T_b G / T) + 1 (B16: 10, B32: 6). Workspace size is set by the
  shape, allocated as the board allocates WV's.
- **MERGE=PDL:** `gv_merge` is a PDL launch with grid B*L CTAs of 128 threads. It loads gate and v_scale (inputs)
  first, then `griddepcontrol.wait`. Partials are read with `ld.global.cg` asm volatile only after the wait (lesson
  2; SASS check: no ws/wsl load before ACQBULK). It merges by lse, then out = RMSNorm(o * v_scale) * sigmoid(gate)
  -> bf16. The main kernel triggers `launch_dependents` after its last ws store. Merge CTAs cannot co-reside with a
  64.5K-register main CTA, so they start as main CTAs retire. That only removes the launch latency, which is the
  measured PDL benefit (1.2-1.8 us vs 10.4 us).
- **MERGE=CLUSTER (sliding B1, optionally d1):** grid = 16 CTAs as one non-portable cluster (1 CTA/SM: 7 such clusters
  fit [M, sl-occ 120k n16]). SL v2's one-round DSMEM reduce-scatter and epilogue run in-kernel, with no second node.
- Configs for the scored shapes [A, tuned in the A/B]:

| shape | L | BN | split | merge | tiles per CTA |
|---|---|---|---|---|---|
| full v16 / v32 | 8 | 128 | token-uniform G=132 | PDL | 76 / 152 |
| full v1 / d1 | 8 / 1 | 64 | token-uniform G=132 | PDL | 9.5 |
| sliding v16 / v32 | 8 | 64 | token-uniform G=132 | PDL | 4.0 / 8.0 |
| sliding v1 | 8 | 64 | 1 cluster of 16 | CLUSTER | 2-3 |
| sliding d1 / d16 / d32 (S5, A/B vs SL) | 1 | 64 | cluster 16 / token-uniform | CLUSTER / PDL | 2 / 4 / 8 |

### 4.4 Prologue, new tokens, masks
- Q (consumer WGs, at the start of each segment): 64 rows x 64 dims bf16 from qkv -> RMSNorm, then RoPE on sliding
  layers (SL's fp32 angle, fp64 mod 2pi reduction, MUFU sin/cos), then E4M3 of rms(q). The 5.473 factor and sm_scale
  are folded into the softmax constant, exactly as SGLang/FA3 and the reference's FP8 path do. The result goes to the
  swizzled smem Q tile, followed by `fence.proxy.async`.
- New tokens: the CTA owning request b's new-token tile (last in b's tile list) has WG0 w2-w3 RMSNorm/RoPE/quantize
  the L new K rows and quantize the V rows. They store them to `cache_loc` (FP8, as the reference) and write the same
  bytes into a 32-key smem tile (K rows + permuted V^T), zero-padded. No other CTA reads those cache rows, because
  key ranges stop at seq_b, so there is no in-kernel read-after-write on the cache.
- Masks are applied by tile type (template dispatch, so interior tiles are mask-free):
  - the first sliding tile: per-row lower bound seq + j - 2047;
  - the ragged last cache tile: key < seq_b;
  - the new-token tile: causal, new key i <= j;
  - L=1 invalid rows.
  At most 2-3 masked tiles per request.
- Output: always the merged, normalized, gated bf16 [B, L, 1024]; the new cache rows are written once.

### 4.5 Launch, graph, PDL
Two graph nodes (`gv_kernel` + `gv_merge`, the merge with PDL), or one node with MERGE=CLUSTER. No pre-kernel and no
FA3 prepare/combine. The board has 3-5 nodes on verify. `gv_kernel` is the first node and does not use PDL. The
host-side config is chosen by shape/config only (the `_TABLE` key plus the span guard, as the board does). If the GV
build fails, routing falls back to the board's route for that shape (lesson 6).

### 4.6 Per-tile cycle budget (BN=128, per SM, 16,384 scores) and predicted times
| resource | cycles | share of the 2,445 memory cycles (32 KB at C1's 3.5 TB/s = 13.4 B/clk/SM) |
|---|---|---|
| XU: 16,384 MUFU + 8,192 F2FP lanes / 16 (MUFU only if F2FP is off-pipe, as on sm_120 [L]: 1,024) | 1,024-1,536 | 42-63% [A, R2] |
| tensor: 2.1 + 2.1 MFLOP FP8 at 8,192/clk (at about 70% wgmma efficiency: 730) | 512-730 | 21-30% |
| issue: consumers about 2,640 + transposer 512 + producer about 220 warp-instr / 4 | about 840 | 34% |
| smem: cp.async writes 32 KB, QK reads 16 KB, transpose 16 + 16 KB, PV reads 16 KB, Q 8 KB = about 104 KB / 128 B | about 810 | 33% |
| LSU backpressure | the producer warp only | - |

Per SMSP there are 2 consumer warps and XU work of 2 x 96 warp-instr x 8 cycles = 1,536 cycles, with 64 independent
ex2 per warp per tile (enough ILP). If the phases overlap as FA3's pipelining intends, the tile is memory-bound with
about 35% slack.

Predicted judge times. "Mid" assumes 88-90% of C1's bandwidth on full B16/B32. B1 and sliding shapes are built as
chain + transfer + tail + merge, each term from section 1.1:

| shape | today | GV mid | range | build-up (mid) |
|---|---|---|---|---|
| full v16 | 160.88 | **108** | 98-125 | C1 94.3 / 0.88 + merge and new-token overhead about 1.5 |
| full v32 | 296.44 | **208** | 192-240 | C1 185.9 / 0.90 + 1.5 |
| full v1 | 20.99 | **12.5** | 10.5-15 | node 1.1 + PT trip 0.6 + 20.8 MB at about 2.6 TB/s ramp-adjusted gather 8.0 + last tile 0.8 + merge 2 |
| full d1 (L=1) | 17.99 | **12.0** | 10-14.5 | same transfer; tail 0.3; merge reads 132 partials x 16 rows |
| sliding v1 | 10.02 | **6.0** | 5-7.5 | node + cluster launch 1.6 + 3 trips 2.0 + 2 tiles of 64 at 0.78 us XU per CTA + wgmma latency about 1.0 + DSMEM merge 0.6 + epilogue 0.3 |
| sliding v16 | 17.21 | **9.0** | 7.5-11 | 1.1 + 1.8 + 8.5 MB at about 2.1 TB/s 4.1 (XU 1.5 per SM hidden) + 0.6 + merge 1.5 |
| sliding v32 | 25.85 | **11.5** | 9.5-14 | 1.1 + 1.8 + 17 MB at about 2.6 TB/s 6.5 (XU 3.0 hidden) + 0.8 + 1.5 |
| sliding d1 (S5) | 7.17 | **6.2** | 5.3-6.8 | the SL chain unchanged; tiles 1.0-1.3 -> about 0.4 (wgmma QK and FP8 PV: no K/V e4m3->f16 conversion) |
| sliding d16 / d32 (S5) | 9.36 / 13.49 | **8.3 / 12.0** | 7.2-8.9 / 10.5-13 | producer ring instead of issue-all-at-once, which SL throttles for 3-6 us [M, kvissue] |
| full d16 / d32 | 94.33 / 185.87 | unchanged | - | C1 stays: 0.6 / 0.8% of the gap |

Scores (computed with the per-shape SGLang times of 4f2b5307):

| stage cumulative | mid | pessimistic | optimistic |
|---|---|---|---|
| board r8 | 1.859 | 1.859 | 1.859 |
| S1 full v16/v32 | 2.041 (+9.8%) | 1.971 | 2.084 |
| + S2 full v1, d1 | 2.166 | 2.046 | 2.253 |
| + S3 sliding v16/v32 | 2.285 | 2.123 | 2.410 |
| + S4 sliding v1 | 2.413 | 2.188 | 2.601 |
| + S5 sliding decode | **2.468** | 2.206 | 2.727 |

Load speedups at mid: D1 3.01, D16 2.34, D32 2.15, V1 3.41, V16 2.16, V32 2.03. Leader-level (2.84) needs the
optimistic column plus about 4%: full verify at 95% of C1's bandwidth, or sliding decode at about 5/7/10 us.
Today's board ranks for reference: 2.21 -> about 32, 2.41 -> 11, 2.47 -> 7, 2.73 -> 2.

### 4.7 Rules and upstream
- KV stays FP8 and is read as stored. Q is E4M3, as SGLang's FA3 path. P is FP8 with the 2^8 offset, as FA3. S, O,
  max and sum stay FP32. The output is BF16.
- Every key is attended exactly once (token-uniform cover plus window/causal masks only). Fresh inputs, no host syncs,
  shape-only branching, and a workspace sized by shape. The kernel uses no timing, harness or reference access.
- Nearby shapes: tp8 (Hkv=2), any B, any L <= 8, page 1/16/64 (row = (pt[b][pos >> lg] << lg) | (pos & (page - 1))),
  kv_scale != 1 (descale at the merge), any window. dp heads route to the board. Span guards as in the board.
- Upstream value: a GQA-packed FP8 paged decode + spec-verify kernel for Hopper (2 KV heads per CTA sharing 128-B row
  gathers, M=64 per KV head as in TRT-LLM XQA's spec-dec geometry). It also fuses SGLang's 9 attention launches per
  layer into 2.

### 4.8 What is reused (judge-proven) vs new
- Reused from `r8/wv8.cu` / `r4/sl.cu`:
  - SS QK wgmma on 128-B swizzled K rows with a head offset;
  - FP8 PV RS with the in-smem byte transpose and key permutation (variant 512, correct on the judge);
  - the FUSE prologue (q norm/RoPE/E4M3, new-token store);
  - sliding window masks;
  - the PDL merge with SASS-checked waits;
  - SL v2's DSMEM merge;
  - the WV_EMU mma.sync emulation;
  - test_wv / racecheck / final_check / mk_r8lab / mk_r8freeze tooling.
- New: the producer/transposer warp roles with mbarrier full/empty and vt_full/vt_empty rings, setmaxnreg, double S
  buffers at BN=128, the token-uniform persistent partition with multi-segment partials, and the cluster-16 variant of
  the verify merge.

## 5. Staged build plan (each stage: local first, then one judge lab check with an in-run A/B against the board route, then a frozen file)

Local for every stage:
- the emulation build (`GV_EMU`: identical smem layouts, mbarriers, cp.async.mbarrier.arrive and roles; mma.sync
  e4m3, which is native on sm_120, in place of wgmma; no setmaxnreg);
- test_gv.py (16 judge tests + 12 scored + nearby: B 1-40, ctx 1..120K and the 1M test, L 1-8, pages 1/16/64, kv 1/64,
  edges, agentic/mixed), eager + graph replays on fresh inputs;
- compute-sanitizer racecheck/synccheck/memcheck = 0;
- a sm_90a build: `ptxas -v`, 0 spills, SASS QGMMA counts, no load of predecessor outputs before ACQBULK in the merge;
- harness_ad `--set all --graph`, stress_route, and judge-like replays of at least 121 on the changed routes.

Judge lab protocol (as R8):
- the board file is byte-identical and GV is built as a separate extension;
- synthetic scored-shape inputs, cold L2 (512 MB) before every replay, graph replay;
- screen with median of 15, then the two finalists with 3 x 25 alternating replays against the board route in the
  same run, on 2 seeds;
- self-check against FP32 torch with the same E4M3 q (reject if err > 0.03);
- freeze only if the variant is at least 3-5% faster than the board in the final re-timing on both seeds.

The frozen file is cand_r8_frozen_a.py + the GV build + table entries, with no tuning code. A failed build routes to
the board.

| stage | scope | judge A/B in the lab (same run) | gate | expected (mid) | checks |
|---|---|---|---|---|---|
| **S0 risk probes** | GV skeleton: producer/transposer roles and rings with no math (LOADONLY); XU microbench; cluster occupancy query | GV-LOADONLY at fB16/fB32/fB1/sB32 with producer warps {1, 2} x stages {3, 4, 5} against C1 decode on the same pools; XU: 8 warps/SM running the exact softmax sequence {ex2, ex2+e4m3 pack, ex2+f16 pack, +12.5/25% poly}; `cudaOccupancyMaxActiveClusters` for 180 KB x {2, 4, 8, 16} | LOADONLY <= 1.05x C1 time; XU <= 1.6 lane-ops per score | decides R1/R2 before the core is written | 1 (can fold into S1) |
| **S1 full v16/v32** | GV core, L=8, BN128, token-uniform + PDL merge, full layers | board h128 ns16/ns8 vs GV {prod 1/2} x {stages 3/4/5} x {lazy rescale} x {poly 0/12.5%} + diagnostics (LOADONLY, NOEXP, NOVT, NOSOFT); 2 seeds | >= 5% under h128 on both seeds | v16 108, v32 208: **+9.8%** | 1 lab + 1 frozen |
| **S2 full v1, d1** | the same kernel at G=132, BN 64/128, L=8/1 | v1: board wv8 s132/25089; d1: board SL-full n2/c132 | >= 3% | **+6.1%** | 1 lab (fold S3) |
| **S3 sliding v16/v32** | window masks, RoPE Q prologue, BN64 | board SL n6/w16, n7 | >= 3% | **+4.0%** | (with S2) + 1 frozen |
| **S4 sliding v1** | MERGE=CLUSTER (16 CTAs, DSMEM) | board WV s33/d/f | >= 3% | **+4.5%** | 1 lab + 1 frozen |
| **S5 sliding decode** | GV L=1 (cluster-16 for d1, token-uniform/PDL for d16/d32) | board SL n16, n6/p, n7/p | >= 3% | **+2.0%** | 1 lab (+ frozen with S4) |

Order rationale: S0 tests the riskiest assumptions with about 1 day of work (no wgmma code). S1 builds the whole core
on the simplest masks (full layers, no RoPE) and has the largest single gain. S2-S5 are configurations of the same
core and each adds one feature (G=132 balance, then sliding masks + RoPE, then the cluster merge, then L=1). Every
stage keeps the earlier stages' table entries, so its frozen check measures the cumulative file.

How each stage is tested, given that the local 5070 Ti has no wgmma:
- correctness locally on the emulation build: the same data flow and barrier protocol, so racecheck/synccheck cover
  the producer/consumer protocol;
- wgmma descriptors and setmaxnreg correctness come from the judge lab's self-check. WV8 already proved the
  descriptors on the judge;
- timing only on the judge (in-run paired A/B);
- stall and pipe attribution on the rental with ncu (section 6).

## 6. The three riskiest assumptions and the cheapest test for each

| # | assumption | evidence for / against | cheapest test | if it fails |
|---|---|---|---|---|
| **R1** | 1-2 producer warps per SM, with consumers never issuing loads, keep 128 KB in flight and sustain C1's about 3.5 TB/s on page-1 128-B row gathers at 1 CTA/SM | For: C1 reaches 3.47-3.53 TB/s with 128-B rows [M]; 32 KB/SM in flight is enough for 4.2 TB/s streaming [M, lab]. Against: WV's ring reached only 2.79/2.86 TB/s with no compute [M, LOADONLY]; 132 CTAs x 16 KB in flight gave 2.0-2.8 TB/s [M, lab]; one warp's LSU queue may cap outstanding LDGSTS [A] | **One judge lab check (S0):** GV-LOADONLY {1, 2, 4 producer warps} x {3-5 stages} against C1 decode on the same fB16/fB32 pools in the same run (about 1 day to build; local emulation for the protocol) | 4 producer warps (1 per SMSP); split K/V producers; else BN64 with 2 CTAs/SM and 1 S buffer (~150 registers) |
| **R2** | XU cost is at most ex2 + 0.5 F2FP per score at 16 lanes/clk/SM, so at most 1,536 cycles per 128x128 tile (63% of memory time), and consumers keep MUFU at 85% or more while overlapping | For: SASS shows 1 F2FP per 2 values [L]; **the local sm_120 probe runs ex2+pack at ex2-alone speed (34.6 vs 34.0), so the pack is off the MUFU pipe there [L]**, which would put the floor at 1,024 cycles (42%); r8 PROF softmax 1,162-1,183 cycles per WG-tile matches 4 warps x 34 MUFU x 8 cycles [M]. Against: sm_90 may still share the pipe (the CUDA table lists conversions at 16/clk); MUFU latency with too few independent chains can leave the pipe idle | **The same S0 check:** XU microbench (8 consumer warps per SM running the exact unrolled softmax on register data, cycles per score for ex2 / +e4m3 pack / +f16 pack / 12.5-25% poly-exp). Or rental `ncu` `sm__inst_executed_pipe_xu`, `smsp__inst_executed_pipe_xu` on h128 and WV8 | turn on the poly-exp offload (12.5-25%, the FA4 trick; it was only harmful in issue-bound WV); predict about +10-15 us at v32 |
| **R3** | Consumer WGs at 224 registers hold S0/S1 (2 x 64) + O 32 + P8 16 with no spills, and async wgmma (QK(k+1) before softmax(k), PV waited one iteration late) really overlaps the softmax, so time = max(pipes), not sum | For: FA3 runs this exact pattern at 240 registers with 2 consumer WGs; WV8 is 112-128 registers without double S. Against: WV8 FP8PV grew about 40 instructions at its 128-register cap [M]; a hidden `wgmma.wait_group 0` or barrier would serialize | **Free, local:** sm_90a `ptxas -v` + SASS (0 spills/LDL, QGMMA count, WARPGROUP.DEPBAR / ARRIVES placement). Then the S1 lab's diagnostic modes: GV close to max(LOADONLY, NOMEM) confirms overlap, GV close to the sum refutes it. **Rental ncu** (`--set full -k regex:gv_kernel`): stall reasons (long_scoreboard vs barrier vs wait vs math_pipe_throttle), tensor/XU pipe use, dram__throughput, side by side with h128 and C1 | drop to 1 S buffer (WV /d order with producer-fed loads, still without the 613-cycle issue stall); BN64 |

Secondary risks:
- The visible merge-kernel cost on B1 (wv_merge measured 2.5 us serial). The test is S2's A/B, with CLUSTER vs PDL
  for full d1 if clusters of 16 x 8 can tile 132.
- The cluster-16 launch skew on sliding v1. The test is S4.
- Build time: one more extension at about 45 s; the total stays well under the 15-minute run limit.

## 7. Pointers
- Measurements: profiles/cand_r8_frozen_a.4f2b53078a224cf9.{txt,json}, r8/profiles/cand_r8_lab{1..4}.*.log,
  profiles/cand_r4_lab.b3dde664e8a7471f.log (SL LAB phases), dev/h200_lab/RESULTS.md, h200/notes/attention_decode_lab_r7.md,
  h200/candidates/attention_decode/round8/NOTE.md.
- Arithmetic: /tmp/r9design/budget.py (shares, floors), pipes.py (pipe floors), final.py (stage scores); local SASS
  and primitive probes: /tmp/r9design/xu/{xu.cu, ws.cu}.
