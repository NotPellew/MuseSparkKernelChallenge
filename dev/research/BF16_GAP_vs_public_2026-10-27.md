# Where the bf16 gap is: our 1.376× vs the two public repos (2026-10-27)

Analysis of `dev/r12/cand_r12_a.py` (job `9a6aabaa811e487f`, **1.376×**, 9/9, `score_us` 3509.9) against
`NathenFernandes/muse-bf16-proj` v18 (**1.5186×**, job `66d8b007f6c641ee`) and `lee101/openkernels`
(bf16 v22 judge **1.459**, `docs/ideas.md` line 463).

Read-only study. I copied no code from either repo, ran no kernel of theirs, touched no GPU, used no
`okc`, and ssh'd nowhere. Web access was limited to the two public repos' README/`docs/ideas.md` and
`results/v18_shapes.csv`. Every number below is either from our own judge profile or from a file/URL
cited in §9.

---

## 0. TL;DR

1. **The gap is 83% at m ≤ 32.** d1/v1/d16/d32 together hold 7.37 of the 8.87 board-% that separates us
   from v18; verify-16/32 hold 1.49. Anyone optimizing bf16 should be optimizing the four small-m loads.
2. **At m ≤ 32 we lose the same way on all five layers** — 6–23% each, ×62 calls, with *identical*
   weight bytes (both rivals also pack to ~12 bits). The rivals are not doing less I/O; they convert the
   same bytes to time at 65–79% of the 4.8 TB/s floor where we do 57–71%. That is a kernel-efficiency
   gap, not a bytes or precision gap.
3. **The m ≥ 128 gap (qkv 1.77/2.50 µs) is a dead end for us.** Our own L1+L2 labs already swept both
   cuBLASLt descriptor layouts, heuristic top-32, tile/cluster/stage/swizzle/splitK mutations and quack,
   and found **nothing inside 3%** on qkv256, o128, o256, unp128; qkv128's best was 0.9709 and unp256's
   0.9713. Our WGMMA, stream-K and quack kernels all lost there. Nathen's 12–13% at qkv 128/256 is the
   one thing we have never reproduced, and it needs a better GEMM than nvjet, not tuning.
4. **The cheapest real lever is compression coverage, not new math.** `o` is plain BF16 at *every* m,
   qkv is plain at m=32, the unpooler slice is plain at m=1/8. Those bytes are 4.0% of the bf16 board at
   today's achieved bandwidth (2.1% is `o` alone). We tried it once (r7: lzk-on-o +2%, "inside margin")
   with one geometry, at a shape where K=1024 leaves each of 8 K-split warps only two 64-wide chunks.
   lee101 reached 1.459 *without a hand-written kernel that beats cuBLAS at m ≥ 128*, and while losing to us
   on the m ≥ 128 router — his edge over us is exactly this coverage (his v20 entry benchmarks a
   competitor-style c12 qkv **m=32** kernel, `m32x`).
5. **First action is a measurement, not a kernel:** 15 minutes of ncu on our own pooler m=16/m=32 and
   qkv m=1 lzk kernels (occupancy, `long_scoreboard`, sectors/request, L2 hit, DRAM util). We have no ncu
   of the m ≤ 32 lsk/lzk kernels at all, and the two candidate fixes (occupancy vs. TMA/access pattern)
   are mutually exclusive in effort.

---

## 1. Method, load mapping, and a reconciliation that validates it

Their load names → our scored loads (TASK.md), by shape and by weight ×62:

| their load | m | our case | ×62 | their SGLang total (µs) | our SGLang total (µs) |
|---|---|---|---|---|---|
| decode 1 | 1 | `layer=* load=decode 1 m=1` | ✓ | 3697.18 | 3686.5 |
| decode 16 | 16 | `load=decode 16 m=16` | ✓ | 4724.90 | 4724.2 |
| decode 32 | 32 | `load=decode 32 m=32` | ✓ | 4788.38 | 4771.5 |
| verify 1 | 8 | `load=verify 1 m=8` | ✓ | 4718.94 | 4674.8 |
| verify 16 | 128 | `load=verify 16 m=128` | ✓ | 5308.19 | 5318.4 |
| verify 32 | 256 | `load=verify 32 m=256` | ✓ | 6312.10 | 6305.4 |

Same six scored loads; SGLang totals agree to 0.02–0.9% (the residual is the judge's own per-run
variation in the SGLang column, not a different workload).

**Reconciliation (this is the strongest check that nothing is misaligned).** For each load,
`Nathen's v18_shapes.csv sum ÷ 62` equals `our profile "yours" sum − our per-layer gap sum`, to 0.01 µs:

| load | our sum (µs) | his sum/62 (µs) | ours − his |
|---|---|---|---|
| decode 1 | 41.14 | 35.39 | 5.75 |
| verify 1 | 41.22 | 37.42 | 3.80 |
| decode 16 | 53.97 | 47.68 | 6.29 |
| decode 32 | 60.39 | 54.74 | 5.65 |
| verify 16 | 70.06 | 66.93 | 3.13 |
| verify 32 | 85.91 | 82.02 | 3.89 |

And the geometric mean of our six load ratios `SGLang/ours` = 1.376 exactly, his = 1.5186 exactly, so
the two rows are scored the same way.

---

## 2. Per-load gap (the board)

Board sensitivity: one µs saved is worth `(1/6)/load_time` of the geomean — **d1 0.405%, v1 0.404%,
d16 0.309%, d32 0.276%, v16 0.238%, v32 0.194%** per µs.

| load | SGLang (µs) | ours (µs) | ours × | Nathen (µs) | his × | gap (µs) | gap % of load | board % of closing it |
|---|---|---|---|---|---|---|---|---|
| decode 1 | 59.46 | 41.14 | 1.445 | 35.39 | 1.6845 | **5.75** | 14.0% | **2.33** |
| verify 1 | 75.40 | 41.22 | 1.829 | 37.42 | 2.0339 | **3.80** | 9.2% | **1.54** |
| decode 16 | 75.13 | 53.97 | 1.392 | 47.68 | 1.5982 | **6.29** | 11.7% | **1.94** |
| decode 32 | 76.96 | 60.39 | 1.274 | 54.74 | 1.4106 | **5.65** | 9.4% | **1.56** |
| verify 16 | 85.78 | 70.06 | 1.224 | 66.93 | 1.2791 | **3.13** | 4.5% | **0.74** |
| verify 32 | 101.70 | 85.91 | 1.184 | 82.02 | 1.2413 | **3.89** | 4.5% | **0.75** |
| **sum** | | | | | | **28.51** | | **8.87** |

Closing all six = 1.376 × 1.092 ≈ **1.50**, i.e. v18 minus the last 1.2% (his 1.5186 is not fully
explained by per-shape µs; ~1% is run-to-run draw, his CI was ±1.5%).

---

## 3. Per-shape gap, with our kernel, our format, and the floor

Times are judge µs (profile `cand_r12_a.9a6aabaa811e487f.txt`). "sol" is TASK.md's uncompressed floor;
"cf" is the floor adjusted for 12-bit weight planes (`0.75 ×` weight bytes only) — the number our lzk /
lskc shapes should be judged against. Route is the effective `cand_r12_a.py` table entry.

### m = 1 (decode 1)

| layer | our kernel / format | ours | sol | cf | ours/cf | Nathen | gap |
|---|---|---|---|---|---|---|---|
| qkv_gate | `lzk` 12-bit, 1×<1,1,2,4,1> | 10.41 | 7.87 | 5.90 | 1.76× | 9.34 | 1.07 |
| o | plain `lsk` | 6.12 | 3.50 | 3.50 | 1.75× | 5.10 | 1.02 |
| pooler | `lzk` 12-bit | 14.86 | 13.99 | 10.49 | 1.42× | 13.29 | 1.57 |
| unpooler | plain `lsk`, 1024-row slice | 4.83 | 1.75 | 1.75 | 2.76× | 3.72 | 1.11 |
| router | plain `lsk` hi+lo | 4.92 | 1.75 | 1.31 | 3.75× | 3.94 | 0.98 |

### m = 8 (verify 1)

| layer | our kernel / format | ours | sol | cf | ours/cf | Nathen | gap |
|---|---|---|---|---|---|---|---|
| qkv_gate | `lzk` | 10.60 | 7.90 | 5.90 | 1.80× | 9.69 | 0.91 |
| o | Triton `_tma`, plain | 5.93 | 3.53 | 3.53 | 1.68× | 5.50 | 0.43 |
| pooler | `lzk` | 15.02 | 14.02 | 10.49 | 1.43× | 13.61 | 1.41 |
| unpooler | plain `lsk` slice | 4.82 | 1.76 | 1.76 | 2.74× | 4.28 | 0.54 |
| router | plain `lsk` hi+lo | 4.85 | 1.78 | 1.31 | 3.70× | 4.34 | 0.51 |

### m = 16 (decode 16)

| layer | our kernel / format | ours | sol | cf | ours/cf | Nathen | gap |
|---|---|---|---|---|---|---|---|
| qkv_gate | `lskc` 12-bit C138 S4 | 11.54 | 7.93 | 5.90 | 1.96× | 10.25 | 1.29 |
| o | `_tma`, plain | 6.28 | 3.56 | 3.56 | 1.76× | 5.48 | 0.80 |
| pooler | `lzk` | 15.52 | 14.06 | 10.49 | 1.48× | 13.98 | 1.54 |
| unpooler | `lzk` | 15.31 | 14.06 | 10.49 | 1.46× | 13.74 | 1.57 |
| router | plain `lsk` hi+lo | 5.32 | 1.81 | 1.31 | 4.06× | 4.23 | 1.09 |

### m = 32 (decode 32)

| layer | our kernel / format | ours | sol | cf | ours/cf | Nathen | gap |
|---|---|---|---|---|---|---|---|
| qkv_gate | Triton `_sk`, **plain** bf16 | 12.93 | 8.00 | 8.00 | 1.62× | 12.16 | 0.77 |
| o | `_tma`, plain | 6.17 | 3.62 | 3.62 | 1.70× | 5.81 | 0.36 |
| pooler | `lzk` | 18.35 | 14.14 | 10.49 | 1.75× | 16.13 | **2.22** |
| unpooler | `lzk` | 17.24 | 14.14 | 10.49 | 1.64× | 15.60 | 1.64 |
| router | Triton `_tmap` split 16 + `rk_zero` | 5.70 | 1.86 | 1.31 | 4.35× | 5.04 | 0.66 |

### m = 128 (verify 16)

| layer | our kernel / format | ours | sol | cf | ours/cf | Nathen | gap |
|---|---|---|---|---|---|---|---|
| qkv_gate | cuBLASLt `LTt:66/28/k4r2` 13.2 + splitKreduce 2.8 | 15.76 | 8.42 | 8.42 | 1.87× | 13.99 | **1.77** |
| o | cuBLAS nvjet 128x64 | 7.36 | 3.99 | 3.99 | 1.84× | 6.89 | 0.47 |
| pooler | cuBLASLt `LTt:66/15/k1r0` | 20.85 | 14.64 | 14.64 | 1.42× | 20.49 | 0.36 |
| unpooler | cuBLAS `cublas_t` nvjet 128x64 | 18.89 | 14.64 | 14.64 | 1.29× | 19.37 | **−0.48** |
| router | `_tmap` split 33 + `rk_zero` | 7.20 | 2.21 | 2.21 | 3.26× | 6.19 | 1.01 |

### m = 256 (verify 32)

| layer | our kernel / format | ours | sol | cf | ours/cf | Nathen | gap |
|---|---|---|---|---|---|---|---|
| qkv_gate | nvjet `96x64_64x10_2x4` (96 CTAs) | 19.59 | 9.77 | 9.77 | 2.00× | 17.09 | **2.50** |
| o | cuBLAS nvjet 128x128 | 9.18 | 4.48 | 4.48 | 2.05× | 8.98 | 0.20 |
| pooler | cuBLASLt `LTt:66/17/k1r0` | 24.60 | 17.37 | 17.37 | 1.42× | 24.19 | 0.41 |
| unpooler | cuBLAS nvjet 128x128 | 23.84 | 17.37 | 17.37 | 1.37× | 23.32 | 0.52 |
| router | `_tmap` split 16 + `rk_zero` | 8.70 | 2.68 | 2.68 | 3.25× | 8.44 | 0.26 |

---

## 4. Per-layer attribution

Board value of closing each layer's gap at all six m (µs × the per-load weights above):

| layer | d1 | v1 | d16 | d32 | v16 | v32 | board % | share | where |
|---|---|---|---|---|---|---|---|---|---|
| pooler | 1.57 | 1.41 | 1.54 | 2.22 | 0.36 | 0.41 | **2.46** | 28% | 93% at m ≤ 32 |
| qkv_gate | 1.07 | 0.91 | 1.29 | 0.77 | 1.77 | 2.50 | **2.32** | 26% | 61% at m ≤ 32, 39% at m ≥ 128 |
| unpooler | 1.11 | 0.54 | 1.57 | 1.64 | −0.48 | 0.52 | **1.59** | 18% | ~100% at m ≤ 32 (m=128 is our only win) |
| router | 0.98 | 0.51 | 1.09 | 0.66 | 1.01 | 0.26 | **1.41** | 16% | 79% at m ≤ 32 |
| o | 1.02 | 0.43 | 0.80 | 0.36 | 0.47 | 0.20 | **1.08** | 12% | 86% at m ≤ 32 |
| **total** | 5.75 | 3.80 | 6.29 | 5.65 | 3.13 | 3.89 | **8.87** | | |

Split by regime: **m ≤ 32 = 7.37 (83%), m ≥ 128 = 1.49 (17%)**.

Three observations that drive §7:

- **`o` and `pooler` are the two layers where we are furthest from our own floor at every small m**
  (1.68–1.75× and 1.42–1.75× of the compressed floor), and they are also the two layers where our
  compression coverage is thin (o: none at all; pooler: 12-bit at all four m but 2.22 µs behind at m=32).
- **Pooler m=32 is an internal anomaly, not a hardware limit:** 15.52 at m=16 → 18.35 at m=32 for the
  same 50.3 MB of planes. r9 diagnosed it: at m=32 the 128 CTAs re-read `x[32, 8192]` (512 KB) each,
  64 MB of L2→SM traffic against 50 MB of planes (r9 NOTES:40–42). The dedicated fix (lzx, x staged in
  smem) was **refuted on H200** — it lost 2–8 µs on *every* shape (r10 NOTES:44–52), so the x-traffic
  diagnosis survived but the mechanism did not.
- **Unpooler m=128 is the only shape we win** (−0.48). Everything else loses.

### Why the small-m losses look like one problem, not five

Per-layer gap at m=16 (all five layers): 1.29, 0.80, 1.54, 1.57, 1.09 = 11%, 13%, 10%, 10%, 21% of the
shape. At m=32: 6%, 6%, 12%, 10%, 12%. A uniform ~10–13% across five kernels of very different size
(6.3 MB → 50 MB) and different arithmetic intensity is the signature of a *per-kernel efficiency*
difference, not five independent tuning misses.

Bytes→time conversion, the same bytes for all three of us (both rivals pack to ~12 bits as well; Nathen's
pooler m=1 = 13.29 µs is *below* the uncompressed 13.99 floor, so he must be packed):

| shape | our TB/s on compressed bytes | his TB/s | his edge |
|---|---|---|---|
| pooler m=1 (50.3 MB) | 3.39 | 3.78 | 12% |
| pooler m=8 | 3.35 | 3.70 | 10% |
| pooler m=16 | 3.24 | 3.60 | 11% |
| pooler m=32 | 2.74 | 3.12 | 14% |
| qkv m=1 (28.3 MB) | 2.72 | 3.03 | 11% |
| qkv m=16 | 2.45 | 2.76 | 13% |
| o m=16 (16.8 MB, ours plain — his format unknown) | 2.67 | 3.06 | 15% |

Against 4.8 TB/s peak, we run at 57–71% and he runs at 65–79%. The only ncu we own of a bf16 kernel
(cz7_f3, m ≥ 128, *cuBLAS's* kernels, r12 NOTES:13–15) shows 2.0–3.3 TB/s with `long_scoreboard` on top
and ~13% occupancy — i.e. the same disease, but for someone else's kernel. **We have never profiled our
own lsk/lzk at m ≤ 32.** That is the measurement this report most wants (§7, step 0).

---

## 5. Technique × our history

The seven techniques the two write-ups actually describe (provenance in §9). "Their result" is their own
reported number; "our history" is what we measured, with the citation.

| # | technique | their result | our history | verdict |
|---|---|---|---|---|
| T1 | **Shape-specific hand-written WGMMA + TMA GEMMs**, per shape | Nathen: "WGMMA, TMA and cluster reductions where measured beneficial"; d1 1.68 / d16 1.60 / d32 1.41. lee101 `wgb` router m8/16/32 **7.7/7.9/8.1 µs** vs cuBLAS 14.9–16.0 on H100 (ideas.md:461) | Built **only at m ≥ 128**: sm_90a wgmma GEMM "correct but loses every shape by 0.7–2.5 µs" (NOTES.md:482); lee101's own `wgg`/`wgc` cluster WGMMA lost to cuBLAS at m128 too (qkv 26.1 vs 22.8, o 13.0 vs 10.2, pooler 47.5 vs 28.4, unpooler 30.2 vs 26.9). At m ≤ 32 our alternative was `lzx` (mma.sync, x in smem) — **refuted, −2..−8 µs** (r10 NOTES:44). **Never built a WGMMA kernel for m ≤ 32.** | **tried differently** (wrong regime) |
| T2 | **Cluster / DSMEM split-K reduction** instead of a separate reduce kernel | lee101 `rtr`: last-arriver over 8 K-splits, no atomics, no fin kernel; Nathen "cluster reductions" | Shipped and in production: `lzk`/`lsk` have optional thread-block-cluster split-K reduced over DSMEM in fixed rank order (`cand_r12_a.py:3406`); `rk` has the SA==1 no-atomic path (`:1839`). We do **not** use it to replace `cublasLt::splitKreduce` at m ≥ 128 (2.8 µs of qkv128). TMA **multicast** is built in `dev/r10/cand_r10_zg4.py` but never timed on H200 (r10 NOTES:215-226) | **parity**, one unlaunched variant |
| T3 | **Lossless 12-bit packing + exact escape restoration**, FP32 accumulate | lee101 c12: 1.304 → 1.320 (read-flush) → 1.366; Nathen: same, "where beneficial" | Shipped since r7/cz7 (12.01–12.33 bits/weight, one-hot probe rows bit-exact, 1.289 → 1.349, +4.7%: r7 NOTES:1-10, cz7 NOTES:3-7). **Coverage is narrower than theirs**: `o` plain at all m, qkv plain at m=32, unpooler slice plain at m=1/8. r7's only attempt at lzk-on-o was +2% ("inside margin", r7 NOTES:127) with the K-split-8 geometry | **tried, shipped, under-covered** → §7 E1 |
| T4 | **Pinned cuBLASLt algorithms** at large m, prepare-time search over *four descriptor layouts* + seeded algo-66 configs | lee101 v18 did exactly this; v18→v19 was his single biggest step (+3.3%, 1.3606 → 1.405), bundled with the router work. His v12 (prepare-time LT autotune alone) was **1.146 = v11**, no gain (ideas.md:414) | Shipped (r10/r12): two descriptor layouts (`wt` 0/1, `cand_r12_a.py:4285-4297`), workspace 192 MB, heuristic top-32, one-knob mutations, splits 1–16, quack 8 configs. Froze 3 shapes; pooler128 −10.6%, pooler256 −14.7%. **Everything else inside 3%** on confirm: qkv128 best 0.9709, unp256 0.9713, o256 1.0024, qkv256/o128/unp128 nothing (r12 NOTES:100-106, 185-196) | **tried, near-exhausted** (only the 4-layout cross is new; residual ≤ 0.25%) |
| T5 | **Router as hi+lo / [hi;lo] N=512 single GEMM / no-atomic split-K** | lee101: cuBLAS on `[hi;lo]^T` N=512 = 11.4 vs 17.7 µs at m256 (1.54× *vs torch*); `rtr` m16/32 10.0/11.0 incl ~4 µs overhead; `wgr` m128/256 9.9/12.4. Nathen keeps FP32 or hi+lo | hi+lo shipped since day 1 (1.000× on the router shapes, NOTES.md:237-240). Packed N=512 tried on sm_120: 1.31/0.84/0.92/0.86 at m16/32/128/256, rejected (NOTES.md:252-268). Our `_tmap` **beats both rivals at m ≥ 32** (m128 7.20 vs his 9.9; m256 8.70 vs 11.4/12.4) but we route m=1/8/16 to plain `lsk`, where we are 0.51–1.09 µs behind. In-kernel zero keeping the split: our `tz` (split=1, plain store) lost 2.7–4.8×, in-kernel first-writer zero lost 1.22–1.25× (r12 NOTES:193-199, NOTES.md:591) | **tried, ahead at m ≥ 32, behind at m = 8/16** |
| T6 | **Flush L2 by read, not by write** (their v13→v14, +1.2%, because `flush.add_` leaves dirty lines that write back inside the timed kernel) | lee101 ideas.md:423 | `h200/replica_core.py:520-568`: `Timer(kind="read")` is the default and is documented as *the judge's* method (a Triton read-sum over 512 MB); `kind="write"` (`buf.fill_(1)`) exists only as a sensitivity test and is **never selected** anywhere in the repo; `flush.add_` appears only in older moe/prefill lab files. TASK.md: "the judge reads a buffer larger than L2". Our board numbers come from the judge itself; the bf16 path has no prepare-time timing that could be poisoned (LT blobs are frozen, not autotuned at runtime) | **already correct, no action** |
| T7 | **Prepare-time autotune budget** | lee101: no gain (his heuristic was already best); we: +0.9% from the r10 LT sweep | Same conclusion, with a hard constraint he does not have: our LT search must finish inside prepare's 300 s **and** be deterministic, so we freeze blobs instead of tuning at runtime (r12 NOTES:12-14). The remaining headroom is T4's layout cross | **parity** |

---

## 6. The two things we cannot fix by tuning

**(a) qkv at m ≥ 128 (1.77 + 2.50 µs = 0.91% of the board; 1.49% for all of m ≥ 128).** Our qkv128 is a split-K-4 nvjet plus 2.8 µs
of `splitKreduce` (18% of the shape). Nathen gets 13.99/17.09 where we get 15.76/19.59. Everything cheap
has been tried and failed: removing the reduce (same tile 1.7337×), a no-split sibling (1.6591×), the full
LT cross (0.9709 best), stream-K to 132 CTAs (1.50–3.27× slower, U2), cluster WGMMA (0.7–2.5 µs slower,
NOTES.md:482), quack (1.37–3.56×, r12 NOTES:187). His 12–13% must come from a wide-tile WGMMA with an
in-cluster reduce — the thing both we and lee101 failed to build at that size. **Expected value of another
attempt: low; only worth it if the team wants 1.52× badly.**

**(b) The m=32 x-traffic wall.** Pooler/unpooler at m=32 are 2.22/1.64 µs behind, and the mechanism
(64 MB of x through L2) is diagnosed but the fix (lzx: stage x in smem) was refuted. The three remaining
mechanisms are (i) TMA multicast of x across a cluster whose CTAs own *different W rows* (a new cluster
dimension for us — our clusters split K today), (ii) a wider row block (RBW 4/8) accepting fewer CTAs, and
(iii) WGMMA, which removes the per-warp A-fragment registers that force the current 8-way K split. None
has been measured on our kernels.

---

## 7. Ranked experiments

Ranked by expected board % (central), with effort and confidence. µs are per scored shape; board % uses
§2's weights. "Ports to decode" = does it help `decode_layer` at T = 1–32 (the same five projections run
inside every decode step; at T=1 they are 53.9 of 82.07 µs, so a µs saved here is worth ~1.2% of decode
— IDEAS_decode).

| rank | experiment | expected µs | board % | confidence | effort | ports to decode |
|---|---|---|---|---|---|---|
| 0 | **E0 ncu of our own m≤32 kernels** (measurement, de-risks E1/E2/E4; do it first) | — | enables 1–2 | — | 15 min | **yes** |
| 1 | **E1 compression coverage** (`o` all m≤32, qkv m=32, unpooler slice m=1/8) with a geometry that fits each | o −0.8..−1.5 ×4, qkv32 −0.5..−1.0, unp1/8 −0.3 ×2 | **0.8–2.5** (central 1.5) | med | 1 lab + 1 small kernel edit | **yes, 1:1** (o is in every layer; T=32 bucket identical) |
| 2 | **E2 small-m WGMMA/TMA kernel** (pooler first, then unpooler, then qkv m=16) | pooler −1.5..−2.5 ×3, unp −1.5 ×2, qkv16 −1.3 | **1.2–2.2** (central 0.8 @ 40%) | med-low | 2–3 days + H200 | **yes** (T=8/16/32) |
| 3 | **E3 router m=8/16 onto `_tmap`** (split-K) instead of plain `lsk` | −0.6..−1.1 each | **0.4–0.5** | med-high | 1 lab row | **yes** (router in every decode layer) |
| 4 | **E4 pooler/unpooler m=32**: wider row block or x multicast (not smem staging) | −1.0..−2.0 (pooler), −0.8 (unp) | **0.4–0.8** | med-low | 1–2 days | **yes** (T=32) |
| 5 | **E5 freeze the two LT near-misses** (qkv128 tile15 k1 cl6 0.9709, unp256 0.9713) | −0.47, −0.68 | **0.24** | high (measured) | 2 table rows + 1 check | no (verify only) |
| 6 | **E6 router zero without losing the split** (slot workspace + last-arriver, ∉ atomics) | −0.7..−0.9 ×3 (m32/128/256) | **0.5 if it lands** (0.25 expected) | low (B4 and `tz` both lost) | 1–2 days | **yes** at T=32 |
| 7 | **E7 qkv m=128/256 better GEMM** (wide-tile WGMMA + in-cluster reduce) | −1.8, −2.5 | **0.9–1.1 if it lands** (0.1 expected) | low (3 prior failures) | 3–5 days | no (verify only) |

### E0 — ncu on our own lsk/lzk at m ≤ 32 (do this first)

`dev/r12` has ncu only of the *cuBLAS* m ≥ 128 kernels (r12 NOTES:13). The decisive question for E1/E2/E4
is whether pooler m=16/32 at 3.2–2.7 TB/s is **occupancy/MLP-bound** (`long_scoreboard`, warps/SM,
registers) or **access-pattern-bound** (sectors/request on the 3×16 B plane loads, L2 hit on x). They
imply different fixes (E2 vs E4) and different orders.
`bash h200/remote_dev.sh run --timeout 25m -- ncu --set full --kernel-name regex:lzk_kernel --launch-count 4 python3 h200/judge_replica.py dev/r12/cand_r12_a.py --problem bf16 --shapes-re 'layer=pooler.*m=(16|32)' --max-reps 2 --flush-mb 512 --json h200/results/dev/e0.json`
(lium.io rents ncu-enabled H200s; our own pods have counters disabled.)

### E1 — compression coverage (highest expected value)

The bytes are there: `o` at 12 bits saves 4.19 MB per call (16.78 → 12.58 MB, −25%); qkv m=32 saves 9.4 MB;
the unpooler slice 2.1 MB. At today's *achieved* bandwidth that is 1.5 µs (o m=1), 3.2 (qkv32), 1.2 (unp1).
Total 4.0% of the board if the kernels keep their current rate — the biggest identified lever.

Why r7's single attempt failed: `o` is K=1024 with 8 K-split warps, so each warp sees **two** 64-wide
chunks; the decode pipeline has nothing to amortize and the CTA count is 512 (16 rows/CTA), so fixed
per-CTA cost dominates. r7 measured lzk-on-o at 9.34 vs 9.54 in-lab (+2%, "inside margin", r7 NOTES:127).
lee101's v20 entry benchmarks a **c12 qkv m=32** kernel ("MT 4, register ring depth 1, x straight from global,
128 threads, (1,4,8,4) + push reduction", variant `m32x`) — i.e. he changed the geometry at the same time.
**First step:** add LZK entries for `('o',1..32)`, `('unpooler',1/8)`, `('qkv_gate',32)` with
`WK` (K-split warps, currently hard-wired `constexpr int WK = 8`, `cand_r12_a.py:3427`) as a template
parameter ∈ {1,2,4,8} × rows/CTA ∈ {16,32,64} × NB, and A/B each against its plain `lsk`/`_tma`/`_sk`
incumbent in one prepare-only lab (copy `dev/r12/cand_r12_lab2.py`'s structure, `R12_*` hooks).
**Files:** `dev/r12/cand_r12_a.py` (`_LZK_SRC`, `LZK_TABLE`), new `dev/r13/cand_r13_lab.py`.
**Accept:** paired confirm ratio ≤ 0.97 per shape, bit-exact probe rows, poison replay.
**Expected:** o −0.8..−1.5 at each of m=1/8/16/32 (0.4–1.9% board), qkv32 −0.5..−1.0 (0.14–0.28),
unp1/8 −0.3 each (0.24). **Ports to decode: yes**, and decode is where the same `o` plain-BF16 kernel runs
at every T (BACKLOG D8 already flags it; this makes it measurable).

### E2 — small-m WGMMA/TMA kernel

The only technique that explains a uniform 10–13% on five kernels. Design that has not been tried at
small m: W decoded from its 12-bit planes into **registers as the wgmma A operand** (RS form, W on tile-M,
output stored transposed — m ≤ 32 so the epilogue is 64×32), x as the **B operand in an smem ring** (one
shared copy per CTA, which also kills the x re-read that lzx tried to fix), 64-row W blocks, 2 CTAs/SM.
lee101's `wgb` is the existence proof at exactly this size (router m8/16/32 7.7/7.9/8.1 vs cuBLAS 14.9–16.0).
**First step:** pooler m=8/16/32 only, `dev/r13/wg_pool.py`, A/B against `lzk` with
`h200/judge_replica.py --vs dev/r12/cand_r12_a.py --shapes-re 'layer=pooler.*m=(8|16|32)' --flush-mb 512`.
Kill it if it is not ≥ 1 µs better at m=16 after the first working version.
**Risk:** this team's two wgmma attempts both lost — but both were at m ≥ 128 against nvjet, a different
fight. **Ports to decode: yes** (T=8/16/32; nothing at T=1, where m=1 GEMV has no use for wgmma).

### E3 — router m=8/16 on the split-K Triton kernel (cheapest win)

`RK_TABLE` routes m=32/64/128/256 to `_tmap` (split 16–33) and m=1/8/16 to a single-block `lsk`. At m=16 the
`lsk` router moves 6.3 MB in 5.32 µs = 1.18 TB/s with ~16 CTAs; `_tmap` at m=32 gets 3.5 µs for the same
bytes. **First step:** add `('router',8)` / `('router',16)` rows with bm=8/16 × bn=64 × bk=128 × split 16/32
(and measure the `rk_zero` wall-clock separately, as the L2 lab already does) and A/B against 5.32/4.85.
**Files:** `RK_TABLE` (`cand_r12_a.py:2586`), same lab. **Expected:** −0.6..−1.1 µs at m=16, −0.4..−0.8 at
m=8 → 0.3–0.5% board. **Ports to decode: yes.**

### E4 — pooler/unpooler m=32 without smem-staged x

Options in preference order: (i) TMA multicast of the x tile across a cluster whose CTAs own **different W
row blocks** (our clusters split K today; `dev/r10/cand_r10_zg4.py` already implements multicast variants
that were never launched on H200 — port that machinery, change the cluster axis); (ii) RBW 4/8 with 64/32
CTAs; (iii) rely on E2's smem ring. Kill (i) if a 4-CTA cluster does not cut the pooler32 time by ≥ 1 µs.
**Expected:** pooler32 18.35 → 16.3–17.3, unp32 17.24 → 16.4 → 0.4–0.8% board. **Ports to decode: yes.**

### E5 — the two LT near-misses (do it in the same check as anything else)

qkv m=128 (tile 15, split-K 1, cluster 6) confirm 0.9709 (2.91%) and unpooler m=256 `0.9713` (2.87%) both failed
the 0.97 freeze bar by a hair (r12 NOTES:185-190). They are real, measured, poison-clean candidates.
**First step:** add both to `R12_LT` with `R12_LT_PREV` restore entries, one check. **Expected:** −0.47 and
−0.68 µs → 0.24% board. **Ports to decode: no** (verify-only shapes).

### E6 — router zero with the split kept

The L2 diag is unambiguous: with `rk_zero` moved outside the timed replay the router is 13.3%/9.9%/8.0%
faster at m=32/128/256, but a split=1 store kernel (`tz`) is 2.70×/4.84×/4.37× **slower** — the split is
earning more than the zero costs, and the zero is exposed. B4's in-kernel first-writer zero also lost
(1.22–1.25×). What has not been tried is lee101's `rtr` shape: *S* plain CTAs write partials to per-slice
slots, the last arriver per tile sums them (no atomics, no fill kernel, one launch). That is a new kernel,
not a tweak. **Expected:** −0.7..−0.9 µs × 3 shapes → 0.5% if it lands, ~50% odds. **Ports: yes** at T=32.

### E7 — qkv m ≥ 128 (park unless chasing 1.52×)

See §6(a). If attempted: wide-tile WGMMA (BN 128/256 over the 2304 N rows), split-K over a 2-CTA cluster
reduced in DSMEM, which is the one shape Nathen beats us by 12–13% on. Do not spend a check on any
cuBLASLt variant: the cross already covered it.

### Recommended order

**E0 → E1 → E3 → E5 (ride along) → E4 (if E0 says access-pattern) or E2 (if E0 says occupancy) → E6 → E7.**
Rationale: E0 costs 15 minutes and decides between E2 and E4; E1 is the largest single lever with a
one-day cost; E3 and E5 are nearly free and can ride in the same lab/check as E1.

---

## 8. L2-flush check (`h200/replica_core.py`)

Done, clean, no action:

- `Timer.__init__(kind="read")` is the default; `flush()` runs `_replica_flush` — a Triton kernel that
  `tl.load`s a 512 MB buffer and writes one int per program (`h200/replica_core.py:496-568`). Docstring:
  `"read" (the judge: reads a buffer larger than L2) or "write" (GPU MODE eval.py: fill_)`.
- `kind="write"` (`self.buf.fill_(1)`) is commented "leaves dirty lines in L2 (write-back during the next
  kernel): sensitivity test only" and is **never selected** in the repo. `flush.add_` appears only in older
  moe/prefill lab files, not on the bf16 path.
- TASK.md: "the judge reads a buffer larger than L2 just before it" — matches our `kind="read"` exactly.
- Consequence: lee101's v13→v14 gotcha (+1.2% on his own prepare-time picks because `flush.add_` dirtied
  L2) has **no analogue in our numbers**, because (a) we flush by read, and (b) our bf16 board numbers are
  judged, not self-timed, and the LT blobs are frozen rather than autotuned at runtime. Any *future*
  prepare-time A/B (E1, E3, E4) must use `replica_core.Timer` with the default kind, never `fill_`.

---

## 9. Measurement caveats and sources

**Profile vs judge, don't mix them.** Our profile's per-shape kernel durations are 1.0–2.0 µs *below* the
judge's per-call times at m ≤ 32 and ~0 at m ≥ 128 (e.g. pooler m=1: 13.3 profiled, 14.86 judged; qkv m=1:
8.4 vs 10.41; pooler m=128: 22.6 vs 20.85 — it even flips sign at large m). The judge is truth for the
budget; the profile is only reliable for *which kernel ran* and for kernel-vs-floor ratios. Do not size a
small-m experiment from the profile's absolute µs.

**The "~1 µs/kernel fixed cost" at m=1 is a hypothesis, not a finding.** The gap at m=1 is uniform across
five kernels of 4.8–14.9 µs (1.07/1.02/1.57/1.11/0.98) and each shape is a *single-kernel* graph, so the
deficit cannot be inter-layer launch overlap. Two candidates remain — a per-kernel cold start (ramp,
first-wave DRAM latency) or a steady-state rate difference. Discriminate for free: time a graph that
replays the same kernel twice and compare the marginal cost of the second call with the first, using
`replica_core.Timer` at 512 MB read-flush. If the second call is cheaper, it is a ramp (fix: fewer waves /
more CTAs); if it is the same, it is the rate (fix: E2).

**Sources.** Our numbers: `dev/r12/profiles/cand_r12_a.9a6aabaa811e487f.txt` (scored table + 30 per-shape
profiles), `TASK.md` (floors, weights, cold-L2 statement). Nathen: `README.md` on branch `solution` and
`results/v18_shapes.csv` (fetched 2026-10-27; his six load totals sum from the CSV exactly), MIT licence,
no code read or copied. lee101: `README.md` (master, best judged bf16 = 1.149 v11 — **stale**) and
`docs/ideas.md` lines 392–463 (v11–v23; his v22 judge 1.459, CI 1.437–1.481; note his wgg numbers are
"incl ~3 µs offset", so treat them as directional, not as benchmarks). Our history: `NOTES.md` (237-240,
252-268, 482, 591, 626), `dev/r7/NOTES.md:1-10,104-129`, `dev/r9/NOTES.md:38-81`, `dev/r10/NOTES.md:35-60,
215-226`, `dev/r12/NOTES.md:1-20, 100-106, 185-199`, `dev/cz7/NOTES.md`, and
`dev/research/ideas/BACKLOG_2026-10-27.md` (B1–B10, U1–U3, D8).
