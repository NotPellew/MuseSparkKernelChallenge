# opus: ideas from the decode visuals (stack10), with addenda 1 + 2 folded in

Agent: opus (Claude Opus 5.5), 2026-10-31 ~09:45-10:15 CET. Brief md5 84df35d1; ADDENDUM efc59848; ADDENDUM2 1cf14d25.
Every number is tagged **M** (MEASURED, with file / row) or **C** (CLAIMED, with basis). The visuals data is `dev/research/visuals/data/model.json`
(md5 b00de881; stack10 = judge check b51f1ab5, 2.1437x). Scratch: `opus_scratch/` (bench, SASS, preflight JSONs, REQUESTS.md).
No box, no okc, no git writes. Local runs: judge-nvcc 13.0 preflight of stack10 and alygg77 (both PASS); a Triton microbench on the 5070 Ti (§4).

## 0. Score map: where the decode % actually sits (M: model.json, my script)
Linear sensitivity, from the judge medians per load: d1 0.172 / 0.060 %/µs (sliding / full), v1 0.115 / 0.040, d16 0.081 / 0.028,
d32 0.063 / 0.022, v16 0.045 / 0.016, v32 0.033 / 0.012. This matches the brief's per-T table (T1 0.232 = 0.172 + 0.060).
Summed over all 12 shapes as Σ (exclusive µs − nominal floor) × %/µs:

| role | exclusive time, score-weighted | excess over floor | where |
|---|---|---|---|
| experts (moe_fused) | 47.8 % | **14.8 %** | d1s 22.1 vs 11.8 µs ... v32s 198.8 vs 129.8 |
| attention | 15.5 % | 7.5 % | mostly full T16+/T128+ (page-1 gather) and T1 latency |
| `_boundary2` | 3.4 % | **3.2 %** | 4.3-5.0 µs at T≤32, 5.8-8.4 at T128/256, floor ~0.02-1.75 |
| pooler+router | 13.1 % | 2.2 % | |
| qkv | 7.6 % | 2.1 % | |
| `_boundary1` | 1.7 % | 1.5 % | T16+ only (O1 removed it at T≤8) |
| unpooler | 6.5 % | 1.5 % | |
| o | 3.7 % | 1.2 % | |
| `_route` / `_route_split` | 0.9 % | 0.8 % | T128/256 / T32 |

For reference: 1 µs on every shape = +0.686 %. Top-50 needs **+5.2 %**, i.e. ~8.9 µs per layer-shape (M: gap_vs_top_2026-10-31.md).
Honest summary up front: the ideas below that I would bet on add up to about **+2-3 % (C)**. That gets us to ~2.18-2.20 (rank ~150), not the top 50.
The top 50 needs a structural MoE change (W1) on top of them.

## 1. Every slow timing: why it takes that long, and the verdict (addendum §1)
CUT = remove work; REORDER = move off the critical path / overlap; GLUE = fuse with a neighbour; KEEP = at its practical floor, or every route is closed.
Exclusive µs from stack10 model.json (rule A, 24 replays). "ach" = the achievable floor in the table (measured single-kernel stream curve).

| kernel / phase | T regime | µs (M) | floor nom / ach | why it takes that long | verdict + basis |
|---|---|---|---|---|---|
| graph head (launch → 1st kernel) | all | 2.5-3.5 | — | GPU front end starts the graph; host lead ≥ 97 µs (M host_lead_min) | KEEP: the judge subtracts ~4.29 µs fixed cost on both sides (M judge overhead_us) |
| inter-kernel idle | T128/256 | 0.22-0.72 per edge, 3.2-3.6 per shape | 0 | PDL off above `PDL_MAX_T = 32` | **KEEP.** vjeux measured PDL as a ~1 % loss at T=256 (M: comment at `okc-2026/muse_decode_layer.py` `PDL_MAX_T`); our PDLX was NOISE (D-RF-PDLX). The ceiling is ≤ 0.36 % even if every gap vanished |
| qkv sk2 (96 CTAs) | T≤32 | 9.8-11.3 | 7.86 / 9.65 | first kernel, so no PDL window; ~2.5 µs fixed + 3.8 TB/s (stamps: wait 0.90, work 8.19, tail 0.77) | KEEP: QKSW / QKSK / alygg77 neg #8 (saturates at 96 CTAs) |
| qkv qb (v18) / nvjet | T128 / T256 | 13.8 / 18.2 | 7.86 / 9.77 flop | T256 runs at ~60 % of MMA peak | small: alygg77's Lt pick `lead_kq256` (idea 6) |
| attention, sliding | d1s / v1s | 5.0 / 8.1 | 0.11 / 0.66 | latency chain: wait → q → K/V DRAM trip → merge (32-33 CTAs) → gated norm | KEEP: PDLKV REAL LOSS; SL2 variants lose in-layer (W3 ≤ 0.13 %) |
| attention, full | d1f / v1f | 11.0 / 14.7 | 4.27 | 2 dependent DRAM trips + 3 L2 trips after the merge (alygg77 FACTS §4) | KEEP (≤ 0.4 % in total) |
| attention, full | d16f / d32f | 89 / 170 | 63 / 126 | page_size 1 with **randperm pages** (reference.py:261): 128 B random rows. The load-only path is 93-96 % of the time (A-FQ8 Phase 0) | KEEP: the nominal floor understates this gather's real floor |
| attention, full | v16f / v32f | 103 / 195 | 63 / 126 | same, plus merge/finalize 8.2-8.3 µs and a ~10 µs slowest-CTA tail (A-LP-BUDGET) | REORDER (tail scheduler, A-SP-RTREE) is only +0.6-1 % (C), heavy; not this week |
| attention, sliding | T16-256 | 7.8-15.0 | 1.6-4.5 | latency-bound window | KEEP |
| o sk2 | T≤32 | 4.0-5.3 | 3.50 / 4.77 | at the achievable curve | KEEP; NF `o m8` route is −0.38 µs at v1 (C, alygg77 FACTS §8) |
| o (v18) | T128/256 | 6.5 / 8.8 | 4.3 flop | the K loop is 87 % tensor-busy at m256 (alygg77 §8) | KEEP |
| `_boundary1` | T16/32 | 4.4-4.8 | 0.16-0.22 | fixed latency chain: PDL wait, L2 trip, 2 reductions, store | **GLUE = extend O1 to T=16** (idea 5), blocked by the 32-row instance's routing-warp registers. Epilogue folds lost (F1, B1PX) |
| `_boundary1` | T128/256 | 5.4 / 9.5 | ~2.7-5.5 real (C) | one program per token, about 24 MB of real traffic at T=256 (s fp32 in, a in, s1 fp32 + h out) → ~2.6 TB/s | **CUT** (bandwidth-shaped kernel, idea 3) |
| pooler+router sk2f | T≤16 | 17.0-18.1 | 15.7 / 18.2 | at the achievable curve; routing warps included (v2bw4 / rw8) | KEEP; FP32-router compliance (item 0) touches this kernel at T≤8 |
| pooler / router (split) | T32 | 14.4 / 4.9 | 14.0 / 1.75 | the router is a separate sk2 at T=32 | small |
| pooler+router nvjet | T128/256 | 24.4 / 30.9 | 15.7 / 18.5 | m256: 60-62 % of 989 TF (alygg77 §4) | Lt picks (idea 6): −0.96 / −1.32 µs (C) |
| `_route_split` | T32 | 3.9 | 0.22 | latency-bound top-8 + norm | KEEP. Folding routing into the MoE prologue lost (NP2G) |
| `_route` | T128/256 | 5.0 / 6.3 | ~1 | one program per token, top-8 + pooled RMS | **CUT** via alygg77's one-warp (token, 2) route finish (idea 3) |
| experts TINY | d1s / d1f | 22.1 / 28.7 | 11.8 / 17.7 | ramp (route tables + first TMA) ~3-4 µs, then a 57 MB stream at the size-matched ~3.7 TB/s (= 15 µs), then grid barrier + combine ~2 µs (C, from stamps + alygg77 §1/§2) | KEEP the stream; REORDER the ramp is W2 (stamp the first-TMA time first). KPERM gives 0 here (§3a, M) |
| experts TINY2 / MID | v1 / d16 | 56.0-69.7 / 57.8-78.3 | 41.3-53.1 / 41.3-59.0 | MID phase B is consumer-bound (issue 51.9 %, alygg77 §6); the split 16-token expert reads its weights twice (7.7-11 %) | KPERM gives 0: scales are already shared per 64-K (§3a, M). Second read: neg #5 (1 %) |
| experts WGS | d32 / v16 / v32 | 88-91 / 131-144 / 196-199 | 59 / 94-106 / 130 | **boundary-bound**: unit ends stall each CTA for 10.5-21.7 µs in total; the landed rate is 1.6-3.4 TB/s against a 4.4 ceiling (alygg77 §6). Decode costs 20.1 instructions per weight word | **CUT: KPERM3** (idea 1) + B4FIN (idea 4); the rest is W1 |
| unpooler sk2 (sliced 1024 cols) | T≤8 | 3.6-3.9 | 1.75 / 2.75 | small stream + fixed cost | KEEP |
| unpooler sk2 / nvjet | T16-32 / T128-256 | 13.6 / 20.8-24.9 | 14.0 / 14-17.4 | at the curve / ~60 % MMA | Lt pick m128/m256 (idea 6) |
| `_boundary2` | T≤8 | 4.3-5.0 | 0.02 / 0.48 | **last kernel, nothing overlaps.** One CTA per token: PDL wait, S partial loads, 2 dependent 8192-wide reductions, then **48 KB of stores from ONE SM** at the measured 40-50 GB/s per-SM L2 write rate = ~1.0-1.2 µs of drain alone (C: alygg77 FACTS §1). ncu: imc_miss / mio / short_scoreboard 28 % each | **CUT: column-split with redundant scalars** (idea 2, new). Folds lost (F2, B2FOLD, GFF) |
| `_boundary2` | T16/32 | 4.6-4.9 | 0.16-0.22 | same chain, unsliced (8192 live columns) | KEEP (redundant full-row reads would cost more than they save) |
| `_boundary2` | T128/256 | 5.8 / 8.4 | ~2.7-5.5 real (C) | about 24 MB at T=256 at ~2.9 TB/s | **CUT** (idea 3) |

## 2. Ranked ideas

**Item 0: compliance, not speed (decide first).** stack10 feeds the router a BF16 activation at T≤8, but SGLang uses FP32 there
(baseline.py:134 `ROUTER_FP32_MAX_TOKENS = 8`; TASK "BF16 wherever SGLang's kernel keeps BF16"). alygg77 FACTS §5 calls the BF16 version non-compliant.
Their interleaved FP32 router stage was at board parity (0.06-0.09 % slower, local). Expected cost to us: 0 to −0.6 % (C).
A rule-review failure would cost far more than that. **This is Yannic's call.** It also changes the d1/v1 comparison with alygg77 (they pay for FP32).

| # | idea | mechanism | µs attacked (M) | expected gain (C) | physics | why the KB doesn't kill it | cheapest falsifier | effort / risk | legality |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **KPERM3 port into our WGS MoE** (d32 / v16 / v32) | lossless K-permutation inside each 256-K stage, so a lane's step j of all 4 load groups is scale block 4t+j: one 8 B scale load and one scale build per stage instead of per k16 step. Prepare: `_kperm_codes` / `_kperm_rows` / scale permute (0,5,1,2,4,6,7,3); device: the x gather into xA + the consumer scale load (alygg77 `kernels/muse_decode_layer.py:5707, 5878, 6851-6896, 9907`) | WGS exA d32s 90.7, v16s 144.0, v32s 198.8 | alygg77 local −2.05 / −3.01 / −5.92 µs → **+0.6 %**; their judge (d32s +3.1 %, v16s +5.2 %) → up to +1.5 %. Range **+0.6-1.5 %** | MoE WGS is instruction-co-bound in steady state (20.1 → 18.4 instr / weight word, alygg77 §7). My compile (judge nvcc 13.0) of our main build: PRMT 542, theirs 158; total 23,704 vs 22,368; same 96 regs, 0 spills (M: `opus_scratch/pf`, sass_ops.py) | not in the KB; our WGS still has `OKC_WGSSC2 ... one scale build per k16 step` (cand_stack10.py:5463). 0 hits for "kperm" in stack10 (M) | local: port + compile + preflight (regs ≤ 96, no spill) + bit-tolerance (the order changes inside an MMA, so bitid10 won't be identical: use the ref check); then H200 A/B 20 min | 1 day; risk: the WGS32 lesson (schedule-sensitive, alygg77 neg #4), so re-time on our base | lossless repack: legal (TASK Weights) + Apache attribution |
| 2 | **`_boundary2` column-split at T≤8 (new)** | grid T × C (C = 4-8), no cross-CTA sync. Every CTA recomputes both per-token scalars over only the **1024 live** sliced columns (UNPOOL_SLICE). The dead-column term Q = Σ_{c≥1024}(a2·s1)² comes from s1 alone, so it is pre-wait or written by the routing warps that already write s1 (o1b). CTAs c>0 write their s2 slice (= a2·s1) before the wait. Each CTA stores 6 KB instead of 48 KB | b2 exA d1s 4.40, d1f 4.27, v1s 4.96, v1f 4.94 | −1.0 to −1.5 µs per shape → **+0.39-0.58 %** | store drain 48 KB / 45 GB/s per SM ≈ 1.07 µs → 0.13 µs; dependent reductions 8192 → 1024 wide | D-RF-GLUE's 8-CTA cluster used a **DSMEM all-gather + cluster sync** (lost 0.1-0.9 µs). This one needs no communication. F2 / B2FOLD / GFF were folds into the unpooler. vjeux's `_bnd2_sums/_apply` v2 is two launches with atomics | local Triton bench (§4, ran) → H200 nsys of b2 at d1s/v1s, 15 min | 0.5 day; low risk (Triton, ~40 lines) | legal; fp32 order changes only |
| 3 | **T128/256 glue rebuilt for bandwidth**: `_boundary1`, `_boundary2`, `_route` | port alygg77's Gluon row boundary `_graft_row_boundary` (`:11786`) and the one-warp (token, 2) route finish `_graft_route` (`:11837`), or our own multi-row-per-CTA kernels with vector loads | v16s b1 5.38 / route 5.04 / b2 5.76; v32s 9.54 / 6.30 / 8.40 | at ~4 TB/s on ~12 / 24 MB real traffic: v16 −5.7 µs, v32 −7 µs → **+0.4-0.65 %**. alygg77 glue at v32s 18.4 µs vs our profile 23.7 µs (different methods) | b1/b2 move ~24 MB at T=256 (C, tensor sizes); they run at 2.6-2.9 TB/s | GLUELT only tried 2/4 tokens per Triton program (under-filled T=128). A different kernel shape was never tried | **local**: both are Triton/Gluon, so they run on the 5070 Ti; head-to-head at T=128/256 in 30 min. Then H200 nsys 15 min | 0.5-1 day; check that Gluon is in the judge's Triton (their file passed the judge) | Apache; their CUDA glue uses `tvm_ffi` load_inline: **avoid that part** (rule wording "load_inline") |
| 4 | **B4FIN** WGS build at 16<M≤32 | column-parallel final pass + fixed-order ss partials (alygg77 `:3870, 6323, 6562, 6716-6720, 13108`) | d32s/f MoE 90.7 / 88.1 vs d16s 78.3 (2x the tokens, same number of experts) | −2 to −4 µs at d32 → **+0.15-0.35 %** | the M=32 final pass is under-parallel | not in the KB | ship with idea 1 (one A/B); separate arm | +0.5 day; WGS32-type schedule risk | Apache |
| 5 | **O1 at T=16** (delete `_boundary1` at d16) | O1 already removed b1 at T≤8 (o1b REAL WIN 0.9938). T 9..16 needs routing warps in the 32-row sk2f instance (M: D-RF-O1 "not covered") | b1 exA d16s 4.40, d16f 4.78 | −3.4 / −3.8 µs (net of ~1 µs epilogue cost) → **+0.38 %** | removes a launch + 2 reductions + an L2 trip from the chain | blocked by the 96-reg cap ("8 warps spilled"). Untried: 2 × 16-row halves, or a `setmaxnreg` split of routing vs consumer warps | local compile: regs / spills of the 32-row instance with routing warps (preflight) | 1 day; medium | legal |
| 6 | **cuBLASLt pinned plans at T128/256** | alygg77 `_GRAFT_LT_PICKS` + `_GRAFT_QKV256` (`:11974-11992`), via the context-bind helper | v32s qkv 18.2, pr 30.9, un 24.9; v16s pr 24.4 | their in-layer: v32s −2.0/−2.2, v32f −2.8/−3.4 µs → **+0.1-0.2 %** | best tiles at 60 % MMA | D-LT256 rejected a *new sweep*; this is a measured pick list | H200 A/B 15 min | 0.5 day; picks may be node / layout-specific | Apache (credit "matvey" per their NOTICE) |
| 7 | **MoE fence diet** (WGS) | alygg77 neg #3: "fence count is the cost, not the warp". Release doneA per 2 phase-A units (one `red.release.gpu` per pair) where phase B is ≥ 1 unit behind; designated-finisher shares already fire-and-forget | unit-end release 0.9 µs each (alygg77 §2) | −1 to −3 µs at d32/v16/v32 → +0.1-0.3 % | fewer MEMBAR.GPU per CTA | their NOFENCE removed a different fence: +0.23 % on MoE, 0 in decode | stamps of the unit ends, H200 20 min | 1 day; medium (sync correctness: KernelLab analyzer + synccheck) | legal |
| 8 | NF `o m8` route (v1 only) | MIT route `smallm2_o` family | v1 o exA 5.28 / 5.38 | −0.38 µs → +0.06 % | — | alygg77 kept it (8/8 runs) | H200 | 0.3 day | MIT attribution |

## 3. The three repos (addenda 1 + 2)

**3a. Measured locally (judge nvcc 13.0, `dev/tools/preflight.py --jobs 1` on scratch copies, both PASS; SASS kept in `opus_scratch/pf/sass_*`).**
| build (used at) | stack10 SASS total / PRMT / IMAD / LDS | alygg77 | read |
|---|---|---|---|
| WGS main (T>16: d32, v16, v32) | 23,704 / 542 / 3,711 / 602 | 22,368 / 158 / 3,237 / 506 | KPERM3 is the whole difference in the hot loop |
| TINY / TINY2 / MID (T≤16) | 5,488-5,736 / 46 / 1,038-1,116 / 176-179 | 5,192-5,240 / 42 / 1,048-1,060 / 172-174 | no KPERM-type gap |
- **KPERM does nothing at T≤16 (M, source):** the skinny path already keeps one scale pair (rows g, g+8) per lane per 64-K chunk. Each lane loads x[64c+16t .. +16], one scale word `swd` per chunk, and `OKC_SKSC2` builds both rows with one PRMT + IMAD (cand_stack10.py:6365-6377).
  This agrees with alygg77's judge data: their gains appear only on the WGS loads (neg #8, FACTS §7). So **the d1 / v1 / d16 gap to alygg77 is not KPERM**.
- alygg77's TINY builds use 145 regs and the preflight analyzer flags war=15 (ours: 0 after the np2w WAR fix). Do **not** port their tiny build.

**3b. alygg77 vs stack10, per load** (judge speedups, different runs and clusters; M: their RESULTS.md, our b51f1ab5):
d1 1.030, d16 1.030, d32 1.039, v1 1.002, v16 1.031, v32 1.040 (alygg / ours).
Attribution: d32 / v16 / v32 ≈ KPERM3 (+ B4FIN at d32, + Lt picks at v16/v32) (C, strong). d1 / d16: not attributable from single runs.
Their own FACTS §3 show the same file swinging ~6 % per shape between runs, and they pay for an FP32 router. **Needs the paired H200 A/B (box_job.sh exists).**
Map of their changes on top of vjeux:
| alygg77 item | file:line | stack10 status |
|---|---|---|
| KPERM3 | :5707, 5878, 6851-6896, 9907 | **missing** → idea 1 |
| B4FIN (16<M≤32 WGS) | :3870, 6323, 6562, 6716 | **missing** → idea 4 |
| cuBLASLt picks T128/256 | :11974-12011 | **missing** → idea 6 |
| exact FP32 router at T≤8 (b1 writes `ROUTER_OUT`, `_pool_router_fp32`) | :10448-10466, 11245-11251 | **missing** → item 0 |
| 8-CTA cluster boundary `glue_cluster_boundary` (DSMEM squares) | :11431-11460 | tried by us (D-RF-GLUE), lost on our base |
| Gluon row boundary `_graft_row_boundary` | :11786-11835 | **missing at T128/256** → idea 3 (at T≤8 we have O1, which they don't) |
| one-warp (token, 2) route finish `_graft_route` | :11837 | **missing at T128/256** → idea 3 (at T≤16 our routing warps live inside sk2f) |
| per-T compose tuner (graft on/off, boundary warps) | :12100-12200 | partly: we freeze picks; adopt only measured rows |
| sliced b2 (`b2s`, one CTA per row, T≤8) | :11748 | ours is the Triton `_boundary2`; idea 2 goes further |
| context bind, no Marlin bank | FACTS §3 | robustness only |

**3c. vjeux f35a41e vs our 3fa2f6b (M: diff in /tmp/opus_vj).** Top-level constants and pins are unchanged (`PIN_PICK`, `PDL_MAX_T = 32`, `DEFAULT_MOE`, `TUNE_MARGIN`).
No `OKC_*` macro appears that the old file lacks; 62 macro defaults were collapsed (dead switches). The earlier 5f9f7c7 analysis found all device strings sha1-identical.
I did not verify preprocessed-TU identity for f35a41e itself. **Verdict: no functional change. Nothing to port; stay on 3fa2f6b.**

**3d. NathenFernandes v18 (MIT, 86aff75).** In stack10: the v18 qkv / o / unpooler kernels at 65≤T≤256 (`qb_*`, `ol_projection`, `rl_early_projection`; D-VJ-V18AB REAL WIN −0.69 %).
Not in stack10: all small-m routes (`smallm2` pooler m8, `warps` qkv16, `m32x` qkv/pooler/unpooler m32, `smtrace1/8`, the v16/v17 bundles qkv8/o16/pooler16/unpooler16/o32/pooler32/unpooler32), plus `router128/256` and the m256 unpooler Lt descriptor.
Our pooler at T≤16 is fused with routing (sk2f), so NF's pooler routes would break that fusion. At T=1 our dense times already equal the best standalone ones (o 5.23 vs 5.24, pooler+router 17.0 vs 13.36 + 3.69). **Only `o m8` is worth an arm (idea 8).**

**3e. "Kernel gluing" techniques across the three repos**
| technique | where | stack10 | µs it attacks |
|---|---|---|---|
| boundary folded into the o epilogue + fused-pooler combine (no barrier) | ours O1 | have (T≤8) | b1 at T=16: 4.4-4.8 (idea 5) |
| router fused into the pooler (one launch) | vjeux bfp fused pooler+router; alygg77 `bfp_fused_pooler_router` :9449 | have (sk2f + routing warps) | — |
| route finish fused into the router tail (one warp per (token, 2)) | alygg77 `_graft_route` :11837 | have at T≤16 (routing warps); missing at T128/256 | route 5.0 / 6.3 |
| 8-CTA cluster boundary (DSMEM) | alygg77 :11452 | lost for us | — |
| Gluon one-pass row boundary | alygg77 :11786 | missing at T≥128 | b1 / b2 at T≥128 (idea 3) |
| b1 writes the router's FP32 copy (fused precision fix) | alygg77 :10466 | missing | item 0 at ~0 cost |
| PDL chain with pre-wait weight stages (2 stages optimal) | vjeux, all | have | — |
| split-K reduce folded into the next glue | vjeux (`_boundary2` sums S partials) | have | — |
| x gather into xA fused with the KPERM permutation | alygg77 :5707 | missing (part of idea 1) | — |

## 4. Local experiment: `_boundary2` column-split (idea 2), RTX 5070 Ti, Triton, CUDA graph of 64 launches
Script `opus_scratch/b2cs_bench.py`: the base kernel body is copied from cand_stack10.py:14315 (PDL off locally). Result: `opus_scratch/b2cs_bench.out`.
RESULTS_PLACEHOLDER

## 5. Wild ideas (worth a falsifier, low probability)
| # | idea | why it might be big | falsifier |
|---|---|---|---|
| W1 | **Expert-per-cluster WGS**: 8-CTA clusters (max 15 resident at ~200 KB smem, alygg77 §1) each own one expert's whole w13 → SwiGLU → w2 chain. The phase-A → B handoff and post-norm use cluster-scope barriers / DSMEM, not gpu-scope releases; only the per-token combine stays global (red.add, or the unpooler prologue) | targets the whole WGS loss budget (ramp 3-6, waves 3-6, shadows 4-12, end 7-11 µs at d32/v32): experts' excess is 14.8 % of score. 120 SMs can still saturate HBM (bare TMA 140-207 GB/s per SM) | loads-only proxy with cluster barriers in place of the doneA protocol at d32 / v32: landed rate vs 4.4 TB/s, 1 H200 job |
| W2 | **TINY ramp removal**: the routing warps (already in sk2f at T≤16) write the MoE's job table and expert list, so the MoE issues its first TMA one L2 trip after the wait | D-RF-MOE: route tables 1.8-2.8 µs at every shape; d1s alone is 0.172 %/µs | stamp "wait-return → first TMA issue" in the TINY/MID builds; if under 0.5 µs, drop it (FAST1 already issues early) |
| W3 | **PDL fork at T128/256**: router GEMM → `_route` (triggers dependents at entry) → pooler GEMM (doesn't read routes) → MoE waits on the pooler (PDL) + a route-done flag | `_route` 5-6.3 µs leaves the critical path: +0.4-0.6 % (C) | needs an own pooler kernel (nvjet waits on its own); co-residency slowdowns are measured elsewhere (alygg77 §4) |
| W4 | one fused "unpooler + b2" per token-slice at T≤8 via split-N (not split-K) unpooler: each CTA owns 128 output columns × full K, so no partials. b2 becomes a per-CTA epilogue + idea-2 scalars from a 1-counter | removes the S-partials round trip and the b2 launch | B2FOLD's lesson (one CTA can't write T×8192) doesn't apply because every CTA writes its own slice; but a counter wait is needed for the scalars → the B1PX risk |

## 6. What I would stop doing
- PDL / gap work at T128/256: the 3.2-3.6 µs of visible idle per shape is a measured −1 % (vjeux) / NOISE (PDLX) lever.
- Any glue fold that needs a grid barrier, last-CTA or polled counter (F1, F2, B1PX, GFF/GFF2, B2FOLD, NP2G). The physics: 40-50 GB/s per-SM L2 writes, ~0.9 µs per publish+acquire.
- L2 prefetch in any form (PF1, PF2, PP, alygg77 neg #4), qkv stream-K / SM fill, expert byte compression (4.000 bits), cuBLAS sweeps beyond the measured picks.
- Reading single cross-node judge deltas under ~2 % (alygg77 FACTS §3: ±6 % per shape swings), and porting KPERM into the TINY/MID builds (§3a: nothing to gain).

## 7. The single bet
**Port KPERM3 (+ B4FIN in the same A/B) into our WGS MoE.** It is the only lever here that another team has already measured **on the judge**, on the same vjeux base, in the component (MoE WGS at d32 / v16 / v32) that holds the most excess.
The SASS shows the exact mechanism in our build (PRMT 542 vs 158), and it is a lossless, legal, serving-portable repack. Expected +0.6-1.5 % (C), in 1-1.5 days with one H200 A/B.
In parallel, at ~0.5 day each, I would ship the cheap glue cuts (idea 2 at T≤8, idea 3 at T≥128). Before any submit, settle item 0 (the FP32 router at T≤8).

## Tool requests
See `opus_scratch/REQUESTS.md`.
