# opus v2: ideas from the decode visuals, re-ranked for the portable base (stack10r rnx + B2 + B3)

Agent: opus (Claude Opus 5.5, OpenCode Anthropic provider). v1 = `opus.md` (md5 6a6bda2b, 2026-10-31 09:45-10:08 CET, cut off before §4; left unedited).
v2 = this file, written 2026-10-31 11:00-11:40 CET (10:00-10:40 UTC). Labels: **M** = MEASURED (file / row / line), **C** = CLAIMED (basis given).
No box, no okc, no git. No new GPU run: §4 reuses the v1 run. The only new local work is a CPU census of existing SASS dumps (`opus_scratch/stage_loops.py`, `stage_loops.out`).
Inputs (md5 prefix): BRIEF 84df35d1 · ADDENDUM efc59848 · ADDENDUM2 1cf14d25 · ADDENDUM3 2de1fb1c · model.json b00de881 · stack10 1c7a451e · rnx d52a58ab · audit 67e22615 · Sol review 19521a8a · PORT_PLAN_moe 34172bef · baseline.py 39d19069 · m1_readout 8f329df9 · alygg77 decode b0efa504 / FACTS 6898de2b.

**Provenance (not blind).** After v1 was cut off, coordinator messages relayed from Yannic / root steered this continuation:
- (a) a priority on the WGS scale-decode (KPERM3) and the FP32-router integration, and a request to name the best next experiment after the BF16-boundary and single-layout requirements;
- (b) §4 must use the existing bench output, with the dead-column arms labelled non-portable and no rerun;
- (c) an exact-dequant add-on, later withdrawn. It was never started and nothing was written for it;
- (d) a scope correction: finish only this report, from the original sources.

Those messages also named active implementation lanes. Nothing about the lanes is used here. The KPERM3 single bet is unchanged from v1, which was written before any steering.

**Independence.** I opened no other member's report and no PLAN_* file. One repo-wide `grep` printed single matching lines from `sonnet.md`, `PLAN_T3_fable.md` and `strategy_2026-10-31/kimi.md`. No number or claim here comes from them: the KPERM3 numbers come from alygg77's FACTS §7 and from my own SASS census.

## Changelog v1 → v2 (10 lines)
1. §4 is finished from the existing `opus_scratch/b2cs_bench.out` (no rerun). Every column-split arm needs the dead-column tail, i.e. the harness's identity all-gather, so the result is a NON-PORTABLE diagnostic. 2 of the 5 arms are invalid because of a coverage bug in the bench.
2. ADDENDUM3 is applied: every idea carries PORTABLE yes / no / unclear, with file:line evidence from baseline.py, serving/, the SGLang source, the audit and Sol's review.
3. Dropped: v1 #2 (`_boundary2` column split), v1 #5 (O1 at T=16, which is N2) and W4 (unpooler + b2 across the all-gather). alygg77's T=1 "design A" is flagged non-portable.
4. The base moved to stack10r rnx (d52a58ab) + B2 BF16 rounding + B3 one WGS layout at every T. v1's item 0 (FP32 router) exists there as R1.
5. New #2: fuse the FP32 router into the pooler at T≤8. This removes R1's 2 serial launches and its duplicate 8.4 MB stream. An rstd hand-off avoids a 32 KB/token FP32 copy.
6. New #3: the B3 small-T MoE tax is unmeasured, and RR is off with the WGS build (rnx:15332-15346). Measure it first, then fix the WGS small-M path.
7. KPERM3 evidence upgraded. A stage-loop census (M, static SASS) shows 325 → 295 instructions per 256-K stage, PRMT 16 → 4, LDS 8 → 5. c1b's loop is the same as ours. M1 stall shares added.
8. ADDENDUM2 gaps filled: the vjeux f35a41e moe/bf16 check, alygg77's credit list mapped against N1/N2/N3, and the gluing table with file:line for all three repos.
9. The single bet is unchanged (KPERM3) and is now argued under B3. The FP32-router fusion is the parallel track with the larger µs, gated by an H200 measurement of R1.
10. The score map adds the portable-base deltas (O1 off, R1, B3) as C. §6 adds "no gains that depend on identity collectives".

## 0. Score map (stack10, M: `model.json` exA + judge medians; my script)
Sensitivity per shape, in %/µs, derived from the judge medians of each load (1 µs on all 12 shapes = +0.686 %):

| | d1 | v1 | d16 | d32 | v16 | v32 |
|---|---|---|---|---|---|---|
| sliding | 0.172 | 0.115 | 0.081 | 0.063 | 0.045 | 0.033 |
| full | 0.060 | 0.040 | 0.028 | 0.022 | 0.016 | 0.012 |

Score-weighted excess over the floor, by role (v1 §0, unchanged, M): experts 14.8 %, attention 7.5 %, `_boundary2` 3.2 %, pooler+router 2.2 %, qkv 2.1 %, `_boundary1` 1.5 %, unpooler 1.5 %, o 1.2 %, route 0.8 %.

**Portable-base deltas vs stack10 (all C until timed on the H200; no rn / rnx timing exists yet):**

| change | shapes | µs per shape | basis |
|---|---|---|---|
| O1 off (N2) | T≤8 | +3.4..+4.2 | M: model.json span v2bw4 − stack10 (v2bw4 = the pre-O1 path): d1s +3.87, d1f +4.22, v1s +4.03, v1f +3.44. KB o1b paired 0.9938 (≈ 0.6 %) |
| R1 FP32 router (N1 fix) | T≤8 | +5..+7 (C) | 2 serial Triton launches without PDL, plus an 8.4 MB FP32 read after sk2f (rnx:15468-15470, 15587-15589). alygg77's separate FP32 GEMV cost d1 +5.5 and v1 +6.5 µs, board −2.27 % (FACTS §5 :93) |
| B2 BF16 rounding | b1 / b2 / route | ≈ 0 | one cvt per element (Sol B2: rnx:14066-14070, 14094-14115, 14338-14340) |
| B3 one WGS layout | MoE at T≤16 | unknown | WGS at bs16 is within ±6 % of MID (moe_w4a16.md:280: dev box 0.9767, judge −6 %). WGS's first MMA lands at 9.7 µs (moe_w4a16.md:354). RR is off with WGS, so `_route_split` (3.7-4.5 µs, decode_layer.md:336) returns |

Net: about −2.5 % vs stack10 (audit, C), plus the B3 tax (unknown; plausibly −1..−3 %, C). The ideas below are ranked on this base.

## 1. Every slow timing on the portable base (addendum §1)
CUT = remove work; REORDER = take it off the critical path; GLUE = fuse with a neighbour; KEEP = at its practical floor, or every portable route is closed. The µs are stack10 exA from model.json (M) unless marked.

| kernel / phase | T | µs | floor nom / ach | why it takes that long | verdict on the portable base |
|---|---|---|---|---|---|
| graph head | all | 2.5-3.5 | — | GPU front end; host lead ≥ 97 µs | KEEP (the judge subtracts ~4 µs on both sides) |
| inter-kernel idle | T128/256 | 0.22-0.72 per edge | 0 | PDL off above `PDL_MAX_T = 32` | KEEP: a cuBLAS launch gap; PDLX measured NOISE (decode_layer.md:325) |
| qkv sk2 | T≤32 | 9.8-11.3 | 7.86 / 9.65 | first kernel of the graph, so no PDL window | KEEP (QKSW / QKSK :331-332) |
| qkv v18 / nvjet | T128/256 | 13.8 / 18.2 | 7.86 / 9.77 | ~60 % of MMA peak at m256 | Lt pick (#6) |
| attention, sliding | d1s / v1s | 5.0 / 8.1 | 0.11 / 0.66 | latency chain: wait → q → KV DRAM trip → merge → gated norm | KEEP (PDLKV a real loss; SL2 ≤ 0.13 %) |
| attention, full | d1f / v1f | 11.0 / 14.7 | 4.27 | 2 dependent DRAM trips + 3 L2 trips | KEEP |
| attention, full | d16f / d32f | 89 / 170 | 63 / 126 | page-1 gather of 128 B rows over randperm pages | KEEP (the nominal floor understates a random gather) |
| attention, full | v16f / v32f | 103 / 195 | 63 / 126 | + merge 8.2-8.3 µs + ~10 µs slowest-CTA tail | REORDER: a tail scheduler, +0.6-1 % (C), heavy; serving runs FA3, so this is serving-track work |
| o sk2 | T≤8 (O1 off) | 3.8-3.9 (M, v2bw4) | 3.50 / 4.77 | at the achievable curve | KEEP; NF `o m8` (#7) |
| o v18 | T128/256 | 6.5 / 8.8 | 4.3 | K loop 87 % tensor-busy | KEEP |
| `_boundary1` | T≤8 (back with O1 off) | 4.3-4.9 (M, v2bw4) | ~0.02-0.2 | one CTA per token: wait, sum S partials, 2 dependent reductions, 48 KB of stores from one SM | KEEP: the norm needs the all-reduced row (N2); column split has no portable headroom (§4 proxy); B2: round the sum to BF16 |
| `_boundary1` | T16/32 | 4.4-4.8 | 0.16-0.22 | same chain | KEEP (O1 at T=16 = N2, dropped) |
| `_boundary1` | T128/256 | 5.4 / 9.5 | 2.6-3.7 / 5.2-7.3 (C) | 25-29 MB at T=256 at ~2.6 TB/s | CUT to bandwidth (#4), with B2 |
| pooler+router sk2f (RR) | T≤16 | 17.0-18.9 | 15.7 / 18.2 | at the curve; routing warps inside; at T≤8 the BF16 router result is computed and then discarded by R1 | GLUE: an FP32 router stage replaces the hi/lo tiles (#2) |
| R1 logits + route (new in rnx) | T≤8 | not timed (C: +5..+7) | 1.75 (8.4 MB) | 2 serial launches without PDL after sk2f; duplicates the router stream | CUT / GLUE (#2) |
| pooler / router (split) | T32 | 14.4 / 4.9 | 14.0 / 1.75 | the router runs as a separate sk2 | small |
| pooler+router nvjet | T128/256 | 24.4 / 30.9 | 15.7 / 18.5 | 60-62 % of 989 TF | Lt picks (#6); B2: round the pooler part in `_route` |
| `_route_split` | T32 (and T≤16 under B3) | 3.9 | 0.22 | latency-bound top-8 + norm | KEEP at T32; under B3 it comes back at T≤16 unless WGS gets an RR prologue (#3b) |
| `_route` | T128/256 | 5.0 / 6.3 | ~1 | one program per token, 8 serial argmax rounds | CUT (#4); B2 |
| experts TINY | d1s / d1f | 22.1 / 28.7 | 11.8 / 17.7 | ramp + 57 MB stream + barrier / combine | B3 replaces it with WGS (unmeasured) → #3 |
| experts TINY2 / MID | v1 / d16 | 56-70 / 58-78 | 41-53 / 41-59 | MID phase B consumer-bound | B3: WGS → #3 |
| experts WGS | d32 / v16 / v32 | 88-91 / 131-144 / 196-199 | 59 / 94-106 / 130 | stage loop issue-dominated (M1) + unit-end stalls | CUT: KPERM3 (#1), B4FIN (#5), fence diet (#8); W1 |
| unpooler sk2, sliced | T≤8 | 3.1-4.0 (stack10 / v2bw4) | 1.75 / 2.75 | small stream + fixed cost | KEEP (sliced = SGLang, baseline.py:338-340) |
| unpooler | T16-32 / 128-256 | 13.6 / 20.8-24.9 | 14.0 / 14-17.4 | at the curve / ~60 % MMA | Lt picks (#6) |
| `_boundary2` | T≤8 | 4.3-5.0 | 0.02 / 0.48 | last kernel; one CTA per token; 48 KB of stores | KEEP: the v1 column split is non-portable (§4); B2 rounding; real cut = all-gather+norm fusion in serving (W6) |
| `_boundary2` | T16/32 | 4.6-4.9 | 0.16-0.22 | same chain, unsliced | KEEP |
| `_boundary2` | T128/256 | 5.8 / 8.4 | 2.6-3.7 / 5.2-7.3 (C) | ~25-29 MB at T=256 | CUT (#4) |

## 2. Ranked ideas (portable base only)

| # | idea | mechanism | µs attacked (M) | gain (C) | physics | why the KB doesn't kill it | cheapest falsifier | effort / risk | legality |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **KPERM3 on the single WGS layout** | lossless K-permutation inside each 256-K stage: k = 16(4t+j) + 4·lg + i. A lane's step j in all 4 load groups then uses scale block 4t+j, so there is one 8 B scale load and 4 scale-pair builds per stage instead of 16. The w13 rows are reordered (`_kperm_rows`) so phase A writes the intermediate already in w2's permuted K order; x is permuted inside the existing xA gather. alygg77 `:5707-5712, :5878-5900, :6851-6896, :9907` | WGS exA: d32s 90.66, d32f 88.13, v16s 144.0, v16f 130.8, v32s 198.8, v32f 195.8. Under B3, also every T≤16 MoE | **+0.6 %**. alygg77 local: kernel −2.05 / −3.01 / −5.92 µs (d32 / v16 / v32), decode +0.68 % (FACTS §7 :115-116) → 0.17 + 0.18 + 0.27 %. Upper bound **+1.2 %** (issue model; their MoE board +1.25 %). B3 bonus at T≤16: unknown | M (§3a): 325 → 295 instructions per stage (−9.2 %), all of it scale handling; decode core untouched; 96 regs, 0 spills. M1 on c1b (same loop): the loop holds 77-82 % of the kernel's stall samples, ALU_ISSUE 62-63 % of those. Ceiling ≈ 0.092 × 0.62 × 0.80 ≈ 4.6 % of MoE exec; alygg77 measured about half of that | Not tried. M-MATH closed the ~0.5 overhead op/word, not the 2 scale ops/word (moe_w4a16.md:403). KernelLab estimated ≤ 0.5 µs net, assuming a separate x-permute pass (lut report :37-45). alygg77 folds the permutation into the gather it already has (no extra pass) and measured −2..−6 µs | local: compile-only (judge nvcc 13.0 preflight) + `stage_loops.py`; must show ≤ 300 instr/stage, PRMT 4, ≤ 96 regs, 0 spills. CPU proof of the permutation and of phase-B consistency (10 min). Then H200 A/B (§7) | 1 day. Risk: WGS schedule sensitivity (WGS32 lesson); a change to the producer gather → 2,000 queued-replay soak | lossless repack (TASK.md:102); Apache-2.0 attribution |
| 2 | **FP32 router fused into the pooler (sk2f) at T≤8** | at T≤8, the sk2f router tiles switch from BF16 hi/lo MMA to FP32 weight stages with FP32 FMA, interleaved with the pooler stages (alygg77 `_gle_frt` `:13655`, GLE_ILV=1 `:13240`, kernel patch `:13459-13478`, dispatch `:13675-13679`). RR's finisher takes the FP32 logits; R1 is deleted. Hand-off: b1 writes rstd[t] (4 B), and the stage forms x[k] = (s1[k]·rstd)·g[k] in FP32 before the multiply. That is bit-identical to b1's FP32 copy (`:10448-10466`) and saves 32 KB/token of single-SM stores | R1 (C: +5..+7 µs per T≤8 shape) + the discarded BF16 router work inside sk2f (17.0-18.9 µs kernel) | **+1.2-2.2 % vs rnx.** alygg77: separate GEMV d1 +5.5 / v1 +6.5 µs vs interleaved d1 −1.0 / v1 +1.9 µs (FACTS §5 :91, :93). The judge charged ~2× the local price at v1 (:94), which gives the low end | same weight bytes (FP32 8.4 MB = hi + lo 2 × 4.2 MB). At T=8, 2 FMA/byte ≈ 25 % of the FP32 pipe when spread over all CTAs, so it hides under the 75 MB stream. Removes 2 serial launches + 8.4 MB | D-RF-NP2RR (:336): sk2f tail edits are fragile (v1 rejected). alygg77 saw ~0.7 µs of unexplained edit overhead (:92) | **H200 nsys of rnx at d1s / d1f / v1s / v1f: R1's exec + the gaps it inserts (10 min). If < 2 µs per shape, stop (worth < 0.8 %).** Local: flip test (`serving_portability_2026-10-31/flip_test.py`) must give 0 flips vs the SGLang FP32 emulation | 2-3 days; medium-high | FP32 activation, weight and accumulation = SGLang at T≤8 (baseline.py:134, 316-328); no stored FP32 norm copy (Sol B1); normalize before the multiply (Sol S1) |
| 3 | **B3 small-T MoE: measure, then fix the WGS small-M path** | (a) time WGS at every T, with a prepare-time switch that forces `_moe_kind` → main (rnx:9292-9300). (b) give WGS an RR prologue (rstd from rr_xpart; today it is non-WGS only, rnx:9104, 15332-15346), so `_route_split` stays deleted at T≤16. (c) B4FIN-style column-parallel final pass at M≤32: the WGS tail is ≈ one token's 2-pass final, ~4.6 µs (moe_w4a16.md:354). (d) only if (a) shows a large tax: a skinny reader of the single (KPERM3) WGS layout | experts d1s 22.1, d1f 28.7, v1 56-70, d16 58-78 (TINY / TINY2 / MID today) | recovers the B3 tax; size unknown (WGS at bs16 within ±6 % of MID; d1 likely worse: first MMA at 9.7 µs vs "small builds stream from entry") | the WGS ramp issues weights only at the join, 4.3-8.8 µs after start | new: B3 is a 10-31 requirement | (a) is the falsifier: H200, 15 min, both arms with nsys | (a) 0.2 d, (b) 1 d, (c) 0.5 d, (d) 2-4 d | legal |
| 4 | **T128/256 glue rebuilt for bandwidth** (b1, b2, route) | alygg77's Gluon row boundary `_graft_row_boundary` (`:11786`) and one-warp (token, 2) route finish `_graft_route` (`:11837`), or multi-row-per-CTA Triton kernels with vector loads; with B2 rounding | v16s b1 5.38 / route 5.04 / b2 5.76; v32s 9.54 / 6.30 / 8.40 | v16 −3..−5, v32 −4..−7 µs → **+0.35-0.6 %** | b1 and b2 each move 25-29 MB at T=256 (5.2-7.3 µs at 4.0-4.8 TB/s); route is ~1.7 µs of traffic but 8 serial argmax rounds | D-RF-GLUELT (:342) only tried 2 or 4 tokens per Triton program | local: Triton head-to-head on the 5070 Ti at T=128/256 (30 min), then H200 nsys (15 min) | 0.5-1 day; low | avoid the tvm_ffi load_inline CUDA glue |
| 5 | **B4FIN** (WGS 16<M≤32; under B3 also M≤16) | column-parallel final pass with fixed-order ss partials (alygg77 `:3870-3871, :6323-6327, :6562-6564, :6716-6720`) | MoE d32s / d32f 90.7 / 88.1 vs d16s 78.3 (2× the tokens on the same experts) | −2..−4 µs at d32 → **+0.15-0.35 %** (weak: alygg77 publishes no isolated number) | the M=32 final pass is under-parallel | not in the KB | a separate arm in the KPERM3 A/B | +0.5 day | Apache |
| 6 | **cuBLASLt pinned plans at T128/256** | alygg77 `_GRAFT_LT_PICKS` + `_GRAFT_QKV256` (`:11974-12011`, credit "matvey") | v32s qkv 18.2, pr 30.9, un 24.9; v16s pr 24.4 | **+0.1-0.2 %** (FACTS §4 :82: v32s −1.97 / −2.16 µs, v32f −2.8 / −3.4 µs in-layer) | best tiles at 60 % MMA | D-LT256 (:96) rejected a new sweep; this is a measured pick list | H200 A/B, 15 min | 0.5 day; the picks are node-specific | Apache |
| 7 | **NF `o m8` route (v1 only)** | MIT `smallm2_o` route | v1 o 3.87 / 3.81 (M, v2bw4 = the O1-off path) | −0.38 µs → +0.06 % (FACTS :127) | — | alygg77 kept it (8 of 8 runs) | H200 | 0.3 day | MIT attribution |
| 8 | **MoE fence diet (WGS)** | release doneA once per 2 phase-A units where phase B lags (alygg77 neg #3: "fence count is the cost") | unit-end release ~0.9 µs each (FACTS §2) | −0.5..−1.5 µs per WGS shape → +0.1-0.3 % | fewer MEMBAR.GPU per CTA | NOFENCE removed a different fence (0 in decode) | stamp the unit ends, H200 20 min | 1 day; synccheck + KernelLab analyzer | legal |

**PORTABLE verdicts (ADDENDUM3), with evidence against SGLang's behaviour:**

| idea | PORTABLE | evidence |
|---|---|---|
| #1 KPERM3 | **yes** | One WGS copy, a pure permutation of the checkpoint bytes (contract in PORT_PLAN §2 item 2, :108-112). Serving runs every batch on the WGS build (PORT_PLAN item 5, :24-31). That build's stage loop is c1b's, which equals ours (§3a), so the change ports 1:1 and helps serving at every T. Numerics: the same dequantized values; only the FP32 summation order inside the MMAs changes |
| #2 FP32 router fused into the pooler | **yes** | SGLang's JIT boundary writes the unrounded FP32 router input (`serving/sglang/.../norm_residual.cuh:247-267`) and runs the router beside the pooler on a side stream (baseline.py:319-330). One kernel doing both is the same dataflow. Parity detail: SGLang's gain is bf16(1+w) (`fused_norm_residual.py:314-318`); reproduce it with PORT_PLAN item 4's trick (pass w' with 1 + w' = the BF16 effective weight exactly) |
| #3 WGS small-M path | **yes** | It is the serving configuration (PORT_PLAN :24-31); the small-T speed of `wgs` is an open serving question too (rehearsal HANDOFF.md:80-81) |
| #4 T128/256 glue | **yes** (with B2) | Row kernels after the collective, like SGLang's JIT boundary and routing kernels (baseline.py:12-17, 27-28). They must round GEMM outputs to BF16 before the norm (Sol B2 :29-37) |
| #5 B4FIN | **yes** | Kernel-internal; fixed-order partials keep it deterministic |
| #6 Lt pins | **unclear → yes** | SGLang's dense path is cuBLAS(Lt) (baseline.py:4, 144-145), so a pinned algorithm is a dispatch choice. The picks are node-specific. The pinned FP32-output pooler+router plan needs B2 rounding of the pooler part (Sol :29-31) |
| #7 NF o m8 | **yes** | A BF16-output GEMM, like SGLang's o projection (baseline.py:313); it also satisfies B2 by construction |
| #8 fence diet | **yes** | Kernel-internal sync |
| v1 #2 `_boundary2` column split | **no → dropped** | Its gain needs columns ≥ 1024 to be zero: the identity all-gather zero pad (baseline.py:24-26, 33, 339-340). In TP8 all 8192 columns are live (§4) |
| v1 #5 O1 at T=16 | **no → dropped** | Norm sums of the o output before the all-reduce (N2; audit :15; baseline.py:313) |
| W4 fused unpooler + b2 at T≤8 | **no → dropped** | It crosses the all-gather (baseline.py:338-340) |
| alygg77 design A (T=1) | **no** | o-epilogue P² partials before the all-reduce (N2); the pooler gets bf16(u) and bf16(v), not bf16(h) (the BF16 boundary moves); normalization after the router multiply (S1-type). `:13229-13238, :13690+` |
| keeping > 1 expert layout | **no** | 4 layouts = 202.5 GiB over 60 layers (Sol B3 :39-45). Serving keeps the WGS copy only; a PRMT-failing layer falls back to stock per layer (rehearsal README:83-90), and the Marlin bank is not kept as a second copy |

## 3. The three repos (addenda 1 + 2)

**3a. Stage-loop census (M, static SASS, CPU-only: `opus_scratch/stage_loops.py` → `stage_loops.out`).** Backward-branch loops with 16 HGMMA and < 400 instructions: one 256-K stage, 16 code words per lane.

| build | loop variants (count) | instr per stage | LOP3 | HMUL2 | IMAD | SHF | PRMT | LDS | vec ops / word | instr / word |
|---|---|---|---|---|---|---|---|---|---|---|
| stack10 = rnx WGS main (`MOE_CUDA_SRC` byte-identical, M), judge nvcc 13.0 | 8 / 7 / 1 per instantiation | 328 / 325 / 331 | 80 | 64 | 58 / 53 / 53 | 33 | **16** | **8** | 15.69 / 15.38 | 20.31-20.69 |
| c1b WGS (moe_w4a16 board; KernelLab dump, nvcc 13.4) | 8 / 7 / 1 | 327 / 324 / 330 | 80 | 64 | 58 / 53 / 53 | 33 | 16 | 8 | 15.69 / 15.38 | 20.25-20.62 |
| alygg77 WGS with KPERM3, judge nvcc 13.0 | 7 / 6 / 1-2 | 298 / 295 / 299 | 80 | 64 | 45 / 40 / 41 | 33-34 | **4** | **5** | 14.19 / 13.88 | 18.44-18.69 |

Reading: −30 instructions per stage (−9.2 %), all of it scale handling (PRMT −12, IMAD −13, LDS −3). The decode core (LOP3 80, HMUL2 64, SHF 33) is untouched. This agrees with FACTS §7 :114 (20.12 → 18.44 instr/word) and KernelLab's microbench (cur 18.8 → curK 17.3, lut report :11-12).
v1's whole-function counts (PRMT 542 vs 158) include non-loop code; use the loop numbers. Under B3, KPERM3 decides the single serving layout, so it should be settled before any skinny reader of the WGS layout (#3d) is written.

**3b. alygg77 vs stack10.** Judge speedup ratios per load, from different runs and clusters (their RESULTS vs our b51f1ab5): d1 1.030, d16 1.030, d32 1.039, v1 1.002, v16 1.031, v32 1.040. Their README:41-44 treats < 2 % as noise.
Attribution: d32 / v16 / v32 ≈ KPERM3, + B4FIN at d32, + Lt picks at v16 / v32 (C, strong). d1 / d16 cannot be attributed from single runs. At T=1 they run design A (non-portable).

Their credited changes (README:53-75) and code items, checked against N1 / N2 / N3:

| item | file:line | rnx status | PORTABLE / N-check |
|---|---|---|---|
| KPERM3 | :5707-5712, :5878-5900, :6851-6896, :9907 | missing → #1 | yes; N1 / N2 n/a; N3-safe: their builds are cached per state (`_moe(M, state)` :13097-13115) |
| exact FP32 router fused into the pooler + b1 FP32 copy | :10448-10466, :13240, :13675-13679 | R1 as separate kernels (rnx:15395-15471, :15587) → #2 | yes; N1-compliant |
| design A at T=1 (no b1; deferred normalization) | :13229-13238, :13690+ | — | **no** (N2 + BF16 boundary + S1-type) |
| B4FIN | :3870, :6323, :6562, :6716-6720, :13108 | missing → #5 | yes |
| cuBLASLt picks T128/256 | :11974-12011 | missing → #6 | yes / unclear (node-specific; B2) |
| deepcopy-safe Lt holders, per-thread CUDA context bind | README:57-58, FACTS §3 | n/a | yes (robustness only) |
| 8-CTA cluster boundary (DSMEM squares) | :11431-11460 | lost for us (D-RF-GLUE :334) | yes |
| Gluon row boundary, one-warp route finish | :11786-11835, :11837 | missing at T≥128 → #4 | yes (with B2) |
| per-T compose tuner | :12100-12200 | we freeze picks | yes, as frozen tables (like SGLang's tuned configs) |
| sliced b2 `b2s` | :11748 | `_boundary2` with NU | yes; any gain from NU = 1024 is harness-only |
| 4+ expert copies (packed / fat / unit + WGS) | :9895-9910 | the same in rnx | **no** (B3): take only the WGS copy |
| bf16_proj: WGMMA o kernels, NF small-M routes | README:64-70 | o via sk2; NF routes mostly unused | yes |

**3c. vjeux f35a41e vs our 3fa2f6b (M, diffs of the local clones).**
- Decode: top-level constants unchanged (`PIN_PICK`, `PDL_MAX_T = 32`, `DEFAULT_MOE`, `TUNE_MARGIN`; v1 diff).
- moe: constants renamed or regrouped only. MMAX = 384 became CHUNK_TOKENS = 384; the EMAX / JMAX formulas, the MAIN / MID define strings and MID_MAX_M = 16 are the same.
- bf16_proj: renames (COMPRESS → COMPRESSED_LAYERS, …) plus added self-test and autotune seeds.
- CUDA text after stripping comments and whitespace: decode 357,081 → 293,622 characters, bf16 99,549 → 87,349. That is consistent with the commit's "dead branches gone".
- Functional identity of the live code is CLAIMED by the commit ("oracle + GPU gated"), not proven by us. The cheap proof is a SASS-identity compile per used define set (~10 min CPU).
- **Verdict: no functional change found; nothing to port.**

**3d. NathenFernandes v18 (MIT, 86aff75).**
- Routes (submission.py:7-9): small-m GEMVs (12-bit lossless or BF16 register-direct), a swap-AB GEMV, the 12-bit pooler at m=1, and a TMA + wgmma router for 64 < m ≤ 256. Its unpooler at m ≤ 8 computes only 1024 rows (:273, :629, :1243), which matches SGLang's sliced unpooler.
- In rnx: the v18 qkv / o / unpooler at 65 ≤ T ≤ 256 (D-VJ-V18AB :280, a real win).
- Not in rnx: the small-m routes. At T≤16 our pooler is fused with routing (sk2f), and NF's pooler routes would break that fusion. Only `o m8` is worth an arm (#7). All of these are single GEMMs with BF16 outputs, so all are PORTABLE: yes.

**3e. "Kernel gluing" across the three repos**

| technique | repo, file:line | rnx | PORTABLE | µs it attacks |
|---|---|---|---|---|
| PDL chain: early trigger + pre-wait loads | vjeux 3fa2f6b `muse_decode_layer.py:56` (`PDL_MAX_T`), :1055, :8337, :10211, glue :12269-:13032 | have (T≤32) | yes | — (T>32: PDLX NOISE) |
| split-K reduce + post-norm + residual + pre-norm in one glue kernel | vjeux :12761 (`_boundary1`), :13022 (`_boundary2`) | have | yes, with the collective placed between the BF16-rounded sum and the norm (B2) | b1 / b2 |
| routing + pre-expert norm + MoE-permuted store | vjeux :12781 (`_route`) | have (T≥128) | yes (B2) | route |
| pooler + router in one launch | vjeux :11723 (`bfp_fused_pooler_router`) | have (sk2f) | yes | — |
| routing tables + post-expert norm + top-8 combine inside the MoE | vjeux `muse_moe_w4a16` (= our `MOE_CUDA_SRC`) | have | yes (the serving port does this, PORT_PLAN :67-69) | — |
| routing + norm in the pooler epilogue (RR) | ours: rnx:11394-11455 (rounds pooled to BF16 before Σp², B2-clean); MoE prologue :8765-8780 | have at T≤16, non-WGS builds | yes (audit :27); off with WGS under B3 (#3b) | `_route_split` 3.7-4.5 |
| b1 writes the FP32 router input | alygg77 :10448-10466 | missing | yes (= SGLang's JIT boundary) | R1 (#2) |
| interleaved FP32 router stage in the pooler | alygg77 :13240, :13459-13478 | missing | yes | R1 (#2) |
| o epilogue norm partials + deferred normalization (design A) | alygg77 :13229-13238 | — | **no** | — |
| 8-CTA cluster boundary (DSMEM) | alygg77 :11431-11460 | lost | yes | — |
| Gluon one-pass row boundary | alygg77 :11786 | missing at T≥128 | yes (B2) | b1 / b2 at T≥128 (#4) |
| one-warp (token, 2) route finish | alygg77 :11837 | missing at T≥128 | yes (B2) | route (#4) |
| x gather fused with the K permutation | alygg77 :5707-5712 | missing | yes | WGS (#1) |
| router hi + lo as one GEMM (concatenated along K) | vjeux bf16_proj :19, :112; NF router path | have (sk2f rows) | yes, at T>8 only (baseline.py:324-326) | — |
| cross-op gluing in NF | none: a single-GEMM problem | — | — | — |

## 4. Local experiment: `_boundary2` column split (v1 idea 2). NON-PORTABLE diagnostic evidence; not rerun
`opus_scratch/b2cs_bench.py` (d614ffff) → `b2cs_bench.out` (b93752ce). RTX 5070 Ti, Triton, a CUDA graph of 64 back-to-back launches, median of 15 replays, µs per launch (M, lines 18-23). PDL is off locally.
The base body is copied from cand_stack10.py:14315. The `rm: ... lock` lines 1-16 are gpurun's stale-lock cleanup and are harmless.

| T, S | base (1 CTA / token) | C=8, 4 warps, Q given | C=8, 8 warps, Q given | C=8, 4 warps, Q recomputed | C=4, 8 warps (**invalid**) | C=16, 4 warps (**invalid**) |
|---|---|---|---|---|---|---|
| 1, 1 | 2.83 | 1.68 | 1.39 | 2.55 | 1.90 | 1.55 |
| 1, 2 | 2.92 | 1.75 | 1.41 | 2.61 | 1.92 | 1.55 |
| 1, 4 | 2.96 | 1.87 | 1.48 | 2.83 | 2.03 | 1.77 |
| 8, 1 | 3.25 | 2.01 | 1.66 | 3.35 | 2.00 | 1.89 |
| 8, 2 | 3.28 | 2.13 | 1.79 | 3.18 | 2.06 | 2.25 |
| 8, 4 | 3.41 | 2.25 | 2.14 | 3.39 | 2.19 | 2.49 |

- **Why non-portable.** Every split arm forms the norms over the NU = 1024 rank-local unpooler columns and treats columns ≥ 1024 as f = 0. The "Q given" arms also take Q[t] = Σ(a2·s1)² over those columns from upstream.
  That holds only under the harness's identity all-gather, which zero-pads (baseline.py:24-26, 33, 339-340). In TP8 serving the all-gather makes all 8192 columns live.
- **Invalid arms.** The bench is exact only when BC = 8192/C equals NU (C = 8).
  - At C = 4, columns 1024-2047 are never written: rel err 0.25-0.36, inf / nan.
  - At C = 16, two programs write columns 512-1023: a race; h err 0.12 at T=8, S=4.
- **What the diagnostic does show.** The base is a single-CTA latency / store-drain chain: spreading the stores over 8 CTAs removed 1.2-1.4 µs locally.
  The closest-to-portable arm (Q recomputed: each program re-reads full 8192-wide s1 and A2 rows) gives almost all of that back: −0.28..+0.10 µs vs base.
  A portable variant must also re-read full f and GPOST rows, so it costs strictly more. **There is no portable headroom in this proxy: idea dropped.** The real portable cut at T≤8 is fusing the all-gather with the norm in serving (W6).

## 5. Wild ideas (worth a falsifier, low probability)

| # | idea | why it might be big | falsifier | PORTABLE |
|---|---|---|---|---|
| W1 | **Expert-per-cluster WGS**: 8-CTA clusters each own one expert's w13 → SwiGLU → w2 chain; the phase-A → B handoff uses cluster barriers / DSMEM instead of gpu-scope releases | it targets the whole WGS loss budget (ramp, waves, shadows, end: 7-11 µs at d32 / v32); under B3 also every T | a loads-only proxy with cluster barriers at d32 / v32: landed rate vs 4.4 TB/s, one H200 job | yes (kernel-internal; the serving port runs the same kernel) |
| W2 | **WGS ramp: issue the first weight stages before the join** | today weights issue only at the join, 4.3-8.8 µs after start, first MMA at 9.7 µs (moe_w4a16.md:354). Under B3 this ramp is paid at every T, including d1 (0.232 %/µs) | stamp "entry → first TMA" in WGS at T=1 / 8 / 16 under B3 | yes |
| W3 | **PDL fork at T128/256**: router → `_route` on its own branch; the pooler does not wait for it; the MoE waits on both | `_route` (5.0-6.3 µs) leaves the critical path: +0.4-0.6 % (C) | needs a separate pooler kernel; co-residency slowdowns are measured (FACTS §4 :77) | yes: it mirrors SGLang's side-stream router (baseline.py:319-330) |
| W5 | **TF32 router at T≤8** | real SGLang serving runs this F.linear as cutlass s1688 TF32 (serving KB :162) | — | portable by definition, but the harness baseline is FP32 F.linear (baseline.py:328). **RULE-BREAK (conservative reading): lower precision than the harness's FP32 router** (TASK.md:102-103), so not used; listed only |
| W6 | **b2 fused into the all-gather** (SGLang PR "Fuse all-reduce + Norm", lut report :58) | the only real `_boundary2` cut at T≤8 | not measurable in the harness, where the collective is the identity | yes; serving track only |

## 6. What I would stop doing
- Anything whose gain needs identity collectives: dead-column tails, norm sums before an all-reduce, "partial equals full" shortcuts. Examples: v1 #2, v1 #5, alygg77 design A.
- More than one expert layout per layer in any candidate (B3), including a retained Marlin bank.
- PDL / gap work at T128/256 (PDLX NOISE, decode_layer.md:325; vjeux measured −1 % at T=256).
- Glue folds that need a grid barrier, a last CTA or a polled counter: F1, F2, B1PX, GFF / GFF2, B2FOLD, NP2G (decode_layer.md:323-345, :383, :395). The physics: per-SM L2 writes of 40-50 GB/s, ~0.9 µs per publish + acquire.
- L2 prefetch in any form, qkv stream-K, expert byte compression, cuBLAS sweeps beyond the measured picks (D-LT256 :96).
- Reading single cross-node judge deltas under 2 % (alygg77 README:41-44).
- KPERM in the TINY / MID builds: the skinny path already shares one scale word per 64-K chunk (cand_stack10.py:6365-6377). Only revisit if B3 forces them onto the WGS layout (#3d).

## 7. The single bet, and the best next experiment after B2 + B3
**Port KPERM3 into the single WGS layout.**
- It is the only lever here that another team measured on the judge, on the same vjeux base, in the component with the most excess (experts: 14.8 % of score-weighted excess).
- Its mechanism is MEASURED in our own binary: −30 of 325 instructions per stage, all of them scale handling, with the same 96 registers and no spills. M1 measured that loop as issue-dominated.
- B3 raises its value. With one layout, WGS carries the MoE at every T in the decode file and at every batch in serving. KPERM3 also fixes what that single layout is, so it must be decided before any skinny reader of the WGS layout is written.
- Expected **+0.6 % (C)**, up to +1.2 % (C), plus an unknown B3 bonus at T≤16. 1 day of work, 1 H200 A/B.

**Causal arm.**
- A = the B2 + B3 base. B = A + a prepare-time switch `KPERM3` (repack + permuted x gather + an 8 B scale load per stage). Both switch states are gated (D1).
- Run per `RUN_TEMPLATE`: sealed pre-registration, an A/A arm, balanced order, warm-up after restart, a hard per-side path gate (WGS build + KPERM3 flag reported by the run path), P4 clock log, a fresh results dir, unprofiled CUDA-graph timing, and a separate per-kernel nsys pass on both arms.
- Primary readout: MoE exec and in-layer span at d32s / v16s / v32s. Secondary: the 6 T≤16 shapes under B3.
- REAL WIN = the CI low beats the MoE noise band (2 %) on the WGS shapes, with no REAL LOSS elsewhere.
- Gates before any check: static census ≤ 300 instructions per stage; ref check; 2,000 queued graph replays per scored shape vs synced runs (the producer's x gather is published by `red.release`).

**Cheapest falsifier.** A local compile-only build (judge nvcc 13.0, `OKC_NOLOCK=1 dev/gpurun ... preflight --jobs 1`) followed by `opus_scratch/stage_loops.py`, plus a CPU proof of the permutation, ~20 min. If the loop doesn't shrink to ~295, stop.

**Evidence boundary.** The SASS census and the CPU permutation checks are local and MEASURED. Every µs is H200-only. alygg77's −2.05 / −3.01 / −5.92 µs are CLAIMED: their file, their runs, their noise.

**Ordering after B2 + B3 (asked by the coordinator; this is my reasoning, not theirs):**
1. Build and time the B2 + B3 base first. It sets the denominators, and the B3 small-T tax (#3a) could be larger than either bet.
2. Run KPERM3 on that base (above).
3. In parallel, measure R1 (10 min of nsys). The FP32-router fusion (#2) is the larger CLAIMED lever (+1.2-2.2 %), but its value is exactly R1's in-layer cost, which no one has timed. It is also 2-3 days of sk2f surgery with a known fragility record, so it ranks second as a *next experiment* even though it may rank first in µs.

## 8. Tool requests and H200 proposals (Yannic's GO needed; each per RUN_TEMPLATE)
The v1 `opus_scratch/REQUESTS.md` (left unedited) is superseded here. Its item 1 (a GPU slot) is done: the run completed at 10:08 CET.
- (a) Time the B2 + B3 base vs rnx: 12 shapes + nsys on both arms (~25 min).
- (b) KPERM3 A/B on that base, + B4FIN arm (~20 min) + 2,000-replay soak.
- (c) R1 cost: nsys of rnx at d1s / d1f / v1s / v1f, with a diagnostic "R1 skipped" arm that is not a candidate (~10 min).
- (d) T128/256 glue head-to-head, isolated and in-layer (~15 min).
- (e) Read-only: pull the judge profile of board run 5107ee258b6a4f05.

No timing of rn / rnx exists yet. The 10-31 judge-like run in `h200/results/recovery_0762_0765_*` holds correctness lines only (PASS).
