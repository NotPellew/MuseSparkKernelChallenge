# sonnet: ideas from the decode visuals + the three public repos (2026-10-31 ~10:30 CET)

Basis: BRIEF.md (84df35d1), BRIEF_ADDENDUM.md (efc59848), BRIEF_ADDENDUM2.md (1cf14d25). Did not open other agents' files.
Tags: **MEASURED** (file / row / my local run), **CLAIMED** (basis stated), **READ** (from source, not run).
Cross-checked: my score weights below reproduce the brief's "1 us on all 12 shapes = +0.686 %" exactly.

## 0. Short answer
- stack10 spends ~17 us above the achievable floor per sliding T=1 step. Where (MEASURED `model.json`, d1s, exec minus `floor.ach`): experts 8.3, attention 4.3, glue 3.9, unpooler 1.2, o 0.5, qkv 0.2, pooler+router -1.2 (below its stream arm).
- The dense projections are **at their structure floor** (Nathen's standalone v18 times equal our in-chain increments to 0.1-0.5 us, section 4c). The remaining slack is MoE, attention, glue.
- Three **proven-elsewhere** wins are missing from stack10 and are Apache-2.0: (1) KPERM3, (2) alygg77's 8-CTA cluster boundaries / one-warp route finish, (3) pinned cuBLASLt plans at T=128/256. vjeux f35a41e adds **nothing** functional over our base.
- The one physics rule that explains most glue time: **a kernel that moves ~100 KB through ONE SM is bound by per-SM bandwidth** (alygg77 FACTS s1: ~40-50 GB/s L2 write, 111-207 GB/s HBM read per SM), not by latency floors. `_boundary2` at T=1 is one CTA.

## 1. Score weights (MEASURED, recomputed from stack10 judge medians in `model.json`, job b51f1ab5)
| shape | d1s | d1f | d16s | d16f | d32s | d32f | v1s | v1f | v16s | v16f | v32s | v32f |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| % per us | .172 | .060 | .081 | .028 | .063 | .022 | .114 | .040 | .045 | .016 | .033 | .012 |

T<=16 shapes (six): 0.495 %/us. T<=32 (eight): 0.580 %/us. All twelve: 0.686 %/us.
Gap to alygg77 at their absolute times and our SGLang times: 2.144 vs 2.195 (+2.4 %). Per load (ours/theirs time): d1 1.018, d16 1.025, d32 1.039, v1 0.965, v16 1.029, v32 1.072 (MEASURED from `RESULTS.md` vs `model.json`). Caveat from their FACTS s3: one unchanged file moves up to 6 % per shape between judge runs (d32s 149.8 vs 159.5 us), so only d32 / v16 / v32 (MoE, KPERM3) are above noise.

## 2. Ranked ideas

| # | idea | attacks (visuals) | CLAIMED gain | effort / risk | falsifier |
|---|---|---|---|---|---|
| 1 | Port **KPERM3** (+ B4FIN at 16<M<=32) into the WGS MoE builds | `experts` 90.7 d32s, 144.0 v16s, 198.8 v32s (+ full twins 88.6 / 130.8 / 195.8) | **+1.0 .. +1.8 %** | 1.5-2 d / medium | F2 (local SASS gate, then 1 H200 A/B) |
| 2 | **Cluster-DSMEM boundary2 / boundary1 + one-warp route finish** (alygg77 glue, Apache) | `_boundary2` 4.99-5.22 us at T<=32, 5.8 at T128, 8.4 at T256; `_boundary1` 4.5-5.4; `_route_split` 4.58 | **+0.5 .. +1.5 %** (central +0.9) | 2-3 d / medium | F1 (local done: ratio 5x; 25 min H200) |
| 3 | Pinned **cuBLASLt plans** at T=128/256 (pooler-router, unpooler, o, qkv m256) | nvjet rows: `pooler+router` 24.4 / 30.9, `unpooler` 20.8 / 24.9, `o` 6.5 / 8.8 | **+0.15 .. +0.25 %** | 0.5 d / low | 1 H200 CUPTI sweep, 15 min |
| 4 | **qkv->attention early trigger + pre-wait page-table / KV gather** (sliding only) | `attention` 5.76 d1s (wait_before 0.77), 8.4 v1s, 8.85 d16s, 10.5 d32s | **+0.2 .. +0.5 %** | 1 d / medium (alygg77 measured <=0.74 us/pair) | F4 (1 trigger toggle, 20 min H200) |
| 5 | **Pad-randomised A/B harness** (alygg77 `timing_kit`, Apache) as the adoption gate | not a us; protects every other row | avoids +/-0.7-2.5 us false results | 0.5 d / none | F3 |
| 6 | **Selective PDL at T=128/256** (edges whose consumer is glue, not a GEMM) | idle gaps 3.2-3.6 us per verify shape (0.22-0.72 us per kernel) | **+0.1 .. +0.3 %** | 0.5 d / low | per-edge toggle in `_tune`, 20 min H200 |
| 7 | **Layout hygiene in prepare()**: one 2 MB-aligned arena, scratch carved from existing buffers | none directly; alygg77 NEG #11: +3 MB scratch = +0.5-1.3 us at d1/v1 on SASS-identical code | +0.2 .. +0.6 % or 0 | 1 d / low | F3 (same pad A/A), then arena variant |

Not ranked: fused FP32 router at T<=8 (compliance, section 5), v18 small-m routes (<=+0.1 %, section 4c), NOFENCE in the MoE unit release (alygg77: +0.234 % on the MoE board, below A/A noise).

### Idea 1: KPERM3 (+ B4FIN)
- **Mechanism:** lossless prepare()-time permutation of NVFP4 codes along K inside each 256-K stage so one scale pair serves four k16 steps; the scale decode (PRMT) happens once per 4 steps and the loop stops spilling (alygg77 `muse_decode_layer.py:6851-6896` repack, `:5707` x-gather permutation, `:5878` scale use, `:9907` `_wgs_copy`). B4FIN = own WGS build at 16<M<=32 with a column-parallel final pass (`:3870`, `:6323`, `:6562`).
- **us attacked:** the dequant-instruction share of `experts` at M>16. stack10 has **no** KPERM (`grep -i kperm cand_stack10.py` = 0 hits).
- **Math:** their numbers (READ, `FACTS s7`): decode loop 20.12 -> 18.44 instr/word (-8.4 %); judge d32s +3.1 %, v16s +5.2 %, other changed loads +0.5-1.2 %. KernelLab's compile-only SASS count of both WGS builds (MEASURED, `dev/research/alygg77_vs_stack10_2026-10-31.md`): PRMT 542 -> 158, total 23640 -> 22304 (-5.7 %), same 96 regs, no spill. Our deficit on the same loads: d32 3.9 %, v16 3.1 %, v32 4.0 % (speedup ratio). Score = mean of the three load gains over six loads: (2.0 + 3.0 + 2.5) / 6 = **+1.25 %** (central), range 1.0-1.8.
- **Physics:** MoE at T>=32 is co-bound (alygg77 FACTS s6: issue util 51.9 %, consumer 1.12 us per 36 KB unit; ours `experts` dur / ach floor = 1.39 / 1.25 / 1.41 at d32s / v16s / v32s). Cutting instructions per weight word moves the consumer, not the HBM stream.
- **Why the KB does not kill it:** `moe_w4a16.md` Do-not-retry has "NVFP4 dequant below 9 int ops/word: 0 layouts in the searched family" and "U2 unroll everywhere lost" - KPERM3 is a *scale-decode* change, not an int-op-per-word change; and alygg77 measured it on the same vjeux base. Their own caution: "a public gain must be re-timed on our base" (WGS32 lost 2.2-3.0 us here).
- **Legality:** lossless permutation, Apache-2.0 attribution (alygg77 NOTICE). Rules OK.

### Idea 2: cluster boundaries (the "kernel gluing" that matters)
- **Mechanism:** alygg77 `glue_cluster_boundary` (`:11452`, `cluster_squares` `:11431`): grid = rows x 8 CTAs, 128 threads, `cudaLaunchAttributeClusterDimension=8` + PDL; the two row reductions go through DSMEM (`cluster.sync()` before `griddepcontrol.wait`, so remote smem exists pre-wait). Used for b1 and b2 at `_GRAFT_GLUE_T=(1,8,16,32,128,256)` (`:11325`), plus `_sl_cluster_finish` (`:12639`, config `:12663`) and the one-warp (token,2) route finish (`:11837`, `:12800`).
- **Our kernel:** `_boundary2` (`cand_stack10.py:14315`) = Triton, **one program = 8192 columns x `num_warps=16`**, loop over S partial slices, two `tl.sum`. Trace: grid 1x512 at T=1, 5.15 us (floor 0.021, latency floor irrelevant).
- **Physics:** one SM must read ~130 KB (gp, gn, a2, b2, s1, partials) and write 48 KB (s2 fp32 32 KB + h bf16 16 KB). At 45 GB/s L2 write that alone is 1.07 us; with 100-160 GB/s read, 0.8-1.3 us; plus two block reductions and the L2 round trips = the observed ~4.4 us post-wait. Eight SMs cut the byte time 8x; the cluster barrier costs ~0.3-0.5 us each.
- **MEASURED locally (RTX 5070 Ti, sm_120, ratio only, `sonnet_scratch/bnd.cu`):** identical math, graph = [L2 flush, producer, boundary], marginal over producer-only: T=1: single 512 thr **+18.7 us**, single 1024 thr +10.5, single 256 thr +29.2, cluster4 +8.4, **cluster8 +3.7 us**; T=8: +24.1 / +15.3 / +36.0 / +7.4 / **+5.5**. Absolute us are not H200 (cold GDDR7 latency, no overlap), the 5x ratio and the monotone dependence on threads per row are the evidence.
- **Math:** if H200 boundary2 post-wait goes 4.4-5.2 -> ~2.5 us at T<=32 (eight shapes, 0.580 %/us): -2.0 us = **+1.2 %**; I discount for the O1/sliced variants and the PDL pre-wait overlap to **+0.5-1.5 %**. b1 at T=16/32 (5.1 us, 0.194 %/us) and `_route_split` d32 (4.58) add ~0.3 %. At T=128/256 the boundary is bandwidth-shaped (8.4 us for 8 MB traffic, floor 1.75), cluster helps less.
- **Why the KB does not kill it:** `b2fold` "lever 1 NO-GO" was *folding into the unpooler* (last-CTA tail 3.7-14.5 us). This is the opposite: keep the kernel, spread it over 8 SMs. alygg77 NEG #3 (skipping a glue launch saves only 1.2-2.0 us) is about glue **followed by a GEMV** that pre-streams weights; boundary2 is the **last** kernel, nothing hides it (our `D-RF-ABL` removal ideal for bnd2 is +3.35 %).
- **Risk:** reduction order changes (rel 1e-7, checks are 3-15 %); cluster launches under capture + PDL; TMA/cluster residency with 8-CTA clusters (alygg77 FACTS: 15 clusters of 8 fit when CTAs use ~200 KB smem; boundary uses ~1 KB).

### Idea 3: cuBLASLt plans at T=128/256
- alygg77 `_GRAFT_LT_PICKS` (`:11974`), `_GRAFT_QKV256` (`:11986`), `_graft_lt_plan` (`:11992`). In-layer CUPTI savings (READ, FACTS s4): pooler-router m256 1.32, unpooler m256 0.78, o m256 0.40, pooler-router m128 0.96, unpooler m128 0.19 us, bitwise equal; judge v32s -1.97 / -2.16, v32f -2.8 / -3.4 us.
- Math: v32 pair 0.045 %/us x ~2.5 = 0.11 %; v16 pair 0.061 x ~1.1 = 0.07 %. **+0.15-0.25 %.** Ours: `pooler+router` 30.9 us vs ach 18.5 (flops bound, 60-62 % of 989 TFLOP/s per their s4).

### Idea 4: sliding attention window opened earlier
- `attention` d1s dur 5.76, **wait_before 0.77 us** (model.json): the attention CTAs become resident only 0.77 us before qkv ends, but the page-table -> K/V dependent DRAM chain is 2.0-2.3 us (KB `attention_decode.md` R12 budget). Nothing in sliding KV depends on q: the 2047 old tokens can be gathered pre-wait if qkv calls `griddepcontrol.launch_dependents` at entry (safe: `griddepcontrol.wait` still waits for qkv completion and memory flush). 32 attention CTAs fit beside 96 qkv CTAs (36 idle SMs).
- Math: cut ~1.2-1.5 us at d1s, ~1 us elsewhere: sliding six 0.508 %/us -> **+0.2-0.5 %** (CLAIMED). **Counter-evidence kept:** alygg77 NEG #3 "early PDL triggers gained at most 0.736 us in real-kernel pairs", and "more pre-wait stages slow attention 1.7 us" (HBM contention hurts dependent loads); W3 in our KB (attention-only cuts vanish in layer). So this is a cheap toggle, not a build: F4.

### Ideas 5-7 (short)
- **5 pad A/B:** alygg77 FACTS s3: judge `prepare_pad` 0.85-30.5 MB; a random 0-32 MiB pad before each arm's prepare() moved paired results 1.5-2.5 us at v32 and 0.6-0.9 us at d1/v1/d32; "single-layout result < 1.5 us at v32 (0.7 us at d1, v1, d32) is not a result". Our `ab_block.py` captures A then B with fixed order and no pad (GROKBOT 28f measured +0.4-0.9 % B-is-second bias on b1 shapes). Adopt `timing_kit/paired.py` ideas (8 captures, random offsets, A/A control). Several of our "REAL WIN" calls were 0.5-1.2 us.
- **6 selective PDL:** `PDL_MAX_T=32` in all three bases (vjeux comment: "~1 % loss at T=256"). Measured idle gaps in our trace sum to 3.2-3.6 us at v16/v32 (`idle_total`). The 1 % loss is for the *set* of edges; per-edge toggles were never swept (D-R14L only toggled K1). Ceiling 0.2-0.35 %.
- **7 arena:** alygg77 NEG #11: +3 MB scratch in prepare() cost d1/v1 0.5-1.3 us, v32s 1.12 us with identical SASS; "reusing unused rows removed the loss". We add the v18 module, np2 builds, localwarm and many scratch buffers. Unknown sign for us; measure before building.

## 3. Every slow timing: cut / reorder / glue verdicts (sliding shapes; MEASURED `model.json` exec = rule-A increments; ach = `floor.ach`)
| role | T regime | exec us | ach us | why slow (basis) | verdict |
|---|---|---|---|---|---|
| graph head (launch -> first kernel) | all | 3.3 (T<=16), 1.8 (T32), 3.6 (T>=128) | - | graph front end; judge subtracts ~4.3 us (`judge.overhead_us` 4.29) | **none** (not ours) |
| qkv | T1-8 | 9.8-9.9 | 9.65 | stream arm 3.9 TB/s on 37.7 MB; 96->132 CTAs gave 0 (D-RF-QKSK, alygg77 NEG #8) | **at floor** |
| qkv | T16-32 | 10.3-11.3 | 9.65 | + tile/MT cost | at floor (+0.6-1.7) |
| qkv | T128-256 | 13.8-18.2 | 9.6-9.8 (flops) | nvjet / v18, 1.4-1.9x flops floor; m256 transfer-bound (66 B/clk/SM, FACTS s8) | cut <=1 us via Lt pins (idea 3) |
| attention sliding | T1 | 5.0 (dur 5.76) | 0.66 | dependent chain pt -> KV 2.0-2.3 + tiles 1.05 + merge 2.65 (KB R12 budget); I-cache refuted (cold-codewarm 0.13-0.32 us) | **reorder** (idea 4) |
| attention sliding | T8-32 | 8.1-10.1 | 2.6-4.5 | same chain + verify / push merge; 94 KB CTAs slow 50-80 % beside any co-resident GEMM (alygg77 s4) | reorder only; no overlap with GEMMs |
| attention sliding | T128-256 | 11.6-15.0 | 2.6-4.5 | verify kernel, 124 KB SASS | at structure (KB A-SP closed) |
| attention full | T1-8 | 11-14.7 | 5.7 | 2 dependent DRAM trips + 3 L2 trips after merge (alygg77 s4) | at structure |
| attention full | T16-256 | 89 / 170 / 103 / 195 | 70 / 137 / 70 / 137 | paged KV stream 4.05 TB/s vs 4.35 ach; page sorting lost 162-276 us (alygg77 NEG att #6) | **cut <=7 %** only via stream rate; unproven (0.2 %/ all four) |
| o | T1-8 | 5.2-5.3 | 4.77 | launch fixed + O1 epilogue; L2-resident o only -0.24 us (KB PP) | at floor |
| o | T16-32 / T128-256 | 4.0-4.7 / 6.5-8.8 | 4.8 / 4.8 | below ach / flops-bound | idea 3 (0.4 us) |
| boundary1 | T<=8 | **deleted** (O1) | - | o epilogue writes rows + sums | already glued |
| boundary1 | T16-32 | 4.5-5.4 | 0.2 | 1 CTA / token, fixed chain | **glue: cluster** (idea 2) |
| boundary1 | T128-256 | 5.4-9.5 | 0.9-1.7 | 128-256 CTAs, 8 MB traffic | cut <=2 us (cluster/ vectorised) |
| pooler+router fused | T1-16 | 17.0-18.1 | 18.2 | 3.9-4.2 TB/s stream on 75.5 MB (0.93x ach); routing warps tail | **at floor** |
| pooler / router | T32 | 14.4 / 4.9 | 16.3 / 2.75 | two launches; fused instance has no routing warps (regs full) | router: **glue** into pooler (KB lever 4, +0.4-0.5 %), 2.1 us over |
| pooler+router | T128-256 | 24.4 / 30.9 | 18.2 / 18.5 | tensor-bound 60-62 % of peak | idea 3 |
| route (`_route_split` / `_route`) | T32 / 128 / 256 | 4.6 / 5.0 / 6.3 | 0.2-1.7 | top-8 + norm in one program | **glue: one-warp (token,2) finish** (idea 2) |
| experts | T1 | 22.1 | 13.9 | fixed ramp ~8.6 us + B/4.08 TB/s (KB/GROK fit); PDL wait 2.3 | cut only by unproven ramp work (wild W1) |
| experts | T8 | 56.0 | 46.2 | same + 8 experts | same |
| experts | T16-32 | 78.3 / 90.7 | 65.1 | unit ends 1-7 us, consumer-bound (alygg77 s6) | **cut: KPERM3 / B4FIN** (idea 1) |
| experts | T128-256 | 144 / 198.8 | 115 / 141 | co-bound dequant + stream, split re-reads | **cut: KPERM3** (idea 1) |
| unpooler | T1-8 | 3.6-3.9 | 2.75 | 8.4 MB slice, fixed latency | at floor (+1.0) |
| unpooler | T16-32 | 13.6-13.7 | 16.3 | below ach (L2 reuse) | at floor |
| unpooler | T128-256 | 20.8 / 24.9 | 16.3 / 17.4 | nvjet | idea 3 (0.2-0.8 us) |
| boundary2 | T1-32 | 4.4-5.1 | 0.02-0.22 | **one SM moves ~180 KB + 2 block reductions** | **glue: cluster-8** (idea 2) |
| boundary2 | T128-256 | 5.8 / 8.4 | 0.9 / 1.7 | 8 MB traffic | cut <=2 us |
| PDL wait (stamps) | all | qkv 0.9, o 2.1-3.1, pooler 1.2, moe 2.3, unpooler 0.96 | - | predecessor tail, not a separate cost; 2 pre-wait stages optimal (alygg77 FACTS s2) | **none**; only shorten predecessor |
| idle gaps | T128-256 | 0.22-0.72 per kernel, 3.2-3.6 us/shape | 0 | `PDL_MAX_T=32` | **reorder** (idea 6) |

## 4. The three repos
### 4a. vjeux f35a41e vs 3fa2f6b (our base): **no functional change found**
- Commit: "v2: dead-code removal ... oracle + GPU gated" (`git log`). decode_layer 13771 -> 11177 lines, moe 4326 -> 3497, bf16 4111 -> 3816.
- I diffed (READ/MEASURED by script): (a) all 161 surviving `#define`s in decode and 53 in moe have **identical values** except `FAST1_ARCH 0->1` (an arch guard); 68 + 32 switches deleted (e.g. `OKC_FPF`, `OKC_NS`). (b) Python AST of every top-level function: only refactors (`_pick_expert_backend` extracted, `_split_nibbles` / `_scatter_code_bits` extracted, `WGS_SLOTS=160`, `WGS_FIXW=4096`, `CHUNK_TOKENS=384` = old `MMAX 384`, TINY/MID/MAIN defines unchanged). (c) `_tune`: the **pbmax / megakernel comparison was deleted ("it never won")** - independent confirmation of our D-MEGA. (d) `PDL_MAX_T=32`, `PIN_PICK`, `_pdl` unchanged.
- Not done: SASS-diff of the CUDA bodies (the 870-line MoE `CUDA_SRC` diff is dead-code removal per the commit). Cheap check: `dev/tools/preflight.py --jobs 1` of our MoE builds vs f35a41e (compile-only, ~10 min, 2-3 GB each).
- **Map of alygg77 over f35a41e -> stack10:** KPERM3 = missing (idea 1); B4FIN = missing; FP32 router fused in pooler at T<=8 = missing (compliance, s5); cluster b1/b2 + route graft = missing (idea 2); cuBLASLt pins = missing (idea 3); deepcopy-safe holders, per-thread context bind = missing, **robustness not speed** (judge fresh thread has no CUDA context: worth having; cost ~0); no Marlin bank = incompatible with our fallback chain (we keep it for safety); O1 (boundary1 deleted at T=1) = alygg's `GLE_T={1:True}` (`:13238`) is the same trick: **we have it, at T<=8**.

### 4b. Kernel-gluing inventory (all three repos; "have" = in stack10 today)
| # | technique | where (file:line) | have? | us attacked |
|---|---|---|---|---|
| G1 | o-proj with whole-row programs + the boundary's four per-token sums in its epilogue; `_bnd1_apply` finishes | vjeux f35a41e `muse_decode_layer.py:10154 (_gemm_o)`, `:10200` | yes, deeper (O1, boundary1 deleted at T<=8) | `_boundary1` 4.6-4.9 us at T<=8 (already removed) |
| G2 | attention's rmsnorm x sigmoid(gate) fused into the o GEMM prologue (`_gemm_splitk_ng`, `_normgate`) | vjeux `:9846`, `:9879` | yes | - |
| G3 | parallel atomic-sum boundaries `_bnd2_sums/_bnd2_apply`, `_route_a/_route_b` (tuner "gluev2") | vjeux `:10272`, `:10293`, `:10219`, `:10254` | in file; stack10 picks one-program-per-token at T=1 (grid 1) | b2 4.4-5.2 us (they split work over CTAs but need 2 launches) |
| G4 | fused pooler + router launch with routing warps (rw8 / np2rr) | bf16_proj fused launch; ours `rw8` | yes | `_route_split` removed at T<=16 |
| G5 | **8-CTA cluster boundary, DSMEM reductions, PDL** | alygg77 `:11452`, `:11431`, launch `:11544`; gate `:11325` | **no** | b1/b2 at all T<=16, rows<=16 |
| G6 | cluster boundary with early tail (carry + tail sums), T=1 / 8 | alygg77 `:12639`, `:12349`, config `:12663` | **no** | b1 at T<=8 variants |
| G7 | one-warp (token,2) route finish; `_sl_tile_route` parts | alygg77 `:11837`, `:12800`, `:12869` | **no** (T>=32 still `_route_split`) | `_route_split` 4.6 d32, `_route` 5.0-6.3 |
| G8 | deferred-normalisation boundary1 deletion at T=1 ("opus_glue design A") | alygg77 `:13226-13240`, `:13690` | **yes** (our O1, T<=8) | - |
| G9 | exact FP32 router fused in the pooler (interleaved stages) | alygg77 `:13052`, `:13655` | no (hi+lo BF16) | compliance only |
| G10 | per-T "compose" tuner: times whole post-attention chains with/without each graft in prepare() | alygg77 `:12250`, `:12302`, `:12186` | partial (`_tune` per component, frozen picks) | picks the cheaper chain per T |
| G11 | 2 pre-wait weight stages in every GEMV; PDL trigger after weight issue | alygg77 FACTS s2; ours D-PRE32 | yes | - |
| G12 | megakernel / persistent chain | vjeux deleted it (`_tune` pbmax); ours D-MEGA | no, refuted twice | - |
| G13 | Nathen: cluster split-K reductions inside `o` / `wide2`; fused router2 in bf16 board | `muse-bf16-proj/submission.py` (expanded copy `sonnet_scratch/nathen_expanded.py`: `prepare_small_m` `:280`, `prepare_m32` `:583`, `prepare_wide2` `:648`, `prepare_router` `:711`) | partly (v18 at 65<=T<=256 only) | <=0.3 us/kernel |

### 4c. Nathen v18 (MIT) vs stack10
- stack10 contains v18 only for qkv / o / unpooler at **65<=T<=256** (`cand_stack10.py:13556-13614`, trimmed plain source `:15541`). Not ported: `small_m`, `m32`, `wide2`, router kernels, `qkv_sm` (his small-token families).
- MEASURED comparison (his `results/v18_shapes.csv`, judge, graph overhead subtracted, standalone) vs our in-chain increments: m1 qkv 9.34 vs 9.82, o 5.10 vs 5.23, unpooler 3.72 vs 3.92, **pooler 13.29 + router 3.94 = 17.23 vs our fused pooler+router 17.01**; m8 qkv 9.69 vs 9.94, o 5.50 vs 5.28, unpooler 4.28 vs 3.58, pooler+router 17.95 vs 17.34; m128 unpooler 19.37 vs 20.83, m256 unpooler 23.32 vs 24.86, o 8.98 vs 8.78.
- Verdict: ours **equal or better** at T<=8 (the fused launch beats his separate pooler + router), his unpooler is 1.5 us better at m128 / m256 (already our v18 range; the gap is our in-chain nvjet pick -> idea 3). alygg77 measured his `o m8`, `pooler m8/m16` routes at -0.38 / -0.60 / -0.47 us on bf16 (+0.60 % of the bf16 board) and his unpooler m8, router m1, o m16 routes as losses. For decode: <=0.6 us on T=8/16 -> **<=+0.1 %. Not worth a port.**

## 5. Compliance note (Yannic's call, not a speed idea)
KernelLab (`alygg77_vs_stack10_2026-10-31.md`) reads `baseline.py:134,316-328`: SGLang runs an **FP32 router input at T<=8**; stack10 feeds BF16 hi+lo at every T. alygg77 pays for FP32 (judge-priced v1s / v1f -3.8 % each, board net +0.07 % with KPERM3; "interleaved FP32 stage" = parity). A compliant stack10 likely loses 0.1-0.6 %. Any plan above should be sized with that in mind.

## 6. Falsifiers (H200 = proposals, need Yannic's GO; minutes)
| id | question | how | cost |
|---|---|---|---|
| F1 | Does an 8-CTA cluster boundary2 beat our Triton single-program kernel at T=1/8/16/32? | port `glue_cluster_boundary` adapted to our `NU/S` partial layout; same-process interleaved A/B + nsys per-kernel on both arms (standing nsys rule) | 25 min H200 + 1 d prep; **local part done** |
| F2 | KPERM3 on our WGS builds: instruction count, then time | local: `preflight.py --jobs 1` SASS count of `moe_fused<false>` with the repack (PRMT, total, regs, spills); H200: paired A/B d32/v16/v32 pad-randomised | local 15 min; H200 25 min |
| F3 | Is our own layout spread > 0.7 us? | stack10 A/A with 4 random 0-32 MiB pads (alygg77 `timing_kit/paired.py` method) | 15 min H200 |
| F4 | Does qkv->attn early trigger help? | toggle qkv `launch_dependents` position (one define), A/B d1s/v1s/d16s/d32s | 20 min H200 |
| F5 | Per-edge PDL at T=128/256 | `_tune` toggle by edge, 12 combos on v16s / v32s | 20 min H200 |
| F6 | f35a41e equals 3fa2f6b in SASS? | preflight both MoE / bf16 builds, compare instr + regs | 10 min local |

## 7. Wild ideas (unproven)
- **W1 MoE ramp:** MoE fixed cost 8.6 us at all T (GROK L1 fit; alygg77: ramp 3-6 + phase-A waves 3-6 + shadows 4-12 + end 7-11). Counter-based per-expert readiness was measured near zero at d1 (publish+acquire 0.9 us). A new angle: make the *router run first* (np2rr v2b already does) and let the idle SMs (36 not used by pooler 128 CTAs? pooler uses 128 of 132) ... no room; park unless F1/F2 free SMs.
- **W2 cluster-resident boundary + unpooler:** unpooler (128 CTAs) as 16 clusters of 8, each cluster owning 512 output columns, reducing sums of squares over DSMEM and applying boundary2 in the same kernel: removes a launch AND the 8-SM spread; needs the unpooler to own whole rows (K split across clusters becomes a problem at T>8, fine at T<=8 where only 1024 columns are non-zero). Falsifier after F1 passes.
- **W3 per-SM budget rule as a lint:** list every kernel with <=32 CTAs or one CTA writing >32 KB (attention d1s 32 CTAs, all boundaries); each costs bytes/45 GB/s. Cheap CPU audit of the trace.
- **W4 request/response from KernelLab for the T=1 attention**: alygg77's attention file is vjeux's unchanged and sliding d1 = 5.19 us standalone judge (their RESULTS), ours in-layer 5.0-5.8: no gap there; stop looking.

## 8. What I would stop doing
| stop | evidence |
|---|---|
| Instruction-cache diet / compact attention kernels | cold - codewarm = 0.13-0.32 us on every route (attention NOTES R12 budget); 32 KB straight-line probe is not a real kernel |
| L2 prefetch / fill-HBM-idle-window family (pfa, 29d early expert stream) | KB D-PFA +2..+6 us; alygg77 NEG #4 +2.6..+5.1 us; dependent loads of latency-bound kernels queue behind prefetch |
| Folding boundary2 into the unpooler with a last-CTA tail | b2fold probe 3.7-14.5 us (lever 1 NO-GO) - spread it over SMs instead |
| More than 2 pre-wait weight stages; stream-K / more CTAs for qkv; side streams | alygg77 NEG #3, #8, #1-2 (each +1.7..+7.7 us worse) |
| MoE tail fixes (dynamic claims, dispersed ends), 4th weight slot | alygg77 NEG moe #1-#3: unit is 2.5-7x the spread to remove |
| Judging a change on one judge draw or one layout | same unchanged file 6 % per shape between runs (FACTS s3); require pad-randomised paired A/B |
| Porting Nathen's small-m routes | section 4c, <= +0.1 % |

## 9. The one bet
**Ship idea 1 and idea 2 as one 3-4 day build, KPERM3 first.** KPERM3 is the only item whose gain is already *measured on the judge by another team on our exact base* (d32s +3.1 %, v16s +5.2 %), compile-checkable on the 5070 Ti (PRMT 542 -> 158), pure prepare-time repack plus a scale-decode edit, Apache-2.0. The cluster boundary is the second-largest known hole (`_boundary2` is 4.4-5.2 us on all twelve shapes, one SM doing 180 KB, the only kernel in the chain with nothing behind it to hide it) and my local microbench shows the one-SM versus eight-SM gap is a factor 5 in structure; alygg77's file already contains the pattern. Together CLAIMED +1.5..+3 %, which is the distance to rank 50 (+5.2 %) minus what the remaining small items (3, 6) add. Gate every step with the pad-randomised paired A/B (idea 5) so a 0.7 us layout draw cannot decide it.
