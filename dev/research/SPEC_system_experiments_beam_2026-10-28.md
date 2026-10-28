# Speculative system & whole-call experiments (beam, 2026-10-28)

Research sub-agent deliverable. Angles: CUDA-graph structure, in-call SM/stream partitioning, cross-layer fusion in `muse_decode_layer`, prepare-time robustness, clock/power, allocator/L2 reuse, and the serving track on the tiny model. Each item is scoped to **one job of <= 20 min on a single H200** (exclusive lane). Read-only: no `okc`, no `okc serve`, git read-only. Respects all KB Do-not-retry lists (decode `dev/kb/decode_layer.md`, MoE `dev/kb/moe_w4a16.md`, bf16 `dev/kb/bf16_proj.md`, attention `dev/kb/attention_decode.md`). vjeux/okc-2026 is Apache-2.0 (attribution required on any reuse).

Legality key: **L-legal** = all computation inside the timed `kernel_fn`/graph replay or in untimed `prepare`; no cross-call state, no L2 persistence between calls, no lower precision than allowed, no harness/timing tampering, no work outside the timed call; serving keeps outputs agreeing with stock. **L-conditional** = legal only if the stated guard holds. **L-risk** = legality needs verification before adoption.

---

## Ranked table (by expected payoff / effort, serving first)

| Rank | ID | Title | Target | Effort | Legality | One-line expected payoff |
|---|---|---|---|---|---|---|
| 1 | E15 | Serving: output-agreement noise stock vs stock (determinism) | serving | S | L-legal | Defines the output-match tolerance we must hit; cheap, gates everything |
| 2 | E10 | Serving: DFlash drafter ON (DFLASH=1) on tiny model | serving | S | L-legal | Measures acceptance & tok/s delta; drafter is the verify-bucket driver |
| 3 | E13 | Serving: per-kernel time shares at T=8/32/128/256 on one GPU | serving | S | L-legal | Tells us which kernel to port first for each bucket |
| 4 | E11 | Serving: Marlin vs our MoE inside SGLang (tiny, c=1/4) | serving | M | L-legal | Quantifies the MoE port value (4-20 ms/step) end-to-end |
| 5 | E12 | Serving: CUDA-graph capture-size effects | serving | M | L-legal | Capture time / replay tradeoff; avoid 280 s cold regressions |
| 6 | E16 | Persistent fused MoE (vjeux style) ported to our MoE | MoE board + serving | L | L-conditional | vjeux is 1 kernel/call vs our 3; -14 to -19% if we close it |
| 7 | E9 | Cross-layer fusion in decode (fuse o-proj/row-norm/next GEMM) | decode | M | L-legal | vjeux leaves 9 kernels; we leave 13; fuse the gap |
| 8 | E17 | TMA split-K projections (vjeux technique) on bf16 | bf16 | M | L-legal | vjeux bf16 is 1.08x us; TMA feed may close it |
| 9 | E1 | CUDA-graph node-count vs replay-time floor | decode | S | L-legal | Quantifies the per-node floor; decides fusion priority |
| 10 | E7 | Prepare-time autotuning on held-out-like shapes | all boards | M | L-legal | Robustness for final reruns on nearby shapes |
| 11 | E2 | Conditional graph nodes cost (if/while) | decode/serving | M | L-legal | Enables skip paths only if overhead < gain |
| 12 | E3 | Graph-level PDL across kernels | decode | M | L-legal | May remove inter-kernel gaps (nsys) |
| 13 | E4 | memset/copy-node costs in graph replay | decode | S | L-legal | Replaces implicit zeros/clears with cheaper ops |
| 14 | E5 | Stream priorities / SM partitioning inside one call | decode | L | L-risk | Potential ~ms if legal; needs legality probe first |
| 15 | E6 | Green-context legality probe | decode | M | L-risk | Prerequisite for E5; may be disallowed |
| 16 | E8 | Kernel fusion across layer boundaries (decode) - second pass | decode | M | L-legal | Catches what E9 misses |
| 17 | E14 | Memory-allocator / L2 within-call reuse | decode/MoE | S | L-legal | Allocation overhead + L2 hit rate |
| 18 | E18 | Clock/power behaviour under different kernel mixes | all | S | L-legal | Explains noise; maybe sustain 1.98 GHz |

---

## E1 - CUDA-graph node-count vs replay-time floor

- **Hypothesis**: Graph replay has a per-node fixed cost (launch + scheduling) of ~0.5-1.5 us on H200; our decode call has 13 nodes, so ~10 us of pure node overhead. Reducing node count (fusion) is the lever vjeux used (13->9).
- **What to build**: A microbenchmark harness `dev/h200_lab/graph_node_floor.py` that builds CUDA graphs with N identical trivial kernels (N = 1,2,4,8,13,16,32) and times replay (cold L2 flush + 300 us gate, >=40 replays, median). Also test mixed node types (compute vs memset vs copy).
- **Exact measurement**: Median replay us vs N; slope = per-node floor; intercept = base. Compare to our decode 13-node 81-99 us calls to estimate overhead share.
- **Expected payoff**: Decode board (and MoE). If per-node floor > 1 us, fusion priority rises; if < 0.3 us, node count is not the lever.
- **How result changes plan**: If floor is large, prioritize E9/E8 fusions and vjeux-style persistent MoE; if small, drop fusion work and chase kernel efficiency.
- **Build effort**: S.
- **Legality**: L-legal. Measurement only; graph replay is the timed path; no work outside timed call.

## E2 - Conditional graph nodes (if/while) cost

- **Hypothesis**: CUDA 12 conditional nodes (if/while) let us skip work (e.g., skip cold path when batch small) but add per-evaluation overhead; need to know the break-even.
- **What to build**: Graphs with a conditional node gating a trivial kernel vs an unconditional equivalent; time both across batch sizes 1/16/32. Also test graph update (conditional handle) cost.
- **Exact measurement**: Delta us conditional vs unconditional at each batch; overhead of the condition evaluation.
- **Expected payoff**: Decode/serving. If overhead < ~0.5 us, enables dynamic skip paths in verify (small batches skip heavy kernels).
- **How result changes plan**: Adopt conditional nodes in decode verify path only if break-even clears; otherwise keep static graphs.
- **Build effort**: M.
- **Legality**: L-legal.

## E3 - Graph-level PDL across kernels

- **Hypothesis**: Programmatic dependent launch (PDL) at graph level can overlap producer/consumer across kernel boundaries, removing the inter-kernel gaps nsys shows (currently PDL is per-kernel).
- **What to build**: A decode-shaped graph where adjacent kernels use PDL attributes (cudaLaunchAttributeProgrammaticStreamSerialization) and measure total replay time vs baseline; nsys node trace to see gap removal.
- **Exact measurement**: Replay us with/without graph-level PDL on the 12 scored shapes; nsys gap time (sum of idle between kernels).
- **Expected payoff**: Decode board. If gaps > 2 us aggregate, PDL pays; our PRE32 pre-stage already won -7.26 us.
- **How result changes plan**: If positive, port PDL attributes into the frozen graph build; if negative, keep current.
- **Build effort**: M.
- **Legality**: L-legal.

## E4 - memset/copy-node costs in graph replay

- **Hypothesis**: Zeroing/clearing buffers via memset nodes or separate kernels costs more than folding clears into producers; copy nodes may be cheaper than kernel-based moves.
- **What to build**: Graphs with memset (cudaMemsetAsync node), copy node (cudaMemcpyAsync node), and a kernel-based clear of the same bytes; time each at 1 KB-1 MB.
- **Exact measurement**: us per byte for each method; crossover sizes.
- **Expected payoff**: Decode/MoE. Replaces implicit clears in our prepare/replay with cheaper nodes.
- **Build effort**: S.
- **Legality**: L-legal.

## E5 - Stream priorities / SM partitioning inside one call

- **Hypothesis**: Running a small high-priority kernel on a subset of SMs concurrently with a big kernel on the rest (green contexts / stream priorities) could hide latency, if legal in one process and not cross-call state.
- **What to build**: A single graph replay that launches a big GEMM on stream A (priority 0) and a small kernel on stream B (priority high) with stream priorities; measure total vs serialized. Also probe green contexts (`cuGreenCtxCreate`).
- **Exact measurement**: Total replay us concurrent vs serialized; SM occupancy per stream.
- **Expected payoff**: Decode. Potentially ~ms if overlap real; high risk of no benefit due to graph serialization.
- **How result changes plan**: Only pursue if concurrent replay is faster by >1% and legality (E6) clears; else drop.
- **Build effort**: L.
- **Legality**: L-risk. Green contexts may be disallowed or add context-creation overhead counted in prepare; must verify no cross-call persistence. Treat as legal only if all state stays in-call and prepare-time context creation is allowed.

## E6 - Green-context legality probe

- **Hypothesis**: Green contexts (CUDA 12.4+) allow SM partitioning within one process; the judge may or may not permit them and they may add overhead.
- **What to build**: Minimal program that creates a green context, launches a kernel, times it; check `cuGreenCtxCreate` availability and overhead. Run under compute-sanitizer.
- **Exact measurement**: Availability (yes/no), creation overhead us, kernel launch overhead with green ctx vs default.
- **Expected payoff**: Prerequisite for E5; if unavailable, E5 dropped.
- **How result changes plan**: If unavailable or overhead > gain, drop E5 and mark L-risk resolved.
- **Build effort**: M.
- **Legality**: L-risk -> resolve here.

## E7 - Prepare-time autotuning on held-out-like shapes

- **Hypothesis**: Our tuning overfits scored shapes; autotuning variant selection on a set of nearby/held-out-like shapes (batch sizes 1,2,4,8,16,32,64,128,256; ctx 1k-80k) yields more robust defaults and reduces nearby-shape regressions that final review checks.
- **What to build**: Extend the prepare sweep to sample ~30 held-out-like shapes (not scored) and pick variants by median across them (not just scored shapes); measure nearby-shape geomean vs current.
- **Exact measurement**: Paired in-layer ratio on 12 scored + 12 nearby shapes; prepare time must stay <= 290 s.
- **Expected payoff**: All boards + final review. Robustness matters for median-of-reruns ranking.
- **How result changes plan**: If nearby geomean improves >= 1% without scored regression, adopt; else keep scored-only tuning.
- **Build effort**: M.
- **Legality**: L-legal. Prepare-time tuning is allowed within prepare budget.

## E8 - Kernel fusion across layer boundaries (decode), second pass

- **Hypothesis**: Beyond E9, fusing the attention output projection with the following row-norm and/or the MoE combine with its epilogue removes 1-2 more kernels (target 9 like vjeux) and ~3-5 us.
- **What to build**: Two fusion candidates: (a) o-proj + row-norm into one kernel; (b) MoE combine + epilogue (scale/bias) into one kernel. Paired in-layer A/B vs current.
- **Exact measurement**: Kernel count per call and replay us on 12 scored shapes; correctness (rel error <= 1e-3).
- **Expected payoff**: Decode board. Each fused kernel ~0.5-1.5 us + L2 traffic.
- **How result changes plan**: Adopt if paired ratio <= 0.99 and correctness passes; otherwise keep separate.
- **Build effort**: M.
- **Legality**: L-legal. (Respects do-not-retry: no fuse_boundary moments, no PDL on pooler, etc.)

## E9 - Cross-layer fusion in decode (o-proj -> row-norm -> next GEMM)

- **Hypothesis**: vjeux's 9-kernel decode vs our 13 means 4 kernels are fused across boundaries we leave separate; fusing o-proj with the subsequent row-norm and pooler input GEMM into one kernel should recover ~5-10 us.
- **What to build**: A fused kernel `o_proj_row_norm_pooler` (BF16 GEMM + row-norm + next GEMM) replacing 3 kernels; integrate into the decode graph; paired A/B.
- **Exact measurement**: Replay us on 12 scored shapes (sliding/full, T1/16/32); kernel count; correctness rel error.
- **Expected payoff**: Decode board (primary). Closing 4 kernels toward vjeux.
- **How result changes plan**: If paired ratio <= 0.98, make it the new base; else investigate which of vjeux's 4 fusions matters.
- **Build effort**: M-L.
- **Legality**: L-legal.

## E10 - Serving: DFlash drafter ON (DFLASH=1)

- **Hypothesis**: The tiny model launch uses DFlash with 8 draft tokens; enabling the drafter (DFLASH=1 path) changes acceptance and tok/s; need to measure on our box before porting.
- **What to build**: Launch `serving/tools/tiny_muse/launch_tiny.sh` with DFLASH=1 vs 0; drive with `client.py` at c=1,4 (3 turns, 220 tokens); collect tok/s, TTFT, acceptance (drafted/accepted), 220-token exactness.
- **Exact measurement**: tok/s/GPU, TTFT ms, acceptance ratio, exact-220-token rate, output match vs stock.
- **Expected payoff**: Serving. Drafter is the verify-bucket driver (T=8/32/128/256).
- **How result changes plan**: If acceptance < 3.0 at c=1, drafter tuning is the lever; if TTFT > 2x stock, disqualify and fix.
- **Build effort**: S.
- **Legality**: L-legal. Uses released weights; outputs must match stock.

## E11 - Serving: Marlin vs our MoE inside SGLang

- **Hypothesis**: Porting our MoE (r19/r20) into SGLang replacing Marlin saves 4.2-20.2 ms/step at verify buckets; need end-to-end confirmation on tiny model.
- **What to build**: Two patches: (a) stock Marlin backend; (b) our MoE backend (per PORT_PLAN_moe.md integration points). Run tiny at c=1,4; measure step latency, tok/s, TTFT, output match.
- **Exact measurement**: Step latency ms, tok/s/GPU, TTFT, output match rate, memory (must fit 120 GiB/rank).
- **Expected payoff**: Serving ($100k). MoE is 53-72% of layer time.
- **How result changes plan**: If step latency drops by >= the port-plan savings and outputs match, submit; else debug.
- **Build effort**: M.
- **Legality**: L-legal. In-place weight transforms only (no duplicate copies); BF16 activations preserved; FP8 KV preserved.

## E12 - Serving: CUDA-graph capture-size effects

- **Hypothesis**: Larger capture batch sizes reduce number of graphs but increase capture time (280 s cold) and memory; smaller buckets improve TTFT but more graphs. Need the knee.
- **What to build**: Launch tiny with varied `--cuda-graph-max-bs` / bucket sets (e.g., {1,2,4,8}, {1,4,16}, {1,8,32}); measure capture time, memory, tok/s at c=1/4/16, TTFT.
- **Exact measurement**: Capture seconds, peak memory GiB, tok/s at each c, TTFT, graph count.
- **Expected payoff**: Serving. Avoid 280 s cold capture regressions; balance memory.
- **How result changes plan**: Pick the bucket set that minimizes capture time while keeping tok/s within 2% of best.
- **Build effort**: M.
- **Legality**: L-legal.

## E13 - Serving: per-kernel time shares at T=8/32/128/256 on one GPU

- **Hypothesis**: At verify buckets, MoE dominates (53-72%) but the share shifts with T; on a single H200 we can profile T=8/32/128/256 to confirm and find the next kernel after MoE.
- **What to build**: Run the tiny model verify path at T=8/32/128/256 (single GPU, nsys/cupti), collect per-kernel us and share; also vary batch to mimic c=16/32 (T=128/256).
- **Exact measurement**: Per-kernel us and % of step at each T; top-5 kernels.
- **Expected payoff**: Serving. Directs port priority (MoE -> attention -> projections).
- **How result changes plan**: If a non-MoE kernel exceeds 15% at any T, add it to port plan.
- **Build effort**: S.
- **Legality**: L-legal.

## E14 - Memory-allocator / L2 within-call reuse

- **Hypothesis**: Reusing a single scratch buffer across kernels within one call (instead of per-kernel allocation) reduces allocator overhead and improves L2 hit rate; our allocator may allocate/free per kernel.
- **What to build**: A decode-shaped graph where scratch buffers are pre-allocated once in prepare and reused across all kernels (in-place) vs baseline per-kernel allocation; time both; also measure L2 hit rate (ncu lts__t_bytes).
- **Exact measurement**: Replay us reused vs baseline; L2 hit rate; allocation count.
- **Expected payoff**: Decode/MoE. Allocation overhead is part of the per-call floor.
- **How result changes plan**: If reuse saves >= 0.5 us/call, adopt buffer reuse in all kernels; else keep.
- **Build effort**: S.
- **Legality**: L-legal. Buffers are per-call scratch, not cross-call state.

## E15 - Serving: output-agreement noise stock vs stock

- **Hypothesis**: Stock SGLang may be non-deterministic across runs (floating point, scheduling); the output-match gate requires us to match stock "as well as stock agrees with itself". Need to quantify stock-vs-stock agreement first.
- **What to build**: Run stock tiny model twice with identical inputs (same seed, same flags), capture full token outputs for N requests; compute exact-match rate and max divergence position.
- **Exact measurement**: Exact-match %, first-divergence turn, token-level agreement.
- **Expected payoff**: Serving. Sets the tolerance bar; if stock is bit-deterministic, we must be near bit-exact.
- **How result changes plan**: If stock-vs-stock < 100% exact, our match threshold relaxes; if 100%, our kernel reductions must be bit-exact or within measured noise.
- **Build effort**: S.
- **Legality**: L-legal.

## E16 - Persistent fused MoE (vjeux style) ported to our MoE

- **Hypothesis**: vjeux's persistent fused MoE is 1 kernel/call vs our 3 (moe_gemm x2 + combine); adopting a persistent kernel that fuses gate+up+down+combine could close most of the 1.14-1.17x gap. vjeux code is Apache-2.0.
- **What to build**: Adapt vjeux's `okc::moe_fused` persistent kernel into our MoE path (attribution: repo, commit, license), wire as an optional backend behind a flag; paired A/B on MoE board shapes (bs 1/16/32/256 verify) and serving T buckets.
- **Exact measurement**: Replay us persistent vs current at each shape; kernel count; correctness (rel error <= 1e-3, all 256 experts).
- **Expected payoff**: MoE board + serving. Largest single lever (vjeux gap 14-19%).
- **How result changes plan**: If persistent kernel matches or beats vjeux at bs>=128 and correctness passes, adopt as primary; else keep current + investigate.
- **Build effort**: L.
- **Legality**: L-conditional. Must ensure: no cross-call state, no L2 persistence between calls, no work outside timed call, precision preserved (BF16 activations, FP8 KV), and attribution. Persistent kernel must not spin-wait across calls (grid-wide spin must complete within one launch). Respect MoE do-not-retry (no fsk split-K combine, no zgc as built unless improved).

## E17 - TMA split-K projections (vjeux technique) on bf16

- **Hypothesis**: vjeux uses TMA split-K for projections; our bf16 projections use cuBLASLt; a TMA-fed split-K may beat cuBLASLt at small m (1,16,32) where cuBLASLt is launch-bound.
- **What to build**: A TMA split-K GEMM for pooler/unpooler/qkv at m=1/16/32/128/256; paired A/B vs cuBLASLt; attribution to vjeux (Apache-2.0).
- **Exact measurement**: Replay us TMA vs cuBLASLt at each m; L2 hit rate; correctness.
- **Expected payoff**: bf16 board. bf16 is our weakest gap vs vjeux (1.08x).
- **How result changes plan**: Adopt if paired ratio <= 0.97 at m<=32 without regression at m>=128.
- **Build effort**: M.
- **Legality**: L-legal. (Respects bf16 do-not-retry: not the first-writer rk_zero design; different mechanism.)

## E18 - Clock/power behaviour under different kernel mixes

- **Hypothesis**: Some kernel mixes cause the H200 to drop below 1.98 GHz (thermal/power), inflating noise; a lower-power mix may sustain clocks and improve stability.
- **What to build**: Replay our decode call variants (current, fused, persistent-MoE) while sampling `nvidia-smi dmon` (clock, power, temp) at 1 Hz; correlate clock dips with kernel boundaries (nsys).
- **Exact measurement**: GPU clock MHz over time, power W, temp; min clock; correlation with kernel.
- **Expected payoff**: All boards. Explains the 1.45% CV on our side; maybe informs kernel choice.
- **How result changes plan**: If a variant sustains higher clocks, prefer it even if eager time is equal; document for noise reduction.
- **Build effort**: S.
- **Legality**: L-legal. Measurement only.

---

## Notes on legality & do-not-retry compliance

- No experiment proposes cross-call caching, L2 persistence between calls, lower precision, harness/timing tampering, or work outside the timed call. E5/E6 are marked L-risk until the probe resolves legality.
- All fusion experiments (E8/E9) avoid the decode do-not-retry list: no `fuse_boundary` (moments), no PDL on pooler, no mkw128, no unfenced wsk, no stacking mkw+wsk, no raising failsafe above 290, no lskc `o` at losing WK tiles, no r20 Fh at prefill sizes.
- MoE experiments (E16) avoid: no own-weight prefetch, no fz fold-combine, no fsk split-K as built, no zgc as built unless improved, no FP8 weight bank, no entropy coding of codes, no unfenced (FA) shipping.
- bf16 experiments (E17) avoid: no first-writer rk_zero, no B6 wide WGMMA BN=128 (already refuted), no Stream-K at m>=160.
- Serving experiments preserve: BF16 activations, FP8 KV, no weight-loader changes, no model changes, drafter unchanged (only measured), outputs must agree with stock.

## Suggested run order on one H200 (single job each, <=20 min)

1. E15 (S) -> E10 (S) -> E13 (S) -> E14 (S) -> E18 (S) -> E4 (S) -> E1 (S) -> E17 (M) -> E9 (M) -> E8 (M) -> E2 (M) -> E3 (M) -> E7 (M) -> E12 (M) -> E11 (M) -> E6 (M) -> E5 (L) -> E16 (L).
2. Sanitizers (memcheck/synccheck) for any adopted fusion run in the shared lane, never during exclusive timing.

---

## Return: ranked table

(See table above.)
