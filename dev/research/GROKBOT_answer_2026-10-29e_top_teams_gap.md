# What are the top teams doing that we are not? (29e, 2026-10-29, Europe/Berlin)

Question (Yannic, pt79u): "no matter what we try all we seem to find are micro optimizations, what are the top
teams doing to get the major ones we are not finding?"
Scope extension (05:38 CET): also survey other hyper-optimized sm_90 kernels/runtimes; best 2-3 folded into the
lever list ("Other runtimes", §8).

Read-only analysis. No GPU, no okc, no git, no messages. Tags: **MEASURED** = repo file / judge / live board.
**MODELED** = arithmetic on measured inputs (shown). **ESTIMATED** = judgement. **CLAIM** = someone else's
unverified statement.

## 0. Short answer

1. **Nobody in the top 10 has published code or a method.** I cannot tell you what they do. Every public recipe
   we found (vjeux, zhebrak, guild comments, X posts) is already in our kernels, and the public repos score below
   us. Anyone who says "the leaders do X" is guessing. That includes me in §3.
2. What the math *does* say (MODELED, §4):
   - **MoE (−15.9% time vs #1):** the old "leader at 52-65% of floor" framing was wrong. The official floor
     uses an *expected* touched-expert count (`reference.py:125-136`, `ROUTING_SHARE * router_distinct`). That is
     ~0.74× the bytes the busiest GPU really reads on judge inputs (consistent 1.31-1.35× on all 6 shapes).
     Measured against the real bytes at the judge's real DRAM ceiling (4.42-4.49 TB/s, `dev/kb/infra.md:145`),
     a uniformly-faster leader would be at **74-95% of the achievable ceiling**. At bs32 they would need 4.23 TB/s
     *including* all fixed costs. Our touched-expert TMA feed measures 3.84-4.05 TB/s on judge
     (`aa9d638b`, `moe_w4a16.md:138`).
     So the leader's MoE gap needs one of two things: (a) per-shape fixed cost ≤ ~3 µs at our feed rate, or
     (b) our 8.6 µs fixed cost with a scattered-expert stream of ~4.4 TB/s, i.e. the rate of a contiguous copy
     (`bw 4.45, R 8.6 → 2.677×` ≈ leader 2.689×). Either one would be **structural**: fixed cost or feed rate.
     More stage/ALU tuning won't get there.
   - **Attention (−19.1%):** the six sliding shapes carry 74% of the weight and run 4.9-15.0 µs against floors of
     0.66-4.5 µs. They are latency chains, not bandwidth. Bringing all of them to ~3.5 µs gives **≈3.08×**
     (MODELED, ROOFLINE_moe_attn §4) ≈ leader 3.054×. All ring/finalizer reshuffles of the existing 3-phase
     design have lost (§6). So the lever is a *different phase structure*, not a tweak.
   - **decode_layer (−15.5%)** inherits both: its d1/d8 steps are dominated by MoE + attention sliding + ~13.5 µs
     of inter-kernel glue (kernel_map O10).
3. Why we keep finding micro wins: our lanes vary knobs *inside* a fixed structure (rings, stages, cost tables,
   prefetch, PDL fill). That structure was inherited from vjeux and is now ≈ every public recipe. The remaining
   gap sits in the two fixed costs above (MoE ramp/feed, attention sliding chain), and those don't move under
   knob changes.

## 1. Leaderboard (live board ~05:35 CET, MEASURED)

| problem | #1 (score) | ours | our time vs #1 | our rank |
|---|---|---|---|---|
| bf16_gemm | colinlikescode / tjiang-fair 1.637 | 1.501 | +9.1% | 206 |
| attention_decode | LeshengJin 3.054 | 2.565 | +19.1% | 102 |
| moe_w4a16 | dolanzhao 2.689 | 2.320 | +15.9% | 116 |
| decode_layer | pjmullin3 2.403 | 2.081 | +15.5% | 123 (overall 123) |
| prefill | zzz0906 2.033 | 1.809 | +12.4% | 37 |

Ranks are crowded. On MoE, a few % moves us dozens of places, so "rank 116" overstates the distance.

## 2. What is known about the top teams (all of it)

- **No top-10 repo, writeup, or post with kernel detail exists** that I could find (GitHub, X, blogs, guild).
  Team-repo facts from the previous round still stand: dolanzhao has HPCToolkit forks; LeshengJin has
  sglang/flashinfer/mlc forks; zzz0906 has a flashinfer fork and a SOL-ExecBench quantization result (10-28).
  These are hints about background, not methods.
- **zhebrak/muse-spark-kernels** (Apache-2.0, judge-scored, *below* us on every problem). Methods: PDL everywhere,
  fixed-reference split merge, flat grid for full layers, cluster DSMEM residual (+2% T≤16, CLAIM), router hi+lo
  on a side stream. Our MoE ≈ their MoE recipe. Covered in `dev/research/PUBLIC_RECIPE_*` / BF16_PUBLIC_RECIPE.
- **vjeux** (our base) already has: one fused persistent MoE launch (route → both GEMMs → norm → combine),
  stream-K with fixup slots, cost tables, per-expert readiness flags.
- **X since 10-27:** no technical content beyond score screenshots. The one recurring "method" is process:
  agent swarms / search harnesses (K-Search, kuoxinbuilds). That says *how* they search, not *what* they found.
- Bottom line: **the top methods are unknown.** §4 constrains what they must achieve. §7 lists structures that
  would achieve it.

## 3. New sources since 10-27

- zhebrak repo (above).
- Runtime survey (§8): TRT-LLM PR #13476 (merged 2026-06-25), FlashInfer d454492 / TRT #12451 (2026-04-23),
  llama.cpp PR #18958 / #20831 / b8579, MPK/Mirage (arXiv 2512.22219, OSDI'26), Hazy "No Bubbles", Together
  megakernel blog, TaxBreak (arXiv 2603.12465), Machete (vLLM #7174/#7701), TurboMind (arXiv 2508.15601),
  TileLang fusedmoe example.
- Nothing new from the leaders themselves.

## 4. SOL math

### 4.1 MoE (judge 5c409ff9 per-shape, 29b bytes; script /workspace/push/sol29e.py + inline)

| shape | SGLang µs | ours µs | touched MB (judge mean) | official floor µs | real bytes /4.45 TB/s | leader-uniform µs (ours×0.862) | leader all-in TB/s |
|---|---|---|---|---|---|---|---|
| d1 | 78.5 | 25.6 | 72.5 | 11.4 | 16.3 | 22.1 | 3.28 |
| d16 | 195.6 | 99.8 | 341.1 | 52.5 | 76.7 | 86.1 | 3.96 |
| d32 | 203.9 | 125.5 | 457.8 | 70.8 | 102.9 | 108.2 | **4.23** |
| v8 | 150.4 | 68.4 | 241.8 | 37.3 | 54.3 | 59.0 | 4.10 |
| v128 | 467.7 | 182.6 | 639.2 | 101.3 | 143.6 | 157.5 | 4.06 |
| v256 | 629.7 | 222.5 | 701.8 | 108.9 | 157.7 | 191.9 | 3.66 |

- Floor vs real bytes: official floor × 4.8 TB/s ÷ our touched MB = 0.74-0.76 on every shape. The floor's
  `touched = ROUTING_SHARE * router_distinct` is an expectation. The busiest GPU (the judge picks routings that
  make this GPU busiest) reads ~1.33× that. **Ignore the "% of floor" metric for MoE.** The real ceiling is column
  "real bytes / 4.45".
- Model `T = R + MB/BW` (no bs256 compute residual), geomean vs SGLang (MODELED):

| BW \ R | 0 | 2 µs | 4 µs | 6 µs | 8.6 µs (ours) |
|---|---|---|---|---|---|
| 4.05 TB/s (our judge feed) | 2.816 | 2.722 | 2.636 | 2.558 | 2.465 |
| 4.20 | 2.920 | 2.819 | 2.727 | 2.644 | 2.545 |
| 4.30 | 2.990 | 2.884 | 2.788 | 2.701 | 2.598 |
| 4.45 (judge contiguous copy) | 3.094 | 2.981 | 2.879 | 2.786 | 2.677 |

  Ours today: 2.320 (with residuals +7.6/+4.7/+17.3/+41.8 µs at d16/d32/v128/v256 above our own 8.6 + B/4.08
  line). **Leader 2.689 ≈ {R≈3 µs @4.05}, {R≈6 @4.3}, or {R 8.6 @4.45}, all with clean bs128/256.**
  Just cleaning our residuals at our ramp and feed gives ≈2.47 (29b: v256 path +3.5%, ramp halved +6.4%).
- So: **the MoE gap = fixed cost + feed rate + bs256 tail, in that order.** Stage tuning won't close it.

### 4.2 Attention (ROOFLINE_moe_attn_2026-10-28 §4, MEASURED fits)

- Sliding (74% of the weight): q1 ≈ 4.7 µs + MB/3.2 TB/s; q8 ≈ 7.0 µs + MB/2.4 TB/s. SM busy 2-24%;
  barrier/wait stalls dominate.
- sd1 7.08 µs breakdown: 2.2 µs dependent DRAM chain + 3.7 µs post-landing compute + 2.65 µs merge (overlapping);
  graph node ≈ 1.0 µs.
- If every sliding shape reaches ~3.5 µs: +20% → ≈3.08× (MODELED) ≈ leader 3.054×. Full-q8 b16/b32 lose a further
  20.1 / 25.2 µs (secondary).
- So **the leader's +19% fits "sliding shapes ≈ 3.5 µs"**, a phase-count change. It does not fit "better
  bandwidth".

### 4.3 decode_layer (kernel_map_2026-10-29)

- 9-10 kernels per step. Glue + per-launch ramps ≈ 13.5 µs at d1 (O10 ceiling).
- Measured removable pieces: `_boundary1` +2.10% (b1px "removed ideal"), `_route_split` ≤ +2.3% (np2rr).
- Plus whatever MoE and attention gain (they are inside the layer).

## 5. Legality (TASK rules + judge task_md)

- **Illegal, don't use:** anything relying on L2 residency across replays (the judge cold-flushes L2), caching
  anything derived from data, work outside the timed call, lower precision (NVFP4 stays NVFP4; BF16 activations
  stay BF16), tampering with the harness/graph timing. The ~4 µs graph cost is already subtracted on both sides,
  so there's nothing to win there.
- **Grey; avoid:** shape/variant detection in `prepare()` that keys on *data* rather than shape. Held-out data and
  nearby shapes are rerun for final positions, so data-tuned variants are a risk.
- **Legal:** lossless repack in `prepare()` (layout permutations, packing), in-call fusion/megakernels,
  speculative weight prefetch *within* one call (weights don't depend on activations), router hi+lo BF16, FP8 Q.

## 6. Already tried. Don't re-propose as "new"

- Attention sliding (10-28): ring4 1.0666, ring6 1.0901, ready 1.1337, last 1.0475, fin4 1.0453, all REAL LOSS
  vs hard3 (hard3 already has IDXFIRST, early KV issue, STN=3). fullq8: PV defer / pf2 / pf3 / W0 split rejected.
  loadpath grid4/6 −7..−19%. icache diet: cold − codewarm only 0.1-0.3 µs for attention.
- MoE: TMA/cp.async rings at bs≤32 slower; L2 prefetch slower; last-arriver combine slower; stream-K neutral
  (r9 prior-art §6). Code entropy 4.000 bits (incompressible). wgsbalance REAL LOSS (0364). L2R/ES NOISE. rfeed NS4
  bs32 −1% (REAL WIN, small). Dequant at floor (moe_feed §1: fake 4-op dequant saves only 4-6%).
- decode_layer: persistent megakernel for the d1s chain **2.0 µs slower** than PDL + 32 KB pre-stage (D-MEGA,
  `decode_layer.md:98`). Prefetch-piggyback / fill-HBM-idle-windows family closed (D-RF-PP, 0284/0293/0375).
  29d: pre-wait early expert stream ≤ 0.5 µs/shape. np2rr v1 producer-side routing −2.10%.
- Swap-AB adopted (A-21). M10 scale index dropped (co-bound).

## 7. Ranked structural levers not yet tried

Ranked by (expected gain × evidence) ÷ cost. Each starts with a no-GPU step.

### L1. MoE: cut the fixed per-shape cost from 8.6 µs to ≤ 3 µs, with no grid barrier in the critical path
- **Evidence:** our fit 8.6 µs + B/4.08 (MEASURED, 29b). Probe base − stream = 11.9 µs (MEASURED). MPK and Hazy
  show the structural cure: event/counter-driven task handoff with weight loads issued *before* the dependency
  resolves (§8). TaxBreak: MoE decode is launch/fixed-cost bound (8-11× more launches than dense). TRT-LLM MoE
  guide: "launch-bound… every fixed cost is fully exposed" at low latency.
- **What's new vs tried:** in-call speculative issue of the first weight stage of *all 32 local experts* before
  routing resolves (weights are activation-independent, so it's legal inside the call). Then per-expert readiness
  counters replace the one-wave grid barrier between route → GEMM1 → GEMM2 → combine. The tried items were L2
  prefetch (a separate pass), a last-arriver combine, and PDL fill. None removed the barrier chain itself.
  First-stage speculation costs 32 × 36 KB ≈ 1.2 MB extra at d1 (≈ 0.3 µs of bandwidth) to hide ≈ 1 DRAM round trip
  + routing.
- **Gain:** ramp halved → +6.4% MoE, ramp removed → +11.6% (ESTIMATED, 29b/ROOFLINE). The table above says
  R 8.6 → 3 at 4.05 TB/s is ≈ +15%, the whole leader gap (MODELED). Carries into decode_layer (O6 there: ≤ +3.3%).
- **Legality:** legal (within one timed call; no cross-replay state).
- **Cost to test:** (1) no-GPU: from the hard5 source, list every serialization point between kernel entry and
  the first MMA at d1/v8 and time each against the 29b stage numbers. (2) Then one H200 lab with a stage-timer
  build (globaltimer per CTA phase). Medium engineering.

### L2. MoE (and decode MoE): raise the scattered-expert feed from ~4.05 toward the contiguous 4.4 TB/s
- **Evidence:** on judge H200s a contiguous 512 MB TMA copy reaches 4.38-4.41 TB/s (`moe_w4a16.md:138`, judge
  78ea6fad; infra.md:145 4.42-4.49). Touched-expert TMA reaches only 3.84-4.05 (aa9d638b). That 8-12% is a
  property of *how* the touched experts are streamed, not of the GPU. Model: at our 8.6 µs ramp, 4.30 → 2.598×
  (+12%), 4.45 → 2.677× (+15%) (MODELED).
- **What's new vs tried:** a `prepare()`-time lossless relayout so that the union of touched experts' stages
  forms long contiguous runs, with consecutive stages assigned round-robin across SMs (DRAM channel/bank
  balance). Also more bytes in flight per SM in the skinny builds (moe_feed §TL;DR: only 3-5 round trips in flight
  at bs1-8). rfeed tried stage count (NS4) only.
- **Caveat; check first:** the 3.84-4.05 probe may include launch/route time. If it does, the pure feed is already
  near 4.4 and L2 merges into L1.
- **Gain:** +5% to +15% MoE (MODELED range, depends on the caveat).
- **Legality:** legal (lossless permutation in prepare; same bytes).
- **Cost to test:** (1) no-GPU: read the aa9d638b probe source and log to see if the rate includes fixed cost.
  (2) No-GPU: Little's-law in-flight bytes per SM for each build (slots × stage bytes vs 4.4 TB/s × ~1.3 µs
  loaded latency ÷ 132 ≈ 43 KB). (3) Then one judge-style probe: touched-expert pattern, relaid vs current.

### L3. Attention sliding: change the phase structure (target ≈ 3.5 µs per sliding shape)
- **Evidence:** §4.2. The fixed 4.7 / 7.0 µs intercepts are three serialized phases: dependent index → KV DRAM
  chain, post-landing compute, split merge. Every reshuffle *within* that structure lost (§6).
- **What's new vs tried:** a single-phase kernel for sliding (window 2048) with **no split merge**: one CTA (or one
  2-4-CTA cluster with DSMEM reduction) per (request, kv-head). The 2048-key window is read in one pipelined pass,
  and the merge is a DSMEM reduce, not a global-memory round trip with a second wave. Also hi+lo/FP8 Q for the
  dot products if the merge-free path is compute-latency bound. Cluster DSMEM has public precedent: zhebrak uses
  it for the decode residual (+2% CLAIM). FlashInfer/MPK persistent decode do the same with in-kernel task
  handoff.
- **Gain:** +17-20% attention (MODELED, if sliding reaches 3.5 µs). Ceiling +41% (all sliding at floor). Feeds
  decode_layer's attention node.
- **Legality:** legal (exact math, no sparsity; the window is the problem's own definition).
- **Cost to test:** no-GPU: a phase-latency model of the merge-free design (DRAM round trips × ~1 µs + compute
  per key/SM + DSMEM reduce ~0.3 µs), checked against the sd1 7.08 µs breakdown. Then build on the box (sm_120
  can compile clusters/DSMEM) and run one H200 lab.

### L4. MoE bs128/256: overlap dequant + MMA with the stream (pipeline/register restructure)
- **Evidence:** bs256 has ~27 µs of N-dependent stage cost serialized with the stream, an 8-10 µs split-expert
  re-stream, a 5-7 µs B tail and +1 route (MEASURED, 29b/NOTES:75-85). TRT-LLM/CUTLASS mixed-input (wgmma RS
  with batched commit, ping-pong consumers) and TurboMind (async load → dequant → MMA overlap) are the reference
  structures (§8).
- **Gain:** +3.5% (bs256 alone) to ~+5% MoE (ESTIMATED).
- **Legality:** legal.
- **Cost to test:** no-GPU: a SASS issue-slot model of ping-pong vs current at bs256. The build needs wgmma, which
  doesn't run on sm_120, so validation is H200-only. Highest cost of the five.

### L5. decode_layer glue: O1 (`_boundary1` into the pooler K-loop) + O2 (`_route_split` into the MoE prologue)
- **Evidence:** kernel_map_2026-10-29 O1/O2. Measured removed-ideal +2.10% and ≤ +2.3%. These are the only measured
  launch removals left after the megakernel itself was measured slower (D-MEGA).
- **Gain:** +2-4% decode (MEASURED ideals; realistic ~+1.5-3% ESTIMATED).
- **Legality:** legal; O1 needs an okc check on routing ties.
- **Cost to test:** no-GPU: the algebra is already written (O1/O2 rows). Implementation is engineering-heavy.

Not ranked:
- bf16 wider 12-bit coverage + DeepGEMM small-M schedule: +0.8-2.2% bf16 (DEEPINFER). This is the biggest
  rank-per-% opportunity (rank 206, gap 9.1%, 83% of the gap at m ≤ 32, BF16_GAP), but it's incremental. Cheap.
- Process lever: the leaders likely run automated search loops (X posts). Ours are human-designed lanes. Run an
  automated variant sweep over L1/L3 *structures* once they exist, not over knobs.

## 8. Other runtimes (sm_90 survey; prior surveys DEEPINFER_*, NEWCUDA_2, DESIGN_r9_prior-art, PUBLIC_RECIPE_* not redone)

| runtime | structural technique vs ours | published H100/H200 numbers (batch 1-32) | license | maps to us? |
|---|---|---|---|---|
| **MPK / Mirage** (arXiv 2512.22219; OSDI'26) | Whole model → one megakernel: task graph, in-kernel event-driven scheduler (4 scheduler SMs), 32 KB smem pages, cross-task software pipelining (next task's weights load during current task), no kernel barriers | 1.0-1.7× vs SGLang/vLLM at bs1-16 on H100/B200. **Qwen3-30B-A3B MoE ≈ 1.1×.** A reproduction attributes the gain to launch elimination + reaching the weight roofline; L2 activation reuse < 0.65% | Apache-2.0 (verify) | **Principle → L1** (MoE barrier-free handoff, pre-issued weights). Whole-layer megakernel already measured −2.0 µs for us (D-MEGA). Their MoE gain is small. |
| **Hazy "No Bubbles"** (ThunderKittens; hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) | Instruction-interpreter megakernel, paged smem shared across instructions, next instruction's weight loads start before the current one ends, counter-based sync | Llama-1B bs1: 78% of H100 BW, > 1.5× SGLang. HN: "for regular models… a few percent" | MIT (verify) | **Principle → L1/L3** (counters instead of barriers). Their gain is largest where kernels are tiny. Our sliding attention and MoE ramp are exactly that. |
| **TRT-LLM** PR #13476 (2026-06-25) Marlin NVFP4 W4A16 MoE + Linear on SM 9.x; MoE perf guide; TRT #12451 / FlashInfer d454492 SM90 MXFP4×BF16 CUTLASS MoE (LDSM + interleaved-LUT dequant) | In-register FP4→BF16; wgmma mixed-input with batched commit; ping-pong | FlashInfer SM90 MXFP4 MoE on H200 (h4096, i2048, 256 experts, top-6): 193 / 532 / 1207 µs at batch 4/16/64. My estimate ≈ 1.9 TB/s effective at batch 16, so **we are already ~2× faster per byte** at small batch | Apache-2.0 | **→ L4 only** (bs128/256 compute overlap). Not a small-batch lead: our L11 dequant is leaner than the LUT. |
| **llama.cpp** PR #18958 / b8579 (mul_mat_vec_q_moe, bs ≤ 8), #20831 dynamic nwarps | Grid (rows/rpb, experts), warp per 2 rows, warp-only reduction, no smem sync | No H100 numbers | MIT | Structure ≈ our TINY path. Its speed comes from Q8_1 activations + dp4a, which is **illegal** for us (activations stay BF16). No lead. |
| **vLLM Machete** (#7174/#7701) / MoE Marlin | CUTLASS wgmma mixed input, stream-K | Author: Marlin wins at M ≤ 64; Machete weak below batch 32 ("systemic overheads… TMA descriptor init… stream-K") | Apache-2.0 | No lead at our sizes (r9 prior-art: Marlin ≈ ours at small M). |
| **TurboMind** (LMDeploy, arXiv 2508.15601) | Scan-built per-expert ranges → grouped GEMM; offline tensor-core layout; async load / dequant / MMA overlap | No batch-1-32 MoE H100 numbers found | Apache-2.0 | ≈ ours (offline layout already done); overlap → L4. |
| **Together megakernel** (together.ai/blog/inside-the-together-ai-kernels-team) | Whole-model megakernel (Llama-3.2-1B) | Time to first 64 tokens: 281 ms on B200 → 77 ms on H100 | n/a (blog) | Same principle as MPK/Hazy. |
| **TaxBreak** (arXiv 2603.12465) | Overhead decomposition | H200 MoE decode: fused kernels 1.5-1.7× isolated; MoE is host/launch-bound with 8-11× the launches of dense | paper | Supports L1/L5 (fixed costs dominate MoE decode). |
| **TileLang fusedmoe**, Triton-distributed | Single-kernel gate/up/SiLU/down example; comm-overlap kernels | Only dispatch/combine µs (437/355 µs, not comparable) | MIT / MIT | No lead; Triton-distributed is multi-GPU comm (n/a). |
| Not covered this round | ScatterMoE / MegaBlocks (training-oriented), Liger (training), SGLang latest, CUTLASS grouped w4a16, Fireworks/Baseten (no kernel detail found) | — | — | — |

**Folded into §7 (best 2-3):**
1. **MPK/Hazy counter-driven, barrier-free task handoff with pre-issued weight loads** → L1 (MoE fixed cost)
   and L3 (attention sliding as a merge-free single phase). This is the one structural idea the fastest public
   runtimes share that our kernels don't. Our kernels still go through grid barriers / second waves on the
   critical path. Caveat: as a *whole-layer* megakernel it already lost for us (D-MEGA −2.0 µs). Apply it *inside*
   the MoE and attention kernels, not as one layer kernel.
2. **TRT-LLM/CUTLASS mixed-input wgmma with batched commit + ping-pong** (TurboMind does the same) → L4
   (bs128/256).
3. **Contiguous-copy streaming discipline** → L2. None of the runtimes publish a scattered-expert feed number
   better than ours. The 4.4 TB/s target comes from our own judge probe, not from a runtime. TRT-LLM's guide and
   TaxBreak confirm that at small batch, fixed costs, not math, are what's left.

Honest note: **no surveyed runtime beats our MoE or sliding attention at batch 1-32 on published numbers.** The
judge's SGLang baseline uses Marlin-class kernels, and we are already 2.3× SGLang. The runtimes help with
*structure* (L1/L3/L4), not with a drop-in kernel.

## 9. Open questions / cheap CPU tests (do these first)

1. Does the aa9d638b touched-expert rate (3.84-4.05 TB/s) include launch/route? This decides whether L2 is
   separate from L1. Read the probe source and log; no GPU needed.
2. Recompute touched bytes per scored shape from the reference generator + skewed routing. This confirms the
   1.33× "busiest GPU vs floor expectation" factor (§4.1) on CPU.
3. hard5 critical-path inventory at d1/v8 (L1 step 1).
4. Merge-free sliding attention phase model vs the sd1 7.08 µs breakdown (L3 step 1).
5. If a judge H200 slot opens (price blocker still standing): one stage-timer lab for MoE d1/v8/d32 and one
   for attention sd1.

Sources: live board (05:35 CET); `problems/moe_w4a16/reference.py:125-136`; `dev/kb/infra.md:145`;
`dev/kb/moe_w4a16.md:138,181`; `dev/kl_probe/moe_feed_2026-10-27.md`; `dev/research/ROOFLINE_moe_attn_2026-10-28.md`;
`dev/research/kernel_map_2026-10-29.md` §5; `dev/kb/decode_layer.md:98-99,148,325`;
`problems/moe_w4a16/rfeed/HANDOFF.md`; GROKBOT_answer 29b/29d; DEEPINFER_deepseek; NEWCUDA_2; DESIGN_r9_prior-art;
URLs in §8.
