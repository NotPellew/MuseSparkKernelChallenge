# Kimi: decode-layer ideas from the visuals and three public repos (2026-10-31)

Labels: **M** = MEASURED at the cited file/row; **C** = CLAIMED estimate, including derived score math. `M:model` means `dev/research/visuals/data/model.json`, stack10 `shapes[tag].files.stack10`. Times are rule-A exclusive µs unless called node duration, judge median, or idle. Score uses the judge-profile load formula verified below, not a promise of judge gain.

**Serving / nearby applicability (C):** every idea is a general kernel mechanism, not a seed or hidden-target specialization. Ideas 1 and 4 apply to the same WGS math at every T>16, including serving buckets; idea 2 applies to T≤16 small batches and retains the existing large-T path; ideas 3, 8 and 9 require T±8/16 and serving-bucket checks rather than exact-T-only adoption; idea 5 works for every full-attention context; idea 6 requires in-layer validation at neighboring token counts; idea 7 preserves canonical routes and keeps the T>256 fallback. Each must help the real SGLang decode path, not merely a scored shape.

**Falsifier protocol (C):** every H200 proposal inherits `h200/spec/RUN_TEMPLATE.md`: sealed md5 prereg, renamed A/A and balanced fresh-process blocks, new results dir, warm-up and per-side `[path]` gate, P4 clock validation, and unprofiled graph timing. A separate interleaved nsys pass on both arms feeds a per-kernel **time-moved** ledger. Correctness compares outcome sets/rates against A/A, never bit identity; ncu durations or PC shares are never used as time.

## 1. Ranked ideas

| # | Idea | Exact time attacked (M) | CLAIMED decode gain | Effort / risk (C) |
|---|---|---|---|---|
| 1 | Port alygg77 **KPERM3** into WGS MoE | MoE 88.128–90.656 (d32), 130.816–144.000 (v16), 195.825–198.768 (v32) | **+1.25%** | 0.5–1 d / medium-low |
| 2 | Small-M MoE: double-buffer unit epilogues, no extra warps | Consumer structure 5.98 / 8.26 / 9.39 at T1/8/16; MoE 22.128 / 56.016 / 78.256 sliding | **+1.0–2.1%** | 2–3 d / high |
| 3 | Port alygg77 large-T graft boundary + packed route | v32 glue 9.536 + 6.304 + 8.400; v16 5.376 + 5.040 + 5.760 | **+0.4–0.8%** | 1–1.5 d / medium |
| 4 | Pair same-expert chunks inside one WGS CTA; share each KPERM stage | Split-expert re-read/dequant in v16/v32 MoE above | **+0.6–1.2%** | 2–3 d / high |
| 5 | Parallel multi-CTA tree merge for full attention | Full attention 11.008 (d1f), 14.672 (v1f), 89.105–194.752 (other full) | **+0.3–0.6%** | 1.5–2 d / medium-high |
| 6 | Port NathenFernandes small-m routes into our fused epilogues | o 5.280/5.376 (v1); pooler 17.344/17.264 (v1), 18.128/18.240 (d16) | **+0.41%** | 1–1.5 d / medium |
| 7 | Join-free token bitmasks for MoE routing tables | `route()` rebuild 1.8–2.8 per MoE launch | **+0.26–0.47%** | 1 d / medium |
| 8 | Selective, per-edge PDL at T128/256 (not blanket PDL) | Idle 3.488/3.616 (v16 s/f), 3.184/3.392 (v32 s/f) | **+0.1–0.3%** (0.73 ceiling) | 0.5–1 d / medium |
| 9 | Test alygg77’s exact cuBLASLt pins missing from stack10 | v16/v32 qkv/o/pooler-router/unpooler GEMMs | **+0.1–0.2%** | 0.5 d / low-medium |

### 1. KPERM3: lossless scale-sharing re-layout

- **Mechanism:** Permute K inside each 256-K WGS stage so scale block `4t+j` serves step j of all four load groups. Load one 8-byte scale pair set per stage and build it once; also permute phase-A x rows and phase-B inter layout to preserve math. alygg77 `kernels/muse_decode_layer.py:5877-5885, 6851-6897`.
- **Evidence:** Our loop reloads scales per four-step group (`cand_stack10.py:8344-8353`) and `_wgs_copy` has no K permutation (`:9437-9452`). alygg77 measures 20.12→18.44 instructions/word and local MoE savings 2.05 / 3.01 / 5.92 µs at d32/v16/v32 (`docs/H200_MEASURED_FACTS.md:111-116`).
- **C math:** assuming those savings transfer to both layer types, `2×(2.05×0.084768 + 3.01×0.060974 + 5.92×0.045055) = +1.248%`.
- **Physics / why not closed:** This cuts real consumer instructions and scale LDS, not DRAM precision or jobs. WGS read-flush decomposition has 7.5–16.4 µs exposed math (`dev/kb/moe_w4a16.md:392`). Our WGSSC2 already reduces scale construction but does not share across four groups. KPERM2’s 32-byte spill is avoided by KPERM3’s one 8-byte load.
- **Cheapest falsifier:** CPU mapping check is DONE (M): all 256 columns are a permutation and every `(lg,j,t)` maps to scale block `4t+j`. Next: nvcc-13 preflight `--jobs 1` (10 min C), require no spills and exact round trip; H200 paired cold-L2 A/B, ≥4 pads, 25 min C. Kill on any wrong output, spill, or no A/A-corrected win.
- **Legality:** Lossless weight-only `prepare()` permutation; BF16/NVFP4 storage precision and all timed math semantics preserved. Apache-2.0 attribution required.

### 2. Small-M MoE: overlap independent units instead of deepening the ring

- **Mechanism:** Keep two job/unit lanes’ partials live. At a unit boundary, existing compute warps rotate one warp to the previous unit’s epilogue while the rest start the next unit; the helper continues TMA. This is job-level double buffering, not more warps, deeper weight rings, or async slot release.
- **M attack:** read-only-flush structure (`V2f−V3`) is 5.98 / 8.26 / 9.39 µs at bs1/8/16, while consumer wait-on-weights is only 6.5–7.7% (`dev/kb/moe_w4a16.md:384`). Model MoE sliding times are 22.128 / 56.016 / 78.256 µs.
- **C math:** recovering 1.5 / 2.5 / 3.0 µs at T1/8/16 on both layers gives `2×(1.5×0.231830 + 2.5×0.154303 + 3.0×0.109459) = +2.124%`; claim a wider **1.0–2.1%** because the schedule is unproven.
- **Physics / KB distinction:** The limit is consumer cadence and unit-end MIO/epilogue work, not feed. NW=16 added warps and lost; NS4/5 lengthened tails; K2 async release lost; helper-lite nevertheless saved 2.70–2.80 µs at bs16 (`dev/kb/moe_w4a16.md:310, 386, 391, 397`). This proposal removes the boundary without adding those resources.
- **Falsifier:** Stamp previous-unit epilogue, next-unit first MMA, and CTA exit on MID; 15 min H200 C. Then one MID prototype, 30 min C: kill if <1 µs saved at bs16, any spill/race, or ptxas rescheduling swamps the feature. Include a feature-off codegen twin.
- **Legality:** Same experts, reduction order where required, BF16 activations, FP32 accumulation, all work inside the timed launch.

### 3. Large-T graft glue: better kernels first, fusion only if free

- **Mechanism:** At T128/256, substitute alygg77’s Gluon row-boundary/preload kernels and two-program packed top-k + pre-expert-norm route (`muse_decode_layer.py:11785-11889`). These are independent ports; no cross-kernel wait is added.
- **M attack:** stack10 v32s has `_boundary1` 9.536, `_route` 6.304, `_boundary2` 8.400 = **24.240 µs**; alygg77’s measured v32s budget has **18.4 µs** glue (`docs/H200_MEASURED_FACTS.md:75`). Their judge is faster on both v32 shapes, but cross-run noise prevents treating all of that as causal.
- **C math:** the 5.84-µs v32 budget gap on both layers is `2×5.84×0.045055 = +0.526%`; with a possible v16 gain, claim **0.4–0.8%**, not the whole shape delta.
- **Physics / KB distinction:** Better lane mapping, vectorized accesses, early invariant loads, and packed top-k remove instructions/round trips without a grid barrier. Our multi-CTA glue experiment was at T≤32 and lost; GLUELT was a different tuning sweep. This is a large-T kernel replacement, not another last-CTA fold.
- **Falsifier:** Compile the Gluon/Triton pieces locally; then independent H200 A/Bs for boundary1, route, boundary2, 20–25 min C. Require reference checks and no regression at T128/256; kill any piece that merely moves time into neighbours.
- **Legality:** Same launches’ work and precision; no caching or input-dependent host branch. Preserve Gluon’s documented reduction order where the tolerance needs it. Apache-2.0 attribution.

### 4. Same-expert chunk pairing inside one WGS CTA (A2)

- **Mechanism:** When two chunks of one expert are already assigned to one CTA, issue one KPERM weight stage, decode once, and drive two token-chunk accumulators/xB streams. Keep the existing static job positions; do not globally interleave experts or use cluster lockstep.
- **M attack:** A split expert’s extra read costs 7.41±0.90 µs at bs256, ~90% from DRAM (`dev/kb/moe_w4a16.md:359`); WGS math is 7.8–16.4 µs and structure 11.4–24.8 µs (`:392`). The visuals show 130.816–198.768 µs MoE at v16/v32.
- **C math:** saving 2–4 µs at v16 and 4–8 µs at v32 on both layers gives `2×(0.060974×(2..4) + 0.045055×(4..8)) = +0.605–1.209%`.
- **Physics / KB distinction:** This removes both repeated bytes and repeated decode while preserving the schedule that prior global reorders disrupted. M-REREAD-SONNET lost with a new position table and phase-A schedule; cluster multicast pays lockstep and was rejected for this deadline. Local pairing changes neither.
- **Falsifier:** CPU replay of real routes first: kill if eligible local pairings cover <2 extra reads at v16 or <4 at v32. Then one paired-chunk H200 prototype, 30–45 min C, with unchanged non-paired jobs as a control.
- **Legality:** Exact same weights and expert outputs; only reuse of a stage within the same timed kernel. No routing or precision change.

### 5. Full-attention parallel merge tree

- **Mechanism:** Merge split-KV partials in a balanced multi-CTA tree (fan-in 2–4), distributing addresses and atomic traffic, then run the existing gate epilogue once. Start at d1f/v1f; extend to flat q8 only if the same tree wins there.
- **M attack:** d1f/v1f attention is 11.008/14.672 vs 5.654 achievable floor; one-request full has three post-merge L2 round trips and staggered 8-MB atomics (`alygg77 docs/H200_MEASURED_FACTS.md:79-80`). Full q8 has ~8.2–8.3 µs merge/finalize (`dev/kb/attention_decode.md:196-203`).
- **C math:** savings of 1.5 (d1f), 2 (v1f), 2 (d16f,d32f), 3 (v16f,v32f) µs give **+0.352%** using each full shape’s own coefficient; claim **0.3–0.6%**.
- **Physics / KB distinction:** Same-address `red.v4.f32` costs ~17 ns and single-CTA/cluster merges serialize. Single-CTA and one-cluster merges lost; dynamic pair balancing did not change SM finish time. A parallel multi-CTA tree is explicitly unmeasured in both reports.
- **Falsifier:** Two-level d1f/v1f prototype, 20–30 min H200 C. Kill unless merge/finalize drops ≥30% and whole-layer time improves; validate every key and the adaptive error bounds.
- **Legality:** Attends to every key. Only FP32 reduction ordering changes, subject to existing tolerances; no sparse attention.

### 6. NathenFernandes small-m routes, preserving our fused epilogues

- **Mechanism:** Port the mainloop geometries, not the dispatch: final v18 has qkv1/pooler1/o8 (`submission.py:7140-7148`); earlier bundle routes include pooler16 (`:5747`). Graft O1/RR and pooler+router epilogues back onto them.
- **M attack / external wins:** alygg77 measures o-m8 −0.379 µs, pooler-m8 −0.601, pooler-m16 −0.468 (`docs/H200_MEASURED_FACTS.md:127`). Our v18 trim kept only qkv128, o65–224, o256, unpooler128/256, and pooler FP32-out plans (`cand_stack10.py:15541-15556`).
- **C math:** `2×(0.379×0.154303 + 0.601×0.154303 + 0.468×0.109459) = +0.405%`.
- **Physics / KB distinction:** These are specific register/direct and decodediet schedules, not rejected m32w, wide-WGMMA, short-K lskc, or large-M 12-bit routes. Compatibility cost is the epilogue, which is why a whole-route score comparison is insufficient.
- **Falsifier:** Component A/B first, then in-layer with O1 and RR forced both on/off; 20–30 min H200 C. Kill if any route saves <0.2 µs in-layer or misses the prepare budget.
- **Legality:** MIT attribution; lossless weights and BF16 activations unchanged.

### 7. Join-free token bitmasks for MoE route tables

- **Mechanism:** Producers emit per-expert token bitmasks with fire-and-forget `red.global.or`; each MoE CTA derives counts/offsets/jobs/positions by popc/scan, eliminating count+plan+position passes without a producer join.
- **M attack:** `route()` is 1.8–2.8 µs in-layer; count+plan+positions are 1.02–1.79 µs of standalone upper-bound stamps (`dev/research/plans/ideas2_3_T3_subA_opus_2026-10-31.md:55-62`).
- **C math:** the referenced design’s estimate is **+0.26–0.47%**; free-producer ceiling +0.45–0.72%.
- **Physics / KB distinction:** Keeps the mandatory dependent L2 read but removes redundant arithmetic. NP2G moved top-8 into MoE and lost; this moves only table work out and adds no tail join. A CPU replica already matched canonical tables on 3,440 routings (`same plan:116-124`).
- **Falsifier:** MoE-only precomputed-table oracle, 25 min H200 C. Kill if oracle saves <0.5 µs at every T or mask version <0.3 µs where oracle passes.
- **Legality:** Masks are zeroed and rebuilt in the same timed call; canonical ordering, no data-derived host branch, no cross-call cache.

### 8. Selective per-edge PDL at T128/256

- **Mechanism:** Enable PDL only on measured light successor edges (initially attention→o and unpooler→boundary2), with immutable weight prologue only; keep pooler and cooperative MoE launches plain.
- **M attack:** internal gaps are 0.224–0.720 µs; totals are v16s/f 3.488/3.616 and v32s/f 3.184/3.392. Every replay remains one stream (`M:model`).
- **C math:** recovering all four totals gives **+0.729%** (`2×(3.552×0.060974 + 3.288×0.045055)`); prior losses make **0.1–0.3%** the honest claim.
- **Physics / KB distinction:** Blanket PDLX was noise, T256 lost ~1%, and pooler PDL costs 4–9 µs. This is a different, edge-specific experiment using the new gaps; it does not assume PDL wait is recoverable work.
- **Falsifier:** One edge per arm with nsys and whole-layer timing, 20 min H200 C. Kill on moved time, any shape loss, or no gap reduction. Do not sweep the whole chain again.
- **Legality:** All work remains in captured kernels; no host branch on values.

### 9. Exact cuBLASLt pins from alygg77

- **Mechanism:** Check their qkv128/256, o128/256, pr128/256, un128/256 descriptors (`muse_decode_layer.py:11973-11986`) against stack10’s current plans and adopt only missing winners.
- **M attack:** Their in-layer best-five picks saved 1.97–2.16 µs at v32s and 2.8–3.4 at v32f on an earlier base (`docs/H200_MEASURED_FACTS.md:82`). Our corresponding dense kernels remain 13.808–31.072 µs.
- **C math:** v32 alone is roughly `2.0×0.033428 + 3.1×0.011627 = +0.103%`; with v16, claim **0.1–0.2%**.
- **Physics / KB distinction:** These are concrete descriptors absent from our table, not another generic stream-K/CUTLASS search. Our G-1 broad sweep found little, so only exact pin A/B is justified.
- **Falsifier:** `cublasLtMatmulAlgoCheck` then paired in-layer A/B, 15–20 min H200 C. Stop at the first neutral pin.
- **Legality:** Shape/config-only prepare selection, identical precision and math.

## 2. Every slow kernel / wait: cut, reorder, or glue verdict

All entries in the first two columns are **M:model**, with shape tags so the exact row is unambiguous. “Practical floor” is the measured stream/no-op arm, not the nominal 4.8-TB/s floor. Verdicts are my C judgment from the cited evidence.

| Kernel / phase / wait | MEASURED time and floor | Why slow; verdict |
|---|---|---|
| qkv, T1–32 | 9.824–11.360; nominal 7.864, practical 9.646 | Near practical stream plus fixed startup/tail. **CUT only residual fixed cost; no REORDER/GLUE.** QKSW/QKSK and more CTAs are closed. |
| qkv, T128/256 | 13.808/13.856 and 18.160/18.144; nominal 7.864/9.771 | Large-M tensor work plus launch/epilogue. **CUT via exact pin if it wins; no glue.** Do not repeat split-K. |
| sliding attention, T1/T8 | 4.992/8.064; nominal 0.109, practical 0.664 | Single-tile dependent QK→softmax→PV chain plus merge, not bandwidth. **CUT tile chain; GLUE only a proven parallel merge; no more split counts.** |
| sliding attention, T16/T32 | 7.840/10.128; nominal 1.617/3.233 | More independent requests but same tile/finalize latency. **CUT finalize/tile work; do not co-run a GEMM.** |
| sliding attention, T128/256 | 11.616/15.008; nominal 1.617/3.233 | q8 consumer work and merge. **CUT consumer/finalize; side-stream pooler is measured slower.** |
| full attention, T1/T8 | 11.008/14.672; nominal 4.267, practical 5.654 | Dependent DRAM reads plus post-merge L2/atomic chain. **GLUE/REORDER into parallel merge tree; wave balancing alone is closed.** |
| full attention, T16/T32 q1 | 89.105/170.321; nominal 63.147/126.293, d32 practical 137.206 | Paged-KV stream plus slowest-CTA/final tail. **CUT tail and merge; dynamic length queues and page sorting are closed.** |
| full attention, T128/256 q8 | 102.720/194.752; same nominal, practical 69.573/137.206 | Consumer exp/QK/PV work plus ~8-µs finalize and SM throughput. **CUT consumer/merge; dynamic pair split does not help.** |
| o, T1–32 | 3.632–5.376; nominal 3.495, practical 4.765 | Mostly near practical stream; fixed epilogue at small T. **Keep O1 GLUE at T≤8; otherwise little to cut.** |
| o, T128/256 | 6.528/6.896 and 8.784/8.608; nominal 3.495/4.343 | Tensor mainloop plus store/epilogue. **CUT by exact plan; no measured ≥2-µs pre-wait window for prestage.** |
| pooler+router, T1/8/16 | 16.928–18.240; nominal 15.729, practical 18.193 | At practical stream; routing tail already spread. **CUT only with a better mainloop (Nathen candidate); do not split.** |
| pooler and router, d32 | 14.416/14.432 + 4.896/4.912; nominal 13.981 + 1.748 | Separate launches are already faster than the fused MT=2 form by 1.1–1.5 µs. **Keep separate; do not GLUE blindly.** |
| pooler+router, T128/256 | 24.096–31.072; nominal 15.729/18.457 | Tensor-bound large GEMM, not a candidate for 12-bit decode. **CUT with exact Lt pin only.** |
| `_route_split`, d32 | 3.856/3.952; nominal 0.219 | Top-8 + pre-expert norm latency chain. **CUT via cheaper selection/mask table; no last-arriver serialization.** |
| `_route`, T128/256 | 5.040–6.336; nominal 0.874/1.748 | Two reductions plus eight selection rounds. **REPLACE with packed two-program graft route; possible later GLUE.** |
| MoE, T1 | 22.128/28.672; nominal 11.797/17.695 | Consumer structure 5.98 µs and route-dependent touched experts. **CUT consumer/unit boundaries; no feed prefetch.** |
| MoE, T8 | 56.016/69.680; nominal 41.288/53.084 | Consumer structure 8.26 µs. **CUT via independent-unit overlap; deeper rings are closed.** |
| MoE, T16 | 78.256/57.776; nominal 58.982/41.288 | Consumer/co-bound; split-expert routing differs by layer. **CUT consumer path, not another WGS threshold.** |
| MoE, T32 | 90.656/88.128; nominal 58.982 | WGS scale decode, unit-end release/fixup and final. **CUT with KPERM3; then unit-end restructuring.** |
| MoE, T128/256 | 130.816–198.768; nominal 94.372–129.761 | WGS math, split re-reads, unit ends/final. **CUT with KPERM3 and local same-expert pairing; no global reorder.** |
| unpooler, T1/T8 | 3.584–3.920; nominal 1.748, practical 2.751 | Small 8.4-MB stream and fixed launch/epilogue. **Little to cut; combine already overlaps. No last-CTA fold.** |
| unpooler, T16/T32 | 13.568–13.680; nominal 13.981, practical 16.268 | Already below nominal and practical stream floors. **STOP: no meaningful cut/reorder/glue.** |
| unpooler, T128/256 | 20.832–24.928; nominal 13.981/17.371 | Large-M tensor/store-bound. **CUT only exact plan; no in-register 12-bit decode.** |
| `_boundary1`, T9–32 | 4.400–4.784; nominal 0.164–0.219 | Two reductions + L2/PDL latency. O1 covers only T≤8. **Do not last-CTA fold; only a no-grid-wait two-accumulator redesign could glue.** |
| `_boundary1`, T128/256 | 5.376–9.536; nominal 0.874/1.748 | Row reductions and full-width passes. **REPLACE with graft row kernel; not more tokens per program.** |
| `_boundary2`, T1–32 | 4.272–4.960; nominal 0.020–0.164 | Two reductions/store drain, not byte bandwidth. **Do not serialize into one CTA; keep distributed output.** |
| `_boundary2`, T128/256 | 5.760–8.416; nominal 0.874/1.748 | Same work at larger T. **REPLACE with graft row kernel; fusion needs a multi-CTA finish, not last arriver.** |
| PDL pre-wait windows, T≤32 | 0–4.752 per kernel; idle total 0 | This is early residency/prologue, not GPU idle; rule A charges overlap to predecessor. **Do not “recover” the wait; only whole-layer trigger changes count.** |
| Inter-kernel gaps, T128/256 | 3.184–3.616 per shape; internal 0.224–0.720 | PDL is off; each ordinary launch pays front-end latency. **Selective REORDER/PDL experiment only; blanket PDLX already failed.** |
| Graph head / host | head 3.232–3.760; minimum enqueue lead 76.730 | Judge subtracts ~4-µs replay overhead; host is never the bottleneck. **No host optimization.** |

## 3. Repo comparison and “kernel gluing” inventory

### 3.1 Per-shape judge comparison (M, different jobs/nodes; not causal)

Our times are stack10 job `b51f1ab584ea41e1` in `M:model`; alygg77 times are `results.json` job `a61afb9687f14eff`. Current board baselines in the brief are 2.1347x and 2.2058x; the model’s older check reads 2.1437x. Do not add these deltas into any claim.

| shape | stack10 µs | alygg77 µs | alygg−ours | shape | stack10 µs | alygg77 µs | alygg−ours |
|---|---:|---:|---:|---|---:|---:|---:|
| d1s | 70.147 | 69.332 | −0.815 | d1f | 76.909 | 74.427 | −2.482 |
| d16s | 130.114 | 129.354 | −0.760 | d16f | 215.947 | 203.962 | −11.985 |
| d32s | 156.223 | 149.129 | −7.094 | d32f | 312.743 | 304.338 | −8.405 |
| v1s | 105.458 | 110.125 | **+4.667** | v1f | 115.357 | 117.160 | **+1.803** |
| v16s | 252.506 | 244.169 | −8.337 | v16f | 333.241 | 327.809 | −5.432 |
| v32s | 325.625 | 303.850 | −21.775 | v32f | 497.272 | 464.097 | −33.175 |

Interpretation (C): KPERM3 addresses only WGS loads, so it cannot explain d16f. Their FP32 router is a plausible reason we win v1, not a port target. Their v32 budget suggests MoE + glue, while judge/layout noise is large enough that the remaining deltas need same-process profiles.

### 3.2 What each repo actually adds

| Source / technique | stack10 status and action |
|---|---|
| vjeux f35a41e vs 3fa2f6b | **M:** git diff is 689 insertions/4,407 deletions across the three files; added/changed lines are cleanup, docs, host safety/refactors. No new KPERM, fusion, launch order, or faster config found. **Stop mining it for speed.** |
| alygg77 KPERM3 | **Missing; idea 1.** Their code and our code share the older WGS loop, but ours has no `_kperm_*` functions. |
| alygg77 exact-FP32 router interleaved with pooler (`:13229-13469`) | **Missing but do not pursue for speed.** It is more exact at T≤8, reaches only board parity in their local tests, and we already win v1. |
| alygg77 graft row boundaries + packed route | **Missing; idea 3.** Independent kernel substitutions at T128/256 are lower risk than a new fusion. |
| alygg77 cuBLASLt descriptors | **Needs exact comparison; idea 9.** Do not rerun a generic sweep. |
| alygg77 attention | **M:** 3,579 of their 3,582 ATT7 CUDA lines match inside stack10’s larger, hardened source. There is no missing attention algorithm to explain d16f/v32f. |
| alygg77 split-readback NOFENCE | **Do not port.** Their own decode result is no gain / d32f loss; our fence audit is different. |
| Nathen v18 large-T qkv128, o65–224/o256, un128/256, pooler FP32-out | **Already present** in the np2/v18 section and visible as `qb_kernel`, `ol_projection`, `rl_early_projection`, and nvjet rows. |
| Nathen small-m qkv1/pooler1/o8 and earlier pooler16 | **Omitted by our dependency trim; idea 6.** m32w, wide WGMMA, large-M 12-bit, and rejected bundle routes stay out. |
| Nathen “bundle” routes | Mostly route packaging, not whole-layer kernel fusion. **No additional gluing to port** beyond the specific mainloops above. |

### 3.3 Concrete kernel-gluing techniques

| Technique | Already in stack10? | µs it attacks (M) |
|---|---|---|
| Fused attention QK-norm + RoPE + FP8 cache + split-KV + merge + gate | **Have it** | attention 4.992–194.752 |
| PDL pre-wait weight stages / launch overlap (not true fusion) | **Have at T≤32; selective revisit at large T (idea 8)** | large-T idle 3.184–3.616; no small-T idle |
| Fused BF16 pooler + router | **Have at T≤16 and v1; d32 deliberately separate** | pooler+router 16.928–18.240 |
| RR top-8 + pre-expert norm in fused pooler/router | **Have at T≤16** | avoids standalone `_route_split` there |
| O1 two-accumulator removal of `_boundary1` | **Have at T≤8; do not blindly extend** | small-T `_boundary1` is absent; T9–32 costs 4.400–4.784 |
| One persistent MoE for routing + phase A + SwiGLU + phase B + final | **Have it** | MoE 22.128–198.768 |
| alygg77 exact-FP32 router interleaved in pooler | **Missing, but slower / parity** | v1 pooler+router 17.264–17.344; not a target |
| alygg77 GLE deferred boundary at T1 | **Superseded by our more general O1** | no new target |
| alygg77 packed two-program route (norm + top-k in one launch) | **Missing at large T; idea 3** | `_route` 5.040–6.336 |
| Generic last-arriver MoE/glue folds | **Tested and rejected; stop** | would attack `_boundary2` 4.272–8.416 but serializes 8192-column output |

## 4. Wild ideas (worth a cheap falsifier only)

| Wild direction | Why it might work / kill test | Legality |
|---|---|---|
| Whole-layer persistent kernel, one more time | Only revisit if an in-kernel full-row handoff beats PDL by ≥0.5 µs and weight pre-staging survives. Current handoff is slower and megakernel partitions are ~board speed. **CPU/PTX design review first; no box without that proof.** | Legal if all work stays timed and no spin without cooperative residency. |
| Run-length bulk-TMA KV gather + LDG fallback | Per-row TMA lost 2.1×, but physically contiguous runs may amortize descriptors. Falsify on real page tables: if long runs do not cover most KV bytes, stop. | Every key, same FP8 cache; no sorting cost allowed to overwhelm gain. |
| Six-bit lossless scale-index compression after KPERM/A2 | Bytes drop 2.78%; old 6-bit won only 0.4–0.8% and was rejected for current kernels. Retest only after the consumer is lean enough to be bandwidth-bound. | Lossless prepare encoding; full-kernel win required. |
| Softmax exp2 lookup/interpolation using idle FMA slots | Polynomial exp and packed f16 exp lost, but a small smem LUT has a different pipe signature. Compile + accuracy falsifier first; H200 only if instruction/issue count falls without an LDS bottleneck. | Must stay within existing attention error bounds; no coarser P than allowed. |
| Large-T O1 two-accumulator boundary deletion | Could remove `_boundary1` without a grid wait, but needs custom v18-o and pooler/router epilogues. First prove epilogue cost <1 µs at T128; otherwise stop. | Same FP32 partials and BF16 outputs, no reduced precision. |

## 5. What I would stop doing

- **QKV:** no more stream-K, CTA/warp sweeps, 132-CTA fill, short-K lskc, or generic “bandwidth kernel” work. It is at the practical stream ceiling plus fixed cost.
- **MoE scheduling:** no more whole-unit dynamic tails, static geometry rebalance, global split-expert reorders, deeper rings, extra helper warps, L2 prefetch, or mkw/wsk threshold tweaks.
- **Glue:** no more last-CTA finish, consumer-side boundary recompute, side streams, generic megakernel, or blanket large-T PDL. These serialize or move the same latency.
- **Attention:** no more split-count sweeps, dynamic pair balancing, single-CTA merges, packed f16x2 exp, page sorting, or co-running pooler with verify attention.
- **Dense:** no more CUTLASS builder families, large-M in-register 12-bit decode, or generic cuBLASLt sweeps; only exact missing pins remain.
- **Methodology:** no causal claims from cross-job shape deltas, no warm-L2/eager adoption, no single-layout sub-µs decisions, and no further time mining vjeux f35a41e for nonexistent functional changes.

## 6. The single bet

I would bet on **consumer-side MoE re-architecture as one program**, not another launch/fusion experiment: land KPERM3 first because it is a small, independently falsifiable +1.25% C change; then attack the measured small-M unit boundaries and large-M same-expert re-reads without changing static schedules. Those three mechanisms directly address the dominant MoE rows in every visual and have a combined **C +2.8–4.5%** if they compose (not guaranteed and not additive by assumption). If KPERM3 fails exactness/SASS or loses its A/A-corrected H200 A/B, stop that program and take the large-T graft glue + Nathen small-route package instead.

## Score-math verification (M)

From `M:model` judge medians and `100×weight/(6×L_load)`, the two-shape coefficients are: T1 0.231830, T8 0.154303, T16 0.109459, T32 0.084768, T128 0.060974, T256 0.045055 %/µs; one µs removed from all 12 shapes = **0.686388%**, matching the brief’s 0.232/0.154/0.109/0.085/0.061/0.045 and 0.686 after rounding. Load totals are 4457.285 / 6696.775 / 9440.409 / 12190.158 / 16947.133 / 22935.085 µs for T1/8/16/32/128/256 respectively.
