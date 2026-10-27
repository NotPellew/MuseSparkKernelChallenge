# muse_decode_layer: how the top teams get 1.86–2.10×, and what to test on the H200 (Opus, 2026-10-24)

## Summary (10 lines)
1. The score is the geo-mean over 6 loads of (46·sliding + 16·full) SGLang time over ours. Saving 1 µs on d1-sliding is worth 0.117% of score; on v32-full it's 0.007% (16× less) [V, arithmetic].
2. Our 1.498× (check 3b1b92185e764d92), as an elasticity of the score: MoE ≈ 0.52, projections ≈ 0.30, attention ≈ 0.17, other glue ≈ 0.02. So a 10% faster MoE is worth about +5% of score [I, model §2].
3. Fit over the 93 top-100 teams that post all three sub-boards: decode ≈ e^0.074 · att^0.25 · moe^0.37 · bf16^0.22 (R² 0.73). It predicts us at 1.502, and we got 1.498. Our layer integration is average; our gap is the sub-kernels [V fit, I meaning].
4. The leader, Lurrobert, is at 2.101 (now, not 1.86). Its own sub-boards (att 2.40, MoE 2.35, bf16 1.43) predict 1.99, so it has about +5.7% integration on top. Of our log-gap to #1, ≈ 83% is sub-kernel quality and ≈ 17% is integration [I].
5. Structural model: our layer with leader-level MoE alone reaches about 1.81×, with leader MoE + attention + projections about 2.24×. With the brief's 2.37/2.33/1.45 it's 2.23 (regression: 1.98). A 2.10 entry needs no megakernel and no rule bending [I].
6. Ranking (plausibility × gain): H1 MoE weight-streaming efficiency (+10–25%) > H2 in-layer projections lsk/PDL (+1.5–3%) > H4 glue fusion (+2–4%) > H5 attention verify + SASS diet (+2–4%) > H3 deep PDL weight pre-staging (+2–4%, uncertain) > H7 megakernel (test the bound first).
7. Nothing on the board needs a rule bent to be explained. §5 lists the shortcuts that would fake such scores, so we know what not to do.
8. H200 session (~60 min): T1 MoE ring BW ceiling + ncu stalls; T2 chain-tax microbench (PDL chain vs persistent vs pre-staged); T3 in-layer duel f1b_nw / r3a / r3ab with nsys; T4 T≥128 glue exposure; T5 icache/SASS audit.
9. Builds that fit in a day: freeze lsk + cluster boundaries (already built: cand_r3a2 / cand_r3ab); combine → unpooler-prologue fusion; o / unpooler-slice deep pre-stage; MoE K1 TMA-ring prototype (MoE track).
10. Caveats: we don't know the leaders' per-shape distributions (I scaled uniformly), the in-layer component split is ±10 µs, and the layer's MoE load is lighter than the MoE board's at T ≥ 16 (§2.2).

Labels: **[V]** = read from a file, a profile or the board, or plain arithmetic on those. **[I]** = inferred (model, estimate or reasoning). The model is a scratch script (/tmp/hyp/model.py, not kept); all its inputs are quoted below so it can be redone by hand.

---

## 1. The score, and what one µs is worth

- Score = geo-mean over 6 loads (d1, d16, d32, v1, v16, v32) of S_load / Y_load, with X_load = 46·t_sliding + 16·t_full [V, TASK.md]. T = 1 / 16 / 32 / 8 / 128 / 256.
- Every load counts equally. So 1 µs saved on shape s is worth w_s / (6 · Y_load) of log-score.
- With our 3b1b9 times, the % of score per µs saved is [V, arithmetic]:

| load | Y_load (µs) | sliding | full |
|---|---|---|---|
| d1 | 6535 | **0.117** | 0.041 |
| d16 | 12397 | 0.062 | 0.022 |
| d32 | 15800 | 0.049 | 0.017 |
| v1 | 9302 | **0.082** | 0.029 |
| v16 | 25559 | 0.030 | 0.010 |
| v32 | 37521 | 0.020 | 0.007 |

So µs at T ≤ 8 on sliding layers are the most valuable on the board, and the big verify-full µs the least. Glue and launch work (a fixed few µs per shape) pays mostly at T ≤ 16.

Our per-load ratios (3b1b9): d1 1.661, d16 1.540, d32 1.387, v1 1.733, v16 1.370, v32 1.343, geo 1.498 [V]. The weak loads are d32, v16 and v32; all three are MoE-dominated.

## 2. Where the time goes

### 2.1 SGLang per shape (the reference we're divided by)
SGLang's layer time ≈ attention-board SGLang time + bf16-board SGLang times (qkv+o+pooler+unpooler) + in-layer MoE + glue. To fit d1 exactly, glue G ≈ 25 µs; at T = 8 it's ≈ 42, because the FP32 router (26.4 µs) is longer than the pooler (21.4) and is exposed. With that G, sliding and full give the same inferred MoE time on every load (±5 µs), which is a good consistency check [I]:

| load | SGLang layer s / f | attention s / f | proj P | in-layer MoE (inferred) | MoE board SGLang | ratio |
|---|---|---|---|---|---|---|
| d1 | 172.3 / 182.9 | 20.4 / 31.6 | 49.7 | 77 | 77.2 | 1.00 |
| d16 | 264.2 / 434.0 | 26.9 / 200.9 | 60.2 | 150 | 188.6 | 0.80 |
| d32 | 261.5 / 617.7 | 31.7 / 383.4 | 62.0 | 145 | 205.1 | 0.71 |
| v1 | 255.7 / 272.4 | 22.9 / 36.2 | 49.2 | 143 | 143.4 | 1.00 |
| v16 | 519.8 / 694.0 | 29.3 / 204.9 | 69.6 | 395 | 465.0 | 0.85 |
| v32 | 718.5 / 1083.8 | 34.7 / 388.9 | 85.0 | 579 | 624.5 | 0.93 |

### 2.2 The layer's MoE is lighter than the MoE board's at T ≥ 16
The floors say the same thing independently [I from V]:
- dense bytes are 138 MB at T ≤ 8 and 197 MB at T > 8 (full unpooler);
- one local expert is 28.3 MB of NVFP4 plus scales;
- so the implied distinct local experts are ≈ 2 / 5.7 / 6.8 / 5.7 / 14 / 17 on the layer, vs ≈ 2 / 9 / 12 / 6.3 / 17 / 18 on the MoE board, for T = 1 / 16 / 32 / 8 / 128 / 256.

Two consequences:
1. A MoE-board win at bs 16/32 maps onto the layer with a different expert count.
2. In-layer MoE tuning must use judge-like routing: the A vs A2 sweep on identical synthetic inputs showed T32 at 160 vs 217 µs [V NOTES].

### 2.3 Ours per load
Components averaged per shape as (46·s + 16·f)/62, in µs [I]:
- A = attention-board "ours";
- M = in-layer SGLang MoE ÷ our MoE-board speedup at that bs;
- P = in-layer projections from the check-A stage attribution (T1 50.7 incl. the router join, T32 65.6) and from the profile at T ≥ 128;
- rest = residual. A negative residual shows the ±10 µs noise of the split.

| load | ours | at a uniform 2.10× | needed cut | A | M | P | rest |
|---|---|---|---|---|---|---|---|
| d1 | 105.4 | 83.3 | 21% | 12.5 | 36.5 | 50.7 | 5.7 |
| d16 | 200.0 | 146.6 | 27% | 35.4 | 104.3 | 64.0 | −3.7 |
| d32 | 254.8 | 168.2 | 34% | 61.4 | 118.2 | 65.6 | 9.7 |
| v1 | 150.0 | 123.8 | 18% | 21.8 | 90.3 | 50.0 | −12.1 |
| v16 | 412.2 | 268.8 | 35% | 59.6 | 244.1 | 86.0 | 22.5 |
| v32 | 605.2 | 386.8 | 36% | 98.9 | 358.6 | 102.0 | 45.7 |

Elasticity of the score with respect to each component's time (load-averaged share): MoE 0.52, projections 0.30, attention 0.17, rest 0.02 [I].

**d1-sliding byte budget** [V bytes, I rates]:
- 192 MB has to move. At 4.0 TB/s that's 48 µs; the lab's best one-shot read was 4.46 TB/s.
- We take 103 µs. Roughly:
  - MoE: 57 MB in ≈ 36 µs = 1.6 TB/s, so about 22 µs lost vs 4 TB/s;
  - projections + router: 138 MB in ≈ 50 µs = 2.8 TB/s, about 16 µs lost;
  - attention: latency-bound, ≈ 10 µs for 0.5 MB;
  - norms / boundaries: about 10 µs in total.
- The losses are inside the kernels, more than between them.

**Profile caveat** [V/I]: `okc` profile rows include PDL waits. For example, `_ffn_boundary_kernel` shows 23 µs at T16/32 but 4.8 µs at T1. The 64 MB unpooler at T > 8 is the likely cause: the boundary launches early and waits. Use nsys/ncu on the H200 for real per-kernel times.

## 3. What a 1.86–2.10× entry must change

### 3.1 Empirical: the sub-boards explain the layer board
- Pearson r over the top 100 = 0.85 (actual vs structural prediction). The fit in log space has R² 0.73 over the top 100 and 0.89 over the top 400 [V, board 2026-10-24].
- Elasticities from the fit: MoE 0.37, attention 0.25, bf16 0.22 (top 100). Over the top 400: MoE 0.49, bf16 0.38.
- 33 of the decode top 50 are also in the attention top 50, 33 in the MoE top 50, 16 in the bf16 top 50 [V].
- Residuals (actual vs the fit) for the top: Lurrobert +5.7%, abhishekgahlot2 +4.5%, ajkpersonal +9.0% (but only 4/5/2 sub-board attempts, so its sub-boards are probably stale), accountforgoofystuff −0.2%, colinlikescode −5.9%, **NotPellew ≈ 0%** [V fit, I meaning].
- Top-10 decode teams post MoE 2.04–2.35, attention 1.88–2.46 and bf16 1.22–1.51 [V].
- **No top-40 team is far above its sub-board prediction** (max +9%). A team with a megakernel or a big integration trick would sit well above the line. So the leaders' advantage is sub-kernels plus 0–6% of integration [I].

### 3.2 Structural: put leader sub-kernels into our layer
This scales our per-shape component times by (leader board ÷ our board), uniformly over shapes, with our glue kept [I]:

| scenario | layer geo | d1 | d16 | d32 | v1 | v16 | v32 |
|---|---|---|---|---|---|---|---|
| ours (check 3b1b9) | 1.498 | 1.66 | 1.54 | 1.39 | 1.73 | 1.37 | 1.34 |
| only MoE → 2.349 | 1.807 | 1.87 | 1.86 | 1.64 | 2.16 | 1.70 | 1.67 |
| only attention → 2.399 | 1.590 | | | | | | |
| only projections → 1.425 | 1.668 | | | | | | |
| MoE 2.349 + att 2.399 + proj 1.425 (Lurrobert's boards) | 2.235 | 2.39 | 2.34 | 2.05 | 2.67 | 2.06 | 1.98 |
| best boards (2.726 / 2.349 / 1.508) | 2.317 | | | | | | |
| brief's (2.37 / 2.33 / 1.45) | 2.233 (glue → 0: 2.307) | | | | | | |

Regression for the same three: Lurrobert's subs → 1.99, best subs → 2.08, brief's → 1.98.

**Answer to "how much must come from glue, launch or overlap":**
- With leader-level sub-kernels, 2.10 lies between the regression (≈ 1.98–2.08) and the structural estimate (≈ 2.23).
- So between −6% and +6% of integration on top of the kernels; "our-level" integration roughly suffices.
- A 2.10 entry needs **MoE ≈ 2.3×, attention ≈ 2.4×, bf16 ≈ 1.4× in-layer**, and no exotic structure.
- With our current subs, even glue → 0 gives only ≈ 1.55 (our rest is ≈ 2% of time).
- The "uniform 2.10×" table above shows the cuts: 18–36% per load, mostly MoE at T ≥ 16.

Caveats: the projection terms are model-inflated. "P_in → lsk standalone" predicts +8.5%, but the bf16 track's per-shape lsk deltas (−6 / −3.5 / −2 / −3 µs at T 1/8/16/32) give only +1.7% (R3-1's expectation, ≥ 1.52×). The uniform per-shape scaling is the main uncertainty.

## 4. Technique hypotheses

The rules are the same as the sub-problems' [V TASK.md]:
- weights keep their precision (never store a BF16 weight as FP32);
- FP8 KV;
- queries no coarser than E4M3;
- attend every key;
- graph-safe (no host sync, no allocation or branching on values);
- no caching of input-derived data;
- the router may run as BF16 hi+lo with FP32 accumulation.

### H1. MoE weight-streaming efficiency (TMA / bulk ring, deep bytes in flight, wgmma dequant-once at T ≥ 128, W2 staged before the wait)
- **Mechanism.** Our K1/K2 (mma.sync GEMV style) run at 1.2–2.7 TB/s:
  - they are issue-bound, with ~2.5 KB in flight per warp and ~40% issue utilisation;
  - smscale fits t = a + b/N, i.e. DRAM time and SM time add;
  - L2 prefetch doesn't help [V RESULTS f9f17633, c59ef1f5].
  A producer warp with cp.async.bulk into a 4–6 stage ring (96–160 KB per SM) decouples the bytes from the dequant/MMA issue. At T ≥ 128, a CTA-cooperative dequant-once (or wgmma RS) cuts the issue count per byte. Skew-aware hot-expert splitting balances the few hot experts.
- **Expected per shape.** MoE board 1.58 → 2.0–2.35. Layer: d1 −5..−12 µs, d16 −25..−35, d32 −30..−40, v1 −20..−30, v16 −60..−80, v32 −90..−120. Layer geo **+13% (MoE 2.0) to +21% (MoE 2.35)** from the structural model [I]. Using the regression elasticity 0.37: +9–16%.
- **Evidence.**
  - The MoE leader is the decode leader (Lurrobert 2.349 / 2.101).
  - The MoE fit coefficient is the largest.
  - The MoE research ranks the ring first (projection 1.59 → ~2.08) [V dev/research/moe_opus.md S1–S3].
  - No in-image library does NVFP4×BF16 on SM90 better than this [V same file].
- **Rules.** Fine: weights stay NVFP4; dequantizing in-kernel is allowed.
- **Plausibility: high. Gain: largest.** This is MoE-track work. The layer takes it via a new `_ms_` snapshot, with the BF16 post-expert-norm combine kept (the 04:40 blocker).

### H2. In-layer projections at standalone quality (lsk register-direct split-K + PDL)
- **Mechanism.** Use lsk (W prepacked in mma A-fragment order, global→registers, DSMEM split-K) in place of Triton skinny for qkv/o/pooler/unpooler/router at T ≤ 32, issuing the first W chunks before `griddepcontrol.wait`.
- **Expected.** −6 / −3.5 / −2 / −1.5..−4 µs at T 1/8/16/32, about **+1.7% geo** [V bf16-track per-shape deltas; I sum].
- **Evidence.**
  - bf16 checks 126c2749 and 90e57196: 1.27× standalone vs our in-layer Triton.
  - R3-1 (68e303b0b8714e2c) is running now, with the in-prepare A/B per bucket.
  - The leaders' bf16 is 1.42–1.51, another ~+1–2% if reached in-layer.
- **Rules.** Fine: prepacking is a lossless permutation.
- Lesson already learned: load PDL-predecessor data with volatile/coherent loads after the wait (the hoisted-`__restrict__` bug).
- **Plausibility: high. Gain: small-medium.**

### H3. Deep PDL weight pre-staging across latency-bound stages (the overlap only a whole layer allows)
- **Mechanism.** Weights don't depend on the inputs, so the next GEMV's CTAs, resident on SMs the current stage leaves idle, can stream their **whole W slice** into SMEM/registers before `griddepcontrol.wait`. This needs the predecessor to trigger `launch_dependents` early and to leave smem free. The latency-bound stages are attention at sliding/B1, the boundaries, routing and the combine.
  - On-chip capacity is ≈ 132 × ~200 KB ≈ 26 MB of smem (+ registers).
  - That covers all of o (16.8 MB, 127 KB/SM) during attention, ~10 MB of the pooler during o + boundary, and the 8.4 MB unpooler slice at T ≤ 8 during the combine.
- **Expected.** T1/T8: o 6.3 → ~2 µs, pooler −3..−5, unpooler-slice −2..−3, so −8..−12 µs on d1 and v1 (+1.3–2% geo). T16/32: −3..−6 µs (+0.3–0.6%). Total **+2–4%** [I].
- **Evidence for.** Lab: an extra kernel costs 10.4 µs plain vs 1.2 µs with PDL at grid 66 (co-residency works) [V ab35bbb3].
- **Evidence against.** Side-stream L2 prefetch of o + pooler head during attention *lost* +2..+6 µs on all 12 shapes [V 537aa759]. That's a different mechanism (separate kernel, fork/join, L2 not SMEM), but DRAM contention with attention's latency-critical loads is a shared risk.
- **Rules.** Fine: all inside the timed call; weights only, nothing input-derived is cached.
- **Plausibility: medium. Gain: medium at T ≤ 8, which is the most valuable µs (§1).**

### H4. Glue fusion: fewer launches, norms into neighbours
Sub-items [I unless noted]:
- (a) **Cluster boundaries** (built: patch_r3b / cand_r3ab). Attention boundary, pre-expert RMSNorm and FFN boundary run as 8-CTA clusters per token with DSMEM row sums. Local 5070 Ti: −4..−12 µs per layer at T 1/8/16 [V NOTES]. About +1.5% geo if the H200 gives −4 µs at T ≤ 16.
- (b) **Fold the post-expert combine into the unpooler prologue** (T ≤ 32). K2's epilogue accumulates per-(token, slot) Σz² (fixed order or per-slot slots, no float atomics if determinism matters). The unpooler's k-slice prologue forms y = Σ_slot g · z·(1+w) · rsqrt(Σz²/4096 + eps) for its K range. That removes the combine kernel and one dependent edge (~3–5 µs at T ≤ 32).
  - Note: the MoE track found folding the combine into the *GEMM's last arriver* far slower [V c59ef1f5]. A consumer prologue is a different place to do it, but the risk is related.
- (c) **Fold the pre-expert RMSNorm into K1's prologue.** Each K1 CTA recomputes the 4096-element row ssq (T ≤ 32: ≤ 512 KB of L2 reads in total). That removes `_row_norm_kernel` (2 µs + an edge).
- (d) **Router fused with the pooler as one launch** (N = 4096 + 2×256 hi/lo rows, FP32 accumulate) at T > 8. This removes the fork/join. At T ≤ 8, keep FP32 router inputs: SGLang keeps them FP32 there (§5).
- (e) **T ≥ 128 verify glue.** The profile shows `_routing_kernel` 20.2 µs (v32 full), `_qkv_post_kernel` 6–7, FA3 prepare/combine 4–9, splitKreduce 4. Our "rest" is 22 µs (v16) and 46 µs (v32). Fusing qkv_post into the qkv epilogue and making routing a multi-CTA kernel could give −15..−30 µs, i.e. +1–2% geo.
- **Evidence against.** The moments-based boundary in the o epilogue / pooler prologue lost +17 µs (T1) because of the heavy prologue [V NOTES check 2]. Fusions must stay light.
- **Rules.** Fine, if the bf16 rounding points match SGLang's (as r3b's do).
- **Plausibility: high. Gain: +2–4% together.**

### H5. Attention: native fused verify kernel, full-decode BW, SASS diet
- **Mechanism.**
  - Sliding verify still runs the 3–5-launch FA3 hybrid (19–30 µs). A single-launch fused kernel (QK-norm/RoPE/store/attend/norm-gate) could do ≈ 10 µs.
  - Full verify h128 FA3 runs at ~2.2 TB/s (150 / 290 µs at v16f / v32f). An XQA-style wgmma verify kernel at ~3.4 TB/s would do ≈ 100 / 190 µs.
  - C1 dec is 94–100 KB of SASS and ver 124–125 KB, against a lab cold instruction-fetch cost of +2 µs at 32 KB and +31 µs at 128 KB [V attention_opus §0, RESULTS ca88fb48]. Full decode C1 is already at 3.36–3.46 TB/s vs a 3.7 gather ceiling, so little is left there.
- **Expected.** Sliding verify −10 µs on v1s/v16s/v32s ≈ +0.8 + 0.3 + 0.2%; full verify ≈ +1.2%; SASS diet unknown (0–5 µs per call). About **+2–4% geo** [I]. Leader-level attention (2.40) gives +6% in the structural model.
- **Rules.** FP8 E4M3 queries as FA3; every key attended; no block-skipping.
- **Plausibility: medium (hard kernels; attention-track work). Gain: medium.**

### H6. Horizontal fusion / stream overlap of the few independent pieces
- **Mechanism.** The layer is one dependency chain. The only independent work is:
  - router ∥ pooler (we already do this);
  - the gate rows of qkv (1024 of 2304 rows = 16.8 MB, needed only at the norm-gate) and the KV-cache store, both of which can overlap the latency-bound sliding attention;
  - the unpooler weights, which can stream during the issue-bound MoE (DRAM headroom).
- Best done as heterogeneous CTAs in one launch (attention CTAs + gate-GEMV CTAs) rather than a side stream, which breaks PDL edges.
- **Expected.** −2..−3.5 µs on sliding T ≤ 32 shapes, about +0.8% geo [I].
- **Evidence.**
  - `gate_side` on a side stream was neutral or worse (check 1, Triton) [V NOTES].
  - Unpooler L2 prefetch during MoE: −0.5..−4 µs in-sweep, not confirmed on the judge [V A2].
  - Lurrobert's +5.7% residual means some integration gain exists somewhere [I].
- **Rules.** Fine.
- **Plausibility: medium-low. Gain: small.**

### H7. Persistent whole-layer megakernel (MPK / "no bubbles" style)
- **Mechanism.** One persistent kernel with per-SM task queues and fine-grained dependency counters. It hides every stage ramp (lab: an 8 MB read runs at 2.4 TB/s and 16 MB at 3.0 TB/s, vs 4.2 at 128 MB) and pre-stages the next weights during every latency-bound phase.
- **Upper bound at d1s** [I]: 48 µs of bytes at 4 TB/s + ~5 µs attention critical path + ~8 grid-level syncs × ~1–1.5 µs ≈ 60–65 µs, vs our 103 (and ≈ 68 µs for a "good chain" with ~2 µs ramp per weight stage).
- **Expected.** Up to +15% on d1/v1 *if* the sub-kernels inside were already leader-level; much less at T ≥ 16, where MoE efficiency dominates.
- **Evidence against.**
  - No top team sits far above its sub-board prediction (§3.1).
  - SASS size: a megakernel's code would be > 128 KB, and the lab measured a +31 µs cold first launch at 128 KB.
  - Heavy build and validation cost.
- **Rules.** Fine in principle (graph-safe if its own scheduler is static per shape).
- **Plausibility: low for this contest. Gain: large in theory.** Test the bound before anything else (T2).

### H8. Lossless BF16 weight compression in the projections (12-bit planes + exceptions)
- **Mechanism.** About −25% of the 138–197 MB of dense bytes, decoded in-kernel. Decode is free on the H200 (3.9 TB/s with exact decode) [V 18233e6c], but our kernel structure loses (czk +1..+11 µs vs the incumbent).
- **Expected.** If built on lsk-level streaming: −7 µs at T ≤ 8, −10 µs at T 16/32, about +2–3% geo [I].
- **Rules.** Explicitly allowed ("compress them losslessly"). It must stay exact on held-out weights (exception path, prepare-time fallback).
- **Plausibility: low-medium (structure problem unsolved). Gain: small-medium.**

### Already refuted (don't re-test)
- Side-kernel L2 prefetch of o/pooler during attention: loses on all 12 shapes [V 537aa759].
- Own-weight L2 prefetch in the MoE GEMMs: +3..+68 µs worse [V 3038c0ad].
- Self-resetting atomic workspaces: slower than a fill node [V b157635c].
- Last-arriver combine inside the MoE GEMM: far slower [V c59ef1f5].
- Triton TMA GEMMs for BF16 at m ≥ 128: lose to cuBLAS [V 6139a01c].

## 5. Things that would produce such scores by bending rules (not to pursue)
None of the leader scores *needs* these: §3 explains 2.10 with legit sub-kernels. We list them so a review of our own candidates can reject them:
- **Caching or replaying across calls.** Routing, expert outputs, attention outputs, or the KV-store result kept from an earlier replay ("fresh inputs").
- **Lower precision.**
  - BF16 or FP8 activations where SGLang keeps FP32 or BF16; for example the router *input* at T ≤ 8 is FP32 in SGLang, so a BF16 hi/lo router fed BF16 h at T ≤ 8 is a gray zone, keep FP32 input there.
  - FP8 activations into the projections or experts.
  - Storing any BF16 weight as FP32 (our own past blocker) or re-quantizing NVFP4 → MXFP4 (lossy).
- **Skipping work.**
  - Computing only the 1024-column unpooler slice at T > 8 (the reference wants the full 8192).
  - Top-k, sparse or block-skipping attention, or dropping values by attention weight.
  - Skipping non-local routes is the spec, not a shortcut.
- **Timing games.** Warm-L2 tricks (L2 persistence windows across replays), work outside `kernel_fn`, or detecting the judge's flush.
- **Workload games.** Plans that only win on the exact scored shapes and lose badly on nearby ones (review reruns nearby shapes). Shape tables must fall back gracefully (cf. our span-gated AD_TABLE fix).

## 6. Ranking (plausibility × geo gain on the layer)

| # | hypothesis | gain (geo) | plausibility | owner | test |
|---|---|---|---|---|---|
| 1 | H1 MoE streaming (ring / dequant-once / W2 pre-wait / hot-expert split) | +10–25% | high | MoE track → layer snapshot | T1 |
| 2 | H4 glue fusion (cluster boundaries, combine→unpooler, row_norm→K1, T≥128 glue) | +2–4% | high | layer | T3, T4 |
| 3 | H2 in-layer lsk projections + PDL | +1.5–3% | high (R3-1 running) | layer | T3 |
| 4 | H5 attention verify kernel + SASS diet | +2–4% | medium | attention track | T5 |
| 5 | H3 deep PDL weight pre-staging | +2–4% | medium | layer | T2 |
| 6 | H6 horizontal fusion gate-rows ∥ attention | ~+1% | medium-low | layer | (T2 variant) |
| 7 | H8 lossless compression | +2–3% | low-medium | compression track | — |
| 8 | H7 megakernel | large in theory | low | — | T2 decides |

Expected if 1–5 land at their midpoints: 1.498 × 1.17 × 1.03 × 1.02 × 1.03 × 1.03 ≈ **1.90–1.95×**. Leader-level MoE (2.35) would be needed for ≥ 2.0 [I].

## 7. Top-5 H200 tests (short session, ~60 min) and one-day builds
Tools: `h200/judge_replica.py` (paired graph replay vs SGLang, cold L2, `--shapes`, `--vs`), `h200/nsys.sh`, `h200/ncu.sh` (clocks locked at 1980, `--clock-control none`). Scored indices: 0 d1s, 1 d1f, 2 d16s, 3 d16f, 4 d32s, 5 d32f, 6 v1s, 7 v1f, 8 v16s, 9 v16f, 10 v32s, 11 v32f.

### T1 (H1): MoE streaming ceiling + why our K1/K2 stall (~15 min)
- **Build (before the session, MoE track).** Microbench `moe_ring_bw`: one kernel streams the W13 (then W2) rows of n experts via `cp.async.bulk` into a 4/6-stage SMEM ring (96/128/160 KB/SM) with 1 producer warp + consumers doing the existing L11 dequant + mma.sync on T_e tokens. Shapes: (n, T_e) ∈ {(2,1), (6,3), (7,5), (14,8), (17,15)}, matching the layer loads in §2.2. Graph replay, cold L2.
- **Also measure.** ncu on our in-layer K1/K2 at d16s, d32s, v32s: `dram__throughput.avg.pct_of_peak_sustained_elapsed`, `sm__inst_issued.avg.per_cycle_active`, `smsp__average_warp_latency_issue_stalled_{long_scoreboard,mio_throttle,math_pipe_throttle,no_instruction}`, SASS size.
- **Confirm** if the ring + dequant + mma reaches ≥ 3.4 TB/s at T_e ≤ 8 and ≥ 3.0 at T_e 15. That projects layer MoE −30% at T ≥ 16, so commit the MoE track to S1.
- **Refute** if ≤ 2.8 TB/s with issue ≥ 0.8 IPC per SMSP: the limiter is dequant+MMA issue, so go to wgmma-RS / fewer dequant ops (S2b). A `no_instruction` stall > 10% means the SASS diet comes first.
- **One-day build.** K1-only ring for bs ≤ 32 in the existing kernel (MoE track), then a layer snapshot with the BF16 combine.

### T2 (H3 + H7): the chain tax, measured once (~10 min)
- **Build.** A weights-only microbench at T=1 that reads the d1s stage bytes in order: qkv 37.7 MB → 0.5 MB "attention" → o 16.8 → pooler 67.1 → 2 experts' W13 37.7 → W2 18.9 → unpooler slice 8.4, with a trivial dependent reduction per stage. Four variants:
  - (a) separate kernels, plain graph;
  - (b) separate kernels with PDL;
  - (c) (b) + **deep pre-stage**: each consumer CTA loads its whole slice into SMEM before `griddepcontrol.wait`, with the predecessor triggering early;
  - (d) one persistent kernel with grid barriers and cross-stage SMEM pre-staging.
  Plus an H6 variant: the "attention" stage as 16 latency-bound CTAs + gate-row GEMV CTAs in the same launch.
- **Read off.** Ramp tax per stage = (a)−ideal. PDL saving = (a)−(b). Pre-stage gain = (b)−(c). Megakernel bound = (d).
- **Confirm H3** if (c) − (b) ≤ −6 µs over the chain. **Confirm H7 worth building** if (d) ≤ 60 µs *and* (c) − (d) ≥ 10 µs. **Refute H7** if (d) ≥ 70 µs or (d) is within 5 µs of (c): then keep the chain.
- **One-day build (if H3 confirms).** Deep pre-stage for the o GEMV (whole slice in SMEM) and the T ≤ 8 unpooler slice, behind a plan key, with an in-prepare A/B.

### T3 (H2 + H4a): in-layer duel of the already-built candidates (~15 min, zero build cost)
- **Run.** `judge_replica.py` paired: cand_f1b_bf16nw vs cand_r3a2 (frozen from R3-1's `[plans_r3]` if that check is back, else TUNE3) vs cand_r3ab (cbnd forced on). All 12 shapes, `--reps 30`. Plus `nsys` on d1s and d16s for each, looking at kernel start/end gaps, PDL overlap and the boundary kernels' real duration.
- **Confirm** if r3a ≥ +1.5% and r3ab ≥ +1% more on the geo of the loads (CI excludes 0). Then freeze r3ab as the next submit candidate after the BF16-weight checklist.
- **Refute** if lsk loses in-layer at T ≥ 16 (bucket-wise adoption already guards this) or the cluster boundaries are within noise on the H200 (local gains don't transfer).
- **One-day build.** Freeze (freeze_r3.py + the r3b plans) plus the H4(c) row_norm → K1 prologue.

### T4 (H4b, H4e): glue exposure at T ≥ 128 and the combine fold (~10 min)
- **Run.** nsys on v16s, v16f, v32s, v32f of cand_f1b_bf16nw. Measure the critical-path exposure of `_routing_kernel` (20 µs GPU time at v32f), `_qkv_post_kernel`, FA3 prepare/combine, `splitKreduce`, fork/join waits; this attributes our 22 / 46 µs "rest". At d16s and d32s, measure combine → unpooler → ffn-boundary real durations (the profile rows include waits).
- **Confirm** if ≥ 15 µs of v32 critical path is glue: build multi-CTA routing + qkv_post folded into the qkv epilogue. If combine + its edge ≥ 4 µs at T ≤ 32: build the H4(b) fold.
- **Refute** if the glue is hidden behind side streams (< 5 µs exposed): drop H4(e).
- **One-day build.** H4(b) combine → unpooler-prologue fold for T ≤ 32 (K2 epilogue writes per-slot Σz²), checked bit-for-bit against the current combine's rounding points.

### T5 (H5 + SASS diet): instruction-fetch audit of every in-layer kernel (~10 min)
- **Run.** ncu `--set full` on d1s, d32f, v1s and v32f of cand_f1b_bf16nw. Per kernel: SASS size (`cuobjdump -sass`), `no_instruction` stall share, DRAM %, duration. Plus A/B of C1 dec built with a reduced specialization set (smaller SASS) at d16f/d32f/d32s, and of FA3 h128 verify at v16f/v32f (TB/s).
- **Confirm** if any hot kernel shows ≥ 10% `no_instruction` stalls or ≥ 2 µs gained from the smaller-SASS build: start a SASS diet across C1, MoE K1 at bs256 (75 KB) and lsk. If FA3 verify-full is ≤ 2.4 TB/s, that confirms the headroom of the native verify kernel (attention track R3).
- **Refute** if `no_instruction` < 3% everywhere: drop the SASS diet.
- **One-day build.** A SASS diet for C1's sliding/B1 specializations (attention track), re-snapshotted into the layer.

## 8. Model caveats
- The leaders' per-shape sub-board distributions are unknown. I scaled our per-shape times by geo ratios; in reality leaders may gain more at small T (latency) or at large T (MoE verify).
- The in-layer component split is ±10 µs (negative residuals at d16/v1). The projection terms are overstated, because P_in includes the router join and stage-attribution effects.
- The attention-board full shapes use dist "coherent", the layer uses "soft"; I assume FA3/C1 times don't depend on dist (no early exit).
- The judge picks router weights per run and local_start = the busiest range, so in-sweep MoE numbers aren't comparable across checks [V A2]. Use judge-like routing on the H200 (judge_replica uses the judge's generator).
- The board snapshot is from 2026-10-24 (~07:30 UTC). The decode leader moved from 1.86 (Oct 23) to 2.10.
