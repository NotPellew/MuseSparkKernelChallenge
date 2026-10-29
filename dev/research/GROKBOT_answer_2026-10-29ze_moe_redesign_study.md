# GROKBOT 2026-10-29ze: are we polishing the wrong MoE design? (+ decode-layer partitions, L2 prefetch)

Author: Grok Bot, desk/CPU study only (no GPU, no box, no okc, no GitHub writes, T3 not contacted). Written 2026-10-29 ~13:20 CET.
Requests: Yannic t166u/t167u (MoE study), t168u (decode layer), t170u (partitions), t172u (L2 prefetch/residency).

Labels: **MEASURED** = a job/file is cited. **CPU-MEASURED** = computed on CPU this turn from repo data. **ESTIMATE** = my model, not measured. **MODELED** = arithmetic on measured inputs with a stated assumption.
Scratch: `/tmp/ze_floor.py` (this PC, routing sim, 200 seeds) and `/workspace/ze/calc.py` (Grok Bot box, score arithmetic).

## 0. Answer in five lines

1. **No, the MoE design family isn't wrong.** c1b (persistent, weight-streaming, tokens on the MMA N side, phase barrier) is the same family as the best public decode-MoE designs (FlashInfer MonoMoE, DeepGEMM Mega MoE). It already streams much closer to the byte floor than MonoMoE's published numbers.
2. **The gap to the leader isn't the barrier.** At bs1–32 our time above a 4.05 TB/s byte floor is 6.5–14 µs. That's a fixed ramp (first weights land 3.7–4.4 µs after start), the A→B bubble (~1.5 µs handoff plus 2.5 µs A-finish spread), and the final. At bs128/256 it's 22–47 µs: phase-A spread, split re-reads and the 2-pass final. All three barrier-free alternatives (A/B/C) are already measured or estimated at ≤ +1% realistic.
3. **Biggest MoE levers by gain/risk:**
   - The WGS structural items: split re-read in one pass, final fast path, static tail (≈ ×1.03, ESTIMATE).
   - A feed-rate question that isn't answered yet: touched-expert stream 3.84–4.05 TB/s vs the 4.42–4.45 ceiling. This is the only lever large enough to reach the leader (×1.08–1.09, MODELED).
4. **Decode layer:** a single megakernel is realistic −1.5..+0.8% (best +5.6%, ESTIMATE). That's because almost every decode boundary is a full-row dependency, so fusion swaps a ~0.6–1 µs launch handoff for a ~1–1.5 µs grid handoff (D-MEGA REFUTED, 78cb3f9e). The best partition is "[qkv+attn] | [o+pr] | [MoE+combine into un] | [b2]" at ≈ +1.0% (ESTIMATE).
5. **L2 prefetch into idle windows** is a measured-closed family (0284, 0293, 0374/0375 REAL LOSS). An L2 hit saves only 0.019–0.030 µs/MB in these kernels, and the prefetch traffic slows the latency-bound kernel it hides under. Net ≤ 0 everywhere. Nothing worth keeping L2-resident is re-read within one call except the bs128/256 split experts, and that was tried (M-B256-L2R REAL LOSS 1.0026).

**Smallest next probe (described, not launched; box is OFF per Yannic ~12:08 UTC = 13:08 CET):** a four-arm stream decomposition of c1b on the 6 judge shapes (§5.2). It separates compute, barrier/structure and feed/layout cost in one job, and pre-registers the kill rule for any barrier-free redesign.

---

## 1. Byte floor per shape and the max speedup vs SGLang

Distinct local experts per call: CPU-MEASURED with `/tmp/ze_floor.py` (200 seeds, judge-like routing). Bytes = distinct × 28.3 MB (W13 18.9 + W2 9.4) + split re-reads. These match the 29e judge-mean MB within 1–3%.

| shape | distinct experts (CPU sim) | MB (sim) | MB (29e judge mean) | floor @4.45 TB/s µs | floor @4.05 µs | SGLang µs (484c9891) | c1b µs (484c9891) | max speedup @4.45 | above floor @4.45 µs (% of ours) | above floor @4.05 µs (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| bs1 | 2.56 | 72.5 | 72.5 | 16.3 | 17.9 | 77.15 | 25.08 | 4.74 | 8.8 (35%) | 7.2 (29%) |
| bs8 | 8.65 | 244.9 | 241.8 | 54.3 | 59.7 | 147.04 | 66.24 | 2.71 | 11.9 (18%) | 6.5 (10%) |
| bs16 | 11.79 | 333.8 | 341.1 | 76.7 | 84.2 | 188.42 | 96.59 | 2.46 | 19.9 (21%) | 12.4 (13%) |
| bs32 | 16.27 | 460.8 | 457.8 | 102.9 | 113.0 | 206.26 | 126.90 | 2.00 | 24.0 (19%) | 13.9 (11%) |
| bs128 | 22.55 (+0.36 split) | 638.4 | 639.2 | 143.6 | 157.8 | 460.26 | 179.53 | 3.20 | 35.9 (20%) | 21.7 (12%) |
| bs256 | 24.77 (+1.48 split) | 701.4 | 701.8 | 157.7 | 173.3 | 623.95 | 220.61 | 3.96 | 62.9 (29%) | 47.3 (21%) |

- **Geomean max speedup vs SGLang:**
  - 3.047 at the 4.45 TB/s judge DRAM ceiling (MEASURED ceiling, aa9d638b / 29e).
  - 2.773 at our best measured touched-expert TMA feed of 4.05 TB/s (aa9d638b).
- **Where we and the leader sit:** c1b's 2.3226x (484c98915dbc4045) is 76% of the first and 84% of the second. The leader's 2.689 (dolanzhao, 29e) is 88% / 97%.
- **The official floor** (0.75 × distinct experts at 4.8 TB/s) undercounts real bytes by ~1.33x, so ignore it for gap work.
- **What the leader's number implies (MODELED, assuming they gain uniformly per shape):**
  - Implied times: 21.7 / 57.2 / 83.4 / 109.6 / 155.1 / 190.6 µs.
  - Implied all-in rates: 3.35 / 4.23 / 4.09 / 4.18 / 4.12 / 3.68 TB/s.
  - That leaves only 2.9–6.8 µs above the 4.45 floor at bs8–32.
  - At bs8 that's 2.9 µs. It's below the loads-only fixed cost we've measured on any arm: P3m loads-only incl. routing + launch = 68.4 µs at bs8, r21 lab (cross-harness, so indicative only).
- **Conclusion:** the leader either feeds faster than 4.05 TB/s, or isn't uniform (e.g. much better at bs128/256, where we're furthest above the floor). Either way the leader's advantage needs feed rate or large-batch structure. A barrier fix alone can't produce it.

Fixed-cost + stream scenarios (MODELED in calc.py, from 29e §4.1's R/BW model; R = per-call fixed µs):

| scenario | geomean |
|---|---|
| today (R≈8.6 µs at ~4.05) | 2.32 (MEASURED 2.3226) |
| R 4.4 µs (= P3m loads-only fixed) at 4.05 TB/s | 2.580 |
| R 2 µs at 4.05 | 2.681 |
| R 4.4 at 4.45 | 2.817 |

Even zero barrier cost plus a loads-only ramp (R 4.4) reaches 2.58 at today's feed. Matching 2.69 needs R≈2 at 4.05, or the feed raised toward 4.3+.

## 2. Where our time above the floor goes

Sources: dev/kb/moe_w4a16.md rows M-FC-STX (0547), M-HOLES-BOUND, M-HOLES-FINX (0589), M-SPLIT-REREAD (0572), M-B256-PROBE, M-TAIL-RULING, M-UNITREADY-TG (0518/0519). Also ROOFLINE_np2b.md §4 (0235/0245 stamps + PM samples, MoE inside the decode layer).

| bucket | bs1–bs32 | bs128 / bs256 | label |
|---|---|---|---|
| ramp: start → first weights land | 3.7–4.4 µs (routing prologue 1.8–2.8 µs, partly overlapped by FAST1 pre-issue) | WGS: weights issue 4.3–8.8 µs after start, first MMA 9.7–13.3 µs (0547) | MEASURED |
| A→B handoff (barrier + first W2 bytes) | barrier wait ~1 µs; PM shows a DRAM bubble at 0–15% for ~3–4.5 µs at every shape (np2b §4); handoff ≈1.5 µs (0443) | same, plus spread | MEASURED |
| phase-A finish spread | ~2.5 µs (TG cut bs1 B-end by 1.3–3.1 µs, 0518) | 11–16 µs (np2b §4); ~90% explained by split position (29c ruling) | MEASURED |
| final / combine | 0.2 µs at T≤16, 1.2 µs at T=32 | one round 4.1–4.5 µs, two rounds (bs256) 7.0–7.5 µs (0589) | MEASURED |
| split-expert re-reads | none | 7.41 ± 0.90 µs per extra read, ~90% from DRAM; judge bs256 seed has 3 ≈ 22 µs (0572) | MEASURED |
| stream rate inside phases | phase A ~3.6–3.8 TB/s, 82–86% of ceiling (np2b §4, ESTIMATED from stamps); phase B 2.95–3.1 TB/s **including** the handoff bubble | bs256 stream-only 3.87 TB/s; base − stream 11.9 µs (M-B256-PROBE) | MEASURED/ESTIMATED as cited |
| sum of holes | ~7–9 µs (T≤16), ~12 µs (T=32) | ~25–30 µs | ESTIMATED np2b §4 |

**Reading:**
- At bs1–32 the holes (7–12 µs) are roughly the whole time above the 4.05 floor (6.5–14 µs).
- The barrier proper (wait ~1 µs + spread ~2.5 µs) is about a third of that. The rest is the ramp and the feed.
- At bs128/256 the big items aren't barrier-shaped at all: split re-reads, the 2-pass final, phase-A spread from the stage-range model, and the x-gated WGS start.
- **The time above floor is mostly the start of the kernel and the large-batch tail, not the middle.**

## 3. Barrier-free public designs: how they handle W13→W2, routing and combine

| design | W13→W2 dependency | routing | combine | measured efficiency | source |
|---|---|---|---|---|---|
| **FlashInfer MonoMoE** (Amazon AGI) | CTA groups G_up / G_down per expert, round-robin; W2 groups spin on per-expert readiness flags (no grid barrier); cross-expert prefetch lookahead by 4 dedicated prefetch warps (12 warps = 8 MMA + 4 prefetch/epilogue) | in-kernel; tokens on MMA N (SwapAB) | atomicAdd into one output, final reduction waits on readiness flags | 21–58% of H200 peak BW at B 1–8; 1.17–1.54x vs vLLM Triton (1.02–1.17x at B 8); recommends grouped GEMM above B 8 | arXiv 2609.04244; FlashInfer commit af3f5e4 "barrier remove" |
| **DeepGEMM Mega MoE** (SM100, FP8×FP4) | MegaMoEScheduler alternates L1 and L2 blocks per expert wave; warp-specialized dispatch / MMA / epilogue | fused dispatch | fused combine | n/a (prefill/EP oriented) | deepseek-ai/DeepGEMM PR #304 (merged 2026-04-17), scheduler/mega_moe.cuh |
| **TRT-LLM CUTLASS MoE** | separate grouped GEMM1(+act) → GEMM2 launches | expandInputRows | finalizeMoeRouting, FC2+finalize fusion (PR #3294) | n/a | moe_kernels.cu |
| **SGLang fused_moe_triton** (the baseline) | GEMM1 → act → GEMM2 launches | moe_align_block_size | moe_sum_reduce | the 1.0x | fused_moe.py, moe_align_kernel.cu |
| **Hazy "No Bubbles"** megakernel (Llama-1B) | on-GPU interpreter, 13×16 KiB smem pages, counters per instruction | — | — | 78% of BW end to end, >1.5x SGLang | Hazy blog |
| **MPK** (Mirage persistent kernel) | task graph with event counters | — | — | 1.0–1.7x vs vLLM/SGLang | arXiv 2512.22219 |
| **FlashDMoE** | single persistent kernel, actor-style tiles, device-initiated comm | in-kernel | in-kernel | — | arXiv 2506.04667 |

**Problem-specific blocker for MonoMoE-style "atomicAdd the partial y":**
- Our reference applies an RMSNorm(1+w) over the full 4096-wide y of each (token, expert) pair *before* the weighted combine.
- So any design that splits an expert's down-projection across CTAs needs a per-pair cross-CTA reduction before the norm. That's a grid-level step, and it can't be an atomicAdd into the output.
- This is exactly why fsk (Alternative A) lost (r21 HANDOFF lesson).
- **We already have more of MonoMoE than MonoMoE's results justify:** per-(job, stage) doneAs readiness in WGS, TG two-group ordering at TINY, FAST1 pre-issue, and tokens on N.

## 4. The three alternatives

All µs and score numbers in this section are ESTIMATES unless a job is cited. Per-shape order: bs1 / bs8 / bs16 / bs32 / bs128 / bs256.

### A. (expert, N-slice) per CTA, no barrier (split-K over inter + cross-CTA combine)

- **Mechanism.** Each CTA owns an N-slice of an expert's W13 output and the matching K-slice of W2, so it needs no wait. The y of a pair is then a sum over CTAs.
- **Bottom-up time.**
  - Saves the barrier and spread: best 2.5 / 2.9 / 2.9 / 3.5 / 8 / 10 µs.
  - Pays a cross-CTA y reduction plus a grid step for the norm, and fp32 partial traffic of ~2.2 MB at bs1, 6.6 MB at bs32 and 33 MB at bs256 (ESTIMATE).
- **Measured already.**
  - r21 fsk: F3 was +8.5..+32.8% vs B (f0f80812, STOP).
  - The single-kernel combine fsk_comb regressed to 15.5–19.8 µs.
  - aa9d638b: F +6–11% vs B (NO-GO), with the combine at 6.3–11.2 µs.
  - Lab medians F3m 27.6/74.7/104.5/134.1 vs P3m loads-only 22.3/68.4/97.4/125.1: the combine and its sync cost 5–9 µs.
- **Score.** Best ×1.051 (2.44). Realistic ×0.94 (2.19).
- **Numerics.** fp32 partials keep rel L2 well under 1.5e-2. The reduction order changes, so results aren't bit-identical but stay within tolerance.
- **Legality.** Fine (capturable, cooperative).
- **Size/risk.** Large, and **already falsified by measurement**.
- **Cheap falsification.** Done (f0f80812, aa9d638b). Don't reopen unless someone has a norm-free combine (there isn't one: the norm is in the reference).

### B. Per-expert readiness flags with a W2 producer/consumer pipeline (MonoMoE-style expert-major order)

- **Mechanism.** Phase B of expert e starts when e's W13 units finish, instead of waiting for all of phase A.
- **Already in place:**
  - TG two-group order (A(G0), A(G1), B(G0), B(G1)) in TINY.
  - Per-(job, 256-col stage) doneAs in WGS.
- **Measured:**
  - TG: bs1 0.9672 WIN; bs8 1.0176 and bs16 1.0216 REAL LOSS (box 0519); phase stamps 0518 show bs16 phase A +2 µs. Gated to TINY.
  - M-CHUNK REAL LOSS 1.0135.
  - So "more readiness granularity" has measured twice as a loss above bs1. The cause: the bubble it removes is smaller than the loss of A-phase streaming efficiency from interleaving.
- **Remaining variant.** A full expert-major schedule at bs8–32 with W2 consumers on dedicated CTAs or warps (MonoMoE's G_down), keeping the A stream contiguous.
- **Time.**
  - Best saves 2.5 / 3.5 / 4 / 5 / 10 / 12 µs → ×1.061 (2.464).
  - Realistic 0.8 / 0 / 0 / 0.5 / 1 / 1 → ×1.0078 (2.341).
- **Extra costs.** Flag polling (~0.3–0.5 µs per wait, L2 round trips) and fewer CTAs streaming A.
- **Numerics.** Unchanged (same math, same per-pair order).
- **Legality.** In-grid polling needs the cooperative (or occupancy-guaranteed) launch we already have.
- **Size/risk.** Medium-large.
- **Cheap falsification.** In the existing 0518 stamp data, take bs8/16. If max(A-finish) − min(A-finish) is less than about 1.5 µs per group, the bubble is too small for B to pay; TG's measured +2 µs phase-A cost at bs16 already points that way. A box-free first look: re-read the 0518 stamp tables before building anything.

### C. Fused routing/gather prologue overlapped with the first weight loads

- **Mechanism.** Issue the first weight stages before or while routing finishes (speculatively for all 32 local experts' first stage, 1.2 MB).
- **Measured.**
  - FAST1 already pre-issues the first touched-expert units.
  - M-FC-EG (early weight producer) NOISE 1.0011.
  - 29d bound: ≤ 0.5 µs left on the routing path.
- **Time.**
  - Best 1 / 1 / 1 / 2 / 3 / 4 µs → ×1.020.
  - Realistic → ×1.0012.
- **Extra costs.** 1.2 MB of speculative traffic at bs1 (~0.27 µs of DRAM at 4.45 TB/s, ESTIMATE).
- **Numerics.** Unchanged.
- **Legality.** Fine.
- **Size/risk.** Small, but the gain is ~0.
- **Cheap falsification.** Already done (M-FC-EG NOISE).

### Non-barrier structural levers (for comparison)

| lever | per-shape µs saved (ESTIMATE) | geomean | evidence |
|---|---|---|---|
| WGS: split re-read in one pass + final fast path + static tail | 0 / 0 / 0 / 2 / 6 / 25 | ×1.029 (2.389) | 0572 (7.41 µs/read), 0589 final rounds, 29c tail ruling. Note: RR re-read reorder cut DRAM 29–34 MB but lost (v2 1.0306, v2z 1.0078), so "one pass" must keep the chunk reads close in time without adding work |
| feed 4.05 → 4.45 TB/s at today's R | all shapes | ×1.08–1.09 (MODELED, 29e table) | aa9d638b TMA 3.84–4.05 vs ceiling 4.42–4.45 |

## 5. Verdict and smallest probe

### 5.1 Verdict (ESTIMATES)
- **We aren't polishing the wrong design family.** The barrier-free family is either already in c1b (readiness, pre-issue, tokens on N), measured as a loss (fsk, TG above bs1, M-CHUNK, M-FZ, M-ZGC), or blocked by the post-expert norm (atomicAdd combine).
- **Best case for a barrier redesign:** ~×1.06 (2.46). **Realistic:** ×1.00–1.01 (2.33–2.34).
- **A better use of the effort:**
  - WGS structure (×1.03, realistic 2.36–2.39).
  - Whether the feed rate can rise. It's the only lever on the leader's scale: ×1.08–1.09 MODELED, unmeasured mechanism.
- **Realistic stacked MoE target: ~2.38–2.45 (ESTIMATE).** Reaching 2.69 needs both a feed jump and the large-batch tail fixed.
- **Knock-on for decode** (ESTIMATE, carrying the MoE µs into the layer with the stack8b spans):
  - B realistic: +0.32%.
  - WGS structural: +1.75% (mostly via v16/v32 MoE at T 128/256).
  - R 8.6 → 4.4: +2.91%.

### 5.2 Smallest probe (describe only; not launched; box OFF)
**"c1b stream decomposition"**: one box job, 6 judge shapes, cold L2, interleaved, 9+ replays, four arms:
1. c1b as is.
2. c1b with MMA, epilogue and combine compiled out, keeping route, schedule, rings, doneAs and the barrier (schedule-stream).
3. A pure TMA stream of the same touched units in the same unit order, with no routing, flags or barrier (pure-stream).
4. The same byte count read contiguously by 132 CTAs (layout ceiling).

Differences:
- (1−2) = compute/epilogue cost.
- (2−3) = barrier + routing + flags = **everything A/B/C can recover**.
- (3−4) = feed/layout cost.

**Pre-registered rule:**
- If (2−3) < 1.5 µs at bs1–32 → drop barrier-free redesign for good.
- If (3−4) ≥ 5 µs at bs16/32 → open a lossless-repack / unit-order feed lane in prepare().
- Stamps per arm also give first-weights-land and phase-B start per shape.

Cost: ~0.5 day to build (arms 2–4 are #ifdef cuts of c1b; arm 4 is a trivial kernel), one ~30 min box run. Needs Yannic's box go.

## 6. Decode layer: idle budget per shape

Sources: ROOFLINE_np2b.md (0235 spans, per-kernel floor/lost, np2b build). Grouped by me (CPU-MEASURED arithmetic on those tables). Span = sum of increments. "byte floor" = DRAM floors of the streaming kernels. "launch floors" = 0.59 µs per latency-bound kernel. Negative gaps = PDL overlap (the next kernel starts before the previous one's last stamp).

| shape | span µs | byte floor | launch floors | lost MoE | lost attn | lost qkv | lost glue (b1+route+b2) | lost o/pr/un | PDL overlap (−) / visible gaps (+) |
|---|---|---|---|---|---|---|---|---|---|
| decode 1 sliding | 83.3 | 44.0 | 2.4 | 11.6 | 4.8 | 3.6 | 12.1 | 4.8 | −11.2 |
| decode 1 full | 89.0 | 48.7 | 1.8 | 11.0 | 6.2 | 3.6 | 11.9 | 5.9 | −11.7 |
| decode 16 sliding | 138.7 | 93.1 | 1.8 | 15.8 | 6.2 | 3.8 | 12.7 | 5.4 | −10.4 |
| decode 16 full | 230.1 | 174.4 | 1.8 | 19.2 | 12.9 | 3.9 | 12.8 | 5.1 | −10.7 |
| decode 32 sliding | 176.9 | 117.0 | 1.8 | 25.9 | 6.4 | 4.8 | 11.6 | 9.4 | −12.0 |
| decode 32 full | 319.8 | 251.2 | 1.8 | 23.4 | 18.6 | 4.9 | 11.5 | 8.5 | −12.3 |
| verify 1 sliding | 104.7 | 63.2 | 2.4 | 10.6 | 7.7 | 3.7 | 11.8 | 5.4 | −11.4 |
| verify 1 full | 105.3 | 61.5 | 1.8 | 10.7 | 10.0 | 3.7 | 12.0 | 5.7 | −11.1 |
| verify 16 sliding | 252.1 | 168.9 | 0.7 | 34.1 | 10.1 | 4.8 | 14.3 | 19.2 | +3.8 |
| verify 16 full | 337.6 | 242.6 | 0.7 | 30.0 | 27.4 | 4.5 | 13.8 | 18.6 | +3.7 |
| verify 32 sliding | 322.6 | 210.4 | 0.0 | 45.9 | 10.8 | 8.2 | 18.4 | 28.8 | +4.0 |
| verify 32 full | 487.2 | 348.4 | 0.0 | 45.8 | 38.9 | 8.2 | 18.2 | 27.7 | +3.3 |

**Split of the idle budget** (np2b base; stack8b today has b1/route folded at T≤8, spans d1s 75.2, v1s 101.0 per NEXT_LEVERS):
- **Byte floor:** 53–72% of the span.
- **In-kernel idle:**
  - MoE holes 11–46 µs.
  - Attention latency chain 4.8–10.8 µs at sliding shapes.
  - qkv under-fill 3.6–8.2 µs (96 CTAs = 0.73 waves, MEASURED 0235).
  - Glue 11.5–18.4 µs.
- **Handoff gaps:**
  - At T≤32 every boundary is hidden by PDL overlap (−10.4..−12.3 µs total), so handoff cost lives *inside* the next kernel's ramp.
  - The §3 ablation (0236/0251/0253) prices each boundary at ~0.7–1.1% of score (removed minus skipped) → ~0.5–1.5 µs per boundary (ESTIMATE from that range).
  - At T≥128 visible gaps total +3.3..+4.0 µs.
- **Biggest single idle items** are the MoE (largest at every shape) and the glue chain at T≤32 (~12 µs, of which stack8b already removed b1/route at T≤8).

## 7. Megakernel assessment (Hazy, MPK, others)

- **What a whole-layer persistent kernel removes:**
  - Launch ramps and tails (~0.55–0.66 µs launch floor each, 6–9 kernels).
  - The PDL handoff tax.
  - The chance to prefetch the next stage's weights.
- **What it can't remove:**
  - Full-row dependencies. Every GEMV output column needs the whole normalized input row; norms need a full-row reduction.
  - So at each such boundary a megakernel needs a grid barrier or a counter wait, ~1–1.5 µs in our measurements (MoE barrier ~1 µs, handoff 1.5 µs 0443, np2b in-epilogue grid reduction est 1–1.5). That's no cheaper than today's PDL handoff (~0.6–1 µs).
  - Only qkv→attention (per head) is a local dependency.
- **Measured:** D-MEGA (78cb3f9e): plain 91.17, PDL 88.24, PDL+32 KB 80.98, megakernel 82.98 µs. **2.0 µs slower than the PDL chain, REFUTED.**
- **The megakernel's other selling point, weight preload, is measured near-worthless here** (§10).
- **CUDA graph / legality:**
  - A persistent kernel is capturable as one node.
  - In-grid waits need a cooperative launch or an occupancy guarantee, as MonoMoE does with its runtime check.
  - The cuBLAS stages (T=128/256 qkv/pr/un) would need in-kernel GEMMs; today's cuBLAS paths reach 55–65% of max(memory, tensor) floors (0235).
  - Hazy's paging relies on a fixed model; ours must stay lossless (NVFP4 stays NVFP4, TASK.md).
- **Scores (decode, ESTIMATES from calc.py):**

  | scenario | decode score |
  |---|---|
  | best: every handoff free, 7 µs at T≤8, 9 µs at T≥16 | +5.6% |
  | realistic: −2..+1 µs per shape | −1.46..+0.82% |
  | "Hazy-78%" ceiling (every shape at 78% of its byte+launch floor; MODELED upper bound, not a plan) | +15.1% |

  - Leader gap (pjmullin3 2.403 vs board 2.1229): +13%.
  - That 15.1% is the size of the prize only if the whole layer reached Hazy's end-to-end efficiency. Hazy measured 78% on a model whose stages are bigger and simpler. Our MoE alone is already at ~75–85% of its own floor, so the room is in the glue, attention and qkv, not in "megakernel-ness".

## 8. qkv + attention fusion

- **Mechanism.** Attention heads start as soon as their q/k/v slices are done (a local dependency, per head).
- **Saves.** The qkv→attn handoff plus part of attention's 4.8–10.8 µs latency chain.
- **Counter-evidence (MEASURED):**
  - np2b gaps show attention already starts ~2.2 µs before qkv's last stamp at d1s (PDL overlap).
  - PDLKV (pulling KV loads before the wait) REAL LOSS 1.0083, because the extra traffic slows qkv.
  - qkv itself is under-filled (96 CTAs), so giving its SMs to attention CTAs early is the same trade.
- **Estimate:** 0.3–1.2 µs per shape → +0.2..+0.8% decode (central +0.4%). The np2b timeline estimate F5 was 0.66%.
- **Risk:** medium.

## 9. Partition ranking (t170u: kernel boundaries as a design variable)

T≤8 chain today (stack8b): qkv | attn | o+pr(+route) | MoE | un | b2. Score deltas are decode-score ESTIMATES from calc.py (per-shape µs → weighted geomean; 1 µs on every shape = +0.68%).

| # | partition | what's fused / which boundaries go | est µs/shape | est decode score | build risk | evidence |
|---|---|---|---|---|---|---|
| P-b | [qkv+attn] \| [o+pr] \| [MoE + combine folded into un] \| [b2] | qkv→attn local; MoE final combine into the unpooler prologue (O7) | +1.4..+1.6 | **≈ +1.0%** (+0.6..+1.4) | medium | F5 0.66% est; O7 / NEXT_LEVERS |
| P-a | [qkv+attn] \| rest unchanged | 1 local boundary | +0.6 (0.3–1.2) | +0.4% (+0.2..+0.8) | medium-low | §8 |
| P-e | [qkv+attn+o+pr] \| [MoE] \| [un] \| [b2] (Yannic's "qkv+attn+glue" at T≤8, where b1/route are already folded) | + attn→o (full-row) | +0.5..+0.6 | +0.38% (−0.4..+0.8) | high | attn→o is full-row: barrier ≈ handoff |
| P-d | [qkv+attn] \| [o+pr+MoE+un+b2] (Yannic's "glue+MoE+unpooler") | 3 full-row boundaries become grid barriers inside a cooperative kernel that also runs a 61 MB GEMV | +0.3 / 0.0 | +0.1% (−0.6..+0.8) | high | D-MEGA; Lever 1 NO-GO (+3.7 µs one-CTA tail) |
| P-f | single megakernel | all | −0.5 realistic (−2..+1) | −0.3% (−1.5..+0.8); best +5.6% | very high | D-MEGA REFUTED 78cb3f9e |
| P-c | [qkv+attn+o+pr] \| [MoE] \| [un+b2] | un+b2 fold | −3.5..−4 | −2.4% | high | F2 −2.23% MEASURED (0335); Lever 1 NO-GO |
| P-g | F6: persistent attn..b2 chain | — | — | np2b est 7.6% predates the b1/route folds; realistic −1..+2% | very high | np2b_timeline |

**Rule of thumb from the evidence:** fuse only across *local* dependencies (qkv→attn, MoE final → un prologue). Across full-row dependencies a kernel boundary with PDL is as cheap as an in-kernel barrier, and it's simpler.

## 10. L2 prefetch / L2 residency (t172u)

**Measured per-MB value of an L2 hit in these kernels:**
- O_L2: o with its whole 12.63 MB stream L2-resident 3.87 → 3.63 µs = **0.019 µs/MB**.
- PR_L2: 16 MB of the pooler head = −0.48 µs = **0.030 µs/MB** (D-RF-PP, 0374).
- Reason (np2b §12–13): sk2 at T≤32 is bound by its per-SM pipeline and ramp, not by DRAM.
- Even all 50 MB of L2 filled with next-stage weights would save only ~1–1.5 µs gross (ESTIMATE = 50 MB × 0.019–0.030).

**Measured cost of filling the windows:**

| experiment | what it did | result |
|---|---|---|
| D-RF-PF1, 0284 | 1-CTA side branch | −11.9% / −28.8% (1-CTA bulk prefetch only ~0.2 TB/s; the cooperative MoE waited for it) |
| D-RF-PF2, 0293 | sk2's own PDL window | −0.84 / −1.66 / −2.76 / −4.84% |
| D-RF-PP, 0375 | prefetch-only CTAs inside the attention launch | REAL LOSS 1.0036–1.0047; attention +0.6 µs from the empty CTAs, +0.9–1.6 µs from the traffic |
| D-PFA, 537aa759 | L2 prefetch of o + pooler during attention | +2..+6 µs on all 12 shapes |
| MoE M-PFD, f9f17633 | own-weight L2 prefetch | 3–13% worse |
| MoE M-PFD, K1→W2 | prefetch of W2 during K1 | REJECTED (D-PFW) |

Access-policy windows: G-3, no effect, because TMA loads ignore them (dev/kb/decode_layer.md).

**Table: idle window → prefetchable bytes → estimated saving.** Bytes = window × ~4.4 TB/s (ESTIMATE). Gross = bytes × 0.019–0.030 µs/MB (MEASURED rates). Net uses the measured costs above.

| idle window (where measured) | window length | next stage's weights | bytes that could be prefetched (ESTIMATE) | gross µs saved (ESTIMATE) | net (evidence) |
|---|---|---|---|---|---|
| attention latency chain, T≤8 sliding (0235) | 5.4–8.2 µs | o 12.6 MB + pooler head | ≤ 24–36 MB, capped by L2 50 MB | 0.24 (o, MEASURED) + ~0.5 (pr 16 MB, MEASURED) ≈ 0.7 | **negative**: D-RF-PP +0.6..+1.5% on decode-1 sliding; D-PFA +2..+6 µs |
| glue / b1 before pr, T 16–32 (0235) | 4.5–5.5 µs | pooler head (61 MB) | ~20–24 MB | ~0.6–0.7 | **negative**: 0293 −0.84..−4.84% (b1 is latency-bound and slows) |
| route kernel / MoE routing prologue | 1.8–2.8 µs (+ route 3.7–4.5 µs where separate) | the selected experts, unknown until top-k; speculative = all 32 local first stages 1.2 MB | 1.2 MB useful (rest is guesswork) | ≤ 0.1–0.3 | ≈ 0: FAST1 already pre-issues; M-FC-EG NOISE |
| MoE A→B bubble (PM 0–15% DRAM, ~3–4.5 µs) | ~1.5–4 µs | W2 of finished experts (same kernel) | 6–17 MB | ≤ 1–1.5 if it truly filled the bubble | **negative so far**: M-PFD 3–13% worse; better addressed by readiness (B) |
| MoE final / barrier → un (T≥128: 4–6.5 µs) | 4–6.5 µs | unpooler 6.3–71 MB | ~18–28 MB | ~0.4–0.8 | untested in that window; same mechanism measured negative elsewhere → est −0.5..+0.5 |
| inter-kernel PDL windows | ~0.5–1.5 µs per boundary | next kernel's first stages | 2–6 MB | ≤ 0.1–0.2 | already harvested by PDL pre-stage (D-PRE32 −7.26 µs ADOPTED) |
| b2 → next call's qkv | — | — | — | — | **out of scope** (cross-replay = gaming the cold-L2 harness; G-4 noted evict_last s1 survives the flush and costs the next qkv +0.5–0.8 µs) |

The same table applies per design option:
- **Current chain:** as above, net ≤ 0.
- **MoE alternatives A/B/C:** only the A→B bubble row applies. B removes the bubble directly, so prefetch adds nothing on top. A has no bubble but a combine.
- **Partitions P-a..P-e:** a fused kernel's internal windows are the same windows, with the same latency-bound kernels underneath, so the same negative evidence holds.
- **Megakernel:** np2b §13 conclusion: "a megakernel's weight-preload mechanism has little to buy here".

**Within-call L2 residency (data reused inside one call):**

| subset | size | reused within a call? | verdict |
|---|---|---|---|
| router weights (FP32, or BF16 hi+lo) | MB-scale, read once by the route stage | no | nothing to keep |
| attention projection pieces (qkv 28.5 MB 12-bit, o 12.6 MB) | read once each | no | nothing to keep |
| shared expert | **none in this model** (TASK.md formula: top-8 routed experts only) | — | n/a |
| activations x / h / y (T×8192 bf16, KB–MB) | yes, by every expert/GEMV CTA | already L2 hits naturally | no action |
| MoE y between pass 1 and pass 2 of the final, topk_w | KB–MB | yes | TWPF arm in 0589: unchanged (±0.1 µs) |
| **split expert weights at bs128/256** (27.6 MB per re-read) | ~25 MB of each re-read comes from DRAM (0572) | **yes, the only weight reuse** | EVICT_LAST hold: M-B256-L2R REAL LOSS 1.0026; RR reorder cut DRAM 29–34 MB but lost (v2 1.0306, v2z 1.0078). A one-pass schedule is the right fix (§4 structural lever), not a cache hint |

## 11. Overall ranking by gain per risk, and the cheapest falsifier

| rank | option | est gain (score it moves) | risk | status |
|---|---|---|---|---|
| 1 | **MoE WGS structure** (split one pass, final fast path, static tail) | MoE ×1.029; decode +0.5..+1.75% | medium | open; the right-size lever |
| 2 | **MoE feed-rate question** (layout/unit order for 4.05 → 4.3+ TB/s) | MoE up to ×1.08–1.09 (MODELED); decode +1..+2.9% | unknown until measured | **unmeasured: the probe in §5.2 decides it** |
| 3 | P-b: [qkv+attn] \| [o+pr] \| [MoE+combine into un] \| [b2] | decode ≈ +1.0% | medium | desk |
| 4 | P-a: qkv+attn alone | decode +0.4% | medium-low | desk |
| 5 | MoE B (expert-major readiness) | MoE realistic ×1.008, best ×1.06 | medium-large | TG/M-CHUNK lost above bs1 |
| 6 | megakernel / P-d / P-e / F6 | realistic −1.5..+0.8%, best +5.6% | very high | D-MEGA REFUTED |
| 7 | MoE C (routing overlap) | ≈ 0 | small | EG NOISE |
| 8 | L2 prefetch into idle windows | ≤ 0 net | small-medium | closed (0284/0293/0375/f9f17633) |
| 9 | MoE A (N-slice, no barrier) | negative | large | measured NO-GO |

**Cheapest falsifier for the top items:** the §5.2 four-arm stream decomposition. One ~30 min box job decides both rank 1/2 (feed vs structure) and kills or keeps every barrier-free MoE idea. For rank 3/4 there's a free desk check first: from 0235/0374 stamps, measure qkv-end → attention-first-useful-load at d1s/v1s. If attention is already within ~0.3 µs of qkv's end (np2b shows −2.2 µs overlap), P-a/P-b's front half is ≤ +0.2% and isn't worth building.

## 12. T3 cross-check (t170u)

- Checked dev/research/mailbox/to_kernellab/ at 13:15 CET: only `20261029-1311_megakernel_started.md` (T3 started a desk megakernel study; box OFF per Yannic ~12:08 UTC).
- dev/research/megakernel/ holds `BRIEF_kernellab_2026-10-29.md`, `trace_parse.py`, `trace_tables.json` (keys v2bw4, stack8b), all 13:12 CET. **No T3 results/conclusions yet**, so nothing to cross-check.
- When idle_budget / design_* / prior_art_* land, compare them against §6 (idle budget table) and §9 (partition table). In particular, check whether T3 finds a boundary where an in-kernel handoff measures < 0.6 µs. That would overturn the "full-row boundaries don't pay" rule.

## Sources

- **Repo (relative to the repo root):**
  - dev/research/GROKBOT_answer_2026-10-29e_top_teams_gap.md
  - dev/kb/moe_w4a16.md
  - dev/kb/decode_layer.md
  - problems/moe_w4a16/r21/HANDOFF.md
  - problems/moe_w4a16/TASK.md
  - problems/decode_layer/TASK.md
  - problems/decode_layer/rebase/ROOFLINE_np2b.md
  - problems/decode_layer/stack/NEXT_LEVERS.md
- **Jobs:** 484c98915dbc4045, aa9d638b, f0f80812, 78cb3f9e, f9f17633, 537aa759, 0235/0236/0245/0251/0253/0284/0293/0335/0374/0375/0443/0518/0519/0547/0572/0589.
- **Web:**
  - arXiv 2609.04244 (MonoMoE)
  - deepseek-ai/DeepGEMM PR #304
  - NVIDIA TensorRT-LLM moe_kernels.cu, PRs #3294, #16849
  - sgl-project/sglang fused_moe_triton
  - Hazy Research "No Bubbles" blog
  - arXiv 2512.22219 (MPK)
  - arXiv 2506.04667 (FlashDMoE)
