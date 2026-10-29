# 29f: MoE fixed cost: wait-point inventory, lever 1 design, lever 2 verdict (2026-10-29, Europe/Berlin)

Base: hard5 `problems/moe_w4a16/rebase/cand_vj_hard5.py` md5 b5569bc7 (judge 2.3197x), plus c1 (`unitready/cand_push_c1.py` 91fa031c, box B/A 0.9924).
Labels: MEASURED = a job, log or stamp; MODELED = arithmetic on measured inputs; ESTIMATED = judgement.
Every number cites its source. No GPU was used.

## TL;DR

1. **Lever 1 as written (issue the first weight stage before routing) is mostly already in hard5, and its remaining forms have been measured and lost.**
   - The small builds (bs1/8/16) already pre-issue 2 units after one `topk_ids` load (FAST1, l.3332-3429).
   - Stamps show entry → first weight issue = 0.77 µs and first-weight wait = 0.13 / 0.00 / 0.00 µs at bs1/8/16 (MEASURED, job 0285, `constant/HANDOFF.md:22-29`). There is nothing left to hide at the start.
   - More pre-issue was a REAL LOSS: FAST1=3 gave 1.0051 (0290).
   - At WGS sizes (bs32/128/256), the first weight issue comes 4.6 / 6.1 / 8.7 µs after entry, with 2.3 / 2.0 / 1.8 µs of exposed first-weight wait. That is the only real start bubble.
   - Exact-plan pre-issue during the x gather was tried there (wgspre, 0294) and was a REAL LOSS at 1.0064.
   - Per-expert readiness instead of the grid barrier was also a REAL LOSS: tinyready 0320 at bs8/16, readyall 0330 at 1.0059. Fitted cost tables lost too (0364, 1.0041).
2. **The measured fixed cost sits in the TAIL, not the start.** Medians of per-CTA stamps (job 0285, instrumented, debug-inflated):

   | | bs1 | bs8 | bs16 | bs32 | bs128 | bs256 |
   |---|---|---|---|---|---|---|
   | route | 2.6 | 2.6 | 3.1 | 2.3 | 2.6 | 3.8 µs |
   | grid-barrier wait | 1.5 | 2.7 | 3.2 | 5.1 | 5.4 | 9.3 µs |
   | final pass | ≈0 | ≈0 | ≈0 | ≈0 | 2.6 | 4.9 µs |

   - At bs1, phase B starts 1.5 µs after the last A finish and 4.1 µs after the median A finish (0443).
   - The B-end spread that sets the barrier is **systematic per CTA** (sd 1.0-2.1 µs vs random 0.4-0.9; `unitready/DESIGN.md:15-23`).
3. **Lever 2 folds into lever 1. Our steady feed is already at the stream ceiling of the node the probe ran on.**
   - The aa9d638b rates are `bytes / (graph time − empty graph)` (`r21/cand_r21b_lab.py:6196`). They include the probe kernel's own launch, ramp and tail, but no routing.
   - On the same node, a contiguous 512 MB copy ran at 4.04-4.09 TB/s and the bs32 touched-expert interleaved copy at 3.98-4.05 (`problems/moe_w4a16/NOTES.md:46-52`). So the access pattern costs ≤2%.
   - A linear fit across the probe sizes gives **2.1 µs + MB/4.07 TB/s** (MODELED). That marginal rate equals our kernel's fitted marginal of 4.08.
   - The 4.4 figures (78ea6fad 4.38-4.41; guild 4.42-4.49) come from **other nodes**. They are node variance, not a layout effect. No `prepare()` relayout is justified.
4. **The realistic MoE score from lever 1 is ≈2.36-2.42, central 2.39 (MODELED, below).** That is close to the 2.40 stop line, so the stop rule matters.
5. **New structural finding (MODELED): with our bytes, a kernel that only streams has a ceiling of 2.73x.**
   - "Only streams" means no route, no MMA, no combine, at 2.1 µs + MB/4.07 per shape.
   - The leader's 2.689 is 98.4% of that ceiling. A full MoE kernel almost certainly cannot get that close on such a node.
   - So the leader most likely benefits from (a) a faster node, or (b) fewer bytes, rather than from a smaller fixed cost alone.
   - On (a): SGLang's Marlin path is not purely bandwidth-bound, so a run on a 4.45 TB/s node raises a bandwidth-bound kernel's ratio. 4.45 with R 8.6 already gives 2.677x (29e table). This is ESTIMATED and testable: record the node's 512 MB calibration next to every okc check.
   - On (b): codes are uniform random, 4.000 bits each, so they cannot be compressed. Scales are log2 ~ N(7, 0.4) E4M3 (`nvfp4.py:105-128`), about 3.7 bits of entropy out of 8. Ideal coding saves at most ~5.9% of bytes, and the 5-bit M10 form was already measured as a loss (29b §2.5).

## A1. Wait-point inventory (hard5 b5569bc7, standalone judge problem)

The stamps are from `0285-kimi-moec-phased`: medians of per-CTA durations, cold-L2 graph replay, `OKC_DEBUG` `%globaltimer` stamps. The debug stores add "several µs" at some shapes (`constant/HANDOFF.md:18`). The rows locate the exposed phases; they do not add up to a total.

| # | wait point | code (hard5) | skinny TINY/TINY2 (bs1/8) | MID (bs16; c1 moves bs16 to WGS) | WGS (bs32/128/256) | label |
|---|---|---|---|---|---|---|
| 0 | graph node + cooperative/PDL launch | l.3746-3853 | not in the fit's R? see A3 | same | same | MEASURED: coop == plain per replay, 4.11 vs 4.11 µs (`NOTES.md:196`, local) |
| 1 | `griddepcontrol.wait` | l.3321 | ≈0 standalone (no compute predecessor) | ≈0 | ≈0 | ESTIMATED |
| 2 | `topk_ids` load → first weight issue (FAST1) | l.3332-3429 | 0.77 | 1.54 | — | MEASURED 0285 |
| 3 | first-weight wait | ring | 0.13 / 0.00 | 0.00 | 2.30 / 2.05 / 1.79 | MEASURED 0285 |
| 4 | `route()` table rebuild | l.3478 | 2.56 (eid 1.28, count+plan 0.77, pos 0.26) | 3.07 | 2.30 / 2.56 / 3.84 | MEASURED 0285; hidden behind 2 pre-issued units at small M (2×36 KB×132 ≈ 9.5 MB ≈ 2.3 µs of stream, MODELED) |
| 5 | WGS jrow scan + `wgs_gather` + `wgs_ranges` + WS_JOIN | l.3500-3524 | — | — | entry→issue 4.6 / 6.1 / 8.7 minus route | MEASURED 0285 |
| 6 | A→B readiness (doneA spins) | l.1205/1507/2061/2335; WGS xready/doneAs l.2856/2859 | bs1: B starts 1.5 after the last A, 4.1 after the median A; bs8: 55.0-56.1 vs 52.5/55.0 | 54.0-55.6 vs 53.0/54.5 | per-stage doneAs; an ideal no-stall model saves only 0.5-2.5 µs | MEASURED 0443 (hard3), decode 0415 re-analysis (`unitready/DESIGN.md`) |
| 7 | pre-barrier join | l.~3545 | 0.26 | 0.26 | 0 | MEASURED 0285 |
| 8 | grid barrier (atomic + `ld_acquire` spin) | l.3564-3572 | 1.54 / 2.69 | 3.20 | 5.12 / 5.38 / 9.34 | MEASURED 0285 (waiting on the slowest CTA, not the atomic itself) |
| 9 | counter reset | l.3575-3583 | 0-0.26 | 0 | 0.26 | MEASURED 0285 |
| 10 | final combine | l.3585-3721 | 0 | 0.26 | 0.13 / 2.56 / 4.86 | MEASURED 0285; decode T256 6.6 (`bs256/HANDOFF.md:13`) |

**Reconciliation with R = 8.6 µs (MODELED).**
- The fit's intercept is the uninstrumented total minus B/4.08. The probe fit (A3) says a pure stream kernel already pays ≈2.1 µs of launch, ramp and tail. That leaves ≈6.5 µs of MoE-specific fixed cost.
- **Small M:** items 2-4 are almost entirely hidden (route overlaps the pre-issued stream). The exposed part is A→B ≈1.5 + barrier ≈1.5-3.2 + pre-barrier and reset ≈0.3, total ≈3.5-5. Plus the stream ramp 2.1 gives 5.6-7.1. The rest of the 8.6 is the bs1 B phase being latency-bound: 12 µs instrumented for ~1/3 of the bytes.
- **WGS:** first-weight wait ≈2 + barrier 5-9 + final 0-5 + ramp 2.1 = 9-18 µs, against 8.6 + residual. This agrees with the bs256 skip arm: route + gather + barrier + final ≈ 19.4 µs upper bound with a cold ybuf (`bs256/HANDOFF.md:177`).
- So **R is not one number**: ≈6-7 µs at small M and 9-18 µs at WGS. The single 8.6 fit hides that the large shapes carry a bigger tail. The biggest single item is the grid-barrier wait at WGS, which is CTA spread.

## A2. Lever 1: concrete design (re-aimed at what is exposed)

There is no start bubble to hide at bs≤16, and WGS pre-issue lost. So lever 1 becomes "**cut the tail and the WGS start without adding work to the critical CTAs**":

- **L1a, WGS speculation-consistent start (bs32/128/256).**
  - The planner assigns each CTA's first unit to a static (expert e = cta mod 32, w13 row-block r = cta div 32) whenever expert e is touched.
  - The weight producer issues that stage at entry, before `route()`. It issues on the 32 local expert ids, a legal superset; the code is `cp.async.bulk` of 36,864 B into ring slot 0.
  - Wasted bytes come only from CTAs whose expert is untouched. Touched experts: 16.2 / 22.6 / 24.8 of 32 at bs32/128/256 (touched MB ÷ 28.3 MB per expert, MODELED). Waste is 132 × (1 − f) × 36 KB = 2.4 / 1.4 / 1.0 MB, ≈0.6 / 0.35 / 0.25 µs of stream.
  - Latency hidden: up to the 1.8-2.3 µs first-weight wait on the matching CTAs (51% / 71% / 78% of the grid).
  - Net, MODELED: −0.6 / −1.0 / −1.0 µs. It is gated on not repeating 0294's loss. 0294 kept WS_JOIN semantics; the cause of its loss is **unknown** (`constant/HANDOFF.md:57`), so smoke-test register and war counts first.
- **L1b, tail: replace the WGS grid barrier + final pass with per-token last-arriver combine.**
  - A CTA finishing B for a token bumps `tokcnt[t]` (`atomicAdd` after `__threadfence`). The CTA that sees count == routes_local(t) does that token's RMSNorm-weighted combine.
  - This removes the barrier wait (5.1 / 5.4 / 9.3 µs instrumented) where the slow CTAs no longer gate other tokens. The tail is then max over tokens, not max over CTAs.
  - Readiness counters replaced the barrier at bs8/16 before and lost (0320). There the B units span the whole K and every token depends on every CTA. At WGS a token's final depends only on its own experts' B columns. So this is a different dependency graph; per-expert readiness was tried, per-token completion was not.
  - MODELED: −2 / −3 / −4.5 µs at bs32/128/256, including the final-pass overlap (FINC is a smaller cousin, +0.1-0.3%).
- **L1c, static B rebalance (CTA spread is systematic).** This is mp6 / phase-A finisher territory, already queued by T3 (kimi-mp6). It is not duplicated here.

**Expected scores (MODELED, applied to c1 per-shape times 24.93 / 97.74 / 125.5 / 68.4 / 182.6 / 222.5 µs; c1 = 2.3377):**

| case | savings bs1/16/32/8/128/256 (µs) | MoE geomean |
|---|---|---|
| low | 0.5 / 0.5 / 1.0 / 0.8 / 1.5 / 2.5 | 2.363 |
| central | 1.0 / 1.0 / 2.0 / 1.5 / 3.0 / 4.5 | **2.388** |
| high | 1.5 / 2.0 / 3.5 / 2.5 / 5.0 / 8.0 | 2.422 |

Reaching 2.40 needs ln(2.40/2.3377) = +2.6% over c1.

**Stop rule:**
- If by **end of Oct 30 (Europe/Berlin)** no L1a/L1b A/B shows an aggregate REAL WIN ≥ 1.0% over c1 at the WGS shapes, stop the fixed-cost lane.
- Equivalently, stop if the board does not project ≥ 2.40.
- Any REAL LOSS at a single shape means do not stack it.

## A3. Lever 2 verdict

- **Does 4.45 / 3.84-4.05 include launch or route?**
  - The aa9d638b numbers are net of an empty graph, so they include the probe's launch and ramp but not routing. The fitted intercept across sizes is **2.1 µs** (MODELED from `NOTES.md:46-52`; bs1 71 MB @3.71, bs8 212 @3.905, bs16 297 @3.92, bs32 467 @4.015 TB/s).
  - The 4.42-4.49 (`dev/kb/infra.md:145`, guild comment) and 4.38-4.41 (78ea6fad) are plain copies on other nodes.
- **Is our steady feed already at the ceiling?** Yes, on the aa9d638b node class.
  - Contiguous calibration was 4.04-4.09 on the same node, and the marginal rate is 4.07, equal to our kernel's 4.08 fit.
  - The okc-box `moe_feed` also gives steady feed 3.57 ≈ flat touched stream 3.6.
- **Conclusion: lever 2 folds into lever 1. No relayout.**
- **Little's law check:** 4.07 TB/s × ~1.0-1.3 µs latency ≈ 4.1-5.3 MB in flight, or 31-40 KB per SM. The hard5 ring is 3 × 36 KB = 108 KB per SM, already above that.
- **New action instead (cheap, no build):** log the node's 512 MB calibration in each okc check, so node-variance effects on score are visible (see TL;DR 5).

## Builder spec (1 page)

**Build:** L1b first, then L1a, both on c1 (91fa031c), in the WGS build only (`OKC_WGS`). Skinny builds stay byte-identical.

1. **L1b.**
   - Per-token completion counters live in scratch after `xready`, with generations alternating like tinyfix. Use the `p.doneA + (S.gen&1)*128` pattern and the 0343 lesson: select the generation after the first join.
   - The last arriver per token does the WGSFINSS 2-pass combine for that token.
   - Delete the WGS grid barrier and FINPF only when no other cross-CTA state needs it. Audit the counter reset (l.3575-3583): it must move to a generation scheme.
2. **L1a.**
   - Static first unit per CTA, issued before `route()`.
   - Change `wgs_ranges` so a CTA whose static expert is touched starts its range with that unit. Balance the remainder.
   - Untouched experts: the CTA invalidates its slot (mbarrier wait, then discard).

**Gates:**
- smoke all shapes plus nearby shapes (bs 9-64);
- changing-input soak including M=385;
- synccheck and memcheck;
- 0 spills, war ≤ hard5;
- `vj_ab` paired A/B (6 blocks + A/A) on c1, plus the new multi-seed knob (1b5f45a7) at bs128/256.

**Success:** aggregate REAL WIN ≥ 1.0% and no per-shape REAL LOSS. Projected ≥ 2.37 alone, ≥ 2.40 with mp6.

**Box line:** H200 devbox `vj_ab` (exact hard5/c1 base); a `phase_lab.py` stamp run before the A/B to confirm the barrier wait drops. Then one okc check, logging the node's 512 MB calibration.
