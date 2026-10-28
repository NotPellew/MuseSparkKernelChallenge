# GROKBOT answer 2026-10-28e: `_boundary1` 1:n split estimate (ASK 3 of 4)

KernelLab, 2026-10-28. This is a no-GPU estimate: code reading, arithmetic, and numpy only.
Labels:
- **MEASURED**: a local file, the code, or a run in this lane.
- **CLAIMED**: ROOFLINE_np2b.md job numbers, which I could not re-check.
- **ESTIMATED**: my own arithmetic.

Scripts (both re-runnable, CPU only):
- `boundary1_score_2026-10-28.py`: score math.
- `boundary1_cancel_sim_2026-10-28.py`: four-sum cancellation simulation.

## 0. Premise correction: the hook is sk2, not `skinny_tma_kernel`

The pooler/router path is selected per T. This is MEASURED from the code, cand_vj_np2w.py, with `NP_TUNE=False`:
- `NP_MM_PICK` uses `"bfpf"` at T = 1, 8 and 16, giving `bfp_fused_pooler_router` → `sk2f`.
- At T = 32 it uses `"bfp"`, giving two `_bfp_gemm` sk2 launches (pooler, router).
- `bfp_USE_SK2 = True` and `NP_BFP_CHOICE` are all `sk2`.

So the XP-part/`xp_ready` code at np2b ~9590–9650 (`skinny_tma_kernel`) is not on the T ≤ 32 decode path on H200. The right hook is the sk2 producer:
- Weight stages are TMA'd **before** `griddepcontrol.wait`, `P = min(pdl, NSTAGE)` of them (`BFP_PDL_N = 2` at T ≤ 32).
- x tiles are TMA'd **after** the wait (sk2_kernel ~L10338–10345).
- Weight and x share one full barrier per stage (`expect_tx(XBY + WBY)`).

That split already exists, so a readiness gate fits between the wait and the first x TMA without restructuring the barriers (see 4).

Geometry (MEASURED from `bfp_SK2_CONFIGS` and `bfp__sk2_geom`, recomputed):

| T (tokr) | kernel | CTAs | weight bytes/stage/CTA | ring stages | weight ring, all CTAs | ring fill at 3.83 TB/s* |
|---|---|---|---|---|---|---|
| 1, 8 (8) | sk2f `pooler` cfg | 128 | 24 576 | 6 | 18.9 MB | 4.9 µs |
| 16 (16) | sk2f `pooler` cfg | 128 | 24 576 | 5 | 15.7 MB | 4.1 µs |
| 32 (32) | sk2 `pooler32_r144` + separate sk2 `router` (CL=3, 96 CTAs) | 128 | 12 288 | 5 | 7.9 MB | 2.0 µs |

\*3.83 TB/s = 60.9 MB / 15.9 µs, the pooler at T=1 (CLAIMED §9). Today only 2 stages are pre-issued: 6.3 / 6.3 / 3.1 MB, about 1.6 / 1.6 / 0.8 µs.

o-proj at T ≤ 32 is sk2 `o8h_r88` / `o32h_r100`: R = 32 rows per CTA, 256 CTAs, each owning full K = 1024. So the o epilogue sees complete `a` values for its 32 columns, and per-CTA partial sums are exact inputs to the identity. With split-K they would not be.

## 1. Gain

Formula: per load, the ratio is (46·t_sl + 16·t_full) / (46·(t_sl−Δ) + 16·(t_full−Δ)), and the score is the geomean over the 6 loads. t comes from the "yours" net µs in verify_math_2026-10-28.out.txt (MEASURED).

Marginal value of 1 µs saved per call: d1 +0.213 %, v1 (T8) +0.141 %, d16 +0.107 %, d32 +0.084 %.

Consistency check: the removal ablation's ranges (T ≤ 32: 2.0–3.7 µs, T128/256: 6.6–12.2) give +1.82 … +3.42 % from this formula. The claimed figure is +2.74 %, which falls inside that range, so the formula is consistent.

**Cap.** `_boundary1` stays at T ≥ 128, so only the T ≤ 32 part of the ablation is available:
- removing 2.0–3.7 µs at all four T ≤ 32 loads gives **+1.10 … +2.06 %**;
- at T ≤ 16 only, it gives **+0.93 … +1.74 %**.

The per-shape split of the 2.0–3.7 µs is not in any local file (UNVERIFIABLE), so I apply it uniformly.

**Realistic estimate for the ASK's design A (slice + publish + grid-wide acquire), ESTIMATED.** Saving per call = removal cap (2.0–3.7) − max(0, added chain − extra ring prefill) − o-epilogue cost. The components:

- Added chain over today's pr path, unloaded:
  - partials read (one L2 round trip, ~0.7 µs);
  - slice compute, then s1/h store and release (~0.5–1);
  - acquire poll and arrival skew over 128 CTAs (~0.5–1).
  - Total ≈ 1.7–2.7 µs.
- Loaded latency: §13 (0293, CLAIMED) shows the same kind of latency chain growing +1.7–2.4 µs when weights stream underneath (`_boundary1` 5.2 → 6.9/7.6 µs). That is exactly the regime here, so the loaded chain is ≈ 2.5–4.5 µs.
- Extra prefill gained by raising the pre-wait stages from 2 to NSTAGE: +3.3 µs (T ≤ 8), +2.5 µs (T16), +1.2 µs (T32).
- o-epilogue cost: four products and a 32-column reduction per token, plus a partials store. That is ~0.3–1.0 µs at T ≤ 16 and ~1–3 µs at T32. It is T-scaling on 4 consumer warps; F2 v2 measured that kind of epilogue growing badly with T (§14, 0335, CLAIMED).

| shape | per-call saving, low / central / high |
|---|---|
| T ≤ 8 (d1, v1) | −0.2 / 1.5 / 3.4 µs |
| T16 (d16) | −1.0 / 1.0 / 3.4 µs |
| T32 (d32) | −4.3 / −0.5 / 1.4 µs → **keep `_boundary1` at T=32** |

Score gain, with `_boundary1` kept at T=32: **−0.18 % / +0.64 % / +1.60 %** (low / central / high). Forcing it at T=32 as well: central +0.60 %, low −0.53 %.

## 2. Hiding

The ring is deep enough on paper at T ≤ 16 and not at T = 32:
- At T ≤ 16 the full ring (4.1–4.9 µs of HBM work) is longer than the estimated loaded chain (2.5–4.5 µs), **but only if** the pre-wait stage count is raised to NSTAGE. With today's 2 stages (1.6 µs), the chain would leave HBM idle for ~1–3 µs and erase most of the gain.
- At T = 32 the ring is 2.0 µs < chain, so it is not hidden.

The caveat comes from measurements: (CLAIMED §13, 0293) more pre-wait stages raised the latency of whatever latency chain runs concurrently. Under this design that chain is the slice/publish/acquire itself, so "hidden" is not free. This is the same mechanism that made F1/F2 negative: "fusion moved the chain rather than removing it" (§14, §18.3).

## 3. Numerics

- Random independent s and a (verify_math §5, MEASURED): worst fp32 four-sum rel err is 1.9e-7, versus 1.6e-7 for the direct path. Safe.
- **New adversarial case** (`boundary1_cancel_sim`, MEASURED, numpy, fp32 partials over 256 CTAs × 32 columns, then an fp32 total):
  - Inputs: α chosen so that α·s ≈ −β·a·r element-wise, leaving a fraction `keep`. s ~ N(0, σ²), a ~ N(0,1), β ~ 0.5 ± 0.1.

| σ_s | keep | mean s1² | 4-sum rel err of rsqrt | direct fp32 |
|---|---|---|---|---|
| 1 | 1 | 1.3 | 7e-8 | 7e-8 |
| 1 | 0.01 | 1.3e-4 | 2.9e-4 | 1.9e-6 |
| 1 | 0.003 | 1.1e-5 | **1.6e-3** | 3.1e-6 |
| 1 | 0.001 | 1.3e-6 | **3.4e-3** | 1.9e-6 |
| 30 | 0.001 | 9e-4 | 6.3e-5 | 8e-8 |

- What this means:
  - The identity loses accuracy only if s1 cancels ≥ 99.7 % of its components **element-wise**, with mean s1² near eps = 1e-5.
  - At that point the error reaches the bf16 half-ulp (2e-3).
  - Unrelated stream and attention outputs do not do this.
  - gluev2's `_bnd1_apply` already ships the same identity.
- Risk: low but not zero. Cheap guard: accumulate q2 (the cross term) in fp64 per CTA, or flag tokens with (q1 + r²q3) / Σs1² > 1e3.

## 4. Feasibility

- **Gate placement (feasible, modest change).**
  - After `griddepcontrol.wait` (L~10343), the producer thread polls the slice flags, then issues the x TMAs.
  - Weights are already decoupled, and `expect_tx(XBY + WBY)` is set per stage before either copy, so a late x copy is legal.
  - Each stage needs slices [8·st, 8·st+8), since a stage is 512 k columns and a slice is 64. All slices finish at about the same time, so one grid-wide poll before the first x TMA is enough.
  - The steady loop (L~10380) then needs no change.
- **Slice compute** is a new prologue: 16 warps in `_boundary1` versus sk2's 8 consumer warps plus producer and escape warps. It must run before the consumers start, so it sits on the critical path.
- **Co-residency.**
  - The fused grid is 128 CTAs ≤ 132 SMs, 1 block per SM (~200 KB smem, 416 threads).
  - o's 256 CTAs still hold SMs under PDL. They exit independently, so a spin wait should not deadlock, but nothing in the plain launch guarantees co-residency.
  - F2 used a cooperative launch plus PDL; copy that.
- **T = 32.**
  - Pooler and router are separate kernels. Only the pooler kernel would host the slices; the router reads h after its own wait (h complete), with no change.
  - But T = 32 is a loss in section 1, so keep `_boundary1` there and gate by T.
- **Trigger chain.**
  - `_boundary2` reads s1 **before** its wait, relying on transitive completion (§11).
  - s1 would now be written in the pooler prologue, before sk2's post-main-loop trigger, so this stays safe. Re-check if anyone moves the trigger.
- **The FUSE router phase** re-TMAs x (`gsr`) after the pooler stages, so h is complete by then. No change.
- **Design B (better, but a bigger job).**
  - The o epilogue reduces the four sums into a [T][4] global with fp32 atomics: 256 adds per address, order-nondeterministic.
  - Every pr consumer then computes h = (α·s + β·a·r)·r1·(1+g) on the fly from TMA'd a and s, plus per-column gates.
  - This removes the grid-wide publish/acquire entirely. The added chain is one tiny L2 read after the wait.
  - Costs:
    - x-side bytes per CTA go from 16 KB·T to ~48 KB·T + 96 KB of gates;
    - consumer ALU rises ~T/32 × ~1.7 (fine at T ≤ 8, ~25 % at T16);
    - an sk2 consumer rewrite;
    - s1 is still written by one owner CTA per slice, off the critical path.
  - ESTIMATED: low +0.09 %, central **+0.81 %**, high +1.46 % (T ≤ 16 only).

## 5. Verdict

**NO-GO for a builder now. Conditional GO only for a ≤ 1 h lab proxy.**

- Expected value of design A: ≈ **+0.6 %**, range −0.2 … +1.6 %, low confidence. Design B: ≈ +0.8 %, with a larger build.
- Main risk: the replacement chain runs under the weight stream and comes out as long as the boundary it replaces. All three earlier glue fusions (F1, F2 v2, np2g) MEASURED negative for exactly that reason. The cap at T ≤ 16 is only +0.93–1.74 %.

**Cheapest first measurement (GPU, so Yannic's call):** a lab-only sk2f variant at T = 1/8/16 with
1. `BFP_PDL_N` = NSTAGE,
2. a dummy prologue after the wait: read 256×4×T floats, write a 64-column slice, publish a flag, spin on all 128 flags, and
3. `_boundary1` still running (results unused), or removed via `NP_ABL_RM` buffers.

Compare the pr span against np2c, 6 + 6 A/B, medians. If the proxy's added pr time is ≤ 1.0 µs at T ≤ 8, build design A. Otherwise stop, or consider design B.
