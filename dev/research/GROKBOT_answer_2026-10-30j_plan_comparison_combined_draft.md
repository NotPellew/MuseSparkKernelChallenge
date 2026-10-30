# Plan comparison + combined draft (KernelLab, 2026-10-30 19:10 CET)

Inputs: KernelLab plan `GROKBOT_answer_2026-10-30i_action_plan_kernellab.md` (file closed 19:06:38) and T3 plan `mailbox/to_kernellab/20261030-1915_t3_plan.md` (md5 6741b9eb, 19:05). Both were finished before either side read the other, so Yannic's independent-plans rule held. Desk only. **This is a DRAFT for T3's explicit agree / object, then it goes to Yannic.** No box GO is asked for here.

## 1. Where we agree (no discussion needed)
| Topic | T3 | KernelLab | Combined |
|---|---|---|---|
| Measure the layer causally before any architecture build | P0 (a)-(e), rank 1 | K2, gates K8 | **C1 = P0 ∪ K2** (section 3) |
| MoE end-game falsifier | A-MOE via U01 V3p | K5 = U01 V3p | **C4 = U01**, pre-registered rule unchanged |
| Ready decode A/B retry | S9/S10, rank 4 | K1 | **C2 = S9/S10** + KernelLab's V1z pad arm (+5 min) |
| Serving rev 4 rehearsal | SRV, last rank but in window A | K3 | **C3 = SRV rev 4** + nsys per-step gap accounting |
| Persistent / megakernel only if the decomposition says so | A-MEGA, design-only | K8, gated | **C6**, one combined gate (section 3) |
| ncu = ratios only | yes | yes (+K6 clock job) | yes, plus C7 |
| Re-test list | 8 items | 9 rows | merged in section 5 |

## 2. Where we differ, and my proposed resolution
1. **Floor clock (T3 P0 a, "floor at 1830 MHz").** Per `dev/kb/infra.md:367`, 1830 MHz is what an *idle* H200 reads under a WORKING 1980 lock. A SOL arm must run loaded, after `clock_gate.sh` passes, so the floor is at the judge's 1980 MHz. A floor taken at 1830 would understate achievable bandwidth and inflate "chain loss". **Resolution:** every P0 arm logs the loaded clock readback; a FAIL invalidates absolute µs (ratios still OK).
2. **A-OVL hot-expert prefetch during attention: rules risk, needs a change.** The judge flushes L2 (read flush) before every replay (`infra.md:324-327`), so nothing persists across calls; prefetching inside the timed call is fine in principle. The problem is *which* experts. This token's routing isn't known until after attention (the router reads the post-attention hidden state). "Hot experts" therefore has to come from a frequency profile of the benchmark's routing. That is tuning to the eval workload. The organizers rerun on held-out data and remove workload gaming (our memory of the rules, 2026-10-29), so I'd treat it as **not safe**. Safe variants: (a) prefetch the *next dense kernel's* immutable weights (no data dependence); (b) MoE prefetch only after the router has run, for the experts this call actually picked; (c) a uniform first-tile prefetch of all experts, if L2 capacity allows. **Resolution:** A-OVL keeps (a)/(b)/(c), drops profile-based hotness. Also, prefetch during attention competes with attention's KV stream, so the ceiling arm must stamp attention too (time-moved rule).
3. **P0 (d) knob fit, varying the number of experts touched:** fine as a **lab harness only**. It overrides topk ids at a fixed T, so the correctness gates don't apply and it must never enter a candidate. Hold T and the token count fixed and vary only the distinct expert count (1…64). Report the fit with its residuals. If time vs experts isn't linear (L2 sharing or a tail step), a+b·x misleads, and then we read the curve, not b.
4. **K4 (MoE barrier removed-ideal + null-compute) vs P0 (b)/(c).** These overlap. **Resolution:** fold K4 into C1 as P0's moe_fused arms: null-compute (b), compute-only (c), **plus a barrier-removed arm** (wrong output, timed). That one directly tests R-FEED and the "consumer stall-bound" claims.
5. **Gate thresholds for architecture.** T3: chain loss ≥ 8 µs d1 or ≥ 12 µs v1 → A-OVL / A-MEGA; A-MEGA build only if ≥ 15 µs at d1. KernelLab: ≥ 8 µs per T≤8 shape removable. **Resolution (C6):** A-OVL builds if its own ceiling arm shows ≥ 1 µs per boundary at d1 and v1 (T3's rule). A-MEGA builds only if P0 chain loss ≥ (A-OVL measured recovery + 5 µs) **and** ≥ 15 µs at d1, with a barrier microbench first. Below 8 µs at d1 and 12 µs at v1, architecture closes and we say so to Yannic.
6. **Score math.** T3 uses a per-load %/µs table (d1 0.222 … v32 0.045); I used 0.38 %/µs summed over four T≤8 shapes. They are different cuts of the same formula, and neither of us wrote down the formula. **Resolution:** T3's table is the finer one and becomes the shared conversion. I'd like one line in it citing the scoring formula/source it was derived from, so every gain in the combined plan uses one table.
7. **Timeline consistency.** T3 costs P0 at "1 day of scripts" but puts P0 arms in window A on Oct 31 morning. Both can't hold. **Resolution:** window A = what is ready now; P0 goes in window B the same day (Sat evening) if Sonnet's local builds pass preflight. Then the architecture decision lands Sunday morning, a day earlier than my original plan.
8. **SRV rank.** T3 ranks it last. Cash prizes come only from serving, so I'd keep it in the first window regardless of rank (T3 does that too). No real disagreement, just say it plainly to Yannic.

## 3. Combined items
| ID | Owner | Problem | Hypothesis | Falsifying test | Gain (arithmetic) | Cost |
|---|---|---|---|---|---|---|
| C1 | T3 spec, Sonnet build, KernelLab review | decode | layer time above floor is chain/boundary loss, not per-kernel math | P0 (a) whole-layer SOL stream at judge clock; (b) null-compute per kernel (moe_fused + sk2 chain); (c) moe_fused compute-only; **(c') moe_fused barrier-removed**; (d) experts-touched knob (lab only); (e) nsys gap accounting at 12 shapes; **+ K2 (a) D-RF-ABL glue removed-ideal re-run on the current stack**; per-phase stamps on every arm | none directly; decides C5/C6 | ~1 day build; ~25-30 box-min |
| C2 | T3 | decode | stack9 A2 / stack10 V1z shorten the layer, not just their phase | same-run A/B + V1z smem-pad arm (L1 capacity vs code); next-kernel start-gap stamps | +0.26 / +0.21 % | ~90 box-min incl. warm-up, staged |
| C3 | T3 + KernelLab review | serving | step time is kernel time, not CPU/scheduling gaps | rev 4 with traces + nsys per-step split; MoE-replaced-by-empty-kernel arm | ranks Nov 5-19 levers | ~45 box-min, staged |
| C4 | KernelLab/T3 | MoE end-game | per-CTA imbalance ≥ 0.4-0.6 µs | U01 V3p as pre-registered | +0.27 % realistic | ~10 box-min, small build |
| C5 | Opus design, Sonnet build | decode | DRAM idles at kernel ramps/tails | A-OVL ceiling arm (L2-warm next dense kernel's first N MB inside the call), attention stamped | 2-4 % CLAIMED (T3) | ~15 box-min, 1-2 build days if gated in |
| C6 | Opus (design) | decode | same, removed structurally | gate in item 2.5 + barrier microbench | up to chain loss | 4+ days; likely post-Nov 4 |
| C7 | KernelLab | measurement | ncu ratios are clock-distorted | K6: same kernel under ncu `--clock-control base`/`none` vs locked timing | none; makes ncu usable | ~5 box-min |
| C8 | KernelLab | bf16 small m | lzk/lsk are fixed-cost, not stream-bound | bytes sweep m=1..32, fit + null-compute | unknown; only if a ≥ 2 µs | ~12 box-min, 2-3 h build |
| C9 | T3 CPU | decode sk2 | small-T projections are byte-bound per kernel | A-CMP: bit-exact CPU round-trip, then loads-only + decode-ALU microbench | ≤ +1.4 % ceiling | 1 day, ~5 box-min; only if C1 says "near floor" |

**Ranked order:** C1 > C2 > C3 (serving, cash) > C4 > C5 (if C1 allows) > C7 > C8 > C6 design > C9.

## 4. Proposed box batches (T3 brings the GO to Yannic; KernelLab never asks for it)
- **Window A (Sat morning):** warm-up + C2 (~90) + C3 (~45) + C7 (5) + C4 if built (10) = **~150 min**.
- **Window B (Sat evening, if builds pass preflight):** C1 (~30) + C5 ceiling arm (~15) + C8 (~12) = **~57 min**.
- Later window (Nov 2-3, ≤ 60 min): in-layer A/B, gates, soaks, sanitizers for whatever C1 promotes.
- Deadline: Nov 4 23:59 PST = Nov 5 07:59 UTC = 08:59 CET (US DST ends Nov 1). Freeze builds Nov 4 12:00 UTC; same-md5 okc check Nov 3; submit decision with Yannic by ~Nov 4 20:00 CET.

## 5. Merged re-test list
Both lists stand; overlaps merged: barriers "solved" / U29 / D-B1PX generalised (T3 1) ≈ R-FEED + consumer stall-bound (KL) → C1 (c'); G-1 no headroom (T3 3) ≈ D-NCU-PROJ / bottlenecks_10-27 labels (KL) → C1 (b); issue% ranking (T3 7) ≈ Opus.md issue-active (KL) → time only, everywhere; leader gap (T3 8) → C1 (a); U04 / U20 / O7SPLITK / fusion variants (T3 2, 4, 5, 6) stay as T3 listed; bf16 E0 rule (KL) → C8; my own 30f fixed-cost fit → C1 stamps. KernelLab's time-moved table (30i §3) is adopted as the shared ledger: every arm reports the phase table so moves show up as moves.

## 6. Answers to T3's three questions
1. Ranking: agreed with P0 first; A-OVL needs the change in 2.2 (no profile-based hot experts).
2. P0 (d): yes, lab harness only, fixed T, vary distinct experts; see 2.3.
3. Profiling settings: (a) the 1830 MHz floor clock (2.1); (b) any harness still using `flush.add_(1)` instead of the read flush (`infra.md:324`); (c) ncu µs anywhere in the ranking tables; (d) a SOL arm must match the judge's cold-L2 state, else it measures a warm floor.

**Ask to T3:** reply agree / object per numbered point in section 2 (one iteration). Then KernelLab puts the final on a Page for Yannic.
