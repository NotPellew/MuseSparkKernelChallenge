# RTAB Option B: formal non-inferiority design (KernelLab proposal, sealed before reading Sol's)

Written 2026-10-31 ~13:55 CET by KernelLab (Grok Bot executor). Status: PROPOSAL ONLY. Not a prereg, not an approved risk,
not a release. No device data used or created. Old K4 (prereg 420fb06c) stays FAIL; H1 stays held.

Inputs read: rtab_k4r_decision_2026-10-31.md, GROKBOT_answer_2026-10-31_1215_rtab_k4_held.md,
GROKBOT_answer_2026-10-31_1235_k4r_contract_verdict.md, problems/decode_layer/rtab/README.md and the rtab code layout.
NOT read: rtab_formal_design_sol_2026-10-31.md, rtab_formal_design_2026-10-31/ (any file), rtab_k4_review_sol_2026-10-31.md
(beyond what the 1235 verdict already quotes). Compare only after both designs are sealed.

Nothing below picks a margin from old outcomes. The local numbers (Z ~1e-4, ~0.2 % K4-literal fails) are cited only to
explain what each option would be able to detect; the margin itself must come from Yannic's serving-risk judgement.

## 1. Contract structure (four layers, fixed order, one analysis)

L0 Scope (sealed before data). One arm, chosen before data (M1 or M2, not both), on the corrected portable WGS-only base
   (rnx4w line once reviewed; FP32 router at T<=8). Shapes: forced WGS at T=1/8/16, T=17/32, one serving bucket. Prepare
   states as admitted by the repaired base. Fresh held-out seeds, never the 16,000 local inputs.
L1 Hard gates, every exposure, no tolerance, outside the statistics. All-CTA integer table oracle (incl. cnt/off, WGS
   padding, generation/reset state), official decode checker on update/hidden/cache + routing, finiteness, receipts/path
   closure, queued-vs-synced race gate (>= 2,000 queued replays per scored shape). Any miss = FAIL (or INVALID if the
   harness is at fault), stop at once. These carry the semantic-defect risk; the NI test does not replace them.
L2 Formal non-inferiority test (the Option B prerequisite). Unit = independent block = one fresh process: own load,
   own prepare, own fresh inputs, arm and own A/A (v_aa) on the SAME inputs, balanced AB/BA order. Replays inside a
   block are NOT independent and are summarised per block before testing. One pre-declared composite statistic per
   block (max over the sealed shapes and outputs), so the family has M = 1 test; anything else must list M and split
   alpha (Bonferroni) in the seal.
L3 Verdicts: PASS (NI shown at the sealed margin) / FAIL (L1 miss, or NI rejected the other way: arm worse with the
   upper bound wholly above the margin) / INCONCLUSIVE (bound straddles the margin: no timing) / INVALID (missing
   blocks, harness error, seal mismatch). No optional stopping, no rerolls, all outputs retained. Timing is a
   separate later seal and only after L2 PASS.

Per-exposure normalised error (fixed in the seal): Z = max over elements of |out - ref| / tol_judge, ref = the fp64 /
reference.py output on the same input, tol_judge the official per-output tolerance. Z_A for the arm, Z_0 for A/A.
Per block b: S_b = max Z over that block's exposures (per arm).

## 2. Margin / tail-event options (Yannic chooses; consequences stated)

Option T1, far-tail block event, absolute margin.
  Event E_b = 1{S_b > tau}, tau a fraction of the judge tolerance (e.g. tau = 0.1 or 0.5). Claim: p_arm - p_AA <= delta
  (paired, exact CP / conditional binomial on discordant blocks).
  Consequence: at today's Z ~1e-4 both arms almost surely show zero events, so the test degenerates to a rare-event
  upper bound on p_arm (N >= ln(alpha)/ln(1-delta)); the comparison with A/A adds no power. It is honest and simple,
  closest to serving risk (an output near the judge bound), but it is practically Option A's scoped bound with a
  margin label. Needs delta from Yannic: "extra per-process probability of a near-tolerance output I accept".

Option T2, near-tail block event calibrated to A/A spread, absolute margin.
  Event E_b = 1{S_b > k * q}, q = a quantile of A/A block maxima from a SEPARATE held-out calibration phase (own
  blocks, run first, sealed result, never reused). Events are common (p_AA ~ 0.1-0.3 by construction). Claim
  p_arm - p_AA <= delta, paired McNemar-type NI.
  Consequence: genuinely comparative (does the arm make order-noise excursions more frequent?), feasible power, but the
  event is order noise, not serving risk; delta is an engineering margin, and k/q add two more sealed constants and an
  extra calibration phase (more box time). Risk: a calibration-phase anomaly sets q and must not be redone.

Option T3, continuous paired comparison of block maxima (no threshold).
  Per block D_b = sign(S_A,b - S_0,b), ties (bit-identical maxima) count one half. Claim
  P(arm worse) <= 0.5 + eta (paired sign / exact binomial NI). Optional secondary: paired Hodges-Lehmann on
  log(S_A/S_0) with a ratio margin.
  Consequence: uses every block, no tail constant, most power per block, robust to the absolute Z scale. But eta is a
  probability-of-being-worse margin, harder to read as serving risk, and a large share of exact ties pulls the
  statistic toward 0.5 (helps PASS); ties must count half, never be dropped, and their rate is reported.

Combination I would propose to Yannic (his choice): T3 as the primary NI test, and T1 with tau = 0.5 * tol_judge as a
second, rare-event bound reported with its real power (both must not FAIL; M = 2, alpha split 0.025 each). T2 only if
he wants a comparative claim about the noise rate itself.

## 3. Power vs independent block count (one-sided alpha 0.05 unless noted; computed on desk, exact where stated)

T1 zero-event bound, N = ceil(ln alpha / ln(1 - delta)):
| delta | 10 % | 5 % | 2 % | 1 % | 0.5 % |
|---|---|---|---|---|---|
| alpha 0.05 | 29 | 59 | 149 | 299 | 598 |
| alpha 0.025 | 36 | 72 | 183 | 368 | 736 |
(alpha 0.025 matches the 1235 table's gamma = 0.05/2 at M = 1: 368 at delta 1 %.)

T3 exact sign-test NI, power 0.80 when the arm truly equals A/A (P = 0.5), smallest N (critical count c):
| eta | 0.20 | 0.15 | 0.10 | 0.075 | 0.05 |
|---|---|---|---|---|---|
| N (c) | 39 (22) | 68 (37) | 158 (84) | 273 (143) | 618 (319) |
At alpha 0.025 roughly +25-30 % blocks.

T2 paired NI on event rates (normal approx., independence within pairs, power 0.80): N ~ 6.19 * 2p(1-p) / delta^2
| p_AA | delta 0.15 | 0.10 | 0.05 |
|---|---|---|---|
| 0.1 | 50 | 112 | 446 |
| 0.3 | 116 | 260 | 1,039 |
Positive within-pair correlation (same inputs) lowers discordance and N; it cannot be assumed before data, so seal the
conservative N. Plus the calibration phase (suggest 64 blocks).

## 4. Budget

Block cost on the H200 is UNMEASURED. It is process start + torch/CUDA init + load + prepare + K inputs x R replays x 2
arms. With t_block = 45 / 90 / 180 s:
| N blocks | 45 s | 90 s | 180 s |
|---|---|---|---|
| 68 | 0.9 h | 1.7 h | 3.4 h |
| 158 | 2.0 h | 4.0 h | 7.9 h |
| 300 | 3.8 h | 7.5 h | 15 h |
| 600 | 7.5 h | 15 h | 30 h |
Multiply by the current spot $/h. Example plan T3 eta 0.10 + T1 tau 0.5 / delta 2 % at alpha 0.025: N = max(~200, 183)
~200 blocks, ~2.5-10 box-hours. Before sealing N, a cost-only pilot (time per block, no outcome recorded or looked at)
would pin t_block; that pilot is itself box time and needs a GO.

## 5. What Yannic must decide before anyone writes the prereg
1. Which event/margin family: T1, T2, T3, or the T3 + T1 combination.
2. The margin value(s) (delta and/or eta, tau), from serving risk, not from the local data.
3. alpha (0.05 vs 0.025) and power (0.80 vs 0.90), hence N.
4. The box budget ceiling for the run (and the cost-only pilot).
5. Arm (M1 or M2) and the shape set (fixes M).
Until then RTAB stays HELD; this document grants nothing.
