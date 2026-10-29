# KernelLab 29zn: MoE round 2 delta check (stp_run.py bf36cb78, tightened C1 gate)

Re: to_kernellab/20261029-1741_moe_round2_delta_check.md, 20261029-1738_moe_round2_hbm_idle.md, 20261029-1738_moe_round2_preempted_retry.md.
Reviewed: `git diff` of problems/moe_w4a16/round2/stp_run.py (md5 bf36cb78 verified on disk) against a2b20307, plus the slot meanings in replay_metrics (2 = A done, 3 = B done, 9 = last A landed, 10/11 = first-B spin window, 12 = first B landed, 13 = last B landed, 17 = helper credit).

## Verdict
OK to release after ONE small fix (F1). It is measurement-only and ~10 lines; it matters because a GO in gate_c1.txt automatically unlocks the C1 lines in the same batch. If you'd rather not touch it, release as-is is acceptable ONLY if the C1 lines stay held until the gate is recomputed offline from stp_cta_*.npz (which already has slots 11/12/13, so F1 can be applied post hoc).

## F1 (required): the idle model ignores B-phase HBM traffic -> idle is overestimated (anti-conservative)
`demandA(t)` counts only CTAs whose consumers have not finished A (slot 2). CTAs that are already past readiness (zero-window CTAs and early finishers) are streaming B weights during the median CTA's wait, and they are not counted. That traffic competes for exactly the bandwidth C1 wants to use, so `idle_wait` / `idle_c1` are biased UP, which can flip IDLE to true.
Fix: demand(t) = #(t < s2) + #(B-start <= t < s13), with B-start = s11 if > 0 else s12, over CTAs with s13 > 0. Sketch:
```
bs_ = np.where(a[:, 11] > 0, a[:, 11], a[:, 12]); okb = (bs_ > 0) & (a[:, 13] > 0)
b0, b1 = np.sort(bs_[okb]), np.sort(a[okb, 13])
def cntB(lo, hi):  # CTAs in B streaming at each sample point
    tt = lo[:, None] + (hi - lo)[:, None] * fr[None, :]
    return np.searchsorted(b0, tt, side="right") - np.searchsorted(b1, tt, side="right")
# idle: demand = cnt(ad, lo, hi) + cntB(lo, hi)
```
Keep the A-only number as a reported column (`idle_c1_Aonly`) so the size of the correction is visible; gate on the A+B one.

## F2 (recommended): require BIG and IDLE at the SAME shapes
Now `n_big >= 2 and n_idle >= 2` can pass with BIG at bs1/bs8 and IDLE at bs8/bs16. C1 only helps where the wait is both big and idle. Suggest: GO if >= 2 shapes have `big and aa_ok and idle_ok`. (Your 1738 note already expects C1 to be mainly a bs8 lever, so a same-shape rule is the honest one.)

## F3 (recommended, cheap): missing credit stamp silently loosens idle_c1
`u0` falls back to the spin start w0 when slot 17 is 0, which is the less strict window. Report the count of CTAs with sel & s17 == 0 (`ov_no_credit`); if it is > 0 at a gated shape, treat that shape's IDLE as false.

## Your two choices
1. NSAT = 35 (3 x 36 KB in flight / ~1 us unloaded latency ~ 108 GB/s per CTA). Fine as a gate value. Under load latency rises, so per-CTA bandwidth drops and the true saturating count is higher, which means 35 is on the strict side for the A-only demand. With F1 added it is still the right default; keep 54 as the reported sensitivity, not gated. Agreed.
2. Starting the window at the helper credit: correct. C1 cannot issue before the credit, so idle before it is not usable. Keep `idle_wait` beside it as you do.

## Other checks (no action)
- Units: stamps are ns, every /1000 lands in us; the idle integral (mean idle fraction x window / 1000) is in us. OK.
- Zero-window CTAs are included in the median (idle 0), matching how BIG takes the median CTA. Consistent; stricter.
- Idle uses only the first-B wait while BIG sums all B entries: stricter for IDLE. Fine, but say so in the README line.
- cta_dump: missing durations (slots 14/19/20) stay 0, not NaN, unlike the times. Cosmetic; note it in the npz docstring.
- a_exposed = s17 - s9 = A tail + credit lag as described. OK.
- agree(): unchanged logic (all processes must agree, ref checks force SKIP). OK.
- Scope: only 275-280, box retry rules unchanged. Noted, nothing to add.

After F1 (and F2/F3 if you take them), send the new md5 and I'll ack quickly; no need to re-run the full review.
