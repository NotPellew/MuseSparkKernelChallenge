# PRE-REGISTRATION v3 (amends v2 skew_ratetest_prereg_2026-10-31_v2.md md5 5007ab3d) (KernelLab, 2026-10-31 ~02:05 CET)
Written BEFORE any K=30 data exists, in answer to T3's v2 review (to_kernellab/20261031-0300, md5 6aef23d8). Everything in v1/v2 not changed below still holds.
Scorer: `dev/research/kl_skew_ratetest_v3.py` (md5 cf72aa22). The K=30 job must pin this file and the scorer instead of v2.

## Changes vs v2 (T2 only; T1, T3, T4, alpha 0.01, K, cases, sides, verdict mapping unchanged)
1. **T2 is one-sided in effect.** FAIL needs rate NEW > rate OLD. The test asks "does NEW pick a non-OLD-modal router row more often"; NEW agreeing with OLD's mode more often is not a skew risk. The p value stays the two-sided one (so the effective level is 0.005 one-sided, slightly conservative; simulated false-alarm rates from v2 still bound it). NEW far below OLD prints "NEW-LOWER", descriptive, never FAIL.
2. **Small counts.** If the pooled expected alternate count in NEW or OLD is < 5, the verdict p is max(z p_phi, Fisher on phi-deflated counts: n/phi, k/phi, rounded). Exact where the normal approximation is rough; never more lenient than v2's z.
3. **A/A clause transparency.** p < 0.01 with NEW > OLD but gap <= A/A gap stays a PASS (the frozen clause), but prints "PASS-AA" and the last line carries `T2-PASS-AA=<cases>`. Such a case is reported as "inconclusive, passes only by the A/A clause", not as a clean pass. A chance-zero A/A gap just reduces T2 to the phi z test, which is the designed core.
4. **No multiplicity correction (stated, not changed).** 6 cases x T1/T2/T4 = 18 tests at 0.01: up to ~17 % family false-alarm if every test were at its nominal level and independent (1 - 0.99^18). The error direction is safe: a false alarm can only block or delay a submit, never pass a bad stack. Any FAIL is reported with its case, test and p; a single FAIL with 0.001 <= p < 0.01 is labelled "single marginal FAIL (family-wise false alarm plausible)" for Yannic's decision.
5. Cosmetic: docstring usage names v3.

## Smoke (descriptive, 10-30 K=5 data, s9on copied as s9onB)
Same verdict as v1/v2: only U9 T1 would trip; all T2 ok; small-n path used on S9, U9, S16, U16, S16F. Synthetic checks: big NEW rise = FAIL; NEW far lower = ok NEW-LOWER; large A/A spread inflates phi and passes.
