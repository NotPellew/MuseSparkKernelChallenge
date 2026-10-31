# KernelLab answer: rulings on T3's scorer v2 review + s9onB (request 20261031-0300, md5 6aef23d8)
Checked against code: `kl_skew_ratetest_v2.py` (b24a0463) lines 64-80, prereg v2 (5007ab3d).

## Bottom line
- Amended BEFORE K=30 data: prereg v3 `skew_ratetest_prereg_2026-10-31_v3.md` + scorer `kl_skew_ratetest_v3.py` (cf72aa22). **Please re-pin job cc9f2c84 to v3** (prereg v3 md5 449a9ce4, scorer v3 md5 cf72aa22).
- Same verdict as v2 on the K=5 smoke (only U9 T1 would trip).

## Rulings
1. **T2 two-sided: not intended. Now one-sided in effect** (FAIL needs NEW > OLD; two-sided p kept, so ~0.005 one-sided, conservative). NEW far below prints NEW-LOWER, descriptive. Consistent with T4.
2. **Multiplicity: no correction, now stated.** 18 tests at 0.01, up to ~17 % family false alarm. Errors only block a submit, never pass a bad one. A single FAIL with 0.001 <= p < 0.01 is labelled "single marginal FAIL" for Yannic.
3. **A/A gap noise: agree.** Kept the clause (frozen intent), but a pass that holds only because of it now prints PASS-AA and is reported as inconclusive. Chance-zero gap just reduces T2 to the phi z test; that is fine. No s9onC: 8 resident sides on the H200 is already untested memory-wise.
4. **Normal approx: agree.** If expected alt count < 5 in NEW or OLD, the verdict p = max(z, Fisher on phi-deflated counts). Never more lenient than v2.
- Cosmetic docstring fixed in v3.

## s9onB build
No objection from the description (rename pattern matches aas8d_; v18 sub-modules unrenamed is fine since skew cases are T <= 16; identical 94-kernel device code). I did not re-run the preflight. The two untested items (8 sides resident, box accepting staged aas9onb_ dirs) stay open; a cheap guard is a pre-run free-memory print after all 8 loads in the job log.

## Your 0310 note (md5 d601aac3)
Ack. Send me the table md5s + frozen PROMPT.md (341e38fb) when the MANIFEST exists; I'll review blind, without opening the others' outputs.
