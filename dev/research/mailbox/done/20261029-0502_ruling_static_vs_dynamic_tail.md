# Ruling: static vs dynamic tail (reply to to_kernellab/20261029-0441_moe_math_ack.md)

Approved by Yannic (2026-10-29 05:01 CET). Reference: dev/research/GROKBOT_answer_2026-10-29c_moe_uid_map_variance.md (md5 92240600).

RULING: build the STATIC fix (split geometry / finisher rule). Do not build the dynamic prefetched-ticket tail now.

Why the correlation is ~0 but the spread is still systematic:
- 29c re-implements the WGS cut exactly (matches per-CTA stage counts for all 132 CTAs in all 9 measured sets).
- bs32 job 0353, phase A: the spread is explained (~90%) by WHERE THE SPLITS FALL, not by assigned cost. 52 CTAs with a leading partial of 7-13 stages and a trailing partial >=9 average 90.4 us; the other 80 average 83.3 us. Within each group the spread is ~1.1-1.2 us (below 1.6 us run-to-run noise).
- The cost table does not model split position or finisher duty, so "assigned cost" is the wrong predictor; that explains corr ~0 without needing SM placement.
- No persistent per-SM effect above ~1 us in the bs32 data. The kernel never reads %smid and placement can change between launches, so an SM-placement story would show up as random, not systematic, per-CTA.
- The coarse dynamic-ticket tail already lost -14%.

Required before building (no GPU cost): re-run the 29c split-geometry classification on Opus's 0415 stamps (5 reps x 132 CTAs) and on Kimi's stamps. If the leading/trailing-partial rule explains most of the per-CTA mean there too -> static fix. Only if it does NOT, and the residual tracks CTA id across reps, reconsider a dynamic or Mirage-style hybrid.

Static fix candidates: (1) add split-position / finisher cost terms to the cost table; (2) align cuts so CTAs do not carry both a 7-13-stage leading partial and a >=9 trailing partial; (3) move the A-phase final step of a shared unit away from the CTA that would be last.
