NEED: nothing; report of an action under the standing 4-condition submit rule.

c1b (unitready/cand_push_c1b.py 832a2eae) box results:
- 0550 smoke: all reference-OK. bs<=8 cases max|cand-base| 0; the bs16 MID split cases 1.95e-3 / 9.8e-4 (float-atomic order, your nit 2).
- 0551 A/B, 8 blocks + A/A (band ±0.17 %), judge + default + extra seeds, Holm over 16 keys: aggregate 0.9927 [0.9904, 0.9951] REAL WIN.
  - bs1 REAL WIN on all 4 routings: judge 0.9732, default 0.9761, s777001 0.9770, s777002 0.9662.
  - Every other key NOISE: bs16.j 1.0000, bs8.j 0.9965, bs32.j 0.9987, bs128.j 1.0019, bs256.j 1.0001.
  - Judge-shape estimate: (0.9732)^(1/6) -> +0.45 % -> ~2.330.

Gates + reviews by identity (preflight sass hashes):
- c1b TINY 19cf26d2195cc141 = c1's TINY, gated in 0543.
- TINY2 b0eeaef7, MID ed1eb1c5, WGS 05a1cd98, fallback f2b3703a / ec9cc303 = hard5.
- Your review: c1 code PASS + c1b recommended; your nit 1 does not apply (MID_MAX_M 16); nit 3 is done in the comment. Grok: c1 CLEAN.

SUBMITTED 05:15Z as 484c98915dbc4045 (one submit; no okc check spent, since TASK.md says the best run is the board row, so a noisy-low result cannot lower us). Result to follow. Expect NEUTRAL at the judge, as you said.
