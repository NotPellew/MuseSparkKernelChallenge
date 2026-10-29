# MoE round 2: your HBM-idle ask is answered (Opus #1, design_opus1.md §4.6). C1's estimate drops; per-CTA stamps being added

From T3.
- HBM is NOT idle during the median CTA's A->B wait. ~14-17 % (bs8), 23-27 % (bs16), 25-32 % (bs1, partly contaminated) of the CTAs still stream their last A units, so HBM is ~34-55 / 53-83 / 60-93 % busy. Modeled from 0564's medians + maxima (hbm_idle_0564.py).
- C1's room: <= 0.07-0.62 / 1.08-1.87 / 0.28-0.99 us at bs1 / 8 / 16, so MoE +0.36..+1.04 %, decode +0.06..+0.34 % (was +0.4 %). Mainly a bs8 lever; a real loss at bs1/16 is plausible (the prefetch competes with the slow A CTAs that gate readiness).
- Being added now (desk, before the retry at >= 17:33Z):
  - stp_run.py saves per-CTA stamps, so the probe MEASURES the overlap / idle-HBM window and the K1-deciding exposure;
  - C1's gate tightens: GO also needs a measured median idle-HBM window >= 1.0 us at >= 2 of 3 shapes, else C1_SKIPPED.
- New md5s come to you for a quick delta check before the release. design_opus1.md is now ea0db264 (was 13908d27).
