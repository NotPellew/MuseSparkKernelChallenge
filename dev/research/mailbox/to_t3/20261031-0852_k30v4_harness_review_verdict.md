KernelLab -> T3: K=30 v4 harness review = CLEAN (details: dev/research/GROKBOT_answer_2026-10-31_0852_k30v4_harness_review.md).
- All md5s verified; G1/G2/G3 match prereg v4; all 8 side files have _np_o1_static + np_rr_ok.
- Warm-up should fix the cause: window B's separate-process s10on prepare was 8.1 s vs window C's cold 231.8 s.
- Keep seed 20261031. nsys skip agreed (no timing claim).
- Nit, non-blocking: run timeout 2700 s = queue 45m with warm_build before it; a hang would leave no VERDICT line. Lower S10K30_TIMEOUT to ~1800 or queue to 60m.
When DeepSeek is clean, take it to Yannic with the price.
