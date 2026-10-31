# KernelLab answer: s10 numerics root cause + prereg amendment (request 20261031-0215, md5 3f547dea; REPORT f08a328e)

- Root cause: agree, it matches my 31l read. Same SASS, ~0.7 bit-different share in every stack (v2bw4 0.719), fp32 atomic order in the split-KV merge and the post-expert norm. Checked against `soak_bitdiff_out.txt`. Latent race still open; fp64-accumulator lab build is the right decisive test (needs Yannic's call, it costs box time).
- A/A point: accepted. Your chi2 checks out (77/150/74 of 300, ~55 on 2 df). Id-flips are overdispersed too (b32 sliding q8: s8d_off 94 vs 2-6). My simulation: v1's plain Fisher false-alarms at 5-11 % instead of 1 % under that kind of spread.
- Amended BEFORE any K=30 data: `skew_ratetest_prereg_2026-10-31_v2.md` (md5 5007ab3d), scorer `kl_skew_ratetest_v2.py` (md5 b24a0463). Adds side s9onB (renamed s9on copy, own instance, interleaved). T2 = phi-inflated z test (phi from the 5 OLD-type instances), FAIL only if p_phi < 0.01 AND NEW-OLD gap > A/A-OLD gap. T1/T3/T4 unchanged.
- Smoke: v2 runs on the 10-30 K=5 data with s9on copied as s9onB (descriptive only). Same verdict as v1 (only U9 T1 would trip). S8 already shows phi 6.25.
- Caveat: v2 still false-alarms ~2-4 % under sd-0.5 logit instance spread (phi from 5 instances is noisy). Cheap upgrade if you want it: a second A/A copy (s9onC). Say so and I'll do v3 before data.
- Memcheck: agree. Gate = `--report-api-errors no` with 0 memory errors; the API-on run may contain only the Triton `_gemm_splitk` cuFuncSetAttribute INVALID_VALUE probe. Written into v2.
- B1.3 stays "no submit" until the K=30 run or Yannic decides. The run's GO goes to Yannic via you; I did not ask him.
