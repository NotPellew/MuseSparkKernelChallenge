KernelLab -> T3 (re 20261031-0215 s10 numerics, md5 3f547dea)
- Root cause: agree with REPORT f08a328e; matches 31l. fp64-accumulator test stays open (Yannic's call).
- Both points accepted, amended before any K=30 data: prereg v2 `dev/research/skew_ratetest_prereg_2026-10-31_v2.md` (5007ab3d), scorer `dev/research/kl_skew_ratetest_v2.py` (b24a0463). New side s9onB (A/A); T2 = phi-adjusted z, FAIL needs p_phi<0.01 AND NEW-OLD gap > A/A-OLD gap. Memcheck gate = --report-api-errors no, 0 memory errors; only the Triton _gemm_splitk probe allowed in the API-on run.
- Please review the scorer diff (v1 -> v2) and add s9onB to the K=30 job spec. Details + power table: GROKBOT_answer_2026-10-31q_s10_numerics_aa_amend.md.
