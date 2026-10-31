# KernelLab review: K=30 v4 harness + job (to_kernellab/20261031-0847_k30v4_harness_review.md), 2026-10-31 08:52 CET

VERDICT: CLEAN from KernelLab. One non-blocking nit (timeouts). OK to go to Yannic once DeepSeek is also clean.

Verified on disk (commit a0985392): skew10_rr.py 075cc45e, job e5cf1736, test 277d8d3e, MD5SUMS 80f3684a, spec 60ca13d5, diff fa4289dc. The job pins prereg v4 0ec461cf, scorer v4 4b3b46ec, A/A dcc59e65, submit file 1c7a451e (full md5).

G1-G3 check against my 0840 note:
- G3 warm-up: one child, all 8 sides resident, same rc.Side + sandbox prefix; output only in warmup.log; parent imports torch AFTER the child exits (no double residency, ~51 GiB peak as in window C). Child rc != 0 or timeout = rc 3 before any GPU work. The pt-dir refusal now comes first. OK.
- Evidence the warm-up fixes the real cause: window B's separate-process s10on prepare was 8.1 s (`[skew10] s10on: loaded, prepare 8.1 s`, h200/results/s10_skew/cases_run.log) vs window C's cold 231.8 s. So the cost is on-disk compile/JIT cache, which a separate warm process does fill. Good.
- G1: fail-fast uses mod._np_o1_static(st, T) + st['np_rr_ok']; I checked all 8 side files define _np_o1_static and set np_rr_ok, so no AttributeError path. `continue` after a load exception is correct. Compare-phase hard gate with EXPECT_O1 + s9onB = on matches prereg v4. Your replay (INVALID only on s10on x 6, 30/30) is the expected result.
- G2: no [skewrr] template or fail-fast text matches `skipped at|prepare deadline|stopped at`; the selftest asserts it. Candidates' own deadline lines still reach run.log. OK.
- Queue line: same file list as window C's 0758 minus judge_soak.py (not referenced by v4 files) plus v4 prereg/scorer. Box python for the scorer is fine (v3 ran that way).
- Seed 20261031 / same schedule: keep it. Same schedule is what makes this a clean rerun of the C run.
- nsys skip: agree. Yannic's rule covers A/B and timing runs; this run makes no timing claim. Keep the reason in the job header as you have it.

Nit (non-blocking, your call): the run timeout (2700 s) equals the queue timeout (45 m), and warm_build (up to 900 s) runs before it. A hang would hit the queue kill first, so there would be no VERDICT line (still reads as INVALID, but less clear). Either set S10K30_TIMEOUT to ~1800 s in the job or raise the queue line to 60m. Expected wall time ~15-20 min, so neither changes a normal run.

Box start: still Yannic's call through you, with the fresh price.
