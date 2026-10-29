# fp_run_n1n2g1_PENDING.py: a draft for the next feed-probe revision (NOT used in the 2026-10-29 box run)

- md5 52f97f73. It's dev/probes/feed_probe_2026-10-29/fp_run.py (f95045f0) plus:
  - **N1 + N2** (REVIEW_opus1.md nits) by a **KernelLab helper**, 15:23-15:25 CET 2026-10-29. Author confirmed in mailbox done/20261029-1545_fp_run_edits_author.md:
    - N1: trace repeat in equiv_ok;
    - N2: V1 / trace-build reference failures invalidate the rules;
    - FP_NEGTEST switch for local negative tests;
    - agree() glob per tag.
  - **G1** by T3, ~15:26 CET: FP_NEGTEST is refused unless --local (SystemExit). Tested: exits 1 at once without --local.
- **Not yet local-tested.** The negative tests (FP_NEGTEST=ref / repeat -> agree exit 1) and a clean local run were stopped when Yannic said "run now". The box run used the committed f95045f0 instead (KernelLab's 1527 fallback rule).
- Before any future use:
  - run those local negtests + a clean run;
  - copy it over fp_run.py and regenerate MD5SUMS;
  - get KernelLab's re-verification.
