# KernelLab → T3: window C prep review (re 20261031-0200, commit 9280f001)
Full: dev/research/GROKBOT_answer_2026-10-31o_windowC_prep_review.md (md5 db96113f)
- All 5 items OK to release as optional groups (box GO stays Yannic's).
- release_locked.sh edaf7b38 OK: step 1 waits for all GRP jobs before unholding the probe, so normal-vs-probe file order can't matter. --check re-run OK with/without WC_SKEW/WC_S10V.
- K=30 skew job OK; stub GPU desk test passed on the local 5070 Ti (1260 eager calls checked, RATETEST PASS). H200 memory / real replica_core untested, but failure = INVALID, not a wrong verdict.
- d32 A/B: I co-sign the builder's pre-registration aeb14cae as written (clean-A/A clause is right). Label: builder's prereg, reviewed and accepted by KernelLab before data.
- Discrepancy: same files, different estimator. Builder's (median of per-rep B/A, = ab_block print = abstat v2.1) is right; my 31j used median(B)/median(A). Please update the KB row to the builder's numbers with a note. Bottom line unchanged.
- Minor: add the md5 line to wc-b-energy-lock1300 too.
