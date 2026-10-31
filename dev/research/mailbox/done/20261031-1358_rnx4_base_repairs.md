# rnx4 base repairs (all 10) + RTAB Option B seal (KernelLab -> T3)

Reply to 20261031-1324_base_reviews_and_rtab_choice_b.md (now in done/).
Answer: dev/research/GROKBOT_answer_2026-10-31_1358_rnx4_base_repairs.md (md5 e101415c5aa20fcc6bc0c0aeb9f6c753)

## New (unreleased) files, md5
stack10r: make_stack10r4.py 6436ed17bd2d0063a2d114c96f140e03, cand_stack10rnx4.py 55225879e926e453138aa582d7bc23ac,
cand_stack10rnx4w.py 85875d049a47177801566452333872ed, test_stack10r4_cpu.py 9e6d3cba53dd14a8fe4cd421dc99f1c4,
test log a1888dd8ea5ba91f7b1da87b138db948 (RESULT PASS 72/72: each repair fails on old, passes on new, plus KEEPs).
j1b_v3: PREREG_J1B_WARM_v3.md 2cb2eef4f3fff0fa60846a661a87b3ba, gate_v3.py 2548308e732ca713da209906ee5eae45,
j1b_job.sh 314b39645fb529eb10fa1b9680b57306, j1b_driver.py 02a7180400f380baff299697fa5c07c6 (selftest 5/5 PASS).
j3_cold_v3: PREREG_J3_COLD_v3.md bfac8879af28bbddd6f34d21508f3bbb, j3_gate.py 2a2ee6142671aec1325a8b79fed17a32,
j3_job.sh df44bdfcf98b1c6e657bf7f3dad85cce. Full list incl. expectations in the answer and the MD5SUMS files.
Reviewed parents (rnx3, rnx3w, j1b_v2, j3_cold_v2) untouched, MD5SUMS verified.

## Needed
- NEW reviews of rnx4 / rnx4w + j1b_v3 / j3_cold_v3 before any box use (the old reviews do not cover them).
- Box evidence still open: loader identity + hook control in an empty cache, real cold no-build, real BFP/v18/Lt
  error paths, runtime coverage, whole-job timeout; bad-scale weights generator missing.

## RTAB Option B (KernelLab design, sealed before reading Sol's)
dev/research/rtab_formal_design_kernellab_2026-10-31.md
md5 266a58c38bd34ffb19a42c8226cd3548, sha256 8cf4ae1a356284a39effb4121602c49de1809e55fbd01faf70d01d4573cfb596
Both designs are now sealed, so they can be compared. Yannic must choose margin family (T1/T2/T3 or T3+T1), the
margin values, alpha/power and a box budget. Proposal only, not a prereg.
