# rnx4 base repairs (all 10) + RTAB Option B design seal

KernelLab, 2026-10-31 13:58 CET. Request: mailbox/inprogress -> done/20261031-1324_base_reviews_and_rtab_choice_b.md
(md5 1311302a28eac67f38f0ea7a7e3e9977, from T3). Desk / CPU only: no box, no GPU, no okc, no commit.
NOT released: rnx4 / rnx4w need NEW reviews. Reviewed parents untouched and re-verified: rnx3 e4a5e631…, rnx3w d9f6ed5e…,
rnx2 6e47bc19…, make_stack10r3 41dbdc89…, test_stack10r3_cpu f22844c4…; MD5SUMS_stack10r3, j1b_v2, j3_cold_v2 all OK.

## New files and md5s
problems/decode_layer/stack/stack10r/ (MD5SUMS_stack10r4: all OK)
- make_stack10r4.py            6436ed17bd2d0063a2d114c96f140e03  (generator, writes with open 'x')
- cand_stack10rnx4.py          55225879e926e453138aa582d7bc23ac
- cand_stack10rnx4w.py         85875d049a47177801566452333872ed
- test_stack10r4_cpu.py        9e6d3cba53dd14a8fe4cd421dc99f1c4
- test_stack10r4_cpu_2026-10-31.log a1888dd8ea5ba91f7b1da87b138db948  -> RESULT PASS 72/72, exit 0
dev/research/portable_jobs_2026-10-31/j1b_v3/ (MD5SUMS OK)
- PREREG_J1B_WARM_v3.md 2cb2eef4f3fff0fa60846a661a87b3ba (sha256 629c91ba98e6424a020d53b51049b8445b6de1ca64ac4ee5c8492a0e9ec54718), .seal 2ad683d406ab1b53fd4b8421c395ceb4
- gate_v3.py 2548308e732ca713da209906ee5eae45, j1b_driver.py 02a7180400f380baff299697fa5c07c6, j1b_job.sh 314b39645fb529eb10fa1b9680b57306,
  make_expect_v3.py b5a59d6ac65658229565b6d8d2af6fc9, selftest_j1b_v3.sh 6447f4dfcffd311c27c1783e89d56aee (5/5 PASS)
- expect_rnx4_warm 4871f8105bf1593991fa3c6fde557c12, expect_rnx4w_warm d14d71b6bb9fca07fddc795af5a77a75,
  expect_rnx4w_badscale_warm 70aa334c105edae2280de6aac6291753
dev/research/portable_jobs_2026-10-31/j3_cold_v3/ (MD5SUMS OK)
- PREREG_J3_COLD_v3.md bfac8879af28bbddd6f34d21508f3bbb (sha256 2470a5ecd3e4a0bb8b2534f905db055ba0683036a908f2d30e59c34f4f4f06b6), .seal 1f3fb81a3a9a199e9f94395dee087354
- j3_gate.py 2a2ee6142671aec1325a8b79fed17a32, j3_job.sh df44bdfcf98b1c6e657bf7f3dad85cce,
  expect_j3_rnx4 5ee7df2432152bc4e0f076c768e96a1a, expect_j3_rnx4w ab8632b4aad259d7e28ea8ed13480e27

Regression test: every repair has a mutation/fixture that FAILS on the old line (rnx3/rnx3w + j1b_v2/j3_cold_v2 gates)
and PASSES on the new one, plus KEEP checks (behaviour that must stay identical). 72/72 PASS. Old j3_cold_v2 already
caught duplicate rows, missing rows and NaN; those are KEEP checks, not repairs.

## Per repair (line numbers = cand_stack10rnx4w.py unless stated)
R1 Exception-safe join, no watchdog. Thread start/run in a try block (~14740); _np4_join_all (15409-15495 helpers)
   joins EVERY started thread with no timeout and records np_join_on_failure {alive_at_failure, wait_s}; _np_fail 14793.
   Bound = unbounded in-process contract + external whole-job `timeout` (j1b_job.sh:17-20, j3_job.sh:14-17).
   Note text PREP_BOUND_NOTE 15080. Test: cold bank_fail with a late _moe thread, and a FlakyThread whose 2nd start()
   raises (WGS starts only _att7 + _moe): old leaks/does not join, new joins and records. Open: real device hang.
R2 Structured attempted errors. _np4_err -> np_step_err, _np4_skip -> np_step_skip; _bfp_prepare, _np2_v18_prepare,
   _gld_lt_prepare and builds record them; receipt step_errors / step_skips. Gate: warm requires both [] (gate_v3.py
   246-252). Test: injected BFP/v18/Lt/build exceptions. Open: real device error paths.
R3 Production test isolation. J1B_TEST / J1B_FAKE removed from every child env (env -u, j1b_job.sh:20, :36; j3_job.sh:17, :30);
   fake bfp default now False in j1b_driver.py. Test: TEST-fake output PASSed old gate, INVALID now.
R4 Driver/tee rc authoritative. gate_rc gate_v3.py:152-160: rc must equal RC_OF[verdict]; PASS + rc 124/139 = INVALID;
   tee rc != 0 = INVALID; rcs from PIPESTATUS. Test: PASS line + rc 139 passed old, INVALID now.
R5 Exact final facts + per-T maps. _np4_facts adds rr_used_T, rr_check (with vacuous), o1_T, moe_build_map,
   moe_backend_map (1..512), path_class; rc.update at 15247 in _prep_receipt (15216). Gate: malformed / gapped map = FAIL.
   Open: rnx4 rr_used_T depends on the device sweep.
R6 Exact seed/case/mode matrix. gate_matrix gate_v3.py:164 (+ j3_gate): exact seed x case x mode set, SKIPPED/unknown
   rows = FAIL. Test: missing/extra/SKIPPED rows PASSed old.
R7 Finite, monotone phases, receipt inequalities. parse_phases 104-117, gate_phases 200-235: finite, nonneg, monotone,
   == info.phases, budget_s == 270 (BUDGET_S kept, line 49), within_budget == (t_s <= budget_s), clock-agreement
   inequalities (INVALID), prepare_full_s > 270 = FAIL. Warm-P waiver removed (regex check on the assignment).
R8 Loader/ninja pin + hook positive control + Python identity + whole-job bound. Python identity printed before any step
   (j1b_job.sh:36, j3_job.sh:30); hook positive control in own process with own EMPTY caches (j1b_job.sh:37-42,
   j3_job.sh:31-35), result fed to the gate; whole-job deadline 2400 s (j1b) / 3600 s (j3). Open: real loader identity +
   hook control in an empty cache ON THE BOX; Python identity pin closure (print, not yet a pinned hash).
R9 Sealed preregs before imports, correctness-only. Prereg md5 checked by the job before any python; .seal files above;
   stale gluev2 comment fixed (FORCE_GLUEV2 comment line 355). Test: tampered prereg = INVALID before import.
R10 Expectations = actual execution. RR OFF on WGS in expect_rnx4w_*; bad-scale gets its own expectation file
   (expect_rnx4w_badscale_warm, path_class fallback_marlin_only_badscale). Runtime coverage stays OPEN.
   Open: bad-scale run needs forced bad-scale weights (no generator yet).

## Still open (needs box evidence or more desk work)
- Real loader identity + hook positive control in an empty cache on the box; real cold no-build run.
- Real BFP/v18/Lt device error paths; runtime switch / nearby / queued coverage; whole-job timeout on the box.
- Bad-scale run: forced bad-scale weights generator missing. Python identity: printed, not pinned.
- Driver layout check reuses the candidate's slot map (limited independence).
- Warm moe check >= 60 s INVALID rule is in prereg/source only, no gate mutation for it.
- make_stack10r4.py re-run reproducibility not re-verified this session (open 'x' refuses overwrite).

## RTAB Option B design (sealed BEFORE reading any Sol design file)
dev/research/rtab_formal_design_kernellab_2026-10-31.md
  md5    266a58c38bd34ffb19a42c8226cd3548
  sha256 8cf4ae1a356284a39effb4121602c49de1809e55fbd01faf70d01d4573cfb596
  seal file rtab_formal_design_kernellab_2026-10-31.seal (13:56 CET)
Main content: hard gates (L1) outside the stats; block = fresh process with own A/A on the same inputs, AB/BA; one
composite per-block statistic (M = 1); four verdicts, no optional stopping. Margin families for Yannic: T1 far-tail
absolute bound (degenerates to a zero-event bound: 299 blocks at delta 1 %, alpha 0.05), T2 A/A-calibrated near-tail
rate (needs a calibration phase), T3 paired sign test on block maxima (158 blocks at eta 0.10). Proposed combination:
T3 primary + T1 (tau 0.5 x judge tol) secondary, ~200 blocks, ~2.5-10 box-hours (block cost unmeasured; cost-only pilot
needs a GO). Proposal only: no margin picked, not a prereg. Compare with Sol's only now that both are sealed.
