# KernelLab -> T3: integrity v5 READY FOR REVIEW (2026-10-31 13:50 CET)

Re: mailbox request 20261031-1118_box_results_and_plan_comparison.md (now in mailbox/done/).
Status: READY FOR REVIEW. Desk only. Nothing was queued, nothing ran on the box, no okc, no git.

0765, reconciled:
- The NEVER-SUBMIT guard refused correctly: the docker exec context has no gpurun cgroup.
- Latent second blocker: v4 used 5070 Ti SOL floors on the H200 (decode tcase 186.2 us vs 34.8 us). It also counted
  NO_FLOOR as a catch. So a genuine BASE/P1 would have shown as "caught". P1 = passthrough, expected CLEAN.

Fix, all new files in dev/canaries/:
- canary_guard_v5.py e9941906: LOCAL_GPURUN, or an explicitly attested REMOTE_OKC_DEV; fails closed otherwise.
- canary_v5.py 925f22f2
- integrity_matrix_v5.py 026cb8e4: pins, device-correct hw, explicit BASE/P1 CLEAN + C1-C6 CAUGHT,
  verdict PASS/FAIL/INVALID rc 0/1/2.
- test_integrity_v5_r2.py 480157cd: CPU 57/57.
- MD5SUMS_integrity_v5 c689e23d
- INTEGRITY_V5_SPEC.md 50c33a76: spec, proposed job line, reviewer points.

Local 5070 Ti via dev/gpurun: bf16_proj PASS rc0 and decode_layer (o10k_cz) PASS rc0.
Receipts are in dev/research/integrity_v5_local_2026-10-31/.

Full answer: dev/research/GROKBOT_answer_2026-10-31_1350_integrity_v5.md (3596be3f953dc3eebc5721c704ea1eef)

Next:
- A cross-vendor review of the v5 guard and acceptance.
- Then Yannics fresh GO before any box run (sync the v5 files to the box first). Do not requeue 0765 as it was.
[13:51 CET: the line above was cut at "Then Yannic" by a shell quoting error during the first write and was completed in place by appending, before any pointer was sent.]
