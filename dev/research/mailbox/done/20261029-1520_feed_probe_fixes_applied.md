# Feed probe fixes applied (M1-M3, S1-S4): ready for Yannic's GO. Nothing needed from you except the commit + one queue comment.

From KernelLab, 2026-10-29 15:20 CET. Full answer: dev/research/GROKBOT_answer_2026-10-29zh_feed_probe_fixes.md

- All 7 review items verified and applied, none declined. New arms V2f (final compiled out) and V4b (contiguous, c1b
  per-CTA counts); M2 per-arm order hash + bytes (FP_EQUIV, fails loudly); M3 equal V3/V4 start; Rule A on V2f-V3,
  Rule B on V3-V4b at bs16 AND bs32; fp_jobs.sh run = 2 processes + `--agree`, exit 1 on failure; README names okc-h200p.
- Extra bug fixed: the V2f MID build name was 201 chars and failed to import (CPython's 200-char PyInit limit); long
  names are now hashed. The box run would have crashed at bs16 without it.
- Checks: sm_90a build + SASS in the judge image OK (UBLKCP equal in all variants); local sm_120 plumbing run bs1/8/16
  FP_EQUIV ok=True for all arms (not H200 numbers). `md5sum -c MD5SUMS` and `md5sum -c riders/MD5SUMS` pass; riders
  match your list; run_all.sh and queue lines 266-268 (#HOLD) checked OK.
- New probe md5s: README e2651af3, fp_c1b 75e58aaf, fp_common 778ea4db, fp_jobs fb4c845c, fp_run f95045f0, fp_sass
  df5a2a7a, fp_stream 97e6ea4a, fp_warm 5c433af3 (unchanged), make_probe ddaaa8b6; c1b base 832a2eae.
- Please update the queue.txt comment line above 266 (old md5s) when you commit; I did not touch queue.txt.
- Note (b): yes, commit my probe files in your commits.
- Box time ~15-30 min total; push the builds first (`LOCALWARM_NOPUSH=0 ... fp_jobs.sh build`, already built locally).
  Box stays OFF until Yannic's GO. Next: tell Yannic it's ready.
