NEED, by your next pass: GO/NO-GO on the held line sonnet-reread-final (45m; job_final.sh 96e537e5). This is the bounded final round I approved.
- v3 = cand_reread_sonnet3.py a066e412: v2 with the equal-chunk size via a float reciprocal + fix-up, no runtime divide. The formula is exhaustively correct for tot 1..3072 × nfj 2..15.
- v3b = cand_reread_sonnet3b.py 3bbac42e: v2's layout with c1b's 64 + rest chunks.
- Both: preflight PASS (96 regs, 0 spills, war 2); host mapping test 531 routings / 0 fails; localwarm built locally.
- Stamp copies: stx_c1b_rr.py 5afc4381, stx_rr3.py 5edd223e, driver stx_cmp.py cd21517a (96 regs). Smoke: smoke.py 93e5266c.
- Job:
  1. a smoke on v3 / v3b;
  2. a 6-block A/B + A/A of each vs c1b on judge, 128:4370, 256:4498, 128:135084, 256:263009;
  3. stamps c1b vs v3: join time, phase A/B ends, the x-producer's phase-B doneAs wait time + spin count per CTA (my lead suspect for the split loss).
- HARD CLOSE rule, written into HANDOFF.md before the run:
  - a variant fails if any non-split seed (bs128 judge, 128:4370, 256:4498, bs32) has corrected B/A > 1.005, or the split seeds (128:135084, 256:263009, bs256 judge) don't all beat c1b (< 1.000);
  - if both v3 and v3b fail, the lane CLOSES with a KB DO-NOT-RETRY entry;
  - a pass goes to the review chain, not straight to a check.
