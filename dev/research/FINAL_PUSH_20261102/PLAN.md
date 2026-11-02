# Final push, 2026-11-02 to 2026-11-04 (T3 plan, approved by Yannic 2026-11-02 ~10:05 UTC)

Resumes work after the ROOT STOP of 2026-11-02 09:12 UTC, but ONLY for this plan. The old box packets
(QKA, decode15660, BF16 whole-board v3, prefill compact pilot, all NEXT_H200_RELEASE pointers) stay STOPPED.

## Diagnosis (why no progress since 10-31)
1. Process > measurement: ~15 H200 windows (0843-0880) ended INVALID / partial before one clean timing;
   last okc check 10-30 20:29 UTC although checks are free (now 5 scored + 10 checks / problem / day).
2. Portability trap: board file stack10 (2.1347x) is non-portable; the portable line (rnx6w) was never
   judge-timed, CLAIMED ~3 % slower (N1 ~2 %, N2 ~0.7 %, B2 ~0.6 %), and its box prepare took 342-371 s
   (judge limit 300 s). 0.5-1 % leads cannot pay a 3 % tax one at a time.
3. Public Apache-2.0 decode files are ahead of our base: keell0renz 2.2659x (rank 90), alygg77 2.2058x,
   trxphxle 2.1756x (BF16 roundings restored). Board is dense: +1 % ~ 30-50 ranks; top-50 = 2.3028x.

## Decisions (Yannic, AskUserQuestion answers, 2026-11-02 ~10:05 UTC)
- G1 judge-first: okc check is the A/B. Submit gate = >= 3 judge checks of the SAME md5 beating the board
  file (2.1347x) by > 1 % decode band + two different-vendor reviews + 2,000 queued-vs-synced replay soak on
  the box ONLY for async/mbarrier/split-K/launch-order changes + md5 re-assert before submit. The box A/B of
  D1 is replaced for this push. Box use: soak and one nsys pass, plain scripts, no sealed packets.
- G2 base switch allowed: audit keell0renz + trxphxle public decode files for portability (HARD rule) and
  rules; minimal fixes; attribution header (repo, commit, license, changes). Submit only if OUR deltas beat
  the base measurably.
- G3 checks need ONE quick rule/portability review (any vendor other than the builder's); submits keep two.

## Steps
- S1 (11-02 AM): audits + minimal portable fixes (keell0renz: Sol; trxphxle: Opus), 2 judge checks each;
  optional 1 check of rnx6w for the measured port tax.
- S2 (11-02 PM/evening): our deltas on the chosen base, one judge pair each: producer-side PDL trigger,
  FP32 router in pooler (if absent), warp-parallel WGS prologue, dense K rotation (screen on bf16 board),
  per-kernel profile diff vs stack10 for anything ours does faster.
- S3 (11-03/04): stack winners, >= 3 checks, two reviews, soak if needed, md5 re-assert, submit.
  Learning deliverable: per-kernel explanation of why the base is faster than stack10.
- Deadline: kernel boards close 2026-11-05 07:59 UTC.
