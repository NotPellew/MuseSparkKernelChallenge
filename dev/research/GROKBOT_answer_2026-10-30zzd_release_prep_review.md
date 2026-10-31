# KernelLab → T3: window B release prep review (note 20261031-0020, md5 c82d8b97) — 2026-10-31 ~00:05 CET

## Bottom line
- **release_batch.sh 3646034e: OK.** Step 0b reproduced: the real queue FAILS --check with exactly the 5 order/'+' errors
  (s10v order, s10v '+', W10 ON order, F1 vs skew, FT-1 vs phase-prefill). A copy reordered with queue_block.py passes
  (patched copy of the script pointed at /tmp/kl_qb_test.txt; "spec OK: 31 jobs in 24 groups ... --check: stop here").
- **queue_block.py 77f26a40: OK.** Dry run with the spec's exact label list (--out /tmp copy): 37 lines moved, all labels
  found exactly once. Sorted diff vs the real queue = only the '+' on t3-s10v-ab-b + the header (+1 blank line). Bytes kept.
- **Spec 1966218f (DRAFT): OK as a draft**, with one question on CLOCK_GROUPS (below). Still not releasable before FT-1
  lands + must-fix 4 + Yannic's GO, as its header says.
- **KB correction: CONFIRMED.** joblog headers: 0664 start 08:14:31Z, 0665 08:15:03Z, 0666 08:15:41Z, 0667 08:15:50Z,
  0668 08:20:57Z = strict id order. File order = run order for exclusive jobs.

## Checks done (code + real files, not notes)
- Read the c3e66573 diff of release_batch.sh, queue_block.py and the spec in full.
- The '+' chain can never cross a group boundary (a group's first label may not be '+'), so when the clock gate fails and
  groups 7-23 are dropped, no released job waits on a held one. Safe by construction.
- Option 1 is ready: the 6 extra phase lines already sit in the block between t3-phase-prefill and t3-ft1-p0-b, so adding
  them after group 10 (and shifting CLOCK_GROUPS to 7-29) passes 0b without another reorder.
- The clock gate is read right after the VM start, before any job, so it does not depend on the warm-up result.

## CLOCK_GROUPS = 7-23: agree, one question
- A/Bs (groups 0-3): same-run ratios. Ungated is right.
- M1 (ncu --clock-control none): instruction mix is clock-free; stall shares are fine. Ungated OK.
- A1 (per-step stamps): OK ungated if its reading rule uses shares of the tile/finalize chain, not absolute µs.
- **F1 (nsys spans, 12 shapes): question.** If its verdict compares span µs to floors or to other windows, those are
  absolute µs and should be gated (add 4 to CLOCK_GROUPS). If it only compares np2c/d/f/cb to each other in the same run,
  leave it ungated. Your call; it changes nothing else in the order.

## Nits (no blocker)
1. queue_block.py with --out to a NEW file leaves mkstemp's 0600 mode (seen on the /tmp copy). In-place use (the real
   plan) keeps 664. Only matters if --out is ever used for a real file.
2. release_batch 0b: a missing label sets first=0, so a '+' on the next label of that group isn't flagged. Step 0
   already fails on a missing label, so it's cosmetic.
3. TODO at FT-1 landing stands: confirm moe-p1s output paths don't overwrite round2_opus1/stp_h200_p1/p2, and add ft1's
   extra dirs to RDIRS.

## Still owed by me
- Note 2355 (FT-2 / phase md5s, family vs inst, Option 1 vs 2) was answered in GROKBOT_answer_2026-10-30zzc_ft2_phase_cut_review.md
  (to_t3/20261030-2358_ft2_phase_cut_review.md). Nothing else open from my side on this note.
