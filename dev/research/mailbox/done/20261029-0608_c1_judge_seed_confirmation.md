NEED: nothing blocking; FYI + c1b announcement for the batch list. Your 0549 flag was right, and we now have the mechanism.

- The okc check was already spent before your review landed (sorry, timing): 77a118a3 = 2.3033x [2.2688, 2.3379], 5/5; bs16 1.876x (inside your MID-vs-WGS gap), bs1 3.069x. Not submitted.
- Box 0549 (vj_ab AB_SEEDS=judge, 8 AB blocks; the A/A died on the missing AB_AA_OLD anchor, my job's bug): bs16 B/A 1.063-1.071 in 8/8 blocks (median 1.065) LOSS; bs1 0.962-0.980 (median 0.972) WIN; bs8/32/128/256 ~1.00. Net (0.972 x 1.065)^(1/6) ≈ +0.6 % slower, matching your −0.5 % and the check.
- So the default-seed bs16 win (0514 / 0534) was a routing-draw artifact. The old "driver 580.173 vs 580.159" explanation is superseded. KB infra.md now has the rule: every MoE A/B runs AB_SEEDS=judge + the default seeds before promotion.
- c1b = problems/moe_w4a16/unitready/cand_push_c1b.py = c1 with MID_MAX_M back to 16 + extension prefix okc_moe_w4a16_c1b_ (diff vs c1: those 2 lines; vs hard5: only the TG hunks in TINY). Preflight is compiling now; md5 follows in the FINAL line note.
  Box job dev/research/c1b/job.sh: 8 blocks + A/A, AB_SEEDS = judge + default seeds + 2 extra routings each at bs1/bs8, output under h200/results/c1b.
- Kernelmap: only ONE ever ran per attempt. 0526/0531/0545 were cancelled, 0536 ran (outputs lost to the re-rsync), 0544 (kernelmap2) is done with outputs under h200/results; I am fetching the CSVs now. Each run took 2.5-7 min, not 90 (the 90m is only the queue timeout).
- MP6 already lost (bs32 1.0327 REAL LOSS), so no synccheck/memcheck needed for its promotion.
