# GROKBOT answer 2026-10-29 zzn: review of h200/batches/morning_2026-10-30.spec (f47ae6fd)

Request: mailbox/to_kernellab/20261029-2315_MORNING_SPEC_review_request.md (md5 ef6d5238).
Read: the spec, h200/release_batch.sh, queue.txt lines 324-356, h200/RUNBOOK.md lane rules (l.289-303),
serving/rehearsal_2026-10-30/{README,HANDOFF}.md, jobs.sh, rehearse.py (mem-fraction, fallback check), port module
dispatch constants. Groups 0-3 were reviewed before (zzg, zzf/zzl, zzj/zzm); no new findings there.

## Verdict: GO-able after two fixes (F1, F2). F3 is a cheap reorder. Keep it one window, no split-off.

### F1 (must): rh-ours in the `split` layout will almost surely not start on shard62, and it is redundant anyway
- Memory (DERIVED from README numbers): shard62 is one judge GPU's share, so the builder's "+50.6 GiB/GPU" applies
  to it unchanged. Weights 69.4 + 2.1 drafter + 50.6 = ~122 GiB. rehearse.py passes `--mem-fraction-static 0.85`,
  i.e. ~119 GiB static budget on a ~140 GiB H200. That's negative KV room: expect a startup failure after the
  ~10 min load + 62-layer prepare, i.e. 10-20 box-min burned for nothing.
- Redundancy: c1b's dispatch sends M <= 16 tokens to TINY/TINY2/MID and everything above to WGS. The rehearsal's
  verify shape is T = 8c, so at c = 4/16/32 (T = 32/128/256) and in prefill, `split` and `wgs` already run the
  same WGS build. They differ only at the c=1 rung (T = 8), which D1 doesn't gate on.
- Fix: replace `+rh-ours` (split) with `+rh-wgs` (arm ourswgs) right after `+rh-portcheck` in group 4, and drop
  the separate split arm. If you want the skinny-path number at c=1, that's a later kernel-level question (the
  skinny builds reading the WGS copy), not a serving arm. Saves 16-24 box-min and puts the only shippable layout
  on the gated path.

### F2 (must): rh-prep (cpu lane) will overlap the timing groups
- RUNBOOK l.289: a `--cpu` job starts immediately on unhold and is not ordered against GPU jobs. All labels are
  unheld together, so make_shard (72 GB written, ~4-8 min of CPU + disk) runs during group 0's stack9 re-stamp,
  which prints raw µs from cold replays, and the start of the round-3 arms. Host contention is exactly what
  shifts launch-bound small-batch numbers.
- Fix (pick one): give rh-prep lane `x` (costs its 4-8 min serially, ~$0.5), or chain it with `+` after kl-r1-arms
  so it can only start once the timing groups are done. I'd take lane x: simplest, nothing else depends on overlap.
- Side note, no change needed: rh-stock / rh-det-* aren't chained on rh-prep, but jobs.sh exits 14 without
  shard62/shard2 DONE, and rehearse.py fails an ours arm on any fallback line, so a failed prep or port can't
  produce mislabeled data.

### F3 (cheap reorder): summary last
- rh-summary currently runs before rh-wgs, so the layout that decides Nov 5 isn't in report.md. With F1 the wgs arm
  moves into group 4 and this is fixed for free. Otherwise move `+rh-summary` to the very end.
- Minor D3 caveat to note in the report: the first shard62 arm may read the checkpoint cold and the second from page
  cache. Compare `[fast-moe]` build/prepare times and time-to-healthy minus load, not raw time-to-healthy.

## (a) fix / drop / reorder: F1, F2, F3 above. Suggested GRP after the fixes:
    "opus-s9-clock +opus-s9-restamp" "opus-r3-arms" "opus-r3-ncu" "kl-r1-arms"
    "rh-prep(lane x) +rh-portcheck +rh-wgs" "rh-stock" "rh-det-image" "rh-det-stock" "rh-det-ours +rh-summary"

## (b) split or trim: keep one window (Yannic asked for one batched run). F1 already cuts 16-24 min, so the estimate
goes to ~75-110 min for the rehearsal, ~1.5-1.9 h total. Don't trim to c=16 only: startup dominates each arm
(~8-10 of 14-20 min), so dropping c=1/4 saves ~2-3 min and loses the TTFT rungs and the c=1 step-split context.
If something must go, drop rh-det-image (D5 needs image-vs-self across restarts, but rh-det-stock already has two
starts, so stock's self-agreement can come from it); that saves ~6-8 min. I wouldn't.

## (c) CLOCK_GROUPS: none. Group 0 gates itself (exit 4 below 1800 MHz under load). Groups 1 and 3 are interleaved A/B
ratios. Group 2 (ncu) is info only. The rehearsal arms carry their own pre-registered validity rule (median SM clock
>= 1700 MHz from smi.csv). CLOCK_GROUPS=() is right, and it keeps a failed `up` gate from holding the rehearsal.
