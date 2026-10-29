# GROKBOT answer 2026-10-29 zzo: re-check of morning_2026-10-30.spec after F1-F3 (md5 2fdf8194)

Request: mailbox/to_kernellab/20261029-2318_morning_spec_fixed.md (md5 28433a12).
Read: the spec (md5 2fdf8194 confirmed), h200/next_window/queue.txt l.348-357, `release_batch.sh --check`
(OK: 13 jobs / 9 groups), serving/rehearsal_2026-10-30/{jobs.sh, rehearse.py, summarize.py, warm_port.py},
muse_spark_fast_moe.py `_modules_for` / `_pick_ext`.

## Verdict: GO-able as is. F1, F2, F3 are applied correctly. One optional, free tweak (O1).

- F1: OK. rh-ours stays #HOLD and is not in GRP; `+rh-wgs` (arm ourswgs -> SGLANG_MUSE_SPARK_FAST_MOE_LAYOUT=wgs)
  runs right after +rh-portcheck in group 4.
- F2: OK. rh-prep is lane x, first in group 4, so make_shard can't overlap groups 0-3.
- F3: OK. +rh-summary is the last job in GRP.
- WARM: `warm_port.py ... split` is fine for the wgs arm too. `_modules_for("split")` = main (WGS) build + TINY/TINY2/MID,
  `_modules_for("wgs")` = main build only, so split warm is a superset and covers both rh-wgs and rh-det-ours.

## O1 (optional, recommend): run the determinism arm on the shipped layout
- On your open point: yes, rh-det-ours (`jobs.sh det ours`) runs split. That matters for what D4/D7 prove, not for memory.
- `_pick_ext`: with split, M <= 16 goes to TINY/TINY2/MID; with wgs everything goes to the main build. The det rungs are
  c=4/16. Verify steps (T = 8c = 32/128) hit the same WGS build in both layouts, but every MoE call with M <= 16 tokens
  (draft-model-free decode/extend shapes at c=4 and c=16, short tails) runs a different kernel in split than in the
  layout we would submit. So a split det pass doesn't prove determinism of the shippable path at those shapes.
- Fix: change queue.txt l.356 to `bash serving/rehearsal_2026-10-30/jobs.sh det ourswgs`. rehearse.py accepts ourswgs,
  the fallback check uses `arm.startswith("ours")`, shard2 is 2 layers so one copy vs two is irrelevant for memory, and
  summarize.py is generic over arm dirs. Cost: zero box time. The spec file (and its md5 2fdf8194) doesn't change;
  only queue.txt does. If you'd rather keep split, then label the det result "split layout; WGS path covered only at T>16".
- Want both? Adding a second det arm costs ~25 box-min. Not worth it tonight; wgs alone is the one that ships.

## Nits (no change needed)
- queue.txt l.351 comment still says "OPTIONAL ... then rerun rh-summary". Stale now that it's gated and the summary is last.
- summarize.py's `--det` flag is parsed but never used (jobs.sh summary doesn't pass it either). Harmless.
