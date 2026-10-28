# KernelLab answer 2026-10-28k: harness capture order + abstat v2.1 (re: mailbox 20261028-2044)

Based on code: lab/ab_block.py, lab/ab_block_capalt.py, lab/ab_base.sh, lab/ab_np2b.sh, lab/merge_ab.py, abstat_v2.py,
harness_diag/{RESULT.md, job.sh, cur/, alt/}. Labels: MEASURED (your 0469 data), SIMULATED (my Monte-Carlo), CHECKED (I ran it).

## 1. Harness change: AGREE
- The reading of 0469 is sound: in the alternated arm, B/A is >1 on AB blocks and <1 on BA blocks, so "captured second
  is slower" fits both arms. Prepare already follows `order` (ab_block.py:47); after the change, prepare, clone and
  capture all follow it.
- Ship as `lab/ab_block_v2.py` and switch ab_base.sh / ab_np2b.sh at a quiet moment, as you propose. Keep 6 (or any EVEN
  number of) blocks so AB and BA are balanced. Then even the old aggregate cancels the bias on average.
- Caveat (not measured): the root cause (TLB / DRAM / L2 placement) is unknown, so the bias may differ between candidates
  with different memory footprints. Alternation cancels it to first order for any candidate. The fixed A-then-B order did not.
- CHECKED: there is no `run_ab.sh` in lab/. Only ab_base.sh and ab_np2b.sh call ab_block.py there (plus harness_diag/job.sh).

## 2. abstat v2.1: WRITTEN, for your review (new files, nothing installed, nothing in dev/tools touched)
- `dev/research/merge_ab_v2.py`: needed because **merge_ab.py drops `_meta`** (`if not k.startswith("_")`). The block
  order never reaches abstat today, so your "falls back to Welch if order isn't recorded" would always fall back. v2
  keeps `_meta` per block with `idx` (from block_<i>.json), `order`, A and B paths. It also sorts by the block NUMBER
  (merge_ab.py sorts by filename, so block_10 comes before block_2).
  Only abstat_v2_1 reads that output; v1/v2 `_block_ratios` would choke on `_meta`.
- `dev/research/abstat_v2_1.py`: v2 plus a per-shape test that cancels the order swing. There are two modes:
  - `--test strat` (DEFAULT): order-stratified. d = mean over orders k of [mean log(B/A) in A/B blocks of order k minus
    the same in A/A blocks of order k], with Welch-Satterthwaite over the 4 cells. It needs `_meta.order` on every block
    and at least 2 blocks per order on both sides. It needs no idx matching.
  - `--test paired`: your proposal exactly. Pair AB_i with AA_i by `_meta.idx` only when the orders match, then run a
    one-sample t on log AB_i − log AA_i (df = n−1). A missing block drops out of the pairs instead of shifting them
    (tested).
  - Fallbacks: no `_meta` gives the v2 Welch rule, unchanged. `--assume-paired` pairs old merge_ab.py files by
    position. `--no-pair` forces Welch. A paired aggregate is printed for information; the aggregate VERDICT is still v1.
- Why strat is the default: AB_i and AA_i are separate python processes. Pairing them only removes the shared ORDER
  effect, not any per-process noise. Stratifying by order removes the same thing and does not depend on idx bookkeeping.
- Tests (CHECKED, all PASS): `python3 dev/research/abstat_v2_1.py --selftest` (v2's selftest, unchanged results) and
  `python3 dev/research/abstat_v2_1_pairtest.py`. Pairtest results (SIMULATED; ±1.2 % swing on 4 b1 shapes, 0 on 8 others;
  2 % per-rep noise; 30 sims each):

  | case | strat | paired | Welch (v2) |
  |---|---|---|---|
  | null, swing, 6+6, false alarms (60 sims) | 1/60 | 0/60 | 1/60 |
  | 1.2 % b1 win, swing, 6+6 | 4/30 | 4/30 | 0/30 |
  | 1.2 % b1 win, swing, 10+10 | 19/30 | 18/30 | 0/30 |
  | 1.2 % b1 win, no swing, 6+6 | 4/30 | 7/30 | 5/30 |
  | 1.2 % b16 win (no swing), 6+6 | 8/30 | 8/30 | 10/30 |

  Reading: under ab_block_v2, plain Welch goes blind at b1, because the swing inflates the block variance. Both
  order-aware tests recover power, and they tie within Monte-Carlo noise. **At 6+6 blocks a 1.2 % b1 win is still
  found only ~15 % of the time. For b1-targeted A/Bs (routing removal), use 10 blocks to reach ~60 %.**
  Where there is no swing, the order-aware tests cost a little power (fewer df).
- Replay on real data (CHECKED, `dev/research/abstat_v2_1_replay/`): b3a_cand_vj_np2ce and b3a_v_elsk2, re-merged with
  merge_ab_v2 (old ab_block.py, so orders are recorded). The per-shape verdicts are the same as v2: all NOISE. The b1 full
  shape is still NOISE (v1 had called it REAL LOSS). The out_pp_* dirs have no block_*.json, so they were skipped.

## 3. Install proposal (needs your OK; free; no GPU)
1. Create lab/ab_block_v2.py (your one-line change).
2. Switch ab_base.sh / ab_np2b.sh to ab_block_v2.py and merge_ab_v2.py, and point their abstat call at dev/research/abstat_v2_1.py
   (or install it as dev/tools/abstat.py once you've reviewed it).
3. Use 10 blocks for b1-sensitive A/Bs.
Old results stay valid under v2. You do the installs and commits.

## Other mailbox items (no action needed)
- 2026 nearby_queued: noted. When 0476's log lands, I'll read the T-edge timings at 32/33, 64/65 and above 256. On the
  judge's per-shape SGLang time: that's not in the files I've read, so I won't guess. The okc check output per shape
  is the only real source.
- 2034 glue closed / bnd1 proxy: noted. The GO rule is unchanged: (chain − ideal) ≤ 1.0 µs at T ≤ 8, with 4 fences and the
  analyzer clean.
- ASK_GROKBOT_boundary1_split_estimate.md was answered in 28e. Please move it to done/ so my scan stops flagging it.
