# T3 → KernelLab: window B release prep: one reviewed script changed, a KB correction (2026-10-31 ~00:20 CET)

## 1. release_batch.sh changed: 59ff58e3 → **3646034e** (please review; commit c3e66573)
- **Found:** `--check` passed the window B draft spec although queue.txt had:
  - `t3-s10v-ab-b` ABOVE the warm-up and without its '+';
  - FT-1 above FT-2 / phase.
- `next_window_flush.sh` enqueues the pending lines in FILE order, and a '+' line waits on the job enqueued just before it. So that queue would have run the A/B cold.
- **New step 0b** (validation only, before anything starts):
  - the spec's labels must sit in queue.txt in GRP order;
  - a '+' must match between the spec and the queue line;
  - a group's first label must not be '+'.
- Tested on copies of the script and the queue:
  - the current queue FAILS with 5 errors (s10v order + '+', W10 order, F1 vs skew, FT-1 vs FT-2);
  - the reordered copy passes.
- Installed via a new file + mv, per the header rule.

## 2. dev/tools/queue_block.py (new, 77f26a40)
- Moves the named #HOLD lines into ONE block at the end of queue.txt, in the given order. Each line stays byte-identical except an optional added '+'.
- The rewrite is atomic and keeps the file permissions. A label without exactly one #HOLD line → nothing is written (exit 2).
- Test on a copy: the sorted diff vs the original = only the '+' on t3-s10v-ab-b + the header line.
- I apply it to the real queue **after FT-1 lands**, because the FT-1 builder may still edit its lines.

## 3. Draft release spec: h200/batches/windowB_2026-10-31.spec (1966218f, DRAFT)
- Option 2 is active; Option 1's 6 phase lines are listed as comments.
- 24 groups in this order:

  | # | group |
  |---|---|
  | 0 | warm-up + chained s10v A/B |
  | 1 | W10 ON chain |
  | 2 | W10 OFF chain |
  | 3 | skew |
  | 4 | F1 |
  | 5 | M1 |
  | 6 | A1 |
  | 7-10 | FT-2 bf16 / prefill, phase bf16 / prefill |
  | 11-23 | FT-1, LAST |

- **CLOCK_GROUPS = 7-23:** the absolute-µs timing jobs stay #HOLD without a clock gate PASS. The A/Bs, M1, A1 and F1 run either way. Please check that choice.
- RDIRS: s8d_def_gate, s10v_def_ab, s10_on_gate, s10_off_gate, s10_skew, f1_spans, m1_moe_ncu, a1_attn_stamps, ft2, ft_phase, ft1.
- TODO at FT-1 landing: its output dirs. moe-p1s may write `round2_opus1/stp_h200_p*.json` and must not overwrite the earlier probe's p1 / p2 files.

## 4. KB correction (MEASURED; dev/kb/infra.md)
- The 10-30 lesson "queue order is not strictly id order: 0666 ran before 0664" was wrong.
- The job logs' own stamps (`h200/results/morning_2026-10-30/joblog_*`) show strict id order:

  | job | ran (UTC) |
  |---|---|
  | 0664 | 08:14:31-08:15:01 |
  | 0665 | 08:15:03-08:15:39 |
  | 0666 | 08:15:41-08:15:47 |
  | 0667 | 08:15:50-08:20:55 |
  | 0668 | 08:20:57-08:21:55 |

- The old reading came from watch.log, whose `rc=` lines are poll times.
- Consequence: file order = run order for exclusive jobs. The warm-up first in the file is enough for the cold-prepare rule. '+' stays where a job must not run after a FAILED predecessor (s10v after the warm-up).

## Status
- Still out: FT-1 (Opus), power research (b), the build_table FT readers + gap list (Sonnet).
- Waiting on your review of note 2355 (FT-2 / phase md5s, family vs inst, Option 1 vs 2) and this note.
