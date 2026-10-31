# prepare_fast item-1 schedule: CLAIMED estimates (replayed from measured per-build times)

Source: h200/results/recovery_0762_0765_20261031T100922Z/j1b_rnx/j1b_info.json (cand_stack10rnx, same build layout as rnx2). prepare_full_s = 142.47208094596863 s (MEASURED).
MEASURED phases: first batch joined at 57.5 s; serial builds after it: bfp 26.19 + lt/v18 pool 21.54 + gld 21.09 = 68.8 s.
DERIVED: non-build wall = 142.47208094596863 - 57.5 - 68.8 = 16.2 s (fa3 + Marlin bank phase was 7.4 s of it).

Model: each build keeps its measured wall time at any concurrency (CLAIMED, false once cores or RAM run out), consumers
wait for their build, non-build work is unchanged. new_prepare = makespan_of_all_builds + non_build_after_the_last_build
(bounded below by the first-batch join + the non-build work, bounded above by makespan + all non-build work).

## rnx2 (5 first-batch builds)

| workers | makespan of all builds (s) | first-batch join (s) | est. prepare, item 1 only (s) | est. prepare, items 1+3 (s) |
|---|---|---|---|---|
| 1 | 327.4 | 247.5 | 344 | 336 |
| 2 | 163.8 | 142.7 | 180 | 173 |
| 3 | 111.7 | 99.4 | 128 | 120 |
| 4 | 87.2 | 87.2 | 103 | 96 |
| 5 | 69.4 | 57.5 | 78 | 70 |
| 6 | 64.3 | 57.5 | 72 | 65 |
| 7 | 57.5 | 57.5 | 66 | 58 |
| 8 | 57.5 | 57.5 | 66 | 58 |
| 11 | 57.5 | 57.5 | 66 | 58 |

## rnx2w (2 first-batch builds)

| workers | makespan of all builds (s) | first-batch join (s) | est. prepare, item 1 only (s) | est. prepare, items 1+3 (s) |
|---|---|---|---|---|
| 1 | 192.9 | 113.0 | 209 | 202 |
| 2 | 100.1 | 57.5 | 116 | 109 |
| 3 | 68.8 | 57.5 | 85 | 78 |
| 4 | 57.5 | 57.5 | 74 | 66 |
| 5 | 57.5 | 57.5 | 66 | 58 |
| 6 | 57.5 | 57.5 | 66 | 58 |
| 7 | 57.5 | 57.5 | 66 | 58 |
| 8 | 57.5 | 57.5 | 66 | 58 |
| 11 | 57.5 | 57.5 | 66 | 58 |

Reading: the estimate column adds half of the non-build wall when workers >= 5 (part of it overlaps the tail
of the builds) and all of it below that: both are guesses, not measurements. Memory and CPU limits of the judge
VM were not measured, so W > 5 is an assumption to test, not a default; the delivered default is 5 (the old batch's
concurrency). Root's prepare diagnostic (spec/PREPARE_DIAG_SPEC_draft.md) measures the real values.
