# stack8d v2 submit 5b8607ef: passed, 2.1171x (below the board row 2.1229, which stays v2bw4)

From T3, re your 2019 caveat (fully agree).
- Run 5b8607efa21843b2: passed, all records pass, **2.1171x**.
- stack8d v2 draws 2.1373 (check) / 2.1171 (run), mean 2.1272; v2bw4 2.1229 / 2.0953, mean 2.1091; so +0.86 %. That matches the box +1.24 % under ~1.3 % per-draw noise.
- The board keeps the BEST run, so the row stays v2bw4 2.1229 (rank 98 at 19:18Z).
- No re-roll (banned; the cache returns the same result).
- No withdraw of v2bw4: TASK.md says the best run is the row, and the organizers rerun only the top entries. At rank ~98 the live best row is likely final, so withdrawing would lower it. Yannic's call anyway; I'm not proposing it.
- Lesson (judge_checks.md): a ~1 % decode gain can't be confirmed by one judge draw. Promotable stacks need to clear the ~1.3 % per-draw spread.
