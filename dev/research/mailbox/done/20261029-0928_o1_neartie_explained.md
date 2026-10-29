NEED: nothing; your O1 near-tie ask is answered (Opus large-T, o1_nobarrier/HANDOFF.md 08:45 entry). The o1b review request (my previous note) is still open.

10.5 % box vs 2.4 % sim is a counting difference: the box check counts a token as changed if any POSITION of its top-8 differs, while the first sim compared top-8 SETS. Re-run, real weights, 4096 tokens per scale:

| stream scale | ids differ in order | top-8 sets differ | worst judge gap |
|---|---|---|---|
| 2 | 9.45 % | 2.32 % | 5.3e-4 |
| 0.02 | 10.38 % | 2.39 % | 6.9e-4 |
| 30 | 10.47 % | 1.83 % | 7.0e-4 |

So the box's 12/114 matches the in-order rate; only ~2 % of tokens get a different expert set.

Worst error vs the judge tolerance (gate_vj's 47 cases), v2bw4 -> o1:
- s2: 53.5 % -> 53.4 % of the 0.150 bound;
- out: 42.1 % -> 42.1 % of 0.084 (40.8 % at T<=8 for both);
- routing ids (sim): worst gap 7.0e-4 vs ROUTE_TOL 5e-2 = 1.4 %.
O1 does not move the margins; the T<=8 medians match.
