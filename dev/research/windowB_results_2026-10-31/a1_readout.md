# A1 pre-registered readout (MEASURED; script tools/a1_readout.py; source h200/results/a1_attn_stamps/table.txt)

ORDERING / PHASE MAP of a STAMPED build; NOT an additive decomposition of the uninstrumented time. P1/P2 = the two processes.

## sd1
- Rule 1 reproducibility (process 1 vs 2 medians of the critical CTA; ok = |diff| <= 0.05 us or <= 15 %, steps >= 0.1 us):
  - steps >= 0.1 us: 17; failing: [('page_wait_barrier', 0.284, 0.204)]
- Instrumentation effect (stamped net - hard3 net): p1 +0.816 us, p2 +0.464 us -> > 0.3 us: in-tile shares are PERTURBED
- Rule 2 output identity p1: ref ok hard3/stamped True/True; max|h3-stamped| 0 vs max|h3-h3| 0 -> PASS
- Rule 2 output identity p2: ref ok hard3/stamped True/True; max|h3-stamped| 0 vs max|h3-h3| 0 -> PASS
- Rule 3 lane (a) p1: compute steps (T3 + T4 + T5) = 0.520 us (< 0.4 closes the lane: NOT closed); tile 12->13 = 0.699 us; largest tile step T5 P.V (V frags + mma) = 0.211 us = 30 % of the tile (< 50 %: no single-step target)
- Rule 3 lane (a) p2: compute steps (T3 + T4 + T5) = 0.520 us (< 0.4 closes the lane: NOT closed); tile 12->13 = 0.708 us; largest tile step T5 P.V (V frags + mma) = 0.211 us = 30 % of the tile (< 50 %: no single-step target)
- Rule 4 lane (b) p1: finalize steps 4->5 (post-atomic: 5 steps) = 0.734 us; math step = 0.180 us (>= 0.15 us); request wait = 0.918 us (the ~1.3 us claim is not directly comparable: wait + finalize = 1.652)
- Rule 4 lane (b) p2: finalize steps 4->5 (post-atomic: 5 steps) = 0.714 us; math step = 0.175 us (>= 0.15 us); request wait = 0.934 us (the ~1.3 us claim is not directly comparable: wait + finalize = 1.648)
- Rule 5 chain (p1): critical-CTA chain sum 4.608 us vs hard3 net 5.344 us (stamped net 6.160); waits = page_wait_barrier + first_kv_residual_wait + request wait = 1.333 us = 29 % of the chain; request wait alone 20 %; tile 12->13 15 %; finalize steps 16 %

## sv1
- Rule 1 reproducibility (process 1 vs 2 medians of the critical CTA; ok = |diff| <= 0.05 us or <= 15 %, steps >= 0.1 us):
  - steps >= 0.1 us: 13; failing: none
- Instrumentation effect (stamped net - hard3 net): p1 +0.832 us, p2 +0.880 us -> > 0.3 us: in-tile shares are PERTURBED
- Rule 2 output identity p1: ref ok hard3/stamped True/True; max|h3-stamped| 0 vs max|h3-h3| 0 -> PASS
- Rule 2 output identity p2: ref ok hard3/stamped True/True; max|h3-stamped| 7.63e-06 vs max|h3-h3| 7.63e-06 -> PASS
- Rule 3 lane (a) p1: compute steps (T4 + T5 + T6 + T7 + T8) = 0.704 us (< 0.4 closes the lane: NOT closed); tile 12->13 = 1.031 us; largest tile step T7 PV0 fence+sync+issue, exp+pack half 1 = 0.233 us = 23 % of the tile (< 50 %: no single-step target)
- Rule 3 lane (a) p2: compute steps (T4 + T5 + T6 + T7 + T8) = 0.707 us (< 0.4 closes the lane: NOT closed); tile 12->13 = 1.031 us; largest tile step T7 PV0 fence+sync+issue, exp+pack half 1 = 0.235 us = 23 % of the tile (< 50 %: no single-step target)
- Rule 4 lane (b) p1: finalize steps 4->5 (post-atomic: 4 steps) = 0.908 us; math step = 0.200 us (>= 0.15 us); request wait = 1.675 us (the ~1.3 us claim is not directly comparable: wait + finalize = 2.583)
- Rule 4 lane (b) p2: finalize steps 4->5 (post-atomic: 4 steps) = 0.914 us; math step = 0.200 us (>= 0.15 us); request wait = 1.687 us (the ~1.3 us claim is not directly comparable: wait + finalize = 2.601)
- Rule 5 chain (p1): critical-CTA chain sum 6.720 us vs hard3 net 7.264 us (stamped net 8.096); waits = page_wait_barrier + first_kv_residual_wait + request wait = 1.814 us = 27 % of the chain; request wait alone 25 %; tile 12->13 15 %; finalize steps 14 %

## fetch-overlap flags (midrun_fetch.log: FETCH 23:57:40Z - 23:58:12Z; A1 started 23:58:04Z)
- process 1: nvidia-smi log 23:58:05.0 - 23:59:00.6Z; the first ~7 s (23:58:05 - 23:58:12) overlap the fetch: ALL p1 rows are flagged **fetch-overlap** (replay start time inside the process is not logged; raw stamp files were written at 23:58:59.97Z). A p1-vs-p2 agreement (rule 1) is the check; p1 rows are not discarded.
- process 2: 23:59:00.9 - 23:59:04.2Z: no overlap.
