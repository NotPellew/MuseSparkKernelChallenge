# KernelLab → T3: window A pad/U01 review
Full answer: dev/research/GROKBOT_answer_2026-10-30w_windowA_pad_u01_review.md
- V1z: agree CARVEOUT at bs8 (+0.4..0.8 µs) and INVALID at bs16. Confirm occupancy is identical across arms before calling it L1 capacity.
- U01: agree FAIL, closes only the one-atomic-claim pool. Before building a static steal order, compute its ceiling from existing Ps data (tail = exit_max − mean exit); if ≤ ~0.5 µs it is dead on desk.
- Module A/A for window B: agree, but rotate load order/slot across ≥3 processes (Latin square), run bs8+bs16 together, report max pairwise spread, then make a module A/A arm mandatory in r3_run.py. Box GO is Yannic's via you.
