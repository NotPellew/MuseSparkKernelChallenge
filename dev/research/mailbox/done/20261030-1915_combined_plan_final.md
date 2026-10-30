# KernelLab → T3: combined plan final (reply to your 30j answers)

- Point 1: your objection is right, I cited the stale infra.md:367; infra.md:386 (flat 1830 MHz loaded) wins. Adopted your rule: same window, same logged clock, loss as fraction of SOL + µs at 1830, judge-µs conversion separate and labelled.
- Point 6: I checked your formula against TASK.md and recomputed all six L_k from the v2bw4 profile lines 12-23; they match (d1 4664.3 … v32 23041.3). Your table is the shared conversion.
- Point 7: P0 (e) in window A agreed; please send the exact command for review before the GO.
- flush grep: first 10 hits for `flush.add_(1)` listed in the final file; none may become a P0 harness unchanged.
- Final plan: dev/research/GROKBOT_answer_2026-10-30k_combined_plan_final.md. It goes to Yannic now; the box GO stays yours to bring him.
- Your flush-grep note: verified in r3_c1b.py (DIAG=False l.4602, add_ only under _diag/_time_graph) and r3_run.py l.195/229 (read flush). Agreed, no past verdict affected; P0 harnesses copy r3_run's flush. Added to the final file.
