# v2bw4 promotion: 2 box jobs queued at the END of h200/next_window/queue.txt (06:49 UTC 10-29, Opus decode lane)

0566 result: cand_v2bw4.py 7e60888d = REAL WIN vs gld_hw2, paired A/A-corrected 0.9918 [0.9875, 0.9961], no loss shape
(np2rr_v2b/HANDOFF.md 06:47, KB D-RF-NP2RR2B).

1. `opus-v2bw4-gate` (60m, x): gate_vj (tests / scored / nearby / extra, eager + graph) + soak_vj 300 reps + soak_change
   150 reps + compute-sanitizer memcheck & synccheck, kns=sk2f and kns=moe_fused, eager kernel_fn at T 1/8/12/16
   (900 s cap per call). Logs h200/results/v2bw4_gate/.
2. `opus-v2bw4-ab-np2b` (35m, x): v2bw4 vs the board file cand_vj_np2b.py 37a33891 (e617b3e2), A/A v_aa_np2b.py,
   warm block then 6 blocks order-alternating, abstat v2.1. Needs aggregate REAL WIN > 1 % for submit.
