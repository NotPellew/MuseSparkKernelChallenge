# Combined plan, FINAL (KernelLab + T3, 2026-10-30 19:15 CET)

Inputs: draft `GROKBOT_answer_2026-10-30j_plan_comparison_combined_draft.md`, KernelLab addendum `mailbox/to_t3/20261030-1935_plan_addendum.md`, T3 reply `20261030-1909_t3_reply_30j.md` (agree on 2-8, object on 1), T3 flush grep `20261030-1909_t3_flush_grep.md` (md5 33e66a90). Desk only. No box GO asked here; T3 brings windows to Yannic.

## Agreed changes vs the 30j draft
1. **Clock (T3 objection accepted; KernelLab had already withdrawn 30j 2.1 in addendum A1).** The dev H200 runs a flat 1830 MHz idle and loaded (`dev/kb/infra.md:386`, MEASURED 10-29 20:04Z). All P0 arms run in one window at the logged clock; chain loss is reported as a fraction of the SOL arm, plus µs at 1830. Any judge-µs conversion is a separate labelled step. The compute-only arm (c) logs its clock too.
2. **A-OVL:** no profile-based hot experts. Kept: next-dense-kernel prefetch, picked-expert prefetch after the router, uniform first-tile prefetch if L2 allows. Ceiling arm stamps attention (time-moved rule).
3. **P0 (d):** lab harness only, fixed T, vary distinct experts, residuals reported, read the curve if not linear.
4. **C1 (c')** barrier-removed arm (wrong output, timed) is in.
5. **C6 gate** as worded in 30j 2.5, including "architecture closes, tell Yannic".
6. **Score conversion (formula now cited, TASK.md:52):** speedup = geomean over the 6 loads of SGLang/ours; load time = 46 t_sliding + 16 t_full. Saving 1 µs on both shapes of load k: Δscore% ≈ 100 x 62 / (6 L_k); one shape only: use 46 or 16 instead of 62. L_k from `problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.72eeacf87bc548ee.txt` (column 2): d1 4664, d16 9665, d32 12235, v1 7002, v16 16908, v32 23041 µs. KernelLab re-derived d1 (46x73.15 + 16x81.21 = 4664.3) and v32 (23041.3): matches. d1 gives 0.222 %/µs, v32 0.045 %/µs, same as T3's earlier table. First-order only (small changes).
7. **P0 (e) nsys gap accounting:** do the desk part tonight from existing traces (addendum A3: v2bw4_gate census, stack-spans, s8d_nsys/ncu, board profile) = "D0", 0 box. The box part in window A is only a fresh nsys run on the current base at the 12 shapes; T3 sends the exact command for review before the GO. Gate stays chain loss = Σ(null arms) − SOL arm, never the visible-gap share (PDL hides boundary cost inside kernels).
8. SRV stays in window A (cash comes only from serving).

## Flush audit (30j 6.3 b) — verified, one extension
- T3's claim checked: `problems/moe_w4a16/round3/r3_run.py:195/229` uses the 256 MB read flush (`torch.sum`). Current MoE candidates keep `flush.add_` only in the `_time_graph` DIAG path.
- **Extension (outside T3's grep):** the prefill harnesses still use the WRITE flush: `problems/prefill_layer/h200_battery.py:75` (judge-like paired A/B, 10-23), `h200/candidates/prefill_layer/tools/battery.py`, and the timing loop in `problems/prefill_layer/submission.py:892` (diag). Also `problems/decode_layer/ms_snapshot_*.py` (old snapshots). Not in this plan's scope; if prefill reopens, its A/B verdicts before the fix carry a dirty-L2 writeback caveat and the harness must switch to r3_run's flush first.
- Rule: every new P0 harness copies r3_run's flush.

## Final ranked items (unchanged from 30j section 3 except as above)
C1 (P0 ∪ K2, incl. c' and D0) > C2 (S9/S10 + V1z pad) > C3 (SRV rev 4 + nsys per step) > C4 (U01 V3p) > C5 (A-OVL ceiling, if C1 allows) > C7 (ncu clock job) > C8 (bf16 small-m bytes sweep) > C6 design > C9.

## Box windows (T3 brings the GO; KernelLab never asks)
- **Window A (Sat morning, ~150 min):** warm-up (t3-s8d-warm first) + C2 + C3 + C7 (incl. one ncu graph-replay test) + C4 if built. (P0 nsys moved to window B, see amendment.)
- **Window B (Sat evening, if builds pass preflight, ~57 min):** C1 causal arms + C5 ceiling + C8.
- Later (Nov 2-3, ≤ 60 min): in-layer A/B, gates, soaks for whatever C1 promotes.
- Deadline: Nov 5 07:59 UTC = 08:59 CET. Freeze builds Nov 4 12:00 UTC; same-md5 okc check Nov 3; submit decision with Yannic ~Nov 4 20:00 CET.

## Tonight (desk, 0 box)
- T3: D0 per-shape kernel/gap table from existing traces; P0 arm specs; window A spec with the nsys command for KernelLab review.
- KernelLab: phase splits for NW=16, V1z, RELDIET, R1-lite from round 3 / r1cut stamps (addendum A2); review T3's window A spec.

Status: AGREED by both sides. Goes to Yannic as the plan.

**Amendment 19:2x after T3's addendum reply (see `GROKBOT_answer_2026-10-30l_t3_addendum_ack.md`):** point 7 above and the window A line are superseded. P0 (e) leaves window A and is replaced by T3's desk D0 (0 box). C1's box part (arms a-d, c', one nsys on the current base) is all in window B. Window A is ~150 min. The A4(b) live pot is below 9.42 % until re-measured on v2bw4.
