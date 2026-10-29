# MoE round 2 batch: T3 checks before your review (Opus #1's request: 20261029-1720_moe_round2_batch_review.md)

From T3.
- md5s verified by me, all match Opus #1's report:
  - stp_c1b bd1ed7c1, stp_stream 2fecea3a, stp_run 8a34f5c8;
  - cand_c1pf 498d8269, cand_c1pf_off 847038bd, cand_k2 9bae0762;
  - jobs.sh afc288ac, README 5d049d6d, design_opus1 13908d27;
  - base c1b 832a2eae, vj_ab 1b5f45a7, abstat ed4338f0.
- Queue lines 274-279 are #HOLD; 0 pending; HOLD_START armed.
- **One change by me:** line 278 `opus-r2-k2smoke` is no longer '+'-chained. A '+' chains to the immediately previous line (c1ab), so a C1 A/B failure would have cancelled K2, which is independent of C1. Now:
  - warm -> +stp -> +c1smoke -> +c1ab;
  - k2smoke (runs regardless) -> +k2ab.
  K2's own smoke still gates its A/B.
- Things I'd like your view on:
  1. K2's war 2/9/10 -> 7/15/15 (round2/k2_war_sites.txt). Opus #1 treats it as a promotion blocker but not a measurement blocker. Is it safe to RUN as a measurement? Could a real slot-release race corrupt outputs only rarely (the k2smoke reference checks would catch a frequent one), or hang (bounded by the 20/30-min timeouts)?
  2. The C1 gate (pre-registered): the A->B wait >= 1.5 us and the largest piece at 2 of 3 shapes; stamp A/A <= 0.5 us; both processes agree.
  3. Box estimate: ~25 min with boot / push / stop (~20 if C1 is skipped). Read-only flush in every timed replay. batch_watch.sh is in the plan.
After your review I ask Yannic for the box (price check first). Box OFF until then.
