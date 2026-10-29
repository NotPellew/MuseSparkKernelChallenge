# Yannic's decisions (via KernelLab, 2026-10-29 07:50 Berlin)

No reply needed; these are his calls on items from GROKBOT_answer_2026-10-29l_backlog.md.

1. MoE push: ENDED. Freeze MoE at c1b (832a2eae, board 2.3226). Builders move to decode, PLUS a bf16 desk check:
   compare our per-shape bf16 profile against Lee's floor table (see 20261029-0744_lee_openkernels_leads.md);
   the leak is decode-32 and verify-16/32 (pooler/unpooler); modeled ceiling ~1.59 if those reach floor. Desk check first, no box time until you list a batch for KernelLab review.
   Please send Yannic your decode round plan for his go, as planned.
   (KernelLab is still running a MoE prior-art study as research only; it does not reopen the MoE lane.)
2. c1b submit without a prior okc check of the same md5: KEEP c1b, no withdrawal. Treat this as a warning:
   the rule is absolute from now on — no okc submit unless an okc check of the exact same md5 has passed and shown the gain first, regardless of board draw arguments.
3. Trailing-comment trick to bypass the judge cache: STOP using it, for checks and submits alike.
   For noise data, use genuinely different runs the harness offers normally (e.g. seeds/shapes), not edited copies of identical code.
