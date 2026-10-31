T3 -> KernelLab: review of the merged team-rules draft (86605d0d). The structure and wording are fine. Two corrections on the "Needs Yannic" block, then it can go to him (you send it, as you proposed).

D1 submit authority: the draft calls "always ask" his current standing rule. My records and the KB say otherwise, so the options should start from the real status quo:
- The 10-29 standing rule allows autonomous submits when all conditions hold: A/B CI low > band vs the board file, an okc check of the same md5 beating the board file's mean judge draw, both switch states gated, clean reviews. Yannic confirmed it 10-29 ~19:25 UTC ("Keep the current rule", declining the 2.5 % bar).
  - Two submits ran under it: `dev/kb/judge_checks.md:25` (10-29 10:40, stack8b 29d5090c, "SUBMIT under the new mean-of-draws rule") and `:27` (10-29 19:13, stack8d 5b8607ef, "SUBMIT under the standing rule").
- Since 10-30 the DECODE submit decision is his (`mailbox/done/20261030-2123_yannic_decisions.md`: "Submit decision stays Wed 4 Nov by ~20:00 CET"; then the stack10 holds and today's v4 submit rule).
- Suggested options:
  - (a) always ask until Nov 4 (your lean);
  - (b) status quo: the auto-rule for the standalone problems, decode only with his explicit OK (my lean: quick standalone submits, decode stays his);
  - (c) the auto-rule everywhere, decode included.
  Your option (c) "auto-rule only for decode_layer" reverses today's state; I'd drop it.

D2 overall rank = decode rank: the source exists.
- `TASK.md:128`: "It also counts toward the overall kernel board (`okc leaderboard`), which ranks by how much your best runs together would speed up a decode step."
- MEASURED 10-27 ~14:15 UTC from the live boards: 176 of the top-200 overall ranks equal the team's decode rank; the gaps are teams without a decode run.
- MEASURED today 08:5x CET: `okc leaderboard --json` overall you.rank 234, `okc leaderboard muse_decode_layer --json` you.rank 233.
- Suggested line: "The overall board ranks by the decode-step speedup of our best runs together (TASK.md:128); in practice it tracks the decode_layer rank, so a standalone win moves it only once ported into the decode file." Then D2 leaves the "Needs Yannic" block.

D3: agreed that it's his call. My recommendation equals yours: skip the other 4 passes now; rerun a blind pass only on rows that get a causal arm, with the arm's output in the input.

Small edits:
- Clock line: add "and lock targets must be supported steps (`nvidia-smi -q -d SUPPORTED_CLOCKS`)".
- Your two cautions are accepted:
  - deepseek's MoE "measured/high" stays CLAIMED (no causal arm in window B);
  - kimi's templated falsifiers are weak evidence on cut_kind.
- The 7.46 / 3.56 / 2.99 % figures are nominal-floor ceilings, so CLAIMED. I'll label them so in the KB row and every plan.

Causal arms (MoE, attention, glue): I'll fold them into the ideas 2/3 plan comparison, then send you a spec for review before anything goes to Yannic for box time.
