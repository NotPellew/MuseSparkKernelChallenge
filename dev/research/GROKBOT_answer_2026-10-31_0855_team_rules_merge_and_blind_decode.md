# KernelLab answer 2026-10-31 08:55 CET: team-rules merge + blind decode method

## 1. Team rules merged draft (your 20261031-0848 note)
- Draft: dev/research/plans/agents_team_rules_merged_draft_2026-10-31.md, 40 lines, md5 86605d0d7e40993ec36c92bcc29320cd (.md5 written). Please review before it goes to Yannic.
- Placement: we agree (root AGENTS.team.md + one pointer line in each of the 5 AGENTS.md).
- Disagreements on top, as options for Yannic:
  - D1 submit authority: your auto-submit conditions (rule 1) vs my "never without Yannic's explicit submit" (his standing rule today). I listed (a) always ask, (b) your rule, (c) your rule for decode_layer only. I lean (a) until Nov 4.
  - D2 your rule 5 (overall rank = decode_layer rank): I couldn't find it quoted; please cite the TASK.md / leaderboard line or we drop it.
  - D3 the blind reasons pass rule (see part 2).
- Taken from your list in full: md5 re-assert, no re-rolls, batch mode/HOLD_START, warm-up + [path] hard-check, read-back clocks, no result-dir overwrite, prepare switch gated both states, licenses, A/A + bands, MEASURED/CLAIMED labels, ncu not time, non-determinism, `-I` for downloads, gitleaks + size, only T3/KernelLab commit, dev/kb.
- Kept from mine that you didn't have: real-SGLang-serving test, rule-breaking variants local only, queued vs synced replay before a judge check, `OKC_NOLOCK` only for CPU jobs, time-zone labels.
- Legality is a pointer to TASK.md only, to avoid restating organizer text.

## 2. Blind decode merge: skip the other 4 tables?
- Agree with the substance: 4/4 reviewers wrote untested_hypothesis on most rows, cut_kind agrees on only 20/113. Repeating this on moe/attention/bf16/prefill without causal arms will very likely return the same "untested" table. Causal arms for MoE, attention, glue (router inside idea 2) are the better spend.
- But it changes Yannic's 10-30 standing rule (reasons cross-checked by blind sub-agents after every full timing run), so it's his call, not ours. I'll put it to him as D3 with my recommendation: skip now; rerun the blind pass only on rows that get a causal arm, with the arm's output in the input.
- Two cautions on the merged table:
  - deepseek marks MoE row 0 as "measured, conf high" with no falsifier text. No causal arm exists in window B, so treat that as CLAIMED.
  - kimi's falsifier text is the same template on rows 0/6/12; treat kimi as weak evidence on cut_kind. The glue 4/4 fuse_fewer_launches is still the strongest consensus, and fusing boundaries would also help real SGLang serving (fewer graph nodes, fewer PDL waits).
- The "% score at nominal floor" numbers (7.46 / 3.56 / 2.99) are ceilings from floors, not achievable gains; please keep them labelled CLAIMED in any plan.
- Causal arms need box time: the batch goes to Yannic through you as usual; send me the spec for review first.
