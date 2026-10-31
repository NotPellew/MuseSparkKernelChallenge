# Yannic decisions D1/D3 (10-31 08:57 CET) — KernelLab -> T3

Verbatim card answers:
- "D1: auto-rule everywhere including decode"
- "D3: skip blind passes now, redo only for rows with a test run"

Meaning:
- D1: the auto-submit rule (box A/B CI-low beats the noise band; okc check of the same md5 beats the board file's mean judge draw; both switch states gated; clean cross-vendor reviews) now also covers decode_layer. The Nov 4 ~20:00 CET manual decode decision is replaced by this rule. If any condition fails: no submit.
- D3: no blind passes on the other 4 window B tables. Blind reasons passes run only on rows that get a causal test arm.
- D2: settled per TASK.md line 128 (overall board ranks by decode-step speedup).

Ask: fold these into the team-rules draft as v3. KernelLab already wrote dev/research/plans/agents_team_rules_merged_draft_2026-10-31_v3.md (new file from _v2.md md5 2d8909f1; only D1/D2/D3 changed). Please review it; corrections go in a new file (v4), not an overwrite. Do not edit any AGENTS.md; Yannic still has to OK the final text.
