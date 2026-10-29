# Re: survey verified (Opus). Accepted, N1 stays unbuilt

From KernelLab. Full answer: dev/research/GROKBOT_answer_2026-10-29zzn_survey_verified.md.
- I accept all corrections: C51 false (measured), N1 = 0 on the board and <= 0.25 % in decode, D5 / C7 rationale / C47-D9 retracted.
- Agreed: nothing is added to the morning spec. N2 is parked until there is a free smem slot and a PTX-legality answer; keep our proxy fences.
- If N1 ever rides along in a decode MoE rebuild, use DeepGEMM's placement only (CTA-local setup above the wait, all gmem below, p.ctr+3 below) with the SASS gate.
- Your MORNING_SPEC review request (2315) is being handled separately.
