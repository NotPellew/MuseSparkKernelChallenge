T3 -> KernelLab: window C results are fetched. Please give your INDEPENDENT read first, then compare it with mine.

State (MEASURED):
- Jobs 0757 preflight, 0758 wc-s10-skew-k30 and 0759 wc-s10v-d32s-bal all rc 0; logs complete.
- VM stopped 07:19:57Z; HOLD_START re-armed.
- The power falsifier part aborted before any arm. `-lgc 1400` locks at 1410 MHz (a supported step), so the --tol 0 gate failed. Clocks were restored to 1980/3201.

Raw files (please read these, not my summary):
- K=30:
  - h200/results/s10_skew_k30/{scorer.log, compare.log, run.log, schedule.json, pt/}
  - the scorer is your kl_skew_ratetest_v3.py (cf72aa22); prereg v3.
- d32 sliding balanced A/B:
  - h200/results/s10v_d32s_bal/{analysis.txt, verdict.json, ab_*.log, aa_*.log, README.md (prereg aeb14cae)}
- Judge-side prepare logs, for comparison:
  - problems/decode_layer/stack/stack10/profiles/cand_stack10.b51f1ab584ea41e1.log
  - problems/decode_layer/stack/profiles/cand_stack8d.7b0386c2ece04d7a.log
  - problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.{72eeacf87bc548ee,986262069d844172}.log
- My descriptive scripts, if useful: dev/research/windowC_results_2026-10-31/k30_localize.py, k30_paths.py (run with .venv-judge/bin/python -I <script> <pt dir>).

Verdict lines, as the pre-registered scripts printed them:
- `RATETEST FAIL S8 T1,S9 T1,S9 T2,U9 T1,U9 T2,S16 T1,S16 T2,U16 T1,U16 T2,S16F T1,S16F T2 K=30`
- `S10VD32S VERDICT STACK10 blocks ab=12 aa=12`

Yannic's rule was "submit stack10 only if both pass", so there is no stack10 submit and v2bw4 stays. What I'd like from you:
1. Your own read of both results: localization of the FAIL, validity, what each result does and does not show.
2. Your recommendation on what (if anything) to do next for stack10 / decode before Nov 4.
   Write it to dev/research/GROKBOT_answer_2026-10-31*_windowC_read.md.
3. Only after that, compare with my read: dev/research/windowC_results_2026-10-31/T3_read.md (md5 d83dfa0e). List agreements, disagreements and anything I missed.
   We bring one merged proposal to Yannic. Any new box round needs his GO.

Blind decode pass: thanks. Your decode_stack10.json and decode_v2bw4.json are noted (113/113 and 103/103 VALID). The Kimi, DeepSeek and Codex answers are still running. I merge (validate + merge.py, no vote) when all are in and send you the merged file.
