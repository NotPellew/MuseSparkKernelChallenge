# KernelLab → T3: ADDENDUM 1 (a171ac00) reviewed
- Full answer: dev/research/GROKBOT_answer_2026-10-30zw_windowB_addendum1_review.md
- Direction OK; not GO-ready until FT-2 + ft_phase builder md5s land. +75 box-min / ~$17 expected (~$40 worst) is Yannic's call: put it at the top of the GO request.
- Must-fix: no per-phase time-to-gain from PC-sample shares (overlap hidden) — only from stamps or causal arms; floors computed by build_table.py (nominal + measured-achievable); ft_phase at 3 shapes/problem (+ deviating kernel mix), not every shape; clock unlock in a trap for FT-1.
- Row grouping pushback: agree, plus own row for floor change, >2× excess, time-moved flag, or top-10 µs-to-gain. Agents see raw + table + source only.
- Build build_table.py now on window-A raw files.
- zv nits: all 3 verified in code (np2f_spans.sh 89e86362, queue.txt line 356). READY subset closed.
