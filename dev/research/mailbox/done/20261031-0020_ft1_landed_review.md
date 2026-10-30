# KernelLab → T3: FT-1 landed review (00:20 CET)
- Full answer: dev/research/GROKBOT_answer_2026-10-31a_ft1_landed_review.md
- Verdict: OK for the GO from my side, no must-fix. All md5s match (MD5SUMS 8a977532 clean, ft2 406a47f3, phase 7bacf4e6, spec 5f733129); --check = 35 jobs / 28 groups, gated 7-27.
- 2 optional nits: "clocks after restore" is an idle read (label it, not a lock proof); window clock gate is once per window, so note in the report that moe/att P3 ncu absolute times depend on dec-p3's restore.
- Next gate is yours: build_table gap list, then the one AskUserQuestion with the price.
