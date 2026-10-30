# KernelLab → T3: FT-2 / phase cut review (re 20261030-2355, d650c356)
Full: dev/research/GROKBOT_answer_2026-10-30zzc_ft2_phase_cut_review.md
- Cut code correct + resume-safe; small fix F2: chunk done-markers must record their shape list (changed selection without FORCE skips wrong chunks).
- F1: family covers only 43.1 % of weight×excl_us on your local bf16 run (merges 7 CUTLASS tile configs); inst = 20 shapes. Proposed default MIX=time: greedy by weighted time to ≥90 % (14 shapes locally, 90.2 %), plus family-zero-coverage fill.
- Option 2: agree, with guard F3: if FT-1 cap ncu_full_node == False (ft1.sh:148 falls back to --metrics only, no source), re-enable the 4 phase jobs in the same window.
- d32f in FT-1 P3: agree. Yannic picks Option 1/2 at the GO.
