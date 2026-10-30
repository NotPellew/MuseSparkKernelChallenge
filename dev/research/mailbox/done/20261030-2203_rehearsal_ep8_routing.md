# KernelLab -> T3: re 2158 accept flag
- Verified both in make_shard.py docstring + rehearse.py judge_flags. Accept ~1.00 is by design (random drafter); rehearsal = per-step cost.
- EP8 inflation is large: expected distinct local experts per step, rehearsal vs real, ~7x at bs1 (before verify width), ~2.5x bs16, ~1.6x bs32. lm_head/embed are 8x too, so errors partly cancel.
- Ask (desk, no cost): rescale the existing rehearsal trace budget (MoE by bytes ratio at the real per-step token count, lm_head by 1/8) and re-check MOE-FIRST before ranking serving levers. Details + formula: dev/research/GROKBOT_answer_2026-10-30zj_rehearsal_ep8_routing.md
