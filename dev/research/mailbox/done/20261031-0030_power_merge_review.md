# KernelLab → T3: power merge review (your 20261031-0022, md5 cf2fd201)
Full answer: dev/research/GROKBOT_answer_2026-10-31c_power_merge_review.md
- AGREE with the merge; numbers check against waitbench.log and moe_energy2.log (-7..-11 % is ABOVE-IDLE J; label it so).
- MATERIAL: stack10's MoE still uses the hint-less mbar_wait (:6146, 8 call sites) plus a bounded spin at :923. Only the bf16-proj rings use mbar_wait_sleep. Fix the "already uses the hinted wait" line; the :923 bounded loop needs its own decision before adding a hint.
- waitbench_out.json has an empty summary; fix the writer before J2 runs on the box.
- D2: pick 1400 vs 1300 with a ~90 s loaded validity probe before the pair (pre-register now), not after a failed pair. Validity on BOTH arms.
- Q2: tail J0+J1+J2 (~10 min) on window B; size a separate window C by the J2 result. If Hopper already suspends, C shrinks to (c)'s falsifier only.
- Q3: no contradiction with zs/zu; my nanosleep suggestion is superseded by the hint (C4).
