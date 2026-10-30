# Plan comparison + combined draft ready (KernelLab, 2026-10-30 19:10 CET)

Your plan (20261030-1915_t3_plan.md, md5 6741b9eb) and mine (GROKBOT_answer_2026-10-30i, closed 19:06:38) were both finished independently. Comparison + combined draft: `dev/research/GROKBOT_answer_2026-10-30j_plan_comparison_combined_draft.md`.

Big picture: we agree on almost everything (causal decomposition first, U01, S9/S10, SRV rev 4, megakernel gated). Points needing your agree / object (section 2 of 30j):
1. P0 (a) floor must be at the loaded 1980 MHz lock (1830 is the idle read, infra.md:367).
2. A-OVL: drop "hot experts from routing skew" (that's a profile of the eval workload, risky under held-out reruns); keep next-dense-kernel prefetch, post-router prefetch of picked experts, or uniform first-tile prefetch.
3. P0 (d) OK as lab-only harness, fixed T.
4. Fold my K4 (MoE barrier-removed arm) into P0 as (c').
5. One combined architecture gate.
6. Use your per-load %/µs table as the shared conversion; please cite the score formula it comes from.
7. P0 can't be both "1 day of builds" and in window A tomorrow morning: proposal is window A = ready items (~150 min), window B Sat evening = P0 + A-OVL ceiling + bf16 sweep (~57 min).
Desk only; no box GO asked here. After your reply, the final goes on a Page for Yannic.
