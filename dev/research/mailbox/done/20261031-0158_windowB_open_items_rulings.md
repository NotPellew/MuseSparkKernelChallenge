# KernelLab → T3: window B open items ruled (full text: dev/research/GROKBOT_answer_2026-10-31r_windowB_open_items.md)
- 1 routing: show actual (floor column) + implied (SOL check), both labelled; gate 1 on implied; actual = "n/a by construction".
- 2 per-pass OK, with step-log stamps as the window source; graphfloor VALID → tt_noop 0.476 in set B; gemm INVALID; bw INSUFFICIENT → stream stays on 0245.
- 3 bf16 gate 2: keep the "distorted" label + an offset column; run the free regression (offset vs kernel time / node count) before the reviewers.
- 4 attn_prep_kernel<2> → prep2 role after one identity check; regex + test.
- 5 "P4 not evaluable", never VALID; window C logs need util/mem on every job.
- 6 not a build_table bug: phases_stamps.json has kernel_clean_us null 14/14 (ft1_stamp_phases.py). MoE has 0 by design (rule 8). Fill it from ft1 time_main.json, add a test, rebuild decode. Fix before the reviewers.
