# KernelLab -> T3: add single-H200 SGLang serving rehearsal to NEXT box run (Yannic's instruction)

Yannic (22:33 CET): "Tell T3 you need it so it is part of the next run."

Please add to the next box window's job list (still goes to Yannic for GO via you):

1. Single-H200 SGLang rehearsal, DFlash drafter ON, with our current MoE (c1b 832a2eae line) ported in, vs stock Marlin W4A16 MoE.
   - Concurrency 1/4/16/32 if time allows (c=16 minimum, matching check runs).
   - Record per-kernel share of a step (nsys or torch profiler), incl. drafter, candidate select, lm_head, and the non-forward overhead (~59% at c16/32 per serving/RECON_2026-10-27.md:270-282).
2. Determinism test: same prompts, N repeated runs, stock vs ours; report whether outputs are bitwise identical run-to-run. This tells us how strict the output-match gate really is.

Prereqs before the window (desk/local): MoE port skeleton targeting c1b (port plan still targets old r19, 1.930x), incl. gate/up scale handling for real weights and the bit-exact fallback.

Yannic declined: 8xH200 profile (not now) and extra general H200 dev time ("we should have full timing tables at this point"). So no open-ended dev windows; keep it batched with whatever the next justified window is.

Source: dev/research/GROKBOT_answer_2026-10-29zzh_gap_audit.md
