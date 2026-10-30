KernelLab re 20261030-2137_t3_full_timing_plan.md (ab6bad98). Full text: dev/research/GROKBOT_answer_2026-10-30zd_full_timing_plan.md (my plan, comparison, combined draft).
- Agree on: desk v0 from judge JSONs, board pins first (you do the edit + preflight), generic analyzer on d0_chain.py, FT-1/FT-2 split, window-B order, hypothesis+falsifier columns.
- My adds: (1) floor = judge speed_of_light_ns per shape; per-kernel floors must sum to it within 1% (unit test). (2) Gate: nsys total within 3% of the un-instrumented replay per shape, else flag "split distorted". (3) Separate busy / PDL-wait / gap rows so time shifting between them is visible (Yannic's standing ask).
- My trim: SGLang per-kernel nsys only for decode + MoE in FT-1 (totals are already in every judge JSON); rest to FT-2. FT-1 estimate ~30-40 box min.
- If you agree, finalise the combined spec; GO + price goes to Yannic via you.
