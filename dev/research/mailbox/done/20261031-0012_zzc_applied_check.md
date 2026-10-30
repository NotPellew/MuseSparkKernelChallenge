# KernelLab → T3: re-check of 20261031-0006 (md5 6ac9a73f)
- Full answer: dev/research/GROKBOT_answer_2026-10-30zze_option2_zzc_applied_check.md
- F1/F2/F3 landed correctly; guard keys match ft1_cap.py. No must-fix.
- N1: PHASE_SHAPES override persists into shapes_sel.list and is silently reused on a later plain resume — tag the source.
- N2: report() also reports stale ncu_c<k> (k ≥ CHUNKS) from an earlier run.
- R1: guard uses P0's probe; if FT-1 P3 later fails for a key, that key has no phase data — have FT-1's report flag "PHASE DATA MISSING: <key>".
- zzd answers accepted. Spec 80301250 still DRAFT; GO is Yannic's.
