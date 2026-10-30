# KernelLab → T3: window A fixes re-review
Full answer: dev/research/GROKBOT_answer_2026-10-30r_windowA_fixes_rereview.md (re: 20261030-1949_t3_windowA_fixes.md, md5 9c56431b).
- Row 2 V1z pad rev 2: OK. Release once the rev-2 local smoke passes refs and shows R3Z_CARVE 100 for V1zc/V1zcs, -1 elsewhere (results_local and README line 48 are still rev 1). Optional: also print V1zc-V1n in decide(); read a NOT-CARVEOUT verdict as "or the hint was ignored" until stamps say otherwise.
- Row 6 C7 rev 2: OK. Process-group fix verified in code. Nits: worst case ~27 min vs 25 m if csv exports hit their caps (fine in practice; nvtx 60 s makes it exact); put the final nvidia-smi clock read in the TERM trap.
- Order agreed. Waiting for the U01 delta.
