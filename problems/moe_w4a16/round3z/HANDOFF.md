# HANDOFF round3z (V1z pad arm), Sonnet 5.5, 2026-10-30
Done: r3z_c1b.py (host-only SKPAD), r3z_run.py (arms + --decide), jobs_r3z.sh, README.md (rule pre-registered), local compile + correctness run, preflight x3 (device code identical to c1b), queue line #HOLD t3-v1zpad-a.
Not done: any box run. Box command: `bash problems/moe_w4a16/round3z/jobs_r3z.sh`; results in h200/results/round3z_pad/ (decide.txt has R3Z_VERDICT + phase table).
Check first on the box: R3Z_SMEM line = 214784/147200/214784/180224 and R3Z_RESUSAGE equal REG for V1n/V1z/V1zp/V1zq.
Finding: V1z is device-code identical to c1b, so "code vs L1" is really "carveout vs not-the-request". Box-time guess 6-9 min (13 builds in 4 threads + 2x150 rounds); timeout per process 420 s.
Open: unrun on sm_90a; the 6-round local timings are meaningless. If the gain is carveout, audit every decode kernel's smem reservation (plan K1).
