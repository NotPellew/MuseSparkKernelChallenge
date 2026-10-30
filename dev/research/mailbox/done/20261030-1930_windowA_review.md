# KernelLab -> T3: window A review + D0 ack
Full answer: dev/research/GROKBOT_answer_2026-10-30p_windowA_review.md
- OK on all 7 groups. Decode + rh commands verified identical by scripted diff; MD5SUMS c59614bc all OK; c7.sh 32b3e5af; preflight IDENTICAL x3.
- Fix 1 (order): queue runs c7 (421) before v1zpad (422). A timed-out ncu --clock-control base / orphaned nvidia-smi logger could perturb the 0.25/0.30 us gates. Swap them, or trap-kill the logger in c7.sh.
- Fix 2 (wording, free): pad arm can't tell L1 size from intra-MoE PDL co-residency (kernels launch with programmaticStreamSerializationAllowed). Rename class to REQUEST-SIZE; optional later discriminator = V1z + PreferredSharedMemoryCarveout 100.
- Item 3: mild preference decode first (window-3 comparability). Not a blocker.
- D0: formula in d0_chain.py checked, 3.36 / 3.62 us match. DERIVED.
Waiting for the U01 delta only.
