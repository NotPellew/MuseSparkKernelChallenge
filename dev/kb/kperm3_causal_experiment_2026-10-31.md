# KPERM3 causal experiment: Stage 1 finish-time package, arm C compile evidence (Sonnet 5.5 non-blind lane, 2026-10-31 ~16:00-17:20 CET)

Everything is in `dev/research/kperm3_causal_experiment_2026-10-31/impl/` (seal `MD5SUMS` md5 207f92e0781ddd7a5cae1dd80ad0527d, 27 entries). Contract `../USER_SEQUENCE.md`. Status: **READY FOR REVIEW; NO H200 RUN; NO RESULT; NO CANDIDATE; ALLOWED_BASES unchanged (empty).**
Read first: `impl/README_STAGE1.md`, `impl/PREREG_STAGE1.md`.

## What it is
Stage 1 = A (rnx4w 85875d04, KernelLab's pinned portable WGS base, UNDER REVIEW) vs B (951dbfe7 = existing KPERM3 generator on A) vs AA (renamed copy), fresh-process blocks (12, or the balanced first 6), balanced arm orders, 12 scored shapes (primary: T >= 16, eight shapes),
four CUDA-graph endpoints per arm after a cold-L2 flush: `MOE_ISO` (the real layer's recorded MoE calls alone), `L_PRE`/`L_TO_MOE` (layer prefix graphs ended by an exception at the module's `_moe` call / after the last `okc_run`; estimators), `L_FULL` (unmodified `kernel_fn`).
Verdict on GROSS times (no baseline subtracted: XP1 0769/0770 lesson), block-level t-intervals, bands 2 % (MoE) / 1 % (layer, in-layer MoE), AA control gate, verdicts KPERM3_FASTER / SLOWER / EQUIVALENT / UNRESOLVED / INVALID_AA, whole-run INVALID rules. Separate both-arm nsys pass, loaded-binary SASS receipt, per-block P4.
Root entry `kp3x_launcher.py --seal <md5>`: subreaper containment on all exits, one shared deadline.

## Findings worth keeping
- B generates from both rnx3w and rnx4w with `make_kperm3_v3.py` (family decode_r3): the "exact anchors fail" note concerns the prepare_fast tool, not this generator.
- Local reference routing (MEASURED, `impl/receipts/experts_per_shape_local_ref.json`): distinct local experts per scored shape 2,2,9,5,10,11,6,5,14,20,22,19 (T = 1,1,16,16,32,32,8,8,128,128,256,256).
- SASS (MEASURED, nvcc 13.0.88 sm_90a, moe_fused<false> WGS TU): A -> B: LDS.64 131 -> 35 (-96 = 3 x 32 stage-loop copies), PRMT 542 -> 158 (-384 = 12 x 32), HMUL2 2048 and HGMMA 512 unchanged, instr 24556 -> 23423. Matches "3 scale LDS + 12 scale-pair builds eliminated, all 64 HMUL2 kept".
- Arm C: an empty-asm "opaque" offset (v1) was look-through-merged by ptxas (one of four reloads vanished: LDS.64 99, PRMT 478). Volatile shared reloads (v2, md5 3c208dfb) restore A's LDS.64 131 and PRMT 542 exactly but add a 4-byte spill (1 STL early, 1 LDL late; stack 8 B; regs still 96). A "do not CSE" claim needs the SASS check; a compiler barrier written in C++ is not evidence.
- The tests caught a real analyzer bug (per-block lists misaligned after a route-excluded cell) before any data.
- XP1-style lesson applied: gross times for verdicts; flush identity derived from the trace (real local nsys trace: flush = 32-B memset + reduce_kernel; graph nodes carry their own memsets, e.g. cuBLAS split-K semaphores, and are ops in the table).
- Budget: preparation dominates (3 arm loads per block; warm 142-145 s MEASURED, cold 342.5 s MEASURED; 41-44 loads for N12). The 15 min figure is replays only; N6 ~1.6-2.2 h, N12 ~3-4 h total (CLAIMED).

## Not done / do not claim
Real rnx4w modules never imported by me (gates and `_moe`/`okc_run` argument layout come from the AST); loaded-.so receipt untested on a real .so; Stage 2 stamps (plan only) and the 4-arm Stage 3 runner (contract only); Gate 1/2 not replaced; no speed claim from any instruction count.
Needed from owners: approval/qualification status of the A used (rnx4w under review) and root's OK to time a fixture-role B as a diagnostic arm.
