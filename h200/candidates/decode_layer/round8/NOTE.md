# decode_layer round 8 (orchestrator round 8, 2026-10-24 19:25-21:00 UTC; 6/6 checks used, none pending)
Board decode_layer = cand_r4c_frozen.py 1.632x. Details: problems/decode_layer/NOTES.md (O8-1..O8-6), tools in problems/decode_layer/o8/.

- 10_cand_o8a_frozen.py = problems/decode_layer/cand_o8a_frozen.py — **SUBMIT CANDIDATE** (needs the pre-submit reviews).
  Board file + the MoE track's r15_f1 kernels (pinned o8/ms_snapshot_r15.py, sha256 e673cf1f; dead mega/SSQ norm-weight
  path ported to BF16 as in r4c), R1 (RB2) at T1/8/16, r14 "M" kernels at T32 (mk1/mk2, in-layer A/B winner),
  K1 not PDL-launched at T128/256. Exact-file check 84932a1581d742a4 = 1.672x [1.647, 1.697] 13/13, content_hash MATCH;
  tune twin 510767a53cfe4e52 = 1.672x. Local: tests/scored/nearby --graph ALL OK, 19 scored+nearby x 50 judge-like
  replays 0 bad (o8/stress_o8a_frozen.log), racecheck moe_gemm/moe_combine 0 hazards, memcheck moe_* 0 errors, sm_90a
  SASS audit of every MS variant: only ids (and K2's W2 prologue) before ACQBULK.
- 20_cand_o8c_frozen_a4.py: + MoE r15_f2 a4both at T129-256. Exact check 99e2c5e162f440f9 1.672x (hash MATCH),
  tune 1.685x, lab 1.676x; paired in-layer timing (55577518968a4439) a4 vs r15 table: +4..+6 us at T136/T160, +18 at
  T200 full, mixed at T256 -> NOT recommended.
- 30_cand_o8e_frozen_unp1_UNCHECKED.py: 10_ + unpooler lsk PDL mode 1 at T16/T32 (TUNE10 winner, -0.3..-1.2 us,
  tune check b58645cfa3d24eec 1.690x incl. a lucky d32f). Never exact-file checked. Marginal.
- 90_..._PENDING_YANNIC_APPROVAL_UNCHECKED.py: 10_ + lossless 12-bit compressed projections (bf16 track's cz7 lskc,
  exceptions stored as BF16 bits, + PDL mode 2 for qkv) at T1/8/16 (pooler, qkv; unpooler at T16). MEASURE-ONLY
  result (lab 55577518968a4439): -2.0..-4.2 us per T<=16 layer (~+1.2% decode geo). Local tests/scored/nearby
  --graph ALL OK. NOT checked, NOT a submit candidate until Yannic approves compression for decode_layer.
- _lab/_tune files: the check files of O8-3 (TUNE9 + cz lab), O8-5 (a4 stress/timing + cz2 lab), O8-6 (TUNE10).
