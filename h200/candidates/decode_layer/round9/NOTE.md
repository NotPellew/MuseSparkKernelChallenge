# decode_layer round 9 (stage 1, 2026-10-24 21:46 UTC -> 02:00 UTC; checks only, never submitted)
BEST (stage 2, 02:15 UTC): exact-file-checked 12_ (cand_o9h_frozen.py, O9-10 714d4becfd0c4a6d 1.684x, hash MATCH; WV9
-12/-31/-49 us at v1f/v16f/v32f) - BUT ITS PREPARE TOOK 294.2 s OF THE JUDGE'S 300 s LIMIT: do not submit 12_ as-is.
Submit-ready form = 13_ (cand_o9i_frozen.py: 12_'s kernels/plans, 5 CUDA builds -> 2 combined, budgets; ~-115 s of
prepare), UNCHECKED: needs one exact-file check (expect ~1.69-1.71x, prepare_s ~180-200). Checked fallback without
WV9: 11_ (o9g, 1.693x, prepare 256.7 s). Compressed: 91_ (o9g_cz, 1.712x checked, prepare 232 s); 93_ (o9i_cz,
unchecked, cz skipped past 250 s). Compressed files need Yannic's approval.
Board decode_layer = cand_r4c_frozen.py 1.632x; round-8 submit candidate cand_o8a_frozen.py (O8-2 1.672x).
Details: problems/decode_layer/NOTES.md (section ROUND 9), tools in problems/decode_layer/o9/.

- 10_cand_o9b_frozen.py = problems/decode_layer/cand_o9b_frozen.py (md5 89218854) - plain twin (no compression).
  = o8a + unpooler lsk PDL mode 1 at T16/T32 (O8-6 TUNE10) + the attention track's r8 kernels on the scored shapes
  only (a9 routes, O9-1 TUNE11 in-layer winners): T1 full SL-full (SL v2, 132 clusters of 2 + sl_merge), T8 sliding
  WV8 s33 v3 (fused prologue), T8 full WV8 s132 v25089 (q8 from the layer's _qkv_post_kernel), T32 sliding SL v2 n7
  push, T128 sliding SL v2 n6 w16, T256 sliding SL v2 n7 + PDL. Tune check O9-1 4688c30c22964ddc 1.687x.
  **Exact-file check O9-2 70d441c055a249bf = 1.685x [1.659, 1.710], 13/13, content_hash MATCH** (this copy too).
  Judge us vs O8-2: v1f 136.9 (147.0), d1f 98.0 (99.0); other shapes within the per-run routing noise.
  Local: tests/scored/nearby --graph ALL OK; judge-like stress 60 x 10 route shapes 0 bad; compute-sanitizer
  racecheck/memcheck/synccheck on sl_kernel/sl_merge/wv_kernel/wv_merge 0; sm_90a SASS of sl2: inputs only before
  ACQBULK. -> SUBMIT CANDIDATE (plain) for decode_layer pending the pre-submit reviews.
- 90_cand_o9b_cz_PENDING_YANNIC_APPROVAL.py = cand_o9b_cz_frozen.py (md5 9bca40a6) - compressed twin:
  10_ + the round-8 lossless 12-bit projections (o9/make_cz9.py = o8/make_cz_cand.py's cz block, unchanged, + the
  window-position guard -110 <= 2Q-127 <= 0 else plain BF16 for that matrix). NOT a submit candidate until Yannic
  approves compression for decode_layer. **Exact-file check O9-4 6db619673b234043 = 1.707x [1.682, 1.733], 13/13,
  content_hash MATCH**, all 7 cz configs adopted on the judge (Q=54, guard not triggered). Local: scored --graph with
  every cz config forced ALL OK; judge-like stress 60 x 8 shapes 0 bad.
- _tune_o9a_a9_lab12.py: the O9-1 check file (TUNE11 + LAB12 router chain-tax lab).
- _tune_o9c_late_trigger.py: the O9-3 check file 673418d14eda4837 (1.680x): TUNE12 (lsk late-trigger PDL modes 4/5,
  pooler mode 3, o without PDL, router L2 prefetch, WV8 fused prologue at T8f) adopted NOTHING -> its kernel_fn is
  10_'s plans (2nd judge sample of 10_: 1.685 / 1.680). Pooler PDL loses in every mode (+5..+8 us).

- **11_cand_o9g_frozen_lt.py = problems/decode_layer/cand_o9g_frozen.py (md5 546c9de1) - BEST PLAIN FILE.**
  = 10_ + cuBLASLt with explicit algorithms for the T256 qkv / o / pooler (o9/make_o9d.py frozen: LT_FROZEN by config
  attributes; prepare rebuilds each algorithm with cublasLtMatmulAlgoInit + config + AlgoCheck, checks it vs F.linear,
  routes it only at exactly 256 rows; cuBLASLt entry points via dlsym from torch's libcublasLt, C++ (g++) build).
  Lab O9-7 bca4c5865e0344fb: in-layer T256 s/f -10/-17 us (pooler on algorithm (66,135,1,0,0,2,35,0,7)).
  **Exact-file check O9-8 2b12eb58eb4d4f6b = 1.693x [1.668, 1.719], 13/13, content_hash MATCH**, "[lt] T256 o/pooler/qkv: lt".
- **91_cand_o9g_cz_lt_PENDING_YANNIC_APPROVAL.py = cand_o9g_cz_frozen.py (md5 4c20f636): compressed twin of 11_.
  Exact-file check O9-9 be80930af083408c = 1.712x [1.686, 1.738], 13/13, content_hash MATCH** (lt + all 7 cz configs on).
  NOT a submit candidate until Yannic approves compression for decode_layer.
- _lab_o9d/_lab_o9e/_lab_o9f: the cuBLASLt lab files (O9-5 nvcc host-code crash on the judge, O9-6 same, O9-7 ran).

## stage 2 (2026-10-25 01:28 UTC ->)
- **12_cand_o9h_frozen_wv9.py = problems/decode_layer/cand_o9h_frozen.py (md5 8892d414) - BEST CHECKED PLAIN FILE (do not
  submit as-is: prepare 294 s of 300; submit form = 13_).**
  = 11_ + the attention track's r9 WV9 (warp-specialized FP8 wgmma verify kernel, source verbatim from
  attention_decode round9/41_r9_frozen_b.py, md5 4a8212c5, same two compiled configs) as a9 routes on the full verify
  scored shapes: T8f s132/(64,6,2,1,0) (fallback key a9_f_fb = 11_'s wv8 route), T128f s8 and T256f s4/(128,4,2,0,0).
  Chain: plain qkv GEMM -> _qkv_post_kernel (q8 + new cache rows) -> wv9_kernel (no PDL) -> wv_merge (PDL) -> o GEMM.
  Generator make_o9h.py (copy here). **Exact-file check O9-10 714d4becfd0c4a6d = 1.684x [1.659, 1.709], 13/13,
  content_hash MATCH (this copy too)**: v1f 134.9 / v16f 457.5 / v32f 700.5 us vs 11_'s 146.7 / 488.6 / 749.1; the 9
  code-identical shapes ran slow in that draw (their ratio geo 1.697 vs 1.727 in O9-8). With O9-8's numbers for those 9
  shapes, 12_ would score 1.714x.
  Local: tests/scored/nearby --graph ALL OK; stress 60 x 9 full-verify shapes on wv9 (span edges, kv 1/64) 0 bad;
  racecheck (SYNC_LOAD build) 0 hazards, memcheck 0 device errors, synccheck 0 on the wv9 kernels at the 3 route shapes.
- (92_ o9h_cz removed: superseded by 93_; the same prepare-time problem as 12_.)
- **PREPARE-TIME FINDING (O9-10 result JSON): prepare_s 294.2 s, limit 300 s** (o8a 136.8, o9b 205.9, o9b_cz 262.8,
  o9g 256.7, o9g_cz 232.4). Each load_inline build costs 37-42 s on the judge (torch-header host compile).
- **13_cand_o9i_frozen_wv9_prep_UNCHECKED.py = cand_o9i_frozen.py (md5 4e054ab0) = make_o9i.py on 12_: SUBMIT-READY
  FORM OF 12_, needs one exact-file check.** Same kernels / plans / routes; prepare: C1 + SL2 as one load_inline module
  (sm_90a) and SL v1 + WV8 + WV9 as one (sources unchanged; per-kernel SASS instruction text and -res-usage of all
  21 kernels identical to the separate builds, nvcc 13.4), separate builds as fallback; optional builds (sl2/wv8/wv9)
  only below 185 s, cuBLASLt below 245 s, a9 gate guard 280 s. Local: tests/scored/nearby --graph ALL OK; forced
  combined-build failure and zero-budget paths ALL OK (routes fall back / drop as designed); judge-like stress 30 x 12
  scored shapes (every route kind) 0 bad, 30 x 12 nearby shapes 0 bad; local cold-build prepare 96.5 s (12_) -> 43.4 s.
- 93_cand_o9i_cz_wv9_prep_PENDING_YANNIC_APPROVAL_UNCHECKED.py = cand_o9i_cz_frozen.py (md5 22562c08): compressed twin
  of 13_ (make_cz9.py + cz_guard_o9i.py: cz skipped if the plain prepare ends past 250 s). Unchecked; approval needed.

## fix stage (02:46 UTC 2026-10-25, Opus)
- Review B1 (12_'s prepare 294.2 of 300 s) confirmed; fix = 13_ unchanged (md5 4e054ab0). Independent re-verification:
  sources byte-identical to 12_, 21/21 kernels SASS + res-usage identical in the combined sm_90a builds, C1 sm_90 == sm_90a,
  no macro/host-symbol collisions, local cold prepare 44.5 s, tests 13/13 --graph, 8 a9 gates ok
  (problems/decode_layer/o9/fix_o9i_*.log). STILL UNCHECKED: decode's 10-25 cap was spent; needs one exact-file check.
