CLEAN

## Issues by severity

No blocking or non-blocking correctness issues found in the o10k -> o11a delta. The three author-flagged items are not new risks (assessed below).

## Source integrity and exact delta

- Verified MD5s: CZ `464c8be1375ed23ce2ec7e7c95d58aae`, plain `b12880964d982cf806fdb9e8faf1ed5a`; bases were CZ `1b5a2e4a8e30954f17e3b8f9789e094f` and plain `94efd089a4201743644af6fa8036c2d2`.
- Ran the two documented `o14/make_o11a.py --freeze --adopt mkw256,wv9t256f` commands. Both regenerated files compared byte-for-byte equal to the delivered files; a subsequent MD5/`cmp` integrity recheck also passed.
- Each diff has 1,281 insertions and 45 deletions. Manual inspection found the documented mkw append, one MoE dispatch call-site change, generated WV9 source, LD guard, estimates, and fallback/plan bake edits only.
- Compared complete `DEFAULT_PLANS` dictionaries against o10k for both twins: exactly two entries differ, both at bucket 256: `mkw=1` and T256-full WV9 VAR 15136. T128-full remains VAR 32; T8-full and T256-sliding remain VAR 0; bucket 128 has no mkw.
- The mkw CUDA is the r19 source (apart from the generator's delimiter-adjacent final newline). WV9 device source is byte-identical to attention r11_b, SHA-256 `14448ac82325f90c0226863abb3f554488c97a171fa3dc7d9fa6f41d3570d5d9`.

## mkw in-layer audit

- **Lossless storage.** Independently inverted every stored mkw matrix for all 32 experts and both w13/w2 (64 matrices). Every NVFP4 code matched the original after the board's documented zero-scale canonicalization, and every scale byte matched exactly. Packed code bytes equal original weight bytes; scales remain the original bytes. No wider weight representation is stored.
- **Partition and dispatch.** The split and hot routing both use `> 32` distinct tokens; cold masks the complementary experts. Direct tests passed for all-hot, all-cold, exactly 32 versus 33 tokens, mixed, no-local, and duplicate routing. Worst relative L2 was `4.80e-4`; all-hot, threshold, and mixed each passed 10 graph replays with `rdy=0` (`o14/kimi_review/mkw_patterns.log`).
- Shape-only dispatch checks passed at T181 board, T182/219/256 hybrid, and T257/264/1024 board. Disabling the plan or losing the installed kw table selects the board path. An AST/text audit of `_ms_kw_fused`, `_ms_moe_dispatch`, and `_wv9_ld` found no synchronize, `.item()`, `.cpu()`, print, or input-value branch in the timed host path.
- **DF and PDL.** All 25 MS `moe_gemm` functions are instruction-identical between o10k and o11a. The inherited cold DFL K1s have `STG < BAR.SYNC 0 < MEMBAR.ALL.GPU < REDG` on every path. The path-sensitive K2 audit shows every inter LDGSTS after strong acquire load plus `CCTL.IVALL`; pre-wait loads are only routing/constants and the W2 prologue (`o14/kimi_review/ms_k2_path_sensitive.log`, `ms_prewait.log`).
- Frozen sm_90a hot-kernel SASS passed: both W128 S=8 variants have four weight-before-ACQBULK/inter-after-ACQBULK prologues and the pdlx exit wait; `mkw_split` has no griddep wait/launch. This supports hot K2 weight loads before the wait but no inter reads before it, and keeps the split non-PDL (`o14/kimi_review/sass_frozen.log`).
- **Counter cleanup and exceptions.** Injected failures after cold K1, before cold K2, before hot K1, before hot K2, and before combine. Every path left all DFL counters zero and a subsequent hybrid call matched the board path. A graph-capture exception likewise left zero counters without an illegal capture-time reset, and a later eager call passed (`o14/kimi_review/functional_audit.log`).
- **Fallbacks.** Injected per-bucket self-test failure produced exact board dispatch; global build failure disabled mkw; budget skip performed no build/repack/self-test. All left `rdy=0`. `_board_route` and the first align/cuBLAS fallback clear mkw, while the original warm-validation plan retains it.
- **Negative DF control.** With the earlier rounds' NOPOLL/slow-producer mutation in a new local-only copy, bucket 256's own hybrid self-test rejected mkw (`graph replay ... rel nan`), even though the default DFL entry is captured by `_mkw_hd`. Both T256 layer types then passed eager and graph checks on the board route. Thus a broken cold DFL pair cannot silently survive through mkw (`o14/kimi_review/nopoll.log`).
- Forced mkw at local S=4 passed T256 sliding/full eager and graph checks. Direct `k1pdl=True` plus an `after_k1` hook also passed with `rdy=0` (`o14/kimi_review/pair_frozen.log`).

## WV9 audit

- The consumer-side `fence.proxy.async.shared::cta` and `if (!NOFC)` call remain. Adopted VAR 15136 does not set NOFC.
- Combined sm_90a SASS comparison found all three board WV9 configs instruction-identical to o10k. Both new configs contain async fences in SASS; the combined audit ended `SASS_AUDIT_OK` (`o14/kimi_review/sass_audit_combined.log`).
- `_wv9_usable` checks the original plan id, as required. `_wv9_ld` runs only at launch. Mocked boundary checks confirmed that two caches below 2^31 elements retain LD, and either cache at exactly 2^31 strips it: 15136 selects compiled board VAR 32, while 14848 selects VAR 0. Cache `.numel()` is the FP8 byte count and is a shape property, so this is graph-safe.
- The judge profile confirms the intended real routes: `mkw_gemm<2,1,128,8,...>` on both T256 shapes, `wv9_kernel<128,4,2,1,15136>` on T256 full, and VAR 32 on T128 full.

## Prepare budget and fallbacks

- Constants remain deadline 250 s and failsafe 290 s. The exact-file judge log admitted mkw at 137.2 s with prediction 229.6 s; mkw completed in 38.7 s including build/repack/self-test, plain prepare finished at 195.0 s, and CZ at 213.8 s. All eight A9 checks and all warm buckets passed. No SGLang Marlin MoE JIT was compiled.
- Nineteen slow-node/failure simulations passed 12/12 scored shapes in eager and graph modes. At 1.00x slow-node cost, mkw was correctly skipped (`261.5 > 250`) and CZ finished at 224.8 s. At 0.85x, mkw plus CZ finished at 234.3 s. The worst case, 1.30x with all optional builds failing, finished at 274.2 s in LEAN/board routes. These are below the 300 s cap (`o14/kimi_review/budget/`).
- Two additional 0.85x simulations injected mkw failure after its full build time while mkw was actually admitted. Plain finished at 209.2 s and CZ at 233.9 s, both 12/12 on scored shapes with the board MoE fallback. Thus the admitted-failure path is covered as well as the budget-skip path.

## Local validation (RTX 5070 Ti, all GPU jobs through `dev/gpurun`)

- Plain exact file: 13/13 harness tests, 12/12 scored, 7/7 nearby, each eager and CUDA graph. CZ exact file: the same 13/13, 12/12, 7/7. No failures (`o14/kimi_review/gate*`, `gate_cz*`).
- Scored-shape stress: 14 shapes x 40 fresh-input, cold-L2, reference-checked graph replays = 560/560, `rdy_bad=0` (`o14/kimi_review/gate/stress.log`).
- Additional route-boundary stress at T182, T184, T192, T248, and T264, sliding and full: 200/200 checked replays, `rdy_bad=0` (`o14/kimi_review/stress_boundaries.log`).
- Synccheck on forced T256 full with k1pdl, T256 full, and T256 sliding: all three eager and graph checks passed, `rdy=0`, **0 errors** (`o14/kimi_review/san_synccheck.log`). The test-only driver raised the prepare budget under instrumentation but did not alter kernels or frozen plans.
- Default racecheck on the full emulation layer reported `invalid memcpy_async synchronization` in unchanged WV9 VAR 0 during A9, before the adopted route. The established local policy in `attention_decode/r11/gate_r11.sh` disables memcpy-async checking for WV9; I therefore used a full-async mkw-only run plus a no-async run covering mkw/cold MoE/WV9.
- The no-async racecheck passed all three forced routes and finished with **0 hazards, 0 errors, 0 warnings** (`o14/kimi_review/san_racecheck_noasync.log`). Full-async mkw-only racecheck also passed all three with **0 hazards** (`san_racecheck_mkw_only.log`). Memcheck passed all three and reported **2 host-side Triton `cuFuncSetAttribute` errors, with no device-memory findings** (`san_memcheck.log`); this is the same known local Triton report documented in earlier rounds.

## Author-note assessment

- **`_ms_fused2` has no try between K1 and combine:** inherited, byte-identical o10k behavior and not used by the hybrid. The new `_ms_kw_fused` has its own catch around the complete new sequence; the five injected launch points and graph-capture case above validate its cleanup. Not a delta risk.
- **`if O11_LAB: _o11_lab(...)` with `_o11_lab` undefined:** `O11_LAB` is statically False in both frozen files; import and every prepare path completed without evaluating the name. This is dead lab plumbing, not a runtime risk in the delivered files.
- **Bucket 256 passes `k1pdl=False`:** appropriate for the shipped plan. The split is non-PDL, so cold K1 does not overlap its producer. The optional true path was also directly exercised with a hook and graph replay and passed.

Local execution uses WV9 emulation and mkw S=4 because wgmma and the H200 S=8 route do not run on the RTX 5070 Ti. Real sm_90a SASS was compiled and audited, and the supplied exact-file H200 check passed 13/13 at 1.83292x [1.805, 1.860] with prepare 213.8 s. No `okc` command was run, and no existing source file was edited.
