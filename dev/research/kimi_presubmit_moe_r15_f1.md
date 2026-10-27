CLEAN — no correctness, rules-compliance, frozen-selection, PDL, RB2-tail, or shared-ring issue found in `problems/moe_w4a16/cand_r15_f1.py`.

Reviewed the exact file, SHA256 `e673cf1f28f7c2ac57063ddbef79b119656a7be18e44efd5af53549e546ea058`, against `cand_r14_fm.py` (`fcd6ff0db01a4617762a866de8b75e28997e2772119116a57e3c114088fe5780`). The supplied judge result is check `6d87ac45ffac4ea3`, 1.746x, 5/5, fused path ok. This was an independent second-opinion review: no `PRESUBMIT_*opus*` file was read, no `okc` command was run, and no existing source file was modified.

## Issues

None. No severity/file:line/fix entries are required. The retained-variant register-spill note below is informational, not a correctness or rules defect.

## Evidence

### Diff and proof that the experimental machinery is unreachable

- The intended table change is present at `cand_r15_f1.py:1882-1891`: bs1 selects K1 variant 6 (KS8/RB2); bs8 selects K1 variant 5 (KS4/RB2) and K2 variant 14 (KS4/RB2); bs16 retains K1 variant 5 and selects K2 variant 8 (KS2/RB2); bs32 selects K1 variant 1 and K2 variant 8 (both KS2/RB2). bs1 K2 remains the RB1 variant 13.
- I programmatically decoded all 16 `VARIANTS` from `:1834-1858` using the bit layout at `:1153-1174`. Every `DSSE` is at most 18945; every one has `LH=0` and `PR=0`. Consequently no instantiation has IL, IL2, BK/PT TMA-mbarrier rings, BO/BR alternative task order, the L2 weight-load hint, or any loads-only/compute-only probe. `MVARIANTS=[]` at `:1862`.
- Because no compiled variant has IL/IL2, the extra `_il_copy`/`_il2_copy` calls at `:2275-2280` are not executed and those weight copies are not created. With `LH=0`, `task_of` at `:300-316` reduces to r14's `blockIdx.x + tl*G`; PT's producer warp and the CX/BO special cases are compiled out.
- Every `DEFAULTS` entry, `fallback3`, and the generic-scale selection has zero knobs (`:1882-1891`, `:2096-2106`, `:2281-2286`). Thus `pf1=pf2=0`, so even the compiled PL2 bulk-prefetch branch at `:1295-1318` cannot execute. Self-test and graph-validation failure can only substitute `fallback3` (`:2309-2317`, `:2415-2419`), whose K1/K2 are variants 4/12 with DSSE 1/513. Non-fast scales select only variants 7/15 with DSSE 2/514 (`:2133-2134`). Neither fallback can set LH, PR, BK, PT, IL, BO, BR, or a nonzero prefetch knob.
- Input shapes only choose a bucket or a 1024-token chunk (`:2090-2093`, `:2422-2442`); they cannot synthesize a variant. The exact bs1–40 mapping is bs1–2→bucket 1, bs3–11→8, bs12–22→16, and bs23–40→32. Unsupported configs go to the ordinary SGLang/torch fallback, not an experimental CUDA variant.
- The sm_90a binary contains exactly 18 shipped functions: 16 GEMMs and two K3 combine forms. There is no mega or lab kernel.

### RB2 row groups, token tails, and registers

- W13 has 512 and W2 has 256 row blocks per expert. `NRBG=a.nrb/(RBG*RB)` at `:1192` is exact for every compiled variant, not only the table selections. For the new small-batch RB2 kernels: variant 6 K1 has `RBG*RB=2`, NRBG 256; variant 5 K1 has 4, NRBG 128; variant 1 K1 has 8, NRBG 64; variant 14 K2 has 4, NRBG 64; variant 8 K2 has 8, NRBG 32. There is therefore no partial two-row-block tail on any shipped fused path. Other expert counts or nearby batch shapes do not change these per-expert row counts; a different `d_expert` is rejected by the fused-path guard at `:2426-2427`.
- Routed-token tails are separate and are handled by ceiling tile counts at `:253-255`, zero-row padding in `setup_xp` at `:613-625`, and `idx<ti.cnt` epilogue guards at `:861-865`. Duplicate routes count once per token/expert and combine their gate weights. One-hot-expert graph tests at every bs1–40 forced every token-tail size through each new RB2 bucket; ordinary, skewed, duplicate, mixed, and empty routing also passed.
- The five newly selected small-batch RB2 functions use 125 registers (variant 6) or 127 registers (variants 1, 5, 8, 14) on sm_90a, with **zero stack frame and zero spill loads/stores**. Their sm_120 `localSizeBytes` is also zero.
- The full retained set is not uniformly spill-free: variants 2, 3, 10, and 11 have 16-byte sm_90a stack frames, variant 9 has 32 bytes, and generic variants 7/15 have 16 bytes; ptxas reports 12–52 bytes of spill traffic depending on the variant. These are outside the newly selected bs1/8/16/32 RB2 set and caused no correctness, race, or memory error. This is a performance observation only, not a blanket no-spill claim.

### Exact sm_90a SASS: no TMA rings, PDL ordering, and shared x ring

- I built the exact generated source with CUDA 13.4 for `compute_90a/sm_90a`, using the candidate's optimization flags, and audited all 18 functions with `nvdisasm -gi` inline source origins and `cuobjdump` SASS/resource usage.
- The opcode scan found **zero mbarrier, TMA, or bulk-copy instructions**. The only bulk-like opcodes are 22 `UBLKPF.L2` bulk-prefetch operations; these are not copies and their runtime knobs are always zero as proven above. No `GLOBALTIMER` exists.
- Across all 16 K1/K2 instantiations, every dependent x/inter access identified from `ldg_xx` or `cp_async_x` is after the first `ACQBULK`: **zero predecessor-output loads before the wait**. K2 has no dependent `.nc`/`.CONSTANT` load. This includes direct loads, shared-x-ring copies, generic-scale, fallback, and all RB2 variants (`:1320-1325`).
- PDL K3 has all 16 y vector loads from `ld_dep_f4` after `ACQBULK` (`:1460-1470`). The non-PDL K3 form has no `ACQBULK` and is launched without PDL overlap. Independent IDs, routing weights, and BF16 norm weights may load before the wait.
- All four PW K2 variants have exactly the expected prepared-weight loads before the wait and no dependent inter loads: variants 8, 11, and 14 have 10 each (RB2), and variant 13 has 5 (RB1).
- All eight XR2 kernels passed the shared-ring SASS audit: an unpredicated per-thread cp.async wait precedes the named barrier, no vector shared read occurs between that wait and barrier, cross-thread reads follow the barrier, and a refill cannot follow prior reads without the next barrier. This matches `cp_wait` then `named_bar` at `:701-705` before reads at `:748-750`. Summary: **8 kernels, 0 errors**.

### Fresh-input graphs, nearby shapes, duplicates, and sanitizers

- The main local suite passed **1603/1603 output checks**: 10 eager checks and 1593 captured-graph replay checks. Every graph was captured once; each replay copied in newly generated hidden states, top-k IDs, and top-k weights, read/wrote a 256 MiB flush buffer for cold L2, replayed, synchronized, and ran `reference.check_implementation` (or exact-zero checking for wholly nonlocal input).
- bs1, 8, 16, 32 and requested nearby bs3, 12, 24, 40 each passed **100/100** ordinary-routing graph replays. Typical relative L2 error was about `2.5e-3`, below the `1.5e-2` limit; row checks passed too.
- Every bs1–40 passed two ordinary plus two one-hot-expert graph replays. Each required/nearby size also passed 20 skewed-routing replays and 10 each of all-duplicate hot-expert, wholly nonlocal/empty, mixed-empty, and mixed-duplicate cases. Larger and chunk-tail shapes through bs2048 passed, including bs64, 96, 128, 192, 256, 257, 300, 328, 512, 600, 841, 1024, 1025, 1500, and 2048. Forced fallback3 and forced generic-scale graph paths passed.
- All 16 compiled GEMM variants were exercised by at least one graph case. The actual 512-bucket variants were forced at bs328 with ordinary and hot routing because they exceed this sm_120 GPU's 101376-byte shared-memory limit at bs512/600. Those forced cases passed graph, racecheck, and memcheck.
- `compute-sanitizer --tool racecheck --kernel-name kns=moe` covered the new bs1/8/16/32 variants, nearby bs3/12/24/40, hot/duplicate/empty routing, bs128/256, forced-512 bs328, generic, and fallback. All 38 driver checks passed; final summary: **RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)**.
- The same 38-case set under memcheck passed every output check and ended with **ERROR SUMMARY: 0 errors**.

### Precision, frozen behavior, and graph/rules compliance

- Live `post_norm_w` storage remains BF16 (`cand_r15_f1.py:2265`); host wrappers require BF16 (`:1656`, `:1743`) and `nw1p4` forms `1+w` in FP32 in-kernel (`:933-938`). The FP32 `nw` assignment at `:1699` belongs only to the uninstantiated mega path. No wider live norm-weight copy exists.
- NVFP4 codes and E4M3 scales are rearranged, not dequantized (`:1962-2007`). The code repack is one-to-one and uses exactly the original `R*2048` bytes per expert; scales likewise use the original `R*256` bytes. Zero-scale groups have zeroed codes without changing their mathematical values. Global scales remain FP32.
- Hidden states and inter are BF16, K2's y is FP32, and output is BF16 (`:2139-2141`). Every timed call allocates fresh inter/y/out and reads the current input tensors; no input-derived cache or output replay exists.
- `TUNE=False` (`:1825`, `:2451`), timing instrumentation is compiled out, and the occupancy caches are shape-only. `kernel_fn` has no host synchronization or value-dependent host branch; the synchronizations found at `:2307-2418` are prepare-time self-tests only. No timing patch, harness access, reference import, process creation, or network access exists in the submission's timed path.

Local execution was correctness-only on sm_120 through `dev/gpurun` with `.venv-judge/bin/python` and CUDA 13.4. H200 performance was not re-measured. On sm_120, bs512/600 select fallback3 for the shared-memory reason above; the supplied H200 judge result reports `fused path ok`, and I did not independently execute the H200 bs512 configuration.
