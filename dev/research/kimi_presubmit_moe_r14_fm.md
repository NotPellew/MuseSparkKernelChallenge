CLEAN — no correctness, rules-compliance, or frozen-path issue found in `problems/moe_w4a16/cand_r14_fm.py`.

Reviewed the exact file, SHA256 `fcd6ff0db01a4617762a866de8b75e28997e2772119116a57e3c114088fe5780`, against `cand_r11_f3.py` (`a55d3c87957417291d646afbd68e0220ca43a409d7bf1ab36f5356e0f713ece2`). The supplied judge result is check `3c73ea2804d64be1`, 1.694x, 5/5, fused path ok. No `PRESUBMIT_*opus*` file was read, no `okc` command was run, and no existing source file was modified.

## Issues

None. No severity/file:line/fix entries are required.

## Evidence

### Diff and live experiment selection

- The r11-to-r14 diff contains the stated PW, U2, LH/PR/PL2 experiment scaffolding and the changed variant/table entries; the repacking, combine, host launch, fallback, and `kernel_fn` logic are otherwise unchanged.
- A programmatic decode of all 17 `VARIANTS` found `LH=0` and `PR=0` in every instantiation (`cand_r14_fm.py:1018-1022`). Thus no compiled kernel has the `.L2::256B` hint, and the `PR==1`/`PR==2` loads-only/compute-only probes at `:550-558` and `:629-644` are compiled out. There is no variant with `DSSE>=32768`, much less one with a nonzero probe field.
- U2 is present only in the intended bs16 K1 (`DSSE=10242`, variant 2) and bs32 K2 (`DSSE=25218`, variant 10). PW is set on K2 variants 9, 10, 13, and 15 (`:1631-1639`, `:1670-1679`).
- Every `DEFAULTS` choice, `fallback3`, and the generic-scale path has `KNOBS0`, hence `pf1=pf2=0` (`:1670-1679`, `:1857-1867`, `:1892-1908`, `:2034-2039`). Therefore the pre-wait PL2 branch at `:1099-1114` cannot execute on any judge/table/input-shape path. Self-test/graph fallback only selects `fallback3`, and non-fast scales only select `sfgen_ids`; neither enables LH, PR, or PL2. Bucket selection is shape-only (`:1851-1854`).

### PW is weights-only in exact sm_90a SASS

- I built the exact generated source with CUDA 13.4 for `compute_90a/sm_90a`, using the candidate's optimization flags, and audited `nvdisasm -gi` inline source origins plus `cuobjdump -sass` for all eight K2 instantiations and PDL K3.
- All four PW variants have exactly the expected number of plain `LDG.E.NA.128` weight loads before the first `ACQBULK`: `DSSE=17025`: 5; `25218`: 10; `18945` KS2/RB2: 10; `18945` KS4/RB1: 5. These map to `ldg_w_pre` (`:93-105`) through `phase_start` (`:746-773`, `:1098`).
- Across every K2 variant, including fallback `DSSE=513` KS4, generic-scale `DSSE=514`, the 1024-bucket `DSSE=513` KS2/RB2, and the 512-bucket cp.async `DSSE=658`: **zero loads inlined from `ldg_xx`, `cp_async_x`, or `ld_dep_f4` occur before `ACQBULK`; zero dependent inter loads use a non-coherent `.nc`/`.CONSTANT` path.** Direct and cp.async inter accesses are after the wait at `:1115-1120`.
- The other pre-wait global accesses are only fresh routing IDs, prepared W2 codes/scales, or the dormant PL2 `UBLKPF.L2` operations on `ring.wp`/`ring.sp`. Some non-PW variants also have ordinary `.nc` or cp.async weight prologues before the wait; these are prepared weights, not predecessor outputs.
- PDL K3 has 16 independent pre-wait loads (eight IDs and eight routing weights), and all 16 dependent y vector loads from `ld_dep_f4` are after `ACQBULK` (`:1216-1269`). The BF16 norm-weight load is independent.
- The six XR2 kernels also passed a separate SASS ordering audit: every named `BAR.SYNC` has an unpredicated preceding `DEPBAR`, with no `LDS.128` between wait and barrier (`:567-590`). Result: 6 kernels, 0 errors. The full SASS audit reported `K2 8 K3 1 errors 0 globaltimer False`.

### U2 tails use valid, unconsumed dummy weight loads

- At `cand_r14_fm.py:532-560`, U2 uses `UNR=2*DSS` and `NSS%UNR==0`. The live bs16 K1 has NSS8/DSS2/UNR4; bs32 K2 has NSS16/DSS2/UNR4, so there is no partial unrolled iteration.
- For global super-step `q=tl*NSS+ss0+i`, the ring consumes q and issues for `q+DSS`. When `q+DSS>=total`, `issue_u` selects `a.wq`/`a.wsf`, forces row-block offsets to zero, and skips `advance()` (`:434-451`). Its four code loads and one scale load per RB stay within the allocated first weight code super-step and first 16-byte scale element, respectively.
- Such a store targets a ring slot for a position beyond the warp's final super-step, so no subsequent consume exists. On an intermediate task boundary, `q+DSS<total` remains true and the real next-task weights are loaded instead. This establishes both the tail bound and the fact that dummy data cannot affect output.
- Hot-expert routing gives active CTAs one task and directly exercises this tail at bs16 and bs32. Fresh graph checks passed there, and memcheck on normal, all-duplicate hot-expert, and wholly nonlocal bs16/32 runs reported **`ERROR SUMMARY: 0 errors`**.

### Fresh-input graphs, nearby shapes, duplicates, and sanitizers

- Standard `harness_local.py --shapes all --seeds 2`: **46/46 PASS**. Standard `dev_graphcheck.py --shapes all --seeds 2`: **46/46 PASS**. Typical relative L2 error was about `2.5e-3`, versus the `1.5e-2` limit; the reference row checks also passed.
- The expanded stress driver completed **933/933 checks**. It covered eager and captured-graph execution at bs1, 2, 4, 8, 12, 16, 32, 33, 40, 100, 128, 257, 300, 512, 600, 841, 1024, 1025, 1500, and 2048. Every graph was captured once; each replay copied in newly generated hidden states, top-k IDs, and top-k weights, flushed 256 MiB for cold L2, replayed, synchronized, and ran `reference.check_implementation`.
- It passed **100/100 replays at each of bs1, 16, 32, 300, 600, and 1025**, including the explicitly required bs16/32 and the bs40/1025 chunk-tail coverage. Skewed graph runs passed 20/20 at each of bs16, 32, 128, and 600.
- All-slots-duplicate hot-expert, mixed-duplicate, and wholly nonlocal graph cases passed at bs4, 16, 32, 33, 257, and 1025. These also cover empty experts; wholly nonlocal outputs were exactly zero. Hot bs16/32 had 10/10 duplicate-expert graph replays each.
- Forced fallback3 graph runs passed at bs16, 32, 128, 512, and 1025. Forced generic-scale graph runs passed at bs16, 32, 128, and 257. A separately prepared state with an actual negative W13 E4M3 scale and subnormal W2 scale selected `sf_fast=False` and passed 20/20 fresh graph replays at bs128.
- The real 512-bucket kernels were forced at fitting sizes: bs256 20/20, bs300 20/20, and bs328 100/100, **140/140 total**. At bs328 both variants use exactly this GPU's 101376-byte dynamic-shared-memory limit. Including standard suites, stress, and these forced runs gives **1165/1165 passing output checks**, excluding sanitizer-run reference checks.
- `compute-sanitizer --tool racecheck --kernel-name kns=moe` covered bs1, 16, 32, 40, 300, 600, and 1025, plus duplicate and nonlocal bs16/32, in addition to prepare-time launches. Every requested output passed and the final summary was **`RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`**.

### Precision, frozen behavior, and graph/rules compliance

- `post_norm_w` remains BF16 in the live state (`cand_r14_fm.py:2024`); the combine host wrapper requires BF16 (`:1530`) and `nw1p4` forms `1+w` in FP32 inside the kernel (`:795-800`). The FP32 `nw` field at `:1487` belongs only to the dead mega wrapper (`MVARIANTS=[]` at `:1650`); ordinary GEMM sets it null (`:1428`). The SGLang fallback's effective norm weight is returned to BF16 (`:1954`).
- NVFP4 codes and E4M3 scales are only losslessly rearranged in prepare; codes in zero-scale groups are zeroed without changing their values (`:1750-1795`). Global scales remain FP32. Hidden states and inter are BF16, K2's y is FP32, and output is BF16 (`:1898-1900`). No FP8 activation or lower-precision weight copy exists.
- `TUNE=False` (`:1612`, `:2204`). `MOE_TIM` defaults to zero, `g_tim` is null (`:1384`), and exact sm_90a SASS contains no `GLOBALTIMER`. No timing patch, harness access, reference import, input-derived cache, output replay, process creation, or network access exists in the timed path.
- `kernel_fn` reads fresh tensors and allocates fresh inter/y/out on every call (`:1884-1909`, `:2175-2195`). Branches/chunking are based on shapes/config only. Occupancy queries are precomputed for every used variant and chunk size (`:2122-2130`). Standard and adversarial CUDA-graph captures/replays passed.

Local execution was correctness-only on sm_120 through `dev/gpurun`; H200 performance was not re-measured. On sm_120, bs512/600 select fallback3 because the 512 choice exceeds the 101376-byte shared-memory limit at those sizes. The actual 512 kernels were instead forced at the fitting sizes above and audited in sm_90a SASS. The supplied H200 judge log reports `fused path ok` with no fallback warning; I did not independently execute the H200 bs600 configuration.
