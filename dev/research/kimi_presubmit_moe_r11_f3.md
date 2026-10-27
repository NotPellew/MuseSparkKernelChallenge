# Independent second-opinion pre-submit review: `cand_r11_f3.py`

**CLEAN** — no correctness, rules-compliance, or frozen-path issue found in the exact file.

Reviewed `problems/moe_w4a16/cand_r11_f3.py`, SHA256 `a55d3c87957417291d646afbd68e0220ca43a409d7bf1ab36f5356e0f713ece2`, against `cand_r8_f1cpa.py`. The other reviewer's file was not read.

## Issues

None.

## Evidence

### The shared cp.async x ring has the required cross-warp completion and reuse ordering

- The live XR2 variants execute `cp.async.wait_group` in every thread, then `bar.sync(1 + ks, RBG * 32)`, before any warp consumes the shared slot (`cand_r11_f3.py:510-514`, `:551-556`). Every thread commits a group on every super-step, including an empty group when there is no next copy (`:517-534`), so per-thread group counts stay aligned. The barrier is after every issuing thread's own wait; therefore all producers' copies are complete before any reader proceeds.
- The same barrier also protects slot reuse: all reads of the previous slot precede a thread's arrival, and the refill is issued only after the barrier (`:511-556`). Rings are disjoint per k-slice group, and device/host allocation agrees on `KS` rings for XR2 (`:1020-1025`, `:1266`). Prologue copies and commits are before the task loop (`:882-895`). Cross-task lookahead uses `xpn` only when that task exists (`:525-532`).
- I built the exact source as `cuda.sm_90a.cubin`. A separate instruction audit of all six XR2 kernels found an unpredicated `DEPBAR` before every named `BAR.SYNC`, with no `LDS.128` between the wait and barrier. The observed one/two static barrier sites per kernel match DSS1/DSS2 unrolling.
- `compute-sanitizer --tool racecheck --kernel-name kns=moe` covered bs1, 8, 16, 33, 130, 256, 512, 600, and 1025, in addition to the prepare-time launches: **RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)**. Every requested output also passed the reference. `synccheck` at bs1, 8, 16, and 130 reported **0 errors**.
- The bs16 K2 choice is DSS1 with XD4 (`dss=641`) at `:1543` and `:1584`. Its prologue and chunk-refill indexing at `:897-902` and `:561-569` preserve four-chunk lookahead across super-steps and task boundaries. It passed 100 fresh-input graph replays at bs16, plus bs12/32/33/40 coverage of the related XD paths.

### No predecessor-output load is hoisted before the PDL wait in sm_90a SASS

- K1 is launched without PDL, while K2 and K3 use the PDL chain (`cand_r11_f3.py:1817-1819`). K2 performs only routing and prepared-weight ring setup in `phase_start` before `griddep_wait`; `phase_loop`, including every direct or cp.async inter load, is after it (`:1026-1032`). K3 reads only fresh ids/topk weights and the prepared norm weight before its wait; every dependent y load uses `ld_dep_f4` afterward (`:1163-1177`).
- The exact sm_90a audit covered all **9 K1, 8 K2, and the PDL K3 instantiation**, including fallback3 and generic-scale variants. It found **zero x/y loads before the first ACQBULK** and **zero K2 variants using non-coherent `.nc` inter loads**. K3 has 17 vector global loads (16 y plus norm weight), all after ACQBULK in this build. K1's x loads were also after the linear ACQBULK; normal stream ordering is its operative guard because it is launched without PDL.
- Actual flavor note: this frozen file selects `XLD2 = 2` (`:1552`), so direct K2 inter loads are plain `LDG.E.128`, and XR2 inter copies are `LDGSTS`/`cp.async.ca`; the optional `.cg` flavor is not the live choice. The audit checked these actual instructions, not just the source comment. Fallback K2 (`dss=513`) and generic-scale K2 (`dss=514`) are included and have zero pre-wait loads.

### Fresh-input graph, edge-shape, duplicate, fallback, and generic-scale checks pass

- Standard `harness_local.py --shapes all --seeds 2`: **46/46 PASS**. Standard `dev_graphcheck.py --shapes all --seeds 2`: **46/46 PASS**. Typical whole-output relative L2 error was about `2.5e-3`, versus the `1.5e-2` limit.
- A separate stress driver completed **720/720 checks**. It covered eager and captured-graph execution at bs1, 2, 4, 8, 12, 16, 32, 33, 40, 100, 128, 257, 300, 512, 600, 841, 1024, 1025, 1500, and 2048. Each graph was captured once; every replay copied in newly generated hidden states, top-k ids, and top-k weights, flushed 256 MB for cold L2, replayed, synchronized, and ran the reference check.
- The stress included **100/100 passing replays at each of bs1, 16, 300, 600, and 1025**, plus skewed routing/outliers, all-slots-duplicate hot-expert routing, mixed duplicates, and wholly non-local batches. Wholly non-local outputs were exactly zero; duplicate and hot-expert cases passed at bs4, 33, 257, and 1025. These cases also leave experts with zero tokens.
- Forced fallback3 graph runs passed at bs16, 128, 512, and 1025. Forced generic-scale graph runs passed at bs16, 128, and 257. A separately prepared state with an actual negative W13 E4M3 scale and a subnormal W2 scale selected `sf_fast=False` and passed another 20/20 fresh graph replays at bs128.
- The real 512-bucket variants (not fallback3) were forced at bs256, 300, and 328: **140/140 checks passed**, including **100/100 at bs328**, where each kernel uses exactly this GPU's 101376-byte dynamic-shared-memory limit.
- Thus the eager/graph/fallback/custom suites account for **952/952 successful output checks**, excluding the additional sanitizer-run reference checks.

### Bucket selection, chunking, and per-bucket fallback are shape-only and covered

- The 512 and 1024 entries are present at `cand_r11_f3.py:1588-1589`; nearest-log bucket selection is shape-only (`:1762-1765`). Batches above 1024 are split into independent chunks (`:1522`, `:2100-2106`), keeping routing pair indices within `uint16_t`. bs1025, 1500, and 2048 passed eager and fresh graph checks, including adversarial routing at bs1025.
- Prepare self-tests include bs16 and `b - 23` for every bucket above 256 (`:1960-1962`). A self-test failure changes only the affected bucket to fallback3 (`:1973-1985`), and graph-validation failure likewise affects only that bucket (`:2056-2083`). Forced fallback3 correctness was verified as described above.
- On sm_120, bs512 and bs600 exceed the 101376-byte shared-memory limit for the 512 choice and therefore exercised fallback3 locally. I did **not** independently execute the H200 bs600 configuration. The actual 512 kernels were instead forced at the fitting sizes above and audited in sm_90a SASS. On the H200 judge, prepare's reference self-test covers bs489/1001 and graph validation covers bs512/1024; the supplied `1d9780b0f6f24c10` log reports `fused path ok` with no per-bucket fallback warning.

### Precision, frozen behavior, and graph rules are compliant

- `post_norm_w` is stored as BF16 (`cand_r11_f3.py:1935`), the live combine requires BF16 (`:1441-1442`), and `1 + w` is formed in FP32 inside the kernel (`:727-732`). The FP32 `nw` pointer at `:1398` belongs only to the dead mega host wrapper; `MVARIANTS = []` (`:1561`) and the ordinary GEMM sets `a.nw = nullptr` (`:1339`). No live FP32/wider norm-weight copy exists. The SGLang fallback also returns its effective norm weight to BF16 (`:1865`).
- NVFP4 codes and E4M3 scales are only rearranged/copied in prepare; global scales remain FP32 (`:1661-1706`). Hidden states and inter are BF16 (`:1809`), K2's y is FP32 rather than a precision demotion, and output is BF16 (`:1810-1811`). No FP8 activation path exists.
- `TUNE=False` (`:1523`, `:2115`), and the timing/tuning harness is absent. `MOE_TIM` defaults to zero (`:31-33`), `g_tim` is a constant null pointer (`:1295`), and the exact sm_90a SASS contains no `GLOBALTIMER` instruction.
- `kernel_fn` rebuilds routing and allocates fresh inter/y/out on every call (`:1795-1820`, `:2086-2106`). Occupancy queries are precomputed for every used variant and chunk size (`:2033-2041`). No host synchronization, input-value host branch/allocation, output caching, reference import, harness access, timing patch, process creation, or network access exists in the timed path.

Local execution was correctness-only on sm_120 through `dev/gpurun`; H200 performance was not re-measured. No `okc` command was run.
