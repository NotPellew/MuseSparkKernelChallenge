# Pre-submit correctness review: MoE `cand_vj_hard2.py`

**Verdict: CLEAN WITH NITS.** No correctness, synchronization, rules, shape, prepare-time, or licensing blocker was found on the checked H200 path. The two nits below do not affect that path.

Reviewed file: `problems/moe_w4a16/rebase/cand_vj_hard2.py`  
Verified MD5: `4fdf3674fbad4ac4ddcbd160d08cc110`  
Upstream: `h200/vjeux_cmp/vjeux/muse_moe_w4a16.py`, whose SHA-256 matches the copy-time record for vjeux commit `3fa2f6b8c529a1107581dda54cfbb0b818223437`.

Method: read the frozen review guide, handoff, MoE task/rules, reference/check code, and synchronization KB; inspected the complete normalized unified diff; traced all TMA releases, barriers, cross-CTA waits, host launch/occupancy code, prepare guards, fallback, scratch lifetime, and output writes. No `okc`, network, GPU execution, or source edits were used. Existing judge/H200 evidence was reviewed, not rerun.

## Nits

1. **The dormant dense fallback would materialize dequantized FP32 weights if ever armed.** `cand_vj_hard2.py:4597-4604` stores `fb_w13`, `fb_w2`, and an FP32 norm in `state`; `cand_vj_hard2.py:4507-4523` uses them for timed GEMMs. That is not a rules-safe fallback under the weight-storage rule in `problems/moe_w4a16/TASK.md:76`, which permits lossless NVFP4 repacking and in-kernel dequantization, not persistent dequantized weight copies. It is **not exercised by this checked artifact**: every guard passed, the judge log says `fallback_ms=none` (`rebase/profiles/cand_vj_hard2.37b6ba05f30f4ce0.log:5-26`), and a scored-M failure raises instead of falling back (`cand_vj_hard2.py:4566-4568`, `4578-4580`). Do not rely on this fallback on another device/weight configuration without replacing it with a rule-compliant path.
2. **The prepare row check is stricter than the official check near zero.** `cand_vj_hard2.py:4450-4453` divides each row by its own norm, whereas `problems/moe_w4a16/checks.py:45-48` also applies a floor of 0.1 times the mean row norm. This cannot false-accept a bad output; it can only reject/fall back on an officially valid near-zero case. All recorded guard rows passed with large margin, so this is not a submission blocker.

## 1. Normalized diff vs upstream

The diff contains only the claimed attribution/license and prepare print, hardening, extension cache rename, and prepare-only validation/fallback additions. No scored dequantization, MMA, SwiGLU, epilogue, normalization, combine, or precision code changed.

- Header, provenance, change notices, and full license: `cand_vj_hard2.py:2-217`.
- `FENCE_PROXY` and non-aligned `WS_JOIN`: `cand_vj_hard2.py:498-509`.
- Six consumer fence sites: `cand_vj_hard2.py:1250`, `1552`, `2150`, `2355`, `2363`, `3034`.
- Cooperative launch: `cand_vj_hard2.py:3753-3771`; occupancy export: `3782-3800`, `4145-4150`, `4207`.
- Extension renamed to `v216xk1`, preventing reuse of the old aligned-barrier build: `cand_vj_hard2.py:4203-4214`.
- Occupancy and nearby guards called in prepare: `cand_vj_hard2.py:4394-4400`; implementations at `4407-4609`.
- Fallback selection is by M only: `cand_vj_hard2.py:4633-4636`.
- Diagnostics remain off: `DIAG=False`, empty `DIAG_VARIANTS`, and `DIAG_BW=False` at `cand_vj_hard2.py:4178-4180`. No `setmaxnreg` was introduced.

## 2. Hardening correctness and completeness

### TMA/generic-proxy release ordering

All generic reads of a reused TMA stage are covered. Each reading lane fences before execution synchronization lets the producer refill or release that stage.

- **Skinny dynamic ring:** generic code/scale loads at `cand_vj_hard2.py:1171-1184`; every lane fences at `1250`, all compute threads synchronize at `1251`, and only then thread 0 refills at `1252-1254`.
- **Skinny non-dynamic ring:** generic loads at `1473-1486`; fence/CTA synchronization at `1552-1553`; refill at `1554-1558`.
- **Fat path:** generic weight reads at `1859-1862` and `1929-1937`, plus generic x reads at `1973`; fence/CTA synchronization at `2150-2151` precedes either refill at `2153-2156`. The WGMMA path has retired its groups before this release (`1912-1920`).
- **WSB release:** generic ring reads at `2298-2309`; every lane fences at `2355`, the CTA synchronizes at `2356`, then thread 0 refills/arrives at `2357-2360`.
- **Non-WSB WS release:** every lane fences at `2363`, `__syncwarp` at `2364`, lane 0 arrives on the per-slot empty barrier at `2365`, and the refill waits for all warp arrivals at `2367-2369`.
- **WGS weight ring:** all four generic code/scale groups are loaded at `3024-3032`; every lane fences at `3034`, each warp synchronizes at `3035`, and lane 0 arrives at `3036`. The producer waits on that empty barrier before reuse at `2763-2768`.

The WGS x-ring is different: its consumers are WGMMA operations (`cand_vj_hard2.py:3060-3070`), not generic shared loads. Its empty arrivals at `3071-3074` and `3088-3089` therefore correctly have no generic-proxy consumer fence. Other bulk-copy sites are initial prologue fills or disabled diagnostic microbenchmarks, not uncovered scored-stage releases.

### Barrier form and cross-CTA waits

- `WS_JOIN` is non-aligned `barrier.sync 2, NTL` at `cand_vj_hard2.py:509`. Every expansion uses the macro: helper arrivals at `2428` and `2501`, WGS producer arrivals at `2749` and `2784`, and compute arrivals at `3442`, `3469`, and `3488`. This is the correct form for rendezvous reached from different PCs. The supplied exact-file H200 synccheck `0048` reported zero errors.
- The aligned `CTA_SYNC` barrier has one PC per rendezvous and includes only the NT compute threads (`cand_vj_hard2.py:503-511`). Barrier 7 pairs one x-producer `bar.sync` (`2780`) with compute-thread `bar.arrive` (`3425-3426`). The 128-wide WGS barriers are warpgroup-local (`2929`, `2949`, `2957`, `2982`). No additional multi-PC aligned barrier was found.
- All in-grid spins—`doneA`, `doneAs`, `xready`, fixup counts, and the final grid counter—are inside `moe_fused`. Both templates launch with `cudaLaunchAttributeCooperative` at `cand_vj_hard2.py:3753-3771`; grid size is the SM count (`3754`, `4383`) and launch bounds require one block per SM (`3259`).
- `okc_occ` checks both templates, the SM count, and cooperative-launch support (`cand_vj_hard2.py:3782-3800`). `_require_occupancy` rejects unavailable cooperation, SM mismatch, or occupancy below one (`4414-4441`). Tiny builds need only the small template; non-tiny/main builds check both, matching the M-dependent launch at `3770-3771`. The judge log records `coop=1`, 132 SMs, and occupancy one for WGS/tiny/tiny2/mid (`cand_vj_hard2.37b6ba05f30f4ce0.log:1-4`).

## 3. Rules and numerical behavior

- **No output caching/replay or input-derived prepare state.** `kernel_fn` reads the current x/ids/weights, allocates a fresh BF16 output, and invokes the kernel for every 384-row chunk (`cand_vj_hard2.py:4628-4655`). Prepare receives weights, not workload inputs. Its guards generate separate synthetic inputs (`4456-4477`); they do not precompute any actual request output. The `_eager_ref` cache is prepare-local validation state and is deleted at `4609`.
- **Scratch reuse is self-initializing, not output reuse.** The launch generation selects the current sum-of-squares buffer (`3415-3419`), while the other buffer and next barrier counter are zeroed (`3429-3432`). Per-call flags are reset after the grid barrier (`3519-3527`). WGS split accumulators are read and zeroed only after the contribution count completes (`2948-2980`). These are live work areas, not cached outputs.
- **Every output is freshly written.** Non-local routes get `S.pos=-1` (`cand_vj_hard2.py:805-815`), so final accumulation remains zero; the final loops store every token/column (`3529-3667`). Multi-chunk calls write disjoint slices of the fresh output (`4651-4654`).
- **Precision is unchanged on the accepted CUDA path.** Weight packing is bit/byte permutation (`4254-4335`), global scales remain FP32 and the norm remains BF16 (`4361-4362`, `4377-4387`), and PRMT scale decoding is selected only after exactness checks on the actual scale bytes (`4160-4165`, `4388-4393`). MMA accumulators, norm statistics, and atomics are FP32; the required returned activation is BF16.
- **No harness/timing tampering.** No reference import, frame inspection, module patching, network, or timed-call host synchronization was found. Timing prints and synchronizations are in prepare/guards or disabled diagnostics. `PDL=False` (`4154`) and all diagnostic switches are false (`4178-4180`).
- **Small-M non-determinism is acceptable.** The FP32 atomic sum-of-squares reductions can vary in association order (`890-901` and the other `ss_cur` atomic sites), but TASK.md imposes an error tolerance, not bitwise determinism. The reported maximum replay-to-replay relative L2 of `5.71e-5` is far below the `1.5e-2` output bound in `reference.py:25` and `TASK.md:58-62`. More importantly, recorded outputs against the reference are about `2.51e-3`–`2.65e-3`, with guard worst rows at most `2.769e-3`, versus bounds `1.5e-2` and `7.5e-2` respectively (`cand_vj_hard2.37b6ba05f30f4ce0.log:5-21`). Thus the observed replay variation does not threaten the correctness criterion.

## 4. Held-out/nearby shapes and prepare budget

- Guards cover M = 1, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128, 256, 257, 384, 385, plus skewed M=128 (`cand_vj_hard2.py:4407-4409`, `4551-4552`). This covers all scored M, all official nearby tests, the tiny/tiny2/MID/main transitions, BIGM=64, and the MMAX=384 chunk boundary.
- All recorded guards passed and `fallback_ms=none` (`cand_vj_hard2.37b6ba05f30f4ce0.log:5-26`). Therefore no scored or official nearby shape takes the dense fallback. A scored guard failure aborts prepare rather than silently selecting a slower or different-precision path (`4557-4559`, `4566-4568`, `4578-4580`).
- For M above 384, the fixed-shape host loop calls the same freshly initialized persistent kernel on 384-row chunks (`4613-4625`, `4651-4654`). M=385 explicitly exercised the tail path. Unguarded M values within these ranges use the same template paths; there is no per-value special case.
- If a non-scored guard did fail, the dense fallback itself is CUDA-graph-safe: a fixed 32-expert loop, no host synchronization, and no input-value-dependent allocation/branch (`4507-4523`). Its weight-storage issue is nit 1 above.
- Cold judge prepare was **164.155 s**, leaving **135.845 s** under the 300 s cap. The supplied cold H200 synccheck prepare of 168.635 s also leaves over 131 s margin. Diagnostics that could add compilations are disabled. This is adequate margin for the exact frozen configuration.

## 5. Apache-2.0 compliance

`cand_vj_hard2.py:2-14` gives source provenance, copyright attribution, and prominent modification notices. Lines `16-217` embed all 201 lines of the upstream Apache License exactly; this was checked programmatically against `h200/vjeux_cmp/vjeux/LICENSE`. The vendored upstream file and license hashes match `h200/vjeux_cmp/vjeux/SHA256SUMS:4,6`. No upstream NOTICE file is present, so no additional NOTICE text is missing. Apache-2.0 redistribution conditions are satisfied for this source artifact.

## Conclusion

**CLEAN WITH NITS.** The frozen, checked H200 path preserves upstream scored math, closes the identified generic/async-proxy and aligned-barrier defects, refuses unsafe launches, has valid scored and nearby paths, fits prepare with substantial margin, and includes compliant attribution. The only rules-sensitive code is the dormant FP32 dense fallback, which is unarmed in the exact judge preparation and must not be carried into a configuration where it can engage.
