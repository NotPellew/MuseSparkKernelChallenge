# Review: v2i-B (grouped device MoE), Opus 5.5

**Verdict: CLEAR.** No blocking findings. Reviewed bytes: `serving/m0e_v2i_20261118/B/patch.diff`, md5 `8f97133774f5acf97cd6e2a034392291`, 217,693 B (re-hashed 2026-11-18 02:29 UTC). Parent: A `fcaab758fcb8a0f8a6a2bd56aabc2bee`.

Compared with A, B changes only the `muse_spark_wgs` files: `build.py` adds one source and one export, `wgs_api.h` declares the new function, `wgs_pipeline.cuh` gets a `GROUPED` template flag on `wgs_seg` plus `grouped_fold`, `finalize.py` adds `_pass_norm_kernel` and keeps the same `_weighted_row` body, `route_plan.py` adds the device planner, and `runner.py` adds `_run_device_grouped`. `csrc/wgs_grouped.cu` is new. The model, layer, scheduler and environment files are byte-identical to A. Paths below are post-image paths in the SGLang tree.

## Questions

**1. Lossless and stock-like numerics (impact: stage verdict, rules). Bit-identical to A. MEASURED and DERIVED.**
- MEASURED on H200, real L59/r0 weights. Against warm A's output, `bits_equal` (`torch.equal` on the int16 view, `v2e_probe.py:289`) is true in **72 of 72** B comparisons: 6 blocks × 6 cells × graph and eager (`h200/results/m0eb2_20261118_measure/b*-B.json`, `num.*.baseline`). The FP64 and stock statistics equal A's to the last digit. In the soak, B's worst error against synchronized B and A is exactly 0.0, and `calibration.BA.bits_equal` is true (`soak-B.json`).
- DERIVED, so this is not luck of the fixtures. A merges a split unit as (+0 + first) + last through `red.add` (the two commute bit for bit), then adds the middle shares from k = 1 up with `add.rn.ftz` (`wgs_pipeline.cuh:85-93, 449-461`). B produces the same order. `grouped_piece_start` takes the first piece, then the last, then the middle pieces from the lowest stage up. `grouped_fold` = `det_add(first ? +0 : prev, part)` uses the same `add.rn.ftz`, and an unsplit unit goes straight to the epilogue, as in A (`wgs_pipeline.cuh:476, 618-634`). The piece boundaries come from `grouped_stage_owner`, which computes floor((xe·G − 1)/tot) (`wgs_grouped.cu:25-36`). That is the exact closed form of "largest c with floor(tot·c/G) < xe", which A's `wgs_cta_of` reaches by correction loops. It also uses A's per-launch packets (6 jobs, a shorter last launch) and the full-job costs `WGS_CA[7]`/`WGS_CB[7]`. Every regrouped job has 64 rows, so these are A's costs. Each piece runs A's unchanged `wgs_seg` accumulation over the same stage interval. The scale LUT is A's formula (`(ex+120)<<23` = `(ex-7+127)<<23`). The epilogues are A's `wgs_epi_tile`: `stock_first_round`, the BF16 roundings, SwiGLU into xB, and FP32 gain products into ybuf. The finalize runs the same `_weighted_row` with BLOCK_H 4096, 8 warps and 2 stages.
- Unchanged from A: the router (FP32, outside this module), one packed bank per layer (`fast.weights`), no norm before an all-reduce, and the BF16 activation boundaries.
- Limit: every H200 cell had one live pass (16384-S peaked at 23,168 of 24,576 rows). I closed the planner gap for multiple passes myself (Q3).

**2. Memory and race safety (impact: stage verdict). Safe by stream order. No cross-CTA dependence. The soak ran the real path.**
- Aliasing. Each pass runs on the current torch stream: gather (writes xA = workspace as BF16), then the gate/up grid (reads xA, writes `intermediate`), then the down grid (reads only `intermediate`, writes FP32 ybuf = workspace), then `route_norm_pass` (reads workspace), then the next pass's gather. The CUDA launches use `getCurrentCUDAStream()` and Triton uses the same stream. Each reuse is separated by a kernel boundary, so the TMA (async-proxy) reads of xA have finished before the generic FP32 stores overwrite it.
- Inside a CTA: the per-CTA partial is indexed `nt·NT + tid` as float4, with NT = 512 and nt < 8. That is exactly 16,384 floats, the `FT_T·256` allotted per CTA (`wgs_grouped.cu:104`). Each consumer thread reads back only its own slot. A task's first piece never reads, so slots left over from earlier tasks or from the other grid are never consumed. Both `__syncthreads` are CTA-uniform, because the task loop depends only on `blockIdx`. `seq` advances in step in both producers and the consumers. With `slot = -1` and an empty `WgsPend`, the fixup, flush, `mfl` and `xready` code is unreachable, and the null fields of `Params p{}` are never read.
- No CTA waits on another CTA (no polling, no atomics). The launches are ordinary rather than cooperative, so co-residency cannot deadlock them. A depends on co-residency.
- The soak covered the real path. In `soak-B.json`, `capture_path.grouped` lists all 4 (8K) and 8 (16K) static leaves and `legacy` is empty. It ran 2,000 queued replays per size over three rotated inputs. The device counters read 667/667/666, every bad-call count is 0, and the worst error is 0.0. Its limits: only R inputs, one live pass, and a captured graph rather than the server's eager node. The eager node runs the same kernels and matched A bit for bit in the 768-replay breakable-graph timing.

**3. Crash or fallback on the judge (impact: stage 4 crash, TTFT). No blocking risk found.**
- JIT build. The added source compiled and loaded in the judge image on the H200 (the B arm ran). The warm-load hook took 60.7 s on B against 61.7 s on A (`warm-*.json`), far below `BUILD_TIMEOUT_S` 1200. Registers: 94-96, no spills (builder, CLAIMED).
- Multiple passes, odd T and ranks. Independent fuzz, MEASURED on the local RTX through `dev/gpurun`, using the patch's Triton kernels. B's `compatible_rows` matched A's recursive tiled planner, pass for pass: bounds, live tile count, owners, unused owners = 32, global tokens (padding rows = the pass's first token), and pass-local `pos`. That held in **165 cases, 1,346 passes, 110 multi-pass cases and 70 zero passes**. T ran over 8,192/8,193, 8,459-8,461 and 11,279-11,281 (where the leaf count changes), 16,383-16,385, 22,560/22,561, 24,579, 32,768, 45,121, 65,537, 100,003 and 180,479/180,480 (64 leaves), plus 12 random sizes. Routings: uniform, skewed, all-local, a hot first third (asymmetric splits) and all-remote, with random `lo` and 5 % masked tokens. Output `PASS_FUZZ cases 165 passes 1346 zero_passes 70 multi_pass_cases 110`.
- Static slots: `compatible_leaves` depends only on the shape. More than 64 leaves (T > 180,480) or non-int32 ids fall back to A's general planner (`runner.py:311-324`). An empty rank gives one pass with zero tiles, and the finalize writes +0, as A's `out.zero_()` does. Capacity and tile counts stay within the `TORCH_CHECK` bounds by construction: a leaf of at most 2,820 tokens needs at most 384 tiles.
- The load-time regroup self-test (T = 1,536) runs B's path. If it fails, the process switches to the chunk loop, which is correct but slower, and does not crash. On the H200, `regroup_failed` was empty.
- No host sync remains: zero D2H calls in every B trace region, against 1 × 128 B for A (`trace-*-16384-phases.csv`).

**4. Memory vs stock (impact: rules, stage 4). Within the limit. The KV pool does not shrink.**
- B allocates nothing persistent. Each call allocates 603,979,776 B (workspace + intermediate, a fixed 24,576 rows) + 34,603,008 B of partials + metadata, all with `torch.empty` inside the eager node, and frees them afterwards. MEASURED: transient peak over A **+236,808,704 B** (`decision.json` `transient_delta_bytes`; replay peak delta at 16K: B 775.2 MB, A 538.4 MB).
- The KV pool is sized before any forward. `get_available_gpu_memory(..., empty_cache=True)` releases the self-test's cached blocks first (`serving/sglang/python/sglang/srt/utils/common.py:432`, read in the a55ab7d5 clone, not re-read on 297e54fd). The prefill graph capture runs `_large_call_capture_stub`, so the graph pool does not grow.
- Net: v2g-r1 at about 1 GB under stock (CLAIMED in the brief) plus 0.24 GB stays under stock, and well inside +2 GB/GPU. Server high-water memory at c=16 is UNVERIFIED until stage 4.

**5. Portability and rules (impact: rules). Clean.** Each call plans from its own routes. There is no cache, replay or module state beyond A's. The constants (64-row jobs, 24,576 rows, 64 leaves, `4·sms` programs, the inherited cost tables) are generic and not fitted to these fixtures. I re-ran `check_patch.py`: self-test PASS, result CLEAN, 217,693 of 409,600 B, longest added line 367 of 400.

## Non-blocking notes (next version)
1. Live multi-pass grouped execution has not run on Hopper; only the planner has (my fuzz) and the plumbing (`runner.py:342-356`). Add a >24,576-row cell (16K all-local, or 32K) to the next stage-3 or box job. A bug there would change agreement, not cause a crash, because the planner matches A exactly.
2. The 7 inactive static leaves at 16K cost about 64 µs per call (MEASURED, `inactive_grouped_grid_us`, `trace-B-16384-phases.csv`), about 1.4 % of B's call.
3. `DEPTH` is a constexpr, so the T ≥ 8,192 planner variants (DEPTH 2/3, plus %16 specialization) compile on the first large call. The self-test warms only DEPTH 0 (`selftest.py:44`). Warm them at load.
4. PR quality:
   - Function-local `route_plan` imports (`runner.py:312, 328, 364`).
   - Stale docstrings: the `runner.py:3` module docstring and `run_regrouped` still say "the same kernel" and `copy_route_rows`.
   - The `__init__.py` "Changed for SGLang" list does not mention `route_plan.py` or the grouped path. The file headers already satisfy Apache-2.0 §4(b), but the list should be complete.
   - `grouped_gather` hard-codes 4096, 64, 2048 and the shifts (`wgs_grouped.cu:10-19`). Add `static_assert`s tying them to `HD`/`FT_T`.
   - `grouped_stage_owner` relies implicitly on `MMAX == CHUNK_TOKENS` (bit equality with A, not correctness). Document that, and why the grouped path keeps A's cut points.
5. Three large-call paths now coexist (chunk loop, general regroup, device-grouped). Upstream would want one, or the fallbacks documented as such.

## Evidence I produced
- Artifacts: `/home/yannic/.local/state/dev-job/jobs/20261118T023752-v2iB-review-opus-d6f91100e8d3/artifacts/` (`fuzz_passes.py`, `output.log`, `extracted_md5.txt`).
- CPU work was pinned to CPUs 6, 7, 14, 15 under nice 19 / ionice idle. The GPU ran only through `dev/gpurun`.
- I wrote nothing in the repo except this file, made no git writes, ran no okc command and started no VM.

**CLEAR, md5 8f97133774f5acf97cd6e2a034392291**
