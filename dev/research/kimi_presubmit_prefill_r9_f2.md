CLEAN — no submission-blocking correctness, graph-safety, freshness, precision, build, or rules issue found.

# Independent second-opinion pre-submit review — `cand_r9_f2.py`

Scope: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r9/cand_r9_f2.py`, MD5 `43a141ed8362a15ffa2fa0951eb86e8b` and SHA-256 `ba2e8c4a4238429b851984091b9998bed7176b3db0686fa8f683055ddf1e6cc9`, reviewed against `problems/prefill_layer/cand_r8_f2.py`. The supplied result is judge check `921000ff885942a4`, 5/5 tests, 1.410x [1.389, 1.431], content hash MATCH. I did not run `okc`, did not read any `PRESUBMIT_*opus*` file, and did not change the candidate or another existing source file.

## Issues

None. There are no severity/`file:line`/fix entries to report. The completed evidence is below; local H200-only coverage limitations are listed separately and are not observed defects.

## Diff and live-plan audit

The exact diff has 598 insertions and one replaced line. It adds the `ck` CUDA/Python block, three lines selecting it in `_moe_hybrid_fx`, validation/fallback support, and two `TUNED` entries. There are no unrelated changes.

- `TUNED` (`problems/prefill_layer/r9/cand_r9_f2.py:4559`) selects `(0,1,256)` at bucket 3012 and `(0,1)` at bucket 16384. The latter inherits threshold 128. Bucket 753 has no `ck` entry and therefore retains the r8 `fx` path.
- The supplied H200 log confirms `ck_ok=True`, both entries retained, and no validation fallback (`r9/profiles/cand_r9_f2.921000ff885942a4.log:6-12`). Its profiles contain `ck_gemm<8,2,16,8,...>` on the scored ck shapes, so the literal S=8 H200 kernels were built and executed, not silently disabled.
- The frozen source uses two variants only, `(8,2,16,8,{gated},0,1,1)` at `:3384`. `TUNE=False` at `:147` and `LAB=False` at `:4635`.

## CUDA-graph and fresh-input safety

### Device-side split and fixed resources

`_hsplit_kernel` and `_hcnt_kernel` (`cand_r9_f2.py:1039-1056`) classify routes with `count > thr` as hot and `0 < count <= thr` as cold. `_moe_hybrid_ck` supplies the current device histogram to those kernels and to `ck_setup` (`:3513-3544`). No count, plan length, or route position is read on the host.

`ck_setup` (`:3261-3292`) computes the cold prefix positions and a heaviest-first active plan in one warp. `ck_scatter` (`:3295-3310`) assigns every cold route a slot with device atomics and writes every `posc` entry, including `-1` for hot/nonlocal routes. The two GEMM launches use a fixed grid derived from the SM count and prepare-time occupancy (`:3459-3464`); the dynamic task counter and all work selection remain on-device.

The cold allocation is `P = min(T * TOPK, N_LOCAL * thr)` at `:3448`. Since at most 32 experts can each have at most `thr` cold routes, total cold rows cannot exceed `P`. Scatter also bounds both the per-expert slot and `q < cap`. A supplemental CPU property check passed 4,010 count distributions, including the threshold extremes; this supplements, rather than replaces, the kernel tests.

An AST scan of `_ck_y`, `_moe_hybrid_ck`, and `_ck_choice` found no `.item()`, `.cpu()`, `.tolist()`, `.numpy()`, or `torch.cuda.synchronize()` call. Python branches depend on shapes, frozen configs, or capture state, not input values. The C++ call wrappers only fetch the current stream and launch fixed grids (`:3346-3373`); occupancy and function-attribute APIs are confined to prepare.

### Per-call reconstruction and empty plans

Every `_ck_y` call allocates fresh `plan`, `pe`, `cur`, `ctr`, `xrow`, `posc`, `inter`, and `y` (`:3449-3456`). `ck_setup` clears both task counters and every scatter cursor (`:3284-3291`). The layer zeroes the route histogram before every routing call (`:3704`). No input-derived tensor is retained in `_CK` or `state` for the next call.

Zero local routes produce `na = 0`, hence zero tasks; every `posc` is still rewritten. Hot-only plans have an empty cold side, and cold-only plans have an empty hot side. The weighted sum reads a row only when its current `posmap` or `posc` is nonnegative (`:3477-3492`). Thus uninitialized tail rows cannot be consumed.

The 3012 overlap follows the same fork/join pattern as r8: the side stream waits for the split, ck K1/K2 remain stream-ordered on that side stream, and the main stream joins before `_wsum_hc_kernel` (`:3527-3539`). Eager `record_stream` calls cover returned/input tensors and are skipped during capture. Quack cursors are separate from ck cursors.

The phrase “decode once” is per 128-route pass, not a correctness invariant: at threshold 256, experts with 129–256 routes intentionally take two passes through `c0 += NTMAX * 8` (`:3246-3254`). The threshold and multi-pass cases are included in the runtime matrix.

## Precision and weight storage

The ck pair consumes the existing lossless fragment-ordered NVFP4 repack (`:2714-2759`), not a wider-precision weight copy. Its `dequant` and scale code (`:3047-3064`) matches the existing fx path. Input and intermediate activations are BF16 (`:3072-3074`, `:3207-3213`), with FP32 MMA accumulation. The K2 FP32 route-output behavior is the same as the previously reviewed fx path; no new BF16-weight conversion or lower-precision activation is introduced.

The fast scale path is used only when all scale bytes pass the existing `sf_fast` check. Otherwise `prepare` does not enable ck and the existing generic-scale fx path remains in force (`:4710-4719`, `:3496-3503`). An independent arithmetic check confirmed the fast encoding exactly represents `sf * 2^118` for all 119 allowed normal bytes and decoded all 16 E2M1 codes correctly; zero-scale groups are zero because repack clears their codes. BF16 norm weights remain BF16, router hi/lo remains the explicitly allowed pair, and KV/query dtypes are unchanged. The diff does not touch attention, so it adds no key skipping, sparsity, or KV precision change.

## CUDA build, PDL, and shared-memory ordering

The exact two-variant ck source compiled successfully for sm_90 with local CUDA 13.4. After `load_inline`’s standard three-line preamble, the generated `cuda.cu` is byte-identical to the source regenerated from the frozen candidate. The supplied judge log independently confirms a successful sm_90 build with occupancy 1 (`r9/profiles/cand_r9_f2.921000ff885942a4.log:6`). New host vector initializers use explicit `int64_t` casts, including `localSizeBytes` (`cand_r9_f2.py:3325-3330`). No shape-dependent C++ instantiation or host narrowing pattern was found for nearby shapes; the same two kernels handle all T.

The new ck kernels use plain stream-ordered launches (`:3008`, `:3371-3372`), not PDL. Their sm_90 SASS contains no `GRIDDEP` or `ACQBULK` instruction, so the new-kernel predecessor-output/PDL concern does not apply. The pre-existing fx PDL code is outside the functional diff.

Source order is `cp.async.wait_group` followed by `__syncthreads()` before shared-memory consume/refill (`:3143-3146`). In the exact sm_90 SASS, each GEMM has five S=8 `DEPBAR.LE SB0,0x6` sites, one per token-tile class. All ten sites have a subsequent `BAR.SYNC` before any shared or global memory operation. Two sites schedule independent integer address arithmetic between the wait and barrier; no memory instruction intervenes. The final `cp_wait<0>` needs no epilogue barrier because the epilogue uses registers/global outputs; task/pass boundaries synchronize before stage reuse (`:3193-3195`, `:3237`, `:3247`).

The exact S=8 configuration needs 196,608 bytes dynamic shared memory per CTA. It fits H200 and is confirmed by the supplied judge run. It does not fit the local sm_120 card’s 101,376-byte opt-in limit, so local execution uses the provided `cand_r9_f2_twin.py`, whose only source difference is S=4 (98,304 bytes) in the two variant entries.

## Frozen, autotune, and forbidden-operation checks

The ck block’s function-local build imports mirror the existing fx extension and add no new external dependency or forbidden import. The new extension build follows the existing prepare-time `load_inline` mechanism; no timed-call process, network, harness, reference import, or timing patch appears. Build hashes cover source and architecture only.

Quack GEMM1 passes `tuned=False` and an explicit config (`:1012-1016`); GEMM2 invokes `gemm_tuned.fn` directly (`:1018`). The installed quack 0.6.5 object is an `Autotuner`, and `.fn` is the underlying `gemm_tuned` function, so this bypasses `Autotuner.__call__`. The replay driver additionally traps `Autotuner.__call__`, `tuned_mod_gemm`, and `pool_scope`; any invocation is a gate failure.

## Runtime replay and sanitizer results

All **16 adversarial MoE graph checks passed**: zero routes, all routes on one expert, exactly threshold−1/threshold/threshold+1, mixed hot/cold routing, every token-tile class, and 32-expert spread, at both thresholds 256 and 128. Counts matched exactly and outputs were finite; worst relative L2 was `5.5204e-03` against the torch reference, below the `2e-2` review bound.

All **24 full-layer graph replays passed** `reference.check_implementation`: T=1, 8, 300, 513, 753, 1000, 1506, 1507, 3012, 4096, 5000, and 8192, two fresh inputs each. These include the 1506→1507 bucket switch, ck at 3012 and in the 16K bucket, second-stream overlap, page-64 cache, non-unit KV scale, outliers, and >4096 ck operation. Every graph was captured once, with fresh inputs, a 512 MiB cold-L2 read, NaN/sentinel-poisoned scratch, and a reference check on every replay. The final T=8192 run passed both replays in a fresh process. Traps recorded zero autotuner, precompile/pool, or host-scalar calls. Local prepare retained both ck entries and passed frozen validation at all three buckets.

**Memcheck passed with 0 errors** on the S=4 ck K1/K2 at threshold 256, with counts `255,256,128,100,96,64,32,16`. **Racecheck passed with 0 hazards (0 errors, 0 warnings)** at threshold 128, with counts `127,128,100,96,64,32,16,9`. Together these cover both thresholds, one- and two-pass experts, and every token-tile class.

## Coverage limitations

- Local ck execution and sanitizers use the S=4 twin because literal S=8 exceeds sm_120 shared memory. The exact S=8 source was compiled and audited for sm_90, and the supplied H200 check executed it, but S=8 itself cannot be sanitized on the local card.
- Local quack calls use one explicit SM120 `(128,128,c1)` pingpong dynamic config. The literal H200 cluster-2 tiles and scheduler are covered only by the supplied H200 check, not by a local performance or execution claim.
- Local full-layer attention uses the candidate’s graph-capturable full-attention torch path, not FA3. Attention is outside the diff; the supplied judge run covers the real FA3 path.
- sm_120 cannot fit the fx C=4096 routing allocation. The local harness bypasses that guard only when ck is live and the picked fx config would be unused; it never substitutes the ck computation.
- The local 16 GiB GPU OOMed in the initial full-layer 16K validation, before any requested replay. The successful runs cap only local full-layer preparation/validation at T=8192 (`VALIDATE_T=8192` and large `ATTN_CASES` reduced); the MoE-only 16K validation and all requested replay shapes remain intact. A separate harness-only uint8 cold-flush conversion was replaced with the standard FP32 512 MiB flush before the successful large-T rerun. Full 16K full-layer execution is covered by the supplied H200 check, not by this local run.
