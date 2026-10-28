# Independent pre-submit correctness review — MoE `cand_vj_hard3.py`

**Verdict: BLOCKER.** The empty-chunk and FP32-weight-storage fixes are complete, but the global generic→async publication fix is **not** complete: the split-unit finisher publishes newly written `xB` data without a global proxy fence. Independently, hard3 removes hard2's WGS weight-slot consumer fence and warp synchronization before the empty arrival that permits a TMA refill. Both are live WGS paths. The passing judge check and soak do not establish the missing ordering edges.

Reviewed on 2026-10-28 for Team NotPellew, H200 / sm_90a, CUDA-graph replay. Candidate: `problems/moe_w4a16/rebase/cand_vj_hard3.py`, MD5 **f85f44d2770cd576e65f599e93fe8400**, SHA256 **c244e1fb7ea186b1c0e737b25033aacebce4e18e158c42d384024fea24b00eaa**. Predecessor: `cand_vj_hard2.py`, MD5 **4fdf3674fbad4ac4ddcbd160d08cc110**. Hashes were checked before inspection and again before this report. Line numbers below refer to the complete hard3 Python file, including embedded CUDA.

Scope: read the review guides, task/rules, reference/NVFP4 helper, Astra's three findings, both decode np1b reviews, and the prior hard2 checklist; inspected the complete hard2→hard3 and base→hard3 diffs; traced every bulk-TMA source, xA/xB writer and release, WGS stage release, zero-job control flow, persistent state, and output path. No `okc` command, candidate edit, kernel launch, or runtime correctness test was performed. A fresh compile-only check used `dev/gpurun`. The only repository file written is this report.

## Blockers

### 1. The split-unit finisher still publishes `xB` without `fence.proxy.async.global`

There are two phase-A `doneAs` publication sites, but hard3 fences only one.

- The sole xB epilogue is `wgs_epi_tile<PB>`'s `!PB` branch. It writes BF16 values to global `p.xB` with generic stores at `cand_vj_hard3.py:2890-2903`.
- **Direct whole-unit path:** the epilogue runs at `:3104-3107`; the deferred `pd.kind == 1` flush fences every warpgroup thread at `:2932`, synchronizes at `:2933`, and only then releases `doneAs` at `:2937`. This path is covered.
- **Split-unit path:** a partial unit gets a fixup slot and pending kind 2/3 at `:3093-3102`. The selected finisher reads/reduces the partials and calls the same `wgs_epi_tile<PB>` at `:2967-2982`, thereby writing xB when `PB == false`. It then executes only the warpgroup barrier at `:2986` before the second `doneAs` release at `:2987`. There is **no `FENCE_PROXY_GLOBAL()` after these finisher stores and before this release**.
- The fence at `:2932` is conditioned on `pd.kind == 1`; it does not execute for the split finisher's kind 2/3 path. The generic `fence.acq_rel.gpu` at `:2966` is both before the finisher's xB stores and not a proxy fence, so it cannot close the gap.

The consumer acquires `doneAs` at `:2810`, then fences and issues the xB `cp.async.bulk` at `:2811-2816`. That reader-side edge is necessary but cannot retroactively establish the absent writer-side generic→async ordering. Split units arise from the ordinary stream-K partitioning at `:3115-3123`; this is not disabled diagnostic code.

The decode np1b fix contains exactly the missing fourth invocation: `problems/decode_layer/rebase/cand_vj_np1b.py:8107` fences the split finisher after its epilogue and before the barrier/release at `:8108-8109`. Thus the claim that hard3 carries the same reviewed K6 fix is false on these bytes.

**Required repair:** add `if (!PB) FENCE_PROXY_GLOBAL();` after the finisher's xB-writing epilogue and before `cand_vj_hard3.py:2986`, matching decode np1b. Retain the direct-path and issuer fences. This is a source-level ordering proof, not a claim that the stored judge run visibly corrupted output.

### 2. hard3 reopens the WGS generic-LDS → empty-arrive → TMA-refill WAR handoff

The hard2 checklist required every lane that generically read a shared TMA stage to fence before execution synchronization allowed that stage's refill. hard3 removes that protection at the live WGS weight-ring release.

- Every consumer lane performs generic code/scale loads from the current weight slot at `cand_vj_hard3.py:3028-3036`.
- On the last load group, only lane 0 arrives on `BW_E + ws` at `:3037-3038`. There is no all-lane `FENCE_PROXY()` and no `__syncwarp()` between the final generic loads and this empty arrival.
- The weight producer waits on that empty barrier at `:2759`, then issues the next shared-memory TMA refill at `:2760-2764`. No other shared-proxy fence covers this release/refill sequence; the remaining four `FENCE_PROXY()` calls at `:1247`, `:1549`, `:2147`, and `:2352` are different paths.

hard2 had the required sequence—every-lane `fence.proxy.async.shared::cta`, `__syncwarp`, then lane-0 arrival—at old lines 3034-3036. hard3's diff deletes it. This is exactly the generic-read/async-write WAR case described by the [PTX proxy-fence rules](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-membar-fence); a barrier arrival alone is not a cross-proxy fence. Removing the warp sync also drops the execution-order guarantee for the other lanes in that warp.

**Required repair:** restore the hard2 all-lane shared proxy fence and warp synchronization immediately before the lane-0 `BW_E` arrival. The removed non-WSB `S.wse` fence at `:2360-2361` is dormant under all four shipped configurations (`OKC_WSB=1` on WS builds, WGS on main), so I do not count that dormant deletion as a separate blocker.

## CHECK 1 — the hard2 → hard3 diff is not literally only the three fixes

The complete unified diff contains the advertised global-fence and zero-job hunks and removal of the FP32 fallback, but also:

- removal of cooperative launch and `okc_occ` / `_require_occupancy` (new plain launches at `cand_vj_hard3.py:3760-3776`);
- removal of the nearby guards/replay diagnostics and all fallback helpers;
- removal of the two shared-memory empty-arrive fence sequences discussed above;
- header/provenance edits and the `v216h3` extension rename at `:4187`;
- removal of comments associated with the deleted hardening.

These extra reversions match the new hard3 guide's intended “required safety only” stack, but they mean the answer to “exactly the three fixes?” is **no**. More importantly, one advertised fix is incomplete and one extra reversion is itself unsafe, as detailed above.

For an independent arithmetic/dispatch check, I also compared `cand_vj_base.py` to hard3. Their 53 top-level AST entries have identical names/order; only `CUDA_SRC` and `_ext` differ. All 397 Python numeric literals compare equal. The complete base→hard3 source diff consists only of the header, K1, four direct shared-refill fences, the three global-fence invocations, the three zero-job guards, and the extension rename. No dequantization, MMA, SwiGLU, epilogue, normalization, combine, routing distribution, or output expression changed.

## CHECK 2 — status of each advertised fix

| Fix | Result | Evidence |
|---|---|---|
| Global xA/xB generic→async publication | **FAIL / incomplete** | xA gather and direct xB releases are fenced, as is the TMA issuer, but the split finisher releases at `:2987` without a writer fence; blocker 1. |
| Zero-job WGS ranges | **PASS** | `:3157`, `:3172-3177`, and `:3197` eliminate undefined reads/division while leaving outer joins and the grid barrier intact; details below. |
| No persistent dequantized FP32 weights | **PASS** | `fb_w13`, `fb_w2`, `fb_norm`, `_fallback_dense`, and `fallback_ms` are wholly absent. Stored weights remain packed/original precision at `:4336-4370`; no alternate FP32 weight state exists. |

### Zero-job correctness and progress

The `nj == 0` handling is correct on the traced path:

1. Routing initializes every route position, marking foreign routes `S.pos[i] = -1` at `:802-815`, and sets `njF = njS = 0` at `:759-785`.
2. The padded-row scan writes `S.jrow[0] = 0` at `:3455-3468`, followed by `CTA_SYNC`. Gather therefore gets `R = q0 = q1 = 0` at `:2823-2828`, skips all row loops, and still reaches the common fence/CTA barrier at `:2870-2871`; the publication loop is empty.
3. `wgs_ranges` writes all four stage bounds and both totals to zero and returns before `wgs_prefix` at `:3170-3177`. `wgs_stage_at` additionally returns before any prefix or `S.jC` access at `:3156-3162`; `wgs_cta_of` refuses zero-total division at `:3195-3199`.
4. Both producer warps still execute their initial `WS_JOIN`s at `:2745` and `:2785`, including the x-producer's barrier-7 rendezvous at `:2781`. Their stage loops at `:2755` and `:2798` have zero trips. The consumer still executes its common join at `:3479`; both phase loops break immediately and `wgs_flush` returns on `pd.kind == 0`.
5. Every CTA reaches the common grid barrier at `:3519-3527` and the counter resets at `:3529-3537`. The final pass still walks every token, initializes reduction state, reads no negative route, and writes an exact zero BF16 row at `:3543-3598`.

No other zero-job read of unset `S.jC`, `wcp`, or `wcpB` is reachable: job/stage loops are empty, and the debug-only range histogram is skipped by the early return. The extra `wgs_stage_at` / `wgs_cta_of` guards are defensive but consistent.

## CHECK 3 — remaining hard2 checklist on hard3

- **Global bulk-TMA inventory:** the only in-kernel generic-global-write → bulk-async-read sources are xA/xB. Other live bulk copies read prepare-time weights: skinny `ring_issue` at `:972-982`, fat `fat_issue` at `:1702-1710`, WGS weights at `:2761-2764`, and FAST1 at `:3376-3380`. Diagnostic BW copies are disabled. No third activation publication path was found; blocker 1 is the missing xB writer site.
- **Shared TMA releases:** the two skinny rings, fat ring, and WSB refill have all-lane fences before CTA synchronization and refill at `:1247-1251`, `:1549-1554`, `:2147-2153`, and `:2352-2356`. WGS x slots are consumed by WGMMA and released only after group retirement at `:3071-3075` and `:3090-3091`, so they correctly need no generic-LDS fence. The WGS weight-empty path fails this checklist (blocker 2).
- **Barrier form:** `WS_JOIN` is non-aligned `barrier.sync 2, NTL` at `:506`, used by WS/WGS producers and consumers at `:2424`, `:2497`, `:2745`, `:2785`, `:3452`, `:3479`, and `:3498`. `CTA_SYNC`, barrier 7's arrive/sync pair, and the 128-wide warpgroup barriers retain their intentional single-PC aligned forms.
- **Launch/progress regression:** hard3 returns to ordinary launches at `:3775-3776` while every CTA still spins for `gridDim.x` arrivals at `:3521-3525` and on cross-CTA phase counters. The grid remains the SM count (`:4366`) and launch bounds request one block per SM (`:3269`), but a plain launch supplies no formal cooperative co-residency guarantee and the occupancy refusal is gone. This restores a pre-existing upstream progress risk rather than changing arithmetic; it is documented here because the hard2 checklist item no longer holds. It is not needed for the BLOCKER verdict.
- **Scratch and outputs:** generation-selected sum-of-squares storage, next-generation counter clearing, WGS counter clearing, and fixup zeroing remain at `:3425-3442`, `:2941-2984`, and `:3519-3537`. `kernel_fn` allocates a fresh BF16 output and invokes the kernel for every 384-row chunk at `:4402-4425`; all rows are freshly written, including nonlocal/zero-job rows.
- **Bounds and nearby shapes:** the host extension is selected using the original M and then reused for 384-token chunks at `:4412-4424`, so the M=385 all-foreign tail really does reach the repaired WGS zero-job path. No exact-M output cache or data-derived host branch was introduced.
- **Numerical behavior:** BF16 MMA/WGMMA operands and FP32 accumulators, BF16 SwiGLU intermediates, FP32 normalization/reductions, and BF16 output are unchanged. PRMT scale decoding is still admitted only after the actual scale-byte exactness check at `:4143-4148` and `:4371-4376`; otherwise the existing non-WGS CUDA build is selected. Small-M FP32 atomic reduction order remains nondeterministic, not a new hard3 issue.

## CHECK 4 — rules, provenance, and Apache-2.0

- **Weight rule:** PASS. `state['w']` contains bit/byte-permuted NVFP4 codes/scales, original FP32 global scales, a BF16 decode LUT, and BF16 `post_norm_w` at `:4350-4370`. Additional WGS/fat/unit copies are also packed codes/scales. Scratch at `:4396-4399` is activation/work storage, not persistent dequantized weights. There is no FP32 fallback or dequantized weight cache anywhere in state.
- **Fresh-input / graph rules:** PASS on the reviewed path. No actual request output is prepared or cached; every call reads current x/ids/weights and returns fresh storage. `kernel_fn` has no host synchronization. `PDL=False`, `DIAG=False`, `DIAG_VARIANTS={}`, and `DIAG_BW=False` at `:4137` and `:4161-4163`. No reference import, harness-frame inspection, timing patch, network, or timed-call output replay was found. Prepare's synchronization/print at `:4379-4381` is outside the timed call.
- **Prepare budget:** the supplied exact-file judge artifact reports `prepare_s=168.727`, leaving 131.273 s under the 300 s cap. That is recorded evidence, not a fresh timing by this review.
- **Apache-2.0:** PASS. `:2-14` identifies upstream, pinned commit, copyright attribution, and modifications. I programmatically verified that candidate lines 17-217 reproduce all 201 lines of `h200/vjeux_cmp/vjeux/LICENSE` exactly. The local upstream `muse_moe_w4a16.py` SHA256 matches the attribution manifest (`fadb138d…21fbf1ddb8`), and no NOTICE file is present. Original source notices are retained.

## Compile-only validation

Command (through `dev/gpurun`, with device capability patched only to select the judge's sm_90a flags):

```text
TORCH_EXTENSIONS_DIR=/tmp/vjx/review_moe_hard3_kimi_20261028 \
TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=4 OKC_MEM=12G OKC_NOLOCK=1 \
dev/gpurun timeout 1800 .venv-judge/bin/python <inline compile-only driver>
```

Result: **COMPILE OK** for all four judge-path modules (WGS main with PRMTSC+DQ7, tiny, tiny2, and MID) using local CUDA 13.4 for `compute_90a/sm_90a`. Both WGS `moe_fused<BIG>` instances use **96 registers, 16 barriers, zero spill loads/stores**; tiny/tiny2/MID also compiled successfully. Only pre-existing unused-variable warnings appeared. No kernel was launched and no numerical/runtime claim is made. Local nvcc 13.4 differs from the judge's 13.0. I did not rerun the reported H200 gate, sanitizers, changing-input soak, or judge check.

## Bottom line

Do not sign off hard3 as fixing Astra's three findings. Add the split-finisher global proxy fence (the fourth writer/issuer invocation present in decode np1b), and restore hard2's WGS weight-empty shared proxy fence plus warp synchronization before considering another review. The zero-job repair and removal of all persistent FP32 fallback weights are correct, and licensing/rules inspection found no separate violation.
