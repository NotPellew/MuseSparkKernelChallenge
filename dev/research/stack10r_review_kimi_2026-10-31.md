# Independent review: stack10 → stack10r → stack10rn → stack10rnx

Reviewed 2026-10-31. Source review plus CPU-only arithmetic and extracted-dispatch probes; no GPU, H200, okc, git, candidate-module import, CUDA compilation, or candidate execution. No source file was edited; only this report was written.

## Scope and verification

Reviewed the direct diffs and generator for:

- `problems/decode_layer/stack/stack10/cand_stack10.py`: `1c7a451ee56156b7d8ca58f37b3cdf97`.
- `problems/decode_layer/stack/stack10r/make_stack10r.py`: `cda6a945e5af52c1780780865724944e`.
- `problems/decode_layer/stack/stack10r/cand_stack10r.py`: `0c858331315a0eacd45d13782116753e`.
- `problems/decode_layer/stack/stack10r/cand_stack10rn.py`: `bb17b9e882a190cf3c7e666b501c6841`.
- `problems/decode_layer/stack/stack10r/cand_stack10rnx.py`: `d52a58ab264ab2efdad98893d684b775`.

All hashes match the brief, and all three candidates pass Python AST parsing. I read the decode rules, pinned SGLang baseline/serving boundary and router code, the portability audit, and the affected runtime/prepare paths. Unless otherwise stated, line references below are to `problems/decode_layer/stack/stack10r/cand_stack10rnx.py`. This was a diff-focused review, not an instruction-by-instruction re-review of all unchanged CUDA.

## Findings

### BLOCKER B1 — R1 persistently stores a BF16 checkpoint norm as FP32

**New in r; present in r, rn, and rnx.** `cand_stack10rnx.py:14658` creates `st["r_gpre"] = (1.0 + weights["pre_ffn_norm"].float()).contiguous()`, and `:15414` loads that tensor for the live router calculation. The checkpoint norm is BF16 (`problems/decode_layer/baseline.py:70`). `problems/decode_layer/TASK.md:102` requires BF16 weights to stay BF16, or smaller only losslessly; the router hi/lo exception applies to the FP32 router matrix, not this norm.

Concrete rule failure: preparing any valid BF16 `pre_ffn_norm`, for example a coordinate equal to `2^-8`, retains an FP32 effective coefficient `1.00390625` in the layer state. This is persistent widened weight storage, not FP32 arithmetic inside a kernel. Retaining the original BF16 tensor as `st["g_preffn"]` as well does not make the additional live FP32 representation a lossless BF16 repack. It also contradicts the file's own storage policy at `:14646-14648`, which says these coefficients are formed at use.

Fix direction: pass the existing BF16 `st["g_preffn"]` to R1 and form `1.0 + tl.load(...).to(tl.float32)` inside `_r_logits_k`. This finding is a literal storage-rule violation; no judge rejection or numerical error from the upcast alone is claimed.

### BLOCKER B2 — Active dense paths skip SGLang's BF16 pooler activation boundary

**Inherited from stack10; present in all three candidates; missed by the audit.** `dense()` returns FP32 output at `:13644` and `:13647` (and FP32 split-K partials at `:13655-13658`). For the concatenated pooler/router result, `_route` reduces the pooler portion in FP32 at `:14091-14094`, then computes its sum of squares and normalized expert input at `:14111-14115` without first rounding the completed pooler activation to BF16. Stock produces a BF16 pooler output through `_gemm` (`problems/decode_layer/baseline.py:144-145`, `:322`) before the pre-expert norm at `:337`. This violates the BF16-activation rule at `problems/decode_layer/TASK.md:103`.

Concrete active state: at `T=128`, the frozen table selects the ordinary `dense(h, state["pr"], ...)` path at `:15544`, with `gluev2=False`. The pooler remains FP32 through the norm. The optional pinned plan is also explicitly FP32-output at `:13638-13642` and `:16793-16794`, so enabling it does not restore the BF16 boundary.

Concrete numerical witness, using exactly representable BF16 inputs and weights: let `h` begin `[1, 1/256, 1/8]` with all other coordinates zero; let pooler rows 0 and 1 begin `[1,1,0]` and `[0,0,1]`, respectively, with other weights zero; and let the pre-expert norm weights be zero. The raw pooler row begins `[1.00390625,0.125]`. SGLang rounds that to `[1.0,0.125]` before normalization. A CPU FP32/RN-even BF16 probe produced normalized BF16 outputs `[62.25,7.75]` for the candidate ordering versus `[62.25,7.78125]` with the stock BF16 boundary. This is a boundary-semantics witness, not a GPU benchmark or a claim about the final judge tolerance; the missing required BF16 activation is itself the rule break.

Fix direction: keep FP32 accumulation, but round the completed pooler result through BF16 before its nonlinear/norm consumer. Treat the router columns separately so their FP32 logits remain FP32. Audit the other FP32 `dense()` consumers for the same stock BF16 GEMM-boundary requirement rather than fixing only `T=128`.

### BLOCKER B3 — The retained per-layer MoE layouts cannot fit real serving

**Inherited from stack10; present in all three candidates; missed by the audit.** `_ma_prepare` retains separate packed, fat-order, and unit-order code/scale copies at `:13393-13399`, then appends WGS copies at `:13401-13404` because the main WGS build is enabled at `:9209`. These are materialized `torch.cat` allocations, not aliases; see `_fat_order` at `:9416`, `_unit_order` at `:9424`, and `_wgs_copy` at `:9461`.

Concrete serving failure: one full codes-plus-scales representation is

- codes: `32 * (8192 + 4096) * 2048 = 805,306,368` bytes;
- scales: `32 * (8192 + 4096) * 256 = 100,663,296` bytes;
- total: `905,969,664` bytes = `0.84375` GiB per layer.

The four retained layouts in `st["ma_w"]` therefore consume **3.375 GiB per layer**, or **202.5 GiB for the real model's 60 NVFP4 layers on each TP8/EP8 rank**. That exceeds H200 capacity before the additional `w13q/w13s` and `w2q/w2s` state at `:14659-14663`, dense weights, KV cache, scratch, or any fallback weights. Preparing and retaining these states for serving therefore OOMs before the model is resident. These byte counts are derived from the source layouts, not measured allocations.

N3's per-suffix extension cache does not address this. A serving port must select a memory-feasible representation/dispatch and eliminate unused full copies; the existing single-WGS-layout approach documented at `serving/PORT_PLAN_moe.md:24-30` is consistent with that requirement.

### SHOULD-FIX S1 — R1 moves normalization after the dot and can overflow on finite inputs

**New in r; present in r, rn, and rnx.** `_r_logits_k` accumulates `(s1 * gamma) * W` at `:15417-15418`; only after that dot does `_r_route_k` multiply by `rstd` at `:15436-15437`. Stock first constructs the normalized FP32 router input at `problems/decode_layer/baseline.py:317-318`, then calls FP32 `F.linear` at `:328`. R1 has FP32 operands and accumulation, but it is not the same finite-FP32 computation.

Concrete finite-input failure at `T=1`: set every `s1[k]=2^40`, every effective `gamma[k]=1`, and alternate each router row's weights between `+2^88` and `-2^88`. The sum of squares is `2^93`, finite, and stock's normalized activation is exactly 1 in the CPU probe; all stock dot intermediates remain finite. R1's first unnormalized products have magnitude `2^128` and overflow to signed infinity. Each lane keeps one sign, and the later cross-lane reduction combines `+inf` and `-inf` into NaN. The all-NaN biased scores can make the equality-based selector at `:15443-15448` choose the sentinel `NE=256`, returning an invalid expert id instead of `[0,255]`. The CPU probe confirmed finite stock intermediates and `inf/-inf` R1 products; Triton was not executed.

This is SHOULD-FIX because it needs extreme values not established for the real checkpoint or judge distributions. It nevertheless disproves an unrestricted claim that R1 exactly reproduces SGLang's FP32 path. Construct the normalized FP32 activation before the matrix multiply instead of factoring `rstd` through the reduction. Ordinary FP32 reduction-order roundoff is not part of this finding.

## R1 / N2 / N3 checks

### R1 routing coverage and precision classes

- The original FP32 router is retained at `:14657`. At `T<=8`, the final ids/weights/local ids are replaced at `:15587-15589`, after the old route and before the prepare-only override. No live BF16 router-weight result survives that replacement.
- The pinned H200 JIT boundary writes the FP32 normalized value separately from its BF16 ordinary output (`serving/sglang/python/sglang/kernels/jit/csrc/muse_spark_v12/norm_residual.cuh:249-267`), so using an FP32 router activation is consistent with the actual baseline path. The FP32 router weight and FP32 accumulation are explicit at `:15413-15420`.
- At `T>8`, R1 is skipped and the existing BF16 activation plus BF16 hi/lo weight pair with FP32 accumulation remains, matching `problems/decode_layer/baseline.py:325-326` in precision class.
- For `K=8192`, `NE=256`, and `T=1..8`, the 32 expert blocks and eight 1024-coordinate splits cover every input exactly once. Maximum K and expert indices are 8191 and 255. PART/SSP valid-token slots have complete writers and no overlapping writer was found; `_r_route_k` reads only those slots. The two launches are same-stream ordered. No new OOB, race, or missing inter-kernel fence was established for the specified shapes.
- The small-T BF16 route still executes and is discarded. That is wasted work, not a final precision fallback. B1 and S1 qualify the stronger exact-SGLang claim.

### N2 is off in rn/rnx, but not in r

`cand_stack10rnx.py:15191` sets `NP_O1=False`. `_np_o1_static` short-circuits at `:15197`, `_np_o1_use` consequently returns false at `:15210`, and `_np_o1_check` resets `o1_ok=False` before returning at `:15252-15254`. Thus the o-projection O1 setter and x2 path at `:15486-15491`, and the fused O1 setters at `:15528-15532`, are unreachable. Compiled O1 remnants are not armed. The similar gluev2 pre-collective sums are inactive in the reviewed frozen configuration because `NP_GLUEV2` is all false at `:337` and `FORCE_GLUEV2=None` at `:349`.

By contrast, `cand_stack10r.py:15187` still has `NP_O1=True`. Concrete TP8 failure: if two ranks contribute opposite o-projection partial vectors `a` and `-a`, each local sum of squares is positive although the post-all-reduce vector is zero. O1's local norm sums cannot produce the required post-collective boundary. R1 does not fix that path; rn/rnx correctly disable it.

### N3 is consistent for serialized multi-layer preparation

- `st["ma_sfx"]` is captured from the layer's own scale check at `:14686-14688`.
- `_moe_get` normalizes and keys on `(kind, tuple(sfx))` at `:9306-9308`, and `_moe_build` receives that suffix at `:9318`. `_main_defines(sfx)` chooses the generic non-WGS fallback at `:9469-9472`.
- Every runtime/check consumer passes the layer suffix: `:14956`, `:15007`, `:15018`, `:15343`, `:15558`, and `:15600`. Bad-build fallback and RR eligibility use the same per-layer kind selection.
- A CPU-only extraction of the actual selectors/cache, with only the extension builder stubbed, tested both `[PRMT,generic]` and `[generic,PRMT]` preparation orders. Across `T=1,4,5,8,9,16,17,32,64,128,256,385`, all 48 layer/token lookups used the requested layer's suffix; each order formed eight distinct build/suffix cache entries. This validates host dispatch, not device scale decoding.

The zero-argument prebuild wrappers at `:9329-9344` still intentionally use the ambient suffix of the layer currently being prepared, set before their threads start at `:14686-14689`. Serialized preparation is covered; concurrent/reentrant `prepare()` is not certified by this review.

For comparison, r/rn retain N3: `cand_stack10rn.py:9286` builds from ambient `_MA_SFX` and `:9295-9309` returns process singletons. Prepare layer A with all scale bytes in `0x08..0x7e`, then layer B with a zero-scale byte `0x00`; B's check at `cand_stack10rn.py:14679` selects generic decoding, but its cached tiny build remains A's PRMT build and decodes that zero-scale block incorrectly. rnx fixes this specific defect.

## Graphs, freshness, rules, and qualification limits

No new host tensor synchronization, input-value-dependent host branch/allocation, cross-call output cache, network/harness access, or explicit runtime worker process was found in the deltas. R1's allocations depend on shapes. N3's dictionary lookup depends on prepared weight metadata, not live input values. R1 recomputes ids/weights/local ids on every call. No new KV precision change or attention-key skipping is introduced. The new Python paths are CUDA-graph-compatible by source inspection.

Actual graph capture/replay, compiled-kernel behavior, full judge correctness, and the complete `prepare() <= 300 s` limit were not measured. The CPU dispatch/arithmetic probes do not close those runtime qualification gaps. No additional finding is asserted without a concrete failure.

No NIT findings. The N2 disable and N3 per-layer suffix changes are sound within the serialized-preparation scope, but rnx must not replace the board file while B1-B3 remain.

VERDICT: NEEDS FIX