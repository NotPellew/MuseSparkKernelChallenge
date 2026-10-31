# Independent review: stack10 -> stack10r -> stack10rn -> stack10rnx

Reviewed 2026-10-31, 09:14 UTC. Source review and CPU-only probes; no GPU, H200, okc, git, candidate-module import, CUDA compilation, or GPU candidate execution. Only this report was written. The CPU probes executed extracted Python dispatch functions with the extension builder stubbed out, as detailed below.

## Scope and provenance

The generator and all four candidate hashes match the brief:

- `problems/decode_layer/stack/stack10/cand_stack10.py`: `1c7a451ee56156b7d8ca58f37b3cdf97`.
- `problems/decode_layer/stack/stack10r/make_stack10r.py`: `cda6a945e5af52c1780780865724944e`.
- `problems/decode_layer/stack/stack10r/cand_stack10r.py`: `0c858331315a0eacd45d13782116753e`.
- `problems/decode_layer/stack/stack10r/cand_stack10rn.py`: `bb17b9e882a190cf3c7e666b501c6841`.
- `problems/decode_layer/stack/stack10r/cand_stack10rnx.py`: `d52a58ab264ab2efdad98893d684b775`.

I reconstructed all three patch stages in memory from the generator's literal patch assignments, asserted each anchor occurred once, and compared the resulting complete strings with the files. All matched byte-for-byte. I read the decode TASK rules, baseline router/boundaries, portability audit, affected MoE builders/dispatch, and the active consumers. References below use the rnx file unless another filename is specified. Findings distinguish new R1 behavior from inherited serving problems. This is not a complete re-review of every unchanged CUDA instruction in the 16,868-line submission.

## Findings

### BLOCKER B1 — R1 stores a BF16 checkpoint norm as a new FP32 effective-weight tensor

**New in r; present in r, rn, rnx.** `problems/decode_layer/stack/stack10r/cand_stack10rnx.py:14658` stores `(1.0 + weights["pre_ffn_norm"].float()).contiguous()` in `st["r_gpre"]`; `:15414` reads that FP32 tensor for router computation. The original checkpoint parameter is explicitly BF16 (`problems/decode_layer/baseline.py:70`).

Concrete rule failure: prepare any valid BF16 pre-FFN norm, for example a coordinate with `w = 2^-8`. The new persistent tensor stores the effective coefficient `1.00390625` in FP32, rather than keeping that checkpoint norm BF16 and forming its effective coefficient inside the kernel. This is a new stored precision/representation transformation beyond lossless BF16 repacking. The literal rule is “BF16 weights stay BF16, or smaller, losslessly” (`problems/decode_layer/TASK.md:102`); the explicit hi/lo exception applies to the FP32 router matrix, not this norm. Keeping the original BF16 tensor as well does not remove the additional FP32 representation. The candidate's own existing storage policy at `:14646-14648` says these effective coefficients are formed at use.

Fix direction: pass `st["g_preffn"]`, which already retains the BF16 checkpoint norm, into R1; compute `1.0 + tl.load(...).to(tl.float32)` inside its kernel. The requested FP32 router activation and accumulation can still be preserved. This finding concerns the literal challenge storage rule; I do not claim that upcasting the norm alone introduces numerical error or that a judge rejection has been measured.

### BLOCKER B2 — Active dense/glue paths omit SGLang's BF16 activation boundaries

**Inherited from stack10; present in all three candidates; missed by the audit.** At `problems/decode_layer/stack/stack10r/cand_stack10rnx.py:13644` and `:13647`, `dense()` emits FP32 GEMM results. For the pooler/router concatenation, `_route` accumulates the pooler portion into FP32 at `:14094`, then computes its variance at `:14111` and norm at `:14115` without first rounding the pooler output to BF16. Stock computes the BF16 pooler output with `_gemm` (`problems/decode_layer/baseline.py:144-145`, `:322`) before `pre_expert_norm` consumes it (`:337`). This violates `problems/decode_layer/TASK.md:103` even though the eventual expert input is cast to BF16.

Concrete active state: `T=128`, frozen picks, `gluev2=False`. The pooler/router pick falls through to the concatenated `dense(h, state["pr"], ...)` at `:15544`. Whether the optional pinned FP32 cuBLASLt plan is available or the ordinary FP32 torch fallback runs, the pooler portion remains FP32. The pinned plan likewise requests a FP32 output at `:13640` and `:16793-16794`.

Concrete numerical witness, using only exactly representable BF16 inputs/weights: let a row of `h` begin `[1, 1/256, 1/8]`, all other coordinates zero. Let pooler rows 0 and 1 begin `[1,1,0]` and `[0,0,1]`, with other weights zero, and let the pre-expert norm weights be zero. The raw pooler output begins `[1.00390625, 0.125]`. SGLang rounds that to `[1,0.125]` before normalization. A CPU RN-even BF16 arithmetic probe gives normalized BF16 outputs `[62.25,7.75]` for this candidate's ordering versus `[62.25,7.78125]` with the stock BF16 boundary. This is a CPU model of the boundary difference, not a GPU measurement or a claim about the final judge error bound. The missing BF16 activation itself establishes the rule violation.

The same inherited category occurs when FP32 `dense()` outputs feed the attention/residual boundaries: `_boundary1` at `:14066-14070`, `_boundary2` at `:14338-14340`, and the FA3 fallback's `_qk_prep` at `:13716-13724` consume unreduced-precision-boundary values without the stock BF16 GEMM-result rounding. For example, the default `T=64` o/unpooler routes use FP32 outputs; `T=2/4` unpooler picks are also explicitly the FP32 split-K path (`:327-328`). These are not dormant O1 branches.

Fix direction: retain FP32 partial sums for accumulation, but perform the stock BF16 round-trip at each completed GEMM activation boundary before nonlinear/norm consumption. Treat the pooler and router portions separately: the router logits remain FP32. Revisit the pinned FP32 pooler/router plan's claimed benefit after applying that boundary.

### BLOCKER B3 — Retaining the current per-layer MoE representations cannot fit the serving model

**Inherited from stack10; present in all three candidates; missed by the audit.** `problems/decode_layer/stack/stack10r/cand_stack10rnx.py:13393-13399` retains packed, fat-order, and unit-order copies of both expert matrices and their scales. With the enabled main WGS build (`:9209`), `_wgs_on()` is true, so `:13401-13404` retain a fourth full codes-plus-scales copy. These `torch.cat` results are separate allocations, not aliases; see `_fat_order` at `:9416`, `_unit_order` at `:9424`, and `_wgs_copy` at `:9461`.

Concrete failure: prepare and retain the layer states for a real 60-MoE-layer model on one TP8/EP8 H200 rank. Per layer, the codes alone are `32 * (8192 + 4096) * 2048 = 805,306,368` bytes, and scales are `32 * (8192 + 4096) * 256 = 100,663,296` bytes. The four retained layouts total **3,623,878,656 bytes = 3.375 GiB per layer**, or **202.5 GiB for 60 layers**. This exceeds even a generous 141 GiB H200 capacity before dense weights, KV, scratch, the additional `w13q/w2q` copies (`:14659`, `:14662`), or Marlin fallback weights. The port therefore encounters allocation OOM before all layers are resident. These byte counts are derived from source layouts, not measured allocations.

This is a serving-memory blocker, not a one-layer judge failure or a challenge ban on lossless copies. Merely keying extensions per suffix does not address it. A serving implementation must eliminate unused layouts and choose a representation/dispatch that fits every serving bucket. The current small-T/unit-order and main/WGS choices cannot both be retained for every layer on the assumption that startup repacking costs alone are the issue. The separate serving port plan already documents this constraint and a single-WGS-layout alternative (`serving/PORT_PLAN_moe.md:24-30`); its existence does not make this candidate's retained state portable.

### SHOULD-FIX S1 — R1 postpones normalization until after the FP32 router dot, changing its finite-input range

**New in r; present in r, rn, rnx.** `problems/decode_layer/stack/stack10r/cand_stack10rnx.py:15417-15418` accumulates `sum((s1 * gamma) * W)` and only multiplies by `rstd` at `:15437`. Stock first constructs the normalized FP32 router activation at `problems/decode_layer/baseline.py:317-318`, then applies `F.linear` at `:328`. Thus R1 uses FP32 operands and FP32 accumulation, but it is not the same FP32 operation ordering or activation as stock. It is equivalent over real arithmetic, not over all finite FP32 inputs.

Concrete finite-input failure at `T=1`: let `s1[k]=2^40`, `gamma[k]=1`, and each router row alternate `W[k]=+2^88,-2^88`. All inputs and the sum of squares (`2^93`) are finite. Stock's normalized input is approximately 1; all dot-product intermediates remain finite, and the alternating dot is zero. In R1, each lane of `acc3` sees the same sign every 64-element loop iteration, so the first unnormalized product has magnitude `2^128`, overflows FP32, and its lane accumulator remains signed infinity even with FMA contraction. `tl.sum(acc3, 2)` then combines positive and negative infinity into NaN. The routing scores become NaN; the equality-based selection can emit sentinel expert id `NE=256` at `:15444` instead of a valid expert in `[0,255]`. This is a wrong routing result from finite input/state. CPU IEEE-FP32 arithmetic confirmed the overflow mechanism; Triton was not executed.

This is ranked SHOULD-FIX because it requires extreme weights/streams and no such magnitude was established for the real checkpoint or judge distributions. It does disprove an unrestricted claim of exactly SGLang's FP32 computation. Fix by constructing the normalized FP32 router activation before multiplying by the FP32 matrix, rather than moving its normalization factor through the reduction. Ordinary accumulation-order roundoff differences between two correct FP32 GEMMs should remain distinguished from this missing normalization-before-multiply step.

## R1 / N2 / N3 checks

### R1 coverage, indexing, and ordering

- `r_router32` retains the original FP32 router (`rnx:14657`), with no BF16 matrix substitute on the final `T<=8` route.
- The replacement occurs after all old routing paths and before `np_route_override` (`:15587-15594`); both agent-attention and FA3 fallback calls reach it. There is no dependency on the values of `local_start` on the host.
- For the specified `K=8192`, `NE=256`, `T=1..8`, `_r_logits_k` covers 32 disjoint expert blocks and eight disjoint 1024-coordinate splits. Its last K index is 8191 and last expert is 255. Valid-token PART/SSP slots are all written, SSP has one writer per split/token (`pe==0`), and `_r_route_k` reads only those slots. No new OOB or writer race was found for these shapes.
- PART, SSP, ids, weights, and local ids are per-call tensors. The two new launches use ordinary same-stream execution, rather than introducing a new PDL consumer with missing waits. No added inter-kernel fence defect was established by reading.
- For `T>8`, the R1 override is skipped; the BF16 `h` and BF16 hi/lo router operands remain, with FP32 accumulation. This matches stock's precision classes at `baseline.py:325-326`, though accumulation order is not bit-identical.
- Small-T BF16 routing still executes and is discarded. That is extra work, not an active final BF16 router fallback. B1 and S1 qualify the stronger claim that R1 exactly reproduces the stock FP32 path.

### N2 is disabled in rn and rnx

`rnx:15191` sets `NP_O1=False`. `_np_o1_static` short-circuits at `:15197`, `_np_o1_use` returns false via that predicate at `:15210`, and `_np_o1_check` resets `o1_ok=False` then returns at `:15252-15254`. Consequently the o-projection setter, x2 path, and fused o1f setter at `:15486-15491` / `:15528-15532` are unreachable. The compiled O1 code remains in the module but is not armed. `NP_GLUEV2` is all false (`:337`), with `FORCE_GLUEV2=None` (`:349`), so its similar pre-collective sums are also inactive under the reviewed configuration.

A CPU-only extraction of the actual dispatch/check functions confirmed false results for T=1..9 even with a pre-existing `o1_ok=True`; the check leaves only `o1_ok=False`. This did not import or execute the candidate module.

**r alone remains blocked by the known N2 problem.** `cand_stack10r.py:15187` still enables O1. Concrete TP8 failure: for a token whose two ranks contribute opposite o-projection partial vectors `a` and `-a`, local sums of squares are positive while the post-all-reduce vector is zero. O1's locally computed norm factors cannot describe the required boundary after that collective. R1 does not fix this prologue/epilogue math. The rn/rnx disable is effective; inserting serving collectives at the separate surviving boundaries remains necessary and is expected for this one-rank harness.

### N3 fixes the suffix singleton defect for serialized layer preparation

In rnx, runtime and check lookups pass the state suffix at `:14956`, `:15007`, `:15018`, `:15343`, `:15558`, and `:15600`. `_moe_get` keys by `(kind, tuple(sfx))` at `:9306-9308` and passes that suffix into `_moe_build` at `:9318`. `_main_defines(sfx)` selects the non-WGS fallback for generic decode (`:9469-9472`). Both bad-build fallback and RR eligibility use the same per-layer kind predicate. No remaining run-path lookup of these MoE extensions uses ambient `_MA_SFX`.

A CPU-only extraction of the actual selectors/cache functions, with the extension builder replaced by a `(defines,suffix)` recorder, checked both layer preparation orders `[PRMT,generic]` and `[generic,PRMT]`. After changing the ambient suffix to the last layer's value, all 24 layer/token lookups per order returned the requested layer's suffix across T=1,4,5,8,9,16,17,32,64,128,256,385. Each order populated eight distinct build/suffix entries. This verifies host dispatch, not compilation or device scale decoding.

The zero-argument prebuild wrappers at `:9329-9344` still use the current prepare's ambient suffix; serialized prepare sets it at `:14687-14688` before starting those builders. The sweep then explicitly requests the layer suffix. This review does not certify concurrent/reentrant `prepare()` or unordered streams sharing scratch/one-shot extension settings.

**r and rn retain known N3.** For example, `cand_stack10rn.py:9286` builds from the ambient suffix, while `:9295-9299` returns a process singleton. Prepare layer A with all scale bytes in `0x08..0x7E`, then layer B containing a zero-scale byte `0x00`, then run B's tiny MoE. The singleton is still A's PRMT build although B's check at `:14679` selected generic decode. The PRMT macro (`rnx:6137`, unchanged in rn) maps zero to `0x5C005C00`, not zero, so nonzero codes in that block contribute spuriously. rnx corrects this specific bug; it does not correct B1-B3.

## CUDA graphs, fresh inputs, and remaining qualification boundary

No new host tensor synchronization, input-value-dependent host branch/allocation, cross-call output cache, network access, harness inspection, or explicitly started worker process was found in the deltas. R1 allocations depend on shapes; they are not sized from input values. Extension cache lookup depends on prepared weight metadata, not live activations. The unchanged build-time compiler subprocesses implied by PyTorch extension JIT are distinguished from starting runtime/prewarm worker processes. No new KV storage or attention-key skipping is introduced by these changes.

The O1 diagnostic route retention/override is prepare-only and is cleaned in its `finally` block (`rnx:15323-15326`); rn/rnx do not enter that check body. Ordinary R1 outputs are recalculated each call. Scratch reuse alone is not output caching.

CUDA graph capture/replay, actual compiled-kernel behavior, ordinary-distribution routing agreement, and the <=300 s complete prepare limit were not measured. The deadline admission checks do not by themselves prove that limit: for example, an admitted v18 prepare waits for its futures (`:16840-16843`) without a remaining-budget timeout. Without a measured overrun this is a qualification gap, not an additional finding. The audit's prior local GPU flip/timing results were not independently reproduced and are not used as proof that this exact complete candidate is runtime-qualified.

No NIT findings. The narrow O1-off and per-layer suffix changes are supported by source and CPU dispatch probes. The candidate should not replace the board file under the stated serving/rules condition while B1-B3 remain.

VERDICT: NEEDS FIX
