# G3 review: cand_keell_px.py

**Verdict: BLOCKED for an okc check under the required conservative precision policy.**

Reviewed 2026-11-02, 11:22 UTC (clock read with `date -u`). Target md5, verified before review and again before writing: **59510448ba066db12761b3f1b956f357**. Builder file: `73499abe2ba0aa73ca60a7bf854e6001`; original: `50212b92f61b2bac53044c9ce22910ad`. The complete builder-to-target diff is the `ZH_EXACT = True` assignment/comment at `cand_keell_px.py:1038`.

The requested compile-only preflight **PASSed**. The BF16-boundary edits and the added weight-ring reader fence are sound in the enabled paths examined. The blocking issues are inherited attention precision reductions, including one not called out in A9. These are conservative review-gate judgments: TASK.md does not explicitly enumerate every internal attention dtype, so this is not a claim that the organizers have issued a ruling against this implementation. Passing numerical tolerances or an existing board submission does not resolve that ambiguity under the supplied policy.

## Compile evidence and limits

MEASURED locally, CPU compilation only, nvcc **13.0.88**, `-arch=sm_90a`:

| Preflight build | Result | Device compile/screen time | Kernels |
|---|---|---:|---:|
| `zh_pfmha_n72_exact_v1`, with `-DPFMHA_EXACT=1` | PASS | 8.925 s | 12 |
| `okc_prefill_moe_00e03472195652f7`, fast scales | PASS | 11.482 s | 46 |
| Entire requested preflight | PASS, exit 0 | 21.164 s | 58 |

Receipt: `/tmp/review_sol_keell_px_59510448.preflight.preflight.json`. It records the exact candidate path, extension name, flags, build results and kernel resource data. The instantiated FMHA options are `201328471` and `411043671`, the exact-build options at `:2328-2330`; CPU decoding of `Cfg` gives `MU=8`, `DU=0`, `MB=0`, `ABL=0` for both. Thus all exponentials use the hardware half2 exponential path; the PWL and its mean-bias compensation are disabled. **“Exact” here means no PWL; it does not mean FP32 or correctly rounded real exponentials.**

Ran the unchanged `dev/tools/preflight.py` main through `runpy`, redirecting only its JSON writer to `/tmp` and disabling Python bytecode writes to honor the one-output-file restriction. Used `dev/gpurun` with its default 8 GB cap and shared lock, `MAX_JOBS=1`, `--jobs 1`, `OKC_SKIP_STALE_LOCK_CLEANUP=1`. MEASURED MemAvailable immediately inside the launch: **19,192,788 kB**, above 10 GiB.

A second, targeted preflight retained only the already-extracted `prefill_main` TU and enabled `PREFLIGHT_DUMP_SASS` to resolve the fence screen's remaining load/arrive warnings. PASS, exit 0; MEASURED 11.167 s device screen, 12.101 s total. Receipt: `/tmp/review_sol_keell_px_fence.preflight.json`; SASS: `/tmp/review_sol_keell_px_fence_sass/82b18112207a5b2cd2d8c17bd9ab16401353961edba87b65cd85de39af767103.sass`. MemAvailable: **19,470,008 kB**. **Actual compiler ledger: two preflight invocations, three nvcc compilation invocations plus one nvcc version query, maximum concurrency one; zero GPU executions, zero full extension builds.**

This screen compiles device cubins. It does **not** build/link the separate pybind host TUs or the host-only cuBLASLt wrapper, run `prepare`, compile Triton, capture graphs, or prove numerical correctness. The slow-scale `MOE_FAST_SCALE=0` build was not compiled. No check, submit, box action, installation, git operation or child agent was used.

## Blockers

### B1 — A9(ii): FP16 split-KV partial O — BLOCKER

**Locations:** `cand_keell_px.py:2474`, `:1771`, `:2050-2055`, `:2134-2157`, `:2393`.

`_zh_attn` allocates `po` as FP16. The split epilogue rounds each normalized partial attention output to `__half2`, and `combine_ng` reads those rounded halves before the final weighted FP32 merge. Rounding a partial and later promoting it does not preserve the final FP32 merge. This is an additional precision boundary, not the required BF16 boundary on the completed attention output.

FA3 instead allocates split output accumulation as Float, and passes a `float*` partial-output pointer: [FA3 API, lines 1030-1041](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/flash_api.cpp#L1030), [FA3 launch, lines 127-136](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/flash_fwd_launch_template.h#L127). These upstream sources confirm the comparison; this review did not establish the installed judge library's exact commit.

**Concrete trigger:** the source-only execution of `_zh_pick` at 132 SMs selects split 2 for scored `(B,L,window)=(1,753,2048)`, `(1,753,0)` and `(4,753,0)`. This issue is on scored paths, not just a disabled fallback. A stdlib numerical witness with equally weighted partials `1.0004` and `-1` gives approximately `0.0002` before half rounding and `0` after it. This is an illustrative CPU witness, not a candidate GPU test.

**Minimal fix:** allocate `po` as FP32 and consistently change the FMHA signatures, epilogue stores, launcher casts, and both combine kernels to FP32 partials. Preserve the existing BF16 round-trip only after the final merge and value scaling, before RMS/gating. Changing just the allocation dtype is unsafe because the current pointer casts and vector loads still interpret FP16 bytes. A conservative alternative is to route attention through the existing FA3 path; forcing split 1 removes only B1, not B2/B3.

### B2 — A9(iv): denominator reduced from FP8 P — BLOCKER

**Locations:** `cand_keell_px.py:1493-1496`, `:1557` (`wgmma_pv72`), `:1577`, `:1587-1610`, `:1759`, `:1805-1806`, `:2002-2007`.

N72 appends columns of E4M3 ones to V and uses the same FP8 P fragment for PV and the softmax row sum. `l` is kept in FP32, and each tile's sum is folded outside the tensor-core accumulator, but its addends have already been rounded to E4M3. **An FP32 accumulator does not recover the discarded probability bits.** `ZH_EXACT=True` changes the exponential implementation, not this path.

FA3 computes its row sum from exponentiated accumulator scores before converting P for PV: [FA3 softmax, lines 115-123](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/softmax.h#L115), [FA3 mainloop, lines 1071-1075](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L1071). Allowing FP8 Q/K/V and FP8 P for the tensor-core multiply does not establish permission to quantize the normalization statistic too.

**Concrete trigger:** every enabled ZH shape uses this denominator, including unsplit shapes. A CPU arithmetic witness with pre-quantization P `[128,100]`, E4M3-rounded P `[128,96]`, and V `[0,1]` keeps the same numerator `96` but changes the denominator from `228` to `224`. The resulting BF16 values differ: `0.421875` versus `0.427734375`. This isolates the denominator change; it is not an end-to-end error prediction.

**Minimal fix:** accumulate/rescale an independent FP32 denominator from the pre-E4M3 exponential values, preserving masking and the delayed-PV/online-max ordering. Stop consuming N72's FP8-derived extra columns as `l`; retaining those unused MMA columns is harmless but does not fix the statistic. Use the FA3 path if a smaller conservative change is required.

### B3 — additional inherited FP16 QK/softmax path, still present in the “exact” build — BLOCKER

**Locations:** `cand_keell_px.py:1120`, `:1136`, `:1255-1256`, `:1350`, `:1845`.

Both QK WGMMA helpers explicitly request **`.f16.e4m3.e4m3` accumulation**. The resulting packed halves feed half2 scaling and `ex2.approx.f16x2`. This reduces the dot-product/softmax intermediate precision independently of PWL, partial O storage and the N72 denominator. The exact options do not change those instruction types. FA3's launcher supplies `float` as `ElementAccum` and its mainloop uses that type for QK: [launch, lines 48-51](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/flash_fwd_launch_template.h#L48), [mainloop, lines 79-85](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L79).

**Concrete trigger:** all enabled ZH attention calls. The explicit permission to round queries to E4M3 addresses Q storage, not a blanket reduction of subsequent accumulators. Under the same conservative policy used for B1/B2, I cannot clear this additional reduction simply because the public base or another board file uses it.

**Minimal fix:** keep QK accumulation and score scaling/exponentiation in FP32 until the permitted P conversion for PV, or select the existing FA3 path. For a bypass, disable ZH **and** ensure `_attn_variant` returns `None` so `_run_attention` takes `_attention_norm_gate`; merely disabling ZH can select another custom attention implementation whose precision must be audited separately.

## BF16-boundary and portability findings

Source review against `problems/prefill_layer/baseline.py` and the local SGLang implementation found no new blocker in the requested edits:

| Edit | Source evidence and assessment |
|---|---|
| NP-PORT-2: effective norm weight | `:3276-3281` and Triton `:358`, `:364`, `:371`, `:377` round `1+w` to BF16 before use. Matches `MuseSpark1xRMSNorm.precompute_effective_weight`. |
| NP-PORT-3: boundary order | CUDA `:5148-5149`, `:5159-5160`, `:5187-5188` rounds scaled post-FFN input before its RMS and post-normalized branch before residual addition. MODE 1 saves the same RMS factor used by MODE 2 reconstruction. The Triton twin preserves the corresponding boundaries. No norm is moved before a required TP collective. |
| NP-PORT-4: expert GEMM1 | `:3564`, `:3973-3974` round completed, globally scaled gate/up GEMM results before SiLU and multiplication; the intermediate is then BF16. Covers both gated epilogues. The tanh numerical risk is separate, below. |
| NP-PORT-5: Q/K/cache | CUDA `:5034`, `:5044`, `:5083`, `:5093`, and Triton `:302-334` preserve normalized Q/K before RoPE, completed RoPE before FP8, and scaled K/V before FP8. No extra rounding of incomplete QK dot-product partials is introduced by these edits. B3 is inside attention, not this prep kernel. |
| NP-PORT-6: completed attention | `:6567-6569`, `:6842`, `:6902` round completed attention before RMS. ZH's corresponding completed-output boundary already exists at `:2021-2022` / `:2165`. This does not justify rounding split partials. |
| NP-PORT-7: tiny contracts | `:2563-2566` retains a pre-BF16 FP32 normalized router input; `:2577` uses the original FP32 router weights. This matches the default local SGLang JIT router tap (`norm_residual.cuh:249-267`), rather than its differing native/Triton tap. `:629-633` produces the sliced unpooler output with a zero-padded tail; the subsequent boundary still processes the whole vector after the conceptual all-gather. No zero-tail norm shortcut. Tiny paths remain unexecuted. |
| Weights/state/collectives | Only one lossless expert repack per weight tensor (`:439-440`); dense BF16 weights retained; router hi/lo above 8 tokens. Globals hold compilation/shape metadata and a stream, not first-layer weights or cached activations. MoE collective insertion remains before unpooler. No harness access, input-result caching or timed host synchronization on the intended Hopper path found. |

The post-expert multiply/norm/weighted-sum remaining FP32 at `:383-385` is intentional: local SGLang's `fused_post_expert_norm_weighted_sum_triton.py:41-60` also uses FP32 products and rounds only its final combined output. Adding a BF16 round-trip there would change the baseline semantics.

## NP-PORT-1: full weight-ring fence

**Sound for the intended shared-memory read/reuse edge.** `KL_RELSYNC_FENCE=1` is placed in the actual `_build` source (`:2873`); `rel_sync` emits a full `fence.proxy.async.shared::cta` with a compiler memory clobber on sm_90a (`:3312-3317`). All consumer lanes execute it before the conditional arrive; `MOE_ALLLANE_RELEASE=1` and the matching `8 * REL_LANES` barrier count are consistent (`:3260-3261`, `:4068`).

In `consumer_tile`, the fence precedes release of the previous ring slot at `:3548`, after the WGMMA wait establishing that slot's last MMA is finished. In `consumer_item`, the active grouped and ungrouped early-release sites (`:3920`, `:3933`) and the final drained release (`:3940-3942`) retain the same fence-before-arrive order. Generic code/scale loads for that slot precede the fence; next-slot prefetches are a different slot. Producer reuse follows the empty-barrier wait before bulk copy (`:4098-4104`). The empty `slot_proxy_fence` is not a substitute for this reader fence and is not being relied upon as one. [PTX proxy-fence semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar-fence) support the per-reader placement composed with the release/wait handoff.

MEASURED SASS screen: fused `<0>` has MEMBAR/FENCE counts `32/15`; fused `<1>` has `46/21`. Each still reports two `inflight_at_arrive` heuristic hits. I inspected all four: they are the generic metadata queue's `LDS item; BAR.SYNC; ARRIVE` sequences, not weight-code/scale loads crossing a TMA slot release. Addresses `<0>`: `0x530 -> 0x570`, `0x12be0 -> 0x12c00`; `<1>`: `0x530 -> 0x570`, `0x1d090 -> 0x1d0b0`. They correspond to `iring[k]` and its item-barrier handoff, whose overwrite is a generic store. They do not demonstrate a remaining generic-to-async ring hazard. This is source/SASS evidence, not a race-free runtime certification.

## Remaining risks (7)

- **R1 — A9(iii), tanh SiLU: RISK, not a blocking tensor-dtype reduction.** `:3343-3346` evaluates the algebraically equivalent `x/2 * (1+tanh(x/2))` using FP32 operands, with the BF16 gate/up boundary now restored. TASK does not prescribe an exp implementation. However, FP32 `tanh.approx` has a finite approximation error and the negative tail suffers cancellation; our board's use is not proof of legality or exactness. Minimal removal: use the baseline-style `x / (1.f + expf(-x))` before multiplying by up, preserving all BF16 boundaries. Validate the BF16 result on tail/outlier cases. [NVIDIA's tanh instruction documentation](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-tanh) specifies the approximation, not exact equivalence.
- **R2 — fresh-thread/default-stream mis-route: inherited, root cause UNKNOWN.** The local upstream README `:55-56` reports it. None of the target's changes is a demonstrated fix. Source launches use the current stream (`:2340`, `:2931`, `:7002`, `:7055`), router ordering has both side/main waits, and `_zh_prepare` joins the build. No direct source explanation was found. The global side stream, persistent Lt descriptors and cross-thread allocator/context lifecycle remain investigation points, not established causes. Upstream `LESSONS.md:43` describes a context-bind repair in other kernels, but prefill contains no corresponding tensor-map creation call; that does not establish the same cause here. Minimal conservative containment: use the same initialized thread/stream for first use, or perform a fresh-thread/default-stream correctness discriminator before claiming worker-thread serving support; do not call that containment a repair. No such GPU test was authorized/run here.
- **R3 — prepare/whole-run time: UNKNOWN, no established timeout blocker.** The binding limits are **300 s prepare** (`TASK.md:27`) and **15 minutes total including compilation** (`TASK.md:110`), not the root dense problem's 10 minutes. Preparation builds the main CUDA extension and host-only Lt wrapper, waits for the import-time ZH build, repacks weights, tunes GEMMs, validates own attention and validates ZH (`:438-463`). Failed fixed-pick validation can add large-shape tuning (`:927-935`). There is no timeout guard or measured complete cold preparation for this md5. Device-only times above cannot certify either limit, and the builder's 70-130 s estimate is CLAIMED, not transferred evidence. For one fresh prepare the source requests one main device TU plus the ZH device TU; a mixed-scale multi-layer process may additionally need the other main build. No cap violation can be deduced from source alone.
- **R4 — async/replay safety remains unmeasured.** NP-PORT-1 changes async ordering. A check may precede the 2,000-replay per-shape soak under final-push rules, but a submit may not. Source/SASS fence acceptance does not waive that soak or prove other inherited inter-CTA publication paths safe.
- **R5 — slow block-scale decoder is not generally exact.** At `:3447-3449`, the converted FP16 sign is masked away and exponent rebiasing maps scale zero to nonzero bits. The fast path is selected only after a positive-normal-scale check (`:416-417`), but fallback legality/correctness for signed/zero/subnormal checkpoint scales is not established. Minimal hardening: use an exact signed/zero/subnormal-preserving conversion. No current supplied checkpoint evidence establishes this as a likely judge failure; do not treat `_fast_scales_ok` as proof that both branches work.
- **R6 — fallback capture dependency.** If FA3 is absent and custom attention is unavailable, `_attention_fallback` calls device `seq_lens.tolist()` (`:717`), which is incompatible with capture. The intended judge image supplies FA3; fail closed outside that image or provide a graph-safe fallback. This also means the conservative FA3 bypass proposed for the blockers must require FA3 availability explicitly.
- **R7 — performance/nearby-shape evidence is absent.** MEASURED preflight retains the MODE-2 boundary's 4-byte spill store/load and the exact attention build's changed instruction stream. Their runtime costs are UNKNOWN. cuBLASLt pins are keyed to exact token counts (`:232`, `:240-252`); nearby counts fall back to `torch.mm`. Neither a speedup nor a smooth serving-bucket transition is established by compilation.

## Gate decision

Do not check this md5 under the requested conservative reading. Resolve **B1, B2 and B3**, or use the existing FA3 attention route explicitly, then review the resulting exact source/hash. The exact-exp compile concern is closed at the device-only preflight level; full preparation, numerical behavior, the inherited fresh-thread failure, timing and serving qualification remain unmeasured.
