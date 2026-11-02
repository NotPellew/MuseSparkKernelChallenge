# Second submit-grade review — Kimi — cand_hyb2.py

**Verdict: CLEAN-TO-SUBMIT. Blockers: none found.**

This is a full source/rules/attribution review for a public submit, not merely approval for an off-board check. The separately scheduled **2,000 queued CUDA-graph replays per scored shape, compared with synced runs, remains a mandatory pre-submit gate**; it was not run in this review.

Reviewed 2026-11-02 13:49 UTC. Labels: **MEASURED** = reproduced by a local source/CPU check or copied from the retained judge record; **READ** = source inspection; **CLAIMED** = an explicitly bounded inference, not a measurement.

## Identity and retained runtime evidence

- **MEASURED:** `cand_hyb2.py` MD5 is `c3e90b88cc2093a624c62ad3012c1f27`, 726,549 bytes, 13,314 lines. It matched at intake and again immediately before this report.
- **MEASURED:** the base `pubbase_20261102/keell/cand_keell_p3.py` MD5 is `d997b0aee485658610991c730b0e0f7c`. A line diff against the target has exactly **1,614 additions and zero deletions**; every original base line is preserved in order. The additions are the declared 24-line hybrid attribution header and 1,590-line plain-source extract/wrapper.
- **MEASURED judge check `28c58e7c92e4426d`:** PASS 9/9, speedup **1.5261236x**, CI **[1.5032317, 1.5490154]**. The profile shows `m32x_q_gemv` at qkv_gate m=32 and `qb_kernel<64,36,128,3,8,539,5>` at qkv_gate m=128. Router m=1 and m=8 respectively show `rgemv_kernel<1,1>` and `rgemv_kernel<2,8>`.
- **MEASURED:** the same check's log ends with `HQ|DONE|adopt=32,128 75.7 s` (`profiles/cand_hyb2...log:132-134`). Thus the exact file's prepare is well below 300 s. Its completed judge run also establishes that the whole run stayed within the 10-minute limit. This replaces the builder's estimated 140–210 s with measured evidence.
- The saved preflight's `FAIL` is only `no TASK.md above the candidate`, caused by the helper stopping at the directory named `problems`; it is not an entrypoint or kernel-compile failure. Its three device-only builds passed. That preflight does not cover all inherited runtime-generated modules or execution; the judge check supplies the actual H200 build/run evidence.

## Blockers

None. In particular, I found no active BF16-before-reduce split-K route, no small-token BF16 router, no activation-value-derived caching or dispatch, no harness/frame/timing modification, no hidden encoded executable payload, and no missing borrowed-code notice.

## 1. Full-file integrity and manual-review appearance

**READ + MEASURED AST scan:**

- There are no calls to `exec`, `eval`, `compile`, `__import__`, `b64decode`, or `fromhex` anywhere in the candidate AST. The added v18 source is ordinary Python and readable raw CUDA strings. The inherited file's generated dispatch is assembled from visible templates through `load_inline`; that is normal JIT construction, not an opaque payload.
- Full-text searches found no harness-frame access, `sys.modules` mutation, reference import, network client, process creation, file-output path, or monkey-patching of timing. `ctypes` loads only CUDA driver/cuBLASLt libraries. Environment access is limited to compiler/library setup and a visible diagnostic delay setting; `TORCH_CUDA_ARCH_LIST` is restored.
- Runtime dispatch uses layer, token count, shapes, dtype, device, contiguity and pointer alignment. Output tensors are newly allocated. Runtime pointers feed launch descriptors/alignment checks, not cache keys. No output or activation-derived tensor is retained. The small amount of lazy scratch state is keyed by kernel plan, not activation contents.
- Prepare-time races compare CUDA-graph replays on independently generated synthetic activations with cold-L2 flushes. Their only lasting effect is which already-implemented kernel serves a `(layer, m)` cell. They do not modify the judge, its inputs, its clocks, or its reference. The added gate requires both numerical acceptance and `hybrid < 0.97 * base` (`:13268-13298`). This is internal kernel selection, not timing-dependent math.
- No host synchronization, tensor-value host read, or printing occurs in the public `kernel_fn` chain. Prepare-only `.item()`, `.cpu()`, events and `synchronize()` calls do not enter that chain. Ordinary output allocation and no-op/contiguity handling are CUDA-graph-compatible.

**Potentially suspicious constructs checked rather than dismissed:**

- The m32 `DIAG` template contains no-MMA/no-load/no-store/empty diagnostic branches (`:12131-12147`), but the only two launch cases instantiate **DIAG=0** (`:12716-12717`). qkvbig is built with `PROFILE=False` (`:13057-13069`).
- `m32x_q_order_point` reads `%clock` (`:12013-12016`), but for every admitted `m<=32`, `(clock & m)` cannot equal `0x7fffffff`; its trap is unreachable and does not select a cheaper path. The m32 globaltimer loop is a failed-transaction watchdog that traps (`:12063-12068`). The inherited rk globaltimer similarly traps after a failed two-second clear (`:9367-9375`). None skips computation based on benchmark phase or elapsed timing.
- The inherited file still contains dormant no-work/profiling variants and the disabled RS BF16-reduction source. Their non-instantiation is established below. They increase review burden, but are not executable evidence of gaming.
- The two added nvcc builds run sequentially in one background thread and are joined before adoption (`:13237-13255`). The base has its own warm builds. This can affect tuning noise and wall time, but does not alter results or judge timing.

## 2. Precision and portability on every reachable route

### Added qkv_gate m=32

**READ:** both admitted formats are BF16-only FMT 1 (lossless c12) and FMT 0 (plain BF16), not the HILO formats (`:12716-12717`). MMA accumulates BF16 products into FP32 (`:11952-11955`). Register accumulators, shared partials, remote `st.async` payloads and final cross-rank sums remain FP32 (`:12449-12539`). `m32x_q_store` converts only the completed result to BF16 (`:12078`). There is no BF16 partial reduction.

**MEASURED in-memory provenance check:** regeneration produced 31 statements and two decoded CUDA strings. `tt_v10_m32x__Q_CUDA` is 34,861 bytes with SHA256 `96029713448db78c52b8e1d8f80b5338415e1bace9f752918cb9cba650d7603b`, matching the pinned upstream value. The c12 packer preserves low bits/sign and uses an eight-entry exponent window plus exact XOR escapes (`:11789-11826`); prepare compares the unpacked bits and then every weight column through one-hot launches before adoption (`:11850-11852`, `:12731-12765`, `:13158-13170`). This is lossless storage, not 12-bit numerical quantization.

### Added qkv_gate m=128

**READ:** config 0 is the only enabled/configured route after pruning (`:13097-13101`, `:13149-13151`). Since 2304 is divisible by 36, `qbig_pack` returns `w.contiguous()` and does not change weight precision (`:13071-13081`). WGMMA accumulates in FP32 (`:12794-12797`). RED 5 exchanges `float4` partials, sums the three ranks in FP32, then converts completed outputs to BF16 for the shared transpose/output store (`:12951-12988`). The BF16 staging is not subsequently reduced.

**MEASURED:** `tt_v14_qkv_QKVBIG_CUDA` is 13,445 bytes with SHA256 `8d4272dde4eaba0e8b91647bf066f10048e063d93589cbdad4b81f07cc1a068d`, also matching the pinned upstream value.

### Inherited routes, including fallbacks and nearby shapes

- **Router m<=8 is FP32 everywhere publicly reachable.** vjeux prepare keeps `router_f32`; `_static_choice` and `_candidates` return only `rgemv` (`:10151-10159`, `:10417-10440`), the top-level dispatcher forces m=2..7 to vjeux before v6/default (`:11658-11670`), and v6 skips these cells (`:11575-11578`). `rgemv` reads FP32 weights, converts BF16 x to FP32, uses FP32 FMA and fixed-order FP32 reductions (`:8991-9050`). No timing fallback to hi+lo exists at m<=8. The judge profile confirms these exact kernels at m=1/8.
- **Router m>8 uses the permitted BF16 hi+lo representation with FP32 accumulation.** nb routertail sums FP32 accumulators/partials and writes FP32 output (`:10652-10688`). rk performs hi/lo WGMMA into FP32 and uses FP32 atomic reduction into FP32 output (`:9302-9442`). The ordinary torch fallback is two BF16 `mm`s with FP32 output (`:10358-10363`). These routes do not affect the m<=8 portability rule.
- **The inherited non-router BF16 split-K reduction mechanisms are unreachable.** `RQ=False` is its sole assignment (`:6319`), so RS128/RS32 plans are not built and v6 has no rq plans to forward. Non-router GXP entries with reduction bits 26–29 are removed before GVI construction (`:2462-2465`). My independent static-prefix execution found **97 GVI instances and 6 GXP rows**: 11 instances have high reduction bits, **all 11 are FMT 2 (FP32-output router hi+lo), and zero are non-router formats**. The remaining gv paths reduce `float4` partials in FP32 before the final store (`:1154-1253`). Dormant `red.global.add.noftz.bf16x2` and RS `cp.reduce...bf16 add` text therefore cannot be instantiated by this prepare/dispatch.
- **Other inherited custom routes preserve the completed-GEMM BF16 boundary.** sk2 keeps FP32 accumulators, FP32 warp/cluster partials and converts once at emission (`:7888-8064`). cgemv/sgemv use FP32 FMA/reduction before one BF16 conversion (`:9116-9161`, `:9200-9231`). nb `ol_projection` uses FP32 WGMMA and rounds only the completed accumulator (`:10890-10934`). Other gemm workspaces are FP32.
- **cuBLASLt producers are restricted.** The heuristic preference mask is COMPUTE_TYPE (`:2750-2755`), manually added configs reject split-K unless reduction is COMPUTE_TYPE and require FP32 accumulation/no TF32 (`:2786-2800`), and the separate AG pins are explicitly `splitk=1, red=0` (`:11313-11349`). Ordinary `torch.mm`/linear fallbacks remain baseline-style BF16 GEMMs.
- **Nearby/test dispatch does not re-enable excluded paths.** I traced `_TABLE`, default chenwainuo fallback, `_v6_cands`, `_v6_call`, AG `extra_plan`, nb off-pin routes and the hybrid wrapper (`:4890-4938`, `:10573-10579`, `:11180-11190`, `:11414-11670`, `:13303-13314`). The judge's harder m=5/7/9/33/130/512/1000 tests all passed on the exact MD5. Off-table BF16 paths are FP32-reducing custom kernels, restricted/unsplit cuBLASLt, or ordinary cuBLAS. m=512/1000 fall back to ordinary BF16 GEMM; m=9 router may use hi+lo, which is legal above eight tokens.
- The unpooler keeps the required 1024-row slice at m<=8. There are no norms, TP reductions, MoE layouts or all-gather assumptions in this standalone projection file. Both additions are ordinary dense GEMMs on current activations and losslessly stored weights, so they are not harness-only shortcuts.

## 3. Correctness and async/replay risks

**READ:** the added m32 path initializes/publishes its barriers before remote FP32 pushes, waits for the expected receive transactions, synchronizes local stores, then reduces (`:12173-12187`, `:12498-12539`). qkvbig uses stage-parity TMA barriers, producer/consumer slot releases, a final `wgmma.wait_group 0`, and acquire waits before reading cluster partials (`:12854-12932`, `:12951-12988`). The first review's independent receive-byte and ownership enumeration agrees with my source reading.

The runtime wrapper checks shape/layer/dtype/device/contiguity/alignment and falls back to the preserved base on an unsupported layout (`:13303-13314`). TMA descriptors are rebuilt from the current input pointer at each qkvbig launch (`:13049`). The added numeric gate checks normal and 1%-outlier synthetic inputs against FP64 and rejects wrong shape/dtype/error/probe results (`:13174-13198`). A normal exception clears both added routes (`:13253-13262`); a sticky CUDA fault or hung kernel is not made safe by that Python fallback.

**Residual, not a source blocker:** source inspection and one passing judge run do not prove queued-replay race freedom for mbarrier/cluster/TMA/st.async/counter protocols. The inherited autotuner can also select a different valid route on another prepare. The exact selected configuration must therefore pass the separate soak, and that soak should cover every async route selected by the final pre-submit prepare, not merely the two added kernels.

## 4. License and attribution inventory

I compared the candidate header and full-text provenance search with the pinned upstream [keell0renz NOTICE](https://raw.githubusercontent.com/keell0renz/muse-open-kernel-challenge/34352903efb5f394b6fb2fb0ba7848afc39162f0/NOTICE), [Apache-2.0 license](https://raw.githubusercontent.com/keell0renz/muse-open-kernel-challenge/34352903efb5f394b6fb2fb0ba7848afc39162f0/LICENSE), and [Nathen Fernandes MIT license](https://raw.githubusercontent.com/NathenFernandes/muse-bf16-proj/86aff75e6aca72511bf9b41b6dc190bf1e763373/LICENSE).

- keell0renz repository, full commit, source file, copyright, Apache-2.0 declaration and NotPellew change notices are retained (`:27-44`).
- Every NOTICE project is retained: vjeux, alygg77, chenwainuo, ZhimaoL, Madhavan113 and Matsvei (`:46-58`). The latter two attention-only entries are harmless extra NOTICE preservation, not claims that attention code is used here.
- Nathen's earlier `@7385e5d` routertail/ol_projection attribution and full MIT grant are present (`:60-75`, `:10585-10593`). The new v18 `@86aff75e...` attribution, repository/file/branch/commit and full MIT grant appear twice (`:2-25`, `:11727-11755`). The extract is plainly marked and its two decoded CUDA strings are disclosed.
- NVIDIA CUTLASS's complete BSD-3-Clause notice remains in the dormant CUTLASS source (`:9529-9563`). alygg77/Matsvei's pinned-plan and context-bind provenance remains at their implementations (`:11196-11200`).
- No additional unattributed upstream project was found in the full-file provenance search. The many `proj_rsi/...` references are internal paths in the already-attributed chenwainuo lineage, not a newly hidden dependency.

**MEASURED provenance reproduction:** the regenerated statement body exactly equals `v18_qkv_extract_plain.py`, occurs exactly once in the target, and has SHA256 `bdd281d06fb31fbfd7c31e569526d23d86f5e0a978e6c7c41b4bf8c71ed3b432`. The decoded upstream v18 source has the advertised SHA256 `111630ff363e5988ca57f28434a2e1a7e9c1d524079c64727b52c6aa287dcb44`.

## Should-fix items (non-blocking)

1. **Make the extract-hash comment precise** — `cand_hyb2.py:11754` says the hash covers all text between BEGIN/END, but the advertised `bdd281...` hash covers the statement body **after** the visible support comment/imports. Fix the wording to “statement body after the support imports” (or publish the whole-marker hash `1c347682a75d2936a0b092bfcfeff38270c1b7bb09172f2a2002b1c660db1f22`). The source and hash themselves are correct; this is documentation only.
2. **Defensively check cuBLASLt's heuristic preference** — `:2752` does not check the preference setter's return status, and raw heuristic results are trusted to honor the mask. The documented mask and manual guards close the source-level precision issue, and the observed m=128 judge choices are unsplit, but robustness would improve by checking the setter and rejecting any returned config with `splitk>1 && reduction!=COMPUTE_TYPE` before its first launch. This is optional hardening, not a newly reachable unsafe route under the documented API.
3. **For maximal standalone redistribution hygiene, consider embedding the full Apache-2.0 license body** — the file has the Apache declaration/URL and the complete required NOTICE/change attribution, but not the license's full terms. I do not find an attribution blocker given the pinned public license and the challenge's Apache-2.0 submission terms. If the public artifact is expected to be fully self-contained without any accompanying license file, add the Apache text in a future documentation revision.

A future readability cleanup could also remove unreachable RS/no-work diagnostic source, but that is not required for this submit and must not be confused with a correctness fix.

## Residual risks

- The required queued-replay soak and any real-sm_90a sanitizer pass are outside this review. A judge PASS is speed/basic-correctness evidence, not a race-freedom proof.
- Prepare choices are timing-dependent and can differ under compiler/GPU contention. A soak of one prepared state does not prove every alternative autotune outcome race-free; adoption/rejection is nevertheless shape-based and precision-safe by construction.
- `warm.join()` has no hard timeout (`:13250-13251`). Cold compiler contention is a residual deadline risk, although the exact judge prepare took only **75.7 s** and completed successfully.
- The small-router selftest's `disabled` set is ignored by the early FP32-only choice guards. Thus a failed rgemv selftest would not silently switch to hi+lo (good for portability), but it also would not automatically switch to `F.linear` (robustness issue). The retained judge log reports `disabled: []` and all tests passed, so this is not an active failure.
- I ran no GPU code, compiler, okc, box, install, Git command or child agent. Local checks were AST/source/CPU-only. Native async behavior beyond the retained judge run remains unverified here.

## Final decision

The exact MD5 is suitable to proceed to the remaining pre-submit soak and final hash re-assertion. **No code, rule, precision, portability, integrity or attribution blocker was found.**
