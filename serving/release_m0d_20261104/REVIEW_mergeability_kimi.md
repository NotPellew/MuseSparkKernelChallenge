# Frozen M0d: current-rule and SGLang-mergeability review

Reviewed 2026-11-05 20:23:33 UTC (after `date -u`). Independent read-only review of `patch.diff`, md5 `d3dc7926f67935872d8a0234ffd25c6b` (MEASURED with `md5sum`). The patch was applied to a fresh `git archive` of `a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f`; it applies and reproduces the new module md5 `36e9d2b9711455b78be3d1de0f9525e4` (MEASURED).

**VERDICT: NEEDS RESHAPE**

**One unscored opening check of these exact bytes, solely to measure agreement with stock: YES.** On the captured rules there is no confirmed rule-based reason to withhold that check. The mechanical limits pass, the uncertain output properties are exactly what the check can measure, and the new pull-request language warns of cleanup before placement rather than establishing a separate ban on an unscored diagnostic. This is not approval for a scored run, not evidence of fast-path coverage, and not a useful full-speed measurement. Re-read the live rules at the 2026-11-10 opening before spending it (MEASURED opening in `llms.txt:18-29` and `serving_api.json.tracks`).

## Evidence conventions and references

- **MEASURED** means computed during this review from the frozen patch or pinned source, or read from a named retained measurement. **CLAIMED** marks an inference, estimate, or maintainer-judgment prediction. Nobody can know the maintainers' decision; all such predictions below are CLAIMED.
- `P:n` is a line in `serving/release_m0d_20261104/patch.diff`. `K:n` is a line in the post-image `python/sglang/srt/layers/moe/muse_spark_fast_moe.py`; for this new file, `P = K + 85`.
- Base-source paths and line numbers refer to `git show a55ab7d5:<path>`, never the overlaid working tree.
- No GPU, VM, `okc`, git write, or repository edit other than this report was used. CPU experiments ran with `CUDA_VISIBLE_DEVICES=''`. Public GitHub reads were read-only.

## 1. Current organizer rules

Current sources are the 2026-11-05 captures `rules_rendered.txt`, `llms.txt`, and `serving_api.json`; downloaded text was treated as data.

| Restriction | Status | Evidence |
|---|---|---|
| Unified diff against `a55ab7d5`; only `python/sglang`; only source/JSON suffixes | **MET** | MEASURED: clean `git apply --check` on the base export; exactly four `.py` files, +4,218/-0. No other path or suffix. The base pre-images match (`MANIFEST.md:14-19`, reconfirmed by application). |
| No `model_loader/`, rename, or binary change | **MET** | MEASURED: diff headers `P:1-85`; no such path, rename, binary hunk, or old/new mode change. The sole `new file mode 100644` is a source-file creation. |
| At most 400 KB; no added line over 400 characters | **MET** | MEASURED: 229,966 bytes = **56.144%** of 409,600; longest added line 367 characters. Independent run of `serving/tools/check_patch.py --json`; size independently compared with `serving_api.json.rules.max_patch_bytes=409600`. |
| Prebuilt `sgl-kernel` binaries are not rebuilt | **MET** | MEASURED: no `sgl-kernel`/AOT source or binary is changed. The patch JIT-compiles its own readable CUDA with PyTorch and otherwise calls the existing stock interfaces. |
| 8 routed experts per token | **MET (source)** | MEASURED: stock router/top-k is untouched; the hook starts only after stock routing (`P:33-47`). `FastMoe.forward` requires eight IDs/weights (`K:3780-3790`, `P:3865-3875`). CUDA routing sets `E = p.M * 8` and masks only routes outside this rank (`K:518-553`, `P:603-638`); final summation loops over all eight slots (`K:2994-3049`, `P:3079-3134`). |
| 2,048-token sliding window | **MET** | MEASURED by non-involvement: no attention, mask, KV-cache, or window file/code is touched (`P:1-85` and the new MoE-only module). |
| Every norm | **MET (source)** | MEASURED: stock pre-expert norm still executes immediately before the branch (`P:33-44`). The post-expert norm is folded, not omitted: its type, epsilon, effective shape, and exact BF16 gain are guarded (`K:3876-3907`, `P:3961-3992`), and CUDA applies the per-route RMS norm before the eight-route sum (`K:2973-3058`, `P:3058-3143`). Other norms are untouched. Full-model numerical agreement remains separately UNKNOWN. |
| Parameter names and shapes SGLang registers stay; repack after loading is allowed | **UNKNOWN** | MEASURED: initial `create_weights` is unchanged and registers the stock names/shapes (`muse_spark_nvfp4_moe.py:88-115`). On fast-path success, however, the patch bypasses stock repack/registration and deletes six entries from `layer._parameters` (`P:63-76`). `FastMoe` then holds tensors in a plain list on a plain object (`K:3767-3778`, `P:3852-3863`), not as registered parameters/buffers. Stock Marlin registers repacked replacements (`marlin_utils_fp4.py:525-568`). Thus an initial-registration reading is MET; a final-state/stock-registration reading is NOT MET. The captured text does not resolve that interpretation. Section 3.1 is an upstream problem under either reading. |
| Activations stay BF16 where stock does | **MET (source)** | MEASURED: the fast hook requires BF16 hidden states and returns a BF16 `[T,4096]` tensor (`K:3780-3811`, `P:3865-3896`). Completed GEMM outputs are explicitly rounded before SiLU/norm consumers (`K:2235-2272`, `P:2320-2357`); norm/top-k arithmetic is FP32. No stock BF16 boundary is intentionally relaxed. Whether resulting tokens agree is UNKNOWN below. |
| FP8 KV cache stays FP8; stock FP8 FA3 query path stays | **MET** | MEASURED by non-involvement: no attention/KV-cache/query code is in the diff. |
| DFlash with released weights; no changed/retrained/replaced drafter; other drafting only from requests | **MET** | MEASURED: no speculative/drafter file or launch argument is changed. A search of the pinned `srt/models` and `srt/speculative` sources found `MuseSpark1xFp4Experts` instantiated only by `models/muse_spark.py:624-635`; no second model or drafter shares this class. |
| Outputs agree with stock nearly as well as stock agrees with itself | **UNKNOWN** | MEASURED retained evidence, not a verdict: real-weight probes had stock A/A exact in 1,196 proxy cases while M0d-vs-stock bit share was min 0.892, median 0.990 (`dev/kb/serving.md:255-259`). No full TP8/EP8 real-model token comparison has run (`MANIFEST.md:42`; later probes were operator-level). Only a serving check/full run can decide this. |
| Every request returns exactly 220 tokens | **UNKNOWN** | MEASURED: sampling/stopping/token-budget code is untouched, but no full serving run of this patch establishes the property. A crash, hang, or bad output can still violate it. |
| TTFT no more than 2x stock at each load | **UNKNOWN** | MEASURED: operator timing is not TTFT and only one check rung exists (`serving_api.json.check`). No all-load TTFT result exists. Startup self-tests run before serving, so their cost is not itself TTFT, but prefill and launch behavior remain unmeasured. |
| Readable source; no prebuilt/hand-edited binary, compressed, encoded, or obfuscated code/payload | **MET** | MEASURED: CUDA and C++ are raw readable strings (`K:204-3262`, `K:3264-3270`); inline PTX is readable. No base64/zlib/xz/marshal/pickle/eval/exec payload or embedded cubin/fatbin/SASS was found. SHA-1 is used only for extension cache names (`K:3292-3300`, `K:3716-3726`). The imported `.so` is built from that source during the run. SC6 is a guarded lossless weight representation, not a code payload (`K:3398-3427`, `P:3483-3512`). |
| No cached/replayed outputs or judge/harness tampering | **MET (source)** | MEASURED: caches contain compiled modules, scratch, and repacked weights, not requests, activations, tokens, or outputs (`K:3272-3276`, `K:3536-3549`, `K:3607-3611`). Startup self-tests compute admission data but do not replay request outputs. No judge API, result, timing, random-seed, prompt, or 220-token logic was found. |
| PR paragraph: no challenge-workload/load-level special-casing | **NOT MET for a merge-ready reading** | MEASURED source: `_SMALL_T=(4,32)` selects a separately compiled scheduling variant (`K:3597-3599`, `K:3656-3661`, `K:3806-3810`; `P:3682-3695`, `P:3891-3895`). The judge's decode widths are 8/32/128/256 at c=1/4/16/32, so this boundary separates c=1/4 from c=16/32 (`serving_api.json.launch.args`, `dev/kb/serving.md:230-231`). Fitted cost tables also carry board-shape provenance (`K:1926-1929`, `P:2011-2014`). This is not direct judge detection, but the current artifact does not justify it as general serving tuning. Maintainer disposition is CLAIMED. |
| PR paragraph: do not break other models | **MET (source reachability)** | MEASURED: the quant class and experts class are used only by Muse Spark; other models neither import the new module nor execute the hook. Only the three global env descriptors are added. |
| PR paragraph: do not break other GPUs | **UNKNOWN** | MEASURED: non-Marlin backends never call the hook; unsupported devices/shapes return to stock before compilation (`K:3890-3896`, `P:3975-3981`). CPU and simulated-SM100 public-entry experiments returned `None` without a compiler. Actual non-H200 GPUs, non-root environments, and all backend matrices were not run; import/watchdog-start failures can escape fallback (section 5). |
| PR paragraph: not too sprawling to review | **NOT MET** | MEASURED: +4,218 lines, with 4,186 in one new file and 3,058 lines of CUDA embedded in one Python string. SGLang asks for cohesive files below roughly 2,000 lines (`contribution_guide.mdx:187-189`). Large legacy exceptions exist, but this combines kernel, ABI, weight layout, build process, global state, server-mode discovery, and an FP64 test harness in one file. |
| Apache-2.0 submission and retained attribution | **MET on source evidence** | MEASURED: Apache notice and the full upstream NOTICE/MIT permission text are present (`K:5-79`, `P:90-164`); retained notice comparison is recorded in `RULES_CHECK.md:82-88`. The signer's legal representation is outside this code review. |

Compilation has no added network dependency: only Python, PyTorch, CUDA headers/compiler, and stock SGLang interfaces are referenced (MEASURED source scan). Whether every startup finishes within the 90-minute scored or 35-minute check deadline is **UNKNOWN**; the custom build timeout is 1,200 seconds and hang grace another 300 seconds (`K:3588-3596`, `P:3673-3681`).

### What is now wrong or incomplete in `RULES_CHECK.md`

1. **The size rule is stale.** `RULES_CHECK.md:22` says 720 KB and `MANIFEST.md:14` reports 31.2% of 737,280 bytes. The live value is 409,600 bytes; M0d is 56.144%, not 31.2% (MEASURED). The pass still holds.
2. **The new parameter-name/shape clause is absent.** `RULES_CHECK.md:23-25` covers only experts, window, and norms. Therefore `RULES_CHECK.md:92` (“Every patch rule: MET”) is not supported under the current text. The final-state parameter behavior was not evaluated.
3. **The new PR paragraph is absent.** There is no assessment of workload/load-level special-casing, review sprawl, or maintainer acceptance. “No blocker found” (`RULES_CHECK.md:94`) is out of date, not merely lacking a style note.
4. **The old weight-loading interpretive risk is reduced, not increased.** `RULES_CHECK.md:47-72` predates the explicit current permission to repack after loading. The hook is outside `model_loader/` and performs a post-load layout transform, so that particular concern is now clearer. It does not answer the separate registration/update-lifecycle issue.
5. **Real-weight evidence has moved on.** `RULES_CHECK.md:25` and `MANIFEST.md:42` say real-weight norm/admission checks were not run. Later retained probes ran all 60 layers/eight ranks through guards and found 9/32 sampled admission fallbacks (`dev/kb/serving.md:241-259`). Full serving agreement, TTFT, and 220-token behavior remain NOT RUN, so S1-S3 are still unknown rather than newly satisfied.

### `serving/tools/check_patch.py` drift

- `MAX_BYTES = 720 * 1024` at line 44 must become **409,600**. The docstring line 16, violation text lines 258-262, self-test comment line 406, and human output lines 461-462 still describe 720 KB. This is the only live mechanical-limit mismatch found.
- `MAX_LINE = 400`, allowed prefixes/suffixes, forbidden prefix, and forbidden words still match `serving_api.json` (MEASURED by comparison). The forbidden-word tuple is assembled without changing its effective values.
- Consequently, the existing `CLEAN` output is useful for paths/lines but does not by itself prove the current size rule; this review checked 409,600 independently.

## 2. SGLang's own written bar at `a55ab7d5`

| Written rule | M0d assessment |
|---|---|
| Run pre-commit before PR (`contribution_guide.mdx:23-36`; `.pre-commit-config.yaml:10,52,62`) | **NOT MET.** MEASURED: `git apply --whitespace=error --check` on the clean base rejects six added trailing-space NOTICE lines (`P:116,118,130,134,139` and one squelched line). Python compilation of all four post-image files passed. No `ruff` executable was available in either venv, so ruff format/lint was not run (UNKNOWN); no claim is made beyond the confirmed whitespace failure. Real `.cu/.cuh` files would also expose the CUDA to clang-format, which the embedded string currently avoids. |
| Add focused regression coverage for `srt` changes (`contribution_guide.mdx:38-52`; PR template lines 19-25) | **NOT MET upstream.** MEASURED: zero test files or CI registrations are added. The production self-test is not a repeatable CI test and has no independent expected-output fixture. Normal registered tests live under `test/`, which the challenge diff cannot touch; that explains but does not satisfy the upstream bar. |
| Keep functions small and files cohesive, below roughly 2,000 lines (`contribution_guide.mdx:180-200`; `.claude/rules/general-code-style.md:10-19`) | **NOT MET at file/architecture level.** MEASURED: 4,186 lines in one file. Python functions are individually short—the largest is `_prepare`, 40 lines, by AST—but the CUDA mega-function, custom build orchestration, weight packers, server inspection, and self-test share one module and mutable globals. |
| Separate quantization config/scheme from backend execution (`quantization_contribution_guide.mdx:9-20,46-59`) | **NOT MET.** MEASURED: the new file combines weight post-processing, backend kernel execution, layout conversion, environment-derived config, and test logic, exactly the monolithic arrangement the guide rejects. The lazy import in the Marlin hook is a good narrow boundary, but the implementation is not split. |
| Use the in-tree JIT structure for a lightweight kernel (`contribution_guide.mdx:202-215`; `development_jit_kernel_guide.mdx:13-45,157-281`) | **NOT MET.** MEASURED: CUDA is not under `kernels/jit/csrc`; namespace is `okc` (`K:322`, `K:3139`), not `sglang`; loading is custom `torch.utils.cpp_extension.load_inline`, not `load_jit`/`cache_once`; caching/build locking is reimplemented. A source search found no comparable `load_inline` call in pinned `python/sglang` outside the JIT toolchain itself. Cooperative launch may justify a custom launcher, but not the entire parallel build framework. |
| Environment-variable conventions (`modify-component-must-read.md:8`; `env-var-conventions/SKILL.md`) | **MIXED.** MEASURED: the master `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE = EnvBool(True)` is a documented valid production pattern (`SKILL.md:149-156`) and reads use `.get()`. The two `SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A*` knobs have no recognized verb category, no test overrides/docs, and expose internal scheduling as permanent public API. They should be fixed to validated defaults or redesigned, not retained as challenge A/B switches. |
| Comments describe current constraints, not history/benchmarks (`.claude/rules/comment-style.md:38-51,141-168`) | **NOT MET.** MEASURED: generator/variant history occupies `K:1-28,63-73`; “judge farm +1.2-1.7%” is at `K:63`; fit/tuner receipts are at `K:1926-1929`; bootstrap and SM120/H200 receipts are at `K:3573-3585`. Move history and measurements to the PR body and retain only current invariants plus required attribution. |
| Accuracy and speed evidence appropriate to the changed model (`contribution_guide.mdx:85-105`; quantization guide lines 61-94) | **NOT MET for upstream acceptance.** MEASURED: retained single-H200 synthetic operator results exist, but full real-model accuracy and TP8/EP8 serving evidence do not. Comment receipts are not a substitute for a PR description with exact flags, hardware, accuracy, and warmup-aware benchmark results. |
| Preserve checkpoint/flag compatibility and narrow backend imports (`quantization_contribution_guide.mdx:44-54`) | **PARTIAL/UNKNOWN.** MEASURED: lazy model-local import and stock fallback are good; unregistered weight banks, no restore/update policy, and three global env entries are not a complete compatibility story. |
| Prefer immutable/pure configuration and avoid god objects/private state | **NOT MET in design.** MEASURED: `_EXTS`, `_LOADED`, `_SHARED`, `_GIVE_UP`, `_FULL_TEST_PASSED`, and `_ARM_A` are mutable process globals (`K:3275`, `K:3607-3611`). The implementation reads/writes `layer._parameters`, `layer._modules`, `norm._get_effective_weight()`, and runtime-context internals. Some are defensible performance boundaries, but they need an explicit owner and contract. |
| Use `msgspec.Struct`, not new dataclasses | **MET / not touched.** MEASURED: no dataclass or attrs container is added. |

### Comparable code in the pinned tree

These are MEASURED line counts from `git archive a55ab7d5`, not claims that every legacy file is ideal.

- M0d: **4,186 lines in one Python file**, including **3,058 CUDA + 6 C++ string lines**, and no tests.
- Existing Marlin MoE JIT: `kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh` **1,131 lines** plus `marlin_template.h` **1,912 lines**, as real headers in `namespace sglang`, with separate wrappers.
- Existing Muse Helion MoE: `moe_tp4_verify_megakernel.py` **865 lines**, integration **349 lines**, and FP4 helpers **70 lines**. The corresponding public PR also carried substantial tests rather than putting all validation in production.
- All **31** source files under `kernels/ops/muse_spark_v12` are below 2,000 lines; the largest is **1,113**. There are exceptions elsewhere: `kda_prefill.cu` is **3,881 lines**, and `srt/layers/moe/topk.py` is **2,882**. Thus 2,000 lines is not an absolute merge gate, but M0d's combination of monolith, embedded source, custom infrastructure, and no CI tests is well outside the closest examples.

### How comparable outside PRs fared (public read-only `gh`)

| PR | MEASURED public state and shape | Relevant lesson; interpretation is CLAIMED |
|---|---|---|
| [#48262](https://github.com/sgl-project/sglang/pull/48262), fused NVFP4 SwiGLU MoE SM120 | OPEN; **1,152 additions / 8 files**: 642-line real `.cuh`, 129-line wrapper, 215-line test, 106-line benchmark, docs and hooks. | A reviewer still asked for a 34-line inline eligibility block to be extracted so orchestration stayed readable. M0d is much less review-ready than this already smaller, tested patch. |
| [#46140](https://github.com/sgl-project/sglang/pull/46140), MiniMax NVFP4 MoE | MERGED 2026-10-25; **773 additions / 15 files**, including a 380-line quant implementation, 236-line kernel test, and 22-line unit-test change. Public history shows lint fixed and focused CPU/B200/5090 tests rerun. | Model-specific quantization can merge with focused implementation and visible cross-platform tests. |
| [#21126](https://github.com/sgl-project/sglang/pull/21126), AWQ split | MERGED; **1,419 additions / 1,031 deletions / 20 files**. Reviewers discussed backend placement and naming before approval/CI. | A large change is possible when it is a cohesive, reviewed architecture with tests—not a single generated artifact. |
| [#26402](https://github.com/sgl-project/sglang/pull/26402), GPTQ split | MERGED; **2,068 additions / 1,574 deletions / 12 files**, with reviewer approval and CI accounting. | Again, structured size is treated differently from undifferentiated size. |
| [#44668](https://github.com/sgl-project/sglang/pull/44668), Muse Helion verify megakernels | OPEN DRAFT; **5,098 additions / 21 files**, including **1,808** test lines. A kernel maintainer requested a logical namespace/rebase. | Even a large model-specific kernel is expected to have tests and fit operator ownership/namespace conventions. Its draft state is not proof of rejection or acceptance. |
| [#47589](https://github.com/sgl-project/sglang/pull/47589), Blackwell NVFP4 kernels | OPEN; **20,519 additions / 14 files**, with tests and follow-up fixes; no maintainer approval in the read result. | Do not cite this as evidence that a very large patch is acceptable. It only shows that large proposals exist; outcome remains undecided. |

## 3. Skeptical-maintainer findings

### 3.1 Weight registration and update lifecycle is a substantive blocker

MEASURED source behavior:

1. Stock creation registers `gate_up_proj`, `down_proj`, their block scales/global scales, and input scales (`muse_spark_nvfp4_moe.py:88-115`).
2. Fast success deletes the first six native parameters at `P:73-75` and returns before `super().process_weights_after_loading`.
3. The WGS bank is held as `FastMoe.weights`, a Python list (`K:3771-3775`), and `layer.fast_moe` is a plain attribute. It is absent from `named_parameters()`/`state_dict()` and normal module transforms.
4. Stock Marlin instead registers `w13_weight`, `w2_weight`, and scale replacements (`marlin_utils_fp4.py:525-568`).
5. SGLang explicitly provides `restore_weights_before_loading()` for changed shapes (`quantization/base_config.py:42-54`), stable parameter rebinding for hot reload (`layers/utils/common.py:58-106`), and `_derived_weight_cache_error` for CUDA-graph weight banks (`quantization/fp8.py:858-868`; Helion `integration.py:30-35`). M0d implements none of them.

This can silently stale the bank under later weight updates and makes save/reload/sharded-state behavior unclear. It is not necessary to support online updates to merge, but an explicit supported restore path or a loud rejection contract is necessary (CLAIMED maintainer judgment). Public [#48299](https://github.com/sgl-project/sglang/pull/48299) independently confirms that NVFP4 partial updates are an active compatibility concern: it adds 113 RL-update test lines and 243 restore unit-test lines (MEASURED public PR metadata).

### 3.2 Measured composition and review debt

An AST/tokenize script over the applied frozen module produced these MEASURED counts:

| Category | Lines |
|---|---:|
| Total module | 4,186 |
| Embedded CUDA content | 3,058 |
| Embedded C++ declarations | 6 |
| Python code or string delimiters | 632 |
| Python comment lines | 212 |
| Python docstring lines | 122 |
| Python blank lines | 158 |
| **CUDA detail** | |
| CUDA code | 2,803 |
| CUDA comment-only | 210 |
| CUDA blank | 45 |
| CUDA lines with an inline `//` comment | 211 |

A separate literal scan found `OKC` on **326 lines**, `board` on 7, `harness` on 8, and `judge` on 3 (MEASURED). These are not all removable comments—many are active macro/API names—but they make the artifact read as a transplanted competition submission rather than an SGLang component. `M0d`, `cand_wgs_armA`, `draw 2`, generator paths, and experiment IDs compound that problem.

There is real dead host code, not merely verbose prose (MEASURED by AST call-reach and reassignment):

- `_pack_codes`, `_pack_scales`, `_fat_order`, `_unit_order`, `_main_defines`, and `_wgs_on` have no live caller; `_sc6_unit` is reachable only from dead `_unit_order`.
- `MAIN_FALLBACK_DEFINES`, `N_EXPERTS_TOTAL`, `LOCAL_START`, `LOCAL_EXPERTS`, `SHARDING`, Python `JMAX`, `SC6_SKINNY`, and `SC6_ATTRS` have no loads.
- TINY/TINY2/MID configurations are defined at `K:146-162` and then overwritten with empty tuples at `K:3553`; their comments still describe behavior the serving module never uses.
- `ALT_SRCS` is an out-of-tree experiment hook with no production source variants (`K:192-194`, `K:3284-3291`).
- CUDA retains compile-time dead development branches, including `OKC_WGSX=0` with a `1234.5f` debug trigger (`K:300`, `K:2539`). It is constant-false in the real build, not evidence of a judge trigger, but should be removed.

### 3.3 Runtime build, startup self-test, and silent fallback

- **Default-on custom JIT.** The master switch defaults on (`P:11`). Two define tuples are normally built in child processes and imported by path (`K:3656-3661`, `K:3680-3745`). This is legitimate under the source-only challenge rule, but is not SGLang's standard JIT architecture.
- **Measured startup is material.** Synthetic qualification recorded 60 prepares in **34.35 s** and extra variant builds in **124.5 s** (`MANIFEST.md:36`). The later default-root real-weight build with eight racing ranks took **154 s** and passed (`dev/kb/serving.md:251-259`). These are startup numbers, not TTFT, but are significant operational cost (CLAIMED interpretation).
- **The admission statistic is not production-ready.** Real-weight sampling produced **9/32** certain fallbacks and no sampled layer with all eight ranks fast (`dev/kb/serving.md:247-257`). The later gate batch measured stock itself failing 12 gates versus M0d's 27 and returned DOES NOT SUPPORT for the existing design (`dev/kb/serving.md:263-275`). Thus the current self-test rejects many valid fast paths and cannot be defended as a reliable safety gate.
- **Fallback is silent and partial.** Each layer/rank independently logs a warning and keeps stock (`K:4121-4186`, `P:4206-4271`). There is no cross-rank vote, metric, or summary. A green check can therefore be mostly or wholly stock. EP all-reduce means one stock rank can erase the layer's speed advantage (CLAIMED performance interpretation; the fallback pattern is MEASURED).
- **Failure boundaries are incomplete.** The fast-module import is outside `prepare_layer`'s try (`P:64-70`), and `watchdog.start()` is outside its try (`K:4175-4179`). Those failures escape stock fallback. The watchdog calls `os._exit(70)` (`K:3748-3754`, `P:3833-3839`), a drastic server-wide policy for a library optimization (CLAIMED maintainer concern).
- **Private global assumptions are brittle.** One scratch set per device is protected only by checks for two-batch overlap, single-batch overlap, and PDMUX (`K:3623-3626`, `K:3664-3677`). Other current/future concurrent executors or direct callers are not generally synchronized. `_GIVE_UP` permanently disables later layers after one build failure (`K:3608`, `K:4121-4124`).

### 3.4 Tests and evidence missing from the patch

No tests are added for packing round trips, PRMT/SC6/generic scale admission, norm equivalence, unsupported GPUs/EP layouts, no-compiler behavior, concurrent builds, stale weight updates, or the fast-vs-stock numeric contract (MEASURED diff inventory). The external H200 receipts are valuable but are not upstream CI and initially used synthetic weights that missed the real fallback problem.

A mergeable upstream PR needs focused registered tests plus a benchmark, with H200 real-weight accuracy and fallback matrix in the PR body (CLAIMED). A scored challenge patch cannot add normal `test/registered` files because of the organizer path restriction, so the upstream PR should be structured as a follow-up containing those tests rather than pretending the startup oracle discharges that obligation.

## 4. Special-casing, kept separate from Muse Spark specificity

### Legitimate model specificity

Fixed width 4096, 256 global/32 local experts, top-8 routing, the weight-first post-expert norm, and SM90 WGMMA are all guarded properties of the model/hardware in scope (`K:3827-3896`, `P:3912-3981`). Refusing mismatches and retaining stock is appropriate. SC6, tile dimensions, and hardware occupancy limits are implementation details, not workload detection.

### Challenge/load-level risks

1. **Exact scored-load split.** `_SMALL_T=(4,32)` selects the small Arm-A build; outside that range it selects main (`K:3806-3810`). With eight draft tokens per step, scored c=1/4/16/32 correspond to decode widths 8/32/128/256. The branch therefore exactly partitions the four scored load levels into two pairs. Its comment cites the kernel decode file's `b4` range, not a serving-wide study (`K:3597-3599`, `K:3638-3645`). This is legitimate-looking token-count dispatch mechanically, but the provenance and exact split make it a cleanup target under the new text (CLAIMED rule-risk judgment).
2. **Fitted stream-K tables.** `OKC_WGSA` and `OKC_WGSB` contain eight costs each, fitted on per-CTA phases at batch sizes 96-256, with reported gains at 32/128/256 (`K:1926-1929`, `P:2011-2014`). They are indexed by tokens per expert, not directly by request concurrency, which is a point in their favor. Nevertheless, no nearby-shape serving evidence or analytic justification is included. `OKC_WGSU=80` and `OKC_WGSUB=70` add more tuner provenance (`K:2610-2611`).
3. **Other shape thresholds.** `CHUNK_TOKENS=384`, `OKC_BIGM=64`, and the `p.M<=64` pacing branch are generic token-count mechanisms (`K:127`, `K:287`, `K:2110-2111`). They are less concerning because they do not name the judge and have chunk-boundary tests, but still need a smooth nearby-width benchmark.
4. **Self-test sizes are not an output-path special case.** `_FULL_SIZES`, `_LAYER_SIZES`, and isolation widths only choose admission-test inputs (`K:3600-3605`, `K:4081-4118`). They do not select answers by request or load. Their coverage and statistic are problematic for other reasons already described.
5. **No direct judge/request detection found.** MEASURED scan: no c=1/4/16/32 variable, request-content branch, fixed judge seed `1234`, output-length `220`, rescore/rung logic, or output cache. The `1234.5f` CUDA line is under constant-disabled `OKC_WGSX=0`, not the judge seed (`K:300`, `K:2539`).

**Conclusion:** there is no proven harness exploit, but there is enough load-shaped tuning with explicit board provenance to require cleanup/evidence before a scored run. Muse-specific does not automatically mean challenge-specific; the two should not be conflated.

## 5. Other models, GPUs, parallelism, and builds

| Case | MEASURED source/experiment result |
|---|---|
| Other models sharing these layers | A full pinned `srt/models`/`srt/speculative` search found only `models/muse_spark.py` instantiating `MuseSpark1xFp4Experts`; only that file imports it. Other models do not reach the new module. |
| Non-Marlin backend, including normal Blackwell auto selection | `process_weights_after_loading` calls `_process_weights_for_marlin` only when the resolved backend is Marlin (`muse_spark_nvfp4_moe.py:142-146`). The fast import/hook is not reached. Auto selects Marlin only on SM80-SM90 (`muse_spark_fp4_moe.py:55-61`). |
| CPU | CPU-only experiment: `prepare_layer(object(), group_size=16)` returned `None` with “needs an SM90 device”; no compiler ran. This does not make stock Muse CPU-compatible; it shows the patch does not add a new CPU crash in this direct guard path. |
| Simulated non-SM90 | With CUDA availability/capability monkeypatched to `(10,0)` and no GPU visible, both `_check_layer` and `prepare_layer` refused before shape access/build and returned stock/None. Actual hardware remains untested. |
| SM90/H100/H200 | The guard requires exactly capability `(9,0)` and fewer than 160 SMs (`K:3890-3896`). H200 has single-GPU qualification evidence; other SM90 devices have no performance/correctness run. Explicit Marlin on non-SM90 falls back instead of compiling `sm_90a`. |
| No compiler / unwritable cache on SM90 | A child nonzero exit is caught by `_prepare`, and `prepare_layer` returns None; `_GIVE_UP` makes later layers stock (`K:3689-3713`, `K:4136-4140`, `K:4180-4184`). Default-root eight-rank build passed in 154 s (MEASURED retained). A later non-root control with HOME `/nonexistent` exited with `PermissionError` rather than demonstrating universal fallback (`dev/kb/serving.md:251,261`). Import/watchdog-start errors remain outside the catch. |
| TP/EP variations | The guard requires 32 local experts, global experts >=64, contiguous local expert map, no expert TP, hidden/intermediate 4096, and top-8 (`K:3827-3873`). TP8/EP8 fits. EP1/2/4/16 local widths 256/128/64/16 refuse; any other configuration producing exactly 32 local experts could pass but is unqualified. Unsupported cases retain stock if stock itself supports them. |
| Concurrent extension builds | Names include CUDA source hash, complete define tuple, and architecture (`K:3292-3305`). PyTorch's build lock serializes cross-process compilation; the bounded child handles stale locks/timeouts. The real eight-rank racing build passed, so the intended case has evidence. In-process dictionaries and scratch are not generally thread-safe. |
| Concurrent forwards | `_SHARED` is one scratch set per device. Two-batch overlap, single-batch overlap, and PDMUX refuse at load; unreadable config also refuses (`K:3664-3677`). Other/future concurrent execution is not proven safe. CUDA-graph replay of the qualified sequential path is the only supported contract. |
| Mixed fast/stock ranks | Each rank chooses independently. BF16 partials still enter the stock all-reduce, so no layout mismatch was found, but full mixed-state serving is untested and the slowest rank controls layer time (CLAIMED performance consequence). |

## 6. Readable source and “the model stays the same model”

- **Routing/model math:** all eight stock routes enter each rank's route mask; nonlocal routes are left for their owning rank, and every local route participates in norm/weighted sum (`K:518-589`, `K:2973-3058`). No sparse/top-k attention or expert pruning was introduced.
- **Window and drafter:** untouched.
- **Norms:** pre-expert remains stock; post-expert is implemented with the guarded weight-first epsilon `1e-8`; all other norms remain stock. The FP64 self-test's weaknesses do not delete the norm.
- **Precision:** BF16 input/output and explicit completed-GEMM rounding are visible in source; FP8 KV is untouched. NVFP4 codes remain lossless; SC6 is admitted only when every scale byte is exactly recoverable, with generic PRMT/LUT fallback (`K:3313-3320`, `K:3398-3427`, `K:4132-4135`).
- **Parameter contract:** unresolved as detailed above. Initial names/shapes are stock; final registered state is not.
- **Payloads:** no encoded/compressed/precompiled payload was found. The offline-generated but readable CUDA is not itself an encoded payload. The short `_CHILD_SRC` launcher is also readable (`K:3680-3686`). Runtime-generated weight banks are permitted post-load repacks, not model replacements.
- **End-to-end identity:** source structure preserves the intended model, but actual stock token agreement, exactly-220 behavior, and all-load TTFT remain UNKNOWN until serving runs.

## 7. Ranked reduction and reshape plan

### 7.1 Cuts with no CUDA/C++ source-text change

The following simulations were run in memory against the applied module; each result parsed with `ast.parse`, and both `CUDA_SRC` and `CPP_SRC` were verified byte-identical (MEASURED). They were not applied to the frozen artifact.

| Rank / cut | Measured removal | Device code and requalification | Risk / tradeoff |
|---|---|---|---|
| **1. Remove challenge history and dead host code; strip six trailing spaces.** Includes dead packers/fallback dispatch, overwritten variants, unused constants, `ALT_SRCS`, and condensed receipts while preserving attribution/NOTICE. | **175 lines, 11,514 bytes**: 4,186 -> 4,011 lines; 221,711 -> 210,197 module bytes. | `CUDA_SRC`/`CPP_SRC` exactly unchanged, so no device-code change and no kernel GPU requalification should be needed. Re-run import, CPU guards, define-tuple equality, and packaging; a new patch md5 still needs normal release review. | Low. Does not fix monolith, fitted CUDA, weight lifecycle, or tests. `OKC_*` names inside CUDA remain. |
| **2. Fix scheduling to the validated defaults and delete the two internal env switches.** Keep the master kill-switch. | **7 additional module lines**, making **182 lines / 11,941 bytes** with rank 1; plus **5 added env lines** removed from the patch (187 added lines total). | Strings and default main/small define tuples are unchanged; no default-device-code change or GPU requalification. | Low-medium. Loses nondefault A/B/escape configurations, not measured default speed. Do this only after deciding the validated defaults are the product behavior. |
| **3. Add a weight-lifecycle contract.** Register nonpersistent buffers/Parameters or explicitly implement restore/reject behavior for updates; add a stale-bank guard and tests. | Adds rather than removes lines; exact size depends on the supported contract (UNKNOWN). | No kernel text change required. Needs CPU lifecycle tests and GPU graph/reload tests, not a new kernel numeric sweep if the bank bytes are unchanged. | Required for upstream compatibility (CLAIMED). Supporting hot reload costs complexity/memory; explicitly rejecting it is smaller but gives up that serving feature. |
| **4. Replace custom child build/watchdog with the standard JIT build/cache path.** | The current related regions touch **104 lines** (`K:3588-3596`, `K:3614-3621`, `K:3680-3754`, `K:4175-4186`). Net reduction of about 80 lines is **CLAIMED**, depending on wrapper shape. | CUDA text can remain exact, but compiler flags/cache/concurrency may change. Require build-race, no-compiler, non-root, startup, and one GPU smoke qualification even if the device source is unchanged. | Medium. Standard ownership/locking improves reviewability; removing the deadline/`os._exit` policy changes hang behavior and must be deliberate. |
| **5. Delete the production FP64 self-test without a replacement.** | **207 lines, 12,277 bytes**: 4,186 -> 3,979 lines; strings unchanged. | Device source unchanged, but **full real-weight/system requalification is still required** because previously rejected layers/ranks now run fast. Startup cost and false fallbacks decrease. | High safety loss. Not recommended as a standalone cleanup. Replace with exact cheap admission plus registered tests if possible; otherwise retain a redesigned gate. |

### 7.2 File moves with no intended kernel-code change

1. **Extract the raw CUDA into allowed `.cu/.cuh` files.** This removes about 3,058 content lines from the Python module and adds the same lines as real source, so net total reduction is approximately zero (MEASURED arithmetic, not a claim of a finished patch). After rank 1, the Python side is about 953 lines; each resulting file can satisfy the size guide.
2. **Split by responsibility, not arbitrary line chunks:** quant/scheme hook; weight packing/admission; thin Python runner; WGS device headers; cooperative host launcher. Keep `CUDA_SRC` content and compiler defines byte-equivalent during the move. File suffixes `.cu` and `.cuh` are explicitly allowed by `serving_api.json.rules.allowed_suffixes`.
3. **Qualification:** exact source-text comparison before/after, package-data check, clean build, eight-rank build race, and one GPU numeric smoke. If the standard JIT changes flags or wrappers, broaden this to full startup/operator qualification. Moving code alone does not make the total patch small or solve tuned behavior.

### 7.3 Cuts that change CUDA text and require GPU requalification

| Cut | Measured size effect | Required proof and risk |
|---|---|---|
| **Mechanical rename/cleanup of `OKC_*`, `okc::`, `okc_run`, M0d comments, and CUDA history.** | `OKC` occurs on 326 lines; net line reduction can be zero. | Device output should be equivalent, but source/cache keys change. First compile and compare device code; if not proven identical, rerun full numeric/determinism/soak qualification. Broad mechanical edits carry medium regression risk. |
| **Prune non-WGS/dead alternatives and fixed debug branches.** | Raw CUDA is 3,058 lines. CPU `cpp -P` over the actual define sets produced **1,777 lines** for PRMT+SC6 main/small, **1,767** for PRMT without SC6, and **1,771** for generic scale fallback. This suggests up to roughly **1,280** removable lines, but is not a safe delete count because macros are expanded and line mapping/fallback union matters. | Full H200 build, register/spill/occupancy checks, real-weight admission/numerics, both scale fallbacks, every decode width and chunk tail, queued-graph soak, and speed A/B. High risk in mbarrier/stream-K protocol code; intended speed is unchanged but compiler layout can change. |
| **Remove one scheduling variant or simplify fitted tables.** | Small direct line reduction for the variant because both share the same CUDA; table definitions themselves are only a few lines. | Full GPU and serving-load A/B. Small-T speed and stream-K balance losses are UNKNOWN; do not do this merely to chase line count. Removing the second build can reduce startup, but that benefit was not independently measured. |

### 7.4 Realistic target patch

**Full-feature reviewable shape (recommended destination):** after the measured host cleanup and a careful WGS-only prune, approximately **2,700 source lines** is arithmetically plausible: about 950 Python/integration lines plus 1,750-1,800 CUDA lines (MEASURED baseline arithmetic; actual safe prune is UNKNOWN). Use roughly 5-7 cohesive files, with no file above about 2,000 lines:

- 30-60 lines of model/quant hooks;
- 500-800 lines of packing, admission, and weight lifecycle;
- 100-200 lines of thin runner/JIT interface;
- 1,700-1,800 lines across two or three real CUDA headers/launcher files;
- upstream-only follow-up: approximately 300-500 lines of registered tests and a benchmark (CLAIMED estimate), since the challenge path cannot include their normal locations.

That is still a substantial kernel PR, but it is reviewable in the shape of the accepted structured PRs above. It preserves intended speed and generic safety only after requalification; it gives up the challenge-specific build/A-B machinery and dead alternatives.

**Much smaller first upstream patch:** a realistic first slice is approximately **1,200-1,800 lines including focused tests** (CLAIMED estimate, not a measured delete plan): one SM90 WGS path, one scheduling policy, PRMT/SC6 admission only with stock fallback for other scale bytes, deterministic merge and fused norm retained, no generic fast LUT path, no second scheduling build, and validation in CI rather than a large production FP64 harness. It gives up fast-path coverage for generic scale bytes, any small-T advantage of the alternate scheduling variant, and per-layer runtime admission; startup should improve, while exact speed cost is UNKNOWN. Reusing stock routing/finalize could shrink it further but gives up fusion performance, also unmeasured.

For the **scored** artifact, do not simply strip all safety to reach that size. First establish agreement on the frozen check, then choose the smallest design that preserves stock numerics, explicit parameter lifecycle, unsupported-path fallback, and reproducible tests. The upstream PR and challenge diff may need different validation packaging even when their device code is identical.

## Final determination

M0d passes the captured mechanical patch limits and contains a real, model-local optimization with guarded stock fallback. It does **not** currently meet the organizers' new merge-ready pull-request bar: the artifact is sprawling, carries explicit board/load tuning provenance, lacks CI tests and a weight-update contract, and installs a costly default-on custom build/admission framework with silent partial fallback. Those are architectural issues, not a 175-line cosmetic cleanup, hence **NEEDS RESHAPE**.

The **YES** to one unscored check is deliberately narrow. At c=16 it can provide real token-agreement evidence on a mixture of fast and stock layer/ranks. It cannot show full fast-path speed, all-load TTFT, or all-load 220-token compliance, and its logs must be read for fallback. It should not be converted into a scored submission without the reshape and fresh evidence for the exact new bytes.
