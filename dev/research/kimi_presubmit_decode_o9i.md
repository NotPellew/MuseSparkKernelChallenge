NEEDS FIX

## Issues

### BLOCKER — fallback prepare can exceed the 300 s limit on a slow node

**Location:** `problems/decode_layer/cand_o9i_frozen.py:9921-9922`, `:9987-9994`, `:11429-11450`, `:11527-11530`.

**What is wrong.** `_build_ok` tests only elapsed time *before* an optional build starts. It does not reserve that build's duration, the later unconditional MoE and LSK build attempts, or the a9/warm-up work. The two combined builds and the separate C1/SL fallback builds are unguarded. After a late combined-build failure, several separate builds can therefore chain across the 185 s cutoff; MoE and LSK run afterward at `:11449-11450`. The 280 s a9 guard is too late to repair this, and `_warm_plans` has no deadline.

**Confirmation.** I replayed the exact prepare ordering with the slow-judge-node measurements already in the supplied status JSON. O9-11 measured CSL2 45.2 s and SWV 39.5 s; O9-10 measured separate C1 41.9, SL 37.9, SL2 39.1, WV8 37.5, WV9 37.2, MoE 49.8, and LSK 21.9 s. A failed combined build is allowed to fail late (for example at compilation/link completion), so its full attempted-build time must be budgeted.

| Scenario, using those slow-node times | Last optional build admitted | Elapsed before a9/warm-up |
|---|---:|---:|
| Normal combined path, 1.00x | LT starts at 156.4 s | 170.2 s |
| Late SWV failure, 1.12x | WV9 starts at 179.3 s (<185) | **301.3 s** |
| Both combined fail late, 1.12x | SL2 starts at 184.2 s (<185) | **308.3 s** |
| Late SWV failure, 1.15x | WV9 starts at 184.1 s (<185) | **309.4 s** |

The failure rows already exceed 300 s **before** the a9 gate and warm-up; LT is skipped in these cases. For the 1.15x SWV case, the exact cumulative times are 52.0 s after CSL2, 97.4 after the failed SWV attempt, 141.0 after separate SL, 184.1 after WV8, 226.9 after WV9, 284.2 after MoE, and 309.4 after LSK. The normal O9-11 path is safe (184.4 s measured, approximately 212 s at a simple 1.15x scaling), but the required slow-node fallback margin is not guaranteed.

**Fix.** Budget against a conservative internal deadline using `elapsed + expected_build_duration + remaining_mandatory_reserve`, and apply it to every combined and separate fallback build, not only the current optional calls. On a late failure, drop optional attention routes rather than unconditionally building all five separate modules; also bound or account for `_warm_plans`. Re-test late-failure injection at 1.12x and 1.15x timing, then run an exact-file judge check after the change.

No other BLOCKER, MAJOR, or MINOR issue was found in the completed checks below.

## Scope and provenance

- Reviewed `problems/decode_layer/cand_o9i_frozen.py` against `cand_o8a_frozen.py`. MD5 is `4e054ab0fa4263534e40d48b7f7b4ba5`; SHA-256 is `9442fabfc4d475db844839738ab174c4e58c34813d86e45b7c791d4ae84eb1cb`.
- The pinned copy `h200/candidates/decode_layer/round9/13_cand_o9i_frozen_wv9_prep_UNCHECKED.py` has the same SHA-256. Offline computation of `sha256(problem || NUL || team || bytes)` gives `0c48fe004d699f106873cb28dd231e16871b9ee670ce74a7c0b03bb4fe542e94`, exactly the content hash in O9-11's status JSON: **MATCH** for job `0ce7724fd4824463`.
- The supplied H200 result is 13/13 at 1.7146x [1.689, 1.740], prepare 184.392 s. Its log proves the two combined modules, all eight a9 routes, and the three T256 cuBLASLt routes ran. I did not invoke `okc` and did not read any `PRESUBMIT_*opus*` file.
- The direct diff is 3,883 insertions/95 deletions by Git's similarity accounting. Existing top-level definitions changed only in attention/GEMM dispatch, plan formatting/fallback, prepare, and the prepare guard. The inherited MoE, LSK, boundary, C1, and SL source strings are byte-identical to o8a.
- `_WV9_CU` and `_WV9_DECL` are byte-identical to `problems/attention_decode/cand_r9_frozen_b.py`; the embedded WV9 source SHA-256 is `658d274a912a2d9cc04bd1f12b705f172e631ea9b4195947e9714bfd93c811c9`. Thus the previously reviewed cp.async/mbarrier/WGMMA pipeline is the same code. WV8 differs from the attention r8 source only by adding the variant-3 instantiation.

## Rules, precision, freshness, and cuBLASLt

- **The dlsym-based cuBLASLt module is within the stated rules.** `_LT_SRC` uses `dlopen`/`dlsym` to obtain ordinary cuBLASLt entry points (`cand_o9i_frozen.py:10014-10033`). It does not patch code, change protections, edit another loaded module, access harness state, start a process, or use the network. Its custom host module is built with `load_inline` at `:10157-10173`; loading the system cuBLASLt is not module tampering.
- Timed LT dispatch at `:10177-10189` allocates a fresh BF16 output and enqueues `cublasLtMatmul` on the current stream (`:10134-10146`). Descriptors are cached only by `(M,N,K)` at `:10040-10058`; algorithm blobs and the 32 MB workspace are prepare-created scratch, not cached outputs. Exact shape guards at `:10181-10186` keep nearby non-256 rows on the original cuBLAS choice. The H200-only algorithms are checked against `F.linear` in prepare at `:11308-11351`.
- The a9 route depends on config, token/batch/q_len, page-table shape, device geometry, and compiled config only (`:8552-8588`, `:9884-9890`). There is no input-value host branch, input-derived cache, `.item()`, `.cpu()`, tensor print, or host synchronization in the timed path. The debug synchronize in `_layer` is prepare-check-only because frozen timed state has no `dbg`.
- WV8/WV9 allocate fresh q8/output/FP32 partial workspaces on each call (`:8615-8642`, `:9893-9916`). SL2 does the same when split (`:8591-8612`). No result or input-derived tensor is retained between calls.
- New attention paths retain BF16 QKV/gate/output, FP8 K/V, queries at E4M3 or finer (FP16 in SL/SL2, E4M3 in WV8/WV9), and FP32 attention partials/softmax accumulation. No weight is stored wider or at a new reduced precision. The inherited BF16 norm-weight handling and lossless MoE repacking are unchanged. Full layers attend the whole context; sliding layers retain the complete 2,048-token window. No sparse/top-k key route was added.
- No timing patch, reference import, harness/frame access, or process/network code in the timed path was found; native compilation is through prepare-time `load_inline`. No production GLOBALTIMER/CLOCK64 instruction appeared in the audited SASS. Timing/tuning code is prepare-only and frozen off.

## Combined-build equivalence

- Source-local macro scanning found no conflicting cross-source `#define`. C1/SL2 duplicate `DEVI` and `NEG_INF` definitions are identical; WV8/WV9 duplicate `WDEV` and `WNEG_INF` definitions are identical. Kernel namespaces are disjoint (`c1`, `sl`, `wv8`, `wv9`), and SL v1 and SL2 are never combined.
- I byte-checked all ten source/declaration strings used by the existing sm_90a comparison binaries against the frozen file, then independently reran the SASS/resource comparison. All 21 combined-module kernels are instruction- and resource-identical to their separate builds. All seven C1 kernels are also identical between sm_90 and sm_90a: **28 comparisons, 0 differences**.

## PDL and sm_90/sm_90a SASS

All native PDL-launched kernels were cross-compiled with CUDA 13.4 and inspected. Automated opcode/load-order assertions reported **0 errors**:

- **LSK and boundaries:** all 11 kernels (8 LSK + 3 boundary) on each of sm_90 and sm_90a. Every LSK variant has two wait sites; only packed-weight `LDG.E.NA.128.CONSTANT` loads occur between them, and coherent activation loads follow the mode-1 wait. This covers the T16/T32 unpooler mode 1. The FFN boundary has exactly six pre-wait vector loads (alpha/beta/post-/next-norm weights); unpooler output and `s1` load after `ACQBULK`. Attention boundary and row norm likewise load only static weights/coefficients early.
- **MoE:** all 14 exact frozen GEMM variants plus PDL `moe_combine<true>` on each architecture. Pre-wait loads are limited to completed routing IDs/top-k weights and static expert-weight prologues. Activations, intermediate, and `y` are after the wait. Non-PDL combine is separate; no mega variant is emitted.
- **SL/SL2:** all seven sm_90a SL/SL2 instantiations plus the SL2 merge. Pre-wait accesses are input metadata/scales/page-table entries and input K/V `LDGSTS`; QKV predecessor data is after the wait. SL2 rejects PDL when `ncl > 1` at `:7467`.
- **Merges:** SL2, WV8, and WV9 merges read only sequence/scale inputs and QKV gate rows before `ACQBULK`. Their `ws/wsl` partial loads are strong-GPU loads after it. The main WV8/WV9 kernels are not PDL-launched, and multi-cluster SL2 is not PDL-launched, so the earlier QKV GEMM is complete before any merge can start. The early gate reads are therefore safe.
- The LSK and MoE instruction streams are identical between sm_90 and sm_90a; both architectures also passed the audit independently.

## Dynamic validation

- **Official local suite: 13/13 PASS, eager and graph.** This includes the 1,048,576-token full context, long sliding contexts, outliers, mixed spread, and non-unit KV scale. The exact combined modules were used (`c1 is sl2` and `sl is wv8 is wv9`), and all eight a9 gates passed.
- **Judge-like replay matrix: 0/680 bad across 31 graphs.** Each case was captured once; every replay copied a newly seeded input into the static tensors, negated a 256 MiB buffer immediately before replay, synchronized, and ran full `reference.check_implementation` on that replay's outputs. Twenty replays per graph covered T = 1, 8, 16, 17, 24, 32, 33, 64, 128, 136, 200, 256, and 264 in both full and sliding modes, plus T8 decode in both modes. Forty replays per graph covered B1/B16/B32 full verify with `ctx=20000, spread=mixed`, whose 80K maximum-page shape really routes to WV9. Route assertions passed for every SL2/WV8/WV9 route; nearby shapes exercised FA3 and non-LT fallbacks.
- **cuBLASLt graph replay: 0/20 bad, worst relative error 0.** The exact dlsym host module and shared 32 MB workspace were captured once on sm_120 using its local heuristic algorithm. Every replay used fresh BF16 input, cold L2, and an `F.linear` check; outputs were bit-equal.
- **Separate-build fallback: 12/12 PASS.** With only the two combined `load_inline` calls forced to fail, all five separate attention modules built and all eight a9 self-checks passed. All 12 scored shapes passed eager and fresh-input graph checks with their expected separate-build routes.
- **Zero-budget fallback: 12/12 PASS.** With both combined calls forced to fail and `PREP_BUILD_BUDGET_S=0`, separate C1/SL loaded, SL2/WV8/WV9 were skipped, and every a9 route was dropped. All 12 scored shapes passed on the remaining board routes. This confirms the safe degradation needed for late prepare-budget decisions.

## Coverage limits

Local execution uses the RTX 5070 Ti (sm_120) through `dev/gpurun` and `.venv-judge/bin/python`. WV8/WV9 use their emulation builds locally: native WGMMA execution and native multi-stage behavior cannot be exercised on this card. The exact sm_90a SASS and the supplied passing H200 judge run cover the native production kernels at the scored shapes. H200 nearby-shape performance is not inferred from local results. The frozen H200 cuBLASLt attribute IDs are rejected on sm_120 by design; the local LT test uses a local heuristic algorithm, while the actual frozen H200 algorithms are covered by the supplied judge check.
