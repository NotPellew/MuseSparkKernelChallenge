# Pre-submit correctness review: decode np2b

**Verdict: CLEAN WITH NITS** for the specified H200/sm_90a workload and ordered CUDA-graph replay. No new arithmetic, synchronization, uninitialized-output, precision, or gaming blocker found in the np1b → np2b delta. The nits below qualify the prepare/fallback claims and portability; this is not certification of arbitrary concurrent use or non-default-stream preparation.

Reviewed 2026-10-28. Candidate: `problems/decode_layer/rebase/cand_vj_np2b.py`, MD5 **37a338910e963c3c0c5640f288f0051c**, SHA-256 `a9b75cccf21ff43ddbfbc0cf0d822d1f43871098b775de254970c8b471b57131`. Baseline: `cand_vj_np1b.py`, MD5 **5e530be356b7a493b1953cf029dce453**. Both hashes independently checked.

Unless otherwise qualified, `C:line` means the candidate above; `V:line` means `/home/yannic/okc_ext/muse-bf16-proj/submission.py`. External checkout HEAD is `86aff75e6aca72511bf9b41b6dc190bf1e763373`; its submission SHA-256 is `111630ff363e5988ca57f28434a2e1a7e9c1d524079c64727b52c6aa287dcb44`.

Scope: read the requested review guide, root and decode TASK/AGENTS files, decode reference, baseline precision boundary, and `dev/kb/infra.md`. Compared source as data, read the relevant Python/CUDA/C++ paths, checked NVIDIA's published PTX semantics, and ran independent CPU-only integer/address checks. **No candidate import/execution, external-repository code execution, compilation, GPU work, or okc command.** Only this report was written. The previously reviewed np1b implementation is the inherited baseline, not a fresh full audit of its approximately 14,300 lines.

## Nonblocking findings and qualifications

1. **The 150-second limit is an admission cutoff, not a bounded prepare deadline.** `C:12726–12728` checks elapsed time once before entering v18 preparation. `C:15555–15558` waits for all futures without a timeout, including the executor's shutdown wait. Self-check and warm-up also have no remaining-budget check (`C:12740–12764`). The clock starts at `C:13778`, after initial weight preparation, rather than at function entry. A build admitted at 149 seconds can therefore continue past the task's 300-second prepare cap. This does not change computed results and the saved run finished well within the cap, but “behind a 150 s deadline” must not imply cancellation or a proven upper bound. Fix direction: describe it consistently as an admission cutoff; if a hard bound is required, design that separately rather than assuming a timed future wait cancels compilation.

2. **“Any failure → np1b” overstates the fallback coverage.** Build/load exceptions disable v18 (`C:12730–12739`); caught numerical-test exceptions or excessive/NaN relative error disable the affected layer (`C:12743–12758`). However, generator/input allocation, the final synchronization, and `_np_warm` are outside those catches (`C:12741`, `C:12747`, `C:12759–12761`). Runtime launch failures raise rather than switch backend (`C:14633–14634`, `C:15006–15007`, `C:15199–15200`, `C:15502–15503`). A declined route returning `None` goes to **SGLang BF16 GEMM**, not to np1b's FP32-output dense path (`C:15579` versus `C:12778–12783`). These are reasonable distinctions, especially for potentially sticky CUDA errors, but the guide's blanket statement at `NOTES_np1b_np2.md:22–23` should be narrowed. If recoverable post-build warm-up errors are intended to fall back, that path needs an explicit guard.

3. **The trimmed prepare drops v18's pre-worker synchronization.** Original v18 synchronizes at `V:6538` before submitting worker jobs. New glue selects the device but does not propagate the caller's stream or wait on it before the jobs (`C:15547–15558`), while the caller has just enqueued cloned weights (`C:12732–12733`). Default-stream preparation has the expected ordering. If preparation is invoked on a non-default stream, worker-side packing can instead race those clones; the final synchronize at `C:15559` only waits after the fact. The self-check is useful detection, not a stream-ordering proof. This is an upstream portability concern, not a reproduced judge-path failure. Cheapest repair: restore `torch.cuda.synchronize(device)` before submitting jobs, or explicitly establish the producer-to-worker stream dependency. PyTorch documents the need to order operations across different streams in its [CUDA stream semantics](https://docs.pytorch.org/docs/2.14/notes/cuda.html#cuda-streams). Non-default-stream prepare was not exercised in this review.

## 1. Exact np1b → np2b change boundary

An independent line-sequence comparison found exactly these 10 changed ranges, with no other changes:

| np2b lines | Change |
|---|---|
| 5–6 | Candidate/provenance header |
| 211–237 | v18 provenance and complete MIT notice |
| 5226 | Attention extension-name prefix |
| 9028 | MoE extension-name prefix |
| 11692 | Existing BF16 extension-name prefix |
| 12705–12766 | v18 admission, per-layer check, call helpers |
| 12776–12777 | o/unpooler dispatch |
| 13878 | Prepare hook |
| 14234–14235 | qkv dispatch in the fused-attention branch |
| 14395–15583 | Appended v18 section, imports and glue |

The comparison contains **10 non-equal opcodes** in total.

No original kernel source changed. In particular, np1b's global proxy-fence calls remain at `C:7961`, `C:8018`, `C:8080`, `C:8134`, and the zero-job early return remains at `C:8315`. Appended function/class/assignment names do not collide with pre-existing bindings. The new qkv route applies only inside `agent_attn`; the existing FA3 fallback qkv projection at `C:14253` remains unchanged.

## 2. MIT source identity and notice

**PASS, with the precise meaning of byte identity:** 37 of the 41 retained top-level definitions have exactly identical source text. The other four assignments replace `_zsrc("...")` with readable raw string literals; their **decoded CUDA/C++ bytes are identical**, not their Python assignment spelling. I independently parsed both files and decoded only the four literal base64/zlib payloads with standard-library functions. I did not execute `_zsrc`, the external expander, or any other third-party code.

| Definition | Candidate lines | External source line | Bytes | SHA-256 of identical decoded payload |
|---|---|---|---:|---|
| `OLAYER_CUDA` | 14433–14572 | 1547 | 6864 | `b3c7b0666d0de587a3fd87633d1bc3b675a38277ac88442d442f26512c0dc171` |
| `tt_lt__LT_CPP` | 14664–14942 | 2314 | 12477 | `8b47136b8cfbaf5dc634084a70147edb63078961b4b70aedaea754e8160c7e60` |
| `tt_v10_tune_RL_CUDA` | 15015–15157 | 3050 | 6973 | `db0613648b51f3393825eab1953332014192657c86069ac7e47b7eecb7f7e9a3` |
| `tt_v14_qkv_QKVBIG_CUDA` | 15208–15464 | 4576 | 13445 | `8d4272dde4eaba0e8b91647bf066f10048e063d93589cbdad4b81f07cc1a068d` |

The 41 comprise `Weights` (1), olayer (12), cuBLASLt (11), v10 tune (7), and qkvbig (10). Comparison covered their host functions, source builders, configuration tables, version constant, and state definitions, not just CUDA strings. The subsequent filtering of the Lt table at `C:15538–15539` is separately identified new glue. Generated-source builders and their compile flags are text-identical; binary/SASS equivalence was not regenerated here.

After removing the Python comment prefixes, `C:217–237` equals the external `LICENSE` in full, including copyright, permission condition, and warranty text. The source URL/commit and modification boundary are identified at `C:212–215` and `C:14397–14419`. The MIT notice is adequate for this copied portion; the surrounding original attribution is retained.

## 3. Dispatch, version pin, self-check, and fallbacks

For supported, aligned, contiguous BF16 inputs on the intended H200, the selected routes reproduce v18's effective choices:

| Layer / T | np2b route | Original v18 selection evidence |
|---|---|---|
| qkv / 128 | `qb_kernel<64,36,128,3,8,539,5,false>` | `V:4617–4618`, `V:4664–4670` |
| qkv / 256 | Pinned Lt descriptor | `V:2684–2689` |
| o / 65–224 | `ol_projection`, BN rounded up to 8 | `V:2620–2643`, `V:1633–1644` |
| o / 256 | `rl_early_projection<256,64,5,7,1,1,1>` | `V:3763–3783`, `V:3802–3814` |
| unpooler / 128 | Pinned Lt descriptor | `V:2674–2678` |
| unpooler / 256 | Pinned Lt descriptor | `V:4690–4696` |
| Other T in 65–256 | SGLang GEMM | Remaining wrappers decline; `V:2610–2612` |

The wrapper families added after v15 claim only other layers or smaller token counts (`V:5707–5734`, `V:6493–6512`, `V:7166–7191`). `prepare_wide2` only enables qkv-128 and pooler-128/256 (`V:812–824`), so it does not conceal another ordinary nearby route for these three layers.

**When qb declines:** `C:15526–15534` returns `None` for unsupported shape/device/dtype/contiguity/alignment or absent routes. The glue then calls SGLang using the stored original BF16 weight (`C:15579`). Full v18 would first try its older qkv kernel, then wide2 (`V:4664–4670`, `V:2620–2643`). This intentional dispatch difference is disclosed at `C:14417–14418`; it is mathematically safe, but prevents an unconditional claim of identical fallback behavior. A qb launch error is an exception, not a decline.

The Lt table retains exactly `(128, unpooler)`, `(256, unpooler)`, `(256, qkv_gate)`. The version must equal **130101** (`C:14952`, `C:14981–14982`); another version returns an empty configuration table and falls back. Restoration checks all nine fields against metadata, validates the algorithm and workspace, and warms the plan before admitting it (`C:14828–14837`, `C:14983–14994`). Missing library/build errors are caught by outer preparation. No runtime algorithm search is called.

The self-check uses fresh synthetic BF16 activations from a private generator, the supplied weights, and FP64 products at T = 65, 100, 128, 129, 200, 256 (`C:12741–12758`). Every test must have relative L2 < 0.01 to enable that layer. NaN comparisons fail admission. A rejected layer takes np1b through `_np2_v18_use`; admission is independent per layer. This is a useful smoke test, not exhaustive nearby/held-out validation or the decode reference's row-wise/routing check. It does not import or inspect the judge reference. The logged `worst` value is diagnostic only and is not the admission predicate.

## 4. Custom-kernel protocol and initialization review

Normative checks used: PTX distinguishes `st.async`'s **generic** proxy from bulk-copy/WGMMA's async proxy; completion waits and cluster synchronization must be analyzed accordingly. Cluster-barrier `.aligned` applies per warp, while WGMMA `.aligned` applies per warpgroup. Ordered stream tasks and graph dependencies provide API synchronization across kernel boundaries. See NVIDIA's [st.async](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-st-async), [cluster barrier](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-barrier-cluster), [WGMMA wait](https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-instructions-wgmma-wait-group), and [memory synchronization](https://docs.nvidia.com/cuda/parallel-thread-execution/#memory-synchronization) sections. Conclusions below follow the actual active configurations, not sanitizer success or favorable SASS scheduling.

### qb_kernel: PASS on enabled route

- The active configuration is fixed by `C:15506–15508`. It has one 128-thread consumer warpgroup and 128 producer-role threads, of which thread 128 issues copies. LR = NR = 64, so the generic shared-memory pad-zero branch is **inactive**. It is not a required publication path for this route.
- Every stage initializes its full barrier to 1 and empty barrier to 4; initialization publication and CTA joins precede use (`C:15271–15286`). Each load expects 24,576 bytes and issues matching weight/activation transfers (`C:15263–15269`). Consumers wait on full with matching phase (`C:15307–15309`). PIPE 539 retains two outstanding WGMMA groups, so `done = i - 2`; four consumer warp leaders release the matching empty phase only after that group's completion (`C:15328–15338`). The producer waits before reuse (`C:15291`). There are no generic LDS reads of these operand stages before refill.
- K tiles are partitioned into `[0,42)`, `[42,85)`, `[85,128)` and cover all 8192 BF16 columns once. Accumulators start at zero (`C:15300–15304`); the final wait drains the tail (`C:15341`). All WGMMA instructions remain uniform across the consumer warpgroup.
- Reduction uses a real three-CTA cluster launch (`C:15455–15459`), not a grid of occupancy-sized polling blocks. All CTAs initialize their receive barriers and arrive at the cluster barrier before remote stores. Producer and consumer waits are at different instructions but each warp follows a uniform path (`C:15288–15297`, `C:15362`); this does not violate cluster-barrier alignment.
- Remote `st.async` writes go to distinct per-sender slots and signal the destination's barrier (`C:15223–15224`, `C:15364–15369`). Independently enumerating the live integer indices gave expected receive byte counts **24576 / 20480 / 20480**. Every subsequently read remote float4 slot has exactly one writer, and all addresses fit the allocated receive area. The local contribution comes directly from initialized registers (`C:15371–15377`). Each receiving CTA waits for all its inbound stores before finishing, protecting the lifetime of its remotely written storage; there are no remote reads of a peer's epilogue buffer.
- RED5 drains WGMMA and synchronizes the 128 consumers before stmatrix reuse, then synchronizes before vector loads (`C:15341`, `C:15385–15396`). The reused operand area and reduction receive area are disjoint. CPU enumeration of vector output indices covered **294912 = 128 × 2304** BF16 elements exactly once, with no holes or overlaps.

### ol_projection and rl_early_projection: PASS

- Active olayer choices use BN = ceil(T/8)×8, PIPE=3, PACK=1, TW=1 (`C:14615–14618`, `C:14659–14661`); rl uses `(256,64,5,7,1,1,1)` (`C:15188`). The packed weights are lossless permutations/XOR swizzles, not lower precision (`C:14607–14610`, `C:15010–15013`).
- Full/empty barriers, byte expectations and initialization fences appear at `C:14466–14490` and `C:15048–15075`. The active rl PIPE=7 performs its CTA initialization join **before** the initial loads; consumers then wait for full. No uninitialized-barrier read is required by that early-start arrangement.
- Consumer stage reads are WGMMA only. A one-group lag is matched by `done=i-1` before empty release (`C:14509–14517`, `C:15094–15102`). Hence the MoE generic-LDS-before-TMA-refill WAR issue does not apply. The builder also rejects multiple consumer warpgroups without a producer (`C:14596–14600`, `C:15176`); prepare-only olayer configurations were checked for this distinction.
- Both kernels drain WGMMA, synchronize consumers, write a stmatrix epilogue, then reach a common CTA join before vector loads/stores (`C:14520–14536`, `C:15105–15121`). **The guide's “ol_projection direct global stores” description is inaccurate** (`NOTES_np1b_np2.md:113`): olayer also reuses shared memory for the epilogue, and that reuse is synchronized.
- Accumulators are initialized (`C:14493–14495`, `C:15078–15080`); maps cover the full K=1024 extent, and output stores mask padded token rows. Independent vector-index enumeration covered every valid output exactly once for every olayer T=65…224. rl has the same complete vector-store geometry at T=256. No inter-CTA waits occur in these two kernels.

**Global generic-write → async-read check:** the new kernels do not write an intermediate global tensor and TMA-read it again within the same launch. Their TMA inputs are prepared BF16 weights or activations from an earlier ordered kernel. Global output stores become a later kernel's input across that boundary. `_pdl(T)` is false above 32 (`C:294–298`), so the new T=65…256 path does not weaken that ordering through programmatic launch overlap. The inherited same-kernel MoE handoffs still have K6 fences. No new fence removal/composition assumption is needed here.

## 5. State, graph replay, and precision

Each custom route allocates a fresh output tensor per Python call (`C:14631`, `C:15196`, `C:15497`), and Lt does likewise (`C:15004`). None returns a prepare-time result or writes into a saved output cache. In a captured graph, addresses are naturally reused on replay, but the captured kernels recompute the full output from the current activation contents. The dense wrapper only adds a `[1,T,N]` view (`C:12777`); boundary consumers promote loaded values to FP32 (`C:13174–13193`, `C:13435–13460`).

The custom kernels keep no inter-call global counters or scratch. Shared barriers are initialized on every launch. Lt retains immutable plans/weights plus a 128 MiB workspace (`C:14726–14733`, `C:14960–14964`); `run` supplies alpha=1 and beta=0 and uses the current stream (`C:14920–14926`). Prior output contents are not an input. Ordered calls/replays may reuse workspace. Concurrent graphs sharing the same state/workspace are not qualified by this review; no such concurrency follows from the specified judge replay model.

New arithmetic uses BF16 operands and FP32 WGMMA accumulation (`C:14585–14586`, `C:15167`, `C:15206`), FP32 qkv reduction, and BF16 output conversion. Lt requests `CUBLAS_COMPUTE_32F` with BF16 layouts, rejects non-FP32 accumulator flags and TF32, and restricts split reduction to compute precision (`C:14752–14773`, `C:14806–14818`). All persistent weight copies/reorders preserve BF16. These dense-output boundaries match the baseline GEMM use (`problems/decode_layer/baseline.py:144–145`, `:275`, `:312–318`, `:337–345`). The decode reference intentionally computes more accurate FP32/FP64 comparison values (`reference.py:361`, `:447–478`); that does not make a BF16 baseline-compatible boundary a precision violation.

All new untimed computation uses weights or independently generated synthetic activations: compilation, descriptor preparation, lossless packing, smoke tests and warm-up (`C:12722–12764`, `C:14159–14172`, `C:15542–15560`). Real request-dependent projections remain in `kernel_fn`'s captured launches. No new runtime host synchronization, input-value branch, reference import, harness access, output replay, or timing manipulation was found.

## 6. Human review / gaming assessment and evidence boundary

The appended code is readable source with explicit provenance and removal rationale. Raw embedded CUDA/C++ is ordinary extension source, not an executable compressed blob. The shapes/architecture/version/alignment checks select valid algorithms; they do not recognize judge seeds or values. `q_time`/stamp code is retained from upstream but guarded by the compile-time PROFILE parameter, which is false in the prepared route (`C:15466`, `C:15471`, `C:15519`); it does not time or skip work in the live kernel. Unused Lt search methods remain in the verbatim C++ string, but preparation calls `restore`, not `enumerate` or `expand`.

Exact-shape qkv/Lt choices have a full computation fallback on nearby T, while olayer handles the interval 65–224. Nothing in the reviewed delta deliberately corrupts or skips nearby cases. This is a correctness/integrity finding, not a measurement of nearby performance or a prediction of the organizers' final decision.

The saved JSON for `11b90b2da50a42df` reports **13/13, 2.0987423196×**, and its log reports all three layers enabled with worst relative errors about 1.7e-3 and total prepare about 97.2 seconds (guide rounds overall prepare to 97.3). I read those existing artifacts; I did not reproduce the run. Likewise, the guide's sanitizer, SASS, equivalence, and changing-input soak results are supporting reported evidence, not tests performed in this review. Source identity and the CPU address checks above were independently performed here.
