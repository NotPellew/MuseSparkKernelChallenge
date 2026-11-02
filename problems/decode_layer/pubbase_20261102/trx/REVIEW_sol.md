# Quick pre-check review: BLOCKED

Reviewed 2026-11-02 11:15:01 UTC (`date -u`). Reviewer: Sol, OpenAI; builder: Opus, Anthropic. This is the one G3 review for an **okc CHECK**, not a submit review.

Target: `cand_trx_p.py`, **md5 fe8f62f2a77fd5fdcea1367f3ebad804**. MEASURED: hash matched before review and immediately before writing this report. All candidate line references below refer to that exact file.

Scope: source review and CPU-only checks. Read root and decode TASK/AGENTS rules; traced effective Python definitions, prepare wrappers, backend dispatch, and the WGS CUDA source. No candidate import, okc, git, GPU execution, box access, installs, or child agents. Only this report was written in the repo. The host-only C++ extraction used a temporary directory outside the repo, removed on completion. The builder audit was read after the relevant source inspection and was not treated as proof.

## Blockers

### B1 — WGS cannot safely handle an empty local route set

**Locations:** `cand_trx_p.py:6294-6304` (`wgs_stage_at` / `wgs_range`), `:5900-5902` (`wgs_split`), and the newly widened dispatch at `:13256-13266`.

**Trigger:** A valid token set has no routes to this EP rank, so all local ids are -1. P1 now runs WGS even at T=1..16. This is a normal serving possibility; the layer must produce a zero local expert contribution and complete normally.

**Source finding:** Routing writes no `S.jC` entries when every expert count is zero (`:4503-4522`). `wgs_prefix(S, 0)` sets both totals and prefix[0] to zero, but `wgs_range` still calls `wgs_stage_at(S, 0, ...)`. That helper reads unwritten `S.jC[0]` at `:6298`, passes it to `wgs_cost`, and can perform an invalid shift or division. Separately, even if empty ranges are returned as [0,0), both producers and the consumer call `wgs_split(...,0,0)` (`:5912`, `:5946`, `:6257-6259`), whose expression `((g1 - 1) >> 4) << 4` left-shifts a negative value in C++17. Merely guarding the job lookup leaves this second defect.

**MEASURED CPU proof:** Extracted the actual helper bodies without importing the candidate. Replacing only the job-count array access with an instrumented read detected `read of unwritten S.jC[0] with nj=0` (test exit 7). An independent call to the unchanged `wgs_split(0,0,0)`, compiled with `g++ -std=c++17 -O0 -fsanitize=undefined -fno-sanitize-recover=all`, exited 1 with `runtime error: left shift of negative value -1`. These are host/source proofs, not GPU failure measurements.

**Concrete fix:** Return `g0 = g1 = 0` from `wgs_range` before any job lookup when `nj == 0` (or equivalently guard `wgs_stage_at`); also return `g0` from `wgs_split` before its arithmetic when `g1 <= g0`. Keep all required producer/consumer joins, the grid barrier, counter cleanup, and final output stores: do not early-return the whole kernel. The empty-route final pass must still write zero local MoE output. Regenerate the candidate and review the new hash.

### B2 — WGS generic-global writes are not published to the async proxy

**Locations:** `cand_trx_p.py:6011-6019` (xA stores/publication), `:6043-6044` (xB stores), `:6090-6094` and `:6136-6144` (both xB publication paths), `:5957-5969` (acquire waits followed by async global reads).

**Trigger:** Any nonempty WGS call, including the newly enabled T=1..16 calls. The kernel writes xA/xB through generic global stores, then reads those same locations with `cp.async.bulk.shared::cluster.global` in the same launch.

**Source finding:** There is no `fence.proxy.async.global` (or all-state-space `fence.proxy.async`) anywhere in `MOE_CUDA_SRC`. The xA and xB readiness counters use generic release/acquire operations and barriers, but those do not supply the required generic-to-async proxy ordering. The shared-state-space proxy fences elsewhere in this source do not cover xA/xB global storage. The bulk copy's completion ordering cannot retroactively publish its source data. Consequently fresh xA/xB data is not guaranteed visible to the async reads; stale activations and incorrect results are permitted by the memory model. This defect is inherited, but P1 expands its execution to every small-T call.

The [NVIDIA PTX ISA, Async Proxy section](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-data-movement-async-proxy) specifies that accesses to the same location through the generic and async proxies require a cross-proxy fence; [fence.proxy semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar) restrict a state-space-specific fence to that state space.

**Concrete fix:** Establish explicit global generic-to-async publication for every xA writer and for both xB writer/publication paths, with `fence.proxy.async.global` before readiness publication and the existing coordinating barriers retained. Also fence in the x producer after the corresponding acquire waits and before the bulk global read. Cover both direct-unit and split-unit finishing paths. Recheck the changed source/hash. A later replay soak is still required before a submit; its deferral does not repair missing source ordering. No GPU failure rate is claimed here.

## Other source/CPU results

- **MEASURED CPU:** Replayed the generator's literal edit list in memory, checked each anchor occurs once, and reproduced the target byte-for-byte: nine edit groups. Python AST parsing passed. All 19 string literals larger than 1,000 bytes, including the CUDA source payloads and alternate MoE source, are unchanged from `cand_trx_orig.py`. No unexplained diff was found; the widened WGS dispatch exposes B1/B2.
- **MEASURED CPU plus source trace:** With the frozen constants `NP_ONE_LAYOUT=True`, `NP_AG_TAIL=False`, PRMT-accepted states select only WGS main/b4; rejected states route runtime expert work to Marlin. Interleaving two mocked layer states across T=1..512 twice retained their own suffixes and extension caches. The old global MoE singletons are used for compile prewarming, not active expert execution. `_ma_prepare` returns before building other agent layouts, and the unused repacks are gated off. Placeholder pointers are assigned by `okc_run` but not dereferenced by the active WGS kernel. No additional layout blocker was found.
- **MEASURED CPU model:** 2,042 valid nonempty small-T route histograms at T=1..16 passed cost-index, partition/reorder coverage, and split-K owner checks at grid 132; maximum sampled job count was 21. Positive job sizes use valid entries of the eight-entry cost tables. This bounded model does not cover GPU scheduling or repair the empty-route defects.
- **Source trace plus CPU stubs:** Both SL tail dispatchers always forward with `NP_AG_TAIL=False`, including when compose is enabled. The sliced `b2s` launch is gated off; the live T<=8 graft/base paths fall back to `_boundary2(NU)`. Full-width graft boundary templates instantiate `SLICED=false`. No remaining reachable precomputed-zero-tail path was found under this hash's constants. The parametric boundary is evaluated after its producer wait; in serving it must consume the completed gather at NU=8192.
- **Source trace:** The active T<=8 router consumes FP32 `hr` and FP32 router weights, including the fused pooler/router path. Completed GEMM outputs are rounded to BF16 before norm/nonlinear consumers; WGS rounds gate/up and second-GEMM results before their nonlinear/norm consumers. No additional listed portability or challenge-rule blocker was found. Norm reductions remain in consumers where serving collectives can precede them. Attribution/license notices are retained.

## Residual risks

- Runtime correctness, H200 residency, performance, and timeout behavior of the modified chain remain UNMEASURED by this review. CPU checks do not qualify those properties.
- The PRMT-rejected Marlin branch is source-traced but not executed; prepare still prewarms unused generic/tiny/MID builds, including on this branch.
- Prepare-time dense/compose choices change reachable paths; both states need validation before a submit. Re-enabling either portability-reverting NP constant requires a fresh review.
- The new WGS dispatch and P2 chain require the authorized queued-replay soak before any submit. A passing check alone does not establish race freedom.
- A real TP8/EP8 port still needs the actual collectives, full gathered-width boundary input, and checkpoint-memory accounting; this review does not establish serving readiness.

**Verdict: BLOCKED. Fix B1 and B2 before the okc check.**
