# Independent pre-submit correctness review #2 — MoE hard2

**Verdict: BLOCKER.** Three source-level findings prevent a clean pre-submit sign-off. The existing fast-path arithmetic is unchanged from upstream, and the intended shared-memory fences, cooperative launch, and WS_JOIN repair are present. The remaining issues are a missing global-memory proxy handoff, an empty-chunk WGS path, and the newly added fallback's weight storage.

Reviewed on 2026-10-28 for Team NotPellew, H200 / sm_90a, CUDA-graph replay. Candidate: `problems/moe_w4a16/rebase/cand_vj_hard2.py`, MD5 **4fdf3674fbad4ac4ddcbd160d08cc110**, checked before and after inspection. Below, **C** denotes that exact file; line numbers refer to the complete Python file, including embedded CUDA.

Scope: read the root and problem TASK.md / AGENTS.md, the requested rebase review guide, problem reference.py, baseline.py, nvfp4.py, and dev/kb/infra.md. No other reviewers' reports were read. No okc commands, GPU operations, compilation, candidate import, or candidate edits were performed. CPU-only AST/string/bit checks and primary-source documentation lookup were used. The only file written is this report.

## Findings

### P1 — WGS hands newly written global activations to TMA without a global proxy fence

**Evidence:** `problems/moe_w4a16/rebase/cand_vj_hard2.py:2806–2814`, `:2851`, `:2868–2874`, `:2898–2899`, `:2929–2933`, `:2982–2983`, and `:499`.

WGS phase A writes gathered inputs to `p.xA` with generic global stores, then publishes row counts through `red.release.gpu.global.add.s32`. The x-producer acquires those counts and issues `cp.async.bulk.shared::cluster.global` from `p.xA`. Phase B follows the analogous path: generic BF16 stores to `p.xB`, release increments of `doneAs`, acquire polling by the x-producer, then TMA reads of `p.xB`.

There is **no `fence.proxy.async.global` or unqualified async proxy fence** on either publication path. The added `FENCE_PROXY()` is explicitly restricted to shared memory. `fence.mbarrier_init` publishes barrier initialization, and the entry `griddepcontrol.wait` precedes these writes; neither bridges these in-kernel global stores to the later TMA accesses.

The release/acquire counters address cross-CTA causality but leave the generic-to-async proxy transition uncovered. NVIDIA documents that prior generic accesses require a proxy fence before async-proxy accesses, and that a state-space-qualified proxy fence applies only to that state space. See [CUDA async thread/proxy semantics](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/03-advanced/advanced-kernel-programming.html#async-thread-and-async-proxy) and [PTX fence semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-membar-fence). As a concrete independent implementation example, [FlashAttention's Hopper append-KV handoff](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/flash_fwd_kernel_sm90.h) uses a global async proxy fence before publishing generic global writes to its TMA producer.

**Trigger/impact:** every normal WGS call, including scored M=32/128/256, uses these handoffs. The source lacks the required ordering guarantee; stale/incompletely published activation data is permitted. This is an inherited issue, not an arithmetic change introduced by hard2. I have not reproduced corrupted output on hardware and do not claim that the stored passing check exhibited it.

**Fix direction:** establish an explicit global generic-to-async handoff for both xA and xB, preserving the release/acquire protocol. Cover all writer lanes before publication and the TMA issuer after its successful acquire when establishing the proof. Validate with changing input/routing across consecutive calls, not only repeated identical graph inputs. A passing soak is useful evidence but does not replace the missing ordering edge.

### P1 — A valid empty local-routing chunk reaches an uninitialized WGS job count

**Evidence:** `problems/moe_w4a16/rebase/cand_vj_hard2.py:3153–3171`, `:2578–2579`, `:779–785`, `:4643–4654`.

`wgs_ranges()` unconditionally calls `wgs_range()` for both phases. With zero local routes, `nj == 0`; `wgs_prefix()` sets the total to zero, but `wgs_stage_at()` still initializes `lo=0` and reads `S.jC[0]`. Routing did not write any job entries in this case. That indeterminate value feeds the shift in `wgs_cost()` and then integer division. There is no defined zero-job return before the read. Depending on shared-memory contents, this can yield undefined shift/division behavior and invalid stage bounds instead of a guaranteed zero output.

This is relevant even though reference.py rejects an **entire input** with no local routes. `kernel_fn()` selects its extension using the original M, then chunks at 384 tokens while retaining that extension. A valid M=385 input can have local routes in its first 384 tokens and none in its final token. The last one-token launch still uses WGS and reaches this path.

**Cheapest concrete regression input:** M=385, distinct top-k IDs `[0,1,2,3,4,5,6,7]` for each of the first 384 tokens, IDs `[32,33,34,35,36,37,38,39]` for the final token, finite nonzero BF16 activations, and routing weights 1/8. EP8 rank 0 is plainly the busiest; the complete reference output is nonzero, and the last row must be zero. This respects the routing/configuration contract. The same issue can occur for other chunked nearby shapes.

**Fix direction:** explicitly handle `nj == 0` by assigning zero stage ranges before any `S.jC` access, while allowing every required producer/consumer join and the grid barrier to complete. Alternatively, use a uniform zero-work path that maintains scratch generation/reset invariants. Test the input above after a call with different job counts. The present finding is a source-level uninitialized-read proof, not a claimed GPU reproduction. It is inherited from upstream.

### P1 — The nearby fallback retains dequantized FP32 weights across timed calls

**Evidence:** `problems/moe_w4a16/rebase/cand_vj_hard2.py:4597–4604`, `:4510–4523`, `:4635–4636`; `problems/moe_w4a16/nvfp4.py:90–97`; `problems/moe_w4a16/TASK.md:76`.

When any non-scored guard fails, prepare stacks the fully dequantized local W13/W2 matrices into persistent `state['fb_w13']` and `state['fb_w2']`. `nvfp4.dequantize()` returns FP32. Prepare also persists the BF16 post-norm weight as FP32 in `fb_norm`. The timed fallback directly multiplies these FP32 matrices; it does not decode original NVFP4 weights during the call.

The task explicitly requires NVFP4 weights to stay NVFP4 and BF16 weights to stay BF16, or smaller losslessly. This path violates that storage requirement even though it increases precision rather than reducing it. It additionally changes the fast path's BF16 intermediate policy to an FP32 chain and calculates all 32 experts for every token, creating a substantial nearby-shape performance cliff. This is newly introduced hardening, so a claim that **all** candidate paths preserve upstream precision is false.

**Trigger/impact:** any numerical or caught execution failure on a non-scored guard arms the path. The stored check printed `fallback_ms=none`, so it did not execute or validate this fallback. I do not infer that the passing check itself used prohibited storage. However, the candidate deliberately exposes this noncompliant recovery path for held-out preparation outcomes.

**Fix direction:** remove the fallback and fail preparation on an unsupported case, or implement a compliant fallback retaining the original packed weights and BF16 norm, with any dequantization and activation work inside `kernel_fn`. Do not use an exact-M exception list to hide an unfixed routing/synchronization defect. GPU illegal-access/launch-failure exceptions also cannot generally be recovered merely by catching Python exceptions.

## Independent normalized comparison and arithmetic checks

Upstream was read directly from `h200/vjeux_cmp/vjeux/muse_moe_w4a16.py`. Its SHA256 is `fadb138dcf234f2d07fb0a5d0a6f2d098dcdfe7fc969e2b5a91b0214fbf1ddb8`, matching the local attribution manifest for commit `3fa2f6b8c529a1107581dda54cfbb0b818223437`.

I parsed both files with Python AST without importing them, extracted the embedded source literals, removed C/C++ comments while preserving string literals, normalized whitespace, and independently diffed the results. The complete executable CUDA delta is:

| Delta | Candidate lines |
|---|---|
| Add architecture-gated shared async proxy fence macro | 498–502 |
| Change WS_JOIN from aligned `bar.sync` to `barrier.sync` | 509 |
| Add all-lane fence before each of the two skinny-ring release barriers | 1250, 1552 |
| Add all-lane fence before fat-stage release barrier | 2150 |
| Add WSB and non-WSB consumer-release fences | 2355, 2363 |
| Change WGS weight-empty release to all-lane fence, warp sync, then lane-0 arrival | 3033–3036 |
| Replace ordinary launches with cooperative `cudaLaunchKernelEx`; retain optional PDL attribute | 3753–3771 |
| Add occupancy/device capability query | 3782–3800 |

`CPP_SRC` adds only `int64_t okc_occ();`. `BW_SRC` is unchanged. Existing Python AST nodes differ only for `CUDA_SRC`, `CPP_SRC`, `_ext`, `prepare`, and `kernel_fn`. There are twelve added top-level nodes: four guard constants and eight occupancy/guard/reference/fallback/replay helpers. `_ext` changes its name and exported bindings; prepare adds timing, occupancy, and guards; kernel_fn adds fallback dispatch. All original packers, variant constants, arithmetic helpers, and diagnostic bodies compare unchanged.

Fast-path numerical inspection:

- Packed codes/scales are retained through bit/byte permutations (C:4254–4335, 4376–4387), with FP32 global scales and BF16 post-norm weights preserved.
- The PRMT path is selected only after checking actual local scale bytes are in 0x08..0x7e (C:4160–4165, 4388–4389). Otherwise the LUT/main fallback CUDA build is selected; this is separate from the problematic dense Python fallback.
- A CPU-only check of the extracted `_stored_pos()` mapping and a transcription of DQ7 verified 4,224 packed words / 33,792 nibble lanes, including every code at every fragment position and fixed-seed random combinations. All 119 admitted PRMT scale bytes matched exact E4M3-to-scaled-BF16 conversion. This validates the bit identities, not execution on tensor cores.
- MMA/WGMMA instructions remain BF16 operands with FP32 accumulators (C:630–635, 2623–2735). SwiGLU outputs are rounded to BF16 (C:2466, 2898–2899); global scales, norm multiplication, sum-of-squares and weighted combination retain upstream ordering and precision. Output remains BF16. The normalized diff changes no such expressions.
- No FP8 activation path, lower-precision rewrite, output replay, or changed reduction formula was added. Small-build sum-of-squares atomics remain order-dependent (C:2413, 2496); tiny numerical replay differences alone do not prove a race.

## Synchronization, bounds, and state audit

- **WS_JOIN repair:** the WS helper joins at C:2428/2501 and compute threads at C:3442/3488. WGS producers join at C:2749/2784 and compute threads at C:3469. Their shared barrier now uses the non-aligned spelling. PTX specifies the aligned same-instruction constraint and distinguishes `bar.sync` from non-aligned `barrier.sync`; see [PTX CTA barriers](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-bar). I found no remaining same-ID, same-generation multi-PC join analogous to WS_JOIN in the active paths. Barrier 7 uses the intentional arrive/sync producer-consumer pair; warpgroup barriers use separate IDs 3–6.
- **WS phases:** full-slot waits use `floor(q/NS) & 1`; q continues across A/B. Free partial-buffer waits use the opposite phase so initially empty buffers are usable (C:2290–2295, 2352–2360, 2448–2456). The helper skips exactly the retained phase-B tail units, and `WSBLK <= WSNR` prevents those tail buffers from consuming the entire ring (C:2247–2249, 2435). The hardening does not alter these counts/phases.
- **WGS phases:** full barriers have one producer arrival plus expected transaction bytes; empty barriers receive NW warp arrivals (C:3399). Producer indices/phases continue across A/B (C:2751–2769, 2787–2815), matching the consumer seq. The new weight-empty release covers every lane after the final generic load. X slots are released only after the corresponding WGMMA group retires (C:3069–3089). This shared-memory release analysis does not cure finding 1's separate global-memory publication issue.
- **Grid progress:** both template launches carry the cooperative attribute. The grid is the SM count, and prepare requires cooperative support, matching SM count, and at least one resident block for every reachable template (C:4383, 4414–4443). Tiny builds only reach the small template. This fixes the ordinary-launch residency hazard around doneA/doneAs/xready and the grid counter at C:3509–3517. Cooperative residency does not repair a dependency cycle or undefined stage bounds.
- **Bounds:** fixed width 4096, local experts 0–31, and top-8 routing match this EP8 task. Calls above 384 are chunked. EMAX=3072, signed-short route positions fit, JMAX=88 accommodates the full-chunk fat-job bound, and the split tiny build only handles M<=16. WGS padded-row/fixup allocations cover these bounds on the 132-SM H200. Full sharding, other widths, and more than 160 SMs are not supported promises of this review. Empty chunk handling remains the exception in finding 2.
- **Scratch lifecycle:** counters and the alternate ss buffer are reset inside the timed kernel (C:3415–3432, 3519–3526), and used WGS fixup elements/counters are cleared (C:2971–2983). Serial launches can alternate variants and generation parity without relying on cached answers. State is not safe for concurrent calls on independent streams, but the stated judge uses serialized replay. No additional reset race was identified for that contract.
- **Launch error handling nit:** C:3770–3771 discards the `cudaLaunchKernelEx` return value; `OKC_LAUNCHCHK` is off. Check the returned error directly with a non-synchronizing host check. Occupancy admission does not guarantee that every subsequent launch succeeds. This is secondary to the blockers.

## Preparation, harness interaction, provenance, and evidence limits

The stored artifact `problems/moe_w4a16/rebase/profiles/cand_vj_hard2.37b6ba05f30f4ce0.json` reports five tests passed and speedup 2.298353199154268. Its log lines 1–4 report cooperative support and one resident block per SM for all four modules; lines 25–26 report `fallback_ms=none` and `prepare_s=164.155`. These are existing run artifacts, not fresh measurements by this review. The observed prepare margin is about 135.8 seconds under the 300-second cap; it is not a worst-case guarantee on a different compilation host or fallback outcome. Four extensions still compile sequentially; guards add real reference work and temporary FP32 matrices.

The guard inputs are synthetic and independent of judge data. `_eager_ref` imports the supplied nvfp4 helper, not reference.py, and its cache is deleted at C:4609. It does not retain actual request outputs. Graph replay diagnostics run only on synthetic guard inputs. DIAG=False, DIAG_VARIANTS={}, DIAG_BW=False, and PDL=False remain unchanged. I found no harness-frame inspection, timing patch, external I/O/network use by the candidate, or current-request computation outside kernel_fn. Cache hints and prefetches occur inside the timed kernel. The persistent dequantized fallback weights are the specific exception discussed above, not an allegation that synthetic validation itself is gaming.

The guards zero scratch before each eager case (C:4554–4555), so they are not a mixed-shape replay test. Their three-replay spread helper checks spread, not agreement of every replay with the reference, and catches capture exceptions. Their per-row denominator is also stricter than the reference's near-zero row floor. None of these diagnostics proves held-out correctness or repairs an unsupported path.

**Apache-2.0:** no packaging defect found. C:2–14 prominently identifies upstream, commit, copyright attribution, and modifications. C:17–217 contains the full upstream LICENSE text, verified after stripping comment prefixes and normalizing whitespace. The upstream commit's recursive tree lists LICENSE and no NOTICE file. All original source comments/notices are retained. Sources: [upstream license at the pinned commit](https://raw.githubusercontent.com/vjeux/okc-2026/3fa2f6b8c529a1107581dda54cfbb0b818223437/LICENSE), [pinned tree inventory](https://api.github.com/repos/vjeux/okc-2026/git/trees/3fa2f6b8c529a1107581dda54cfbb0b818223437?recursive=1), and local `h200/vjeux_cmp/vjeux/ATTRIBUTION.md`.

No new hardware qualification is claimed. Fix and re-review the three findings before treating this frozen hash as clean for submission; a previously passing judge check does not resolve them.
