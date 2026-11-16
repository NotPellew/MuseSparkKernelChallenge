# L2 borrow research — sol

**Answer: borrow SGLang's generic token-row helpers and existing group collectives for a projection-only prefill path; keep Marlin's replicated expert execution. Do not enable upstream Muse LayerNorm-SP on H200, and do not port a compiler pass as the first implementation.** All technical findings, compatibility assessments, effort/risk estimates and externally reported performance below are **CLAIMED**, based on source inspection or the stated source. No GPU, model, collective, numerical-agreement or performance measurement was run in this research.

Top five borrowable items, in implementation priority order:

| Item | Source, license | What it gives us; H200 + Marlin TP8/EP8 assessment | Effort / risk — CLAIMED |
|---|---|---|---|
| **1. Generic padded token-row primitives** | SGLang main [`layers/layernorm_sp.py:142–211`][s1-rows], **Apache-2.0** | `shard_token_rows`, `all_gather_token_rows`, `reduce_scatter_token_rows`; precisely the local-slice → local pooler → row gather and expert-partial → row RS → local unpooler → row gather building blocks. No SM100 or MoE-runner gate in these helpers. **Adaptable to H200/Marlin; not an already integrated Muse path.** | Small source port, medium integration. Watch padding, rank order, BF16 reduction order and graph buffer lifetimes. Do not enable global `sp_active` just to use them. |
| **2. Existing GroupCoordinator RS / AG APIs** | Pinned SGLang [`distributed/parallel_state.py:1079–1151`][s0-rs], [`:1289–1369`][s0-ag], **Apache-2.0** | `tp_group.reduce_scatter_tensor(out, partial)` and `tp_group.all_gather_into_tensor(out, shard)` already dispatch through registered custom ops and NCCL/PyNccl. **No Blackwell or TRT-LLM requirement; usable foundation on H200 with Marlin.** | Small API integration, medium eight-rank capture/ordering risk. Use dim **0** for allocating gather/RS helpers; their defaults are dim **−1**. |
| **3. Existing reduction-before-local-work boundary pattern** | Pinned SGLang [`layer_boundary/ops.py:69–85,391–416`][s0-boundary-ops], [`prepare.py:513–538`][s0-boundary-prepare], **Apache-2.0** | Completes the TP sum with RS, updates/normalizes only complete rows, then gathers them. It is the useful modern LayerCommunicator-style pattern. **Hardware-independent orchestration; adaptable while leaving Marlin's dispatcher alone.** | Medium. Borrow ordering/contracts, not the whole residual/boundary subsystem. Never apply the combined-output norm to a rank-partial MoE sum; retain the model's separate per-expert norms. |
| **4. Prefill-mode and graph-bucket threshold discipline** | SGLang main [`layernorm_sp.py:84–111`][s1-mode], [`arg_groups/layernorm_sp_hook.py:125–148`][s1-threshold]; pinned [`breakable_cuda_graph.py:247–339`][s0-breaks], **Apache-2.0** | Exact EXTEND gating, a threshold consistent with graph buckets, and capture/eager-break ownership. **Applicable to H200/Marlin as an integration contract**, even though the upstream Muse flag is unavailable there. | Small predicate, medium/high distributed correctness risk. Keep decode, target verify, mixed mode and small extends on the existing path; make graph-break decisions identical on every rank. |
| **5. vLLM's current manual SP helpers; historical AsyncTP as a later reference** | Main [`models/common/ops/sequence_parallel.py:25–120`][v1-manual]; v0.20.0 [`collective_fusion.py:35–100,374–415`][v0-async], **Apache-2.0** | A second implementation of padded sharding/RS and fallback AG; historical code gives direct symmetric-memory fused GEMM+RS / AG+GEMM calls. **Plain helpers are adaptable to H200/Marlin. Fusions are not drop-in L2 or capture qualification.** | Small helpers; high effort/risk for overlap. Current manual fused AG/GEMM explicitly rejects active CUDA capture. Historical compiler passes were removed from main; their operators also have different dataflow from L2. |

## Provenance and scope

- Read local `TASK.md`, this search's `BRIEF.md`, relevant `dev/kb/serving.md` entries, `HEADROOM.md` L2 and the v2e patch's large-call graph-node integration. These are context, not fresh runtime evidence. The local **+5.5%** L2 estimate remains CLAIMED.
- Public repos were cloned shallowly with `--depth=1 --filter=blob:none --sparse` inside the managed research scratch. The pinned SGLang commit and historical vLLM tag were fetched at depth one. No fetched instruction files were executed or followed.
- SGLang pinned **S0**: `297e54fd105e974cdf401e5b4d20253a22c16f90` (v0.5.23 base).
- SGLang current-main snapshot **S1**: `48e35583bd0ebf251637d5b670a615145ce85564`.
- vLLM current-main snapshot **V1**: `c5993c0471bdebe6e8be2596d483ca9deee71c83`.
- vLLM historical **V0**, tag `v0.20.0`: `88d34c6409e9fb3c7b8ca0c04756f061d2099eb1`.
- Megatron-LM snapshot **M1**: `7c0fac795b76180c26e363fa292c1ce2c025c4df`; TensorRT-LLM snapshot **T1**: `3a426e219008d0eaf145f3758896277d8c94c930`.
- Snapshot time checked with `date -u`: **2026-11-16 16:01 UTC**. Main means these exact snapshots, not a moving branch reference.
- Managed session: `20261116T155505-borrow-sol-research-865a347d3f8d`. Exact inspected SGLang/vLLM source snapshots, SHA256 manifest and public API receipts are retained under `/home/yannic/.local/state/dev-job/jobs/20261116T155505-borrow-sol-research-865a347d3f8d/artifacts/`. Raw sources are outside this repo. No installs, compilation, tests, okc calls, machine starts or git writes in the challenge repo were performed.

## What the actual Muse code does

**CLAIMED, S0 source inspection:**

1. `models/muse_spark.py:517–542` constructs **full replicated**, bias-free `nn.Linear` pooler/unpooler weights on GPU. CPU uses `ReplicatedLinear`. TP8/EP8 experts have expert-TP size one; this is why each rank's expert output is an EP contribution over the same token rows.
2. `_forward_experts`, **:778–820**, prepares the router input and computes the pooler. At H200 prefill sizes it calls `bf16_gemm_dispatch(hidden_states, full_weight, None)` on all rows. The special pooler `gemm_ag` call is behind explicit capability **(10,3)** and a supported-shape predicate. See [`:771–820`][s0-pooler].
3. **:826–849** runs the router and top-k on a side stream and joins before expert use. **:864–885** calls ordinary experts on replicated pooled inputs. The router consumes original-width hidden states, not the pooled activation. Projection-only L2 can keep its math, precision, token counts and routing unchanged.
4. `_reduce_and_unpool`, **:715–739**, first calls `tensor_model_parallel_all_reduce(output)` when expert TP is one, SP is inactive and finalize has not already reduced. Then it applies the unpooler to the complete reduced rows. This is the narrow location for expert-output RS followed by row-local unpooling. See [`:715–739`][s0-unpooler].
5. `already_reduced` is a real contract. **:675–713** restricts fused-finalize reduction ownership to non-SP BF16 decode/target-verify within workspace capacity. A prefill-only L2 branch must preserve that existing decode/verify ownership; it must not reduce twice.
6. `_forward_dp_attention`, **:751–769**, gathers DP inputs into a global replicated batch, runs experts, all-reduces, unpools and scatters the DP slot back. That is a separate layout contract. Do not route this through a pure-TP row-slicing path merely because the group has eight ranks.
7. The upstream full-SP branch, **:851–918**, instead dispatches local token shards with FlashInfer A2A / MegaMoE and combines expert results back to their source-token shards. It is a different expert-execution contract from v2e's replicated Marlin/WGS path.

**CLAIMED compatibility conclusion:** sharding the **projection rows only**, gathering pooled rows before experts, and reduce-scattering the expert contributions after expert finalization preserves the existing Marlin interface. Setting the global `sp_active` flag would activate several other model, linear and boundary branches and is not a shortcut to this change.

### Pinned base versus current main

**CLAIMED:** S1 retains the same core `_forward_experts` / `_reduce_and_unpool` structure; the main changes relevant here are:

- `layernorm_sp.py:142–211` now exposes the generic row operations directly. S0 already had equivalent padding/slicing in `sp_entry_scatter` / `sp_exit_gather` (**:111–142**) and ordinary RS fallback in `row_parallel_gbar_matmul` (**:244–285**). The newer helpers are a cleaner small borrow than a wholesale upgrade.
- Commit [`a8ff99485354a12de61be8150b7ccd24b4de5eec`](https://github.com/sgl-project/sglang/commit/a8ff99485354a12de61be8150b7ccd24b4de5eec) adds the min-token feature. **Correction to the brief's attribution:** this commit adds the threshold; the full Muse SP machinery is already present in S0. S0's `runs_sp` had no threshold argument.
- Main's Muse A2A backend spelling is `flashinfer_nvlink_one_sided`; S0 uses `flashinfer`. Both still require `flashinfer_trtllm` for the upstream Muse SP path.
- Main refactors the small projection collective to a `WorkspaceLease`, adds a **B200** medium-size case, and uses `muse_workspace()` instead of directly reading `tp_group.ca_comm`. This is not a Hopper prefill unlock.

## Full borrow / compatibility inventory

Every row is **CLAIMED**. “H200 possible” means the inspected building block has no incompatible architecture/backend requirement; it does not mean this team has exercised it.

| Source and exact location | License | Borrowable part | H200 with Marlin TP8/EP8 |
|---|---|---|---|
| S0 `models/muse_spark.py:715–739,805–820` | Apache-2.0 | Existing BF16 dispatch and the two narrow integration sites | **Yes as an adaptation**, with output agreement and distributed execution unverified. |
| S1 `layers/layernorm_sp.py:142–190` | Apache-2.0 | Pad to group size, contiguous local row slice, equal-sized RS/AG, trim gathered tail | **Yes as generic primitives.** Use known SGLang group types when porting; the external-group duck typing is unnecessary for this one use. |
| S0 `distributed/parallel_state.py:222–240,1079–1151,1289–1369` | Apache-2.0 | Registered mutating RS/AG custom ops; output-buffer APIs; PyNccl / torch fallback | **Yes, backend-independent of Marlin.** S0 deterministic mode implements RS as all-reduce + local copy, so an RS API call does not always imply reduced communication. |
| S0 `distributed/communication_op.py:80–84` | Apache-2.0 | `tensor_model_parallel_all_gather(input, dim)` convenience wrapper | **Yes.** Its default `dim=-1` gathers features; L2 needs rows (`dim=0`). There is no need to invent a free-function RS counterpart: the group already supplies RS. |
| S0 `distributed/device_communicators/pynccl.py:140–148,198–285` | Apache-2.0; file credits vLLM adaptation | Current-stream NCCL AG and SUM RS, including variable-size forms | **Yes at the primitive level.** Direct PyNccl calls silently return while disabled. Use GroupCoordinator and the runner's graph-capture scope. Do not create a second communicator as an optimization. |
| S0 `layers/layer_boundary/ops.py:69–85,391–416`; `prepare.py:513–538` | Apache-2.0 | RS completes the sum, local residual/read/norm, gather | **Yes as a pattern.** These files are the relevant boundary/communicator machinery at this base; older pointers to `layers/communicator.py` / `LayerCommunicator` should be translated to these contracts. |
| S0 `layers/dp_attention.py:1065–1093,1111–1152` | Apache-2.0 | DP-slot ownership, variable-length counts, collective alignment and graph bookkeeping | **Relevant caution / layout reference**, not a direct pure-TP transplant. DP slots can have different token counts and idle ranks; preserve existing DP path or explicitly reject it. |
| S0 `batch_overlap/two_batch_overlap.py:67–139,399–418,1158–1184` | Apache-2.0 | Split-at-sequence-boundary logic and overlapped dispatch/combine orchestration | **No drop-in for this Marlin path.** The inspected dispatcher wrapper provisions DeepEP/Mooncake/Mori/Nixl/Pplx dispatchers. Borrow scheduling ideas only; wiring TBO adds independent metadata, stream and collective-order work. |
| S0 `arg_groups/layernorm_sp_hook.py:140–190`; S1 `:194–240` | Apache-2.0 | Explicit validated topology/backend/speculation allowlist | **Upstream Muse SP: no.** TP4/EP4 or TP8/EP8, TRT-LLM runner, FlashInfer A2A unless MegaMoE, no attention-DP, PP1; DFLASH is the supported speculative exception. This is not a Marlin flag combination. |
| S0 `models/muse_spark.py:1161–1189`; `kernels/ops/communication/sp_collective_gemm.py:83–104` | Apache-2.0 | Tile-gated AG/GEMM and multicast GEMM/RS implementations and workspace planning | **No as shipped.** Muse marks participant linears `_sp_use_cutlass=True`; the kernel validator explicitly requires compute-capability major **10**. Removing the Python gate does not port the kernel to Hopper. |
| S0 `layers/layernorm_sp.py:175–285` | Apache-2.0 | Generic PyTorch symmetric-memory fused AG/GEMM and GEMM/RS alternative, plus unfused fallback | **Potentially Hopper-capable operators**, but not the selected Muse path, and not direct projection-only L2 operators. Backend/library availability, capture, precision boundaries and actual speed need qualification. |
| S0 `kernels/ops/communication/muse_spark_all_gather.py:50–95`; `layers/communication/muse_spark_gemm_ag.py:48–71` | Apache-2.0 | Small **column**-sharded projection and multicast gather | **Not Hopper prefill.** Predicate permits `m<=8` generically given a valid V2 multicast communicator; larger `m<=512` requires SM103. The pooler caller separately requires SM103 even for small m. Do not claim this file is exclusively SM103, or that it gathers token rows. |
| S1 corresponding `muse_spark_all_gather.py:52–95` | Apache-2.0 | Same column gather with WorkspaceLease; B200 `m<=128` extension | **Still no H200 prefill case.** SM103 case remains; the new case is `(10,0)`, world eight, not `(9,0)`. |
| V1 `models/common/ops/sequence_parallel.py:25–120` | Apache-2.0 | Token-count activation predicate, custom-collective-or-generic fallback, zero-padding, local padding mask | **Plain primitives adaptable.** Its fused AG/GEMM eligibility `:60–68` requires BF16, at least **1024 local rows**, op availability and **not currently capturing**. The threshold comment is tuned on B300 TP4, not H200 evidence. |
| V0 `compilation/passes/fusion/sequence_parallelism.py:30–85,133–218,325–439` | Apache-2.0 | AR → RS → full-row local RMSNorm → AG transformation, residual-shape management and threshold policy | **Historical Hopper reference**, not a callable SGLang/Marlin feature. SM90 hidden width >=8192 is eligible; formula gives **4096 tokens** at TP8 BF16 width 8192. That is a reference policy, not a measured L2 crossover. |
| V0 `compilation/passes/fusion/collective_fusion.py:35–100,374–415`; `passes/pass_manager.py:134–137` | Apache-2.0 | Direct calls to `symm_mem.fused_matmul_reduce_scatter` and `fused_all_gather_matmul`; pass ordering | **Potential operator reference**, no integrated Muse/Marlin result. Fullgraph compilation is required by these passes. They do not match across v2e's eager expert node. |
| M1 [`megatron/core/tensor_parallel/mappings.py:64–85,122–202,522–551`][m1-mappings] | **BSD-3-Clause**, root default license | Canonical first-dimension scatter, AG, SUM RS; optional unequal split sizes and reusable global buffers | **Generic CUDA/NCCL primitives can run on Hopper; no Marlin integration.** Equal-size route asserts divisibility; caller must pad. Borrow forward primitives/contracts, not training autograd/backward plumbing. |
| T1 [`tensorrt_llm/_torch/distributed/ops.py:507–623,773–838`][t1-ops] | **Apache-2.0**, file SPDX | Shape/layout contracts for row-wise AG and RS; explicit optional variable-size lists | **Generic NCCL wrapper design is compatible in principle**, but calls `torch.ops.trtllm.*` and TRT-LLM `Mapping`. It is not a drop-in SGLang backend or a Muse H200/Marlin implementation. Existing SGLang APIs are a much smaller dependency. |

### vLLM version trap and operator mismatch

**CLAIMED:** vLLM removed its compile-based SP and AsyncTP in merged [PR #60517](https://github.com/vllm-project/vllm/pull/60517), commit `194bd72be7b9eb1c406e090328ddaf09a4e2d6eb`, on **2026-10-08**. The PR says Model Runner V2 did not support them and model-level manual SP remains. V1's tree confirms that both pass files are absent. Old/stale documentation is not evidence of current enablement. [RFC #61626](https://github.com/vllm-project/vllm/issues/61626) and draft [PR #61644](https://github.com/vllm-project/vllm/pull/61644) propose eager-mode SP/AsyncTP; the latter is not a merged H200 Muse solution.

**CLAIMED:** classic fused **AG → GEMM** gathers row-sharded inputs and then computes a feature-sharded projection. L2's pooler wants **local full-weight GEMM → row AG**. Likewise classic fused **GEMM → RS** reduces rank-partial GEMM outputs; L2's unpooler wants **expert RS → local full-weight GEMM**. Copying the historical AsyncTP replacement functions does not implement either L2 edge. In particular, moving unpooling before expert reduction changes BF16 rounding boundaries. Keep the first implementation unfused; overlap or wider SP requires its own design/proof.

## Narrow adaptation suggested by the code

All steps are **CLAIMED design**, not implementation or acceptance:

1. Scope to pure TP8/EP8, expert-TP1, BF16 activations, ordinary **EXTEND**, and a sufficiently large captured bucket. Use the existing path for other modes/configurations. Keep the global upstream SP flag inactive.
2. At the pooler, select contiguous rows belonging to this TP rank from the replicated hidden input. Pad the last shard with zeros so every rank has `ceil(T/8)` rows; compute the same full BF16 pooler on those rows. Gather BF16 pooler outputs in rank order and trim to the original full-row count **before** passing to expert normalization and experts. Keep router processing on the original full rows, preserving its existing split-BF16/FP32 policy and side-stream join.
3. Keep all expert routes, per-expert post-norms, weighted sums, v2e admitted/fallback layers and its large-call node unchanged. Every rank still owns its original local experts and sees every real token. Gathering only local expert inputs without dispatching to the other expert ranks would lose contributions.
4. Replace the non-fused prefill expert-output all-reduce with a BF16 SUM RS over padded token rows. Unpool only the complete reduced shard on this rank. Gather full-width BF16 unpooler rows in rank order and trim before returning to the existing FFN boundary. The boundary must receive the same full `[T,8192]` layout, not a column slice or token shard.
5. Treat each complete GEMM output as BF16 before its next norm/nonlinear consumer; do not move a norm across a reduction. This preserves the team O1/N2 rule. Different GEMM shapes and NCCL reduction algorithms can nevertheless alter numerical results, so mathematical row independence is not an agreement measurement.

## Pitfalls that materially affect the decision

### Collectives in breakable prefill graphs

**CLAIMED, S0 source:**

- `runner/prefill_cuda_graph_runner.py:1687–1702` warms the model and encloses capture in the distributed `graph_capture(...)` context. `parallel_state.py:633–671` enables PyNccl inside that context. The `GroupCoordinator` registered RS/AG ops are not automatically eager graph breaks; in this scope their NCCL work can become nodes of the current segment.
- `runner_backend/breakable_cuda_graph_backend.py:120–149` performs two synchronized/barriered warmups and supplies `barrier_fn=tp_group.barrier` to segment capture. This is the existing place to prepare communicator/kernel/workspace state, rather than creating resources on first graph replay.
- `breakable_cuda_graph.py:277–315` ends the segment, synchronizes ranks at capture time, executes an eager body or capture stub, retains bridge storage and begins another segment. **:332–339** replays segment → eager function → next segment. Capture-time Python decisions do not re-execute as CUDA graph nodes.
- v2e's [patch.diff:3346](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_v2e_20261114/patch.diff:3346) adds the large-call expert node. Its choice is intentionally independent of per-rank fast-MoE admission. Preserve that: rank-local success/fallback must never choose whether a rank executes a collective or graph break.
- For a new eager break, match the **pinned** decorator contract. Current main changed it: S0 supports returning bridge outputs, while S1 asks break functions to return `None` and write preallocated buffers. Do not lift main's decorator usage and assume it is identical on S0.
- Full-TP collectives need every rank to take the same mode, token count, bucket, shape, dtype and order. `prefill_cuda_graph_runner.py:978–994,1703–1707` and `dp_attention.py:974–984` track DP gather/rank-barrier requirements. Pure TP with replicated tokens is the narrow lane; do not silently extend it to sparse DP, idle ranks or TBO children.
- The min-token bucket rule is necessary for **whole-region SP** when gathers outside the graph use real T but entry inside uses padded bucket T. If projection-only L2 gathers and restores the full layout entirely inside the captured region, that particular entry/exit mismatch is avoided. Still gate consistently on capture shape and test requests that replay a larger bucket; a bucket threshold is a conservative implementation choice.

**Unverified:** NCCL capture/replay with v2e eager expert nodes on eight H200s, multi-stream router overlap, graph bridge lifetimes and repeated bucket switching. A CPU fixture or one-GPU model check cannot establish these.

### Custom all-reduce versus NCCL

**CLAIMED:** S0's NVIDIA RS route does not invoke `CustomAllReduceV2`; it uses PyNccl when enabled, otherwise torch's device-group RS. AG also has optional MSCCL++ and ROCm-specific choices, then PyNccl/torch. The fast custom AR used by stock can therefore be replaced by a different algorithm with different reduction ordering, launch overhead and bandwidth. S0's deterministic-inference RS fallback explicitly calls AR plus slice. Inspect the actual selected route in any future measurement.

**CLAIMED:** the small Muse multicast gather is a feature-column gather with `m<=512`, not a large row collective. Simply increasing its token cap, removing SM checks or calling its workspace allocator from prefill is not an established port. The existing NCCL path is the credible baseline before custom communication work.

### Padding, chunked prefill and DFlash

**CLAIMED:** equal-size collectives require `T_pad = 8*ceil(T/8)`. Use a local shard of `T_pad/8`, and discard the tail after each restoring gather. Padding must be zero, finite and consistently placed; do not send arbitrary allocator contents through expert normalization or routing. Prefer trimming pooled rows before the unchanged expert call; pad expert **outputs** again for RS. This avoids manufacturing fake expert routes. Keep scheduler/attention/position/KV metadata in its existing full-token order.

**CLAIMED:** distinguish request length, current chunk length, padded graph-bucket length and local shard length. The dense change only needs the current chunk; it does not shard KV history or alter attention. Nearby awkward lengths and chunks after prefix-cache hits matter as much as 16384. Small extends may pay more communication than they save; `T>512` from the headroom note is not a measured crossover.

**CLAIMED:** upstream `runs_sp` uses **exactly `ForwardMode.EXTEND`**, not a broad “is extend-like” condition. Decode, target verification and MIXED must keep their established path. S0 `models/muse_spark.py:1303–1331` gathers full token-order auxiliary hidden states for DFlash when whole-model SP is active. Projection-only L2 should restore rows before the boundary and avoid introducing sharded DFlash taps, but that is a structural argument, not generation-agreement evidence.

### FLOPs, wire volume and memory — analytic, not measured

**CLAIMED arithmetic**, using the brief's `H=8192`, `E=4096`, `T=16384`, BF16 and eight ranks:

- Each full pooler/unpooler weight is `H*E*2 = 67,108,864` bytes (**64 MiB**, roughly 67 MB). Both full projections cost **2.199 TFLOP per rank per layer-chunk**; row-sharding reduces that to **0.275 TFLOP**, saving **1.924 TFLOP**. These are operation counts, not timings.
- A pooled activation is **128 MiB**; a full-width unpooled activation is **256 MiB**. The two gathered outputs exist even though the GEMMs become smaller. They and their graph lifetimes must be included in peak memory accounting.
- Ideal ring model, **bytes sent per rank**, ignoring protocol overhead and padding: stock expert AR on 128 MiB costs `2*(7/8)*128 = 224 MiB`. L2's pooler AG + expert RS + unpooler AG cost `(7/8)*(128+128+256) = 448 MiB`. Received traffic is the same again. Thus this projection-only layout **doubles that modeled communication**, an extra **224 MiB sent/rank/layer-chunk**. Actual NCCL/custom-AR implementations need not be rings.
- Whole-region SP can avoid different gathers and has a different volume balance. The generic statement “AR = RS + AG, no extra bytes” does **not** establish zero extra communication for this narrower proposal.
- No weight replication is added by row sharding. The obvious buffers are below +2 GB for one chunk, but **this is not a peak-memory bound**: all captured buckets, bridge tensors, padding copies, side streams and v2e workspaces count, and retained buffers reduce KV capacity. Do not promise compliance from tensor sizes alone.
- The local **+5.5% score** / approximately **0.6 ms communication** estimates remain CLAIMED. This research supplies no H200 communication latency, cuBLAS efficiency, TTFT or end-to-end score evidence.

## Web and X findings

**CLAIMED external evidence; no performance result below was reproduced here:**

- The [SGLang team's Muse Spark article](https://www.lmsys.org/blog/2026-10-15-meta-muse-spark-open/) describes token-local pooler/unpooler/norm work around sequence-sharded MegaMoE, and reports **28.3–41.9% lower p90 TTFT** for **SP + MegaMoE** on **four GB300s**, NVFP4, DFlash V2, TP4/EP4 and 16K chunks. This establishes a relevant architectural precedent, **not isolated L2 gain, H200 compatibility or Marlin speed**. Article prose is ideas/evidence only; borrow code from the separately licensed repository.
- The [official Muse cookbook](https://github.com/sgl-project/sglang/blob/48e35583bd0ebf251637d5b670a615145ce85564/docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx) explicitly places NVFP4 H200 on Marlin and says prefill SP/MegaMoE are unavailable on H200. The inspected runner and SM checks explain why.
- Historical vLLM [V0 `docs/design/fusions.md:223–267`][v0-doc] calls AsyncTP an indicative **7–10%** improvement and SP its prerequisite. It is a broad documentation claim with no Muse H200/Marlin measurement attached, and the compile passes are now removed.
- The [PyTorch authors' Async-TP post](https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487) reports up to **29% / 20% forward speedup** and approximately **8% end-to-end** for Llama 8B/70B training on **64 H100s**, eight per NVSwitch host. It explains copy-engine overlap, NCCL SM contention and partial-wave inefficiency. Useful Hopper precedent for later overlap work; different models/workload and no Marlin. Prose/figures are ideas only; code reuse needs its own license.
- [Megatron SP/CP documentation](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html) distinguishes sequence-local regions from context-parallel attention. The first-dimension primitive code above is the smaller borrow. No measured Muse-specific gain located.
- TensorRT-LLM web results for “sequence parallel” mostly covered diffusion/Ulysses, e.g. [its visual-generation architecture](https://nvidia.github.io/TensorRT-LLM/1.3.0rc16/models/visual-generation.html). That is a different model/attention execution path. The actual LLM distributed wrappers inspected above are useful shape-contract references; no drop-in H200 Muse/Marlin projection-SP implementation was located.
- X searches included `Muse Spark sequence parallel`, `SGLang Muse Spark sequence prefill Hopper`, `AsyncTP`, and `sequence parallelism Hopper`, restricted to `x.com`. **No directly relevant primary X post with borrowable H200 Muse/Marlin SP code or measurements was located.** Search coverage is not proof none exists. Irrelevant posts and third-party X mirrors were not used as technical evidence.

## What a builder should take from this research

**CLAIMED recommendation:** start with items 1–4 and unfused BF16 dispatch; use item 5 as a separate implementation cross-check. Do not spend the final round transplanting MegaMoE, TBO, attention-DP, a compiler framework or a Blackwell collective kernel. A minimal projection-only patch is plausible and serving-portable, but its gain and agreement remain unknown.

Before declaring it working, the evidence that matters is an eight-rank test with the actual v2e mixed admission/fallback behavior: row order and collective completion at divisible and non-divisible lengths; eager versus captured execution; repeated graph bucket changes; unchanged decode/verify and DFlash taps; stock-relative generation agreement; peak memory/KV impact; and measured extra communication versus removed projection time. This is a description of missing evidence, not authorization to run a machine or spend quota. Follow the team's existing staged/GO rules for any implementation.

**Decisions made:** used current upstream main snapshots plus the requested pinned base; added historical vLLM v0.20.0 because the requested passes no longer exist on main; retained selected public source receipts outside the repo. Only this report was written in the challenge repo.

## Source links and license anchors

[s1-rows]: https://github.com/sgl-project/sglang/blob/48e35583bd0ebf251637d5b670a615145ce85564/python/sglang/srt/layers/layernorm_sp.py#L142-L211
[s1-mode]: https://github.com/sgl-project/sglang/blob/48e35583bd0ebf251637d5b670a615145ce85564/python/sglang/srt/layers/layernorm_sp.py#L84-L111
[s1-threshold]: https://github.com/sgl-project/sglang/blob/48e35583bd0ebf251637d5b670a615145ce85564/python/sglang/srt/arg_groups/layernorm_sp_hook.py#L125-L148
[s0-rs]: https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/distributed/parallel_state.py#L1079-L1151
[s0-ag]: https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/distributed/parallel_state.py#L1289-L1369
[s0-pooler]: https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/models/muse_spark.py#L771-L820
[s0-unpooler]: https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/models/muse_spark.py#L715-L739
[s0-boundary-ops]: https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/layers/layer_boundary/ops.py#L69-L85
[s0-boundary-prepare]: https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/layers/layer_boundary/prepare.py#L513-L538
[s0-breaks]: https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py#L247-L339
[v1-manual]: https://github.com/vllm-project/vllm/blob/c5993c0471bdebe6e8be2596d483ca9deee71c83/vllm/models/common/ops/sequence_parallel.py#L25-L120
[v0-async]: https://github.com/vllm-project/vllm/blob/88d34c6409e9fb3c7b8ca0c04756f061d2099eb1/vllm/compilation/passes/fusion/collective_fusion.py#L35-L100
[v0-doc]: https://github.com/vllm-project/vllm/blob/88d34c6409e9fb3c7b8ca0c04756f061d2099eb1/docs/design/fusions.md#L223-L267
[m1-mappings]: https://github.com/NVIDIA/Megatron-LM/blob/7c0fac795b76180c26e363fa292c1ce2c025c4df/megatron/core/tensor_parallel/mappings.py#L64-L202
[t1-ops]: https://github.com/NVIDIA/TensorRT-LLM/blob/3a426e219008d0eaf145f3758896277d8c94c930/tensorrt_llm/_torch/distributed/ops.py#L507-L623

License evidence: [SGLang Apache-2.0](https://github.com/sgl-project/sglang/blob/48e35583bd0ebf251637d5b670a615145ce85564/LICENSE), [vLLM Apache-2.0](https://github.com/vllm-project/vllm/blob/c5993c0471bdebe6e8be2596d483ca9deee71c83/LICENSE), [Megatron-LM default BSD-3-Clause](https://github.com/NVIDIA/Megatron-LM/blob/7c0fac795b76180c26e363fa292c1ce2c025c4df/LICENSE#L1-L29), [TensorRT-LLM Apache-2.0 with third-party notices](https://github.com/NVIDIA/TensorRT-LLM/blob/3a426e219008d0eaf145f3758896277d8c94c930/LICENSE). Retain applicable copyright/license notices and attribution for any future code copy. Research prose is not a license grant for blog posts or X content.
