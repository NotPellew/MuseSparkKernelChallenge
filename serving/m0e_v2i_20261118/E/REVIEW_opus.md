# Review: v2i-E (row-sharded prefill boundaries), Opus 5.5

**Verdict: CLEAR.** I found nothing that blocks. Reviewed bytes: `serving/m0e_v2i_20261118/E/patch.diff`, md5 `01647ff42c954b2d7920e55e8841f314`, 227,328 B, re-hashed 2026-11-18 13:14 UTC. Parent: B `8f97133774f5acf97cd6e2a034392291`.

I applied B and E to a fresh `297e54fd` tarball (sha256 matches `prep.sh`). Only `environ.py` and `models/muse_spark.py` differ between B and E. The diff of the applied trees is in the job artifacts and matches `tests/boundaries.diff`. Line numbers below refer to the applied E tree. Builder claims are marked CLAIMED. My own checks are marked MEASURED or READ (read in the source).

## Questions

**1. O1/N2, B2 and sum order (impact: rules, stage verdict). No violation.**
- **Every norm sees complete rows (READ).**
  - Attention: o_proj with `skip_all_reduce=True`, then `reduce_scatter_token_rows` (`muse_spark.py:466-468`). The fused post-attn norm, residual and pre-FFN norm then run on owned rows that hold the full 8-rank sum (`:1131-1140`).
  - FFN: expert partial, then B's reduce-scatter, then the replicated `post_expert_proj` (`:793-799`, `keep_local`), then the FFN boundary on owned rows (`:1162-1165`). The last layer takes `:1158-1161`.
  - `pre_expert_proj` and `post_expert_proj` are replicated `nn.Linear` (full K on every rank). `post_expert_norm` is per (token, expert) with expert TP 1.
  - Layer-0 input norm and the final norm run on rows of the replicated embedding and residual (`:1369`, `:1379`).
  - So every norm, including o_norm and qk_norm (per head, unchanged), gets the same complete operand as in stock.
- **BF16/FP32 boundaries are unchanged per row (READ).**
  - o_proj partial BF16 → BF16 sum → boundary: as in stock.
  - The FP32 residual stays FP32 on the owner.
  - Taps are `stream.to(bf16)` before the gather. The final norm output is BF16 before the gather.
  - Every gather is an exact copy (`all_gather_into_tensor`). There is no FP32 path through a collective and no extra rounding.
- **Router (READ).** At T ≥ 4096 on Hopper, stock also passes `router_dtype=None` and runs `forward_split2` on the rounded BF16 FFN input (base `muse_spark.py:1018-1020, 782, 832`). E gathers exactly those BF16 rows (`:873-878`) and runs the same split router at the full M (`:936`). The init vote (`:1330-1337`) makes every rank take this path or none.
- **Sum order (READ, partly CLAIMED).**
  - At ≥ 4096 rows the attention all-reduce is ≥ 64 MiB. That is far above custom AR v2's cap: the judge log of B prints `symmetric_memory = 18.01 MB`, and see `custom_all_reduce_v2.py:385-399`. So stock uses NCCL here: pynccl under graph capture, ProcessGroupNCCL in eager mode.
  - E's reduce-scatter takes the same two NCCL routes (`parallel_state.py:1116-1131`). The NCCL in the image is 2.30.7 (MEASURED, `torch.cuda.nccl.version()`).
  - NCCL may pick a different algorithm (ring or NVLS), and so a different BF16 accumulation order, for RS than for AR at the same size. Precision does not drop: the inputs are the same 8 BF16 partials and the output is a BF16 sum.
  - This is stock-like on two counts. Stock's own Muse Spark sequence-parallel mode (`--enable-layernorm-sp`) has exactly this shape: row-parallel g-bar reduce-scatter, then norms on sequence shards (`linear.py:1764-1776`, `layernorm_sp.py:302`). And B already reduce-scatters the expert sum and passed agreement: prefill KL 0.048 against the 0.11 bound, first agreement 0.96 against 0.85 (B JSON).
  - Cross-rank consistency is guaranteed: each row has one owner and is gathered from that owner.
- **Kernel configuration at 1/8 of the rows (READ + MEASURED).**
  - The JIT boundary picks its small config only at M < 192 (`muse_spark_norm_residual_jit.py:37, 41-45`). Clusters are used only on sm ≥ 10. An owned shard is ≥ 512 rows, so it gets the same launch config as B's full T. The builder measured bit-equal slices on the RTX (CLAIMED, `evidence/boundary_results.json`).
  - My own probe in the judge image (torch 2.14.1+cu130, RTX 5070 Ti) covered the `F.rms_norm` used by the layer-0 input norm and the final norm. On 1/8 row slices (with padding) it was bit-identical to the full-M call in **12 of 12 cells**: T = 4096/4101/8192/16384 × {FP32 x with BF16 w, FP32/FP32, BF16/BF16}. All padding rows were finite.

**2. Correctness (impact: stage verdict). Nothing found.**
- **T % 8 ≠ 0.**
  - `shard_token_rows` pads to `ceil_align(T, 8)`. Every reduce-scatter pads the same way and gives the same contiguous chunks in rank order. Every gather trims to `total_rows`.
  - The padding rows stay zero. The residual gate is linear (`alpha·s + beta·b`, `muse_spark_layers.py:178ff`), and RMSNorm(0) = 0. They never reach a replicated consumer.
  - Builder's Gloo run covered 4095/4096/4101 (CLAIMED, `evidence/final-gloo.log`).
- **Gate and fallback.** E's decision (`:1358-1363`) calls B's `_runs_row_sharded` on the same T (EXTEND only, BF16, no SP, not compiling). Every layer is MoE: 62 of 62 `sparse` in the real config. When E is off, all changed expressions reduce to B's exactly (`num_tokens`, `router_states`, `prepare_early`), so decode, verify, MIXED and T < 4096 are byte-for-byte B behaviour.
- **Group identity.** `attn_tp_group is tp_group` holds when attn_tp == tp (`parallel_state.py:2797`). Without that, E would be off but harmless.
- **Chunked prefill and mixed batches.** Attention gets the full gathered rows, so the KV store, prefix and multi-request EXTEND are unchanged. MIXED fails the `== EXTEND` test.
- **DFLASH taps.**
  - Layer-order `torch.cat` of the local taps, one gather, then `split(H, -1)` (`:1384-1393`). Content per row is B's `stream.to(bf16)`.
  - The list structure matches small buckets. The BCG output buffer is allocated contiguous (`breakable_cuda_graph_backend.py:192`), and `copy_` takes the strided views (`:224`).
  - The logits processor's `pack_aux_hidden_states` re-concatenates the views.
- **Final hidden state.** Norm on owned rows, then a gather trimmed to T, in original order.
- **Graph capture.** E adds no eager node and no break: the BCG break count is unchanged. All new collectives sit inside captured segments on the current stream, the same calls B already captures. Warm-up runs them for real. The MoE capture stub is unchanged.
- **Router fork/join.**
  - The router gather runs on main *before* `side_stream.wait_stream(main)` (`:876` < `:896`). The side stream reads `router_states` and the join comes at `:944`.
  - `router_states` and its `.float()` copy are freed only after the join, so their reuse on main is ordered after the side reads, under capture too. `record_stream` stays skipped under capture, as in B.

**3. Crash or hang on 8 ranks (impact: stage verdict). Nothing found.**
- **Collectives are rank-invariant.** Every branch that issues a collective reads only shared values: config, env, T, forward mode, dtype, CP/skip flags, `layers_to_capture`. Each sharded layer issues 5 collectives in a fixed order; each forward adds 2 more. The shapes are equal across ranks (padded shards).
- **Init vote.**
  - All the short-circuit terms before `all_gather_object` are rank-invariant, so either every rank reaches the vote or none does.
  - `get_lora()` is published in the scheduler process before weights load (`startup_weight_load.py:132` reads it there too).
  - MEASURED: 8 Gloo ranks running `all_gather_object` inside `with torch.device("cuda")` with BF16 default dtype, as the loader does (`loader.py:838-839`), completed in the judge image. One dissenting rank turned the path off on all 8.
- **Memory (DERIVED, unverified on H200).**
  - Mid-forward, E's live set is smaller than B's: FP32 residual 64 vs 512 MiB, local taps 160 MiB vs B's up to 1.25 GiB, boundary outputs 1/8.
  - At the end of the forward, E holds about 320 MiB more than B (local taps plus their packed copy) next to the 1.25 GiB gathered taps.
  - Worst case is roughly B + 0.3–0.5 GiB of prefill graph pool. B is at −1.1 GB versus stock, so about 3.1 GB of headroom remains. Post-capture KV sizing turns any growth into lower token capacity, not an OOM.
  - Stage 4's `gpu_memory.over_stock_gb` is the measurement.

**4. 2,000-replay soak: I'd say it is not needed for E; Yannic decides.**
- E adds no kernel, async copy, mbarrier, inter-CTA wait or split-K.
- It reorders and adds stream-ordered NCCL calls (pynccl and c10d). The cross-stream pattern is B's, with one more tensor that follows the same lifetime rule (Q2).
- The replay-only race class the rule targets (Guild t/42) comes from intra-GPU async ordering, and E has none of it.
- E's real new risk is cross-rank collective ordering. A one-GPU soak cannot exercise that: E is off at TP1.
- The meaningful exercise is the 8-rank c16 check, which replays the captured ≥ 4096 prefill buckets on every first-turn chunk. Read every rank's `[row-shard] residual boundaries enabled=True, taken at token counts [...]` line and check that the lists are identical.
- Strictly, the team rule names "launch-order changes", so Yannic should waive the soak explicitly for this md5 or name the c16 check as the substitute.

**5. Portability and rules (impact: rules). Clean.**
- No workload keying: the one constant is B's inherited 4,096-row gate, with its reason given in the code.
- Only Hopper with TP > 1 activates the path. Blackwell, non-CUDA, LoRA, DP attention, CP and layernorm-SP fall back to B, so no other GPU or model breaks.
- `check_patch.py`: CLEAN, 227,328 of 409,600 B, longest added line 367 of 400.
- Lossless: same precision, nothing skipped, exact gathers.

## Non-blocking notes

1. **Process (impact: stage verdict).** At TP1, `_row_shard_projections` is False (`muse_spark.py:653-659`). So stages 2 and 3 on one H200 would run B's code, not E's, and stage 4 is the first real run of E. GOs and waivers for this md5 should say so.
2. **Score (CLAIMED +1.7–2.2 %).** The saving is about 7/8 × 0.84 ms per layer per 16K chunk. Payload bytes stay at parity. E adds 320 rendezvous and a tap gather of about 1.1 GiB per rank per 16K chunk. B's KL leaves room, but a slower c16 is possible, as the builder says.
3. The H200 (sm_90) choice of `F.rms_norm` and JIT kernels at M/8 is unmeasured; only sm_120 was checked. The effect would be FP32 accumulation order only.
4. PR quality:
   - The switch defaults to on.
   - There is no unit test in the patch.
   - `_boundary_row_sizes` grows with every distinct eager T ≥ 4096 (at most about 12K ints under the 16K chunk cap).
   - The 256 MiB-per-layer BF16 gather for the router is a deliberate trade. Its comment (`:874-875`) could cite the measured top-8 flips.
   - `should_skip_mlp_all_reduce` is a defensive guard; Muse never sets that flag.

## Evidence I produced
- Job `20261118T130321-v2iE-review-opus-e8af27dcf960`. In its `artifacts/`:
  - `rms_probe.py` and `rms_probe.summary` (`2.14.1+cu130 13.0 2.30.7`, `max rows_differ 0 cells 12`);
  - `vote_probe.py` and `vote_probe.summary`;
  - `b_to_e_applied.diff` (md5 149e57c9…).
- The GPU ran only through `dev/gpurun`, in the pinned image, with `--cpuset-cpus=6,7,14,15` and nice 19. Scratch trees under `/tmp/claude-v2iE-*` are removed.
- I wrote nothing in the repo except this file, made no git writes, ran no okc command and started no VM.

**CLEAR, md5 01647ff42c954b2d7920e55e8841f314**
