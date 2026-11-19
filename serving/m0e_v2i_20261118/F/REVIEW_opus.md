# Review: v2i-F (pooled pre-expert norm before the gather, plus D), Opus 5.5

**Verdict: CLEAR** for the c16 judge check, and for the scored run once the gates listed at the end are met. No blocking findings.

- Bytes: `serving/m0e_v2i_20261118/F/patch.diff`, md5 `da69eb74347d68773f354312f32554bb`, 248,032 B, re-hashed 2026-11-19 06:08 UTC.
- Base: SGLang `297e54fd` (tarball sha256 matches `F/tests/prep.sh`).
- Reviewer: Opus 5.5 (Anthropic). The builder is Astra (OpenAI), so this review is from a different vendor.
- Method: I applied E (`01647ff4`) and F to two fresh copies of the base and diffed the two applied trees. The diff and my probe output are in dev-job `20261119T060209-v2iF-review-opus-e97f0efeef21` (`artifacts/e_vs_f.diff`, `artifacts/norm_probe_opus.json`).
- Line numbers refer to the applied F tree.
- Labels: READ (read in the source), MEASURED (I ran it), CLAIMED (the builder's report).

## Answers

**1. O1/N2 and B2 (impact: rules compliance, stage verdict). No violation.**
- **The norm reads complete rows (READ).**
  - On the `total_rows` path, `hidden_states` holds this rank's owned FFN-input rows. Their attention output was reduce-scattered, so it holds the full 8-rank sum (`muse_spark.py:466-468`). The boundary norm then ran on those owned rows (E's design, cleared in `E/REVIEW_opus.md` §1).
  - `pre_expert_proj` is a replicated `nn.Linear` with full K on every rank (`:570-573`). So every row of `pooled_rows` (`:905-910`) is a complete projection. No TP partial sum is pending on these rows, and no all-reduce follows before the norm.
  - The gather at `:921` is a pure row concatenation (`all_gather_into_tensor`, `layernorm_sp.py:165-179`), not a reduction. Moving the norm across it does not move it across any TP reduction.
- **The norm is per row, and both arms give the same bits (READ + MEASURED).**
  - It is the same module object (`self.pre_expert_norm`), with the same frozen effective weight, the same eps, and `F.rms_norm` over the last dim only, followed by `.to(bf16)` (`muse_spark_layers.py:117`).
  - Its input is the BF16 GEMM output in both E and F. B2 holds: the completed GEMM output is rounded to BF16 before its norm consumer, as in stock.
  - In both arms the norm reads contiguous, offset-0 storage: E reads the trimmed gather view `output[:T]`, F reads the fresh GEMM output.
  - **MEASURED:** my own probe ran in the judge image (torch 2.14.1+cu130, RTX 5070 Ti) through `dev/gpurun`, using the F tree's `MuseSpark1xRMSNorm`. It covered T = 4096/4101/8193/16389 × {BF16, FP32} weights × {normal, ×3e4, ×1e-6} scales. Norm-then-gather-then-trim equalled gather-then-trim-then-norm bit for bit in **24 of 24 cells**, eager and as a CUDA-graph replay with fresh input. The zero padding rows normed to finite zeros. This agrees with the builder's 151 M-value result (CLAIMED, `evidence/norm_probe.json`).
- **Nothing consumes un-normed gathered pooled rows (READ).**
  - The router reads `router_states` (`:876`), the gathered **un-pooled** BF16 FFN input, through `forward_split2` (`:947`), or `router_input = router_states.float()` (`:881`). F does not touch either operand. The router input is unchanged per row, and so is stock's.
  - `expert_input` goes only to `self.experts(...)` (`:980-988`).
  - `prepare_early` (`:937`) is false whenever `use_marlin` is set.
  - The capturer reads `topk_ids` only.
  - No file other than `muse_spark.py` and `muse_spark_fp4_moe.py` references `pre_expert_norm` (grep over the F tree).
- **No double norm and no missed norm (READ).**
  - When F norms early, it passes `pre_expert_norm=None` (`:920`, `:985`), and `_forward_marlin` then skips its own norm (`muse_spark_fp4_moe.py:561-562`). The fast WGS path and the large-call node receive the input after that point, so they get exactly the tensor they got in E.
  - The only other norm sites use `self.pre_expert_norm` directly: the SP path (`:1011`) and the non-NVFP4 path (`:991`). Neither can follow the early norm:
    - `total_rows` requires `_runs_row_sharded`, which requires `not sp_active` (`:781`, set at `:1365`).
    - The early norm requires `nvfp4_checkpoint`, which sends the call to the NVFP4 branch.
  - The TRT-LLM fused norm+quant path is excluded by `use_marlin`.

**2. Router side-stream fork and join (impact: stage verdict). Ordering is sound.**
- The fork is at `:897`. Then on main: GEMM, norm, NCCL gather (`:905-923`), all **before** the side-stream block (`:941-953`) and the join (`:955`). On the side stream: the router GEMM and routing, which read only `router_states` / `router_input` and the gate weights.
- The norm and its consumer, the gather, are on the same stream. The side stream never reads `pooled_rows` or `expert_input`, and main never writes the router operands. So there is no cross-stream read-before-write.
- The new allocations on main between fork and join (the norm output) are main-stream blocks. The only cross-stream operands were allocated before the fork and stay referenced through the join. This is unchanged from E.
- The norm now overlaps the router instead of following the join. That is an SM-sharing change only, not a dependency change.

**3. Composition (impact: score, stage verdict). Exactly as stated (MEASURED).**
- F has 26 file sections.
  - 19 are byte-identical to E's sections.
  - The six D files (`utils/common.py`, `shm_broadcast.py`, `parallel_state.py`, `request_receiver.py`, `dflash_info_v2.py`, `dflash_utils.py`) are byte-identical to D's sections and absent from E.
  - `muse_spark.py` differs from E.
- The applied-tree diff E→F has exactly these 7 files.
  - The `muse_spark.py` hunk is exactly `F/tests/norm.diff`: 3 hunks (the local `pre_expert_norm`, the early norm before the gather, and passing the local into the experts call).
  - `layers/` is identical between E and F.
- D's composition with E was already reviewed (`D/REVIEW_opus.md` §5). D's `parallel_state.py` change only adds a `gloo_timeout` attribute, so it does not touch the device collectives E's row path uses.

**4. Crash, hang and memory on 8 ranks (impact: stage verdict). Nothing found (READ).**
- **Collectives.** The count and order are unchanged: router-operand gather, pooled gather, then reduce-scatter. The new branch gates a local op only, and the gather stays unconditional.
- **The branch is the same on every rank.**
  - `total_rows`: the startup vote plus the shared T.
  - `pre_expert_norm`: always a module.
  - `nvfp4_checkpoint`: from the config.
  - `use_marlin`: the server-wide backend argument.
  - Even a divergence could not hang, because no collective depends on the branch.
- **No AttributeError on `self.experts.use_marlin`.** The int4 experts exist only on CPU (`:202`), and CPU never reaches `row_shard`.
- **Memory.** At least 512 owned rows always exist (T ≥ 4096), so the norm never sees an empty tensor. On the Marlin path F holds the gathered T×Eh plus an S×Eh normed shard during the experts call. E held T×Eh un-normed plus T×Eh normed, so F's peak is lower by (T−S)·Eh·2 B (READ; the builder measured the operator peak at 16.8 MB vs 134 MB, CLAIMED). Graph-pool and KV-capacity effects remain unmeasured at 8 ranks.

**5. Async GPU code and the soak rule (impact: rules process).**
- F adds no kernel, no `cp.async` / mbarrier / atomic, no split-K and no stream.
- The inherited WGS CUDA sources do use them, but they are byte-identical to scored E (`layers/` identical), whose soak Yannic waived for E's md5.
- D's `dflash_info_v2.py` restructures a host plan-stream wait and `non_blocking` H2D copies. That was reviewed in D, and D's c16 check `b371cf45` is its first 8-rank run.
- F's own change is a launch-order move: an existing op crosses the NCCL gather and the router join, all on one stream. The final-push wording lists "launch-order changes" among the soak triggers. So a scored run on F needs either the 2,000-replay soak or Yannic's waiver naming `da69eb74`; E's waiver does not carry over. A check needs neither.

## Non-blocking notes
- `muse_spark.py:905` now binds the GEMM output to a local. On the non-Marlin row-shard paths (BF16 experts, or B's `total_rows is None` row shard), this keeps S×Eh BF16 alive until `_forward_experts` returns, where E freed it after the gather: about 16 MiB at 16K rows. These are not the judge's H200 NVFP4 path. A next version could `del pooled_rows` after the gather.
- Bit identity is MEASURED on sm_120 only. On H200, `F.rms_norm`'s host dispatch (M, N, alignment) is the same code, and each row's math does not depend on M, so I expect the same bits there (CLAIMED/READ). Stage 4 agreement is tolerance-based in any case.
- The expected gain (CLAIMED 1.4013× → 1.4045×, about +0.2 %) is far below judge variance, so the c16 check cannot confirm it. Read the check for agreement, token lengths, memory and the absence of a regression, not for a speedup.

## Gates still open (process, not findings on the bytes)
- **Check now:** stages 2 and 3 need Yannic's waiver naming `da69eb74` (D's and E's waivers name their own md5s), plus his GO.
- **Scored run:** all of these are needed:
  - a stage 4 pass of this md5;
  - a second review from a different vendor (Sol 6.2);
  - the soak or a waiver naming this md5 (see 5);
  - Yannic's separate OK.
- D's check `b371cf45` was still pending when I wrote this (no result file in `D/`). F carries D's bytes, so a D failure there would also count against F.

**Verdict: CLEAR — md5 `da69eb74347d68773f354312f32554bb`**
