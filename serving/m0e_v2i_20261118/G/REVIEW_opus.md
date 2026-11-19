# Review: v2i-G (owned-row FP32 router logits gathered instead of BF16 router rows, on F), Opus 5.5

**Verdict: CLEAR.** No blocking findings on the patch bytes. The scored run still has four process gates open, listed at the end: a stage 4 pass or a waiver naming this md5, the soak or a waiver naming this md5, Sol's review, and Yannic's OK.

- Bytes: `serving/m0e_v2i_20261118/G/patch.diff`, md5 `e1b9dd258d5093b92840c86a7c6576ac`, 251,929 B. I re-hashed it at 2026-11-19 08:11 UTC.
- Base: SGLang `297e54fd`. The tarball sha256 matches `G/tests/prep.sh`.
- Reviewer: Opus 5.5 (Anthropic). The builder is Astra (OpenAI), so this review is from a different vendor.
- Method:
  - I applied F (`da69eb74`) and G to two fresh copies of the base, with `--fuzz=0`, and diffed the two applied trees.
  - I ran my own GPU probe in the judge image (torch 2.14.1+cu130) on the RTX 5070 Ti through `dev/gpurun`.
  - I reran the builder's 8-rank and 4-rank Gloo row-layout fixture against my own applied G tree.
  - Everything is in dev-job `20261119T080229-v2iG-review-opus-74d2b739e755`: `artifacts/f_vs_g_applied.diff`, `artifacts/probe/owned_router_probe.py` and `artifacts/probe/out/owned_router_results.json`.
- Line numbers refer to the applied G tree, `python/sglang/srt/models/muse_spark.py`.
- Labels: READ (read in the source), MEASURED (I ran it), CLAIMED (the builder's report).

**One correction to the brief.** G does **not** run the router GEMM at M = T/8 (READ).
- At `:1434-1435`, each eligible forward allocates one zero-filled BF16 `[T, H]` buffer.
- Each rank copies only its own token rows into the buffer (`:870`). It then runs the unchanged `forward_split2` on the whole buffer, at M = T (`:876`), and keeps only its own logit rows (`:880-882`).
- The ranks gather those FP32 rows (`:998`), and the stock fused routing runs on the full `[T, 256]` logits.
- So each rank still does the full router GEMM work, mostly on zero rows. The saving is communication only: 14 MiB FP32 gathered per rank instead of 224 MiB BF16.

## Answers

**1. Router exactness (impact: stage verdict through agreement; rules compliance through N1). Exact; no violation.**
- **Same GEMM call (READ).**
  - On H200, every row-sharded call uses `forward_split2`. Row sharding needs T ≥ 4096 (`_ROW_SHARD_MIN_TOKENS`), and `ROUTER_GEMM_MAX_TOKENS` is 8 (`kernels/ops/gemm/muse_spark_router_gemm.py:19`).
  - The call is the same as in stock (base `muse_spark.py:832`) and in F: two `torch.mm(x[T,8192] bf16, W^T[8192,256] bf16, out_dtype=fp32)` with a sum in FP32.
  - M, N, K, leading dimensions, dtypes and layouts are identical. Both operands are fresh 512-B-aligned caching-allocator blocks, so PyTorch's cuBLASLt alignment preferences are identical too.
  - The call runs on the same router side stream as in stock and F.
  - cuBLASLt's algorithm choice depends only on this descriptor and the SM count, never on the data. So H200 picks the same kernel, split-K or stream-K included, as for stock's full-T call.
- **Row independence (READ + MEASURED).**
  - Output row i of a GEMM reads only row i of A. The zero rows (or any other rows) cannot enter its K reduction.
  - The copy into the buffer is BF16 to BF16, which is exact.
  - B2 holds. The operand is the same BF16 FFN input that stock rounds to BF16 inside `forward_split2` anyway, and the logits stay FP32 end to end: FP32 GEMM output, FP32 NCCL gather, FP32 into the routing op. N1 holds.
  - **MEASURED, my probe on sm_120:**
    - The probe covered T = 4096, 4097, 8192, 8624 and 16384, all 8 ranks' intervals, and both `split2` and native FP32.
    - The owned rows equalled the full-operand GEMM bit for bit, in 0 of 0 mismatching rows, in every cell.
    - That held with the other rows **zero** and with the other rows filled with **BF16 garbage of scale 1e4**.
    - The control has power: a short M = T/8 GEMM changed the logit bits in every row of 9 of the 10 cells.
- **Why the earlier failure does not apply.** In E's experiment the GEMM ran at a shorter M, so cuBLAS chose a different reduction (`../E/evidence/router_local/router_results.json`). G avoids it by construction: it keeps M = T and the token positions.
- **What stays unmeasured.** Bit identity on sm_90 is READ plus the argument above; nobody has measured it on an H200. One caveat: cuBLAS documents reproducibility only for a single active stream, while the router GEMM runs on a side stream concurrently with main. That holds equally for stock (base `:803-832`) and for F, so G adds no new exposure.

**2. Same routes and weights on every rank (impact: stage verdict). Yes (READ + MEASURED).**
- **Ownership** (`:864-882`) matches `shard_token_rows` (`layernorm_sp.py:153-162`).
  - That function pads to `ceil_align(T, tp)` and splits into equal shards. So `shard = ceil(T/tp)` on every rank, and rank r owns `[r·shard, min((r+1)·shard, T))` of the same `tp_group`.
  - Row sharding requires `attn_tp_group is tp_group` (`:1391`).
- **Uneven T.** The last rank's tail is padded with zero logit rows (`:881-882`). The gather's `output[:T]` trims them (`layernorm_sp.py:179`).
  - For T ≥ 4096 at TP8, every rank owns at least 506 real rows.
- **Identical inputs to the routing op.** All ranks receive the same gathered FP32 bytes and run the same deterministic routing op on them. Cross-rank route consistency is now guaranteed by construction; stock and F relied on 8 identical GEMMs.
- **The eligibility gate** `2·E < H`, that is 512 < 8192, is static configuration (`:1434`). The row-shard admission (`:1422-1427`) is unchanged from F.
- **MEASURED:** I reran `G/tests/rows_integration.py` from my independently applied tree.
  - It passed at world 8 and at world 4, at T = 4095, 4096 and 4101, in split2 and FP32 modes.
  - It also caught the planted `router_rank_order`, `leaked_padding`, `wrong_tap` and `mixed_bucket` faults.
  - It checks that the owning rank's slice is right, that all other rows are zero, and that one shared buffer serves every layer.

**3. Launch order, the new device copy, graphs (impact: stage verdict). Sound; stream-ordered work only (READ + MEASURED).**
- **Order of operations.**
  - The side stream waits on main at the fork (`:929`), after the FFN input and the zero-fill (`:1435`) are enqueued.
  - On the side stream: copy of the owned rows, then the router GEMMs.
  - On main, meanwhile: pooler, pooled norm, pooled gather (`:953`).
  - Then the join (`:992`), the logits gather and the routing op on main.
- **No cross-stream hazard.** Main never writes the buffer or the rows the side stream reads. The next layer's copy is ordered after this layer's GEMM, on the same stream and behind the join plus the fork.
- **Eager mode.**
  - `local_logits` is a side-stream block consumed on main. It gets `record_stream(main)` (`:996-997`); on a view, this records the whole storage block.
  - The buffer is a main-stream block. Its last side-stream use comes before the last join, so freeing it at the end of the forward is safe without `record_stream`.
- **Capture.** The pattern matches F's existing side-stream logits pattern.
  - The breakable prefill graph's only eager node is the large-call MoE (`muse_spark_fp4_moe.py:616-656`). That comes after the join, so the fork, copy, gather and routing all sit inside one captured segment.
  - `new_zeros` is captured, so every replay re-zeroes the buffer. Even stale rows would be harmless, per the garbage control in §1.
- **No asynchronous primitives.** G adds no `cp.async`, mbarrier, atomics, split-K implementation or kernel. The new device copy is an ordinary `copy_` on the side stream.
- **MEASURED:** my probe emulated G's order for one rank across two layers sharing one buffer: fork, main GEMM, side copy plus `split2`, join, read. It ran 1,200 queued CUDA-graph replays at T = 4097 (rank 7, padded tail) and at T = 16384, cycling six inputs, with no syncs between replays. 0 of 2,400 replays mismatched the eager reference.
  - This agrees with the builder's 10,000 router replays and 8,000 breakable-graph replays, which are CLAIMED (`evidence/router_replay.json`, `evidence/rows_capture_results.json`). The builder's tested source sha256 `e29f6759…` equals my applied G file.

**4. 8-rank hang, crash and memory (impact: stage verdict). Nothing blocking (READ).**
- **Collectives.** Per layer, F did: attention-input gather, attention reduce-scatter, router-row gather, pooled gather, expert reduce-scatter. G does: attention-input gather, attention reduce-scatter, pooled gather, **logits gather**, expert reduce-scatter.
  - The count is the same. The order changes in the same way on every rank, because the branch reads only static configuration and the shared T.
  - The new rank-dependent code is local only (`F.pad` on a short last shard).
  - All collectives stay on main. FP32 goes through pynccl / NCCL (`parallel_state.py:1330-1346`), and dtype is no restriction there.
- **No new concurrency deadlock class.** The router GEMM already overlapped the pooled NCCL gather in F.
- **Memory.** The `[T, H]` BF16 buffer, 256 MiB at 16,384 rows, now lives for the whole forward, attention included.
  - F's 256 MiB gathered operand also lived through the expert call, because it was a local of `_forward_experts`. So at the MoE peak G is about F plus 2 MiB.
  - The worst-case increase is +256 MiB per rank during attention.
  - The breakable graph's pre-carve is measured at warm-up, so a larger peak shrinks KV capacity (about 13K of 2.0M tokens) instead of risking OOM.
  - E measured −0.9 GB/GPU against the +2 GB cap.
  - None of this is measured on 8×H200.

**5. G versus F (impact: score, stage verdict). Exactly as stated (MEASURED).**
- 26 file sections in both patches, and 25 are byte-identical.
- In the applied trees, only `python/sglang/srt/models/muse_spark.py` differs. Its changed lines are exactly `G/tests/router.diff`: the `router_buffer` plumbing, `_owned_router_logits`, the moved routing op and gather, and the buffer allocation.
- There are no other edits.

## Non-blocking notes
- `:869-878`: if a caller ever passed a local `router_input` with `use_split2` false, `self.gate(router_input)` would run on that tensor and slice the wrong rows. This is unreachable: the row-sharded MLP call passes no `router_input` (`:1201-1206`). A next version should drop the parameter or assert it is `None`.
- The zero-fill is not needed for correctness: the garbage control in §1 shows that. It costs about 1.2 GB of writes per 74K-token prompt (CLAIMED). Keeping it is reasonable for debuggability.
- Upstream reviewers will likely ask why every rank multiplies 7/8 zero rows. The comment at `:860-861` answers it. Worth one sentence in the PR text: exactness of top-k against stock beats the saved FLOPs.
- The speed gain is CLAIMED: an RTX measurement with device copies standing in for NCCL, scaled by an assumed 300 GB/s fabric. Only an 8-rank run settles it. The builder's own headline recommends F for the final slot.

## Gates still open for a scored run on G (process, not findings on the bytes)
- **Stage 4 / staged check** (stage verdict): `G/STAGES.log` records stage 1 only. `okc serve submit` needs a stage 4 pass of `e1b9dd25`, or Yannic's waiver naming this md5.
- **Soak** (rules process): G changes launch order and adds a side-stream copy, so the final-push rule needs the 2,000-replay soak on H200 or Yannic's waiver naming `e1b9dd25`. F's waiver names `da69eb74` only.
- **Reviews and OK**: a second, different-vendor review (Sol), plus Yannic's separate OK.
- **Inherited checks** (stage verdict): D's check `b371cf45` and F's check `d07a9458` have no recorded result yet. G carries their bytes, so a failure there counts against G.

**My probability that G passes agreement on the judge: 0.90.**
- G's own change keeps the routes and logits bit-identical to F's. I put its own risk under 1 %.
- The rest is inherited from D/F's pending checks and judge variance. E passed with margin: agreement 0.14 against a 0.05 minimum, later turns 0.95-0.97 against 0.92.

**Verdict: CLEAR — md5 `e1b9dd258d5093b92840c86a7c6576ac`**
