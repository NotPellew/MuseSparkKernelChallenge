# v2g = v2e + L2 (token-row sharded pooler / unpooler in prefill): decision (Fable 5.2, 2026-11-16, 16:30 UTC)

Answer to `BRIEF_fable.md` (md5 `7d800647…`). Design only: no okc job, no box, no GPU, no git write.

**Read:** the brief; `HEADROOM.md` (`975bafa4…`); `grok.md` (`1771d42e…`) and `sol.md` (`39925479…`); v2e's patch (`eaeb7407…`), its scored run (`8bb0f15c…`) and stage logs; SGLang `297e54fd` from a fresh sparse fetch (dev-job `20261116T160836-v2g-fable-design-bf145211d4d7`; its scratch is removed, the commit is in `artifacts/base_commit.txt`); two files of upstream main `48e35583`, kept in that job's `artifacts/main_48e35583/` (`layernorm_sp_main.py` md5 `c4385545…`, `muse_spark_main.py` md5 `f620c983…`).

**Labels:** MEASURED = copied from a record or log (named). DERIVED = arithmetic, or a fact read from source (file:line at `297e54fd`). CLAIMED = a model or an estimate.

**Clock:** the brief says "about 17:15 UTC". The box clock at its mtime was 16:07 UTC (17:07 CET). All times below are UTC from `date -u`.

---

## 1. Decision

1. **Build v2g = v2e + L2, as a small Python-only change with three NCCL collectives per MoE layer, captured inside the prefill graph.** In an EXTEND pass of 4,096 tokens or more, each rank:
   - runs the pooler on its T/8 rows, then all-gathers `[T, 4096]`;
   - runs the experts exactly as v2e does (every rank still sees every token);
   - reduce-scatters the expert output by rows instead of all-reducing it, runs the unpooler on its T/8 rows, then all-gathers `[T, 8192]` before the MoE returns.
   Everything outside the MoE (FFN boundary, residual, DFLASH taps, verify, decode) stays replicated and untouched.
2. **The row helpers are a verbatim backport of upstream main's `shard_token_rows`, `all_gather_token_rows` and `reduce_scatter_token_rows`** (Apache-2.0, same project). On main the upstream PR is then about 40 lines in `models/muse_spark.py`. `--enable-layernorm-sp` and `sp_active` stay off.
3. **Gate: `forward_mode == EXTEND` and `T >= 4096`**, read where every rank sees the same values. Inside a captured graph T is the bucket size, so the choice is frozen per bucket at capture. Justification in 2.3.
4. **Padding:** the upstream helpers pad with zero rows and trim. On the judge's path it is never used: every captured bucket from 32 tokens up is a multiple of 8 (DERIVED, 2.4).
5. **Qualification: no H200 start.** A one-GPU job runs TP1, where L2 is off, so it cannot test L2. Local tests with an 8-rank lockstep stand-in prove the plumbing; the judge check is the first real 8-rank run. I recommend Yannic record "no H200 for this md5" (the `AGENTS.md` No-H200 clause), with the local real-weight numerics test as the replacement for stage 3 (section 4.1).
6. **Judge: one check at users 16.** Scored run if `at_stock_point >= 1.180` (v2e's 1.156 x 1.02) and the first-turn TTFT ratio to stock is 0.88 or lower (v2e: 0.90). Grey zone and stop rule in sections 4.2 and 5.
7. **What to expect (CLAIMED):** about 1.21-1.23 at c16 if reduce-scatter and all-gather run at the all-reduce's rate; a loss if they run at about 60 % of it or slower. My odds for a scored run: about 45-50 %. The check is the measurement; nothing local can replace it.

---

## 2. Why this can be faster, and what would make it slower

### 2.1 The trade per MoE layer and 16,384-token chunk, per rank

| item | stock / v2e | L2 | label |
|---|---|---|---|
| pooler + unpooler FLOP | 2.199 TFLOP | 0.275 TFLOP (saves 1.924) | DERIVED: 2 x 2·T·8192·4096 |
| their time at 764 TFLOP/s | 2.88 ms | 0.36 ms (saves **2.52 ms**) | DERIVED; the rate is MEASURED on one H200 (HEADROOM C, PROF:96-101) |
| collectives | 1 all-reduce of 128 MiB | all-gather 128 MiB + reduce-scatter 128 MiB + all-gather 256 MiB | DERIVED |
| bytes sent per rank, ring model | 224 MiB | 448 MiB (**+224 MiB = one more expert all-reduce**) | DERIVED |
| extra transient memory | - | at most 64 MiB (shards of 16 + 16 + 32 MiB) | DERIVED |

So L2 pays one more all-reduce's worth of NVLink traffic to drop 7/8 of two 1.1-TFLOP GEMMs.

### 2.2 Three cases (model; 60 MoE layers MEASURED in the judge log, 271.6 layer-chunks per 74,160-token first turn DERIVED)

| case | rate of the new collectives | extra comm | net per layer-chunk | first turn | c16 `at_stock_point` |
|---|---|---|---|---|---|
| A | 450 GB/s per GPU out (NVLink line rate, CLAIMED) | +0.52 ms | -1.9 ms | -0.52 s | about 1.23 |
| B | 230 GB/s (same as the all-reduce, CLAIMED) | +1.02 ms | -1.4 ms | -0.38 s | about 1.21 |
| C | 115 GB/s (half the all-reduce's rate) | +3.1 ms | +0.6 ms slower | +0.17 s | about 1.13 |

- All rows are CLAIMED. They include 0.1 ms for two more collective launches and use v2e's P1 of 5.3-5.6 s (DERIVED two ways: 0.90 x stock's 5.93 s; 6.0 s x 78.83 / 84.11) and a 62 % first-turn share of the c16 wall (DERIVED from HEADROOM B1 and v2e's tok/s).
- **Break-even:** the new collectives must reach about 137 GB/s if the all-reduce runs at 230 GB/s (DERIVED from the model). The 2 % bar needs about 165 GB/s.
- **A soft lower bound on the all-reduce's rate (DERIVED):** stock's P1 (5.93 s) minus the single-GPU layer sums (5.03 s, HEADROOM B) leaves at most 0.9 s for all of stock's prefill all-reduces. Per first turn each rank sends 200 GB in them (ring model: 64 all-reduces of 256 MiB and 60 of 128 MiB per chunk, x 4.53 chunks). So the rate is at least about 220 GB/s. It is soft because the layer sums come from the older image.
- **The risk is an asymmetry.** A ring all-reduce is a reduce-scatter phase plus an all-gather phase, so the three collectives should run at the all-reduce's rate (case B). If NCCL 2.30.7 (MEASURED: judge log line 26) serves the all-reduce with NVLink SHARP and the other two without, case C is possible. I could not determine this.
- HEADROOM's "+0.6 ms" is case A. Its +5.5 % score is the optimistic end.

### 2.3 The gate: 4,096 tokens

- **Mode:** exactly `ForwardMode.EXTEND`, as upstream's `runs_sp` (`layers/layernorm_sp.py:76-85`). Decode, target verify, MIXED and draft modes keep stock's path. The drafter is untouched: only `models/muse_spark.py` uses `MuseSpark1xMoE` (DERIVED, grep).
- **Size:** `T >= 4096`.
  - Up to 2,048 tokens the expert all-reduce (`T x 8 KiB`) fits the custom all-reduce's 16 MiB cap (DERIVED: `environ.py:1535`; judge log "symmetric_memory = 18.01 MB"). Above it stock already uses NCCL (`pcie_ipc_ar.py:388-393` says prefill-sized reductions stay on NCCL). L2 must never replace the custom all-reduce.
  - Savings and extra bytes both grow with T; the fixed cost is two more collective launches. In case B the break-even is near 1,100 tokens (CLAIMED). 4,096 is twice the custom all-reduce's cap and leaves a margin over that.
  - Precedents (CLAIMED by their sources): upstream's own tie at 1,024-1,280 tokens for full SP on GB300 TP4 (PR #48947); vLLM's historical formula gives 4,096 at TP8, width 8,192 (sol.md).
  - It is not fitted to the judge: it is one constant for all shapes, and 25 capture buckets take it (4096, then 4608 to 16384 in steps of 512; DERIVED from `arg_groups/cuda_graph_hook.py:480-495`).
- **Who gets it on the judge (DERIVED):** every 16,384-token chunk, a first-turn remainder of 4,096 tokens or more, and later-turn prefill batches of about six requests or more (c16, c32). A 753-973-token later turn alone does not.

### 2.4 CUDA graph and padding

- The judge runs prefill under the breakable backend (default on CUDA, `cuda_graph_config.py:119-123`; "cuda graph: True", judge log line 258), with buckets up to 16,384. A replay always runs the body at the bucket size (`prefill_cuda_graph_runner.py:1849-1850`).
- So the gate is plain Python, evaluated once per bucket at capture from the bucket's static token count. Replay runs no Python in a segment. Entry and exit of the sharded region are both inside the MoE, so they cannot disagree (upstream's bucket rule exists because its exit gather sits outside the graph).
- The three collectives are captured as graph nodes of the segment, exactly where stock's `ncclAllReduce` is captured today: inside `graph_capture()` PyNccl is enabled (`parallel_state.py:657-671`), and `_all_gather_into_tensor` / `_reduce_scatter_tensor` take the PyNccl branch (`:1333-1341`, `:1121-1129`). No new eager node.
- Node order per MoE layer, bucket of 8,192 or more: segment [pooler shard GEMM, all-gather, router on the side stream, pre-expert norm] -> v2e's large-call node (eager, unchanged) -> segment [reduce-scatter, unpooler shard GEMM, all-gather, FFN boundary …]. Buckets 4,096-7,680 have no large-call node; all of it is one segment.
- Eager prefill (rare on the judge) takes the same branch with `torch.distributed` collectives, as stock's eager all-reduce does (`:1065-1077`).
- **Padding:** all buckets from 32 up are multiples of 8 (DERIVED: only 4, 12, 20, 28 are not). An eager pass with `T % 8 != 0` pads zero rows in the helpers: zero rows through a bias-free GEMM stay zero, the gather trims to T before the experts, and the reduce-scatter pads the expert output again. No fake routes.

---

## 3. Build spec

Base: v2e's tree (`eaeb7407`) on `297e54fd`. Directory `serving/m0e_v2g_20261116/`, laid out as v2f's.

### 3.1 Files and edits

| file | edit |
|---|---|
| `python/sglang/srt/layers/layernorm_sp.py` | add `import torch.distributed as dist`; after `sp_exit_gather` (`:143`) add `_group_size_rank`, `shard_token_rows`, `all_gather_token_rows`, `reduce_scatter_token_rows`, **byte-for-byte from main `48e35583` lines 136-190**. Do not backport `run_replicated_token_rows` or the min-tokens change. |
| `python/sglang/srt/models/muse_spark.py` | the gate and the two sites below; one more startup line |
| `python/sglang/srt/environ.py` | `SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ = EnvBool(True)` next to v2e's switch (`:2028`), with a two-line comment |

No other file changes. Every file of v2e's patch outside these three stays byte-identical (test T5).

`models/muse_spark.py`:

1. `:92` import `ForwardMode` beside `ForwardBatch`.
2. Module constant near `:108`: `_ROW_SHARD_MIN_TOKENS = 4096`, with the reason from 2.3 in three lines.
3. `MuseSpark1xMoE.__init__` (end, `:612-615`): a static flag, the same on every rank:
   ```python
   self._row_shard_projections = (
       envs.SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ.get()
       and not _is_cpu
       and self.pre_expert_proj is not None
       and self.tp_size > 1
       and self.moe_tp_size == 1
   )
   ```
4. New method, and `_forward_tp` (`:708-713`):
   ```python
   def _runs_row_sharded(self, hidden_states, forward_batch) -> bool:
       """Every TP rank must take the same branch (it issues collectives): read only what all ranks share."""
       return (
           self._row_shard_projections
           and forward_batch is not None
           and forward_batch.forward_mode == ForwardMode.EXTEND
           and hidden_states.shape[0] >= _ROW_SHARD_MIN_TOKENS
           and hidden_states.dtype == torch.bfloat16
           and not getattr(get_forward(), "sp_active", False)
           and not torch.compiler.is_compiling()
       )
   ```
   ```python
   row_shard = ar_workspace is None and self._runs_row_sharded(hidden_states, forward_batch)
   output = self._forward_experts(hidden_states, router_input, ar_workspace=ar_workspace, row_shard=row_shard)
   return self._reduce_and_unpool(output, already_reduced=ar_workspace is not None, row_shard=row_shard)
   ```
5. `_forward_experts` (`:771`): new keyword `row_shard: bool = False`. At the pooler (`:805-821`), a branch between `elif _is_cpu:` and `else:`:
   ```python
   elif row_shard:
       expert_input = layernorm_sp.all_gather_token_rows(
           bf16_gemm_dispatch(
               layernorm_sp.shard_token_rows(hidden_states), self.pre_expert_proj.weight, None
           ),
           total_rows=hidden_states.shape[0],
       )
   ```
   The router keeps the full `hidden_states` / `router_input` on the side stream. `_forward_dp_attention` keeps calling without the keyword.
6. `_reduce_and_unpool` (`:715`): new keyword `row_shard: bool = False`; first statement:
   ```python
   if row_shard:
       num_tokens = output.shape[0]
       output = layernorm_sp.reduce_scatter_token_rows(output)
       output = bf16_gemm_dispatch(output, self.post_expert_proj.weight, None)
       return layernorm_sp.all_gather_token_rows(output, total_rows=num_tokens)
   ```
7. `log_startup_summary` (v2e's hook): one line per rank, printed whether or not the fast MoE is present:
   `[row-shard] MoE pooler and unpooler on token-row shards for prefill passes of 4096 tokens or more: on (60 layers, TP8, taken at 25 sizes from 4096 to 16384 tokens)` or `off (<reason>)`. The sizes come from a class-level set that `_forward_tp` fills when `row_shard` is true (Python runs at warm-up and capture only). This is the only evidence in the judge log that the captured graphs hold the sharded branch.

Size: about +7 KB on 180,364 B; the limit is 409,600 B.

### 3.2 Invariants (the reviewers check each one)

| # | invariant |
|---|---|
| I1 | The gate reads only rank-shared values: static config, forward mode, replicated T, dtype, `sp_active`. Never the rank, `fast_moe`, admission results or tensor contents. |
| I2 | With `row_shard` false, the executed statements are stock's and v2e's, textually. Decode, target verify, TP1, DP attention, SP, CPU and SM103 `gemm_ag` are unchanged. |
| I3 | No norm, nonlinearity or dtype change between the ranks' partial expert sums and the completed reduce-scatter (team rule O1/N2). The post-expert norm stays inside the experts; the FFN post-norm runs after the second gather on complete replicated rows. |
| I4 | BF16 at every boundary stock has: pooler output, expert output, the cross-rank sum, unpooler output (team rule B2). The router's precision policy is untouched. |
| I5 | The MoE returns the full replicated `[T, 8192]`; nothing sharded leaves `MuseSpark1xMoE`. |
| I6 | The experts get exactly T rows (trim before them). Pad rows are zeros, never uninitialised memory. |
| I7 | `ar_workspace is not None` excludes the sharded branch (no double reduction). |
| I8 | No new weights, tensors held across calls, streams, communicators or eager nodes. |

### 3.3 Numerics contract

| # | statement | kind |
|---|---|---|
| C1 | Each output row of the pooler and unpooler is computed once, by one rank, from the same weight tensor, in BF16, through the same `bf16_gemm_dispatch`. | exact by construction |
| C2 | After each gather all ranks hold bit-identical tensors (bytes are copied; no rank recomputes another rank's rows). | exact; T1, T2 |
| C3 | The expert sum per row is a BF16 sum of the ranks' partials, as in stock's all-reduce. Its association order may differ from stock's, whose own order depends on NCCL's algorithm. | stock-like noise; T4 |
| C4 | A sharded GEMM row need not equal the replicated one bit for bit: cuBLAS may choose another algorithm for 2,048 rows than for 16,384. Bound: T3. | stock-like noise |
| C5 | With arithmetic that is exact in BF16 (small integers), sharded and replicated outputs are bit-identical for every T, world size and rank. | exact; T1, T2 |

### 3.4 Tests (stage 1; each needs negative controls that must fail)

| # | test | where | pass |
|---|---|---|---|
| T1 | **Helpers under an 8-rank lockstep group.** A stand-in group (`world_size`, `rank_in_group`, `all_gather_into_tensor`, `reduce_scatter_tensor`; W threads and a barrier) drives the backported helpers from the made tree. W in {2, 4, 8}; T in {8, 4096 … 4103, 8704, 16384} (every residue mod W). Integer-valued tensors. Fresh buffers are NaN-poisoned through a patched allocator. | CPU | C2, C5, I6: bit-equal to the replicated pipeline; all ranks equal; no NaN. Controls: rotated rank order, reduce-scatter without the sum, missing trim, off-by-one shard, pad on the wrong side. |
| T2 | **The patched `_forward_tp` on 8 lockstep ranks**, with a stand-in experts module (rank r returns its partial for the tokens routed to it) and an exact stand-in GEMM. Plus the gate's truth table: modes {EXTEND, DECODE, TARGET_VERIFY, MIXED, DRAFT_EXTEND_V2, no batch} x T {4095, 4096} x TP {1, 8} x `sp_active` x dtype x `ar_workspace` x switch off x compiling. Plus an AST check that `_runs_row_sharded` names nothing rank-local (I1). | CPU | row_shard on equals off, bit for bit; the truth table; I1, I2, I7 |
| T3 | **Real GEMM numerics.** `bf16_gemm_dispatch(x)[rows]` against `bf16_gemm_dispatch(x[rows])` for all 8 shards, pooler and unpooler shapes, T in {4096, 8704, 16384}, unit-RMS inputs; FP64 reference per shard. Synthetic weights, and the real `pre_expert_proj` / `post_expert_proj` of layers 1, 31 and 59 if they can be fetched by range request (64 MiB each). | local GPU via `dev/gpurun` | every mismatch at most 1 BF16 ulp unless the reference is below 1e-3 of the row RMS; mismatch rate at most 1 %; sharded row error against FP64 at most 1.25 x the replicated one. Report the rates. |
| T4 | Sum-order noise: 8 partials with stock-like sparsity summed in BF16 in ring-rotated and tree orders. | CPU | report only: rate and size of differences between orders |
| T5 | v2e's full stage-1 suite on v2g (`tools/run_tests_v2e.sh` and `negative_controls_v2e.sh`, adapted: patch md5 and size, `check_patch` CLEAN, `make_tree`, fixtures, lint, node image, device proof IDENTICAL). Plus: every v2e patch file outside the three edited ones is byte-identical; the three helper functions equal main's bytes. | CPU, local image | all pass |
| T6 | Tiny model, stage 2a (TP1): 220 tokens per turn at c=1 and c=4; outputs match v2e's as well as v2e matches itself; the startup line says `off (TP1)`. | local | pass |
| T7 | **Capture and replay** of the MoE forward with L2 on, in a real `BreakableCUDAGraphCapture`, one process acting as rank r with a loopback group whose peer blocks come from static buffers; stand-in experts with an `eager_on_graph` node for T >= 8192 (v2e's `tests/standin_wgs.py`, `tests/replay_alloc_gpu.py` and `tools/peak_transient_gpu.py` as the models). Buckets 4096 and 8192; at least 3 different inputs replayed in turn (the N3 lesson); graph-pool peak against L2 off at 16,384. | local GPU | replay equals the eager replicated reference on every input; pool growth at most 64 MiB |

T7 covers our plumbing under capture, not NCCL. Nothing local covers NCCL with 8 ranks: gloo has no reduce-scatter, and NCCL refuses two ranks on one GPU (CLAIMED from memory; if the builder finds otherwise, a 2-rank run is welcome).

### 3.5 Not in v2g

- Pre-expert norm or router on shards: about +0.2 % each (CLAIMED), a second behaviour change. Leave for later.
- Keeping the stream sharded across the FFN boundary (full SP): a different, larger design.
- A startup timing probe or self-tuned gate: more rank-coupled code than its value in this round. The check's TTFT gives the net effect (4.3).
- `gemm_ag`, CustomAllReduce, symmetric-memory fused GEMMs, two-batch overlap.

### 3.6 PR text (add to v2e's)

- What: the two replicated Muse projections are computed once per token row instead of once per rank, in prefill passes of 4,096 tokens or more; the experts and everything outside the MoE are unchanged.
- Lossless reading, stated plainly: no row's work is skipped, no precision changes; only the 8-fold replication goes, as upstream's sequence-parallel prefill does on Blackwell. Differences are of the kind stock already has between batch shapes (C3, C4).
- Attribution: the helpers are upstream main's (`48e35583`), backported.

---

## 4. Qualification and judge plan

### 4.1 Stages

| stage | for v2g | note |
|---|---|---|
| 1 local | T1-T7; at least one review by another vendor than the builder's before the check, both before a scored run. Aim for both before the check, so a passing check needs no byte change. | review tags: I1, I3, I4 and C2 can change rules compliance or a verdict and block; style does not |
| 2a tiny, local | T6 | TP1: regression only |
| 2b tiny on H200 | **not run** | TP1 again: L2 is off, so it adds nothing over 2a plus the local judge-image suite in T5 |
| 3 real weights on H200 | **replaced** by T3 on real projection weights (local GPU) + the byte-identity proof of T5 | v2e's MoE bytes are unchanged, so v2e's stage-3 Part B evidence for `eaeb7407` covers the MoE; Yannic waived v2e's N3 failure on 11-16 |
| 4 judge check | users 16, the first real 8-rank run | Yannic's GO |

- **An H200 start adds nothing that gates.** It could give sm_90 cuBLAS numerics and the 2,048-row GEMM's efficiency; the judge's agreement gate and TTFT cover both end to end.
- **Recommendation to Yannic (his call, one named md5):** record "no H200 for v2g `<md5>`: one GPU cannot run TP8". Under the No-H200 clause stages 2b and 3 are replaced as above and the check becomes the first real run. If he prefers a waiver instead, the check counts as a probe, as for v2f.
- The replay-soak rule (2,000 replays) does not apply: no async copy, mbarrier or split-K change. T7 is the replay evidence for the plumbing.

### 4.2 The check and the bar

- **`okc serve check` at users 16.** c16 and c32 are equally prefill-bound (first-turn share x exponent: 0.64 against 0.65, DERIVED), but c16 has the baselines (v2e 1.156, v2f 1.163, v2d 1.119) and the smallest spread (0.1-0.3 %, MEASURED).
- Must hold first: every stage-4 condition (220 tokens, agreement, TTFT at most 2x, memory within +2 GB), and the `[row-shard]` line on all 8 ranks with 25 sizes.

| result at c16 | action |
|---|---|
| `at_stock_point >= 1.180` and first-turn TTFT ratio <= 0.88 | **GO:** scored run, with Yannic's OK |
| 1.168 to 1.180 and TTFT ratio <= 0.885 | **GREY:** Yannic yes/no. I recommend yes: the prefill gain is visible, the board keeps our best run (`llms.txt:127`), and a scored run measures all four loads. |
| anything else that passes | **NO:** v2g is not scored. Record the result. |
| fails a condition | 4.3 |

- X = 2 % because check and scored run of one patch differed by +1.5 % (v2e) and -0.2 % (v2d) at c16 (MEASURED), and it is the bar v2f was held to.
- The TTFT condition keeps noise out: L2 acts only on prefill, so a gain without a lower first-turn TTFT is not L2. A prefill-driven +2 % at c16 corresponds to a ratio of about 0.87, and +1 % to about 0.885 (DERIVED from the 62 % share).
- No second check of the same md5 (the judge dedups by content: CLAIMED from the result's `duplicate_of` field and the kernel boards) and no c32 check before the scored run: the scored run is the better measurement and cannot lower the board.

### 4.3 Reading the result

- **Net effect per layer-chunk (DERIVED from the check):** (v2e's first-turn TTFT ratio - v2g's) x stock's P1 / 271.6. Extra comm = 2.52 ms - 0.1 ms - net. This gives the collectives' real cost on the node and goes into `dev/kb/serving.md` whatever the verdict.
- **Fails at startup or hangs:** read the returned log for the traceback. One repair is allowed (section 5). If the fault is in reduce-scatter only, the repair may be the pooler-only half (keep stock's all-reduce and replicated unpooler): about 45 % of the gain (CLAIMED), all-gather only.
- **Passes but is slower or flat:** case C. Stop; no threshold retune, since gain and cost both scale with T.

---

## 5. Timeline and stop rule (UTC)

| when | what |
|---|---|
| Nov 16, 16:35-21:00 | build v2g, T1-T7, stage 1 |
| Nov 16, 21:00 - Nov 17, 01:00 | reviews (4.1), fixes (at most 2 FIX FIRST rounds, then back to me) |
| Nov 17, by 08:00 | Yannic: No-H200 record and GO for the check. Submit at users 16. Tonight is better if he is there: 2 of today's 3 checks are unused. |
| Nov 17 | result (today's wait was 46 min; 15 h has happened). GO -> scored run the same day if the result lands before 00:00, else Nov 18. |
| Nov 18 | repair check if needed; scored run |
| Nov 19, 12:00 | last moment to submit a scored run (15 h queue before the close at Nov 20, 08:00) |

**Stop rule. L2 ends, and v2e stays our entry, when any of these holds:**

1. v2g is not stage-1 clean and reviewed (4.1) by **Nov 18, 06:00**.
2. The check lands in NO (4.2), or in GREY and Yannic says no.
3. A second v2g md5 fails at the judge. At most two md5s go there: the first, and one repair of a diagnosed defect in the L2 delta that comes with a test failing before and passing after. A different threshold is not a repair.
4. No check has been submitted by **Nov 18, 20:00**.
5. After a scored v2g run: no further byte changes in this track; brief Yannic.

A failed or lower scored run costs only the day's slot; v2e's 1.1705 keeps its row.

---

## 6. What I did not verify

1. **The rate of NCCL reduce-scatter and all-gather on the judge's node** (NCCL 2.30.7, whether NVLink SHARP serves them, graph mode). This decides the result (2.2). My rates are from memory, not from a document or a run.
2. **That `ncclReduceScatter` / `ncclAllGather` capture and replay correctly in breakable prefill segments on 8 ranks, with v2e's eager node between them.** The same `GroupCoordinator` calls are upstream's path under capture (SP fallback, DP gathers; CLAIMED from source). Not run.
3. CUDA-graph dedup (`SGLANG_ENABLE_CUDA_GRAPH_DEDUP=True` in the judge log) with the two new NCCL node kinds.
4. cuBLAS on sm_90: numerics and TFLOP/s of the 2,048-row GEMM against the 16,384-row one. I assumed the same rate; T3 runs on sm_120.
5. Memory NCCL may allocate for the new collective types and for about 3,000 more captured collective nodes (25 buckets x 60 layers x 2). The 64 MiB is our tensors only.
6. The first-turn length spread ("varied") and how often later-turn batches reach 4,096 tokens.
7. Whether a failed check returns enough log to diagnose.
8. How a check's `at_stock_point` relates to the scored frontier beyond the two pairs in 4.2.
9. The "lossless" rule's wording, "skipped work beyond what stock SGLang does" (`llms.txt:187`): I read L2 as compliant, because every row's work is still done once and upstream ships the same idea. It is a reading, not a ruling; 3.6 says it openly in the PR text.
10. HEADROOM's 62 layers and 0.6 ms: the judge log shows 60 MoE layers; I did not reproduce the 0.6 ms.
11. I ran no code beyond arithmetic and wrote no test. Line numbers are from my fetch of `297e54fd`; of main I read only the two files named above.
12. `torch.compiler.is_compiling()` under the tc_piecewise backend, and the overhead of the `register_custom_op` wrappers around the two collectives.
