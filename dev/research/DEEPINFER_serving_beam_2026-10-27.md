# DeepInfer (serving-engine ideas) → Muse Spark / SGLang serving track

Research note, 2026-10-27. Sub-agent: serving-engine angle. Source (read-only):
`/home/yannic/okc_ext/DeepInfer` (shallow clone, Apache-2.0). Target:
`serving/sglang` @ `a55ab7d5`. Companion to `serving/RECON_2026-10-27.md`,
`serving/PORT_PLAN_moe.md`, `serving/PREP_STATUS.md`.

Constraint recap (from `serving/RULES.md` + `dev/kb/serving.md`): patch touches only
`python/sglang/`; no `model_loader/`; no sgl-kernel rebuild; model stays the model
(8 routed experts/token, 2048 window, every norm); activations BF16 where stock is BF16;
FP8 KV stays; drafter is DFlash + released weights (make faster, not change/retrain/replace);
extra drafting only from the requests (prompt lookup / n-grams); outputs must agree with
stock ≈ stock-vs-stock; every request 220 tokens; TTFT ≤ 2× stock; judge flags fixed.

Baseline (RECON §1.2), per GPU: tok/s/GPU 6319 / 10400 / 12980 / 13480 at c = 1/4/16/32;
step latency 19 / 33 / 87 / 119 ms; acceptance 4.2–4.3 of 8; verify share of a step
88 / 65 / 41 / 41 %; "everything else" 12 / 35 / 59 / 59 %. Verify T per GPU =
8·c = 8 / 32 / 128 / 256 (DFlash, 8 drafts).

DeepInfer caveat up front: it targets **DeepSeek-V4.1 on SM100 (Blackwell) + Ascend**,
not Hopper (H200). Its kernels are FlashMLA / DeepGEMM / DeepEP / TileKernels / TileLang
and are JIT-compiled at runtime (CUDA 13, tilelang). The judge image is SGLang's
`lmsysorg/sglang:dev-muse-spark-open` on Hopper. So most DeepInfer *kernels* are not
directly runnable on the judge node; the ideas below are evaluated as *engine/scheduler*
concepts, not kernel drops.

---

## 1. DFlash ops (`deepinfer/model_executor/layers/tilelang_ops/cuda/dflash.py`,
`dflash_copy.py`)

### What it does
Two TileLang kernels:
- `confidence_head_fused_tl` (`dflash.py:12`): a fused bf16 GEMV (n_embed + markov_rank → 1)
  producing a sigmoid "confidence" score per row, with a fused markov-embedding sum and PDL sync.
  Used by `ConfidenceHead` (`models/mtp/dflash.py:60-75`) to predict draft-token acceptance
  probability.
- `dflash_input_store_tl` (`dflash.py:80`): stores/sums a `[n, hc_mult, n_embed]` tensor into
  `[n, n_embed]` (hc_mult==1 copy, else mean over hc_mult).
- `copy_dflash_decode_input_tl` (`dflash_copy.py:12`): fills a padded decode batch from src +
  padding rows (first_token_positions, last_valid_offset, golden_tokens, temperatures, …).

These are part of DeepInfer's DFlash speculative path (MTP heads on DeepSeek-V4).

### Already in SGLang (Muse Spark)?
No — and not relevant. Muse Spark's drafter is `models/dflash.py:619` `DFlashDraftModel`
(DFlash2 variant `:1205` with `CandidateSelector` over the **target** lm_head), not DeepSeek's
MTP/confidence-head DFlash. SGLang's DFlash has no confidence head (`grep confidence` in
`srt/speculative/dflash*.py` and `srt/models/dflash.py` → none). The ops are DeepSeek-specific
(hidden-state compression, markov embeddings, hc_mult). No code path in Muse Spark calls them.

### Portable under patch rules?
No. Would require (a) tilelang in the judge image (not present; DeepInfer needs CUDA 13),
(b) SM100 target (judge is SM90), (c) changing the drafter (forbidden: "drafter is DFlash
with released weights; make it faster, not change/retrain/replace"). Even as a rewrite into
Triton/CUDA, the *function* (confidence head) has no consumer in Muse Spark's drafter.

### Numerics risk
N/A — not applicable. If attempted, would change the drafter's selection behaviour →
unacceptable output-match risk.

### Expected gain
~0. Not a lever for this track. Rank: 6/6.

---

## 2. DSpark speculative decoding with confidence-scheduled verification
(`DEEPINFER_ENABLE_MTP_VARLEN`, `schedule_mtp_varlen.py`, `DEEPINFER_USE_NEXTN_DECODE`)

### What it does
DeepInfer's "DSpark" dynamically allocates a total draft-token budget across requests based on
per-request *confidence* from the previous step's MTP head:
- `compute_seqlens_q_by_confidence_rates` (`schedule_mtp_varlen.py:15-90`) gathers previous
  confidence rates via `remap`, cumprod's them over the nextn positions, ranks all
  (seq, position) pairs by rate, and distributes `total_q - num_seqs` extra draft tokens to the
  top-ranked requests. So high-confidence (likely-to-accept) requests get more draft tokens,
  low-confidence get 1.
- Env: `DEEPINFER_ENABLE_MTP_VARLEN=1`, `DEEPINFER_USE_NEXTN_DECODE` (max draft length, default 5),
  `DEEPINFER_MAX_BACKTRACKING_TOKENS`, `DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE`.
- Worker calls it at `worker.py:218-219` only when `ENABLE_MTP_VARLEN` and a previous step exists.

Net effect: replaces fixed "8 drafts every request" with a variable-length, confidence-weighted
verify batch of the same total size.

### Already in SGLang (Muse Spark)?
Partially as infrastructure, not as a Muse Spark capability:
- SGLang a55ab7d5 has a full DSpark subsystem (`srt/speculative/dspark_components/`,
  `dspark_worker_v2.py`, `dspark_planner.py`, `dspark_block_accept_estimator.py`,
  `dspark_verify.py`, ragged-verify support `srt/speculative/ragged_verify.py`). So the *mechanism*
  (varlen verify, ragged batches) already exists in SGLang.
- But it is wired to **DeepSeek DSpark draft models** (`configs/model_config.py:254`
  `is_dspark_draft`, `DeepseekV4ForCausalLMDSpark`), not to Muse Spark. Muse Spark's
  `--speculative-algorithm DFLASH` uses `dflash_worker_v2.py` with a fixed `block_size = 8`
  (`dflash_worker_v2.py:489-506`, `speculative_num_draft_tokens=8`).
- Muse Spark's drafter has **no confidence head** (no `confidence_head` attribute), so there is
  nothing to drive the confidence schedule. `dspark_planner.py:96` does
  `self._confidence_head = getattr(self.draft_model, "confidence_head", None)` and requires it.

### Portable under patch rules?
No — not for Muse Spark:
- Patch rules: drafter is DFlash with released weights; "make it run faster, but don't change,
  retrain or replace it"; extra drafting only from the requests (prompt lookup / n-grams).
  Confidence scheduling is neither (it needs a confidence predictor on the drafter).
- Adding a confidence head = changing/retraining the drafter → forbidden.
- Could we schedule on something else (e.g., previous acceptance, prompt n-grams)? Possibly, but
  that's a new algorithm, not a port of DeepInfer's, and the judge's "outputs must agree with
  stock" makes any change to *which* tokens get drafted a correctness risk: a request that gets
  fewer drafts may accept a different prefix → different final tokens. Dynamic draft length also
  changes verify batch shapes (T per request variable) → ragged verify, which SGLang supports but
  which changes graph capture buckets (currently T = 8·bs uniform).
- Also the judge fixes 220 output tokens; variable drafts change step count but not output length,
  so length is fine. Agreement is the risk.

### Numerics risk
HIGH. Changes proposal set → changes acceptance → changes tokens. Likely fails the self-calibrated
match gate unless stock is non-bit-reproducible. Also interacts with CUDA-graph buckets (uniform
T = 8·bs today).

### Expected gain (RECON numbers)
- Potential: at c=16/32, verify is only 41 % of a step; the drafter/selector is in "everything else".
  Confidence scheduling doesn't make verify faster; it reallocates draft budget. If acceptance is
  already ~4.3/8, gains are marginal unless some requests are near-certain (then you save drafter
  work, not verify work). Realistic: 0–5 %, concentrated in drafter time, not verify.
- Risk-adjusted: negative expected value given correctness risk + graph-bucket disruption.
Rank: 4/6 (above the clearly-inapplicable three, below scheduling/EPLB).

---

## 3. Decoder SWA bounded replay
(`DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact`, `KEEP_TOKENS=140`)

### What it does
DeepSeek's YoCo (encoder-decoder) architecture: decoder layers' block KV is projected from the last
encoder layer, so only decoder SWA KV needs per-layer computation. Reconstructing it exactly
requires running the last 2560 tokens through 20 decoder layers. Instead, each prefill recomputes
only the last 128 (default 140) tokens of the prompt in the decoder layers; the result is used for
decode only and **never enters the prefix cache**. Approximates the SWA KV cache. Cuts decoder
prefill compute ~in half. Config: `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact`,
`DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140`, with `DEEPINFER_MAX_BACKTRACKING_TOKENS` and a constraint
`KEEP_TOKENS >= window_size + backtracking`. Doc: `doc/inference_deployment_qa.md` (SWA KV cache
section).

### Already in SGLang (Muse Spark)?
No. Muse Spark is a single-stack transformer (46 sliding + 16 full layers), not YoCo/CED. There are
no encoder/decoder layer split, no "consumer" layers, no `yoco_*` metadata in Muse Spark path
(`grep yoco` in muse_spark.py → none). SGLang has YoCo machinery (`srt/model_executor/.../yoco`,
`yoco_prefill_truncation_mode`) but it is for DeepSeek-V4 models, not Muse Spark. SGLang's Muse
Spark attention uses full sliding-window (2048) via `swa_page_table` / translated locations
(`flashattention_backend.py:2136-2153`).

### Portable under patch rules?
No. Three blockers:
1. Architectural: requires the YoCo CED split (encoder produces block KV, decoder projects it).
   Muse Spark has no such split; every layer computes its own KV. Cannot be added without changing
   the model → forbidden ("the model must stay the model").
2. Precision/correctness: bounded replay *approximates* the SWA KV cache (truncates the window to
   the replayed segment). Outputs diverge from stock by construction. Fails the match gate
   (which is self-calibrated and, if stock is bit-reproducible, effectively exact).
3. Even a "keep last 2048" replay would change numerics (different reduction grouping) and TTFT
   (the gate is on *first* tokens, which are pure prefill — the riskiest place).

### Numerics risk
VERY HIGH. Approximates attention by construction.

### Expected gain (RECON numbers)
- Prefill is only 7–20 % of wall time (RECON §1.2: 13/10/7/20 %). Even a 2× prefill speedup moves
  the step by ~3.5–10 %. But TTFT gate is 2× stock on first-turn prefill (stock first-turn TTFT
  6.5 s @ c=1, 192 s @ c=32); prefill is exactly where TTFT is measured, so any approximation
  there is the highest-stakes place.
- Net: small throughput gain, unacceptable correctness/TTFT risk. Rank: 5/6.

---

## 4. Asynchronous zero-overhead batch scheduling
(`DEEPINFER_ZERO_OVERHEAD_SCHEDULING`, `worker.py`, `prepare_decode_v4_zos`)

### What it does
DeepInfer's ZOS defers per-step post-processing (sampling) to the *next* step so it overlaps with
the next forward, using lagged seqlens_q/k corrected from the previous step's sampling result:
- `worker.py:96-190` `execute_model_step`: forward current step → post-process previous step →
  sample current step → (ZOS) defer current post-process to next step.
- `_correct_seqlens_qk` (`worker.py:197+`): CPU-side seqlens lag one step; corrected on-GPU via
  `compute_seqlens_k_zos` + `prepare_zos_inputs`.
- `model_runner.py:78`: `input_on_device=envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING` for CUDA graphs
  (inputs prepared on device).
- Config: `scheduler_overhead = nextn + (nextn+1 if ZOS else 0)` (`config.py:14`).
- Enabled by default in DeepInfer.

Goal: hide CPU scheduling/sampling behind GPU forward.

### Already in SGLang (Muse Spark)?
Partially. SGLang has an overlap scheduler (`srt/managers/scheduler.py:1938`
`event_loop_overlap`, enabled by default, `enable_overlap=True` unless disabled) that overlaps
CPU processing and GPU computation. RECON §2.1 confirms "overlap scheduler: on". So the *concept*
is present. What SGLang does **not** have: the more aggressive ZOS trick of deferring sampling/
post-processing by one step with lagged seqlens correction (`grep ZOS/zero.overhead` in SGLang →
none). SGLang's overlap processes the last batch's result while launching the current batch, but
sampling of the current batch still happens in-step.

### Portable under patch rules?
Yes in principle (pure Python, no weight loading, no precision change), but **large scope**:
- Would touch `managers/scheduler.py` (`event_loop_overlap`, `get_next_batch_to_run`,
  `run_batch`, `launch_batch_sample_if_needed`), `managers/schedule_policy.py`, and the
  model runner's CUDA-graph input preparation (`model_executor/model_runner.py:827/1140/1523`,
  `runner/decode_cuda_graph_runner.py`). DeepInfer's correction logic (`prepare_zos_inputs`,
  `compute_seqlens_k_zos`) is DeepSeek-specific (v4 seqlens, MTP info pool) and would need
  rewriting for Muse Spark's DFlash batch shapes.
- Risk: ZOS defers sampling, so a bug delays token output by a step or desyncs seq_lens →
  wrong tokens / crashes. The "outputs must agree with stock" gate is directly exposed.
- Also interacts with DFlash verify (ragged T, acceptance) and the scheduler's chunked prefill
  mixing. Hard to validate without a node.

### Numerics risk
MEDIUM-HIGH (implementation risk, not math): any off-by-one in deferred sampling changes tokens.
Math itself is bit-exact if done correctly (same sampling, just reordered).

### Expected gain (RECON numbers)
- This is the only idea that attacks the **"everything else" bucket**, which is 12 / 35 / 59 / 59 %
  of a step at c = 1/4/16/32 (RECON §2.4). Even recovering half of it:
  - c=1: 6 % → negligible (noise 4.6 %).
  - c=4: ~9 %.
  - c=16: ~15 % → turns 1.10 into ~1.27 on the verify share alone.
  - c=32: ~15 %.
- But SGLang already overlaps; realistic incremental gain over stock's overlap scheduler is
  smaller, maybe 5–10 % at c=16/32. Still the largest *uncaptured* lever in the plan
  (RECON §4 lists "make the whole decode iteration a single graph, cut Python per step" as the
  Stage-3 priority).
- Risk-adjusted value: HIGH potential, HIGH effort. Rank: 1/6 by expected value, but only if
  the Stage-2 nsys profile confirms CPU/scheduling dominates "everything else" (RECON §7 Q3).

---

## 5. Batch-invariant inference and deterministic sampling
(`DEEPINFER_BATCH_INVARIANT`, `batch_invariant_ops/`)

### What it does
Makes results independent of batch composition by disabling split-KV in attention and forcing
deterministic reductions (DeepGEMM `deterministic mode`, FlashMLA `enable_batch_invariant`,
`allow_multiple_reduction=False` in `userbuffer.py`). Env: `DEEPINFER_BATCH_INVARIANT=1`.
Used by DeepInfer for exact reproducibility (`tests/models/test_batch_invariant.py`). Sampling
becomes deterministic given `seq_seed`.

### Already in SGLang (Muse Spark)?
Yes — SGLang already has `srt/batch_invariant_ops/` (adapted from
thinking-machines-lab/batch_invariant_ops), with `enable_batch_invariant_mode`,
`rms_norm_batch_invariant`, env `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM`. So this is
not new to SGLang.

### Portable under patch rules?
Technically yes (Python + existing ops), but it is a **throughput-negative** change:
- Disables split-KV → fewer parallel reductions → slower attention, especially at large T.
- The MoE kernel track's speedups rely on split-K; batch-invariant mode would force a different
  (slower) path.
- It does not help throughput; it helps reproducibility. The output-match gate is about
  *agreement with stock*, and stock runs in **default (non-batch-invariant) mode**. Enabling it
  would make our numerics *differ* from stock (different reduction order), worsening, not
  improving, the match.

### Numerics risk
HIGH for match (changes reduction order vs stock's default), and throughput regression.

### Expected gain
Negative for throughput. Could only help if the judge runs stock in batch-invariant mode (it does
not — flags don't include it). Rank: 6/6 (tied with DFlash ops; arguably worse because it
actively hurts).

---

## 6. EPLB with extra experts
(`deepinfer/model_executor/eplb/`, `DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS`,
`DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL`, `DEEPINFER_EXPERT_COUNT_WINDOW_SIZE`)

### What it does
Expert-Parallel Load Balancing: adds `num_extra_experts` redundant physical replicas of routed
experts, tracks per-expert token counts over a sliding window, and periodically rebalances
expert placement (reshuffles weights across EP ranks) to reduce load imbalance. Initial layout
`[0..N-1, replicas...]` (`get_initial_global_physical_to_logical_map`). Requires a2a dispatch
or rank-invariant pick. Config: `DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS`,
`DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL`, `DEEPINFER_REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE`,
`DEEPINFER_FORCE_LOAD_BALANCE`, `DEEPINFER_SHOW_EPLB_DETAIL`.

### Already in SGLang (Muse Spark)?
Yes — SGLang has a full EPLB subsystem (`srt/eplb/`: `eplb_algorithms/`, `expert_location_updater.py`,
`expert_distribution.py`, `lplb_solver.py`). It supports `--enable-eplb`, `--init-expert-location`,
`--eplb-rebalance-num-iterations`, etc. (`handle_eplb_and_dispatch` in
`srt/arg_groups/parallel_hook.py:684`). But it is **off by default** and the judge flags do not
enable it (`--enable-eplb` not in the flag list). Also, SGLang's EPLB is tested on DeepSeek-style
MoE; Muse Spark's MoE path (`muse_spark_fp4_moe.py`) uses a contiguous local-expert window
(`_expert_map`, `local_expert_offset`, 32 local experts) and Marlin. The planned MoE port
(`PORT_PLAN_moe.md`) assumes contiguous `lstart/lcount` and would need adaptation for EPLB's
arbitrary physical→logical mapping.

### Portable under patch rules?
Conditionally:
- Rule-compatible in principle (no precision change, outputs identical — only placement changes).
- But: (a) extra experts cost memory (each extra expert = 25 MB NVFP4 on top of 52 GB/GPU of
  experts; even a few replicas matter in the 120 GB budget with KV cache); (b) rebalance
  shuffles weights across ranks (collectives + 52 GB reads) — must not happen during timed
  decode; (c) the MoE port's contiguous-expert assumption breaks; (d) enabling EPLB by default
  in code is "changing what the flags do" (allowed) but adds a whole subsystem's overhead to
  startup (inside the 90-min window).
- Could instead enable EPLB only if imbalance is measured, but we have no node profile yet.

### Numerics risk
LOW (placement only; same experts computed, same reduction). Main risk is performance regression
from rebalance overhead or memory pressure.

### Expected gain (RECON numbers)
- Only helps if expert routing is imbalanced. Muse Spark: 256 routed experts, top-8, EP8 → 32
  local. Agentic coding workloads likely have skewed expert usage; EPLB could reduce tail
  latency on hot experts. But at c=32 all 32 local experts are already touched (RECON §2.3:
  "local experts touched: 32 of 32"), so per-step expert coverage is full — EPLB's benefit is
  about *which rank* holds the hot experts, i.e., cross-rank balance, not per-rank coverage.
  Could help ~5–15 % on the MoE share (66 % → 53–72 % of layer) if imbalance is severe.
- Memory + rebalance overhead + MoE-port adaptation cost make this a Stage-3 (not Stage-1)
  candidate. Rank: 2/6 by expected value (after zero-overhead scheduling), with medium risk.

---

## Ranking (by expected throughput value, with risk)

| rank | idea | already in SGLang (Muse Spark)? | portable? | numerics risk | expected gain (c=1/4/16/32) |
|---|---|---|---|---|---|
| 1 | Async zero-overhead batch scheduling | Overlap scheduler yes; ZOS no | Yes (big Python rewrite) | Med-high (impl) | ~0/5–9/10–15/10–15 % on "everything else" (12/35/59/59 % of step) |
| 2 | EPLB with extra experts | EPLB subsystem yes; off by default | Conditional (memory + MoE-port adaptation) | Low | ~0–5/0–5/5–10/5–10 % on MoE share, only if imbalance |
| 3 | DSpark confidence-scheduled verification | DSpark infra yes (DeepSeek only); Muse Spark = DFlash fixed-8 | No (needs confidence head on drafter) | High | 0–5 % (drafter time), high correctness risk |
| 4 | DFlash ops (tilelang) | No (DeepSeek-specific) | No (tilelang/SM100, changes drafter) | N/A | ~0 |
| 5 | Decoder SWA bounded replay | YoCo machinery yes (DeepSeek only) | No (needs YoCo CED split) | Very high (approximates attn) | 3.5–10 % on prefill (7–20 % of step) but TTFT risk |
| 6 | Batch-invariant inference | Yes (`batch_invariant_ops/`) | Yes but throughput-negative | High (vs stock default) | Negative |

Caveats:
- Numbers above are rough and assume the MoE port (PORT_PLAN_moe) lands first; DeepInfer ideas
  are second-wave (RECON Stage 3).
- DeepInfer is SM100/Ascend + CUDA 13; the judge is SM90/Hopper. None of its compiled kernels
  can be dropped in; only the *scheduling* ideas (1, 6) are realistically portable as Python.
- Idea 1's gain is unverified until an nsys profile splits the c=16/32 "everything else" bucket
  (RECON §7 Q3). If that bucket is GPU-bound (draft/verify), idea 1 is worth little.
- Idea 6 (EPLB) conflicts with the MoE port's contiguous-expert assumption; decide before porting.

## What to actually do
1. Do NOT port any DeepInfer kernel (DFlash ops, DeepGEMM, FlashMLA, TileKernels) — wrong
   hardware, wrong model, forbidden drafter changes.
2. Treat zero-overhead scheduling as the one DeepInfer idea worth a serious attempt, but only
   after (a) the MoE port is in and (b) an nsys profile confirms CPU/scheduling dominates
   "everything else" at c=16/32. Start with the cheapest part: reduce Python dispatches per
   step and fuse boundaries (RECON §3.5 glue), which is the low-risk subset.
3. Enable EPLB only if the profile shows expert imbalance; otherwise skip (memory + complexity).
4. Skip DSpark confidence scheduling, SWA bounded replay, and batch-invariant mode — wrong
   architecture or throughput-negative for this track.
5. Keep the bit-exact fallback (glue-only) patch ready: if idea 1's scheduling changes alter
   token order, the match gate kills it.
