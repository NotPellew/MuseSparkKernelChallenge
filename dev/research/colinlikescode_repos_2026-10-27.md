# What we can learn from colinlikescode's public repos (2026-10-27)

Repos reviewed (cloned to the box on 2026-10-27 and read directly):
- https://github.com/colinlikescode/Open-Inference
- https://github.com/colinlikescode/NanoGPT-Speedrun-Winner

Tags: **[confirmed]** = read in the repo file cited. **[inference]** = my reading or extrapolation, not stated in the repo.
Nobody's code is transcribed here. Techniques are described in prose only.

## 0. Bottom line

- **Neither repo is a Muse Spark / Open Kernel Challenge submission. [confirmed]** Both repos were searched for `muse`, `okc`, `kernel_fn`, `openkernelchallenge`, and `def prepare`. The only hits were unrelated `async def prepare(...)` methods in Open-Inference's orchestration code (`src/servepilot/cluster/model_cache.py:155`, `cluster/containers.py:123`, `optimization/backend.py:102,216`, `optimization/container_backend.py:83`). Neither repo has any contest problem names, any `kernel_fn`, or any okc tooling. No fairness or contest-rule issue comes from reading them.
- **Neither repo has small-m GEMV/GEMM, split-K, weight compression, decode attention, MoE/W4A16, CUDA-graph, PDL, or cuBLASLt-pinning kernels. [confirmed]** Open-Inference contains no kernels at all. It is an LLM-agent orchestrator for vLLM/SGLang configs. NanoGPT-Speedrun-Winner contains *training* kernels (Triton, TMA descriptors, FP8 option) for a GPT-2 124M speedrun.
- The repos do not show how the bf16_proj leader reaches 1.637×. What they do show is **how this author works**: an autonomous agent loop with a locked evaluator, cheap-to-expensive screening, paired A/B timing, a noise ledger, and a dead-end ledger. There are also a few kernel-design patterns we can transfer (epilogue fusion, "store less and recover exactly", gated fast path with a general fallback).
- Whether the GitHub user `colinlikescode` is the same person as the bf16 leaderboard handle `colinlikescode` is **not verified**. It is the same name only.

## 1. Repo facts

| | Open-Inference | NanoGPT-Speedrun-Winner |
|---|---|---|
| What it is | "Open Sandbox" (Python package/CLI `servepilot`). It gives an LLM agent ("Pi", via LiteLLM) SSH control of GPU machines to tune vLLM/SGLang serving configs, layouts, and optionally Triton/CUDA patches. A deterministic verifier gates every experiment. (`README.md`, `instructions.md`) | A modded-nanogpt speedrun result: 74.19–74.6 s vs record #86 at 75.96 s, val loss ≤3.28 on 8×H100. It also includes the autonomous agent framework that found it. (`README.md`, `src/README.md`) |
| Licence | Apache-2.0 (`LICENSE`; GitHub API agrees) | No root LICENSE (GitHub API: none). `src/LICENSE` is MIT, "Copyright (c) 2024 Keller Jordan, (c) 2026 Colin Snyder" |
| Created / last push (GitHub API, converted to CET) | created 2026-09-04 09:47; pushed 2026-09-21 09:47 | created 2026-08-03 07:30; pushed 2026-09-04 09:17 |
| Last commit | `ad598ba` 2026-09-21 ("Use current GitHub repository location…") | `5bd43b5` 2026-09-04 ("open sourced the full framework that won") |
| Size | 184 files, 10 commits; 8 stars | 122 files, 2 commits; 254 stars |
| GPU evidence | The new optimizer was **never run on GPUs**: "developed without access to real GPUs or a running Docker daemon" (`docs/validation.md`; `docs/implementation-status.md`). Older manual path: B200 Qwen3-32B runs (`docs/validation.md`) | Paired-run logs in `logs/paired_runs.jsonl`, `logs/loss_runs.jsonl` |

## 2. Techniques found

### 2a. Kernel techniques (NanoGPT-Speedrun-Winner)

All of these are training kernels for a different problem. They transfer only as patterns.

1. **GEMM with fused activation epilogue, TMA descriptors, and an optional FP8 operand path. [confirmed]** `src/vm-base/snapshot/experiments/champion_74p6/triton_kernels.py` has `linear_relu_square_kernel` (line ~403) built on `triton.tools.tensor_descriptor.TensorDescriptor` (line 4, 506–510). It takes optional `a_f8`/`b_f8`/`dequant_scale_ptr` inputs (line 482). The epilogue writes the activation directly, and the backward pass reuses the same kernel with an `aux` input.
2. **"Store less, recover exactly." [confirmed]** The champion's change to the baseline stores only `post = relu(pre)^2`. It drops `pre` and rebuilds `relu(pre)` in backward as `sqrt(post)` rounded to BF16. The code comment argues this is exact because `pre` was already BF16-rounded before squaring (champion `triton_kernels.py` ~452–471, vs `experiments/baseline/triton_kernels.py`). The README calls it "Lean ReLU²" (`README.md` item 2).
3. **An algebraic identity replaces a big read with small reads. [confirmed]** `FusedLinearReLUSquareResidualFunction` (champion `triton_kernels.py` ~565–644) avoids saving the full MLP output. It gets the scalar `post_scale` gradient from the trace identity ⟨grad, post·W2⟩ = ⟨postᵀ·(s·grad), W2⟩ / s, which reads the small W2/dW2 tensors instead of a token-sized activation. Its docstring notes that only the reduction order of that tiny scalar changes.
4. **Prevent false aliasing in TMA analysis. [confirmed]** In forward the kernel never touches `aux`, but it still gets its own minimal-size descriptor "so c and aux cannot alias in Triton's TMA memory analysis" (champion `triton_kernels.py` ~495–501).
5. **Library kernel for the bulk, small fused kernel for the delta. [confirmed]** `dc_triton_kernels.py` (root, 1,315 lines; header lines 1–8) runs FA3 for the base attention output, then a fused Triton "correction" kernel that adds onto that base (`ADD_BASE` constexpr; `_dc_attention_postonly_correction_add_base_forward_impl`, ~934).
6. **Fast path gated by an explicit support check. [confirmed]** `_is_supported_postonly_triton` (~898) checks device, rank, shapes, and dtype. The forward hard-asserts its specialization (`B == 1 and H == 6 and D == 128`, `window <= 128`, ~960). Block sizes are normalized to powers of two (`_normalize_block_m`, ~927).
7. **Precomputed lookup tables instead of per-program search. [confirmed]** `_build_doc_bounds_tables` (~68) builds doc start/end tables once. The attention kernel then indexes those tables instead of binary-searching `cu_seqlens` in every program.
8. **Per-path tuned stages and warps as module constants. [confirmed]** (`dc_triton_kernels.py` lines 17–22; `num_stages = 4 if FORWARD else 3` in champion `triton_kernels.py` ~502).

### 2b. Methodology (both repos). This is the part most worth copying.

1. **Locked evaluator. [confirmed]** "Pi proposes changes. Open Sandbox decides whether they worked… Pi cannot edit scores, change the objective, disable checks…" (`Open-Inference/instructions.md`, "Open Sandbox owns verification"). The NanoGPT agent "cannot edit the evaluator" (`src/engine_explanation.md`, Isolation). Its rules say "Never touch the timing path, the validation logic" (`src/vm-base/snapshot/problem.md`).
2. **Worst-of-N confirmation with a minimum-gain threshold. [confirmed]** At least two confirmation trials. "The score uses the worst confirmation trial, with a default 2% improvement threshold" (`Open-Inference/docs/benchmarking.md`; `src/servepilot/optimization/verifier.py:120`: "a single lucky measurement cannot win").
3. **Paired A/B on the same machine, back-to-back; trust the delta, not raw time. [confirmed]** (`NanoGPT README.md` "Proof"; `.agents/skills/verify/SKILL.md`). Differences under ~0.4 s are treated as ties (`AGENTS.md`, Noise discipline).
4. **Measure your noise and log it. [confirmed]** The ledger records the same code scoring 3.2771 and then 3.2851 an hour later, a swing larger than the whole margin. The rule that follows: "NEVER promote or reject on a single near-gate validate" (`src/vm-base/snapshot/ledger.jsonl`, line 3).
5. **Cheapest-first screening pipeline. [confirmed]** compile-check → proxy (~5 min catastrophe screen, calibrated as *blind* to fine effects) → validate → verify, stopping at the first "no" (`AGENTS.md` step 4; `.agents/skills/proxy/SKILL.md`).
6. **Dead-end ledger with the reason and the recovery tried. [confirmed]** (`ledger.jsonl` line 4, `AGENTS.md` "Exploration is not failure"). There is also a bounded "recovery budget" (~2 follow-ups) for a promising idea that misses at first.
7. **One focused change per experiment, always copied from the current champion. [confirmed]** (`AGENTS.md` steps 2–3; `.agents/skills/new-experiment/`).

## 3. Transferable ideas for our five problems, ranked by expected value

EV estimates are mine **[inference]**. None of these came from a Muse Spark solution.

1. **Adopt the paired / worst-of-N / noise-ledger discipline before spending checks (all five problems). Highest EV, near-zero risk.**
   - Locally via `dev/gpurun`: interleave incumbent and candidate (A B A B …) in the same process, take the worst-of-N or median delta, and treat deltas under a measured noise floor as ties.
   - Keep one ledger line per idea with the reason it died. This directly saves okc checks (20/day). It also matches the official rule that final placement is a median of reruns (see `GROKBOT_answer_2026-10-27.md`).
2. **Gate every fast path with an explicit support check plus a general fallback (all five, especially the bf16 per-m dispatch). High EV as insurance.**
   - Pattern 2a-6: a hard-asserted specialization exists, but only behind a support check.
   - For us: every per-shape dispatch (m≤8 / 8<m≤128 / m>128, sliced unpooler, etc.) needs a correct, reasonable general path for nearby shapes, because held-out nearby-shape reruns are official.
3. **Epilogue fusion of the elementwise tail into the GEMM (decode_layer, prefill_layer, moe_w4a16). Medium-high EV.**
   - Pattern 2a-1: fold activation, residual add, and scale into the matmul epilogue so the intermediate never round-trips HBM. Each removed kernel also removes a graph node (~1 µs each at decode sizes).
   - Prefer extending kernels we already have over merging everything into one big kernel. Note the forum report that merging 12 kernels was slower.
4. **"Library for the bulk, small fused kernel for the delta" (attention_decode, decode_layer). Medium EV.**
   - Pattern 2a-5: keep FA3/FlashInfer (or our best decode kernel) for the main attention, and fuse what comes before or after it (RoPE/Q-FP8 cast before, output scaling or residual after) into one small kernel that writes in place onto the base output.
5. **Precompute index/bounds tables once (moe_w4a16 routing, attention_decode with variable lengths). Low-medium EV.**
   - Pattern 2a-7. In our setting, only *weight-derived* tables can go into `prepare()`. Anything that depends on the inputs must be built inside `kernel_fn` on the GPU, with no host sync, so it is graph-legal.
6. **"Store less, recover exactly" for weights in `prepare()` (bf16_proj, moe). Low EV, speculative.**
   - Pattern 2a-2 is the same idea family as our lossless 12-bit weight compression and the BF16 hi+lo split. Its lesson: prove exact recoverability (bit-exact round trip on all weights) before relying on it, then decode in-register.
   - Our current compressed-qkv idea (#4 in `IDEAS_2026-10-27.md`) already follows this. Nothing new to add beyond the "prove bit-exact" check.
7. **Separate TMA descriptors for unused or aliased buffers (any Triton TMA kernel). Low EV, tiny cost.** Pattern 2a-4. Use it if a Triton kernel with TMA descriptors starts showing serialization or odd codegen.

There is nothing here on small-m bf16 GEMV, split-K, stream-K, cluster reduction, PDL, or cuBLASLt pinning, so the ideas in `IDEAS_2026-10-27.md` stay as they are.

## 4. Risky under the contest rules

- **Shape-locked kernels.** The DC kernel asserts `H == 6, D == 128, B == 1` (`dc_triton_kernels.py` ~960). Copying that style into a contest kernel without a general fallback would risk failing or being flagged on held-out nearby shapes.
- **Algebraic rewrites that change rounding.** The trace-identity trick (2a-3) changes the reduction order of one scalar. That was fine in training. In our setting, folding scales into weights in `prepare()`, or reordering reductions, is *not* lossless and could break tolerance. Tolerances are unpublished, so test against local `reference.py`/`checks.py` with margin.
- **Touching the harness.** Both repos are explicit that the agent must not touch the timing or validation path. Our rules say the same. Nothing found suggests otherwise.
- **Exact-recovery claims.** "sqrt recovers pre exactly" relies on a value range ("throughout the model's finite activation range", champion `triton_kernels.py` comment). Any similar claim on our side needs an exhaustive bit-exact check over the real weights, not a sample.

## 5. Not done

- No code was copied into the project and nothing was run on the GPU. No okc check or submit was used.
- Did not verify that the GitHub user is the leaderboard leader.
- Did not read Open-Inference's full engine/planner code (no kernels there) or NanoGPT's `train_gpt.py` diff (269 diff lines; it covers training schedule and optimizer, not inference kernels).
