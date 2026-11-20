[Feature] Muse Spark: a Hopper WGMMA kernel for NVFP4 routed experts (RFC before a PR series)

### Checklist

- [x] This is a feature request, not a general question.
- [x] English.

### Motivation

On Hopper (8×H200, TP8/EP8), Muse Spark's NVFP4 routed experts run on Marlin. For the Open Kernel Challenge serving track we built a faster path, and we'd like to upstream it as a series of small PRs. Before we open them, we'd like your view on whether a second Hopper implementation of this contract is wanted, and where it should live.

The path has three steps, each planned as its own PR:

1. **The kernel.** For each chunk of up to 384 tokens, one cooperative sm_90a WGMMA launch fuses gate/up, SiLU, down, the post-expert norm and the top-8 weighted sum, with BF16 activations. At load, the NVFP4 codes and FP8 scales of one EP rank's 32 experts are permuted into one bank. The permutation is lossless.
2. **Regrouping large prefill calls** (at least 8,192 tokens). Routes are sorted by expert into 64-row slots, so each expert's weights are read once per 64 routed rows instead of once per 384-token chunk.
3. **GPU-resident planning and grouped projections.** Route counts and pass bounds stay on the GPU: no count copy to the host and no `.item()`. Two grouped launches replace about 46 cooperative ones for a uniform 16K-token call. The results are bit-identical to step 2.

Measured so far, on SGLang v0.5.23 or earlier, not yet on main:

| What | Result |
|---|---|
| Decode MoE op time per layer, one H200, CUDA-graph replay, kernel vs Marlin (earlier base `a55ab7d5`) | T=8: 87 vs 168 µs; T=32: 111 vs 186 µs; T=128: 176 vs 478 µs; T=256: 220 vs 653 µs |
| Step 3 vs step 2, one H200, real layer-59 weights | 1.30-1.36× per MoE call at 8K and 16K tokens; 72 of 72 comparisons bit-equal |
| End to end, the challenge's judge on 8×H200, v0.5.23 (throughput per GPU at stock's per-user speed, geomean over 1/4/16/32 users, relative to stock) | step 1, with an allocation-order fix: 1.125×; adding step 2: +4.0 %; adding step 3: +10.9 % |

The judge also compares outputs with stock SGLang; that check passed in every run. GPU memory stayed at or below stock. On non-Hopper GPUs, and on layers that don't fit the kernel, Marlin stays in use.

### Questions

1. Is a Muse-specific Hopper kernel welcome next to Marlin and the Humming proposal in #51768? Following "one implementation per contract", the first PR would include a table timing all three on current main at decode and prefill token counts.
2. Placement: we plan a JIT op under `sglang.kernels.ops.moe`, with `KernelSpec`, an SM90 `CapabilityRequirement` and a `forward_native` reference. Is that right, or should it go into `sgl-kernel`?
3. Selection: should it be a `--moe-runner-backend` value, or chosen automatically on eligible Hopper layers?
4. Does this split work: (a) the kernel op and its tests, with no model wiring; (b) the Muse Spark wiring; (c) regrouping; (d) GPU-resident planning and grouped projections?
5. The kernel tests need sm_90a, and run on one GPU with synthetic weights for one EP rank. Can they run on the H100 `1-gpu-large` runner?

### Related resources

- The kernel derives from keell0renz/muse-open-kernel-challenge (Apache-2.0), which carries copyright notices from alygg77 and vjeux; one pipeline idea is credited to zhebrak. The notices are kept in the files.
- Related: #51768 (Humming W4A16 for Muse Spark's experts on Hopper) and the current Marlin path in `python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py`.
- We built this for the Open Kernel Challenge serving track, using AI coding agents. Every number above comes from a measured run.
