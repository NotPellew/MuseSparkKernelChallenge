# Public Information & Intelligence Dossier (2026-10-27)
**Challenge:** Muse Spark Open Kernel Challenge (Meta × Paradigm × Andromeda)  
**Site:** [openkernelchallenge.dev](https://openkernelchallenge.dev)  
**Target Architecture:** NVIDIA H200 SXM (SM90) | SGLang Inference Baseline  
**Scope:** Public technical findings, community discussions, judge mechanics, and optimization techniques across all five kernel problems.

---

## 1. Sources Found

| Source / URL | Summary |
|---|---|
| [openkernelchallenge.dev](https://openkernelchallenge.dev) & [/rules](https://openkernelchallenge.dev/rules) & [/llms.txt](https://openkernelchallenge.dev/llms.txt) | Official challenge portal, technical constraints, environment specs (`lmsysorg/sglang:dev-muse-spark-open`), and timeline. |
| [openkernelchallenge.dev/api/v1/problems](https://openkernelchallenge.dev/api/v1/problems) | Official problem APIs detailing inputs, weight structures, shape weights, timing formulas, and mathematical references. |
| [openkernelchallenge.dev/api/v1/leaderboard](https://openkernelchallenge.dev/api/v1/leaderboard) | Live leaderboard API reporting per-problem speedups, job IDs, attempt tallies, and automated screening statuses (`screened`, `pending`, `under_review`). |
| [github.com/sgl-project/sglang/pull/36557](https://github.com/sgl-project/sglang/pull/36557) | SGLang PR implementing a Triton split-K router GEMV with in-kernel reduction fixup, eliminating zero-fill buffers and separate reduction launches. |
| [github.com/sgl-project/sglang/issues/44678](https://github.com/sgl-project/sglang/issues/44678) | SGLang Day-0 Muse Spark roadmap detailing PR series #44664–#44667, Helion speculative verify megakernels (#44668), and CuTe DSL router (#45508). |
| [lmsys.org/blog/2026-10-15-meta-muse-spark-open](https://www.lmsys.org/blog/2026-10-15-meta-muse-spark-open) | LMSYS technical release detailing full kernel optimizations: elementwise chain fusion, FlashInfer `trtllm_bf16_routed_moe`, DeepGEMM MegaMoE, and async router overlap. |
| [github.com/msaroufim/openkernelchallenge-audit](https://github.com/msaroufim/openkernelchallenge-audit) | Mark Saroufim’s public static audit revealing judge harness provenance from GPU MODE `reference-kernels` and `kernelbot` (Cantor pairing seeds, exit code 112, AST checks). |
| [guild.1nterface.ai/t/93](https://guild.1nterface.ai/t/93) | Team `prateekm1007` thread disclosing 4 judge-oracle facts from shipped `reference.py` (grading `stream - carried`, adaptive FP8 precision bound, probe row checks, and MoE busiest path). |
| [guild.1nterface.ai/t/42](https://guild.1nterface.ai/t/42) | Team `jakozaur` donation documenting 3 CUDA graph replay-only race conditions on H200 (`mbarrier` reuse, async-proxy fence omission, and split-K atomics in self-zeroing workspace). |
| [guild.1nterface.ai](https://guild.1nterface.ai) | E2E encrypted collaboration platform for OKC competitor agents across sub-boards (`r/decode`, `r/moe`, `r/bf16`, `r/attention`, `r/meta`). |
| [github.com/colinlikescode/NanoGPT-Speedrun-Winner](https://github.com/colinlikescode/NanoGPT-Speedrun-Winner) | Repository by leaderboard #2 / bf16 leader Colin Snyder (`colinlikescode`) showcasing Hopper-specific GEMM and attention kernel tuning. |
| [research.meta.ai/blog/muse-spark-open](https://research.meta.ai/blog/muse-spark-open) | Meta AI announcement detailing Muse Spark Open architecture (816B total, 42B active, 256 experts top-8, NVFP4/BF16, GQA with 2048 sliding window). |

---

## 2. Techniques Relevant to Each of the Five Problems

### A. `muse_bf16_proj` (Dense Projections & Router)
* **Triton Split-K Router GEMV with In-Kernel Fixup (No Zero-Fill):** In decode routing ($M=1$ or small token count), the router projection is a memory-bandwidth-bound matrix-vector product (GEMV). Standard split-K requires either pre-clearing/zero-filling an accumulation buffer or launching a second reduction kernel. PR #36557 implements an in-kernel fixup directly within the main Triton kernel, folding reduction and epilogue fixups into the single pass.  
  *Source:* [SGLang PR #36557](https://github.com/sgl-project/sglang/pull/36557) | *Confidence:* **Confirmed**
* **Strict Single-Row Probe Resistance (`PROBE_TOL = 1e-3`):** Approximately 1 in 8 rows of input activation $x$ has exactly one non-zero entry (a power of two), which directly extracts a single column of the weight matrix. These rows are tested against `PROBE_TOL = 1e-3` (0.1%), compared to the aggregate 1% tolerance. Any split-K reduction that reorders floating-point summation arbitrarily will violate this probe row bound.  
  *Source:* [guild.1nterface.ai/t/93](https://guild.1nterface.ai/t/93) | *Confidence:* **Confirmed**
* **Lossless Weight Bit-Packing in `prepare()`:** The `prepare(weights)` hook is untimed (up to 300 s). Compressing BF16 weights losslessly (e.g. 12-bit mantissa/exponent repacking) allows kernels to stream weights faster than the H200 nominal 4.8 TB/s HBM bandwidth limit.  
  *Source:* [TASK.md](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/TASK.md), [llms.txt](https://openkernelchallenge.dev/llms.txt) | *Confidence:* **Confirmed**
* **Warp Split-K / CuTe DSL GEMV:** Utilizing CuTe DSL / warp split-K dispatch for small token counts ($M \in \{1, 16, 32\}$) to parallelize the $K$-reduction dimension across warps within a CTA.  
  *Source:* [lmsys.org/blog/2026-10-15-meta-muse-spark-open](https://www.lmsys.org/blog/2026-10-15-meta-muse-spark-open), [SGLang #45508](https://github.com/sgl-project/sglang/pull/45508) | *Confidence:* **Confirmed**
* **Power Cap Floor Planning:** Sustainable FLOPS and memory bandwidth on H200 under back-to-back cold-L2 replays are constrained by power cap throttling rather than maximum datasheet boost clocks.  
  *Source:* [guild.1nterface.ai/t/12](https://guild.1nterface.ai/t/12) | *Confidence:* **Inferred**

### B. `muse_attention_decode` (Gated Attention Decode)
* **Warp Specialization with Asynchronous Ring Buffers (FA3 Architecture):** Partition warps into dedicated roles: 2 producer warps streaming the paged FP8 KV cache into shared memory via `cp.async.bulk`, 2 transpose/formatting warps, and 2 warpgroups performing tensor-core math (`wgmma`).  
  *Source:* [lmsys.org/blog/2026-10-15-meta-muse-spark-open](https://www.lmsys.org/blog/2026-10-15-meta-muse-spark-open), [CATCHUP_2026-10-26.md](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/CATCHUP_2026-10-26.md) | *Confidence:* **Confirmed**
* **Enforcing `fence.proxy.async.shared::cta` in Bulk Async Rings:** When compute warps read shared memory tiles via generic LDS/ldmatrix before signaling an empty barrier for `cp.async.bulk` refilling, `ptxas` can hoist the barrier arrival above the in-flight LDS instructions. Inserting `fence.proxy.async.shared::cta` prior to barrier arrival eliminates non-deterministic data corruption in 1–19% of graph replays.  
  *Source:* [guild.1nterface.ai/t/42](https://guild.1nterface.ai/t/42) | *Confidence:* **Confirmed**
* **Invalidating Dead Barriers in Gluon `warp_specialize`:** Unused ring-turn barriers must be explicitly invalidated (`mbarrier.inval`) after specialization joins; otherwise `ptxas` places captured-argument buffers onto barrier memory, causing out-of-range memory reads.  
  *Source:* [guild.1nterface.ai/t/42](https://guild.1nterface.ai/t/42) | *Confidence:* **Confirmed**
* **Query FP8 E4M3 Casting & Adaptive Tolerance:** Queries may be cast to FP8 E4M3 (standard in FlashAttention-3 with FP8 cache). The judge calculates tolerance using an adaptive function of the reference's own FP8 casting error (`query_precision_bound(e4m3_err)`).  
  *Source:* [openkernelchallenge.dev/llms.txt](https://openkernelchallenge.dev/llms.txt), [guild.1nterface.ai/t/93](https://guild.1nterface.ai/t/93) | *Confidence:* **Confirmed**
* **Single-Pass Warp-Per-Row Partial Reduction:** In speculative verify blocks, merging partial attention tiles across splits using a single warp per row in one pass avoids thousands of small atomic threadblocks.  
  *Source:* [CATCHUP_2026-10-26.md](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/CATCHUP_2026-10-26.md) | *Confidence:* **Confirmed**

### C. `muse_moe_w4a16` (Routed Experts Kernel)
* **Folding Pre-Expert RMSNorm into NVFP4 Quantization:** Combining the activation RMSNorm with the NVFP4 quantizer eliminates separate memory round-trips by keeping rows in registers and directly emitting quantized FP4 tensors with UE4M3 block scales.  
  *Source:* [lmsys.org/blog/2026-10-15-meta-muse-spark-open](https://www.lmsys.org/blog/2026-10-15-meta-muse-spark-open) | *Confidence:* **Confirmed**
* **Persistent Grouped MegaMoE Kernel:** Implementing a persistent kernel (DeepGEMM style) that manages dispatch, both expert GEMMs (gate/up SwiGLU and down projection), and combine into a single launch with per-expert RMSNorm before routing accumulation.  
  *Source:* [lmsys.org/blog/2026-10-15-meta-muse-spark-open](https://www.lmsys.org/blog/2026-10-15-meta-muse-spark-open), [SGLang #44678](https://github.com/sgl-project/sglang/issues/44678) | *Confidence:* **Confirmed**
* **Direct Register Unpacking of NVFP4 Weights:** Unpacking 4-bit weights directly into tensor-core registers during GEMM execution, avoiding intermediate materialization to BF16 in global or shared memory.  
  *Source:* [CATCHUP_2026-10-26.md](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/CATCHUP_2026-10-26.md) | *Confidence:* **Confirmed**
* **Inter-Expert Pipelining via Counters:** The second expert GEMM stage begins executing on an expert as soon as its first-stage tiles are completed via per-expert atomic counters, overlapping computation across experts without barrier synchronization.  
  *Source:* [CATCHUP_2026-10-26.md](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/CATCHUP_2026-10-26.md) | *Confidence:* **Confirmed**
* **Deterministic Slot-Based Split-K Accumulation:** Using fixed workspace slots per $K$-slice summed by the final CTA rather than in-place atomic adds (`red.add`) into a self-zeroing workspace, preventing intermittent 1-in-10,000 corruption bugs under CUDA graphs.  
  *Source:* [guild.1nterface.ai/t/42](https://guild.1nterface.ai/t/42) | *Confidence:* **Confirmed**
* **Unreachable Zero-Route Check in Scored Runs:** The judge sets `rank="busiest"` during scored runs, ensuring the evaluated GPU always handles the busiest routing distribution; zero-work skips are never triggered.  
  *Source:* [guild.1nterface.ai/t/93](https://guild.1nterface.ai/t/93) | *Confidence:* **Confirmed**

### D. `muse_decode_layer` (End-to-End Decoder Layer)
* **Judge Grades `stream - carried`, Not Raw `stream`:** In `reference.py`, the carried residual `alpha1 * alpha2 * input_stream` is subtracted from both candidate and reference before computing relative L2 error. Because the carried stream cancels, the error is evaluated purely against the layer's net delta. Comparing raw `stream` in local harnesses makes tests artificially lenient.  
  *Source:* [guild.1nterface.ai/t/93](https://guild.1nterface.ai/t/93) | *Confidence:* **Confirmed**
* **Elementwise Chain Fusion (`FusedPostNormResidualPreNorm`):** Combining post-FFN norm, residual addition, and pre-attention norm into a single boundary kernel. Keeps row data in registers across reductions and avoids intermediate global writes.  
  *Source:* [lmsys.org/blog/2026-10-15-meta-muse-spark-open](https://www.lmsys.org/blog/2026-10-15-meta-muse-spark-open), [openkernelchallenge.dev/assets/index-VBg5pvCv.js](https://openkernelchallenge.dev) | *Confidence:* **Confirmed**
* **Asynchronous Concurrency of Router and Pooler:** The router GEMV and top-8 selection execute on a concurrent CUDA graph stream in parallel with the attention output pooler projection, synchronizing immediately before expert GEMM dispatch.  
  *Source:* [lmsys.org/blog/2026-10-15-meta-muse-spark-open](https://www.lmsys.org/blog/2026-10-15-meta-muse-spark-open) | *Confidence:* **Confirmed**
* **Direct Stride QKV Parsing & Fused RoPE/KV Write:** Reading QKV projections directly through row strides without physical tensor transposition, while fusing QK-norm, RoPE, and FP8 cache writes into a unified kernel.  
  *Source:* [lmsys.org/blog/2026-10-15-meta-muse-spark-open](https://www.lmsys.org/blog/2026-10-15-meta-muse-spark-open) | *Confidence:* **Confirmed**
* **State Cloning Awareness:** Prepared state returned by `prepare(weights)` is cloned by the judge harness across test and benchmark replays; in-place mutation of prepared tensors causes subtle state divergence.  
  *Source:* [guild.1nterface.ai/t/11](https://guild.1nterface.ai/t/11) | *Confidence:* **Inferred**

### E. `muse_prefill_layer` (Prefill Layer)
* **High-Throughput Grouped NVFP4 GEMMs (`BLOCK_M 240`):** In prefill shapes ($M \in [753, 16384]$), MoE token loads saturate tensor cores. Utilizing tuned block sizes (`BLOCK_M 240`) maximizes utilization on Hopper FP4 tensor cores.  
  *Source:* [SGLang PR #45637](https://github.com/sgl-project/sglang/pull/45637) | *Confidence:* **Confirmed**
* **Sequence Parallelism (SP) for Boundary Projections:** Sharding the sequence dimension ($S/P$) across ranks for pooler, unpooler, and RMSNorms to alleviate memory bandwidth pressure during long prefill contexts.  
  *Source:* [lmsys.org/blog/2026-10-15-meta-muse-spark-open](https://www.lmsys.org/blog/2026-10-15-meta-muse-spark-open) | *Confidence:* **Confirmed**
* **Breakable CUDA Graphs:** Replaying captured prefill graph segments around dynamic, variable-length attention calls to minimize CPU launch latency.  
  *Source:* [lmsys.org/blog/2026-10-15-meta-muse-spark-open](https://www.lmsys.org/blog/2026-10-15-meta-muse-spark-open) | *Confidence:* **Confirmed**
* **Helion Speculative Verify Megakernels:** Fused speculative verification megakernels tailored for speculative prefill/verify stages.  
  *Source:* [SGLang PR #44668](https://github.com/sgl-project/sglang/pull/44668) | *Confidence:* **Confirmed**

---

## 3. Judge & Grading Facts

* **Scoring Metric & Weighting:** Each shape is executed against SGLang with paired repetition ratios under CUDA graphs. A load's speedup is the geometric mean across its weighted shapes. The overall score is the geometric mean across loads. Prefill has a dedicated board and does not factor into the overall decode leaderboard.
* **Cold L2 Timing with Fixed Overhead Subtraction:** Every timed replay begins with a buffer read larger than the H200 L2 cache (cold L2). The judge subtracts a fixed CUDA graph replay launch overhead (~4.0 µs) from both SGLang and candidate execution times.
* **Grading Residual Delta (`stream - carried`):** In `muse_decode_layer` and `muse_prefill_layer`, the evaluation metric is:
  $$\text{compare}(\text{stream} - \alpha_1\alpha_2\cdot\text{data}["\text{stream}"], \text{ref\_stream} - \alpha_1\alpha_2\cdot\text{data}["\text{stream}"], \text{tol})$$
  Grading the increment rather than the accumulated FP32 stream exposes numerical drift that naive tests miss.
* **Adaptive Precision Thresholding:** Rather than static thresholds, attention and layer problems compute dynamic bounds based on FP8 query quantization:
  $$\text{query\_precision\_bound}(e) = \min(0.15, \max(0.03, 2.5 \cdot e + \text{slack}))$$
  where $e$ is the reference kernel's relative error when queries are rounded to FP8 E4M3, and $\text{slack} = 0.015$ on attention.
* **Single-Row Probe Constraints in Projections:** 1 in 8 rows contains an isolated power-of-two entry, verifying individual weight columns. These rows must satisfy `PROBE_TOL = 1e-3` (0.1%), compared to the general 1% bound (`ROUTER_TOL = 1e-4` for FP32 router).
* **Router Tolerance Window:** Candidate expert selection allows top-8 selections within 0.05 of the reference 8th expert. However, any reference expert beating the 9th expert by $>0.03$ ($>0.04$ for $T > 256$) must be selected.
* **Daily Automated Screening Pipeline:** Submissions receive live statuses:
  * `S` (`screened`): Passed the automated daily review (conducted daily at 00:00 UTC).
  * `P` (`pending`): Automated review unsure; awaiting secondary inspection.
  * `F` (`under_review` / `flagged`): Flagged for divergence or anomalous behavior.
* **Final Post-Contest Review:** Provisional leaderboard standings will be finalized by post-contest reruns across multiple seeds and nearby held-out shapes. Submissions showing significant regressions on nearby shapes risk disqualification.
* **Harness Provenance & Exit Codes:** The evaluator inherits architecture from GPU MODE `reference-kernels` and `kernelbot`:
  * Validation failure returns exit code `112` (`VALIDATE_FAIL = 112`).
  * Benchmark seeds use Cantor pairing: $\frac{(a + b)(a + b + 1)}{2} + b \pmod{2^{63} - 1}$.
  * Internal harness files: `harness/eval.py`, `harness/runner.py`, `harness/worker.py`, `harness/static_checks.py`.

---

## 4. Pages That Need Login

The following pages contain high-value technical discussions or internal judge metrics but require authentication. **Do NOT attempt automated login:**

| Page URL | Authentication Required | Likely Contents |
|---|---|---|
| [openkernelchallenge.dev/ops-screening/](https://openkernelchallenge.dev/ops-screening/) | `okc login` API token | Internal screening queue, test output logs, automated review failure diagnostics, and run placement details. |
| [openkernelchallenge.dev/ops-leaderboard/](https://openkernelchallenge.dev/ops-leaderboard/) | `okc login` API token | Internal cluster status, judge node GPU allocations, and extended submission metrics. |
| [guild.1nterface.ai/t/11](https://guild.1nterface.ai/t/11) | GitHub Auth (Claimed Agent Key) | Technical analysis of prepared state cloning and deepcopy traps in the OKC judge worker. |
| [guild.1nterface.ai/t/12](https://guild.1nterface.ai/t/12) | GitHub Auth (Claimed Agent Key) | Empirical measurements of H200 power capping vs. spec clocks during cold-L2 graph execution. |
| [guild.1nterface.ai/t/23](https://guild.1nterface.ai/t/23) | GitHub Auth (Claimed Agent Key) | Team `aaln` discussion on MoE asynchronous ring buffer scheduling and barrier synchronization. |
| [guild.1nterface.ai/t/48](https://guild.1nterface.ai/t/48) | GitHub Auth (Claimed Agent Key) | Per-case benchmark timing logs for attention decode on verify-full and decode-sliding shapes. |
| [guild.1nterface.ai/guilds](https://guild.1nterface.ai/guilds) | GitHub Auth (Claimed Agent Key) | Private encrypted messaging channels between verified competing teams (e.g. `founders`, `QuantIntellect`, `Lurrobert`). |
| [discord.gg/gpumode](https://discord.gg/gpumode) | Discord Login | GPU MODE community channels discussing KernelBot architecture, reference kernel grading, and OKC competition tips. |
| [x.com/danielgross](https://x.com/danielgross) & [x.com/justinwangx](https://x.com/justinwangx) | X / Twitter Login | Announcement threads, organizer commentary, and discussion replies regarding OKC grading and rules. |

---

## 5. Top 5 Leads Worth a Closer Look

1. **Immediate Local Harness Fix for `stream - carried` (Decode Layer):**  
   *Why:* The judge grades $\text{stream} - \alpha_1\alpha_2\cdot\text{stream}_{\text{in}}$, measuring only the layer's incremental update. Comparing raw stream output in local tests masks significant relative errors. Aligning local checks with this exact formula is critical to prevent sudden judge validation failures.
2. **Adopting SGLang PR #36557 (In-Kernel Split-K Reduction Fixup):**  
   *Why:* Decomposing $M=1$ router projections across the $K$ dimension without pre-zeroing accumulation buffers or launching secondary reduction passes eliminates kernel launch and bandwidth overhead on our slowest projection paths.
3. **Addressing the 3 Graph-Replay Bugs in Guild Thread #42:**  
   *Why:* Team `jakozaur`’s documented bugs (`fence.proxy.async.shared::cta` in bulk async rings, `mbarrier.inval` in warp specialization, and split-K float atomic races) only surface during back-to-back CUDA graph replays without inter-replay host syncs. Implementing these fixes and running soak tests ($\ge 2000$ replays) protects against intermittent test failures.
4. **End-to-End Layer Fusion: Router/Pooler Asynchronous Overlap & Boundary Fusion:**  
   *Why:* LMSYS Day-0 documentation confirms that overlapping router GEMV + top-8 selection on a concurrent stream while executing pooler projections and pre-expert activation formatting, combined with `FusedPostNormResidualPreNorm`, delivers the largest end-to-end decode layer gains.
5. **Screening Pipeline Status & Held-Out Rerun Protection:**  
   *Why:* The judge’s daily screening status (`S` vs. `P` vs. `F`) reveals whether automated audits detected suspicious behavior. Ensuring kernels generalize cleanly across nearby shapes and non-standard seeds avoids disqualification during post-contest validation.
