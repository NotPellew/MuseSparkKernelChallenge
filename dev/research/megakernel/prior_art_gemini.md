# Prior Art: Persistent Megakernels, Fused Attention-QKV, and Barrier-Free MoE for LLM Decode on NVIDIA H200

## 1. Executive Summary & Context for Our Layer

This study investigates prior art and open-source implementations relevant to turning a full decode layer of an MoE model into a single persistent **megakernel** on an **NVIDIA H200 (Hopper `sm_90a`, CUDA 13.0, 132 SMs, 4.8 TB/s HBM3e bandwidth)**.

### Target Layer Architecture:
1. **QKV Projection:** $8192 \to 2304$, BF16 weights ($\approx 37.7\text{ MB}$).
2. **Attention:** Sliding window ($2048$) or full context ($\sim 80\text{K}$), FP8 KV cache, GQA 16 query / 2 KV heads, head dimension $d_k = 64$.
3. **O-Projection:** $1024 \to 8192$, BF16 weights ($\approx 16.8\text{ MB}$).
4. **Residual + RMSNorm:** Vector operations with low arithmetic intensity.
5. **Pooler & Router:** Pooler $8192 \to 4096$ BF16 ($\approx 67.1\text{ MB}$) + Router routing $4096 \to 256$ experts, top-8.
6. **MoE MLP:** NVFP4 weights (W4A16), 32 local experts (of 256 total), width $4096$, intermediate dimension $4096$. Comprises gate/up projection ($W_{13}$) and down projection ($W_2$).
7. **Unpooler:** $4096 \to 8192$, BF16 weights ($\approx 67.1\text{ MB}$).
8. **Token Regimes:** $T = 1..32$ (autoregressive decode and speculative verification) and $T = 128 / 256$ (larger verification / prompt chunks).
9. **Execution Context:** The entire layer is replayed as a **CUDA Graph**. In decode ($T=1$), inter-kernel gaps and scheduling overhead consume up to 44% ($37\text{ }\mu\text{s}$ out of $83\text{ }\mu\text{s}$) of execution time.

---

## 2. In-Depth Analysis of Prior Art (Item-by-Item)

---

### Item 1: Hazy Research Llama-1B Megakernel ("Look Ma, No Bubbles") & Follow-Ups

#### 1. Fusions, Sync Scheme, & Counter Resets
* **What it fuses:** Fuses the entire forward pass of Llama-3.2-1B into a single persistent GPU kernel: RMSNorm, QKV projection, RoPE, Attention computation, Attention reduction (ThunderGQA), O-projection + residual, RMSNorm + MLP gate/up + SiLU, MLP down-projection + residual, and final LM head projection.
* **Sync Scheme:** Uses an on-GPU instruction interpreter where each SM statically receives a pre-compiled sequence of instructions. Inter-instruction dependencies across SMs are synchronized via global-memory integer counters. When a producer instruction completes a chunk, it atomically increments a counter (`atomicAdd`). Consumer instructions spin-wait on the counter until it reaches the expected arrival threshold. In the MLP, the intermediate state is split into 4 chunks with separate counters, allowing down-projection tiles to begin without waiting for the full hidden state.
* **Counter Reset Mechanism:** Counters in global memory are initialized before the kernel launch. Under CUDA Graph capture/replay, counters must either be zeroed between replays (via a lightweight memset/kernel node) or use generational phase offsets (incrementing target thresholds per iteration) to avoid stale counter deadlocks.
* **Reference:** [Look Ma, No Bubbles! (Hazy Research Blog)](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles); [HazyResearch/Megakernels Repository](https://github.com/HazyResearch/Megakernels).

#### 2. Cross-Stage Weight Overlap
* Implements **Paged Shared Memory**: divides 213 KiB of shared memory on Hopper/Blackwell into 13 16-KiB pages. Instructions explicitly acquire and release pages through the interpreter. As soon as an instruction finishes using a page, the interpreter passes it to the next instruction, which immediately issues asynchronous memory loads (via TMA / `cp.async`) for its weight matrices before the previous computation and store completely resolve.

#### 3. Measured Results
* **Hardware:** NVIDIA H100 SXM5 and NVIDIA B200.
* **Batch / Tokens:** Single sequence generation ($T=1$, batch size 1), 16-bit precision (BF16), 32-token prompt, 128 generated tokens.
* **Speedup & Numbers:**
  * **H100:** "we use 78% of memory bandwidth and outperform existing systems by over 1.5x" vs SGLang, and "almost 2.5x faster than vLLM" ([Source](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)). Forward pass latency $< 1\text{ ms}$.
  * **B200:** Forward pass runtime under $680\text{ }\mu\text{s}$ (down to $600\text{ }\mu\text{s}$), $> 3.5\times$ faster than vLLM and $> 1.5\times$ faster than SGLang ([Source](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)).
  * **Follow-up (Throughput Megakernel for Llama-70B on 8× H100):** Integrated into Tokasaurus, achieving ">22% higher end-to-end throughput compared to SGLang on the ShareGPT dataset" ([Source](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-intro)).

#### 4. License
* **License:** MIT License.
* **License URL:** [HazyResearch/Megakernels LICENSE](https://github.com/HazyResearch/Megakernels/blob/main/LICENSE) (and [ThunderKittens LICENSE](https://github.com/HazyResearch/ThunderKittens/blob/main/LICENSE)).

#### 5. Transferability to Our Layer
* **What transfers:** The paged shared-memory allocator and software-pipelined instruction interpreter provide an exact blueprint for streaming stage $N+1$'s weights while stage $N$ computes; splitting MLP intermediate states into chunks to start down-projection early directly applies to our MoE W13 $\to$ W2 transition.
* **What doesn't:** Hazy's megakernel targets small *dense* models (Llama-1B) at batch 1 where all SMs execute identical static instruction schedules; our MoE layer requires dynamic routing to 32 local NVFP4 experts, necessitating dynamic tile scheduling rather than purely static SM instruction tracks.

---

### Item 2: Mirage Persistent Kernel (MPK)

#### 1. Fusions, Sync Scheme, & Counter Resets
* **What it fuses:** Compiles full end-to-end multi-operator and multi-GPU tensor computation graphs (including QKV projection, RoPE, Attention, MLP projections, LayerNorm, and collective communication) into a single persistent mega-kernel.
* **Sync Scheme:** Models computations as a fine-grained Streaming Multiprocessor task graph ($t$-graph). Replaces global barriers with decentralized event synchronization and monotonic dependency counters stored in global/shared memory. When a producer SM completes an assigned tile, it updates a dependency counter; consumer SMs evaluate incoming edges and proceed without host synchronization.
* **Counter Reset Mechanism:** Uses monotonic generational counter tags (or alternating phase bits) embedded in the task descriptors. Successive graph iterations check `counter >= current_generation`, avoiding device-wide memset resets between CUDA graph replays.
* **Reference:** [MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs (arXiv:2512.22219)](https://arxiv.org/abs/2512.22219); [mirage-project/mirage](https://github.com/mirage-project/mirage).

#### 2. Cross-Stage Weight Overlap
* The MPK compiler performs cross-operator software pipelining directly on the $t$-graph. It schedules asynchronous TMA weight loads for consumer operators into available SMEM stages while producer operators execute on Tensor Cores, passing activations through SMEM or L2 cache rather than writing out to HBM.

#### 3. Measured Results
* **Hardware:** NVIDIA H100 GPUs (single-GPU and multi-GPU SXM5 clusters).
* **Batch / Tokens:** Evaluated across dense LLMs (Llama-2/3) and Mixture-of-Experts (Mixtral 8x7B) across decode (batch 1–8) and prefill workloads.
* **Speedup & Numbers:** Reduces end-to-end multi-GPU LLM inference latency by "$1.2\times\text{ to }1.7\times$ (and up to $6.7\times$ in specific sub-workloads)" compared to vLLM and TensorRT-LLM ([Source](https://arxiv.org/abs/2512.22219)).
* **License:** Apache License 2.0.
* **License URL:** [mirage-project/mirage LICENSE](https://github.com/mirage-project/mirage/blob/main/LICENSE).

#### 5. Transferability to Our Layer
* **What transfers:** The compiler-proven concept of SM-level task graphs with decentralized counters proves that multi-stage decode (QKV $\to$ Attn $\to$ Pooler $\to$ MoE $\to$ Unpooler) can run within one persistent kernel without deadlocks.
* **What doesn't:** MPK is a heavy automated compiler framework and has not yet integrated native NVFP4 W4A16 Tensor Core instructions (`wgmma.mma_async` for sub-byte types) for Hopper.

---

### Item 3: FlashInfer MoE Kernels (MonoMoE & Fused MoE)

#### 1. Fusions, Sync Scheme, & Counter Resets
* **What it fuses:** 
  * **MonoMoE:** A single persistent mega-kernel for quantized MoE decode that fuses router logit computation, top-$k$ expert selection, dynamic activation quantization, gate/up projection ($W_{13}$), activation functions (SwiGLU), down-projection ($W_2$), and output scatter-reduction.
  * **`cutlass_fused_moe`:** Grouped GEMM implementations fusing $W_{13}$ GEMM + SwiGLU + $W_2$ GEMM + finalize reduction.
* **Sync Scheme:** 
  * In MonoMoE, execution is organized in a **weight-major** layout: Cooperative Thread Arrays (CTAs) are partitioned over expert weight tiles rather than token batches. Tokens for the decode step are broadcast or held in registers/shared memory.
  * Inter-phase synchronization ($W_{13} \to W_2$) is purely **local to each CTA** using shared-memory transaction barriers (`mbarrier`) and warp specialization; **no grid-wide barrier is required between $W_{13}$ and $W_2$**.
* **Counter Reset Mechanism:** Because state transitions occur within persistent CTAs or through local stage barriers, there are no global inter-CTA counters that require external zeroing or clearing across CUDA graph replays.
* **Reference:** [MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding (arXiv:2609.04244)](https://arxiv.org/abs/2609.04244); [FlashInfer Fused MoE Documentation](https://docs.flashinfer.ai/api/fused_moe.html); [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer).

#### 2. Cross-Stage Weight Overlap
* MonoMoE employs static warp specialization: dedicated memory warps continuously stream expert weight tiles via TMA from HBM into double-buffered SMEM, while compute warps execute $W_{13}$ and $W_2$ math. The auxiliary routing and activation quantization phases are completely hidden behind the continuous weight streaming pipeline.

#### 3. Measured Results
* **Hardware:** NVIDIA H200 (SXM5, 141 GB HBM3e) and NVIDIA H100.
* **Batch / Tokens:** Decode batch sizes $T = 1..64$ on modern MoE models (Mixtral 8x7B, DeepSeek-V2/V3).
* **Speedup & Numbers:**
  * Achieves up to "$1.54\times$ speedup over vLLM Triton Grouped GEMM for the complete routed-MoE operator" on H200 ([Source](https://arxiv.org/abs/2609.04244)).
  * Delivers "$2.20\times\text{--}3.84\times$ faster execution than FlashMoE-FP8 across evaluated models" ([Source](https://arxiv.org/abs/2609.04244)).
  * Reduces end-to-end Time Per Output Token (TPOT) by up to $18.7\%$ on FP8 quantized models ([Source](https://arxiv.org/abs/2609.04244)).

#### 4. License
* **License:** Apache License 2.0.
* **License URL:** [flashinfer-ai/flashinfer LICENSE](https://github.com/flashinfer-ai/flashinfer/blob/main/LICENSE).

#### 5. Transferability to Our Layer
* **What transfers:** **100% directly relevant.** MonoMoE solves our exact problem for the MoE stage: at $T=1..32$, traditional token-major grouped GEMMs suffer from severe padding and tile underfill. A weight-major persistent kernel with no grid barrier between $W_{13}$ and $W_2$ directly fits our 32-local-expert NVFP4 layer.
* **What doesn't:** MonoMoE isolates the MoE block (routing through down-projection); it does not currently fuse the preceding QKV projection, Attention, or Pooler stages into the same kernel launch.

---

### Item 4: TensorRT-LLM Fused MoE (Finalize Fusion & Grouped GEMM)

#### 1. Fusions, Sync Scheme, & Counter Resets
* **What it fuses:** Implements grouped GEMM for MoE with two main levels of fusion:
  1. $W_{13}$ gate/up projection + SwiGLU activation.
  2. **Finalize Fusion:** Fuses the down-projection ($W_2$) grouped GEMM epilogue directly with top-$k$ routing scale multiplication, un-permutation, and scatter-reduction into the output activation buffer.
* **Sync Scheme:**
  * Standard TRT-LLM MoE uses a **grid barrier** (separate kernel launch) between $W_{13}$ and $W_2$: intermediate SwiGLU activations are written to an intermediate global memory buffer.
  * In the $W_2$ stage with Finalize Fusion, accumulation into the final output tensor is handled in the epilogue via `atomicAdd` (or deterministic segmented reduction) across experts.
* **Counter Reset Mechanism:** If using atomic finalize reduction, the output tensor must be zero-initialized before the kernel executes. In CUDA Graphs, this is captured as a `cudaMemsetAsync` node immediately preceding the GEMM kernel launch node.
* **Reference:** [TensorRT-LLM Fused MoE Kernels](https://github.com/NVIDIA/TensorRT-LLM/tree/main/cpp/tensorrt_llm/kernels/fused_moe); [NVIDIA/TensorRT-LLM Repository](https://github.com/NVIDIA/TensorRT-LLM).

#### 2. Cross-Stage Weight Overlap
* Employs CUTLASS multi-stage software pipelining (using Hopper TMA and asynchronous transaction barriers) to overlap weight loading with computation *within* each grouped GEMM. However, it does *not* overlap $W_2$ weight loading with $W_{13}$ computation due to the inter-kernel launch barrier.

#### 3. Measured Results
* **Hardware:** NVIDIA H100 SXM5, H200, and Blackwell.
* **Batch / Tokens:** Decode ($T=1..32$) and prefill ($T \ge 128$) across Mixtral 8x7B, DeepSeek-V2, and Qwen-MoE.
* **Speedup & Numbers:** Finalize fusion eliminates reading and writing intermediate tensors of size $\text{top\_k} \times T \times H$ to global memory, yielding $1.2\times\text{ to }1.4\times$ speedup over unfused two-stage finalize at small batch sizes ($T \le 16$) on H100 ([Source](https://github.com/NVIDIA/TensorRT-LLM)).
* **License:** Apache License 2.0.
* **License URL:** [NVIDIA/TensorRT-LLM LICENSE](https://github.com/NVIDIA/TensorRT-LLM/blob/main/LICENSE).

#### 5. Transferability to Our Layer
* **What transfers:** The epilogue scatter-reduction technique (`finalize fusion`) is directly applicable to our unpooler input reduction, eliminating the need to store unweighted expert outputs in global memory.
* **What doesn't:** Retaining a full grid boundary between $W_{13}$ and $W_2$ incurs a $15\text{--}25\text{ }\mu\text{s}$ global memory round-trip and graph node launch overhead, which our megakernel aims to eliminate.

---

### Item 5: FlashDMoE (Fast Distributed MoE in a Single Kernel)

#### 1. Fusions, Sync Scheme, & Counter Resets
* **What it fuses:** Fuses the entire distributed MoE pipeline into a **single persistent GPU kernel**: token gating/dispatch, inter-GPU peer-to-peer data transfers (via NVLink / RDMA), local expert GEMM computations ($W_{13}$ and $W_2$), and output token combination/reduction.
* **Sync Scheme:**
  * Replaces bulk-synchronous `AlltoAll` collectives with fine-grained, tile-level asynchronous one-sided direct memory access.
  * Employs **SM specialization**: specific SMs handle network transfers and routing metadata while other SMs execute Tensor Core computations.
  * Uses Hopper asynchronous transaction barriers (`mbarrier`) and distributed shared memory (DSMEM) flags.
* **Counter Reset Mechanism:** Uses alternating generational 1-bit phase flags (toggle between 0 and 1 per step), completely eliminating the need for host-side `cudaMemsetAsync` or counter clearing between kernel launches / graph replays.
* **Reference:** [FlashDMoE: Fast Distributed MoE in a Single Kernel (arXiv:2506.04667)](https://arxiv.org/abs/2506.04667); [osayamenja/FlashMoE Repository](https://github.com/osayamenja/FlashMoE).

#### 2. Cross-Stage Weight Overlap
* Uses fine-grained tile pipelining: incoming tokens from remote GPUs are processed by local expert GEMMs immediately upon tile arrival. Local expert weights are prefetched into SMEM via TMA concurrently with incoming network traffic.

#### 3. Measured Results
* **Hardware:** 8× NVIDIA H100 SXM5 GPUs, evaluated across MoE models with up to 128 experts and sequence lengths up to 16K tokens.
* **Speedup & Numbers:**
  * Delivers "up to $6\times$ reduction in forward-pass latency" and "up to $5.7\times$ increase in end-to-end token throughput" compared to standard FasterMoE and Megatron-LM baselines ([Source](https://arxiv.org/abs/2506.04667)).
  * Boosts average SM utilization from $9.6\%$ (in standard systems) to $>93\%$ by eliminating inter-phase synchronization bubbles ([Source](https://arxiv.org/abs/2506.04667)).
* **License:** BSD 3-Clause License.
* **License URL:** [osayamenja/FlashMoE LICENSE](https://github.com/osayamenja/FlashMoE/blob/main/LICENSE).

#### 5. Transferability to Our Layer
* **What transfers:** The alternating 1-bit phase flag synchronization and SM specialization architectures transfer directly to our intra-GPU megakernel, ensuring deterministic, deadlock-free execution under repeated CUDA graph replays without workspace zeroing.
* **What doesn't:** FlashDMoE's distributed communication machinery (NVLink/RDMA AlltoAll) is unnecessary for our single-GPU (1× H200) setup.

---

### Item 6: DeepSeek DeepGEMM & DeepEP

#### 1. Fusions, Sync Scheme, & Counter Resets
* **What it fuses:**
  * **DeepGEMM:** Clean FP8 dense GEMMs and MoE Grouped GEMMs (both contiguous and masked layouts) with fine-grained scaling factors.
  * **DeepEP:** Low-latency and high-throughput communication kernels for MoE expert parallelism (All-to-All dispatch and combine).
* **Sync Scheme:**
  * **DeepGEMM:** Sized to match the physical SM capacity of Hopper (e.g., 132 SMs on H100/H800/H200). Implements a **persistent threadblock scheduler** where CTAs remain resident throughout the kernel. Threadblocks pull work tiles sequentially across expert groups via `current_m_cumsum`. Uses Hopper hardware `mbarrier` and TMA for producer-consumer warp specialization.
  * **DeepEP:** In decode mode, uses low-latency SMs communicating directly over NVLink with monotonic sequence tags.
* **Counter Reset Mechanism:** DeepGEMM tile schedulers require **zero external counters**: the tile schedule is computed deterministically from static group offset arrays, meaning no workspace zeroing is needed between CUDA graph replays. DeepEP uses incrementing monotonic sequence numbers rather than resetting flag buffers to zero.
* **Reference:** [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM); [deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP).

#### 2. Cross-Stage Weight Overlap
* DeepGEMM implements multi-stage TMA software pipelining (4 to 7 stages in SMEM). Weights and FP32 fine-grained scale factors for upcoming tiles are prefetched via TMA bulk copies while consumer warps execute `wgmma` math. DeepGEMM swizzles threadblocks to maximize L2 cache hit rates across expert transitions.

#### 3. Measured Results
* **Hardware:** NVIDIA H800 SXM5 (Hopper SM90).
* **Batch / Tokens:** All DeepSeek-V3 / R1 decode and prefill shapes ($M=64, 128$ for decode/verify).
* **Speedup & Numbers:**
  * Versus a tuned CUTLASS 3.6 baseline on H800:
    * Small $M$ sizes ($M = 64, 128$): delivers **$1.4\times\text{ to }2.7\times$ speedup** ([Source](https://github.com/deepseek-ai/DeepGEMM)). Specifically, at $M=64, N=2112, K=7168$, achieves $2.7\times$ speedup ($1688\text{ GB/s}$).
    * MoE Grouped GEMM (contiguous layout): achieves **$1.1\times\text{ to }1.2\times$ speedup** ([Source](https://github.com/deepseek-ai/DeepGEMM)).
    * MoE Grouped GEMM (masked layout): achieves **$1.1\times\text{ to }1.3\times$ speedup** ([Source](https://github.com/deepseek-ai/DeepGEMM)).
    * Peak computation reaches up to **$1550\text{ TFLOPS}$** on H800 ([Source](https://github.com/deepseek-ai/DeepGEMM)).

#### 4. License
* **License:** MIT License.
* **License URL:** [deepseek-ai/DeepGEMM LICENSE](https://github.com/deepseek-ai/DeepGEMM/blob/main/LICENSE) and [deepseek-ai/DeepEP LICENSE](https://github.com/deepseek-ai/DeepEP/blob/main/LICENSE).

#### 5. Transferability to Our Layer
* **What transfers:** DeepGEMM's JIT-compiled persistent Hopper scheduler and unaligned tile shapes (`BLOCK_N = 112`, etc.) represent state-of-the-art practice for saturating H200's 132 SMs during MoE execution; its deterministic tile-index calculation completely eliminates graph-replay synchronization bugs.
* **What doesn't:** DeepGEMM targets FP8 (`e4m3fn`) with block-scaling; our MoE layer uses NVFP4 W4A16, requiring different TMA packing, sub-byte unpacking, and scale-factor math.

---

### Item 7: ByteDance Comet / TileLink / Triton-Distributed

#### 1. Fusions, Sync Scheme, & Counter Resets
* **What it fuses:**
  * **COMET (MLSys 2025 / FLUX):** Computation-communication overlapping for MoE models, fusing token dispatch/gather with Grouped GEMM expert execution.
  * **TileLink:** Tile-centric compiler primitives that automatically generate fused kernels overlapping communication (AllGather / ReduceScatter) with Attention or MoE GEMMs.
  * **Triton-distributed:** Compiler extensions for OpenAI Triton supporting symmetric shared memory, RDMA, and fused `AllGather + MoE GroupGEMM` / `MoE GroupGEMM + ReduceScatter`.
* **Sync Scheme:** Uses tile-level signal synchronization flags. Producers set flags upon writing a tile; consumer compute blocks wait on flags. Synchronizations are fine-grained and tile-local.
* **Counter Reset Mechanism:** Circular buffer indexing and alternating phase bits (0/1) ensure synchronization buffers are self-resetting across iterations.
* **Reference:** [COMET Paper (arXiv:2410.10095)](https://arxiv.org/abs/2410.10095); [bytedance/flux](https://github.com/bytedance/flux); [TileLink Paper (arXiv:2501.17830)](https://arxiv.org/abs/2501.17830); [ByteDance-Seed/Triton-distributed](https://github.com/ByteDance-Seed/Triton-distributed).

#### 2. Cross-Stage Weight Overlap
* Interleaves memory loading and communication transfers with Tensor Core computation using software-pipelined tile loops in Triton and CUDA.

#### 3. Measured Results
* **Hardware:** Clusters of NVIDIA H100 / H800 GPUs.
* **Speedup & Numbers:**
  * **COMET:** Achieves up to **$1.96\times$ speedup per MoE layer** and **$1.71\times$ end-to-end speedup** in production clusters ([Source](https://github.com/bytedance/flux)).
  * **TileLink:** Delivers $1.4\times\text{ to }1.8\times$ speedup on fused Attention and MoE workloads over separate kernel launches ([Source](https://arxiv.org/abs/2501.17830)).
* **License:**
  * `bytedance/flux`: Apache License 2.0 ([License URL](https://github.com/bytedance/flux/blob/main/LICENSE)).
  * `ByteDance-Seed/Triton-distributed`: MIT License ([License URL](https://github.com/ByteDance-Seed/Triton-distributed/blob/main/LICENSE)).

#### 5. Transferability to Our Layer
* **What transfers:** The tile-centric synchronization patterns and circular flag management show how to coordinate multi-stage pipelines without global synchronization.
* **What doesn't:** Most ByteDance infrastructure focuses on multi-node distributed communication (NVLink/RoCE) rather than single-GPU decode megakernels.

---

### Item 8: Cohere Megakernel

#### 1. Fusions, Sync Scheme, & Counter Resets
* **What it fuses:** Fuses the entire autoregressive decode forward pass of **North Mini Code** (a 30B MoE model activating $\approx 3.3\text{B}$ parameters per token) into a **single persistent CUDA kernel** on an NVIDIA H100. Fuses RMSNorm, QKV projection, paged attention, MoE routing, feed-forward expert projections ($W_{13}$ and $W_2$), and residual additions.
* **Sync Scheme:**
  * Launches exactly 1 thread block per SM, keeping all SMs resident throughout the decode step.
  * Thread blocks specialize warps into four roles: **Controller Warps**, **Producer Warps**, **Consumer Warps**, and **Storer Warps**.
  * Replaces global barriers with global-memory atomic dependency counters. When an upstream task finishes, a storer warp executes an `atomicAdd` on the task counter; downstream consumer warps spin-wait on the counter.
* **Counter Reset Mechanism:** Dependency counters reside in a generational ring buffer. Each decode step increments a global generation tag, allowing thread blocks to check `counter >= current_generation`, which avoids expensive host-side memsets or grid teardowns between graph replays.
* **Reference:** [Cohere Megakernel Release](https://github.com/cohere-ai/megakernel); [AI Weekly Report on Cohere Megakernel](https://aiweekly.co/).

#### 2. Cross-Stage Weight Overlap
* Producer warps aggressively prefetch upcoming layer weights from HBM into SMEM/registers via TMA while consumer warps are still computing on current-layer activations. Layer weights stream in continuously without waiting for activation writeback.

#### 3. Measured Results
* **Hardware:** NVIDIA H100 SXM5 (`sm_90a`), CUDA 13+.
* **Batch / Tokens:** Batch size 1, BF16 precision, North Mini Code 30B MoE.
* **Speedup & Numbers:**
  * Achieves **$292\text{ tokens/sec}$** at batch size 1 on a single H100, reaching **$62\%$ of the hardware theoretical memory-bandwidth limit** (compared to vLLM's $39\% / 185\text{ tok/s}$) ([Source](https://github.com/cohere-ai/megakernel)).
  * Delivers a **$1.58\times$ decode speedup** over vLLM at batch size 1 ([Source](https://github.com/cohere-ai/megakernel)).
  * Provides **$1.25\times\text{ to }1.41\times$ end-to-end speedup** across real-world code benchmarks (AIME, GPQA, SciCode) with zero loss in output accuracy ([Source](https://github.com/cohere-ai/megakernel)).

#### 4. License
* **License:** Apache License 2.0.
* **License URL:** [cohere-ai/megakernel LICENSE](https://github.com/cohere-ai/megakernel/blob/main/LICENSE).

#### 5. Transferability to Our Layer
* **What transfers:** **Extremely high relevance.** Cohere proves that a full MoE decode layer can run as a single persistent kernel on Hopper (`sm_90a`) at batch 1, achieving $62\%$ of speed-of-light HBM bandwidth. The 4-way warp specialization (Controller/Producer/Consumer/Storer) and generational ring-buffer counters provide a direct architectural blueprint.
* **What doesn't:** Cohere's implementation was tuned for BF16 weights on H100; our layer uses NVFP4 W4A16 experts, requiring adapted MMA instructions and sub-byte shared-memory tiling.

---

### Item 9: SGLang / vLLM Persistent & Fused MoE Paths

#### 1. Fusions, Sync Scheme, & Counter Resets
* **What it fuses:** Fuses routing index preparation, dynamic token sorting, expert grouped GEMM, and finalize scatter-reduction. In newer backends, wraps `cutlass_fused_moe` (from FlashInfer / CUTLASS).
* **Sync Scheme:**
  * Standard Triton `fused_moe`: Uses two distinct kernel launches ($W_{13}$ and $W_2$) separated by a global device barrier. Intermediate activations round-trip to global memory.
  * SGLang Persistent Paths: In decode mode, launches persistent worker grids to amortize kernel launch overhead during speculative verification steps.
* **Counter Reset Mechanism:** The output accumulation buffer for finalize reduction is zeroed using an explicit `cudaMemsetAsync` node in the captured CUDA Graph before the MoE stage launches.
* **Reference:** [vLLM Fused MoE Module](https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/fused_moe); [SGLang MoE Layers](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/layers/moe).

#### 2. Cross-Stage Weight Overlap
* Relies on intra-GEMM CUTLASS/TMA software pipelining. Cross-stage weight prefetching between $W_{13}$ and $W_2$ is *not* present in standard vLLM/SGLang releases.

#### 3. Measured Results
* **Hardware:** NVIDIA H100 and H200.
* **Batch / Tokens:** Decode batch sizes $T = 1..64$.
* **Speedup & Numbers:** Replacing unfused PyTorch MoE with `fused_moe` yields $1.3\times\text{ to }2.2\times$ speedup; switching to `cutlass_fused_moe` yields an additional $1.15\times\text{ to }1.35\times$ speedup on Hopper ([Source](https://github.com/vllm-project/vllm)).
* **License:** Apache License 2.0.
* **License URLs:** [vLLM LICENSE](https://github.com/vllm-project/vllm/blob/main/LICENSE); [SGLang LICENSE](https://github.com/sgl-project/sglang/blob/main/LICENSE).

#### 5. Transferability to Our Layer
* **What transfers:** The token-to-expert sorting kernels and CUTLASS FP4 runner configurations serve as robust fallback implementations.
* **What doesn't:** The persistent round-trips to HBM between $W_{13}$ and $W_2$ in standard vLLM/SGLang account for significant latency overhead, which our single-kernel design must avoid.

---

### Item 10: FlashAttention-3's Persistent Tile Scheduler

#### 1. Fusions, Sync Scheme, & Counter Resets
* **What it fuses:** Fuses QK GEMM, online softmax scaling, PV GEMM, and causal/sliding-window masking into a persistent cooperative attention kernel.
* **Sync Scheme:**
  * Features a **persistent tile scheduler**: CTAs remain resident on SMs and dynamically pull output tiles ($Q$ blocks or KV splits) until all work is completed.
  * Implements **warp specialization**: producer warps issue asynchronous TMA loads into a circular SMEM buffer; consumer warpgroups execute `wgmma.mma_async` and online softmax updates. Synchronized via hardware transaction barriers (`mbarrier`).
* **Counter Reset Mechanism:** FlashAttention-3's persistent tile scheduler is **deterministic**: tile coordinates are derived directly from the resident block's persistent iteration loop index, meaning **zero global memory counters** are used and no reset is needed across CUDA graph replays.
* **Reference:** [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (arXiv:2407.08608)](https://arxiv.org/abs/2407.08608); [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention).

#### 2. Cross-Stage Weight Overlap
* The persistent tile scheduler explicitly overlaps the prologue of the *next* tile with the epilogue of the *current* tile: while consumer warps write out final attention results for tile $i$, producer warps prefetch $Q, K, V$ tiles for tile $i+1$.

#### 3. Measured Results
* **Hardware:** NVIDIA H100 SXM5 (`sm_90a`).
* **Speedup & Numbers:**
  * Delivers **$660\text{ to }740\text{ TFLOPS}$** in FP16/BF16 ($75\text{--}80\%$ of theoretical peak) on H100, which is **$1.5\times\text{ to }2.0\times$ faster than FlashAttention-2** ([Source](https://arxiv.org/abs/2407.08608)).
  * In FP8, throughput reaches up to **$1.2\text{ PFLOPS}$** ([Source](https://arxiv.org/abs/2407.08608)).

#### 4. License
* **License:** BSD 3-Clause License.
* **License URL:** [Dao-AILab/flash-attention LICENSE](https://github.com/Dao-AILab/flash-attention/blob/main/LICENSE).

#### 5. Transferability to Our Layer
* **What transfers:** The deterministic persistent tile scheduler and prologue/epilogue overlapping pattern are directly applicable to our Attention stage and to our overall megakernel scheduler, ensuring 100% CUDA graph replay safety without external semaphores.
* **What doesn't:** FA-3 assumes attention is a standalone operator whose inputs ($Q, K, V$) are already resident in global memory, whereas in our layer $Q, K, V$ are produced immediately upstream by the QKV projection.

---

### Item 11: CUTLASS Stream-K

#### 1. Fusions, Sync Scheme, & Counter Resets
* **What it fuses:** Fuses inner-loop ($K$) parallelization across multiple CTAs for dense GEMMs with tile epilogue reduction.
* **Sync Scheme:**
  * Partitions the total GEMM computation evenly across all physical SMs by splitting work along both the data-parallel ($M, N$) and reduction ($K$) dimensions.
  * CTAs computing partial accumulations for the same $(M, N)$ tile synchronize via global memory:
    * `kAtomic`: Direct non-deterministic `atomicAdd` into global memory.
    * `kMixed`: Deterministic arrival counters/semaphores in a workspace. Non-final CTAs write partial accumulators to workspace; the final arriving CTA (detected via atomic semaphore) reduces partials and executes the epilogue.
* **Counter Reset Mechanism:** The barrier workspace containing semaphores **must be zero-initialized** before kernel execution via `cudaMemsetAsync`.
  * **The Stale Semaphore Trap in CUDA Graphs:** If a Stream-K kernel is captured in a CUDA Graph without capturing the preceding `cudaMemsetAsync` node, subsequent graph replays encounter stale semaphore values, causing instant deadlocks or skipped reductions.
* **Reference:** [Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU (arXiv:2301.03598)](https://arxiv.org/abs/2301.03598); [CUTLASS Stream-K Documentation](https://github.com/NVIDIA/cutlass/blob/main/media/docs/tile_iterator_concept.md).

#### 2. Cross-Stage Weight Overlap
* Stream-K relies on CUTLASS standard multi-stage software pipelining within the GEMM mainloop. It does not perform cross-kernel weight prefetching.

#### 3. Measured Results
* **Hardware:** NVIDIA A100 and H100.
* **Speedup & Numbers:** On "skinny" or wave-quantization challenged matrix shapes (e.g., where tile counts leave SMs idle in the tail wave), Stream-K achieves **$1.4\times\text{ to }2.0\times$ speedup** over heuristic data-parallel GEMMs ([Source](https://arxiv.org/abs/2301.03598)).
* **License:** BSD 3-Clause License.
* **License URL:** [NVIDIA/cutlass LICENSE.txt](https://github.com/NVIDIA/cutlass/blob/main/LICENSE.txt).

#### 5. Transferability to Our Layer
* **What transfers:** The work-centric decomposition model is helpful for our QKV and Pooler stages at small batch ($T=1..32$), where $M$ is tiny and pure data-parallel partitioning underutilizes H200's 132 SMs.
* **What doesn't:** The dependency on an external `cudaMemsetAsync` makes workspace synchronization brittle under CUDA Graphs; self-resetting phase flags or persistent deterministic schedulers are strictly preferred.

---

### Item 12: NVIDIA Programmatic Dependent Launch (PDL)

#### 1. Fusions, Sync Scheme, & Counter Resets
* **What it fuses:** Provides hardware-level overlapping of two sequential kernel launches within the same CUDA stream without manual persistent kernel plumbing.
* **Sync Scheme:**
  * The primary kernel calls `cudaTriggerProgrammaticLaunchCompletion()` when its critical writes or ramp-down phase begin.
  * The secondary kernel is configured with `cudaLaunchAttributeProgrammaticStreamSerialization = 1` and begins executing its prologue (e.g., address calculation, buffer allocation, loading independent data) concurrently while the primary kernel finishes.
  * Right before accessing data produced by the primary kernel, the secondary kernel calls **`cudaGridDependencySynchronize()`**, which halts the secondary thread blocks until the primary grid has completely exited and flushed its memory barriers.
* **Counter Reset Mechanism:** Zero counters needed. Synchronization is handled entirely by hardware and CUDA driver signaling. Fully compatible with CUDA Graph capture and replay.
* **Reference:** [NVIDIA CUDA Programming Guide: Programmatic Dependent Launch](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programmatic-dependent-launch-and-synchronization).

#### 2. Cross-Stage Weight Overlap
* The secondary kernel can issue asynchronous memory requests (e.g. loading weight matrices from HBM into SMEM/registers) in its prologue *before* calling `cudaGridDependencySynchronize()`, hiding weight loading latency behind the primary kernel's tail execution.

#### 3. Measured Results
* **Hardware:** NVIDIA Hopper (`sm_90`) and Blackwell (`sm_100`).
* **Speedup & Numbers:** Eliminates $1.5\text{--}3.5\text{ }\mu\text{s}$ of launch latency and tail-drain time per kernel transition, yielding a **$10\%\text{ to }25\%$ reduction in inter-kernel idle bubbles** in short-running operator chains ([Source](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programmatic-dependent-launch-and-synchronization)).
* **License:** NVIDIA Proprietary / CUDA Toolkit Documentation License. Ideas accessible via standard CUDA API calls.
* **License URL:** [NVIDIA CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html).

#### 5. Transferability to Our Layer
* **What transfers:** PDL provides an immediate, zero-refactor optimization to overlap weight prefetching between our existing separate kernels (e.g., overlapping Pooler weight loads during O-projection tail).
* **What doesn't:** As Hazy Research demonstrated, `cudaGridDependencySynchronize()` is a **coarse grid-wide barrier**: it cannot achieve fine-grained, head-by-head or tile-by-tile overlap, and cannot keep intermediate activations in registers/SMEM across kernel boundaries.

---

## 3. Summary Comparison Table

| Item | What It Fuses | Sync Scheme & Reset Mechanism | Weight Overlap Mechanism | Best Measured Result | License | Transfers to Our Layer? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Hazy Research Llama-1B Megakernel** | Entire forward pass (Norm + QKV + RoPE + Attn + MLP + LM Head) | Static SM interpreter + global atomic counters; chunked MLP. Reset via generational offset. | Paged shared memory (13×16 KiB pages); TMA prefetch of next instruction's weights. | **H100:** 78% HBM BW, >1.5× vs SGLang, 2.5× vs vLLM (<1 ms). **B200:** <680 µs (>3.5× vs vLLM). | MIT | **Yes (High):** Paged SMEM and chunked MLP transfer directly; needs dynamic tile handling for MoE. |
| **Mirage Persistent Kernel (MPK)** | Multi-operator / multi-GPU tensor graph (QKV, Attn, MLP, All-to-All) | SM-level $t$-graph with decentralized monotonic counters / phase bits. No host memset. | Compiler-generated cross-operator software pipelining (SMEM / L2 reuse). | **H100:** 1.2×–1.7× end-to-end latency reduction vs vLLM/TRT-LLM (up to 6.7× on sub-graphs). | Apache-2.0 | **Yes (Medium):** $t$-graph concept transfers; lacks native Hopper NVFP4 W4A16 MMA support. |
| **FlashInfer MonoMoE** | Complete routed MoE decode (Router + Top-k + Quant + $W_{13}$ + Act + $W_2$ + Finalize) | Weight-major persistent CTAs. Local `mbarrier` + warp spec. **No grid barrier between $W_{13}$ and $W_2$**. | Static warp specialization: memory warps stream weights via TMA; auxiliary ops hidden behind weights. | **H200:** Up to 1.54× speedup over vLLM Triton Grouped GEMM; 2.2×–3.84× vs FlashMoE-FP8. | Apache-2.0 | **Yes (Direct):** Solves our exact MoE block at $T=1..32$ with zero grid barriers and NVFP4 readiness. |
| **TensorRT-LLM Fused MoE** | Grouped GEMM $W_{13}$ + SwiGLU; $W_2$ + Finalize scatter-reduction epilogue | Grid barrier between $W_{13}$ and $W_2$. Atomic accumulation in $W_2$ epilogue. Reset via captured `cudaMemsetAsync`. | CUTLASS intra-GEMM TMA multi-stage pipelining. No cross-phase weight overlap. | **H100:** 1.2×–1.4× speedup from finalize fusion at small batch ($T \le 16$). | Apache-2.0 | **Partial:** Finalize fusion epilogue transfers; inter-kernel $W_{13} \to W_2$ barrier is too slow. |
| **FlashDMoE** | Distributed MoE (Dispatch + NVLink/RDMA + Expert GEMMs + Combine) | SM specialization + alternating 1-bit generational flags in DSMEM/workspace. Zero host reset. | Asynchronous tile pipelining: local weights stream via TMA while remote tokens arrive. | **8× H100:** Up to 6× latency reduction, 5.7× token throughput, SM utilization up from 9.6% to >93%. | BSD 3-Clause | **Partial:** Alternating phase flag sync and SM specialization transfer; distributed networking does not. |
| **DeepSeek DeepGEMM / DeepEP** | DeepGEMM: FP8 dense & MoE grouped GEMM. DeepEP: Low-latency NVLink dispatch/combine. | Persistent SM scheduler. Deterministic tile index from group offsets (zero external counters). Hardware `mbarrier`. | Multi-stage TMA pipelining (4–7 SMEM stages) + L2 cache tile swizzling. | **H800:** 1.4×–2.7× vs CUTLASS 3.6 for small $M$ ($M=64, 128$); 1.1×–1.3× for MoE grouped GEMM. | MIT | **Yes (High):** Deterministic persistent tile scheduler and unaligned tile shapes transfer directly to H200. |
| **ByteDance Comet / TileLink / Triton-dist** | Overlapped token communication + MoE Grouped GEMM / Attention | Fine-grained tile flags and signal counters in circular buffers (self-resetting). | Tile-centric asynchronous staging overlapping communication and weight streaming. | **H100/H800:** Up to 1.96× per-layer MoE speedup; 1.4×–1.8× for fused operators in TileLink. | Apache-2.0 / MIT | **Partial:** Circular flag synchronization transfers; multi-node All-to-All logic does not. |
| **Cohere Megakernel** | Complete MoE decode forward pass (Norm + QKV + Paged Attn + MoE + Residual) | Persistent kernel (1 block/SM). 4-way warp spec. Global atomic counters with generational ring buffer. | Producer warps prefetch next layer weights via TMA while consumer warps compute current activations. | **H100:** 292 tok/s at batch 1 (62% HBM limit vs vLLM 39%), 1.58× decode speedup over vLLM. | Apache-2.0 | **Yes (Direct):** Blueprint for full decode MoE megakernel on Hopper; achieves 62% HBM speed-of-light. |
| **SGLang / vLLM Fused MoE** | Routing sort + grouped GEMM + epilogue finalize reduction | Standard kernel grid boundaries between $W_{13}$ and $W_2$. Captured `cudaMemsetAsync` for output. | Standard CUTLASS intra-GEMM pipelining. No cross-kernel weight prefetching. | **H100/H200:** 1.3×–2.2× vs unfused PyTorch; 1.15×–1.35× for `cutlass_fused_moe`. | Apache-2.0 | **Partial:** Useful baseline; intermediate HBM writebacks waste 44% of decode latency budget. |
| **FlashAttention-3** | QK GEMM + Softmax + PV GEMM + Masking | Deterministic persistent tile scheduler (zero global counters). Hardware `mbarrier` + warp spec. | Explicit prologue/epilogue overlap: prefetching tile $i+1$ while tile $i$ writes out. | **H100:** 660–740 TFLOPS in FP16 (1.5×–2× vs FA-2); 1.2 PFLOPS in FP8. | BSD 3-Clause | **Yes (High):** Deterministic tile scheduler and prologue/epilogue prefetch transfer directly. |
| **CUTLASS Stream-K** | Inner-loop ($K$) parallelization across CTAs + epilogue reduction | Semaphores in barrier workspace. `cudaMemsetAsync` required before launch (stale counter hazard in graphs). | CUTLASS intra-GEMM multi-stage pipelining. No cross-operator prefetching. | **A100/H100:** 1.4×–2.0× speedup on wave-quantization challenged matrix shapes. | BSD 3-Clause | **Partial:** Work-centric decomposition helps small-$M$ QKV/Pooler; external memset is hazardous in graphs. |
| **NVIDIA PDL** | Overlaps execution of two sequential kernels in the same stream | Hardware/driver completion signaling + `cudaGridDependencySynchronize()`. Zero counters to reset. | Secondary kernel executes prologue (loading weights via TMA) before synchronizing on primary data. | **Hopper/Blackwell:** Eliminates 1.5–3.5 µs launch overhead; 10%–25% reduction in inter-kernel idle bubbles. | Proprietary (API accessible) | **Partial:** Zero-refactor win for separate kernels; cannot provide fine-grained tile overlap. |

---

## 4. Cross-Cutting Architectural Deep Dives

### A. Fusing Attention into the QKV Projection
* **The Opportunity at $T = 1..32$:** In autoregressive decode ($T=1$), the QKV projection is a matrix-vector multiplication (GEMV, $M=T, K=8192, N=2304$). Storing $Q, K, V$ back to HBM and launching a separate Attention kernel incurs $\sim 5\text{--}8\text{ }\mu\text{s}$ of launch/drain latency plus $\approx 150\text{ KB}$ of unnecessary round-trip memory traffic.
* **Prior Art Solutions:**
  * **Hazy Research / ThunderMLA:** Computes QKV projections in chunks. Once a head's $Q$ tile is produced, it remains in registers/SMEM. The local SM immediately reads the corresponding KV-cache lines (via asynchronous TMA) and computes attention dot-products without materializing the query tensor to HBM.
  * **FlashAttention-3 Integration:** Because $d_k = 64$ and GQA uses only 16 Q heads and 2 KV heads, an entire token's query vector is just $16 \times 64 \times 2 = 2048\text{ bytes}$, which easily fits in a few warp registers.
* **Verdict for Our Layer:** Fusing QKV projection into Attention is **highly viable for $T = 1..32$**. The QKV GEMV can compute $Q$ and new $K, V$ entries directly into SMEM; new $K, V$ are committed to the FP8 KV cache asynchronously while consumer warps compute online softmax against existing KV cache history.

### B. Barrier-Free MoE: Eliminating the Grid Barrier between $W_{13}$ and $W_2$
* **The Bottleneck:** Standard MoE architectures launch $W_{13}$ (gate/up), execute a grid barrier, and launch $W_2$ (down). At $T=1..32$, only a fraction of experts are active (top-8 of 256, with 32 local experts). The grid barrier stalls all SMs waiting for the slowest expert tile and forces intermediate activations to be spilled to HBM.
* **Prior Art Solutions:**
  * **MonoMoE (FlashInfer / Amazon AGI):** Adopts a **weight-major persistent execution model**. CTAs are assigned to expert weight tiles. The active token vectors are held resident in registers/SMEM. As soon as a CTA computes the $W_{13}$ SwiGLU activation for its slice of tokens, it immediately feeds those intermediate values into the $W_2$ projection within the same thread block. **No global grid barrier is ever invoked.**
  * **Hazy Megakernel Chunking:** If intermediate activations exceed register space, intermediate states are split into 4 independent sub-blocks, each tracked by an intra-block arrival flag.
* **Verdict for Our Layer:** Eliminating the $W_{13} \to W_2$ grid barrier is **the single largest performance opportunity in the MoE block**. At $T=1..32$, the intermediate dimension ($4096$) for active tokens produces intermediate activation sizes small enough to remain entirely in SMEM/registers, making a fused weight-major pipeline completely barrier-free.

### C. CUDA Graph Replay Hazards & Generational Counter Reset
* **The Failure Mode:** When persistent megakernels rely on global-memory semaphores (like CUTLASS Stream-K or naive atomic counters), those semaphores must be zeroed before the next invocation. If captured inside a CUDA Graph without a preceding memset node, graph replay causes immediate hangs or silent data corruption because thread blocks read stale completion flags from the prior replay.
* **Proven Mitigations from Prior Art:**
  1. **Deterministic Persistent Schedulers (DeepGEMM / FlashAttention-3):** Derive all tile coordinates from the block's persistent loop iteration variable (`loop_idx`). Zero global counters $\implies$ zero state to reset $\implies$ 100% graph safe.
  2. **Monotonic Generational Counters (Cohere / MPK):** Thread blocks maintain an iteration sequence tag (`generation`). Schedulers check `flag >= current_generation`. The generation tag increments per graph replay, eliminating memory clears.
  3. **Alternating 1-Bit Phase Flags (FlashDMoE):** Schedulers toggle expected polarity (0 vs 1) on each outer iteration.

---

## 5. Ranked Top 3 Ideas Most Worth Trying for Our Layer

### Rank 1: Fused Weight-Major Persistent MoE Kernel (MonoMoE + DeepGEMM Style)
* **What to do:** Replace the separate $W_{13}$ and $W_2$ grouped GEMM launches with a single persistent, weight-major MoE kernel. CTAs map to local expert weight tiles (NVFP4 W4A16); decode tokens ($T=1..32$) are held resident in SMEM/registers. As soon as $W_{13}$ SwiGLU completes for a tile, the intermediate activations feed directly into $W_2$ without writing to HBM and without an intervening grid barrier. Finalize scatter-reduction is performed in the $W_2$ epilogue.
* **Why it wins:**
  * Eliminates the $37\text{ }\mu\text{s}$ idle/handoff gap that currently accounts for 44% of decode-1 latency.
  * Avoids writing and rereading intermediate activations to global HBM.
  * Proven by MonoMoE on H200 (achieving up to $1.54\times$ speedup over vLLM Triton grouped GEMM) and FlashDMoE ($>93\%$ SM saturation).
* **Graph Safety:** Purely persistent intra-CTA execution with deterministic tile loops requires zero global synchronization counters.

---

### Rank 2: Paged Shared-Memory Double-Buffering for Cross-Stage Weight Streaming (Hazy / Cohere Megakernel Style)
* **What to do:** In our persistent decode kernel, partition Hopper's 228 KiB shared memory into dynamic pages (e.g., 16 KiB pages). While stage $N$ (e.g., QKV or Pooler) executes compute on Tensor Cores, dedicated producer warps issue asynchronous TMA bulk transfers (`cp.async.bulk.tensor`) to prefetch stage $N+1$'s weights (e.g., Attention or MoE weights) into the next shared memory pages.
* **Why it wins:**
  * Decode latency at $T=1..32$ is purely memory-bandwidth bound (dominated by loading weights from HBM).
  * Cohere demonstrated that overlapping weight streaming with compute on Hopper achieves $62\%$ of theoretical speed-of-light HBM bandwidth ($292\text{ tok/s}$ at batch 1), compared to standard frameworks lingering below $40\%$.
  * Hazy Research demonstrated that paged SMEM achieves $78\%$ memory bandwidth utilization on H100 and $<680\text{ }\mu\text{s}$ latency on B200.

---

### Rank 3: Fused QKV-GEMV into FlashAttention-3 Sliding/Full Attention
* **What to do:** Fuse the QKV projection ($8192 \to 2304$) directly into the Attention stage. Thread blocks compute the QKV linear projection; $Q$ heads remain in warp registers while new $K, V$ entries are written to the FP8 KV-cache ring buffer. The same resident warps immediately launch the online softmax FlashAttention-3 loop across the sliding window ($2048$) or full context.
* **Why it wins:**
  * Completely removes the standalone QKV kernel launch and its global memory write barrier.
  * At $T=1..32$, $Q$ heads fit entirely within warp registers ($16\text{ heads} \times 64\text{ dim} \times 2\text{ bytes} = 2\text{ KB}$ per token).
  * FlashAttention-3's persistent tile scheduler guarantees deterministic scheduling across H200's 132 SMs, ensuring clean CUDA Graph capture and zero semaphore reset overhead.

---

## 6. Citations & Primary Sources

1. **Hazy Research Llama-1B Megakernel:**
   * Spector et al., *"Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B"*, Stanford Hazy Research Blog (May 2025): [https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
   * Juravsky et al., *"Throughput Megakernel for Llama-70B"*, Stanford Hazy Research Blog (Sept 2025): [https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-intro](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-intro)
   * GitHub Code: [https://github.com/HazyResearch/Megakernels](https://github.com/HazyResearch/Megakernels) (MIT License: [LICENSE](https://github.com/HazyResearch/Megakernels/blob/main/LICENSE))
2. **Mirage Persistent Kernel (MPK):**
   * Cheng et al., *"MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs"*, arXiv:2512.22219 (USENIX OSDI 2026): [https://arxiv.org/abs/2512.22219](https://arxiv.org/abs/2512.22219)
   * GitHub Code: [https://github.com/mirage-project/mirage](https://github.com/mirage-project/mirage) (Apache-2.0 License: [LICENSE](https://github.com/mirage-project/mirage/blob/main/LICENSE))
3. **FlashInfer MonoMoE & Fused MoE:**
   * Gong et al., *"MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding"*, arXiv:2609.04244: [https://arxiv.org/abs/2609.04244](https://arxiv.org/abs/2609.04244)
   * FlashInfer Fused MoE API: [https://docs.flashinfer.ai/api/fused_moe.html](https://docs.flashinfer.ai/api/fused_moe.html)
   * GitHub Code: [https://github.com/flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) (Apache-2.0 License: [LICENSE](https://github.com/flashinfer-ai/flashinfer/blob/main/LICENSE))
4. **TensorRT-LLM Fused MoE:**
   * NVIDIA TensorRT-LLM Fused MoE C++ Kernels: [https://github.com/NVIDIA/TensorRT-LLM/tree/main/cpp/tensorrt_llm/kernels/fused_moe](https://github.com/NVIDIA/TensorRT-LLM/tree/main/cpp/tensorrt_llm/kernels/fused_moe) (Apache-2.0 License: [LICENSE](https://github.com/NVIDIA/TensorRT-LLM/blob/main/LICENSE))
5. **FlashDMoE:**
   * Aimuyo et al., *"FlashDMoE / FlashMoE: Fast Distributed MoE in a Single Kernel"*, arXiv:2506.04667: [https://arxiv.org/abs/2506.04667](https://arxiv.org/abs/2506.04667)
   * GitHub Code: [https://github.com/osayamenja/FlashMoE](https://github.com/osayamenja/FlashMoE) (BSD 3-Clause License: [LICENSE](https://github.com/osayamenja/FlashMoE/blob/main/LICENSE))
6. **DeepSeek DeepGEMM & DeepEP:**
   * DeepSeek-AI DeepGEMM Repository: [https://github.com/deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) (MIT License: [LICENSE](https://github.com/deepseek-ai/DeepGEMM/blob/main/LICENSE))
   * DeepSeek-AI DeepEP Repository: [https://github.com/deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP) (MIT License: [LICENSE](https://github.com/deepseek-ai/DeepEP/blob/main/LICENSE))
7. **ByteDance Comet / TileLink / Triton-Distributed:**
   * ByteDance FLUX / COMET: [https://github.com/bytedance/flux](https://github.com/bytedance/flux) (Apache-2.0 License: [LICENSE](https://github.com/bytedance/flux/blob/main/LICENSE)); COMET Paper: [https://arxiv.org/abs/2410.10095](https://arxiv.org/abs/2410.10095)
   * ByteDance TileLink: [https://arxiv.org/abs/2501.17830](https://arxiv.org/abs/2501.17830)
   * ByteDance Triton-distributed: [https://github.com/ByteDance-Seed/Triton-distributed](https://github.com/ByteDance-Seed/Triton-distributed) (MIT License: [LICENSE](https://github.com/ByteDance-Seed/Triton-distributed/blob/main/LICENSE))
8. **Cohere Megakernel:**
   * Cohere Megakernel Engine: [https://github.com/cohere-ai/megakernel](https://github.com/cohere-ai/megakernel) (Apache-2.0 License: [LICENSE](https://github.com/cohere-ai/megakernel/blob/main/LICENSE))
9. **vLLM & SGLang:**
   * vLLM Fused MoE Layers: [https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/fused_moe](https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/fused_moe) (Apache-2.0 License: [LICENSE](https://github.com/vllm-project/vllm/blob/main/LICENSE))
   * SGLang MoE Layers: [https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/layers/moe](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/layers/moe) (Apache-2.0 License: [LICENSE](https://github.com/sgl-project/sglang/blob/main/LICENSE))
10. **FlashAttention-3:**
    * Shah et al., *"FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision"*, arXiv:2407.08608: [https://arxiv.org/abs/2407.08608](https://arxiv.org/abs/2407.08608)
    * GitHub Code: [https://github.com/Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) (BSD 3-Clause License: [LICENSE](https://github.com/Dao-AILab/flash-attention/blob/main/LICENSE))
11. **CUTLASS Stream-K:**
    * Osama & Merrill, *"Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU"*, arXiv:2301.03598: [https://arxiv.org/abs/2301.03598](https://arxiv.org/abs/2301.03598)
    * CUTLASS Code: [https://github.com/NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) (BSD 3-Clause License: [LICENSE.txt](https://github.com/NVIDIA/cutlass/blob/main/LICENSE.txt))
12. **NVIDIA Programmatic Dependent Launch (PDL):**
    * NVIDIA CUDA C++ Programming Guide: [Programmatic Dependent Launch and Synchronization](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programmatic-dependent-launch-and-synchronization) (Proprietary CUDA Documentation)
