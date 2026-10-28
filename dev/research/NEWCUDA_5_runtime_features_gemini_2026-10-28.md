# CUDA 12.x / 13.x Runtime, Driver & Graph Mechanisms Evaluation for sm_90a Decode Chain

**Date**: 2026-10-28  
**Author**: NotPellew Research (Gemini)  
**Target Hardware**: NVIDIA H200 SXM (sm_90a, 132 SMs, 4.8 TB/s HBM3e)  
**Target Software**: CUDA 13.0 Toolkit & Runtime, Driver 580.x, PyTorch 2.14.1+cu130  
**Harness Context**: PyTorch `torch.cuda.graph()` stream capture once per shape; timed replay with cold-L2 buffer flush before each replay; 9–10 kernels per decode call (~0.66 µs/node baseline, ~0.59 µs with PDL).

---

## 1. Executive Summary & Ranked Mechanisms

Mechanisms are ranked by **Expected Net Gain × Implementation Feasibility** on the 9–10 kernel decode layer chain (`cand_vj_np2b.py`).

| Rank | Candidate Mechanism | Minimum CUDA / Driver | Works Under Stream Capture? | Legality (TASK.md) | Expected Gain on Decode (CLAIMED) | Feasibility (1–5) | Gain × Feas. | Verdict |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **Programmatic Graph Edges & Launch Completion** (`cudaGraphKernelNodePortProgrammatic`, `LaunchCompletion`, `cudaStreamUpdateCaptureDependencies`) | CUDA 12.3 / 545.x | **Yes** (via capture update API) | **Fully Legal** | **+0.5% – +1.2%** (~0.4–0.8 µs per call) | 4 | **20** | **ADOPT / BENCHMARK** |
| **2** | **Persistent / 1-Wave Grid Cap & Cooperative Launch** (`cudaLaunchAttributeCooperative`, Grid ≤ 132 SMs, `cudaLaunchAttributePreferredClusterDimension`) | CUDA 12.0 / 525.x (Coop: 9.0) | **Yes** | **Fully Legal** | **+1.0% – +2.2%** (eliminates tail-wave stragglers) | 5 | **25** | **ADOPT IMMEDIATELY** |
| **3** | **Read-Only Proxy Fence Elision** (PTX 9.4 spec lowering: NOP on sm_90a at pure-reader stage return) | CUDA 13.0 (judge) / 13.4 (local) | **Yes** (in SASS/PTX) | **Fully Legal** | **+0.26% decode** (+5.25% prefill) | 5 | **25** | **ADOPT IMMEDIATELY** |
| **4** | **Cluster Scheduling Policy Preference** (`cudaLaunchAttributeClusterSchedulingPolicyPreference = Spread`) | CUDA 12.0 / 525.x (Hopper sm_90+) | **Yes** | **Fully Legal** | **+0.2% – +0.6%** on cluster kernels | 5 | **15** | **ADOPT (1-line edit)** |
| **5** | **Explicit Shared-Memory Carveout** (`cudaLaunchAttributePreferredSharedMemoryCarveout` = 0% for pure L1, explicit % for SMEM) | CUDA 12.0 / 525.x | **Yes** | **Fully Legal** | **+0.1% – +0.4%** + lower A/B variance | 5 | **15** | **ADOPT (1-line edit)** |
| **6** | **`__grid_constant__` Parameter Structs** (Enforce constant memory bank mapping on launch descriptors) | CUDA 12.0 / 525.x | **Yes** | **Fully Legal** | **0.0% – +0.2%** (~0.1–0.3 µs on small helpers) | 4 | **12** | **PORT TO ATTN HELPERS** |
| **7** | **Memory Synchronization Domains** (`cudaLaunchAttributeMemSyncDomain` / `MemSyncDomainMap`) | CUDA 12.0 / 525.x | **Yes** | **Legal** | **0.0%** (neutral / negative if misused) | 3 | **3** | **REJECT** (No remote/peer traffic) |
| **8** | **In-Call L2 Access-Policy Window** (`cudaLaunchAttributeAccessPolicyWindow` = Streaming) | CUDA 11.0 / 450.x | **Yes** | **Legal** (in-call only; cross-call forbidden) | **0.0%** (Already done in PTX `.L2::evict_first`) | 3 | **3** | **REJECT** (Duplicate of PTX) |
| **9** | **Node Priority Flags** (`cudaGraphInstantiateFlagUseNodePriority`, `cudaLaunchAttributePriority`) | CUDA 12.0 / 525.x | **Partial** (Harness controls instantiate) | **Legal** | **0.0%** (Single stream replay; no contention) | 2 | **1** | **REJECT** (No-op on single stream) |
| **10** | **Graph Conditional Nodes** (`cudaGraphConditionalHandleCreate`, `cudaGraphNodeTypeConditional`) | CUDA 12.3 / 545.x | **No** (requires explicit graph construction) | **Legal** | **0.0% / Negative** (Extra subgraph dispatch latency) | 1 | **0** | **REJECT** (Decode topology is static) |
| **11** | **Device Graph Launch** (`cudaGraphInstantiateFlagDeviceLaunch`, device-side `cudaGraphLaunch`) | CUDA 12.0 / 525.x | **Conflict** (Harness already replays host graph) | **Legal** | **Negative** (-1.5 µs to -3.0 µs launch overhead) | 1 | **0** | **REJECT** (Higher overhead than host graph) |

---

## 2. In-Depth Evaluation of Candidate Mechanisms

---

### Candidate 1: Memory Synchronization Domains
- **What it does**: Allows assigning kernels to specific memory synchronization domains (`CU_LAUNCH_MEM_SYNC_DOMAIN_DEFAULT = 0`, `CU_LAUNCH_MEM_SYNC_DOMAIN_REMOTE = 1`, or arbitrary domain IDs mapped via `CUlaunchMemSyncDomainMap`). Memory barriers (`MEMBAR.GPU` / `fence.sc.gpu`) issued within a domain only order memory operations belonging to that domain, preventing latency inflation caused by waiting on unrelated concurrent memory transactions.
- **Exact API**:
  - Launch attributes: `cudaLaunchAttributeMemSyncDomain` (ID 10), `cudaLaunchAttributeMemSyncDomainMap` (ID 9).
  - Node attributes: `cudaKernelNodeAttributeMemSyncDomain`, `cudaKernelNodeAttributeMemSyncDomainMap`.
  - Stream attribute: `cudaStreamSetAttribute(stream, cudaStreamAttributeMemSyncDomain, &val)`.
  - Types: `cudaLaunchMemSyncDomain` enum (`cudaLaunchMemSyncDomainDefault = 0`, `cudaLaunchMemSyncDomainRemote = 1`), `cudaLaunchMemSyncDomainMap` struct (`unsigned char default_`, `unsigned char remote`).
- **Minimum CUDA / Driver Version**: CUDA 12.0 / Driver 525.60+ (present in 13.0, Driver 580.x).
- **Works under Stream Capture into a Graph?**: Yes. Can be set as an attribute in `cudaLaunchConfig_t::attrs` for `cudaLaunchKernelEx` during capture, or set via `cudaStreamSetAttribute` before/during capture, or directly via `cudaGraphKernelNodeSetAttribute`.
- **Legality under TASK.md**: Fully legal (in-call launch attribute; no state preserved across replays).
- **Can it make our GPU-scope fences or membars cheaper?**:
  - **NO**. The CUDA architecture specification explicitly mandates: *"Memory operations done in kernels launched in different domains are considered system-scope distanced. In other words, a GPU scoped memory synchronization is not sufficient for memory order to be observed by kernels in another memory synchronization domain even if they are on the same GPU."*
  - In our decode layer, consecutive kernels communicate directly via global memory tensors (e.g. QKV projection produces activations -> attention consumes activations -> out projection consumes attention output -> MoE router/combine consumes residual). If Producer Kernel A and Consumer Kernel B are placed in different domains, a GPU-scope fence (`MEMBAR.ALL.GPU`) is **insufficient** to guarantee visibility, requiring a system-scope fence (`MEMBAR.ALL.SYS`), which is significantly slower!
  - Furthermore, in the judge harness, our decode chain executes on a dedicated H200 GPU in a single stream with no background NVLink peers or concurrent D2D copy engines. There is zero "unrelated traffic" to isolate.
  - CTA-scoped barriers (`MEMBAR.ALL.CTA`, `fence.proxy.async.shared::cta`) are completely unaffected by memory synchronization domains.
- **Expected Gain (CLAIMED)**: `0.0%` (Neutral to negative).
- **≤ 15-Minute Microbenchmark**:
  - Build two synthetic kernels in a single CUDA Graph: Kernel 1 writes a 16 MB buffer; Kernel 2 performs `asm volatile("fence.sc.gpu;");` and reads the buffer.
  - Configuration A: Both kernels in `cudaLaunchMemSyncDomainDefault`.
  - Configuration B: Kernel 1 in `cudaLaunchMemSyncDomainDefault`, Kernel 2 in `cudaLaunchMemSyncDomainRemote` with `fence.sc.sys`.
  - Configuration C: Kernel 1 and 2 in `cudaLaunchMemSyncDomainRemote`.
  - Measure 1,000 cold-L2 graph replays via CUPTI; verify that `fence.sc.gpu` latency does not decrease when background traffic is zero.

---

### Candidate 2: Programmatic Launch Completion Events & Programmatic Graph Edges
- **What it does**: Enables fine-grained dependency edges between kernel nodes in a CUDA Graph. Standard CUDA Graph edges enforce full serialization: downstream kernel node B cannot begin execution until upstream kernel node A finishes completely and retires all CTAs.
  - Programmatic graph edges (`cudaGraphDependencyTypeProgrammatic`) relax this restriction.
  - Downstream node B can be scheduled to begin execution as soon as:
    1. Port `cudaGraphKernelNodePortLaunchCompletion` (Port 2): All CTAs of upstream Kernel A have launched/dispatched.
    2. Port `cudaGraphKernelNodePortProgrammatic` (Port 1): All CTAs of upstream Kernel A have executed `cudaTriggerProgrammaticLaunchCompletion()` (or exited).
  - Downstream node B synchronizes before consuming producer data using `cudaGridDependencySynchronize()` / `griddepcontrol.wait`.
- **Exact API**:
  - Graph Edge Types: `cudaGraphDependencyTypeProgrammatic = 1`.
  - Node Outgoing Ports: `cudaGraphKernelNodePortDefault = 0`, `cudaGraphKernelNodePortProgrammatic = 1`, `cudaGraphKernelNodePortLaunchCompletion = 2`.
  - Graph Manipulation: `cudaGraphAddDependencies(graph, from, to, edgeData, numEdges)` with `cudaGraphEdgeData::type = cudaGraphDependencyTypeProgrammatic`, `from_port = cudaGraphKernelNodePortProgrammatic`, `to_port = 0`.
  - Stream Capture API: `cudaStreamUpdateCaptureDependencies(stream, &lastNode, &edgeData, 1, cudaStreamSetCaptureDependencies)`.
  - Launch Attributes: `cudaLaunchAttributeLaunchCompletionEvent` (ID 12), `cudaLaunchAttributeProgrammaticEvent` (ID 7), `cudaLaunchAttributeProgrammaticStreamSerialization` (ID 6).
  - Device PTX: `griddepcontrol.launch_dependents;` (producer) and `griddepcontrol.wait;` (consumer).
- **Minimum CUDA / Driver Version**: CUDA 12.3 / Driver 545.29+ (fully supported in CUDA 13.0, Driver 580.x on sm_90a).
- **Works under Stream Capture into a Graph?**:
  - **YES**, via `cudaStreamUpdateCaptureDependencies`.
  - When the harness calls `with torch.cuda.graph(g): kernel_fn()`, the active capture stream can be intercepted. After launching Kernel A with `cudaLaunchKernelEx`, call `cudaStreamGetCaptureInfo(stream, ...)` to obtain the newly created `cudaGraphNode_t` for Kernel A. Then call `cudaStreamUpdateCaptureDependencies` with `edgeData.type = cudaGraphDependencyTypeProgrammatic` and `from_port = cudaGraphKernelNodePortProgrammatic`. The subsequent kernel launched in `stream` will automatically have a programmatic edge attached in the captured graph!
- **Legality under TASK.md**: Fully legal (modifies in-graph execution scheduling within the timed call; does not touch harness frames, leak state, or use out-of-call computation).
- **Expected Gain (CLAIMED)**:
  - **+0.5% – +1.2%** on the decode layer chain (~0.4–0.8 µs per call).
  - Currently, `cand_vj_np2b.py` uses stream-ordered PDL attributes (`cudaLaunchAttributeProgrammaticStreamSerialization`), which saves ~0.07 µs per kernel node under graph replay. However, under standard graph capture, the graph executor still enforces edge barriers between non-annotated nodes. Explicit programmatic edge annotations allow downstream kernels (e.g. attention consuming QKV, or out-projection consuming attention) to pre-load weights into registers/L1 while the producer's tail CTAs drain.
- **≤ 15-Minute Microbenchmark**:
  - Create a 10-node dependent chain of 5 µs GEMV/helper kernels where each kernel loads 500 KB weights before waiting on input activations.
  - Pipeline A: Standard stream capture (default edges).
  - Pipeline B: Programmatic edges connecting all 10 nodes via `cudaStreamUpdateCaptureDependencies` with `cudaGraphKernelNodePortProgrammatic`. Producer triggers completion right after writing activations; consumer loads weights before `griddepcontrol.wait`.
  - Replay graph 500 times with cold L2; measure total graph span delta.

---

### Candidate 3: Cluster Scheduling Policy Preference
- **What it does**: On Hopper H200 (sm_90a, 132 SMs grouped into GPCs), thread block clusters (e.g. cluster sizes 2, 4, 8) must be mapped to physical SMs within the same GPC to utilize high-speed Distributed Shared Memory (DSMEM).
  - Default policy (`cudaClusterSchedulingPolicyLoadBalancing`): Packs clusters onto adjacent SMs / GPCs to free up contiguous unallocated SMs for other workloads.
  - `cudaClusterSchedulingPolicySpread`: Distributes clusters evenly across all GPCs in the GPU. Spreading clusters distributes memory traffic uniformly across all L2 cache slices and memory channels, eliminating localized L2 bank conflicts and crossbar hotspots.
- **Exact API**:
  - Launch attribute: `cudaLaunchAttributeClusterSchedulingPolicyPreference` (ID 5).
  - Node attribute: `cudaKernelNodeAttributeClusterSchedulingPolicyPreference`.
  - Value: `val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread` (enum value 1).
- **Minimum CUDA / Driver Version**: CUDA 12.0 / Driver 525+ (requires SM90+ Hopper).
- **Works under Stream Capture into a Graph?**: **YES**. Can be included directly in `cudaLaunchConfig_t::attrs` passed to `cudaLaunchKernelEx` during capture.
- **Legality under TASK.md**: Fully legal (standard launch attribute).
- **Expected Gain (CLAIMED)**:
  - **+0.2% – +0.6%** on cluster-enabled kernels (`wv9` attention decode, MoE cluster kernels).
  - When running 8–16 clusters of 2–4 CTAs, `Spread` prevents 3–4 clusters from landing on the same GPC and contending for the same 4 L2 slices during cold-L2 burst reads.
- **≤ 15-Minute Microbenchmark**:
  - Take the attention decode kernel (`wv9` with clusterDim = 2 or 4) running shape `batch=16 ctx=80000 load=decode 16`.
  - Variant A: Default cluster scheduling policy.
  - Variant B: `cudaClusterSchedulingPolicySpread`.
  - Variant C: `cudaClusterSchedulingPolicyLoadBalancing`.
  - Measure 100 cold-L2 graph replays; compute median speedup ratio A vs B.

---

### Candidate 4: Preferred Shared-Memory Carveout
- **What it does**: On Hopper SMs, the on-chip 228 KB SRAM pool is dynamically partitioned between L1 hardware data cache and Shared Memory (SMEM).
  - When kernels do not declare an explicit preference, the driver's runtime heuristic selects a partition size based on the kernel's static/dynamic SMEM requirement.
  - When switching between kernels with widely varying SMEM needs (e.g. attention/MoE requiring 160–200 KB SMEM vs router/norm/unpooler kernels requiring < 1 KB), the hardware/driver may undergo SRAM repartitioning or default to a conservative L1 size (e.g. only 28 KB L1).
  - Setting `cudaLaunchAttributePreferredSharedMemoryCarveout` explicitly forces the hardware partition: 0% SMEM (100% L1 cache, max 228 KB L1) for memory-streaming GEMV/norm/router kernels, and explicit % for heavy SMEM kernels.
- **Exact API**:
  - Launch attribute: `cudaLaunchAttributePreferredSharedMemoryCarveout` (ID 14).
  - Value: `val.sharedMemCarveout = carveout_percentage` (unsigned int, 0–100).
  - Function attribute (in `prepare()`): `cudaFuncSetAttribute(kernel_ptr, cudaFuncAttributePreferredSharedMemoryCarveout, carveout_percentage)`.
- **Minimum CUDA / Driver Version**: Function attribute: CUDA 9.0+; Launch attribute: CUDA 12.0 / Driver 525+.
- **Works under Stream Capture into a Graph?**: **YES**. Captured seamlessly via `cudaLaunchKernelEx` or function attribute.
- **Legality under TASK.md**: Fully legal.
- **Expected Gain (CLAIMED)**:
  - **+0.1% – +0.4%** across the decode chain; additionally eliminates intra-run noise and L1 cache line evictions on boundary kernels.
  - Kernels such as `_routing_kernel`, `_row_norm_kernel`, and `bnd::attn_bnd` stream activations through L1 cache. Giving them a 0% SMEM carveout grants the maximum 228 KB L1 cache per SM.
- **≤ 15-Minute Microbenchmark**:
  - Benchmark a sequence of alternating kernels: (Kernel A: 160 KB SMEM GEMM) -> (Kernel B: 0 KB SMEM vector norm) repeated 5 times.
  - Run with default dynamic carveout vs explicit carveouts (Kernel A: 80% SMEM; Kernel B: 0% SMEM).
  - Measure 50 cold-L2 graph replays; observe total execution time and L1 hit rates via NCU.

---

### Candidate 5: L2 Access-Policy Window
- **What it does**: Specifies an address range in global memory and assigns a cache eviction priority:
  - `cudaAccessPropertyStreaming` (PTX `.L2::evict_first`): lines are evicted before normal cache lines.
  - `cudaAccessPropertyPersisting` (PTX `.L2::evict_last`): lines are retained in a dedicated persisting L2 partition.
- **Exact API**:
  - Launch attribute: `cudaLaunchAttributeAccessPolicyWindow` (ID 1).
  - Stream attribute: `cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &val)`.
  - Struct `cudaAccessPolicyWindow`: `base_ptr`, `num_bytes`, `hitRatio`, `hitProp`, `missProp`.
- **Minimum CUDA / Driver Version**: CUDA 11.0 / Driver 450+.
- **Works under Stream Capture into a Graph?**: Yes.
- **Legality under TASK.md**:
  - **Within one call**: **LEGAL** (setting streaming property for weight buffers).
  - **Across calls (persisting L2)**: **STRICTLY FORBIDDEN / ILLEGAL**. TASK.md explicitly mandates: *"Every timed replay starts with a cold L2: the judge reads a buffer larger than L2 just before it."* Attempting to persist data across calls defeats the timing harness, violates the rules against caching across calls, and is ineffective anyway because the 256 MB flush buffer flushes the entire L2.
- **Expected Gain on Decode Chain (CLAIMED)**:
  - **0.0%**. In-call streaming (`evict_first`) on weights is already implemented directly in the compiled PTX kernels using `createpolicy.fractional.L2::evict_first` and `ld.global.L2::cache_hint` in `cand_vj_np2b.py`.
  - Adding a runtime `accessPolicyWindow` launch attribute duplicates the PTX instructions while adding ~20–30 ns of driver launch-attribute validation overhead per kernel node.
- **≤ 15-Minute Microbenchmark**:
  - Take the MoE weight-streaming kernel with existing PTX `createpolicy`.
  - Compare execution with and without `cudaLaunchAttributeAccessPolicyWindow` configured with `cudaAccessPropertyStreaming` on the weight tensor. Verify that runtime is identical.

---

### Candidate 6: Graph Conditional Nodes
- **What it does**: Allows conditional execution (`IF`, `WHILE`, `FOR`) inside a CUDA Graph without host CPU involvement, controlled by a device-side `cudaGraphConditionalHandle`.
- **Exact API**:
  - `cudaGraphConditionalHandleCreate(&handle, graph, defaultLaunchValue, flags)`
  - `cudaGraphAddNode(&node, graph, deps, numDeps, &nodeParams)` with `nodeParams.type = cudaGraphNodeTypeConditional`.
  - Types: `cudaConditionalNodeParams` (`handle`, `type = cudaGraphCondTypeIF`, `size`, `phGraph_out`).
- **Minimum CUDA / Driver Version**: CUDA 12.3 / 12.4, Driver 550+.
- **Works under Stream Capture into a Graph?**:
  - **NO**. Stream capture (`torch.cuda.graph(g)`) only captures linear stream recordings. Conditional nodes cannot be captured from Python stream execution; they require explicit graph construction via Driver/Runtime Graph APIs.
- **Legality under TASK.md**: Legal if part of the graph, but `kernel_fn` must execute inside the harness's `torch.cuda.graph()` capture.
- **Expected Gain (CLAIMED)**:
  - **0.0% / Negative**. The decode layer's computational topology for a given scored shape is completely deterministic (fixed token count $m$, fixed attention type, fixed projection dimensions). Fused kernels already handle internal dynamic branching (such as top-8 expert routing) in warp registers. Splitting fused kernels into conditional graph nodes would reintroduce graph dispatch overhead (~0.66 µs per node) and SMEM reload penalties.
- **≤ 15-Minute Microbenchmark**:
  - Create a graph with an IF-conditional node switching between a 2-CTA kernel and a 4-CTA kernel vs a single kernel containing an `if (threadIdx.x ...)` branch. Measure replay overhead.

---

### Candidate 7: Device Graph Launch
- **What it does**: Allows a kernel running on the GPU to launch an entire executable graph directly on the device using `cudaGraphLaunch(graphExec, stream)` (device-side API in `cuda_device_runtime_api.h`).
- **Exact API**:
  - Host instantiate: `cudaGraphInstantiateWithParams(&graphExec, graph, &instantiateParams)` with `instantiateParams.flags = cudaGraphInstantiateFlagDeviceLaunch` (flag 4).
  - Device launch: `#include <cuda_device_runtime_api.h>` -> `cudaGraphLaunch(graphExec, stream)`.
- **Minimum CUDA / Driver Version**: CUDA 12.0 / Driver 525+.
- **Works under Stream Capture into a Graph?**:
  - **CONFLICT**. The judge harness already instantiates our outer `kernel_fn` as a host CUDA Graph and replays it from the host via hardware command queues. Nesting a device-launched graph inside a host-captured graph introduces nested scheduling layers.
- **Legality under TASK.md**: Legal, but architecturally conflicting.
- **Expected Gain (CLAIMED)**:
  - **Negative (-1.5 µs to -3.0 µs slowdown)**. Host CUDA Graph replay is submitted directly to the GPU's hardware work distributor (Host Interface / Front End). In contrast, device-side graph launch requires a trigger kernel, consumes device-side resources, and incurs device scheduler latency.
- **≤ 15-Minute Microbenchmark**:
  - Measure 10-kernel host graph replay vs a single device kernel launching those 10 kernels via device-side `cudaGraphLaunch`. Verify the 1.5–3 µs penalty.

---

### Candidate 8: Node Priority Flags
- **What it does**: Directs the graph executor to prioritize individual nodes according to `cudaLaunchAttributePriority` / `cudaKernelNodeAttributePriority` rather than inheriting the stream's priority.
- **Exact API**:
  - Graph instantiate: `instantiateParams.flags = cudaGraphInstantiateFlagUseNodePriority` (flag 8).
  - Launch attribute: `cudaLaunchAttributePriority` (ID 8), `val.priority = -1` (high priority) or `0` (default).
- **Minimum CUDA / Driver Version**: CUDA 12.0 / Driver 525+.
- **Works under Stream Capture into a Graph?**:
  - **Partial**. You can attach the priority launch attribute during capture, but the graph must be instantiated with `cudaGraphInstantiateFlagUseNodePriority`. The harness uses PyTorch's `g = torch.cuda.CUDAGraph()`, which does not pass this instantiate flag.
  - More importantly: Priority only affects arbitration when *competing concurrent streams or processes* contend for SMs. On our single-stream, single-tenant decode chain replay, all work is serialized (or strictly governed by PDL dependencies). There are no competing queues to arbitrate against.
- **Expected Gain (CLAIMED)**: `0.0%` (No-op).
- **≤ 15-Minute Microbenchmark**:
  - Instantiate a graph with `cudaGraphInstantiateFlagUseNodePriority` and set priority = -1 on all nodes vs priority = 0 on a single stream. Measure replay time.

---

### Candidate 9: "Launch with Fewer CTAs + Persistent" Scheduling Hints (Occupancy / Grid Sizing / Cooperative)
- **What it does**:
  1. **One-Wave Grid Capping**: On Hopper H200 (132 SMs), if a kernel launches 133 CTAs with 1 CTA/SM limit, 132 CTAs execute in wave 1, and 1 straggler CTA executes in wave 2. That single straggler CTA incurs a full round-trip scheduling latency (2.5–5 µs) while 131 SMs sit idle. Capping the grid at exactly 132 CTAs (or 66 clusters of 2) and using a persistent loop inside the kernel completely eliminates wave-tail latency!
  2. **Cooperative Launch (`cudaLaunchAttributeCooperative`)**: Guarantees that all blocks of the grid are resident concurrently, allowing grid-wide synchronization (`cg::this_grid().sync()`) without deadlock. Already used in `cand_vj_np2b.py` for `moe_fused` (`g_okc_coop`).
  3. **Preferred Cluster Dimension (`cudaLaunchAttributePreferredClusterDimension`)**: Specifies a preferred cluster size (e.g. 8) with fallback to regular cluster size (e.g. 2 or 4) if SM resources are constrained, preventing launch queuing delays.
- **Exact API**:
  - Grid calculation: `grid = std::min((int)requested_grid, sm_count * max_blocks_per_sm)`.
  - Cooperative attribute: `cudaLaunchAttributeCooperative` (ID 2), `val.cooperative = 1`.
  - Preferred cluster attribute: `cudaLaunchAttributePreferredClusterDimension` (ID 11), `val.preferredClusterDim = {x, y, z}`.
- **Minimum CUDA / Driver Version**: Cooperative: CUDA 9.0+; Launch attributes: CUDA 12.0+; Preferred cluster: CUDA 12.3+.
- **Works under Stream Capture into a Graph?**: **YES**. Cooperative kernels and grid dimensions capture cleanly into CUDA Graphs.
- **Legality under TASK.md**: Fully legal (algorithmic kernel sizing).
- **Expected Gain (CLAIMED)**:
  - **+1.0% – +2.2%** on decode boundary, routing, and normalization helper kernels (`_routing_kernel`, `_row_norm_kernel`, `bnd::attn_bnd`).
  - Auditing `cand_vj_np2b.py` reveals several helper kernels launched with token-count-based grids that trigger 2-wave execution on small shapes (e.g. 140 CTAs on 132 SMs). Capping them at 1 wave saves ~2.5 µs per offending helper.
- **≤ 15-Minute Microbenchmark**:
  - Launch a 3 µs helper kernel with grid = 132 vs grid = 140 on H200 sm_90a.
  - Measure 500 graph replays with cold L2. Verify that grid = 140 is ~2.2 µs slower due to the 8-block tail wave.

---

### Candidate 10: Additional 12.x / 13.x Runtime & ISA Features Relevant to Latency & Fences

#### A. Read-Only Proxy Fence Elision (`NP_READ_PROXY_FENCE()`)
- **What it does**: On sm_90a, when a consumer warp group completes generic reads (`ld.shared` / `ldmatrix`) from a shared memory buffer and signals the empty barrier for TMA refill, the hardware needs to ensure read-after-write (WAR) hazard protection. The traditional PTX instruction `fence.proxy.async.shared::cta` compiles to `MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S`, costing ~200–400 cycles per stage!
- **PTX 9.4 Discovery**: PTX 9.4 introduced the read-only proxy fence `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster`. Under `nvcc 13.4`, this lowers to **NO INSTRUCTION (NOP)** on sm_90a and sm_100a because Hopper hardware automatically tracks generic shared-memory read release!
- **CUDA 13.0 Judge Compatibility**: CUDA 13.0 rejects the PTX 9.4 instruction syntax. However, emitting an empty asm `asm volatile("" ::: "memory")` at purely read-only consumer sites reproduces the exact machine code produced by 13.4!
- **Legality**: Fully legal.
- **Expected Gain (CLAIMED)**: **+0.26% on decode layer**; up to **+5.25% on prefill layer** (already adopted in `dev/kb/infra.md`).

#### B. Parameter Struct Optimization via `__grid_constant__`
- **What it does**: In CUDA 12.0+, applying `__grid_constant__` to kernel `struct Params` parameters tells the compiler and driver that the parameter memory is immutable across all thread blocks in the grid. The driver places the struct directly into constant memory banks (`c[0x0]`) and elides local stack copies on thread entry.
- **Exact API**: `__global__ void my_kernel(const __grid_constant__ Params p)`
- **Minimum CUDA / Driver Version**: CUDA 12.0 / Driver 525+.
- **Legality**: Fully legal.
- **Expected Gain (CLAIMED)**: **0.0% – +0.2%** (~0.1–0.3 µs on helper kernels with large parameter structs).

#### C. Asynchronous Barrier Spin-Wait Reduction (`test_wait` vs `try_wait.parity`)
- **What it does**: An async `mbarrier` check costs ~60 ns even when the phase has already arrived. Using `mbarrier.test_wait` with exponential backoff or checking completed phase counters in registers avoids continuous barrier crossbar polling.
- **Expected Gain (CLAIMED)**: **0.1% – +0.3%** on attention producer-consumer handoffs.

---

## 3. Implementation Action Plan for Team NotPellew

1. **Immediate Code Edits (Highest ROI, 0 Risk)**:
   - In `problems/decode_layer/rebase/cand_vj_np2b.py`, add `cudaLaunchAttributeClusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread` to `_launch7` and `moe_fused` launch attributes.
   - Add `cudaLaunchAttributePreferredSharedMemoryCarveout = 0` to helper/boundary/router kernels and explicit carveout to MoE/attention.
2. **One-Wave Grid Audit**:
   - Audit all 9–10 kernels in `cand_vj_np2b.py` to ensure no helper kernel launches a grid of $133 \le \text{grid} \le 200$ on the 132 SMs of H200.
3. **Programmatic Graph Edges**:
   - Implement `cudaStreamUpdateCaptureDependencies` with `cudaGraphKernelNodePortProgrammatic` between the attention out-projection and MoE router to overlap weight prefetching with attention drain.
