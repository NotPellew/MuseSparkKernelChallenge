# T3 independent plan: Yannic's serving decisions (router_gemm "use it"; wait-shift #1 falsifier; wait-shift #2 trace read). Written from your note's TITLE only, BEFORE reading 20261030-2227

## 1. router_gemm: "use it" (serving; c1 = TF32 F.linear 22 µs / layer; c ≥ 16 = the 6-kernel BF16 hi / lo split chain, exposed 1.13-1.44 ms / step)
- **Desk first:** read router_gemm's source in the vendored SGLang tree:
  - arch guards: the "6.8 µs on B300" comment suggests it was written for sm_100. Does it compile and run on sm_90a at all? That's the first go / no-go.
  - signature, MAX_TOKENS, weight layout (the fp32 [K, N] copy you flagged), and the math: true FP32 FMA, or bf16 inputs + fp32 accumulate?
  - the call sites where F.linear / forward_split2 would be swapped, per token-count range.
- **Memory:** an fp32 [8192, 256] copy = 8.4 MB / layer × 62 ≈ 0.52 GB extra per rank. Check it against the KV-cache budget (`--mem-fraction-static 0.85`). Alternatively, transpose / keep a single copy if the kernel allows.
- **Numerics BEFORE speed:** router_gemm vs the current path (TF32 at c1, the hi / lo split at c ≥ 16) vs an fp64 reference on real-shaped inputs (the rehearsal shard + judge-like activations): top-8 id identity rate, weight bits, tie behaviour. forward_split2 exists to emulate fp32 with bf16 MMA, so router_gemm must be at least as accurate. Any id flip vs stock = a determinism question for D4 / D5.
- **Local:** a unit test on the 5070 Ti if it builds for sm_120 (else CPU numerics only). **Box (next serving window):** a rehearsal arm with router_gemm at c1 / 16 / 32, step time + the critical-path re-bucket + determinism.
- **Pre-registered gate:** the exposed router time drops by ≥ 0.5 ms / step at c16 (and doesn't grow at c1), ids identical to the fp64-faithful path on the gate shapes, D4 / D5 / D7 not worse. Rules: a patch under python/sglang is allowed (serving/RULES.md); the flags stay unchanged.

## 2. wait-shift #1: the router-starvation falsifier (the router chain starts 21-31 µs into the main GEMM at c ≥ 16, though the source forks before pre_expert_proj)
- **Zero-cost first:** from the existing traces, per layer: the main GEMM's grid vs 132 SMs and its wave structure, the main GEMM's per-CTA end times if visible (else its end), and the router's first-kernel start. If the router starts exactly when the first main-GEMM CTAs retire, that's starvation-consistent. If it starts at a fixed offset unrelated to CTA retirement, look for a host / launch-order cause instead (graph node order, an event wait).
- **Causal falsifier (cheap knob):** create the router side stream with HIGH priority (cudaStreamCreateWithPriority, a one-line patch where the stream is made). Starvation → the router starts earlier and its exposed time drops; no change → not starvation.
  - A second knob only if needed: cap the main GEMM's grid (fewer CTAs than SMs) in a lab run.
- **Gate:** the router-start offset falls by ≥ 50 % with high priority, or not. Report "time moved" (does the main GEMM slow down by what the router gains?).

## 3. wait-shift #2: the post_expert_proj trace read (+3.3 µs / layer after our MoE vs stock, c16 / 32; "time moved")
- **Zero-cost, existing traces, both arms, per layer:**
  - (a) MoE end → post_expert_proj start gap;
  - (b) post_expert_proj duration;
  - (c) does post_expert_proj START before our MoE ends (PDL / early launch), so its duration includes waiting?
  - (d) the correlation of post_expert_proj duration with the preceding MoE's end time / duration per instance.
- **Readings:**
  - it starts early and waits → time moved INTO it from our MoE tail (accounting only, not a loss);
  - it starts after and runs slower → state left by our MoE: L2 contents (our MoE streams ~50 MB of experts and evicts post_expert_proj's 67 MB weights' lines?) or the SM carveout config (our MoE's 214 KB smem → the 228 KB split; the GEMM prefers another → reconfigure).
- **Then local:** an L2-flush microbench (post_expert_proj-like GEMM after a 50 MB stream vs after a flush), on the 5070 Ti for direction only and the box for size.

## Order and cost
2 + 3 desk reads tonight / tomorrow (zero box), then 1 desk (source + numerics). The box arms (router_gemm, stream priority) go into the next serving-capable window, not window B's B1.
