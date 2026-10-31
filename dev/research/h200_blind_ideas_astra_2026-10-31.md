# Blind H200 mechanisms — Astra — 2026-10-31

Written after clock check: **2026-10-31 13:25:49 UTC**. Independent research; no comparison performed. Seal: hash the completed file externally; the returned digest seals these exact bytes, avoiding a self-referential digest.

**Evidence status:** no new hardware measurements, compilation, experiments, or timing. All quantitative estimates below are **DERIVED / CLAIMED**, never MEASURED. Novelty means independently proposed here, not a claim of invention or absence from existing candidates.

**Blind boundary:** read root/problem specifications, binding AGENTS instructions, original baseline/reference computation and its NVFP4 helper, and public primary sources. No optimized candidate, implementation lane, task ledger, mailbox, research report, plan, or live board was consulted. Supplied AGENTS contains historical context; it is used only for constraints. No project memories were consulted. Only this report is written. No public source code is copied.

## First slate

These are independent intervention axes, not a proposal to combine nine changes immediately. The first three have the strongest operation-count derivations. Rows 4 and 5 attack address/dependency stalls; row 6 removes a concrete materialization; rows 7–9 ask bounded hardware/integration questions.

| ID | Mechanism and first target | One-knob causal comparison | Cheapest decisive observation |
|---|---|---|---|
| 1 | Transpose short-token matrix products so the short dimension occupies WGMMA N, not M; BF16 projections first, decode attention second | Same logical output tile, K partition, loads and precision; conventional versus transposed product | Less padded tensor work and fewer accumulator registers; establish whether instructions/bytes actually leave the critical path |
| 2 | Decode E2M1 nibbles directly into BF16 bit patterns with register byte tables | Change only unscaled nibble decoder; retain scale math, weight layout and GEMM | Exhaust all 16 codes, then compare dependent decode latency and independent decode throughput |
| 3 | Share one online-softmax maximum across two adjacent score tiles | Same QK/PV tile shapes and loads; maximum/rescaling group size 1 versus 2 | One fewer output-vector rescale per two tiles, without extra QK or key reads |
| 4 | Pipeline page-table address generation separately from KV payload loading | Address lookahead 0 versus 1 tile; same payload ring and consumers | KV sectors unchanged but address-dependent load stalls shrink |
| 5 | Release K stages after their last QK read, independently of V stages | Same buffers and occupancy; coupled versus separate K/V release points | K producer makes progress during softmax/PV; fewer producer-empty-stage waits |
| 6 | Pair gate/up output ownership and perform SwiGLU after explicit BF16 rounding in the W13 epilogue | Same interleaved weight bank and W13 tile grid; materialize versus fused epilogue | Remove W13 intermediate write/read and one activation launch |
| 7 | Use PDL to pre-stage immutable dense weights during a preceding normalization | Same two kernels and preamble; ordinary versus programmatic dependency | Successor preamble overlaps predecessor while dependent input reads remain ordered |
| 8 | Decode an NVFP4 weight tile once per two-CTA cluster, copy decoded tile locally to the second consumer | Same two token tiles; per-CTA decode versus one decode plus DSM transfer | Saved decode work exceeds additional cluster-transfer and barrier cost |
| 9 | Test hardware inline compression of exact BF16 weights, with byte-plane repacking only as a separate follow-up | Ordinary versus compression-enabled allocation, identical bytes and reader | Actual compressed-allocation grant plus cold-stream improvement; otherwise no claim |

## Computation and lower bounds that constrain these ideas

The baseline gives BF16 dense weights with shapes `(N,K) = (2304,8192), (8192,1024), (4096,8192), (8192,4096)`, plus the specified small-token unpooler slice. Router weights and small-token router input remain FP32. See root `baseline.py:17–42` and `problems/decode_layer/baseline.py:315–342`.

For a BF16 dense product, useful work is `2MNK`, dominant weight traffic is `2NK` bytes, and weight-only arithmetic intensity is approximately `M` FLOP/byte. The specification's illustrative `989 TFLOP/s / 4.8 TB/s` ratio is about **206 FLOP/byte**. This is a claimed ideal roofline, not an achieved H200 rate. Reducing padded math at tiny M can help instruction issue, registers and occupancy even when it cannot lower the weight-byte floor.

For attention, each physical token contains two KV heads of width 64 in each of K and V: **256 payload bytes/token**. An illustrative 80,000-token request therefore has **20.48 MB** of payload and a **4.27 us** ideal transfer time at the specification's bandwidth, before page metadata, launch costs, new-cache writes, or actual length variation. Eight query heads share each KV head; a verify block supplies eight queries per head. These are opportunities for reuse, not permission to assume physical page contiguity.

NVFP4 costs `0.5 + 1/16 = 0.5625` stored bytes/weight before the negligible per-expert tensor scales. A local expert's W13 plus W2 contains `3 * 4096^2` weights: **28,311,552 bytes**. Persistent decompressed BF16 banks would expand this substantially and violate the required storage approach. All proposed decoding occurs inside the timed computation, from a single stored NVFP4 layout.

## 1. Put the short dimension on the narrow side of WGMMA

**Basis.** Hopper BF16 WGMMA supports `m64n8k16` with FP32 accumulation [P]. Instead of computing `C = X W^T`, compute `C^T = W X^T`. This is algebra, not approximate factorization.

For one 64-feature tile and `M <= 8`, conventional 64-token-by-64-feature execution pads to `64 x 64`; transposed execution uses `64 x 8`. Per K slice, padded work and accumulator element count fall by **8x**. At M=16 or 32 the corresponding ratios against that conventional tile are **4x** or **2x**. The count of WGMMA issue instructions need not fall: a narrower instruction performs less work. Never report an 8x instruction-count or latency improvement from this calculation.

**Cost moved.** Logical weight bytes remain identical. The costs added are output-layout conversion/coalescing, potentially less favorable shared-memory descriptors, and altered lane ownership. A 64x8 FP32 accumulator has 512 values rather than 4096; divided across 128 participating threads that is 4 rather than 32 accumulator values per thread, excluding all other state. This can free resources for outstanding loads or another resident block. It does not prove that the hardware execution time scales with N.

**Portable:** yes, for local dense products on TP8/EP8; no collective algebra changes. Exclude the FP32 router at T<=8. The activation output is rounded to BF16 at the original boundary. Use one lossless weight representation, not a menu of stored MoE banks.

**Control / falsifier.** Start with pooler M=8, same logical 64-output-feature tile and same K partition. Hold weight load bytes, stages and split-K fixed. Compare product orientation, accounting for all transpose/store work. First reject a mapping with unavoidable spills or noncoalesced output dominating the saved work. Then compare clean graph time against A/A. A tuned warp-MMA or SIMT short-M path is an additional competing control, not part of the orientation A/B.

**Prediction versus alternative.** The hypothesis predicts lower accumulator pressure and shorter compute-active portions while cold weight bytes remain unchanged. If only residency changes, the result is an occupancy-mediated win, not faster individual WGMMA issue. If both orientations already hit the same cold weight floor, a null timing result is expected and bounds the useful opportunity at that shape.

**Deeper attention extension.** For one KV head and decode q_len=1, pack its eight query heads as eight columns. With 64 keys per tile and d=64:

`S^T = K[64,64] Q^T[64,8]`

`U^T = V^T[64,64] P^T[64,8]`.

Both products have 64x8 outputs, whereas a query-major 64-row mapping pads eight real query rows to 64. Softmax now reduces along the key rows of `S^T`; numerator rescaling applies by query column of `U^T`. This exposes a real trade: less padded tensor work versus cross-lane score reductions and probability/V operand-layout transformations. For q_len=8, eight heads times eight query positions already provide 64 real query rows; the orientation advantage can disappear. Test the attention extension separately from the dense experiment.

FP8 operand layout is particularly consequential: FA3 explicitly discusses V transposition for its second GEMM [F]. Do not infer that mathematical transposition gives a free physical transpose. Begin with an FP8-cache-to-BF16-operand implementation if that makes the causal mapping auditable; it changes no cache precision and keeps Q at its allowed precision. Keep both orientation arms on that same arithmetic path. A subsequent native-FP8 comparison is a different experiment.

**Uncertainty / closure.** High confidence in padding arithmetic; unknown narrow-WGMMA throughput and conversion cost. A bad layout falsifies that layout. Closing the opportunity requires showing the best feasible narrow orientation loses after accounting for transpose traffic and residency, or that the existing byte floor leaves no measurable margin.

## 2. E2M1 is a tiny exact register lookup, not a general floating conversion

**Basis.** `problems/moe_w4a16/nvfp4.py:23–47` defines magnitudes `[0,.5,1,1.5,2,3,4,6]`, with sign bit 3. Their BF16 magnitude bit patterns are exactly:

`0000 3f00 3f80 3fc0 4000 4040 4080 40c0`.

The low-byte table is `00 00 80 c0 00 40 80 c0`; the high-byte table is `00 3f 3f 3f 40 40 40 40`. Both tables fit in two 32-bit registers each. Four consecutive packed nibbles already form four byte-selection indices. Mask the selector with `0x7777`, select four low bytes and four high bytes, interleave them into two BF16x2 words, then insert the four signs. Generic PTX `prmt` supplies the byte selection [P]. Masking is essential: selector bit 3 requests sign replication rather than an index 8–15.

**DERIVED instruction skeleton:** four byte permutations per four magnitudes (two lookups, two interleaves), plus sign expansion/insertion, selector masking, and extraction of the second nibble quartet. This is not a complete SASS count and may lose to an arithmetic decoder. A useful independent derivation is `bits(q)=0x3f00+(q<<6)` for magnitude codes q>=2; q=1 and q=0 are the two exceptions. That offers a second builder implementation of the same exact mapping without a memory lookup.

**Cost moved.** Remove magnitude-table memory accesses or a long scalar conversion/selection sequence, moving work to integer/permute issue slots and constant registers. Scales, their precision, and the expert's FP32 global scale are unchanged. Converting an exact E2M1 magnitude into BF16 does not authorize prematurely rounding the scaled weight or moving global scales through nonlinearities.

**Portable:** yes, for either expert GEMM with its original BF16 activation contract and one packed weight bank. Native FP4 conversion opcodes found in newer PTX documentation are not an H200 solution [P].

**Control / cheapest falsifier.** Exhaust all 16 codes, including signed zero, and all code positions in a packed word; then compare the same unscaled decoder in a dependent chain and in independent streams of words. Keep a live checksum/output so work cannot disappear. In the actual GEMM, replace only that decoder, preserving scale multiplication order, packing, fragment distribution and stage count. Reject if extra signs/shuffles/register pressure erase the apparent instruction saving.

**Prediction versus alternative.** Improvement should survive L1-resident weights if decode issue was limiting; unchanged HBM bytes with shorter consumer starvation supports it. A gain only when a lookup misses cache indicates lookup latency, not a generally cheaper dequantizer. Compiler-generated identical SASS closes only the claimed source-level distinction.

**Uncertainty / closure.** Exact representation is proved by the table. Sign expansion, operand permutation and the current comparison decoder determine performance. A complete instruction/critical-path comparison or equal-or-better arithmetic implementation can close this particular PRMT path; a failed first implementation cannot close exact bit-level decoding as a direction.

## 3. Two score tiles, one softmax rescaling pass

**Basis and derivation.** Maintain stable attention state `(m,l,u)`, where l is the unnormalized probability sum and u the unnormalized value numerator. For two score tiles s1,s2, define:

`m' = max(m, max(s1), max(s2))`

`a = exp(m-m'); p1 = exp(s1-m'); p2 = exp(s2-m')`

`l' = a*l + sum(p1) + sum(p2)`

`u' = a*u + p1*V1 + p2*V2`.

This computes the same real-arithmetic softmax as two ordinary updates. It keeps every key and value. Compared with two per-tile updates, it removes one multiplication of each component of u, one rescaling of l, and one scalar rescaling exponential per query. QK/PV work and the per-key exponential count remain unchanged. FA3's online-state and staged-score formulation provide the starting point [F]; this proposal changes rescaling granularity, not merely overlap order.

At d=64, one pair removes **65 state-scaling multiplications/query**, plus the scalar exponential. For illustrative `S=80000`, tile width 64 and 16 query heads, there are 625 pairs, giving roughly **650,000 eliminated state-scaling multiplications/request** for one-token decode. Boundary initialization can reduce the exact count slightly. This is an operation estimate, not a runtime prediction.

**Cost moved.** Hold the first score tile until the second maximum is available, lengthening score and possibly V lifetimes. Extra live score storage is `4*Q*Bkey` bytes: **2048 bytes** for Q=8,Bkey=64, but **16,384 bytes** for Q=64. PV begins later in each pair. Removed vector rescaling may be exchanged for shared-memory traffic, registers and a pipeline bubble.

**Portable:** yes in mathematical structure; numerical qualification required. Keep the same probability arithmetic precision in both arms, no coarser Q, no omitted low-weight terms, and explicitly form/round `BF16(u/l)` before output RMSNorm. Do not cancel softmax normalization against RMSNorm: BF16 rounding and epsilon prevent that simplification.

**Control / falsifier.** Reserve the same two-tile score storage in both arms, same individual MMA shapes, loads, tile count and KV partition. Toggle only grouping 1 versus 2. First exercise a two-tile attention block with contrasting maxima, equal maxima, outlier logits and cancelling values; compare numerical errors, then a long sequence for steady state. A first short H200 screen can determine whether extra score lifetime spills or breaks occupancy before attempting integration.

**Prediction versus alternative.** Lower vector ALU/SFU work with identical key bytes and MMA operations supports the intended mechanism. A gain accompanied only by a larger memory transaction is a load-tiling effect, which this control should exclude. A loss with removed rescaling but longer QK-to-PV gaps identifies scheduling cost, not invalid algebra.

**Uncertainty / closure.** Mathematical identity is strong; floating summation/rounding differs and requires the full numerical gates. Close for a particular shape if even the cheapest two-score representation costs more than the maximum removable state work. Keep the direction open if only one register layout fails.

## 4. Give page addresses their own lookahead pipeline

**Basis.** Paged attention performs `logical index -> page-table load -> physical row -> KV load`. The page table is shared by K/V, both KV heads and all associated query heads. Loading payload asynchronously does not eliminate the dependency on the page-table result. Page-size-one random rows are not a regular TMA tensor tile; Hopper does not support the newer `tile::gather4` operation [P].

**Cost moved.** Load the next tile's page IDs and calculate offsets while consuming the current tile. Store compact page IDs or offsets, not duplicated 64-bit K/V pointers. A 64-key tile needs **256 bytes** of int32 page IDs; a 32-bit offset is permitted only after proving allocation bounds, otherwise widen at address formation. Metadata can be broadcast within the CTA to K/V and head consumers. Logical page metadata can fall from repeated reads to one read per tile; the larger expected benefit is hiding address-dependent latency, not the metadata-byte floor.

**Portable:** yes; no assumption about physical adjacency, cache allocator, page size, or repeated inputs. All addresses derive from the present call. Page-size-64 uses quotient/remainder correctly. Do not precompute input-derived addresses in prepare or retain them across calls.

**Control / cheapest falsifier.** Toggle address lookahead 0/1 with the payload ring, math, copy width and residency held fixed. Test a fixed random physical-page permutation and a contiguous mapping as separate input families. No data-dependent contiguity optimization is needed. A payload-only reader with live output can isolate the dependency chain cheaply.

**Prediction versus alternative.** Larger benefit for random rows with unchanged useful KV bytes and fewer long address stalls supports the hypothesis. More outstanding bytes due to an accidentally larger payload ring is a different mechanism. If page-table hits are already fully hidden, lookahead only increases registers and should lose.

**Uncertainty / closure.** Unknown address-generation bottleneck and scheduler response. A capacity/latency bound showing existing outstanding work already covers the chain, together with controlled null results, can close this opportunity for the tested path.

## 5. K and V do not have the same last-use time

**Basis.** QK consumes K before softmax and PV consume V. A coupled ring stage held until PV ends unnecessarily extends K's lifetime. FA3 demonstrates the relevance of asynchronous pipeline placement [F]. The proposed intervention is specifically stage ownership, independent of score-grouping in idea 3.

**Cost moved.** Separate K-free and V-free notifications. Refill a K slot after its last asynchronous QK reader has actually completed, while the corresponding V slot remains protected through PV. Buffer capacity and payload bytes can initially remain identical. This moves producer waiting from an artificial combined lifetime toward genuine K-data or V-data availability, at the cost of extra barrier state/notifications.

**Portable:** yes, with a complete buffer-lifetime proof. An instruction issue or commit is not a proof of completed reads. Cover every consumer of a shared K tile, preserve generic/async proxy publication and required WGMMA waits, and protect phase reuse. Split-KV finalization and BF16 boundaries remain unchanged.

**Control / cheapest falsifier.** Same allocated K/V slots and same consumers, toggle only K release after QK completion versus after PV completion. With a small repeated-tile loop, collect producer wait counts and clean time separately from instrumented timing. Confirm the early release does not itself require a new earlier blocking wait that cancels the benefit.

**Prediction versus alternative.** K-loading work appears in the former softmax/PV interval; K-free waits shrink while V-free waits may remain. If only total residency changes, repeat with allocation fixed. Earlier K refills can contend with V, an explicit competing explanation for regression.

**Uncertainty / closure.** Synchronization proof is feasible; benefit depends on whether K reuse was on the critical path. An already hidden K refill or a measured notification cost exceeding recoverable idle time closes the tested schedule, not all split-lifetime pipelines.

## 6. Make gate and up neighbors in ownership, then remove their materialization

**Basis.** Baseline W13 emits `[gate,up]` to BF16, `silu_and_mul` consumes it, then W2 consumes BF16 intermediate (`problems/moe_w4a16/baseline.py:127–147`). Losslessly interleave gate/up row pairs in the sole stored W13 layout so the same output owner has both completed dots.

After full K reduction, perform exactly:

`g = BF16(acc_gate); v = BF16(acc_up); z = BF16(silu(float(g))*float(v))`.

Preserve the actual activation kernel's rounding sequence if it differs in details; do not feed unrounded accumulators to SiLU. Pair ownership is the enabling change; merely placing an activation epilogue on an unpaired N tile cannot provide its missing partner.

**Cost moved.** Remove `2*I` BF16 writes and reads per local route: **8I = 32,768 bytes/route** at I=4096, plus the separate activation launch. Keep the BF16 z write for W2. Add paired accumulator lifetime, conversion and sigmoid/SFU work to W13's tail. Dominant weight bytes stay unchanged, so tiny-batch wins would chiefly come from launch/dispatch reduction.

**Portable:** yes; fully local expert computation, one weight layout, identical routing and BF16 boundaries. The stored NVFP4 values/scales are permuted losslessly. If split-K is used, only the owner of the completed reduction performs activation; partial gate/up activations are invalid.

**Control / cheapest falsifier.** Both arms use the same interleaved bank and pair-owning tile grid. Toggle BF16 materialization plus separate activation versus immediate activation from BF16-rounded registers. Start with one expert and one token tile, then hot/cold expert mixtures. Layout changes must not be smuggled into the fusion A/B.

**Prediction versus alternative.** The trace loses exactly the activation launch, and scratch traffic falls by the derived amount. W13 itself may lengthen. A win caused only by changed packing is excluded by the shared-layout control. If W13's SFU tail and register growth exceed removed launch/traffic, this fusion loses even while the operation remains correct.

**Uncertainty / closure.** Arithmetic/byte accounting is clear; pairing constraints and K-reduction ownership dominate engineering risk. Close a configuration only after the finalizer-capable pairing is accounted for, not because the first N tile cannot see both outputs.

## 7. Pre-stage weights through a programmatic dependency

**Basis.** PDL allows a successor's independent preamble to overlap a predecessor; CUDA graphs can preserve this relationship [D]. Concrete edge: post-attention normalization produces FFN input; a dense pooler successor can initialize descriptors/barriers and stage its first immutable weight tile before reading that input. Small-token router input must still be produced/read as FP32.

**Cost moved.** No math or useful weight bytes disappear. Move successor launch/preamble/first-weight latency under predecessor work, adding a programmatic synchronization and potentially increasing bandwidth contention. If p is the independently movable successor preamble and r the available predecessor tail, the ideal removable overlap interval is at most `min(p,r)`, before resource contention. Do not count the judge's replay overhead as removable work.

**Portable:** yes in principle for owned adjacent kernels; actual SGLang graph integration is **unclear until demonstrated**. Consumer reads must remain behind dependency synchronization. This is not permission to signal that data is ready when it is not, or to alter the judge's graph. Configure only one's own launches/capture. Do not bridge TP collectives with a fabricated readiness signal.

**Control / cheapest falsifier.** Same two kernels and preamble, ordinary stream dependency versus PDL. Every producer block participates in the trigger protocol; consumer synchronization occurs before dependent reads. Test resource-limited coexistence first. If the successor never begins early, or its preamble is negligible, the proposed edge has no overlap budget.

**Prediction versus alternative.** Separate nsys runs show successor setup overlapping producer tail, with complete graph time decreasing. Producer slowdown of comparable size indicates resource stealing rather than removed idle time. Correctness cannot depend on concurrency: NVIDIA explicitly makes overlap opportunistic [D].

**Uncertainty / closure.** Integration and residency, not mathematical correctness, are the main unknowns. No overlap on one oversized launch does not disprove PDL; absence of independent work or coexistence capacity on the intended edge can close that edge.

## 8. Trade duplicate NVFP4 decode for an on-chip decoded-tile transfer

**Basis.** Two token tiles for the same expert and N/K weight tile need the same decoded weights. A two-CTA cluster can assign decode to one CTA and transfer that temporary BF16 tile into the peer's local shared memory. Hopper exposes shared-to-cluster asynchronous copies [P], and the tuning guide describes cluster DSM [H]. Do not pass a remote shared-memory address directly as an ordinary local WGMMA descriptor.

**Cost moved / break-even.** For n weights, duplicated decoding costs `2D(n)`. Shared decoding costs `D(n) + transfer(2n bytes) + publication/reuse waits`. Saving requires the avoided decode and duplicate fetch work to exceed transfer, barriers and residency penalties. For n=8192, packed values plus scales are **4608 bytes**, whereas the decoded tile is **16,384 bytes**. If the alternative already shares packed data, moving a decoded tile instead increases peer-transfer payload by **11,776 bytes**. This unfavorable byte trade is deliberate: the question is whether decode issue is expensive enough to justify it.

**Portable:** yes in principle for verify/prefill expert token tiles; benefit is unclear and absent when there is only one consumer tile. Retain exactly one persistent packed layout. Temporary on-chip decoded tiles are ordinary computation, not a second stored bank. Same BF16 operand/scale arithmetic in both arms.

**Control / cheapest falsifier.** Use the same two-CTA cluster and token-tile assignment. Compare per-CTA decode against producer decode plus transfer; keep the global packed source and logical work fixed. First isolate decode versus copy cost on one representative tile with no global scheduler machinery. Reject if the best-case transfer and barriers already exceed duplicate decode. Follow with an actual two-consumer GEMM only if that inequality is favorable.

**Prediction versus alternative.** Integer decode work per tile roughly halves, but DSM traffic rises. Less tensor-core starvation with unchanged mathematical work supports the mechanism. A win only from packed-weight multicast is a distinct reuse win; measure that as its own control. Cluster occupancy losses can overwhelm both.

**Uncertainty / closure.** High. Cluster fabric latency/bandwidth, overlap and locality are empirical questions, not architectural promises. A measured break-even bound can close this tile/consumer-count regime without closing other reuse counts.

## 9. Ask whether exact BF16 weights benefit from hardware compression

**Basis.** CUDA VMM provides opt-in compressible allocations. Device support and the actual allocation's granted properties both require checking [V]. The compression algorithm and benefit for these weights are not architectural guarantees. This is the explicit undocumented-performance question in the slate.

**Cost moved.** With identical logical bytes and read instructions, successful compression may reduce physical memory traffic. No arithmetic need change. Allocation requirements and memory-system behavior may add cost; capacity reservations do not shrink merely because traffic compresses [H].

**Portable:** yes in principle for long-lived exact weights; **unclear until allocator/graph integration and real weight benefit are shown**. Applicable to serving across layers without relying on L2 persistence. Maintain a single exact representation and conservative fallback; no seed-specific codec or information discarded.

**Control / cheapest falsifier.** First compare ordinary and actually granted compressible allocations with identical byte content, alignment and reader. Test cold streams larger than L2, with live outputs. If unsupported or not granted, stop this hardware path without silently claiming compression was tested. If granted but neutral, a separate second experiment may compare BF16 byte-plane layouts: place high bytes together and low bytes together, then restore the exact bits in the timed consumer. Hold that new layout fixed for compression-on/off. This tests compressibility separately from the cost of repacking/interleaving.

**Prediction versus alternative.** Lower physical traffic or improved cold-stream time at unchanged useful bytes supports compression; a warm-only gain suggests cache behavior instead. A byte-plane transform adds reconstruction instructions and may lose despite a smaller physical stream. Random NVFP4 payload should not be presumed compressible: scale metadata is only **1/9** of its packed-plus-scale bytes even under the unrealistic assumption of eliminating every scale byte.

**Uncertainty / closure.** Very high for benefit, low for the availability test. Do not invent a compression ratio from BF16 exponent statistics. Exact allocated-property evidence and controlled streams can close the allocation question; representative real-weight tests are needed to close portability benefit.

## What is explicitly outside the candidate space

The following are explanatory rejections, not proposed experiments or candidate changes: reduced-precision small-token router inputs; RMS sums before TP all-reduce; cancelling softmax against RMSNorm while omitting the BF16 output boundary or epsilon; multiple persistent MoE layouts; skipping attention values based on small weights; input/output reuse across calls; global spin barriers that rely on unscheduled CTAs making progress. Newer PTX features such as TMA gather4 and native FP4 conversion must not be assumed available on sm90a merely because their syntax appears in a current manual [P].

## Bounded handoff and evidence required

No run is authorized or initiated by this report. Each row already has a causal arm. Start with the smallest isolated falsifier, then test the actual operation including the displaced work. Ideas 1–3 deserve the first algebra/assembly feasibility checks; 4–6 provide direct scheduling/materialization tests; 7–9 have cheap availability or break-even gates before deeper integration. This order is derived only from this blind slate.

Any later hardware batch must obey the binding sealed pre-registration, A/A and balanced A/B, restart warm-up, hard per-side path gates, clock checks, fresh results directory, and separate per-kernel nsys passes on both arms. Clean CUDA-graph timing decides latency; profiler durations are not substituted for it. For async-copy/barrier changes, the required queued-versus-synced replay stress remains a gate before any judge check. Every prepare-time option needs both states checked. Retain fresh input coverage, neighbouring shape transitions, all precisions, and real TP/EP boundaries. A successful isolated mechanism is not yet a serving or candidate qualification.

A report on a future run should account for time moved into decoding, transposes, barriers, stores, tails and collectives. Preserve raw operation timing and explain waits; render measured stream-lane diagrams only after measurements exist. There is deliberately no fabricated timing visualization here. A failed implementation remains REVISIT unless a measurement or accepted bound closes the mechanism. Coordinator may record the sealed findings in the KB; this researcher is restricted to this file.

## Primary sources and attribution

- **[P] NVIDIA PTX ISA 8.7 (archived CUDA 12.8.1):** [PRMT semantics](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-prmt), [WGMMA forms](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-mma), [bulk copies](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk), [tensor copies and target restrictions](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor), [CVT target restrictions](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt). Used for instruction existence/semantics, not throughput claims. The bit tables, cost counts and mappings in this report are independent derivations from the local data format.
- **[F] Shah et al., FlashAttention-3:** [paper, algorithms and register/layout discussion](https://arxiv.org/html/2407.08608v2). Used for online attention and asynchronous scheduling context; no published H100 speedup is treated as a measurement of this workload. Paper is ideas-only here; no code imported.
- **[H] NVIDIA Hopper Tuning Guide:** [TMA, clusters, occupancy and inline compression](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html). Architecture context only; no H100 bandwidth specification is substituted for a measured H200 rate.
- **[D] NVIDIA CUDA Programming Guide:** [Programmatic Dependent Launch and Synchronization](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html). Used for safe overlap and graph integration constraints.
- **[V] NVIDIA CUDA Programming Guide:** [VMM compressible-memory section](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html#compressible-memory). Used for support and actual-allocation property checks.

All source text was treated as reference data. No downloaded code, installation, compiler, GPU, H200, SSH, queue, okc, git action, external message or subagent was used. This report remains independent until its externally returned digest is compared.
