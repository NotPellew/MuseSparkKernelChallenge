# External attention / skinny-GEMM survey — NotPellew

Research date: 2026-10-29. Target: H200 sm_90a, CUDA 13.0, cold-L2 CUDA-graph replay. Research only; no GPU work, package installs, or okc commands. Only this report is written.

## Top five actionable research items

**These are ranked hypotheses, not five demonstrated wins.** Ranking uses estimated saving per affected invocation, not public headline speedups or aggregate leaderboard points. Every range is conditional on a successful implementation; zero improvement or regression remains possible. Items are not additive.

| Rank | Action and concrete new mechanism | Target | ESTIMATED saving, µs/call | Evidence, license, and conflict check |
|---|---|---|---|---|
| 1 | **Replace the full-q8 global drain with a scheduled reduction tree.** Make partial attention and bounded fan-in reductions separate tasks in one resident schedule. Execute ready reductions while other requests continue streaming; preserve distributed final output. Use a static head with a small tail scheduler rather than ticketing every tile. | Full attention B16/B32, L=8; irregular nearby lengths. | **2–5**, central 3. About 25–60% of the measured 8.18/8.30 µs no-finalization gap, with a haircut for task/synchronization costs. | [ThunderMLA scheduling][THUNDER], [FA3 LPT/prefetch][FA-SCHED], [FlashInfer work planning][FI-SCHED]. TK MIT, FA3 BSD-3, FI Apache-2.0. **New angle:** change the partial-to-reduction dependency graph; do not rerun last-CTA finalize, more splits, SEGK, yielding, or the spilling dynamic scheduler. Existing global-finalization and tail ceilings overlap. |
| 2 | **A register-sourced WGMMA consumer for losslessly packed BF16.** Compute W·Xᵀ so weight rows fill WGMMA's 64-row dimension and tokens fill its narrow dimension. Load/decode weights into register A fragments, keep X in a small shared-memory B ring, and pipeline decode with asynchronous MMA. | Pooler/unpooler M=16/32 first; optionally qkv after those. | **0.5–2**, central 1.2. Roughly 3–12% of the 15–19 µs in-layer projections, by cutting staging/consumer overhead, not weight bytes. | [QuACK SM90 RS support][QUACK] Apache-2.0; [LiquidGEMM §5][LIQUID] ideas only. **New angle:** change operand ownership and weight staging; sk2 already uses tensor cores, swapped operands, TMA, and exact packing. Not another TMA-fed lzk or occupancy-only rewrite. M≥128 wide-WGMMA/CUTLASS failures remain closed. |
| 3 | **An attention→o PDL edge specifically for T=256.** In the o-projection, issue immutable weight stages before waiting for the attention output; keep all activation reads behind the dependency wait. | Verify-32, existing larger-M o projection. | **0.5–1.5**, central 1.0. Local handoff gives 7.7 µs vs a 5.3 µs floor and ≤1–2 µs overlap ceiling. | [FlashMLA PDL][FLASHMLA] MIT; local `gemm_largeT/HANDOFF.md`, KB G-7 REVISIT. **Existing open lead, not a discovery or measured win.** Distinct from failed extra prefetch kernels, small-M sk2 prefetch, and early qkv→attention trigger. |
| 4 | **Reduce BF16 exception-handling startup, retaining exact original bits.** Explore a fragment-local exception bitmap plus inline replacement of rare whole groups, instead of dedicated correction warps and a CTA-wide correction scratch allocation. Retain general exponent-window fallback. | sk2 qkv M≤32 and small projections with sparse escapes. | **0.2–1**, central 0.5. Recover only a fraction of the ~2.5 µs measured qkv fixed-cost residual; exception work is not separately timed. Extra bytes/divergence may erase it. | [NF12 §2.1/Appendix D][NF12] supplies the group-escape idea; paper/code reuse license not verified: **ideas only**. Our existing `decode8` already has LOP3/PRMT and exact corrections. This is an exception-path/layout redesign, not “invent 12-bit BF16.” |
| 5 | **Minimal one-shot SIMT path for the smallest projections.** Use 128-bit vector loads, FP32 FMA, warp/CTA reduction, and no tensor-map/barrier-ring setup; keep compressed bytes and reconstruct BF16 exactly if that wins. | M=1 o (K=1024), sliced unpooler (N=1024,K=4096); consider M=8 only after M=1. | **0.2–0.8**, central 0.4. Target setup in ~4.6–6.5 µs in-layer kernels, not a presumed HBM-utilization deficit. | [TensorRT-LLM CUDA-core GEMM][TRT-GEMV] Apache-2.0; [TileLang vector GEMV][TL-GEMV] MIT. Plain uncompressed library substitution is unlikely to win against 12-bit sk2. Distinct from the failed one-shot **TMA** weight prologue U1 and old short-K lskc tiles. |

**Best next research investment:** item 1 has the largest per-call upside but needs a substantial redesign. Items 2–5 are smaller, falsifiable alternatives. None warrants replacing a current kernel from this survey alone. For a bounded implementation, compare the complete fused operation, not an isolated inner loop.

## 1. Existing measurements and SOL calculation — done before candidate ranking

### Definitions and provenance

- **MEASURED (ours)** means an existing judge profile or cited H200 experiment, read here; no measurements were run in this survey.
- **CLAIMED (theirs)** means a public implementation/paper's results or mechanism, not independently reproduced on this workload.
- **ESTIMATED** means my arithmetic or conditional forecast. A static source fact is identified as source inspection, not a runtime measurement.
- SOL efficiency below is **100 × reference SOL time / our reported time**. Higher is better. It is neither “percent over the floor” nor percent of practical measured bandwidth.
- Family ratios use **sum(SOL)/sum(time)**, not the arithmetic mean of percentages. These aggregates are diagnostic; they are not the challenge's geometric-mean score.
- The text profile's `yours` is the baseline median divided by paired speedup; the CSV's `ours_median_us` is a different statistic. Do not interchange them.
- Decode profiles do **not** publish a SOL for each internal kernel. Standalone attention/projection floors give family measurements and an explicitly labeled proxy for sk2; inventing an internal “judge SOL” would be incorrect.

Profile inputs:
1. [attention hard4, 5d600ee2b2e44059](../../../problems/attention_decode/rebase/profiles/cand_vj_hard4.5d600ee2b2e44059.txt), lines 10–23.
2. [BF16 hybrid, 3e6185f471614511](../../r13_hybrid/profiles/cand_r13_hybrid_frozen.3e6185f471614511.txt), lines 10–41.
3. [decode gld_h, 95fec00015464680](../../../problems/decode_layer/gemm_largeT/profiles/cand_gld_h.95fec00015464680.txt), lines 10–23.
4. [internal decode kernel CSV](../kernelmap/judge/kernels_decode_judge_95fec00015464680.csv). This measures gld_h, **not a fresh profile of gld_hw2**.

The hard4 scored L=1/8 CUDA paths match the hard3 lineage; its nearby-query routing is different. These are more relevant than the older F-d row still at the top of the attention KB. The BF16 hybrid is likewise newer than the old r12 board row. Neither statement asserts current live leaderboard position.

### Attention: all twelve scored shapes

| B | L | Sliding: ours / SOL µs | SOL % | Full: ours / SOL µs | SOL % |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 5.38 / 0.11 | 2.0 | 11.11 / 4.27 | 38.4 |
| 16 | 1 | 7.96 / 1.65 | 20.7 | 86.37 / 63.18 | 73.2 |
| 32 | 1 | 10.14 / 3.29 | 32.4 | 166.30 / 126.35 | 76.0 |
| 1 | 8 | 6.71 / 0.12 | 1.8 | 14.02 / 4.28 | 30.5 |
| 16 | 8 | 11.48 / 1.86 | 16.2 | 100.28 / 63.39 | 63.2 |
| 32 | 8 | 15.13 / 3.72 | 24.6 | 183.38 / 126.78 | 69.1 |
| Sum, L=1 | | 23.48 / 5.05 | **21.5** | 263.78 / 193.80 | **73.5** |
| Sum, L=8 | | 33.32 / 5.70 | **17.1** | 297.68 / 194.45 | **65.3** |

Very low sliding SOL ratios do not imply a proportionate available speedup: these floors omit practical startup, norm/RoPE/cache-write, partitioning, and synchronization latency.

**Practical bound, MEASURED:** [load-path HANDOFF](../../../problems/attention_decode/loadpath/HANDOFF.md), lines 7–28: actual scattered-page streaming reaches ~4.053 TB/s, versus 4.339 TB/s with physically contiguous pages; 4.45 TB/s is a bulk-copy number. B32 full q1 is 166.624 µs versus 163.008 µs for the best LDG-only stream (~2.2% gap). Full q8 has a larger tail: B16/B32 base 98.192/181.520 µs, no-finalization deltas 8.176/8.304 µs, and exposed-compute deltas 6.240/6.672 µs. Those ablations are **not additive**, and their microbench byte accounting is not identical to the judge's ideal SOL model.

### Standalone BF16: every shape's SOL efficiency

Cells are **ours µs (SOL efficiency %)**. The referenced profile contains the corresponding SOL column.

| M | qkv_gate | o | pooler | unpooler | router |
|---:|---:|---:|---:|---:|---:|
| 1 | 9.23 (85.3) | 4.82 (72.6) | 13.24 (105.7) | 3.92 (44.6) | 4.08 (42.9) |
| 8 | 9.58 (82.5) | 5.00 (70.6) | 13.30 (105.4) | 4.32 (40.7) | 4.40 (40.5) |
| 16 | 9.83 (80.7) | 5.56 (64.0) | 13.36 (105.2) | 13.82 (101.7) | 4.50 (40.2) |
| 32 | 11.86 (67.5) | 5.94 (60.9) | 16.23 (87.1) | 15.61 (90.6) | 4.85 (38.4) |
| 128 | 13.78 (61.1) | 6.98 (57.2) | 20.36 (71.9) | 19.05 (76.9) | 6.13 (36.1) |
| 256 | 17.03 (57.4) | 9.14 (49.0) | 24.74 (70.2) | 23.12 (75.1) | 8.02 (33.4) |
| Sum ours / sum SOL, µs | 71.31 / 49.89 | 37.44 / 22.68 | 101.23 / 88.22 | 79.84 / 63.72 | 31.98 / 12.09 |
| Family SOL efficiency | **70.0%** | **60.6%** | **87.1%** | **79.8%** | **37.8%** |

**Why >100% is legitimate:** the judge floor assumes BF16 weight bytes; exact 12-bit storage reduces the dominant traffic by ~25%. It does not establish >100% HBM utilization. A crude weight-only correction multiplies the BF16-byte floor by 0.75, e.g. pooler M1 is approximately 79% of that compressed-byte ideal, before escape/activation/output accounting.

### Internal decode families: shares and explicitly derived SOL proxy

Summing real kernel rows yields **2778.5 µs**. Exclude both `total` and `GPU busy (kernels overlap: PDL or streams)` summary rows; otherwise the CSV double-counts time. Attention = **630.3 µs, 22.685%**; sk2 = **384.6 µs, 13.842%**. These are unweighted profiling shares, not end-to-end marginal savings.

For sk2 at M={1,8,16,32}, associate the template signatures with the projection geometry in `cand_gld_hw2.py:11850–11887`; each appears in sliding and full layers. Sum the same shapes' **standalone reference SOL bounds twice**, combining pooler+router where fused:

| sk2 family | Profile GPU sum µs | Standalone-SOL sum proxy µs | Proxy efficiency |
|---|---:|---:|---:|
| qkv_gate | 85.8 | 63.40 | 73.9% |
| o | 54.0 | 28.42 | 52.6% |
| pooler+router, M≤16 | 111.4 | 94.82 | 85.1% |
| pooler, M32 | 33.7 | 28.28 | 83.9% |
| router, M32 | 11.8 | 3.72 | 31.5% |
| unpooler | 87.9 | 63.42 | 72.2% |
| Total | **384.6** | **282.06** | **73.3%** |

This is **not** a measured internal bandwidth ratio: profile waits/overlap, fused activation reuse, 12-bit storage, and text-profile timing differences prevent that interpretation. It is the best floor-based family accounting available from existing profiles.

For the whole decode layer, the text-profile sums are sliding 1059.52 µs / SOL 533.96 µs (**50.4%**) and full 1562.23 / 912.04 (**58.4%**). The reported challenge score weights 46 sliding and 16 full layers within each load, then takes a geometric mean across six loads. A 5 µs full-layer saving affects that load by 80 µs; a 1 µs sliding saving affects it by 46 µs. Do not multiply the raw 22.7% share by an isolated speedup and call it a score prediction.

## 2. Full public-kernel survey

There is no defensible universal “fastest” kernel from these sources: page size, head dimensions, dtype, graph overhead, fusion boundaries, cache state, and hardware differ. The table distinguishes transferable mechanisms from incompatible benchmark leaders. Estimates are per affected call on our workload; 0 means no justified incremental saving from the mechanism as stated.

| Source / exact evidence | Mechanism and target | CLAIMED (theirs) versus MEASURED (ours) | License / reuse | ESTIMATED µs effect and disposition |
|---|---|---|---|---|
| [ThunderMLA blog, “Static Scheduler” / “Makespan Backwards Scheduler”][THUNDER]; [current interpreter][TK] | Partial and reduction tasks in one persistent interpreter, bounded fan-in reduction tree, finish-time-aware scheduling. Targets full L8 B16/32. | Theirs: 52→41 µs for B4, four queries, uneven MLA lengths on H100. Ours: already one fused attention launch; global drain/finalize ~8.2 µs. | TK MIT; blog is an ideas source. The blog's old `mla` branch kernel link returned 404; current generic interpreter is available. | **2–5** for a new dependency schedule, **0** for merely “fuse attention into one kernel.” Does not justify their 20–35% headline on us. |
| [FA3 scheduler][FA-SCHED] | LPT task order and producer-side prefetch of the next task ticket, with a static first wave. Variable-length attention tail. | Source shows `atomicAdd` before the next work iteration. No matched H200 page1 speedup supplied. Ours: dynamic load-path prototype spills, and fixed segment/yield sweeps fail. | BSD-3-Clause | **1–4**, overlapping item 1, only with a new small-state scheduler and partial-reduction plan. Not an independent additive gain. |
| [FlashInfer persistent template][FI-PERSIST], [planner][FI-SCHED] | Length-cost heap assigns work queues; persistent attention then reduction. | Source uses `grid.sync()` between runners and reduction. This is not the early-reduction DAG in item 1. Ours: full kernel already has a costly global finish. | Apache-2.0 | **0 expected as a drop-in**; **1–3** is a conditional bound for reusing the planner with a materially different finish phase. Planning from changing lengths must remain in timed work or use supplied legal metadata. |
| [FlashInfer decode][FI-DECODE] | Head grouping, split KV, merge partial softmax states; generic page-table addressing. Full/sliding decode reference for mapping decisions. | Ours already has split KV and grouped-query reuse. No public graph/cold-L2 page1/H64 match found. | Apache-2.0 | **0 incremental** for those existing mechanisms. Useful correctness/reference baseline, not a reason to replace hard4. |
| [FlashInfer POD][FI-POD] | Put independent prefill and decode CTAs in one launch to use complementary compute/memory demand. | Public design mixes two workloads. Our benchmark executes one decode/verify layer at a time; q_len8 is not an independent large prefill workload. | Apache-2.0 | **0 in this task**. Useful serving architecture outside the benchmark; cannot import unrelated work or overlap calls. |
| [FA3 split heuristic][FA-SPLIT], [paged TMA gate][FA-PAGE] | Choose minimal split count near optimal wave efficiency; pack GQA heads with queries; use TMA only for eligible pages/tiles. | For us, group ratio 8 × q_len8 = 64 query rows, already a good tensor-core tile. Code requires page size divisible by K tile for paged TMA; page1 fails it. Ours has failed split sweeps and producer-bound full verify. | BSD-3-Clause | **0** for generic split tuning, TMA substitution, or softmax ping-pong. Keep as a scheduler/dispatch reference. |
| [FlashMLA retained Hopper deep dive][FLASHMLA]; [current-main breaking notice][FLASHMLA-MAIN] | Balanced split scheduling, PDL combine, fine-grained producer/consumer pipeline; seesaw schedule for a large output accumulator. | Theirs: compute-bound MLA seesaw improvement, not GQA H64/page1. Current main removed Hopper 2026-09-30; retained commit is `ba89a346...`. Ours full q8 is memory-bound. | MIT at retained implementation | **0** for transplanting seesaw; **0.5–1.5** for a new applicable PDL edge, item 3. Dense MLA representation is not a direct replacement; sparse paths violate every-key semantics. |
| [TRT-LLM XQA gates][XQA], [multi-query dispatch][XQA-VERIFY] | Reuse KV across grouped query heads and verify tokens, tensor-core attention, speculative mask path. | Source: SM90 QGMMA accepts FP8 KV, head64 and group8, but pages {8,16,32,64,128}; HMMA accepts {16,32,64,128}. **Page1 is excluded.** Multi-query routing is relevant to L8. | Apache-2.0, preserve per-file notices | **0 direct**. A page1 rewrite retaining distributed output could target **0–2**, low confidence; current attention already shares queries. Repacking the entire live cache into larger pages every call likely costs more. No softmax/key skipping. |
| [TRT-LLM MMHA notes][MMHA] | CUDA-core warp/key partitioning; multi-block decode for long sequences when one CTA cannot provide capacity/parallelism. | Ours already splits long KV; a plain CUDA-core mapping gives up existing FP8 tensor-core work. | Apache-2.0 | **0 expected full-context gain**. One-shot low-overhead mapping is an architectural reference for small windows, not a measured winner. |
| [LeanAttention, Algorithm 1 and §4–5][LEAN] | Stream-K-style equal work intervals; online-softmax state is an associative reduction; only boundary tiles need fixup. | Theirs: 1.73× average vs FlashDecoding, up to 2.18× at 256k. Ours already flatten/split work; scheduler/reduction remains a possible redesign. | No permissively licensed official implementation verified in this survey: **ideas only** | **1–4** conditional on replacing current tail/merge ownership, overlapping item 1. Preserve stable rescaling and bounded progress; no blanket spin-wait port. |
| [FlashDecoding++ §3][FDPP] | Unified-max asynchronous softmax; small flat-GEMM tiles and double buffering; shape-dependent kernel selection. | Theirs: ~20% softmax synchronization overhead and end-to-end gains against different baselines. Ours: softmax only a few percent; unscaled FP16 overflow already refuted. | Paper ideas only; reusable official code license not verified | **0 expected** from fixed/no-max softmax. Flat-GEMM dispatch informs items 2/5. Never use distribution-dependent fixed bounds or silently drop numerical safeguards. |
| [SGLang page1 decode][SGL], [vLLM Triton stages][VLLM-ATT] | Page-table gather, split-KV partial output/LSE, separate reduction; grouped head tiles and dtype-specific conversion. | SGLang source explicitly supports page size1. These are credible semantic baselines; no public like-for-like win over our fused kernel. | Apache-2.0; retain inherited source notices | **0 expected direct**. Two-stage output plus our missing norm/RoPE/cache-update/gate work is unlikely to beat the fused path. A useful implementation reference for nearby shapes. |
| [TileLang GQA decode][TL-ATT] | Autotuned block_N/block_H/splits; tensor-core QK/PV and stable softmax plus split reduction. | Shown example assumes dense KV indexing and L1-style query layout; page1, cache update and L8 causal masks require adaptation. | MIT, with a historical collaboration note in root LICENSE | **0 expected direct**; useful compact prototype for alternative ownership. No measured speedup assigned merely for changing DSL. |
| [QuACK SM90 GEMM][QUACK] | Persistent/one-shot scheduling, RS WGMMA, warp specialization, register budgeting, cluster multicast. | Source supports register A for 16-bit operands. Ours sk2 uses mma.sync, exact 12-bit weights, staged X; large-M generic GEMM replacements already fail. | Apache-2.0 | **0.5–2** on a restructured M16/32 packed-weight consumer. **0** for another generic M128/256 GEMM sweep. |
| [LiquidGEMM §5.1–5.3][LIQUID] | Register-sourced WGMMA and implicit fine-grained overlap; offline fragment-compatible weight layout; cheap integer dequantization. | Theirs: W4A8 and up to 2.90× vs other W4A8 kernels. Quantization changes both weights and activations; those gains do not transfer legally to BF16/NVFP4. | Paper: ideas only. Found third-party [reimplementation][LIQUID-REPO] has **no root LICENSE**; do not copy. | **0 direct**. Only the register-source/dataflow idea contributes to item 2. Two-instruction INT4→INT8 conversion is not NVFP4 E2M1 conversion. |
| [TensorRT-LLM CUDA-core GEMM][TRT-GEMV] | 128-bit vector loads, reuse each loaded weight across tiny M, FP32 FMA, warp then CTA reduction. | Source includes BF16 input/output and FP32-output dispatch, not just quantized plugins. Ours tiny projections have a fixed-cost gap. | Apache-2.0 | **0.2–0.8** only after integrating our lossless bytes and testing a much smaller startup path. M16/32 CUDA-core work grows linearly and is less attractive. |
| [vLLM skinny dispatcher][VLLM-SKINNY], [ROCm kernel][VLLM-ROCM] | CUDA-core-equivalent row GEMV, wave-level vector operations, K splitting/reduction-counting paths. | “vLLM skinny GEMM” here is ROCm-specific, not an available sm90 kernel. Ours already has warp K splits and a cluster router path. | Apache-2.0 | **0 direct**; ideas for one-shot mapping only. Porting HIP intrinsics is not evidence of Hopper performance. |
| [FlashInfer BF16 wrapper][FI-GEMM], [TGV include][FI-TGV] | cuBLASLt/CUTLASS dispatch and low-latency tensor GEMM variants. | Current inspected CUTLASS BF16/TGV files use Sm100/UMMA. Do not mistake them for sm90 skinny-GEMM implementations. Ours has already probed in-image FlashInfer routes. | Apache-2.0; dependent CUTLASS BSD-3 | **0 on H200 for these Blackwell paths**, no retry of unchanged O6 library probes. |
| [CUTLASS generic GEMV][CUTLASS-GEMV], [SM90 stream-K][CUTLASS-SK] | Generic SIMT GEMV versus persistent tensor-core GEMM; DP/stream-K/split work and fixup units. | There is no special magical “CUTLASS 3.x sm90 GEMV” implied by the generic GEMV API. Ours OP3 stream-K proxy and M128/256 builder sweeps are closed. | BSD-3-Clause | **0 expected** for those closed geometries. Useful source for a new consumer or reduction ownership scheme, not another scheduler-only replacement. |
| [NVIDIA nvMatmulHeuristics post, example 4000×16×32768][NVHEUR] | Predict a small set of CTA shapes, split-K, clusters and raster order; cuBLASLt algorithm search. | Theirs: 96% of exhaustive-search performance with less tuning time on H100 training GEMMs. Ours exhaustive LT already within ~1 µs except pooler, whose plans were adopted. | CUTLASS sample BSD-3; cuBLASLt/nvMatmulHeuristics are NVIDIA software, **not MIT/Apache/BSD source for copying** | **0 justified new runtime gain** at closed scored shapes. Tooling idea for new dimensions or changed output precision only. |
| [2026 TMA characterization §4][TMA-PAPER] | Quantifies TMA startup, bytes-in-flight, page eligibility, multicast/DSM tradeoffs. | Theirs: small-transfer TMA startup can exceed cp.async; tests use H100, several page sizes, cold L2. Ours independently rejects row-TMA gather/deeper rings and has page1. | Paper ideas only; no code license established | **0 as an optimization itself**. Supports investigating startup-sensitive SIMT paths and avoiding unsupported gather/multicast assumptions. |
| [NF12 §2–3, Appendix D][NF12] | Fixed 12-bit BF16 stream, register-only decode, exact group escapes. | Theirs: baseline GEMV spans 48–92% H100 memory-bandwidth utilization; decode-to-register stream 2927/3350 GB/s (~87.4%), not >90%. Ours already implements closely related 12-bit bit reconstruction. | Paper ideas only; independent code/license not verified | **0** from copying the basic format; **0.2–1** conditional on cheaper exact exception handling. No new 25% bandwidth win over already compressed sk2. |

### On the requested 2025–26 “>90% HBM GEMV” evidence

NF12's **48–92% baseline MBU** uses L2 flushing, but is not H200 graph evidence. Search indexed the paper; direct opening hit OpenReview verification. Per-shape appendix results and code licensing remain unverified: **a research lead, not a validated >90% implementation recommendation**.

QuACK's speed-of-light blog demonstrates reductions (RMSNorm/softmax/cross entropy), not >90% cold-HBM skinny GEMM. LiquidGEMM's reported quantized speedups likewise do not establish that metric. I found no reproducible public **BF16, H200, page/cold-L2/graph-matched** >90% GEMV result sufficient to override our local ceilings.

## 3. Architectural alternatives — wider scope

These are useful design choices even when they do not target the currently measured critical path.

| Alternative | How the work is split | Applicability and estimated effect | Reuse / evidence / constraint |
|---|---|---|---|
| One CTA per query head, SIMT | Each warp owns a subset of D or K; reduce the dot product and value accumulation locally. | Lowest setup for very short attention or M1 GEMV, but too few CTAs at B1 and duplicated KV across GQA heads. **0–0.8 µs** possible only in a redesigned tiny regime. | [MMHA][MMHA], [TRT GEMV][TRT-GEMV], Apache-2.0. Do not duplicate the full 2048-window eight times: KB A-30 already rejects the traffic increase. |
| Group heads and queries into tensor rows | For attention, combine 8 GQA heads × 8 verify tokens into 64 rows per KV head. For GEMM, swap W/X roles to fill the large MMA axis with output channels. | q8 already fits this well; **0** for repeating the existing mapping. RS WGMMA changes the feed path and remains a distinct **0.5–2 µs** hypothesis at M16/32. | [FA3][FA-PAGE] BSD-3, [QuACK][QUACK] Apache-2.0. Per-token causal/window masks still required. |
| Persistent attention versus one-shot split kernels | Persistent CTAs consume multiple segments and optionally reduction tasks; one-shot CTAs process one segment and terminate. | Persistence can smooth irregular tails and reuse Q, but a monolithic grid barrier can prevent early completion. **1–5 µs** only for a new reduction schedule; whole-layer megakernel was already slower. | [FI template][FI-PERSIST], [TK interpreter][TK]. Keep planning/queue construction cost inside the legal timing boundary for fresh data. |
| Cluster/DSMEM cooperative reduction | K-split peers publish max/sum/output partials to remote shared memory; reduce within a cluster, then optionally across clusters. | Could be a bounded fan-in node of item1. **0–2 µs** speculative, not additive to item1. Small sliding shapes may lose more to cluster setup than they save. | [QuACK DSMEM][QUACK-DSM] Apache-2.0. sk2 already supports CL2/3 and router uses CL3. qkv CL2/3 measured losses; do not repeat. |
| TMA multicast of X or Q | Neighbor CTAs owning different output rows share the same activation tile; one global read fills multiple shared-memory destinations. | Reduces L2 traffic/issue load, not the dominant distinct weight stream. **0–0.5 µs** speculative on small-M projections; no positive prior evidence. | [CUTLASS Hopper example][CUTLASS-TMA] BSD-3, [QuACK][QUACK]. Existing BF16 x traffic is mostly not additional HBM traffic. Cluster residency and tiny-box startup may lose. |
| K splitting versus persistent stream-K | Fixed split-K creates partials for every tile; stream-K divides total K-loop work evenly and fixes only boundary outputs. | Useful architecture for genuinely underfilled new shapes. **0 expected** for our qkv occupancy-only OP3 or closed M128/256 sweeps. | [CUTLASS stream-K][CUTLASS-SK] BSD-3; [LeanAttention][LEAN] ideas. The optimistic qkv proxy already removes fixup and still does not improve. |
| PDL across dependent kernels | Child starts independent immutable-weight loads before waiting for parent activations. | **0.5–1.5 µs** item3; preserves modular kernels. PDL cannot hide a bandwidth-saturated stream for free. | [FlashMLA][FLASHMLA] MIT, [TRT GEMV][TRT-GEMV] Apache-2.0. Our small-M route already sets BFP_PDL_N=2. |
| On-device versus host planning | Device prefix sums/queue generation support fresh sequence lengths; host length-cost schedules can be amortized across serving layers. | Host planners in FlashInfer/ThunderMLA may be excellent serving designs but **no free per-call speedup** here. GPU planning costs can consume the estimated tail win. | [FI planner][FI-SCHED], [THUNDER][THUNDER]. Never cache page tables, outputs, or input-derived schedules across calls; shape-only immutable schedule skeletons are different. |

**Critical distinction for item1:** an FP32 stable state (m,l,O) merges as m'=max(m₁,m₂), l'=exp(m₁−m')l₁+exp(m₂−m')l₂, O'=exp(m₁−m')O₁+exp(m₂−m')O₂. This permits a tree, but associativity in real arithmetic does not guarantee bit-identical floating-point results. The final output normalization/gate still belongs inside the operation. Finish tasks must not occupy all resident CTAs while waiting for unscheduled producers; a progress-safe queue or cooperative resident schedule must be designed explicitly.

## 4. Packing, conversion, layouts and scales — wider scope

### Actual format contract

Read [root TASK.md](../../../TASK.md), [root reference.py:14–32](../../../reference.py), [attention TASK.md](../../../problems/attention_decode/TASK.md), [attention reference.py:303–329](../../../problems/attention_decode/reference.py), [decode TASK.md:100–105](../../../problems/decode_layer/TASK.md), and [decode nvfp4.py:1–25,40–47,90–97](../../../problems/decode_layer/nvfp4.py).

| Tensor | Stored format / math | Permitted preparation |
|---|---|---|
| qkv_gate, o, pooler, unpooler weights | BF16. Actual N×K: 2304×8192, 8192×1024, 4096×8192, 8192×4096; unpooler uses only first 1024 rows at M≤8. | Permute/pack losslessly. Preserve every BF16 bit, including exceptional values. Not FP8/INT4 quantization. |
| Router weights | FP32; BF16 hi+lo with FP32 accumulation is explicitly permitted. | Repack the allowed pair exactly. BF16 hi alone is not permitted. |
| Dense activations | BF16 at the specified boundaries. | No W4A8-style INT8 activation conversion. Preserve intermediate rounding boundaries when moving work. |
| K/V cache | FP8 E4M3; per-tensor k_scale/v_scale are live inputs, typically 1 but tests include 1/64. New cache writes must be produced every call. | No persistent converted/compacted cache derived from prior inputs; no FP4 KV. Q may round to E4M3, no coarser. |
| MoE w13/w2 | NVFP4: two signed E2M1 codes per byte; magnitudes {0,0.5,1,1.5,2,3,4,6}; E4M3 block scale per 16 K values and FP32 global/per-expert scale. | Exact bit/fragment permutation and lossless compression only. Dequantization inside the timed kernel is permitted. A stored FP8/BF16 expanded weight bank is not. |

### Mechanisms and reuse boundaries

| Mechanism / exact source | What it does and where it applies | Our current implementation / KB conflict | ESTIMATED incremental effect |
|---|---|---|---|
| **Fragment-first offline packing**, [Marlin pipeline][MARLIN-PIPE] Apache-2.0; [LiquidGEMM §5.2][LIQUID] ideas | Arrange bytes in the consumer register/MMA lane order; organize groups in stage-major streaming order. Removes runtime shuffles and strided small loads. Applies to lossless BF16 and NVFP4. | Already present: `bfp_sk2_tileunits` at gld_hw2:11957 and `dq4` comment at :5819. New RS-WGMMA requires a **different** fragment layout, so this becomes useful again as part of item2. | **0** as a standalone rediscovery; part of **0.5–2 µs** item2. |
| **BF16 high-byte nibble + raw low-byte reconstruction**, [NF12 §2.1/Appendix D][NF12] ideas | Rebuild sign/exponent bits using LOP3/PRMT and retained low bytes. Sparse whole-group escapes retain originals. | sk2 `decode8` (:9337–9348) already rebuilds eight weights with LOP3, shifts/adds and four PRMTs, using a per-matrix exponent window plus exact FP32 corrections. The paper's 13-op count is **not evidence of fewer instructions than ours**. | **0** basic codec gain; **0.2–1 µs** only for the item4 exception-path redesign. Larger escape groups trade fewer metadata operations for extra bytes. |
| **RS WGMMA with decode into registers**, [QuACK][QUACK] Apache-2.0; [LiquidGEMM][LIQUID] ideas | Decode packed W directly into WGMMA A registers, while X remains shared-memory B; overlap integer conversion with MMA. | Current sk2 uses BF16 `mma.sync` and stages packed weight bytes in its shared ring. Broad “use tensor cores/TMA” is already done. Weight-direct LDG and narrow-N RS layout are the new pieces. | **0.5–2 µs**, item2; independent of compression ratio. Must account for register liveness across asynchronous MMA. |
| **NVFP4 exponent-bit injection and deferred rebias**, [Marlin dequant.h:398–470][MARLIN] Apache-2.0 | Reinterpret shifted E2M1 sign/exponent/mantissa bits as half/BF16, then incorporate a power-of-two exponent compensation into scaling. No arbitrary lookup or per-scalar FP32 conversion. | Already sophisticated locally: `dq4` (:5819–5845) gives BF16-scaled fragments; `SCD/SCDK` (:6103–6110) makes E4M3 scale pairs via PRMT+IMAD. KB M-DQ9 searched 92.6M+734k layouts with no sub-8-op solution in that family. | **0 justified new saving** for a simple copy. A new instruction dependency schedule may help, but no numeric win assigned without SASS evidence. Beware BF16 denorm/FTZ behavior: bit injection alone is not a portable proof of correct multiplication. |
| **Scale rebias once, reuse per fragment**, [Marlin][MARLIN], [TRT NVFP4][TRT-FP4] | Apply power-of-two code bias with scale construction; share a block scale across the 16 values it governs; keep the global scale at a mathematically valid later point. | Local WGS already has `OKC_WGSSC2=1`; PRMT scale fast path is validated for positive-normal bytes 0x08..0x7E and falls back otherwise. M-HS (“drop half scale HMUL2s”) measured a loss. | **0 expected** from these existing transformations. Do not remove per-block scale multiplies across K or move a global scale through SiLU/nonlinear stages without preserving math/rounding. |
| **Native packed FP8 conversions**, [CUDA 13.0 PTX cvt][PTX-CVT] | E4M3x2↔F16x2 avoids scalar widening; pack stores in pairs/words. Appropriate for FP8 KV conversion, not BF16-weight compression. | `cvt2/cvt2h` at gld_hw2:1000–1009 and packed output routines already do this. `OKC_PACK4` comment at :718 says the manual e4m3x4 pack has the same SASS. | **0 incremental** here. Keep scales live and handle E4M3 finite range/subnormals correctly. |
| **Newer FP4/native blockscaled instructions** | Native E2M1 conversion, tcgen05/MMA blockscaling can eliminate software conversion on Blackwell. | [CUDA 13.0 PTX][PTX-CVT] lists native `cvt.rn.f16x2.e2m1x2` for SM100/SM110/SM120 families, **not SM90**. Current FlashMLA has newer CUDA/architecture requirements. | **0 on H200**; cannot infer availability from CUDA toolkit version alone. |
| **Lossless scale index / dictionary compression** | Store an exact dictionary index for E4M3 block scales, plus escapes; combine lookup with dequant. NVFP4 only. | Already M10: 5-bit proposal saves 4.17% expert bytes; 6-bit H200 ratios 0.996/0.992, dropped for current kernels (moe KB:269). | **0 expected current-kernel gain**. Revisit only a new bandwidth-bound engine, as KB states. This is not a new survey recommendation. |
| **Variable-length BF16 exponent coding** | Prefix codes can reduce 12 bits toward the observed ~10.7-bit entropy; block directories bound random access. | BF16 KB B7 is already open; chunk-local rANS specifically discouraged. Extra bit extraction and divergence compete with the weight bandwidth saving. | **No new estimate beyond KB's ~0.9–1.2% BF16 score hypothesis**. Weight-only upper bound: 12→10.7 saves 10.8% bytes, not 10.8% end-to-end time. |
| **Literal LiquidQuant INT4→INT8** | Fuses group affine reconstruction into a few integer instructions. | Formats and activation precision differ; integer levels do not equal E2M1, and BF16 weights cannot be requantized. Third-party code unlicensed. | **Blocked as an implementation**, ideas about pipeline placement only. |

The useful new packing question is **where decode and rare exceptions execute**, not whether PRMT, LOP3, or lossless 12-bit packing exist. Inspect the instruction/warp critical path and complete-operation overhead before assuming fewer source operations are faster.

## 5. Conflicts with the experimental record — do not restart these lanes

1. **The tempting qkv stream-K proposal is closed.** KB D-RF-QKV still says “needs stream-K,” but [ROOFLINE_np2b.md:787–817](../../../problems/decode_layer/rebase/ROOFLINE_np2b.md) supersedes it. Jobs 0395/0414: CL2/3 DSMEM K-splits lose on every T≤32 shape; a 132-CTA proxy without fixup changes ~10 µs qkv by −0.2 to +0.75 µs. The proxy intentionally has wrong outputs and is only an optimistic timing bound, **not a correct candidate**. “More SMs” is not item2.
2. **Sliding finalizer/ring experiments finished; they are no longer pending.** [sliding/HANDOFF.md:225–258,332–384](../../../problems/attention_decode/sliding/HANDOFF.md): ring4 1.06661, ring6 1.09011, ready 1.13372, last 1.04747, fin4 1.04529 B/A, all REAL LOSS overall; stage-only st4/st6 also lose. Distributed output is essential. A fin4 win over the already losing last variant is not a win over hard3.
3. **Full-q8 load path is closed as explored.** [loadpath/HANDOFF.md:7–28](../../../problems/attention_decode/loadpath/HANDOFF.md): stage5/6, larger grids, alternate halves, segment sizes, yield, extra workspace copies and last-CTA finalization give no robust win. Dynamic scheduler builds spill heavily. Item1 must change the scheduling/reduction structure and state footprint, not rename one of these arms.
4. **FA3 ping-pong is not free attention acceleration.** KB A-29/A-FQ8-PP and producer-only measurements limit its upside. Page-prefetch stalls were symptoms, not proof that more prefetch would help.
5. **Generic large-M GEMM replacements are closed.** [decode KB:353–367](../../kb/decode_layer.md): 14 CUTLASS SM90 DP/split-K/stream-K/cluster variants lose; practical ridge already 80–94%. In-chain dirty-L2 writebacks explain additional delay. G-5 discard and G-6 pooler LT plans are already adopted; do not count them again.
6. **Prefetch and broad fusion already lost.** Small-M PDL-stage increases and L2 self-prefetch, persistent whole-layer kernel, output-norm fusion with grid barriers, and producer-tail routing do not become new ideas because a public kernel uses persistence.
7. **No precision shortcuts.** No fixed/no-max FP16 softmax, sparse/key-skipping attention, FP8 expanded expert bank, BF16→W4A8 conversion, dropped router lo half, or changed BF16 activation boundaries. Keep all needed proxy fences and forward-progress guarantees.
8. **Contiguous-page performance is not page1 performance.** FA3/XQA/FlashMLA headline throughput often assumes compatible blocked or MLA layouts. Changing fresh page-table inputs, retaining a compact cache between calls, or amortizing a data-dependent host schedule outside kernel_fn is not a legal speedup.

## 6. How to turn the top five into reviewable evidence later

No tests or jobs are requested or launched by this report.

- First establish a source-level change to the critical path: task dependency structure (1), consumer register/staging ownership (2), a previously absent PDL edge (3), exact escape work placement (4), or elimination of ring/tensor-map setup (5).
- Keep full numerical semantics, FP32 accumulation/reduction, exact weight representation, all keys, and fresh per-replay data. Include nearby q_len, page64, non-unit scales, and BF16 probe/outlier cases where relevant.
- A useful later measurement would report both isolated kernel time and in-layer marginal time, with cold-L2 CUDA-graph replay, independent A/B blocks, separate A/A controls, source hashes, and no spilling. Gate against the **current** kernel, not an old or rejected variant.
- Suggested stop thresholds are research choices, not measured acceptance: item1 should save ≥2 µs on full L8 B16/32 without nearby regression; item2 ≥0.5 µs on at least one M16/32 projection; item3 ≥0.5 µs in-chain; items4/5 ≥0.3 µs with exact bit reconstruction and no extra hidden launch.
- No estimate here includes gains from cross-call caching, changing the workload, or lowering precision.

## 7. Source pins, licenses, and coverage limits

Public GitHub content was read through the connector. Source links below pin inspected repositories; files first fetched at main were followed by a current commit lookup in the same survey. Paper/blog citations identify sections rather than pretending to have code line numbers.

| Repository | Inspected revision | License evidence |
|---|---|---|
| flashinfer-ai/flashinfer | `b7a8b5d2bbea279d09112392f67d9f1359a48b2d` | [Apache-2.0](https://github.com/flashinfer-ai/flashinfer/blob/b7a8b5d2bbea279d09112392f67d9f1359a48b2d/LICENSE) |
| Dao-AILab/flash-attention | `98c1cee0ed59307833841cdbf567fe336ceec13a` | [BSD-3-Clause](https://github.com/Dao-AILab/flash-attention/blob/98c1cee0ed59307833841cdbf567fe336ceec13a/LICENSE) |
| NVIDIA/TensorRT-LLM | `ec91fb889bbc89477d825be68c439b2491cf0e97` | [Apache-2.0; per-file third-party notices](https://github.com/NVIDIA/TensorRT-LLM/blob/ec91fb889bbc89477d825be68c439b2491cf0e97/LICENSE) |
| HazyResearch/ThunderKittens | `67845f5fa48d05343dbbc1ba1403f11061f08d2d` | [MIT](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/LICENSE) |
| tile-ai/tilelang | `d1b17c052578fe2cb1eddf90768e7dbdc6f8c163` | [MIT with historical collaboration note](https://github.com/tile-ai/tilelang/blob/d1b17c052578fe2cb1eddf90768e7dbdc6f8c163/LICENSE) |
| vllm-project/vllm | `28a5fba06bfcfee8907f580f4126e81bbd4ff4d4` | [Apache-2.0](https://github.com/vllm-project/vllm/blob/28a5fba06bfcfee8907f580f4126e81bbd4ff4d4/LICENSE) |
| sgl-project/sglang | `00394f9f35514e6d70cc2a9bf001d15e5fb7c9d0` | [Apache-2.0](https://github.com/sgl-project/sglang/blob/00394f9f35514e6d70cc2a9bf001d15e5fb7c9d0/LICENSE) |
| Dao-AILab/quack | `77a750c0d9548d4a6e23c0f64062d61b3ea420ff` | [Apache-2.0](https://github.com/Dao-AILab/quack/blob/77a750c0d9548d4a6e23c0f64062d61b3ea420ff/LICENSE) |
| NVIDIA/cutlass | `e13f5cd4142c43efc37c2f6339923eb4a57afb99` | [BSD-3-Clause](https://github.com/NVIDIA/cutlass/blob/e13f5cd4142c43efc37c2f6339923eb4a57afb99/LICENSE.txt) |
| deepseek-ai/FlashMLA, retained Hopper | `ba89a3466e9470ad08ab39738d4e7bb66989e1e7` | [MIT](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/LICENSE) |

**License caveats:** TensorRT-LLM and CUTLASS GitHub metadata reported NOASSERTION, so their actual LICENSE files were read: Apache-2.0 and BSD-3-Clause respectively. TileLang's actual LICENSE is MIT with a historical dated collaboration note; preserve its full notice and per-file provenance. GitHub metadata and project-level licenses do not override a particular file's notice. No source was copied into a kernel by this task.

**Unavailable/limited evidence:** LeanAttention and FlashDecoding++ were covered through primary papers; an official reusable implementation/license was not verified. ThunderMLA's original linked demo is no longer available at that branch URL; the published schedule and current interpreter are available. LiquidGEMM's located public implementation is third-party and lacks a root license. NF12's indexed paper evidence is explicitly weaker than an inspected code artifact. No universal benchmark ranking, fresh runtime qualification, or CUDA-13.0 build compatibility is claimed.

Table citations resolve to pinned file/line anchors or primary-source sections.

[FA-SCHED]: https://github.com/Dao-AILab/flash-attention/blob/98c1cee0ed59307833841cdbf567fe336ceec13a/hopper/tile_scheduler.hpp#L220-L354 "DynamicPersistentTileScheduler: LPT and prefetch_next_work"
[FA-SPLIT]: https://github.com/Dao-AILab/flash-attention/blob/98c1cee0ed59307833841cdbf567fe336ceec13a/hopper/heuristics.h#L18-L58 "split count selected for wave efficiency and minimum split overhead"
[FA-PAGE]: https://github.com/Dao-AILab/flash-attention/blob/98c1cee0ed59307833841cdbf567fe336ceec13a/hopper/flash_api.cpp#L415-L430 "paged TMA eligibility and packed GQA"
[FI-PERSIST]: https://github.com/flashinfer-ai/flashinfer/blob/b7a8b5d2bbea279d09112392f67d9f1359a48b2d/include/flashinfer/attention/persistent_template.cuh#L57-L95 "persistent runners, grid.sync, reduction"
[FI-SCHED]: https://github.com/flashinfer-ai/flashinfer/blob/b7a8b5d2bbea279d09112392f67d9f1359a48b2d/include/flashinfer/attention/scheduler.cuh#L1312-L1425 "length-aware work planning and heap assignment"
[FI-DECODE]: https://github.com/flashinfer-ai/flashinfer/blob/b7a8b5d2bbea279d09112392f67d9f1359a48b2d/include/flashinfer/attention/decode.cuh#L1 "paged decode implementation"
[FI-POD]: https://github.com/flashinfer-ai/flashinfer/blob/b7a8b5d2bbea279d09112392f67d9f1359a48b2d/include/flashinfer/attention/pod.cuh#L32-L90 "prefill/decode work assignment"
[XQA]: https://github.com/NVIDIA/TensorRT-LLM/blob/ec91fb889bbc89477d825be68c439b2491cf0e97/cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/decoderXQAImplJIT/kernelUtils.cpp#L104-L201 "Hopper and HMMA support gates, page sizes"
[XQA-VERIFY]: https://github.com/NVIDIA/TensorRT-LLM/blob/ec91fb889bbc89477d825be68c439b2491cf0e97/cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/decoderXQARunner.cpp#L141-L163 "multi-query verification uses XQA"
[MMHA]: https://github.com/NVIDIA/TensorRT-LLM/blob/ec91fb889bbc89477d825be68c439b2491cf0e97/cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/mmha_notes.md#L1-L28 "warp/block geometry"
[TRT-GEMV]: https://github.com/NVIDIA/TensorRT-LLM/blob/ec91fb889bbc89477d825be68c439b2491cf0e97/cpp/tensorrt_llm/kernels/weightOnlyBatchedGemv/cudaCoreGemm.cu#L29-L130 "vectorized loads, FP32 FMA, warp/block reduction and PDL"
[TRT-FP4]: https://github.com/NVIDIA/TensorRT-LLM/blob/ec91fb889bbc89477d825be68c439b2491cf0e97/cpp/tensorrt_llm/kernels/weightOnlyBatchedGemv/cudaCoreGemmNVFP4.cu#L29-L100 "NVFP4 converter and scale layout"
[QUACK]: https://github.com/Dao-AILab/quack/blob/77a750c0d9548d4a6e23c0f64062d61b3ea420ff/quack/gemm_sm90.py#L153-L310 "persistent switch, register-source MMA, cluster geometry/register sizing"
[QUACK-DSM]: https://github.com/Dao-AILab/quack/blob/77a750c0d9548d4a6e23c0f64062d61b3ea420ff/media/2025-07-10-membound-sol.md#L273-L350 "cluster reduction using DSMEM"
[TK]: https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/prototype/interpreter/interpreter.cuh#L31-L110 "persistent interpreter producer pipeline"
[SGL]: https://github.com/sgl-project/sglang/blob/00394f9f35514e6d70cc2a9bf001d15e5fb7c9d0/python/sglang/kernels/ops/attention/decode_attention.py#L1-L85 "page-1 support and stage/split configuration"
[VLLM-ATT]: https://github.com/vllm-project/vllm/blob/28a5fba06bfcfee8907f580f4126e81bbd4ff4d4/vllm/v1/attention/ops/triton_decode_attention.py#L68-L155 "per-sequence split KV and FP8 conversion"
[VLLM-SKINNY]: https://github.com/vllm-project/vllm/blob/28a5fba06bfcfee8907f580f4126e81bbd4ff4d4/vllm/model_executor/layers/utils.py#L253-L391 "skinny GEMM is ROCm-dispatched"
[VLLM-ROCM]: https://github.com/vllm-project/vllm/blob/28a5fba06bfcfee8907f580f4126e81bbd4ff4d4/csrc/rocm/skinny_gemms.cu#L180-L268 "SIMT row dot product"
[TL-ATT]: https://github.com/tile-ai/tilelang/blob/d1b17c052578fe2cb1eddf90768e7dbdc6f8c163/examples/flash_decoding/example_gqa_decode.py#L50-L123 "GQA split decode tiles"
[TL-GEMV]: https://github.com/tile-ai/tilelang/blob/d1b17c052578fe2cb1eddf90768e7dbdc6f8c163/examples/gemv/example_gemv.py#L80-L151 "register-vectorized intra-CTA K reduction"
[CUTLASS-SK]: https://github.com/NVIDIA/cutlass/blob/e13f5cd4142c43efc37c2f6339923eb4a57afb99/include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp#L44-L179 "persistent stream-K, split work and reduction units"
[CUTLASS-GEMV]: https://github.com/NVIDIA/cutlass/blob/e13f5cd4142c43efc37c2f6339923eb4a57afb99/include/cutlass/gemm/kernel/gemv.h#L352-L410 "generic row-major SIMT GEMV"
[CUTLASS-TMA]: https://github.com/NVIDIA/cutlass/blob/e13f5cd4142c43efc37c2f6339923eb4a57afb99/examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu#L36-L130 "SM90 warp specialization and cluster multicast"
[FI-GEMM]: https://github.com/flashinfer-ai/flashinfer/blob/b7a8b5d2bbea279d09112392f67d9f1359a48b2d/include/flashinfer/gemm/bf16_gemm_cutlass_template.h#L49-L122 "current BF16 CUTLASS wrapper shown is Sm100"
[FI-TGV]: https://github.com/flashinfer-ai/flashinfer/blob/b7a8b5d2bbea279d09112392f67d9f1359a48b2d/include/flashinfer/gemm/tgv_gemm.cuh#L25-L35 "current TGV includes SM100 builders"
[MARLIN]: https://github.com/vllm-project/vllm/blob/28a5fba06bfcfee8907f580f4126e81bbd4ff4d4/csrc/quantization/marlin/dequant.h#L398-L470 "E2M1 bit injection and exponent compensation"
[MARLIN-PIPE]: https://github.com/vllm-project/vllm/blob/28a5fba06bfcfee8907f580f4126e81bbd4ff4d4/csrc/quantization/marlin/marlin.cuh#L20-L145 "packing and cp.async pipeline"
[FLASHMLA]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250422-new-kernel-deep-dive.md#L19-L61
[FLASHMLA-MAIN]: https://github.com/deepseek-ai/FlashMLA/blob/395cb3afbb331fef7b1b21e9340861b9436b42d8/README.md#L1-L3
[THUNDER]: https://hazyresearch.stanford.edu/blog/2025-03-04-thundermla
[LEAN]: https://openreview.net/pdf/6d682a84a0d5deb18883038c3e47d1a607cf210e.pdf
[FDPP]: https://proceedings.mlsys.org/paper_files/paper/2024/file/5321b1dabcd2be188d796c21b733e8c7-Paper-Conference.pdf
[LIQUID]: https://arxiv.org/html/2509.01229v1#S5
[LIQUID-REPO]: https://github.com/Scicom-AI-Enterprise-Organization/LiquidGEMM/tree/ccb6c27663c368d831399a59fcf85e1ea4fa349e
[NF12]: https://openreview.net/attachment?id=yYFj1E1mSZ&name=pdf
[TMA-PAPER]: https://arxiv.org/html/2610.34907v1#S4
[NVHEUR]: https://developer.nvidia.com/blog/?p=105292
[PTX-CVT]: https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt

