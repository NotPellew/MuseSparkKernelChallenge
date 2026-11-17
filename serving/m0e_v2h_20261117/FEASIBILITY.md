# v2h / L3: architectural GO; candidate NO-GO after local stage 1

2026-11-17 UTC. Base: v2g-r1, MD5 `b74ab50871dffaa5ac1d7f9aef3d05f4` (rehashed locally).
GO means architectural/build feasibility and enough potential to build a candidate; it is not an eight-rank correctness or speed verdict.

## Source and toolchain evidence

Fresh source fetched into dev-job `20261117T000841-m0e-v2h-feasibility-5ccbcba5ad90`, from
`https://codeload.github.com/sgl-project/sglang/tar.gz/297e54fd`.
Archive SHA256 `585180253713ecc350880d30b8335bbfd8e203256121bfe571c9270f5a501591`.
Full base commit: `297e54fd105e974cdf401e5b4d20253a22c16f90`.
Source paths below are relative to that source tree. Retained `evidence/source/` contains the relevant files and line numbers.

**MEASURED (compile only):** the unchanged upstream all-gather JIT builds and loads its host module in the exact
judge image `lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f`,
using nvcc 13.0.88, targeting `compute_90a,sm_90a`, with PDL enabled. All four specializations
N=4096/8192, TP=4/8 pass. Evidence: `evidence/compile_sm90a.log` and retained dev-job artifacts/cache build.ninja files.
No GPU was exposed to this compiler container. Each build includes the real TVM FFI host wrapper and device kernel.

## Which kernel actually runs

The relevant path is **not** Kimi's `communication/gemm_ag.py` fused fixed-shape GEMV.
`srt/layers/communication/muse_spark_gemm_ag.py:48-71` already implements an ordinary column-parallel GEMM
followed by custom all-gather. `gemm_local` slices output channels (contiguous rows of W), not the K reduction;
`bf16_gemm_dispatch` produces BF16 local output before the gather.

`kernels/jit/csrc/muse_spark/all_gather.cuh:46-167` uses:

- NVLS multicast virtual memory: `multimem.st.weak.global.v4.f32`, through `st_multimem_16B`.
- System-scope relaxed vector loads and Lamport polling, alternating phase halves and per-block counters.
- Ordinary thread blocks and Hopper PDL (`griddepcontrol` helpers); no TMA multicast, cluster launch, WGMMA or tcgen05.
- BF16 packed adds only when optional b/c are supplied; these projection callers supply neither.

The distributed PTX header explicitly gates multicast stores on Hopper or later
(`kernels/jit/include/sgl_kernel/distributed/ptx.cuh:151-163`). NVIDIA documents `multimem.st` as SM90+:
[PTX instruction reference](https://nvidia.github.io/cccl/unstable/libcudacxx/ptx/instructions/multimem_st.html).
The separate gather+norm fusion remains gated to SM100+ (`muse_spark_all_gather_norm_residual.py:30-32,81-82`);
the H200 therefore takes the existing plain gather followed by its existing norm boundary.

**Source-derived, not exercised on H200:** on Hopper the usual auto BF16 dispatcher reaches `F.linear` at M>1
(`srt/layers/quantization/unquant.py:417-458`). CuTe DSL / tuned split-K is SM100+; the optional Hopper GEMV
backend supports M=1. No new GEMM or precision mode is needed for the requested verify widths.

## Exact change and arithmetic contract

Change only these two comparisons, from `== (10, 3)` to `in ((9, 0), (10, 3))`:

1. `kernels/ops/communication/muse_spark_all_gather.py:75` in `gemm_ag_supported`.
2. `srt/models/muse_spark.py:814` in the pooler branch of `_forward_experts` (line shifts in v2g).

Keep every other guard: enabled CustomAllReduceV2, multicast, supported TP, BF16, contiguous weights, matching K,
N divisible by TP times vector width, push capacity, counters, and no sequence-parallel path. Preserve the existing
1..512 token range rather than fitting the gate to judge widths. Workspace reservation already happens during model
construction (`models/muse_spark.py:553` and `muse_spark_gemm_ag.py:29-46`); no capture-time resizing is introduced.
The v2g prefill row-sharding branch still wins first at its existing eligible sizes.

**Lossless mathematical partition:** each output element still sums the entire K dimension on one rank, at the
same input/weight precision, rounds to BF16, and is copied to every rank. There is no cross-rank reduction or
norm-before-all-reduce. Weight parameters and layouts are unchanged. Gather changes +0 to -0 as its arrival marker:
numerically equal, not bit-identical signed zero. A narrower GEMM can choose a different cuBLAS reduction order;
bit identity and unchanged error rates are not established by source. Local numerical tests and eventual eight-rank
agreement remain necessary. No precision bound will be widened to make a failure pass.

**Correction to the motivating estimate:** unpooler M<=8 is already enabled on Hopper by
`gemm_ag_supported:71`, while the pooler has its additional SM103 guard. Thus at T=8 only the pooler is newly sharded.
At T=9..512 both are newly enabled. The model has 60 sparse layers out of 62 total (v2g startup records); multiplying
two projections by all 62 is a conservative accounting example, not the exact number of MoE projections executed.

## Latency / roofline estimate (all CLAIMED, not an H200 timing result)

Each 8192x4096 BF16 matrix is 67,108,864 bytes. At TP8 a column shard reads 8,388,608 bytes, saving 58,720,256 bytes.
With NVIDIA's advertised 4.8 TB/s HBM bandwidth, the cold-weight ideal saving is 12.23 us per projection,
or 1.517 ms for two projections x 62 layers (1.468 ms for 60). Actual bandwidth, L2 residency, GEMM efficiency,
and memory traffic from the gather move that figure; it is not a predicted measured saving.
[H200 specifications](https://www.nvidia.com/en-gb/data-center/h200/).

Gather output bytes S=2*M*N. Each rank receives 7*S/8 bytes at TP8. Use effective one-way payload bandwidth
200 GB/s (assumption, below the advertised bidirectional 900 GB/s) and a custom-kernel startup/poll cost of
3..6 us. Model custom gather = 3..6 us + (7*S/8)/(200 GB/s). This ignores contention and multicast replication
details; it is a screening estimate. An NCCL alternative is graph-capturable but unnecessary here; conservatively
model 7..12 us startup plus the same bandwidth term. NCCL does not promise these latency constants:
[NCCL CUDA graph support](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2307/user-guide/docs/usage/cudagraph.html).

| M | gather S, N=4096 / 8192 | custom us per gather, N=4096 / 8192 | custom cost, two gathers x 62, ms | NCCL cost, two x 62, ms |
|---|---|---|---|---|
| 8 | 64 / 128 KiB | 3.29..6.29 / 3.57..6.57 | 0.425..0.797 | 0.921..1.541 |
| 32 | 256 / 512 KiB | 4.15..7.15 / 5.29..8.29 | 0.585..0.957 | 1.081..1.701 |
| 128 | 1 / 2 MiB | 7.59..10.59 / 12.18..15.18 | 1.225..1.597 | 1.721..2.341 |
| 256 | 2 / 4 MiB | 12.18..15.18 / 21.35..24.35 | 2.079..2.451 | 2.575..3.195 |

At M=8..32 the custom path plausibly beats replicated reads even before crediting reduced GEMM work; plain NCCL
is more marginal. At M=128..256 the bandwidth-only saving does not cover the estimated gather cost, but the
8-way reduction in GEMM FLOPs can help. The net result there is uncertain. The SM103 guard may encode performance, numerical or qualification assumptions;
no instruction-set reason to exclude Hopper was found. Its original rationale was not established. A check may lose; the +1.3% score in HEADROOM.md remains CLAIMED.
At T=8, use one newly added pooler gather per sparse layer when calculating the incremental gain.

## Decision and limits

**GO:** reuse the existing Hopper-buildable column-GEMM + multicast-gather path via the two guards, then exercise
the actual gated helper locally and run the adapted v2g suite. Do not add a new NCCL path, kernel, switch, layout,
precision policy, or norm fusion without evidence that the minimal change needs it.

Unverified: real eight-rank multicast progress/counter reuse, CUDA graph replay races, H200 cuBLAS numerics,
real-weight output agreement, KV capacity and performance. No stage 2/3/4 waiver or GPU-node authorization follows.
No okc, box, Git index/commit/push action was performed.

## Post-build outcome (2026-11-17T00:43:48Z)

**NO-GO for advancing this exact candidate:** local stage 1 failed (26/33 suites passed).
The architectural GO above justified building it; it does not override the measured numerical failure.
See [REPORT.md](REPORT.md) and the retained guard-only and FP32-policy diagnostic receipts.
This does not establish an H200 defect or close L3.
