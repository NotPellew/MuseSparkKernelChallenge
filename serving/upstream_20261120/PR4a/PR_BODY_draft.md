# [Perf] [NVIDIA] moe: Add a Hopper NVFP4 expert op for Muse Spark

## Motivation

Muse Spark on Hopper currently sends its NVFP4 experts through Marlin,
launching route alignment, two expert GEMMs, SwiGLU and post-expert
normalization separately. This operator schedules one cooperative WGMMA
kernel per token chunk. It performs both expert projections, SwiGLU,
weight-first RMS normalization and the local top-k sum.

## Modifications

Register the WGS JIT implementation lazily as `moe.muse_spark_wgs`, with an
SM90 capability requirement. The operator serves BF16 activations for one
32-expert NVFP4 shard with 4096 hidden and intermediate dimensions, group
size 16 and top-8 global routes. It takes a caller-owned workspace and returns
the shard-local BF16 sum. Weight preparation permutes checkpoint codes and
scales into one bank layout per projection. A Torch reference evaluates the
same bank format using FP64 with the BF16 rounding boundaries.

This PR adds the operator and its tests. A follow-up will select the backend
in the Muse Spark runtime using the measured coverage and manage the
weight and workspace lifecycle.

## Accuracy tests

The registered tests exercise both CPU packing and the Torch reference,
and Hopper tests cover LUT, PRMT and SC6 scale formats, empty routes,
decode widths, chunk boundaries, graph replay with changing inputs and
a corrupted-bank control. The Hopper checks use FP64 checkpoint inputs
and the established limits for isolated expert blocks and mixed routes.

- CPU checks · 5 passed.
- H200 registered tests and bitwise comparison with the original challenge
  chunk loop · **pending**. Include tested widths, scale formats, replay
  counts and the counts of differing BF16 values after the run.

## Speed tests and profiling

**Pending H200 run.** Fill in the paired CUDA-graph latencies for WGS,
stock Marlin and the Humming implementation in PR #51768 at T = 1, 8,
32, 128, 256, 1024, 8192 and 16384. Include the A/A variation, the
memory and compute bounds, and a separate Nsight Systems breakdown for
each backend. Benchmark one EP shard with the same input and checkpoint
bytes across arms and identify the ranges that justify WGS. Marlin
continues to serve the wider set of configurations. These measurements
cover the expert operation on a single GPU.

## Provenance

The CUDA and chunk loop derive from
[keell0renz/muse-open-kernel-challenge](https://github.com/keell0renz/muse-open-kernel-challenge/blob/34352903efb5f394b6fb2fb0ba7848afc39162f0/kernels/muse_moe_w4a16.py)
under Apache-2.0. The package retains the team keell0renz copyright and
the upstream notices for alygg77 and vjeux. The stream-K cost model in
`wgs_pipeline.cuh` credits zhebrak for the epilogue cost placement.

## Checklist

- [x] Changed files pass pre-commit.
- [x] Registered numerical and replay tests are included.
- [ ] Record H200 numerical agreement and comparative performance.
