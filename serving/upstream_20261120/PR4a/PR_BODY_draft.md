# [Perf] [NVIDIA] moe: Add a Hopper NVFP4 expert op for Muse Spark

## Motivation

Muse Spark on Hopper sends its NVFP4 experts through Marlin, launching
route alignment, two expert GEMMs, SwiGLU and post-expert normalization
separately. Warpgroup stream-K (WGS) schedules one cooperative WGMMA
kernel per token chunk. It performs both projections, SwiGLU, weight-first
RMS normalization and the local top-k sum.

## Modifications

Register the WGS JIT implementation lazily as `moe.muse_spark_wgs` with an
SM90 capability requirement. It serves BF16 activations for one 32-expert
NVFP4 shard with 4096 hidden and intermediate dimensions, group size 16 and
top-8 routing. Weight preparation permutes checkpoint codes and scales
into one bank layout per projection. The caller supplies a workspace and
receives the shard-local BF16 sum.

The device code retains the ported inline PTX, integer types and pointer
annotations to preserve the stream-K schedule under its 96-register
budget. The local SM90a builds use 96 registers in each scale format.

Runtime selection and the weight lifecycle are tracked in the local
[4b design](DESIGN_4b.md). The upstream follow-up issue link is pending.

## Accuracy tests

The CPU tests check the layout inverse and an analytical checkpoint oracle
case. Hopper fixtures include every finite nonnegative scale byte of each
configuration (LUT 0x00–0x7E, PRMT 0x08–0x7E, SC6 0x40–0x7E), and the layout
inverse recovers every code and scale byte from the packed banks. Agreement
with the FP64 oracle is an aggregate bound in which the larger scales
dominate. The tests also cover nonuniform expert scales and norm gains,
empty routes, decode widths, split jobs, chunk boundaries and graph replay.
The tests reject planted scale swaps and indexing errors,
omitted norm gain, bank corruption and a transient replay mismatch. The
FP64 oracle uses the checkpoint bytes directly and retains the 0.130,
2.70e-3 and 2^-4 bounds.

- CPU checks. 3 passed.
- H200 registered tests, original chunk-loop parity and replay counts.
  Pending the sealed H200 run.

## Speed tests and profiling

The direct Hopper NVFP4 alternatives in this comparison are Marlin on main
and Humming from [#51768](https://github.com/sgl-project/sglang/pull/51768).
The other Muse MoE implementations cover BF16 experts, INT4 experts, or
the NVFP4 and MegaMoE roles on Blackwell. Their device or weight contracts
differ from this Hopper NVFP4 operator.

The sealed H200 run compares all three Hopper paths on the same shard and
routing inputs. It covers T = 1, 8, 32, 128, 256, 1024, 8192 and 16384, plus
a random top-8 row at T128. The T1 graph cycles ten experts and the T8 graph
sixteen over two calls, so each graph's weights are at least four times the
device L2. An independent profile pass traces every backend. Clock flags
exclude the affected shape from speed claims. Record the paired timings,
A/A variation, memory and compute floors, and per-kernel breakdown after
the run.

Marlin remains the runtime default. Any WGS selection in the follow-up
depends on the eligible H200 rows and the full-model gates.

## Provenance

The CUDA and chunk loop derive from
[keell0renz/muse-open-kernel-challenge](https://github.com/keell0renz/muse-open-kernel-challenge/blob/34352903efb5f394b6fb2fb0ba7848afc39162f0/kernels/muse_moe_w4a16.py)
under Apache-2.0. The package retains the team keell0renz copyright and
the upstream notices for alygg77 and vjeux. The stream-K cost model in
`wgs_pipeline.cuh` credits zhebrak for the epilogue cost placement.

## Checklist

- [x] Changed files pass pre-commit.
- [x] Registered numerical and replay tests and a cold-L2 CI benchmark are included.
- [ ] Record H200 numerical agreement and comparative performance.
