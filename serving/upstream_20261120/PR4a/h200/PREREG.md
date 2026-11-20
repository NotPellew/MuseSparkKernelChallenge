# PR 4a · H200 pre-registration, fix round 1

Measure one Muse Spark EP shard on one H200 SXM using the pinned SGLang main
checkout. WGS is the PR 4a commit. Marlin is the main-branch NVFP4 path.
Humming is the Python delta of SGLang PR #51768 applied to the same main
commit in a separate benchmark archive. WGS A/A loads a second archive of
identical source in a separate process and JIT cache. The packet binds the
G patch, P4 helper, Humming delta and Git trees using `pins.sh` and `MD5SUMS`.

## Workload and correctness

- BF16 [T, 4096] activations, intermediate width 4096, 32 local of 256 global
  experts, top-8 and group-16 NVFP4. Each projection draws E2M1 codes and uses
  the entire finite, nonnegative E4M3 byte range supported by its decode
  format (LUT 0x00–0x7E, PRMT 0x08–0x7E, SC6 0x40–0x7E). Each expert has
  distinct BF16-representable gate/up and down global scales. Gate/up column
  1 differs from column 0. The BF16 weight-first RMSNorm gain varies by
  column. All work is shard-local.
- The main grid uses one local route per token with rotating slots and
  experts, at T = 1, 8, 32, 128, 256, 1024, 8192 and 16384. A separate
  T128 row takes top-8 of seeded uniform scores across 256 experts and
  includes tokens with zero and with multiple local routes.
- Require all 169 registered test cases to pass with zero skips. They
  include full-chunk split jobs and mutations of expert scales and the
  norm gain. The independent FP64 reference keeps G's 0.130 absolute
  signed bias, 2.70e-3 excess and 2^-4 mixed-route bounds.
- For each format, require the packed banks to match G byte for byte.
  G supplies its own launcher tensors from the original checkpoint with
  its own gate-column selection. Compare the port with two eager G
  calls at every main-grid width and T384/T385. Queue 2,000 graph replays
  at T1/T8/T384/T385/T1024 and five at each remaining width. Each replay
  adds the number of BF16 bit mismatches against the finite G reference
  to an on-device counter before the next output can overwrite it.
  Require all 30 per-case replay counts and zero mismatches. Dense parity
  routing at T384/T385/T1024 reaches the split work.
- Warm each arm in a throwaway process. Match input digests and local
  route counts, then validate up to eight rows per case against WGS with
  the weight-normalized 2^-4 bound. WGS A/A samples must agree exactly.
  No-local outputs must be zero.

## Timing and decision

Run four balanced blocks with one fresh process per arm per block. Orders
are WGS/A2/Marlin/Humming, A2/Humming/WGS/Marlin, Marlin/WGS/Humming/A2,
and Humming/Marlin/A2/WGS. At T1 each graph contains ten calls routed to ten
distinct experts in the same order in every arm. At T8 each graph contains
two calls routed to sixteen distinct experts. At T8 and above, each call
touches at least eight experts. Require the logical code and block
scale working set to be at least four times the actual device L2 capacity
for every case. The T1 and T8 rotations and larger single-call working sets
keep expert weights from being reused wholly out of L2.

Each process reports nine unprofiled CUDA-event windows per case. Divide by
the number of expert-op calls in the window, then take the median per
block. T1 uses 20 graph replays (ten calls each), T8 uses 100 (two calls each),
T32 through T256 use 200, T1024 uses 20 and T8192/T16384 use five.

Clocks remain unlocked. Attribute 100 ms P4 samples to each case's UTC
window and the next 100 ms. Separate the windows with an idle interval.
The clean timing window starts after 250 ms of untimed activity on that
case and runs at least 700 ms, extending the same graph workload outside
the CUDA-event measurements to obtain busy samples. Require at least one
busy sample per arm and block and at least ten in aggregate for that case.
Changing SM or memory clocks or any P4 slowdown bit in a busy sample
excludes only that case. Report the clocks, the flags and the counts.
Profile samples use the same attribution and exclude a case on an observed
flag or clock change. The short profile windows can be undersampled, so
profile coverage is reported and clean timing supplies the sample minimum.

For each case, exclude repeatability misses above 2% paired WGS/A2 spread
through T256 and 3% at prefill points. Keep the excluded cases in the table
with raw medians, paired differences and the reason, without a speed
claim. On eligible cases, report the median and all four paired
baseline/WGS ratios minus one. Label WGS_FASTER if all four exceed the band,
WGS_SLOWER if all four fall below the negative band, and UNRESOLVED
otherwise. Four blocks give a repeatability check.

The Nsight path gate requires one WGS kernel per 384-token chunk or two
expert GEMMs per Marlin/Humming call. Profile three graph replays per case
in separate processes with node tracing and labeled NVTX ranges. Export
raw reports, per-kernel traces and stream gaps. Excluded rows still require
the expected path. The analytical floors use 4.8 TB/s and 989.5 dense
BF16 TFLOP/s. The random-routing row uses its observed local route and
unique-expert counts in the floors. Report both unique expert traffic and
WGS's per-chunk reread model. [NVIDIA H200 specification](https://www.nvidia.com/en-eu/data-center/h200/)

A complete run is VALID when tests, parity, the input and path gates, and
at least one clock-clean, repeatable case pass. A timeout or missing
required evidence leaves the run incomplete without a speed verdict.
The phase ledger, completed arm records, clock CSVs and separate
`timing-clean.json` survive a later measurement timeout through the box
checkpoints. Clean timing is scored provisionally before profiling, with
speed verdicts withheld until the profile path and observed-clock gates.

## Operator handoff

The box sets a **120 GPU-minute Start-to-Stop ceiling**. Its run-body
window is at most 94 minutes including kill grace. The standalone script
retains its original 105-minute cap for a prepared environment with up to
15 minutes available for owner-managed setup and teardown. See the
[box handoff](../box/README.md) for deadlines and estimated phase times.

Use the pinned H200 environment with Nsight Systems, nvcc, TVM FFI 0.1.11,
sglang-kernel 0.4.11, Humming 0.1.18 and pytest. Make the pinned Git
objects available locally and check the seal. Results must go into a fresh
path outside both working trees.

```sh
./run.sh --check /path/to/OURS /path/to/sglang
./run.sh /path/to/OURS /path/to/sglang /absolute/path/to/new-results /path/to/venv/bin/python
```
