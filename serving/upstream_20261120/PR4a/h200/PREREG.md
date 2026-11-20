# PR 4a · H200 pre-registration

Measure one Muse Spark EP shard on one H200 SXM using the pinned SGLang main
checkout. WGS is the PR 4a commit. Marlin is stock main. Humming is the Python
delta of SGLang PR #51768 applied to the same main commit in a separate benchmark
archive. The WGS A/A control loads a second archive of identical source in a
separate process and JIT cache. The packet binds the G patch, P4 helper, Humming
delta and Git trees using `pins.sh` and `MD5SUMS`.

## Workload

- BF16 [T, 4096] activations, intermediate width 4096, 32 local of 256 global
  experts, top-8, group-16 NVFP4. Synthetic E2M1 codes with normal E4M3 block
  scales, identical BF16-rounded expert scales and weight-first RMSNorm.
  Routes rotate the local slot and cycle all 32 experts with one local route
  per token. Compare pure local expert operations with no communication or
  checkpoint load in the timed region.
- T = 1, 8, 32, 128, 256, 1024, 8192, 16384.
- First run the registered tests with zero skips, then compare G's original
  chunk loop and the port. Require byte-identical full banks for all three
  formats, finite outputs, and zero differing BF16 values against two eager
  G calls at every timing width and T384/T385. Also check a graph replay for
  each width. Queue 2,000 replays before synchronizing at T1, T8, T384, T385
  and T1024. Dense routing at T8/T384/T385/T1024 exercises the split work.
- Warm each arm in a throwaway process before recording timing. Validate
  input digests and at most eight sampled output rows per shape. Compare
  those rows against WGS using the existing weight-normalized 2^-4 bound.
  Require the WGS A/A sample values to agree exactly and no-local outputs
  to be zero. The registered tests carry the independent FP64 comparison.

## Timing and decision

Four balanced blocks with one fresh process per arm per block. Orders are
WGS/A2/Marlin/Humming, A2/Humming/WGS/Marlin, Marlin/WGS/Humming/A2, and
Humming/Marlin/A2/WGS. Each process reports nine CUDA-event windows per
shape. Divide each window by its graph replay count (200 at T <= 256, 20
at T1024, 5 at T8192 and T16384), and use the median per block.

At each width, require the maximum absolute paired WGS/A2 ratio deviation
to stay within 2% through T256 and 3% at prefill points. Report the median
and all four paired baseline/WGS ratios minus one. Label WGS_FASTER if all
four exceed the band, WGS_SLOWER if all four fall below the negative band,
and UNRESOLVED otherwise. Retain all rows even when neither speed claim
clears the band. Four blocks support a repeatability rule, not a population
confidence interval.

Each process prints exactly one matching path marker after preparing and
launching its explicit backend. The final Nsight gate checks that each
profiled replay executes one WGS device kernel per 384-token chunk, or two
expert GEMM kernels for the Marlin and Humming arms. Profile three replays
per shape using separate processes with node tracing and labeled NVTX
ranges. Export the raw reports and per-kernel traces with stream gaps.
Clocks use the P4 100 ms busy-sample gate for the clean and profile phases.
Use existing clocks and record their values. No clock settings are changed.
A successful complete run prints `PR4A VERDICT VALID` and exits 0. Missing
evidence, any failed gate, an unstable clock or timeout yields INVALID and
exit 3.

The analytical floors use H200 SXM's 4.8 TB/s and half the advertised sparse
BF16 throughput (989.5 TFLOP/s dense). Record both the unique weight bank
traffic model and the WGS per-chunk traffic model because L2 can absorb
repeated loads. Compare the unfused GEMMs as a pair against the full-op
bounds. The profile ledger records gaps between launches and NVTX endpoints;
these gaps alone do not identify dependency stalls.
[NVIDIA H200 specification](https://www.nvidia.com/en-eu/data-center/h200/)

## Operator handoff

Budget **105 GPU-minutes hard cap** for the script on one H200, plus
up to 15 minutes for owner-managed VM setup and teardown within the 120-minute
approval. The script terminates its experiment processes on timeout. VM
lifetime and the strictly-under-$3/GPU-hour price check are owner-controlled.

Use a prepared SGLang main CUDA environment on one H200 SXM with Nsight
Systems, nvcc, TVM FFI 0.1.11, sglang-kernel 0.4.11, Humming 0.1.18 and
pytest. Make the pinned Git objects available in the local SGLang clone.
Run the seal check on the staged host first. Results must be in a fresh path
outside both working trees.

```sh
./run.sh --check /path/to/OURS /path/to/sglang
./run.sh /path/to/OURS /path/to/sglang /absolute/path/to/new-results /path/to/venv/bin/python
```
