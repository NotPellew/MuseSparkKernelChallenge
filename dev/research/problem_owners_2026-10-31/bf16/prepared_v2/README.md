# Tiny-o real source preparation v2 — SOURCE / STDLIB ONLY, H200 HOLD

This is NEW disjoint ownership under `../SOURCE_ONLY_QUARANTINE_ALLOCATION.md`.
It reads pinned TASK/reference/baseline and the immutable r13 comparator as data;
it does not import, read, copy, edit or execute the quarantined `prepared_v1/`,
old caches, or live compiler ledger. The old author is still cancellation-requested,
not known stopped. No child was added. The separate v3 oracle review continues.

Delivered actual implementation:

- `tiny_o.cu`: complete o output, N=8192, K=1024, BF16 W/x/output, FP32 accumulation.
  B is a one-shot vector-load SIMT kernel for m=1: 128 CTAs, 256 threads, eight
  output rows per warp, FP32 FMA and warp reduction. A is a matched **raw row-major**
  `mma.sync` control: 128 CTAs, 128 threads, 16 rows per warp. Both read the same
  original weight layout; neither has global partials/counters, shared memory,
  TMA, clusters, async barriers or a separate finalizer. The register mapping was
  checked against [NVIDIA's PTX fragment specification](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16816-float).
- `binding.cpp` / `tiny_o_abi.h`: native target selection reports and launches
  the **same actual function pointer**. Source stamp, context and expected target
  are checked; target mismatch fails before launch. Function attributes are
  collected in prepare only. Pointer/version metadata is explicitly not a loaded
  binary-byte hash.
- `plan.py` / `torch_backend.py`: actual allocation-free kernel_fn, private
  lossless W clone and preallocated outputs, final untimed prepare-stream sync,
  process/device/context and storage guards, immutable resolved plans, no loader
  or JIT in timed code. No torch import occurs at module import; the real backend
  requires an explicitly supplied already-built module and torch object.
- `source_packet.py`: stdlib-only source stamp/header and real source/plan/layout
  bindings. It has **no compiler/GPU execution path**. A0 and AA0 bind the same
  code under the prospective fresh-process protocol. B0 binds its distinct SIMT
  symbol and geometry. Payload and loaded-image hashes remain null, not invented.

This A control is newly written and unmeasured. It is NOT an assertion that the
historical compressed r13 board endpoint runs raw MMA or has this performance.
Board-vs-raw comparison remains a separately labelled combined endpoint test.
This directory is an isolated diagnostic unit, not a complete submission.

## Supported paths and ownership

B uses SIMT only for m=1 with contiguous 16-byte-aligned x. A/AA always use the
raw MMA control. Adjacent m=2/7/8/9, a disabled SIMT prepare switch, and a
two-byte-aligned but not 16-byte-aligned x use the labelled MMA control. They
can pass correctness but `require_primary` rejects them as the B performance arm.
Missing plans, wrong shapes/precision/slicing, changed storage, noncontiguous
inputs, wrong device/context/process and launch failure fail closed without
silently rescuing a timing sample. Other m/layers are explicitly unsupported,
including official o m=33: this packet does not claim nine-test/full-scored coverage.

At m=9 the control has two token tiles and requests the weights twice; N remains
8192 throughout. This is a disclosed source-level adjacent-path discontinuity,
not a measured time jump or a sliced unpooler rule. Real serving-bucket tuning
remains deferred. Tiny router FP32 and TP/norm boundaries are untouched.

The output is the only mutable global buffer and is fully overwritten on every
call from current x. It is not an output cache. Keep a state alive through final
replay and serialize calls/graphs using that state. Fresh processes prepare their
own weights/outputs/modules; there is no fork_state or shared Lt workspace.
Concurrent calls of one state are outside this packet. Prepare synchronization
finishes the private weight copy before graph capture on another stream.

## Executed evidence and limits

`CPU_RESULTS.json`: 34 actual Python prepare/dispatch boundary cases PASS
(12 valid, 22 invalid), using small metadata-only backend fixtures. Checks cover
both SIMT-switch states, all named adjacent cases, missing/stale plans, input
layout/precision/device, private storage, process/context, unaligned control,
prelaunch native-pointer mismatch and propagated launch failure.

The source interpreter reads the actual CUDA address expressions. Independent
PTX register coordinates, complete per-CTA output coverage and SIMT K partition
agree. Eight small 16x1024 dense exact-integer cases (six one-hot boundaries,
cancellation and sparse outliers) agree with both interpreted schedules. The
169 raw BF16 pair patterns include subnormals, signs, extrema and NaNs; these
are representation checks, not arithmetic qualification for exceptional data.

No nvcc/C++ compiler, torch/CUDA import, GPU, large tensor, H200, SSH, okc, git,
shared helper or background heavy job was run. The first two development stdlib
runs stopped at `owned_storage_overlap`: the metadata fixture allocator placed
outputs inside its fictional 16-MiB W range. The private-storage guard exposed
that fixture error; it was fixed. Two subsequent source/stdlib runs passed,
including the final source-binding/count output. No hardware attempt was spent.
`DEVELOPMENT_NOTES.json` preserves this distinction. No failed-model cooldown is
created by Terra's incomplete artifact delivery or these local fixture failures.

After sealing, rerun only with an owned output directory:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 \
  dev/research/problem_owners_2026-10-31/bf16/prepared_v2/cpu_checks.py \
  --output-dir YOUR_OWN_REVIEW_DIRECTORY
```

CUDA syntax, generated instructions/registers/spills, GPU accuracy, actual
binary provenance and performance are all **UNRUN**. Python source-address
interpretation cannot prove those. CPU paths use a fake backend deliberately;
its fake pointers/attributes are never accepted as device evidence.

## Bytes and work moved, not a speedup claim

The scripted `REAL_CODE_BINDINGS.json` records source-requested m1 bytes:

| Component | A raw MMA | B raw SIMT |
| --- | ---: | ---: |
| W reads | 16,777,216 B | 16,777,216 B |
| Repeated x reads across warps | 1,048,576 B | 2,097,152 B |
| BF16 output writes | 16,384 B | 16,384 B |
| Mutable scratch accesses | 0 B | 0 B |
| Total requested | 17,842,176 B | 18,890,752 B |

B adds 1,048,576 requested activation bytes in this source schedule. Cache and
compiler effects can change issued/DRAM traffic; neither total is an HBM byte
measurement. Unique logical W+x+out is 16,795,648 B for both. Raw layout uses
more weight bytes than the compressed board endpoint, a separate confound.

B computes 8,388,608 FP32 FMA lane operations plus 1,310,720 shuffle/add lane
operations. A issues 32,768 warp MMA instructions with 67,108,864 tensor FMA
slots, eight times the useful scalar-dot work at m1. These are scripted source
counts, not SASS or durations. No 989-TFLOP/s tensor peak is used for SIMT.
Measured time moved and the applicable SIMT compute ceiling remain unavailable.

## Handoff

`H200_PACKET_DRAFT.md` gives the concrete future module/API wiring and missing
operational stages. It is not a released job. `IDEAS.json` preserves I0-I4;
only this bounded I0/I1 dependency is prepared here. `closure.json` remains HOLD.
Independent two-vendor exact-code reviews and final owner review still follow;
author checks here do not substitute for them. Root alone releases H200/VM/
queue/okc work. No remaining local compile count is assumed while the old ledger
can still advance. No new native compiler permission follows from this source.

`ARTIFACTS.sha256` covers all payloads including closure. Only the manifest and
detached `SEAL.txt` are excluded; no closure self-hash is embedded. Do not edit
this tree after its seal; fixes create a new version.
