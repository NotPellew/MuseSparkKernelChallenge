# Future tiny-o diagnostic wiring — DRAFT / NOT RELEASED

The working callable interface is `prepare_o(backend, W_o, arm)` and
`kernel_fn(data, state)`. The already-built backend is
`TorchBackend(torch, native_module, torch.device('cuda:0'))`. Source-only CLI:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 \
  dev/research/problem_owners_2026-10-31/bf16/prepared_v2/source_packet.py
```

That command only inspects pins and prints source bindings. It cannot compile
or touch a GPU. `build_identity.h` is already generated and manifest-covered.
Its stamp is derived from the five SOURCE_FILES, excluding the generated header
to avoid self-reference; the full seal also covers header and generator.

After root release and only in its reviewed compiler/job envelope, the future
native module can be built from `binding.cpp` and `tiny_o.cu` with this directory
as an include path, `-O3`, CUDA `--ftz=false`, a pinned H200 sm_90a target, and
`-lcuda`. Do not use fast-math. Use root's pinned CUDA/PyTorch/toolchain, MAX_JOBS=1
and private disk-backed build/tmp/caches. This text is a recipe, not evidence
that the compiler accepts these files. The host/CUDA13 issue in the old ledger
remains a separate unresolved toolchain fact; no compiler retry was made here.

Fresh arm worker outline using that already-built module (not run here):

```python
from torch_backend import TorchBackend
from plan import prepare_o, require_primary, resolved_plan, kernel_fn
backend = TorchBackend(torch, native_module, torch.device('cuda:0'))
state = prepare_o(backend, original_weights['o'], arm, enable_simt=True)
expected = require_primary(data_m1, state)  # hard primary guard before timing
y = kernel_fn(data_m1, state)              # complete BF16 output
```

Prepare returns only after its private W copy completes. It performs no nested
family setup and no compilation. The caller must already have prepared the
native module. Use a new process and state per A0/B0/AA0 clean/profile run;
one state's graphs/calls are serialized. AA uses the declared same-code,
fresh-process protocol, with symmetric allocations and capture handling.

Required before any speed verdict or hardware release:

1. Exact independent two-vendor source/build/closure review and final owner
   review. Bind actual binary image bytes from a trusted collector; a filename,
   source stamp, function pointer or binaryVersion is not the loaded-image hash.
2. Compile and inspect the exact released code once within the approved
   envelope. Retain failure without retry/count reset. Local compilation remains
   prohibited here until the old final ledger and prior resource gates permit;
   root may instead include it in an independently reviewed H200 release.
3. Actual reference/checks on m=1 and adjacent m=2/7/8/9, one-hot/near-zero/
   cancellation/outlier data, both prepare-switch states, fresh-changing input,
   output poison and graph lifetime/race checks. Unsupported shapes must fail
   honestly; this is not a complete official/scored candidate.
4. Bind actual graph nodes/geometry/scalars and resolved function pointer at
   prepare, capture and replay; validate context, output lifetime, format and
   real input/weight payload. Complete the v3 contract only with real evidence.
5. Use root RUN_TEMPLATE: fresh refusing-existing result directory, numeric
   full-stage caps, restart warm-up, P4 and supported clock readbacks, cold L2,
   balanced independent A/B blocks and symmetric A/A, prospectively fixed
   scorer/noise/CI rules, clean gross graph timings and separate BOTH-arm per-
   kernel nsys. Source has no async copy/barrier/atomic changes; queued stress
   requirements for any larger integration still apply.
6. Extract actual per-operation execution/waits/floors and time moved, plus
   measured stream lanes. Account for all prepare/compile/numerics/profile/
   transport/publication/cleanup time in the budget. No source count is elapsed
   time or measured HBM. Do not add a tensor-core peak as a SIMT ceiling.

Numeric full budget, runtime collector, compiled module and H200 job spec are
not bound yet. This packet deliberately cannot be queued as a ready release.
The existing v3 consistency checker is not a substitute for those missing
stages. No new oracle-only revision is required to make the source handoff.
