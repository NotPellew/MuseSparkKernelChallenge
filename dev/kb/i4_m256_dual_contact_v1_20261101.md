# I4 M128/M256 dual-slot contact packet v1 — source only, CPU proof

2026-11-01 21:30 UTC. Authored, frozen and handed off; **not** READY, never compiled, never
loaded, never run on any GPU. No review was launched by the author and no self-READY exists.

## What was frozen

| dir | role |
| --- | --- |
| `dev/research/problem_owners_2026-10-31/bf16/i4_m256_candidate_contact_v1/` | packet: `contract.py`, `entry.py`, `worker.py`, `PINS.json`, `DELTA.json`, `POLICY_PROVENANCE.json`, `README.md` + `ARTIFACTS.sha256`/`SEAL.json` |
| `dev/research/problem_owners_2026-10-31/bf16/i4_m256_candidate_contact_release_v1/` | `ROOT_COMMAND.sh` (only executable), `CONTACT_SPEC.json`, `STAGING_FILES.json`, `README.md` + own seal |
| `dev/research/problem_owners_2026-10-31/bf16/i4_m256_contact_delta_v1/` | `prove.py` (`pack`/`prove`/`seal`), `scripts/job.sh`, `RESULTS.json`, `ARTIFACTS.sha256`, `SEAL.json` |

Frozen identities (re-derived by the proof, never typed into the worker): packet manifest
`cf8e03eafc2da2b421b4f55f3b5e808b9a77f4cba87c491cfe539353724f0094`, candidate
`84736934239a776cd70fa19ee79ab197fa7abc35ea3c3892a73dbae33087af2e`, source manifest
`83196fba…`, combined native source `4d4341b93ce7cfe4aa9b02fdfd3431f176128f87da30a2d4143ff9bf603d5edb`,
module `i4_m128_m256_cxx20_4d4341b93ce7cfe4`, BOARD `bdeaa739…f438d`, review `999c858a…`
(PASS, 11 rows), owner final `33128dbd…` (1 row). Math, guards, the BOARD byte prefix,
`prepare` semantics and every fallback route are unchanged from the reviewed candidate.

## Packet semantics

- ONE default `candidate.prepare(weights)` (no kwargs, no cache recipe, no pruning), TWO
  consumers (m128, m256) built from ONE lossless weight-derived plane plus escape sidecar.
  Both slots must be admitted; either missing/rejected persists per-shape
  reasons/resources as `NOT_ADMITTED` and stops. Caps: prepare 300 s, worker 480 s,
  correctness 120 s, external HOST 600 s.
- FATAL warm order: the NEW M256 consumer first, then M128, on the same prepared state.
- The reviewed module is requested through the ORIGINAL `load_inline` exactly once and only
  under a future ROOT native-build admission; the v5 existing-SO reuse seam is gone.
- 19 ordered cells (`contract.PLAN`): warm 256/128, fresh normal+outliers per shape,
  changed-in-place at retained addresses, M256 one-hot and near-zero, one poisoned graph
  capture per shape with original and changed replays (2 captures / 4 replays), direct
  BOARD 128/256 controls, and unsupported `m=127`/`m=257`/router `m=1`. Every numerical cell
  goes through the original `reference.check_implementation`.
- Per tested call the observer binds to the actual selected slot/native and the pinned
  `_i4_execute` code object, and credits the exact retained callable ONCE on `c_return`
  (never `c_call`/`c_exception`, never a class-shared `__func__` alone). Pre-assert
  observations are fsynced to their own files before any path assertion, including failures.
- PINS holds exactly 14 launch-critical files. `AGENTS.md` and
  `dev/research/problem_owners_2026-10-31/COMMON.md` are excluded from PINS and recorded in
  `POLICY_PROVENANCE.json` (ROOTD32 precedent); no wildcard and no policy file is a pin.

The claim ledger is the chain's EXISTING durable dir
`h200/results/bf16_i4_candidate_contact_v3_durable_claims` (v3 + v5 claims). This packet only
adds one file keyed by its own semantic identity, and the proof fails closed if that key is
already present.

## CPU proof actually run

`dev/gpurun` with `OKC_MEM=1G OKC_NOLOCK=1 MAX_JOBS=1`, stdlib only, private `TMPDIR`,
`PYTHONDONTWRITEBYTECODE=1`. 10 job invocations (5 pack, 5 prove; earlier prove runs were
authoring iterations and are in `raw/ledger.tsv`). Final `RESULTS.json`: **41/41 passed, 0
failed**. No torch, no numpy, no candidate import, no compiler, no native build, no GPU, no
network, no git, no okc, and no predecessor suite re-run.

Groups: A pins/native/source/review/owner identity (6), B packet closure/seal/policy
provenance/verify/plan (5), C negative manifest and pin sets (2), D entry CLI — INSPECT_ONLY
0 with no output and no torch, wrong manifest 3, `--execute` without the ROOT envelope 3,
no top-level torch (4), E envelope/paths/claim/semantic key (3), F synthetic dual receipt +
20 mutations each rejected (2), G AST-extracted `_I4CandidateState`/`_I4Slot`/dispatch (8:
both slots, 127/257/router fallback, dtype/cuda/device/layout/align/shape rejection,
changed input copied per call, wrong thread, held lock), H genuine-C observer (7), I release
command/spec/staging (3), J no predecessor suite and no injected seams (1).

Two authoring bugs worth not re-introducing (both were mine, both fixed before the final
run): `contract.manifest` returns a dict, so the closure comparison needs `set(names) | {...}`;
and a worker `Observe` instance must leave its preparing phase (`obs.preparing = False`)
before any contact check, otherwise it records nothing.

The observer group is the real code path, not a mock: `_i4_execute`, `_I4Slot`,
`_i4_eligible`, `_i4_dispatch` are AST-extracted from the frozen candidate and executed
against stdlib stubs, and the launch arm is a genuine C call (`types.MethodType(len, stub)`
delivered by the profiler as `len` itself). ONE declared literal substitution exists and is
recorded in `RESULTS.json`: in the proof fixture only, `slot.stage.copy_(x)` → `.extend(x)`
and the stage predicate `'copy_'` → `'extend'`, because the standard library has no C
callable named `copy_`. Ordering, instance identity, pinned-code and once-on-`c_return`
rules are the real code; the recorded event label stays the frozen literal `stage.copy_`.

## Not proven, and the real risks

Compilation, device admission, numerics, path/capture behaviour, timing, BOARD gain,
2,000-replay stress, explicit-OFF and capacity-rejected full prepares, serving-bucket
tuning — all pending. Runtime risks to check on the H200, none of them covered by the CPU
proof:

1. The 300 s prepare cap now contains the original BOARD prepare (internal
   `_HYB_DEADLINE=260`) + the 32-tile codec pack + the nvcc `load_inline` build + two slot
   builds. A cap overrun is an honest `INVALID_STOP`, not a false pass.
2. pybind launch shape (Python `method` with a C `__func__` vs a bound C function) and
   `buffers()` returning fresh wrappers are untested in production; the observer accepts
   both legal shapes and re-checks `__self__ is slot.native`, and the shared-plane proof
   uses storage/pointer identity rather than Python wrapper identity.
3. Original BOARD loader/compiler counts remain `UNKNOWN`; only the I4 request count (1) is
   asserted.

## Required next steps (not started)

1. One independent exact entry/delta review of the frozen packet and release.
2. Owner entry final on that review.
3. ROOT native-build admission, then the bounded H200 contact.

Repro: `pack` → `prove` → `seal --jobs 10 --kb dev/kb/i4_m256_dual_contact_v1_20261101.md`
via `scripts/job.sh` under `dev/gpurun`. `pack` is byte-reproducible from the pins.
