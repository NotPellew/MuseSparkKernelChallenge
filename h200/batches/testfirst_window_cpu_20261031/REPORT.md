# Local sequencer CPU boundary report

Recorded 2026-10-31 21:14 UTC. MEASURED: eight focused stdlib tests passed
through actual `dev/gpurun` with `OKC_NOLOCK=1 OKC_MEM=1G MAX_JOBS=1
OKC_SKIP_STALE_LOCK_CLEANUP=1 PYTHONDONTWRITEBYTECODE=1`, private
`TMPDIR=/tmp/testfirst-window-cpu.77ZZlrnJ`. The subprocess boundary was replaced
with a fake in every test. No real SSH, Nebius, Docker, VM, queue, GPU or compiler
command ran. No hardware or scientific qualification is claimed.

MEASURED source SHA256:

- Runner (197 lines): `2ccaf8459aa488cd8a80f9f469e57816f2d241012631a13c2d3f18cde8dcf3ea`
- Tests (156 lines): `4a2b645701cea79c94d8c2a387443491ba269b3234106c04b58474470a314877`

Runner MD5: `a34b60f7a19313d8f4fdf1fb00a5d49c`.
Queued guard was read unchanged at MD5 `8a04fe0727caa19d857c405183491f44`.

Covered: strict price boundary/query error; exactly one guard invocation per
explicit job; pinned Python/CUDA_HOME injection; stdout/stderr capture and
separate host/packet recovery; contained failure continuation; unknown cleanup
abort; timeout recovery without resubmission; stop despite status timeout;
already-STOPPED handling; persistent analysis-required scientific status.

Root prerequisites: review this source; recover original BF16 I1 first; enforce
one VM start attempt/hour and fresh price before its own start; perform current
live canary and clock/runtime preflight; sync reviewed sources; provide fresh
window and context JSON. Context requires `canary_receipt` (absolute VM HOST
path), `canary_sha256`, `container_id` (full ID), `container_python` (actual
absolute pinned container executable), `cuda_home` (verified container path).
The VM must already be RUNNING. The runner never starts/restarts a VM, reruns
original BF16 I1, submits a scored check/run, or sends model notifications.

Example invocation (root supplies the actual fresh names and context):

```text
python3 -B h200/batches/testfirst_window_20261031.py --plan h200/batches/testfirst_recovery_20261031.json --window h200/results/FRESHWINDOW --context /absolute/path/current_context.json
```

`BATCH_DONE.json` records operational facts, not numerical acceptance. A clean
contained nonzero packet may allow another independent group. Any transport or
cleanup ambiguity ends the sequence, attempts receipt recovery, arms HOLD_START
and requests VM stop. Transfers have independent 120-second limits and are
recorded as post-experiment recovery. No retries, new output names, polling or
acceptance rescues are implemented. Raw command logs remain in the fresh results
window; no raw logs or secrets are included here.
