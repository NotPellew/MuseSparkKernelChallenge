# Narrow queued host guard

Implementation: `../testfirst_host_queued_20261031.py`. The cleared direct guard is
unchanged. `guard.diff` is the exact unified diff against that original;
`seal.json` pins source, dependencies, tests and evidence. This is CPU/source
proof only. Root's independent focused review and live controls are pending.

Config is the direct guard's existing JSON, plus required `label`: one to 24
ASCII letters/digits/underscore/dot/hyphen, starting with a letter or digit.
`limit_s` remains the caller's original total invocation allocation, including
cleanup; allowed range is 30 through 7200 seconds. The ceiling grants no new
job allocation. Work ends 15 seconds before the total invocation deadline.

After exact absolute host timer readback, the guard passes
`OKC_OUTER_CONTROL_READY=1` and `OKC_OUTER_DEADLINE_MONOTONIC` equal to that
read-back timer's microsecond expiry converted to monotonic seconds. Conflicting
caller values fail closed. X2's existing entry predicate independently rejects
less than its required 1500 seconds remaining; shorter non-X2 packets remain
usable. Candidate argv and env values cannot contain newline, carriage return or
NUL because the stock queue stores one argument/value per line.

The only workload dispatch is the existing VM-host script, using this prefix:

```text
sudo -n -u okc -H env -u OKC_DEV_STATE -u OKC_DEV_NAME OKC_DEV_LOCAL=1 bash <repo>/h200/remote_dev.sh
```

It submits once with `queue --label <label> --timeout <original limit_s>` and
stock `--env` arguments. The worker executes argv inside `okc_dev` from this
checkout. `-H` and removing the two routing overrides retain the actual stock
`/home/okc/okc_dev` state and `okc_dev` container defaults. Root releases its
preflight `run.lock` immediately before invoking queue. Enqueue itself is capped
at the smaller of 30 seconds and remaining work time.

Only the exact returned four-digit stock ID with the exact label is accepted;
its resolved directory must have the literal jobs directory as its parent.
Prefix collisions are rejected, including immediately before stock cancellation.
Actual `state` and `rc` determine completion; enqueue rc and log text never do.
`packet.log` is a byte-for-byte copy of that exact job's full log.

Failed/timeout submission is INVALID even if it enqueued. Never resubmit. If a
safe exact ID is available, stock cancellation is attempted with a two-second
client bound, followed by exact-container teardown; cancellation completion is
not assumed. Unknown/ambiguous IDs are never guessed or globally cancelled.
Root must reconcile uncertain queue state before another window/container start.

Successful host status requires actual terminal `done`/rc0 before the work cutoff,
full log copy, stopped exact container and complete elapsed below the total cap.
It establishes no scientific acceptance. Root separately consumes packet finals.

Reproduce CPU proof from repository root (no Docker/systemd/queue operation is
executed by the tests; `dev/gpurun` itself uses the required local scope):

```bash
task_tmp=$(mktemp -d -p "$PWD/h200/batches/testfirst_queued_cpu_20261031" .cpu-tmp.XXXXXX)
env OKC_NOLOCK=1 OKC_MEM=1G MAX_JOBS=1 OKC_SKIP_STALE_LOCK_CLEANUP=1 \
  TMPDIR="$task_tmp" PYTHONDONTWRITEBYTECODE=1 dev/gpurun \
  timeout --signal=TERM --kill-after=2s 60s python3 -B \
  h200/batches/testfirst_queued_cpu_20261031/test_queued.py
rmdir -- "$task_tmp"
```
