# Source author handoff: independent focused review PENDING

Built 2026-11-01T03:05:39.578306+00:00 (UTC). This author has not cleared the release.
Do not hold or delay the already reviewed 15 jobs for this seam. Root/operator
may select this VERSIONED driver only after independent focused review of these
exact bytes and BEFORE the sequencer starts its window. Never swap running code.
If that selection cannot finish before launch, this remains PENDING for a future
window; keep the original 15-job release moving.

## Exact source and scope

New driver: `testfirst_window_live_append_v1.py`.
MD5 `56368a21d391013b06f33e03e8d5777f`.
SHA256 `286393e6aa2b7153d1b9ab6a4f3d5184c1bee7fb561f7b2b7c16cb0d803ab0a8`.
Base sequencer MD5 `62b9abd40649634af6deb734a84606b7`.
Unchanged guard path:
`h200/batches/testfirst_timing_adapter_20261101/testfirst_host_queued_timing_v1.py`.
Unchanged guard pin: `59cd12fcdd471baaa0df4ae087055e21`.

Exact delta is in `testfirst_window_live_append_v1.py.diff`: 37 added lines,
3 removed lines (including documentation/CLI/blank lines). Slightly above
the preferred 30-line target to reject duplicate JSON keys, non-finite JSON
numbers, missing/wrong-type required record fields and type-changing edits.
No new imports or external process types. Every original job-body AST node,
exception handler, complete finally, final return, and other function is identical
(`SOURCE_PROOF.json`). `protected_baseline.json` pins original sequencer/guard,
15-job plan and earlier 13-job plan; all still match. Only this NEW directory was
written. No liveops/old adapter/base plan edits, HOST wrapper, staging helper,
service, daemon, timer, model polling, native compile, GPU, VM/SSH/queue action,
local experimental budget, git action, or children.

## Protocol and review targets

Keep `--plan` pointing at the unchanged 15-job plan. The root/operator may add
`--append-plan <local-full-snapshot.json>` to a separately reviewed launch of this
new driver; absence of that flag keeps the original once-only finite traversal.
The append file, if selected, MUST exist before launch. Initialize it externally
as a full copy of the base plan or a reviewed extension. It is NOT created here.
Missing/unreadable files fail closed, including disappearance after acceptance.

One synchronous read happens before each next record (including the first and
final drain). There is no background reader or wait. Every already accepted job,
including not-yet-executed appended jobs, is an immutable prefix. All top-level
properties other than `jobs` must match exactly; nested data and JSON number/bool
types matter. Equivalent object-key ordering is allowed. All labels and outputs
must be unique across the whole snapshot, including skipped groups. Invalid JSON,
duplicate keys, non-finite numbers, malformed record structure, mutation, deletion,
reorder or duplicates abort into the complete original HOLD_START/status/stop/
BATCH_DONE finally, with the existing operational return-code logic.

Accepted records run in order once. Existing record-level path/manifest/budget,
per-job price, group skips, context/canary/config provenance, full-container guard,
FIFO terminal code, fetch, ambiguity-abort, deadline and teardown checks remain in
the unchanged job body. Once the cursor reaches the accepted list end, the last
single snapshot is checked and an empty drain stops immediately. A snapshot
published after that read belongs to a future independently admitted window;
there is no late-file retry, sleep, keepalive or paid idle.

**External admission is mandatory, not implemented by this seam.** Before each
atomic publication, root/operator independently reviews the exact sources,
manifest/source closure, existing outputs/once claims, caps, runtime/dependency
and group requirements; stages/verifies exact sources on the VM; and confirms the
new cumulative work fits the existing remaining HOST/fuse/window authorization.
Publication is a same-filesystem atomic replacement of the full JSON snapshot.
All top-level metadata remains frozen (including original sum/backstop/provenance
fields); append publication cannot increase any operational limit. Keep an
external reviewed admission record of cumulative appended caps. The driver never
autodiscovers owner READY files and does not treat receipt/status text as approval.
Unchanged guard/source pin and operational rc0 are not scientific acceptance.

Focused independent reviewer: inspect the exact diff and line-numbered driver;
confirm prefix/type/top-level comparison, global uniqueness and failure routing;
verify only boundary reads, index consumption before continue, final drain and no
wait; compare original job body/finally/return AST; confirm pinned guard; assess
operator atomic publication/staging and existing remaining deadline obligations.
No author PASS is offered as an independent review.

## MEASURED fake-only evidence

`CPU_RESULTS.json`, `CPU_TEST.log`: 39 tests passed, zero failures,
errors or skips. Actual dev/gpurun scope read back MemoryMax 1073741824 bytes,
MemorySwapMax 0; MAX_JOBS=1, OKC_NOLOCK=1, OKC_SKIP_STALE_LOCK_CLEANUP=1;
private disk TMPDIR is this directory's `.tmp` (mode 0700). stdlib only.

Controls cover append discovery after job 1, at base15 drain and during appended
work; repeat snapshots, exact order/once and both fetches before the next read;
mutations to executed, future base and already accepted future appended records;
reorder/delete/duplicate labels/outputs/new records; top-level nested changes,
added/removed fields and bool/int changes; malformed/truncated JSON, duplicate
keys, NaN, missing required fields, wrong types and file removal; absent flag,
missing selected file, empty initial list, no-append drain, no sleep/Popen, and
contained-failure group skip. Inherited original fake controls retain price,
transport/timeout/fetch/cleanup/stop and actual base15 source-path/seal checks.
The initial inherited timing-only-purpose assertion was corrected to the base15
plan's existing correctness/raw-counters/timing purposes before this final run.

Repeat explicitly (never broad operational-script discovery):

```sh
env OKC_MEM=1G OKC_NOLOCK=1 OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/h200/batches/testfirst_live_append_20261101/.tmp" dev/gpurun /usr/bin/python3 -B h200/batches/testfirst_live_append_20261101/run_cpu_tests.py
```

Rerunning rewrites CPU receipts/proof/diff here and stales ARTIFACTS.sha256/SEAL;
new seals and independent review must bind final bytes. This is synthetic source/
control evidence only. Current live-window status was not inspected or changed.

KB context read only: `dev/kb/testfirst_host_fifo_2026-10-31.md`,
`dev/kb/testfirst_recovery_operational_20261101T0055Z.md`, and
`h200/spec/RUN_TEMPLATE.md`. Ownership forbids KB writes in this task.
