# BF16 I1/I2 graph timing v1 — implementation delivery

Recorded after `date -u`: 2026-11-01 02:02:59 UTC. Scope: NEW
`dev/research/problem_owners_2026-10-31/bf16/graph_timing_v1/` plus this note.
Implementation author did not review or declare READY. Independent NEW exact
review and final owner review remain required before root considers execution.

I1 was implemented and exercised first (8 synthetic source tests), then I2 was
adapted to the same small executable protocol. Final source controls: **MEASURED
11/11 unittest cases PASS**, AST parsing of6 Python files, no torch/numpy import.
Evidence: `graph_timing_v1/SOURCE_RESULTS.json`. The full fabricated analysis
chain, actual CLI/command rc joins, no-retry chain, supported-clock readbacks,
P4 window joins, binary/mode mismatches, both I2 template modes, raw SQLite
operation/gap/queue extraction and measured-lane generation are exercised. All
fabricated process/profile records are **SYNTHETIC, not CUDA evidence**.

Both actual post-seal `entry.py --inspect` commands returned INSPECT_ONLY/rc0
through the required actual dev/gpurun source-only path. Evidence:
`graph_timing_v1/INSPECT_RESULTS.json`. They verified source and fetched binary
bytes without loading either binary and created no execution claim/results dir.

| Packet | Manifest MD5 | Manifest SHA256 | Payloads | Prospective host cap |
|---|---|---|---|---|
| I1 | `0cfcaa84f717c065bb50b3d6002886bb` | `19746972fc6a8c3be71a86c2f7e582228dacda6232c0a5b09a9d1a14a85f826c` | 38 | 2520s |
| I2 | `7f42f99562501863d2b99414d6bcd200` | `02b6d4fc4658af71717139c79f6507fa372749583a0b5dd3a6d205c28a284087` | 36 | 2520s |

Caps/counts are **CLAIMED prospective budgets**, derived in README/prereg:
warm1 + clean18 + profile4 workers, four exports, one analysis, ninety read-only
clock commands and twenty-two100ms P4 loggers, plus bounded operational slack.
Each packet's `SEAL.json` supplies complete exact runtime and inspect argv. Root
stages only its listed small `.so` and manifest files; ignored result trees are
not assumed synced. Binary SHA256s are respectively
`9232dd547799b639414e0affa0c51134129de47d8dc029fb7b5b63e05bfd5a1e` and
`05a3d978cfe6f4cccb158202129a2ef4b24f2cfc24f328f57c12f25da18265f7`.

Protocol: all six balanced A/B/AA orders, fresh process and own load/path per arm,
same original W and identical seeded fresh X per matching block, official checker
and poisoned/changed-input graph gates, cold-L2 flush outside the gross event
interval, fixed8192 replays, paired log-t95 CI and BF16>1% noise threshold with
A/A stability. Actual busy-window P4 must pass the existing pinned semantics and
supported1830/3201 readback gates. Separate nsys A/B/B/A processes export exact
raw SQLite. Script-derived operations/host APIs/queue intervals/gaps/floors,
time-moved ledger and stream lanes remain descriptive profiling evidence;
they never replace clean unprofiled complete graph latency.

Learning hypotheses, **CLAIMED mechanisms only**: I1 compares raw BF16 MMA's
tiny-m utilization/fragment work with SIMT reduction/loads using the same layout.
I2 reduces fixed sidecar storage/source escape requests while adding prefix
loads/shuffles/selection to the unchanged codec/payload. Time may move into those
operations; no performance direction is established without the real packet.
Logical requests, allocation capacity and uncollected physical HBM traffic stay
separate. No internal decode/MMA phase attribution or hardware bandwidth claim.

REVISIT after independent exact review and owner final: root live operational
GO/price/exclusivity/lifetime controls, existing binary ABI/library compatibility,
actual checker/graph/path gates, actual supported clocks and sufficient busy P4
samples, actual nsys availability/schema/symbol/geometry gates and declared caps.
These are unexecuted runtime gates, not source-established passes. Mapped ELF
bytes/inode and host pointer (I1) or ABI mode+trace (I2) do not authenticate the
driver-loaded SASS. Incompatibility is INVALID; no compiler fallback or retry.

Do not retry either selected seal after its exclusive ONCE claim, recut thresholds,
modify old seals/results, or infer scored/full-accuracy/race/serving qualification.
No H200/SSH/VM/queue/okc/git/mailbox/children actions, native/compiler loads or GPU
calls were made by this implementation task. Six actual dev/gpurun invocations:
three source-test passes, two sealing commands, one paired post-seal CLI inspection
driver. Source-suite test counts were8,10,11 (29 case executions total); the three
suites invoked15 actual stdlib CLI child processes, plus2 final inspect CLI calls.
Original local compiler ledger remains **1 actual / cap3**, this task adds0.
I0/I3 backlog, I3 compiler count UNKNOWN and disjoint I4 repair/review are preserved
in `graph_timing_v1/BACKLOG.md`; no idea was closed by this source-only delivery.
