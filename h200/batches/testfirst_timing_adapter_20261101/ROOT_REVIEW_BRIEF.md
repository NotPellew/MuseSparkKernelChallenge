# Independent focused root review required

Status: PENDING. This is the implementation author's handoff, not an independent
review or execution release. The existing Grok review covers the BF16 packet;
it does not independently clear these new operational copies or the pending plan.
No children were started. Do not queue or announce operational readiness before
root's focused review of the exact final seals.

Ownership is limited to this NEW directory and root `bf16_timing_adapter_build.*`.
No GPU, native load/compiler, VM, SSH, queue, schedule, git or submission action
was taken. Current13 `h200/batches/testfirst_followup2_20261101.json` is unchanged:
SHA256 `d49075dc787bb8f14f4a6247cb81b3733b472b53cf90dd5b5113e2e3e62073fc`.
Its user-reported 03:08 UTC schedule is separate and must not be delayed/replaced.

## Exact changes and cheapest proofs

1. Guard: only `('raw-counters','correctness')` becomes
   `('raw-counters','correctness','timing')`. Original MD5
   `8a04fe0727caa19d857c405183491f44`; copy MD5
   `59cd12fcdd471baaa0df4ae087055e21`. Review the one-line `.diff`, the extracted
   purpose predicate controls (all three accepted, unknown rejected), and
   `AST_IDENTITY.json`. Every other byte and AST node is preserved after reverting
   that literal. Persistent absolute HOST timer/readback before FIFO enqueue,
   exact full-container kill on every owned outcome and actual terminal FIFO rc
   remain the original code.
2. Window: only GUARD default path and GUARD_MD5 change. Original MD5
   `e9ef6570ffd525a8a0ee3fbdce1932a8`; copy MD5
   `62b9abd40649634af6deb734a84606b7`. Review its two-line `.diff` and normalized
   AST/byte proof. The original FIFO/fetch/full-ID and config/canary provenance,
   transport ambiguity abort, no-resubmit behavior, HOLD_START and VM stop, and
   separation of operational/scientific acceptance are preserved. Existing
   recovery-only `bf16_i1` path prohibition remains; new exact release outputs
   use `bf16_graph_timing_v1_I1` / `I2` and pass it.
3. Intake: copied original `testfirst_window_cpu_20261031/build_sync_intake.py`,
   initial MD5 `0130d0e18a5a9e71e0bbd1431cbfca1d`. Review the exact `.diff`:
   versioned defaults and operational pins; explicit per-job `sync_files` must
   equal the selected pinned STAGING_FILES map without duplicates. Result files
   discovered through other closure paths must also be selected. Files only,
   no directory/cache inventories. Legacy MD5/SHA/JSON/dependency closure and
   schema2 list-of-records outputs remain supported. Mismatches exit 3 with a
   blocked report. Do not use any listing unless status/pins/plan/list hash all
   match; the blocked report may retain diagnostic rows/list entries.
4. Pending plan: exactly I1 and I2, `purpose: timing`, 2520 seconds HOST each,
   5040 total. `argv` and fresh absent outputs match release COMMANDS byte for
   byte as decoded JSON. The exact fetched binary paths and SHA256 come from
   STAGING_FILES. No builds, fallback, retries, output renaming or ONCE reset.
   Check all explicit release/review envelopes and `operational_files` pins.
   `sync_intake.json` records 223 matching pin references / 90 unique files,
   including only the selected two .so and eight small recovered result files.
   Review/manifest/source closure adds small sealed files outside results.

## Evidence and limits

`CPU_TEST.log`, `CPU_RESULTS.json`: 25 passing actual stdlib controls, no skips,
under `dev/gpurun`, MemoryMax 1 GiB, MemorySwapMax 0, MAX_JOBS 1,
OKC_NOLOCK 1, OKC_SKIP_STALE_LOCK_CLEANUP 1, private disk `.tmp` TMPDIR.
These controls include synthetic positive/wrong-binary-hash/wrong-staging-hash,
duplicate/unselected-source rejections, old schema2 closure, original window
failure/fetch/stop scenarios, all packet/release/review/staging hashes, and exact
command/output/ONCE checks. No compiler floor was used for stdlib tests.
The original window tests were copied and rebound to this new plan and copies.
Use `run_cpu_tests.py` explicitly: broad `test*.py` discovery would import the
operational `testfirst_*.py` scripts and is inappropriate.

To repeat CPU controls only, from repository root:

```sh
env OKC_MEM=1G OKC_NOLOCK=1 OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/h200/batches/testfirst_timing_adapter_20261101/.tmp" dev/gpurun /usr/bin/python3 -B h200/batches/testfirst_timing_adapter_20261101/run_cpu_tests.py
```

Rerunning controls rewrites only this directory's CPU receipt/log/proof and makes
the old adapter envelope stale. Re-seal and review exact final bytes after edits.
`prepare_plan.py` only prepares this pending local plan/diffs/baseline; it never
resets claims, creates timing outputs, starts jobs or overrides existing schedules.

Root alone owns current price < $2/GPU-h, recovery-first, exclusivity, one-start
per-hour rule, source staging/intake, fresh full-ID canary and runtime/CUDA/ABI,
clock admission, HOST deadline, fetch/stop and eventual packet receipt analysis.
The unchanged window accepts a plan independently of the status text: PENDING is
an explicit handoff prohibition, not a newly added execution authorization gate.
No operational command or remote source transfer was executed here.

MANDATORY: release `INTERPRETATION.md`. I1/B's 989 TF/s column is a descriptive
BF16-dense model comparison, not an FP32 SIMT bound. SIMT peak and observed HBM
remain null; raw values/gates are unchanged. nsys describes operations/gaps and
does not supply the clean timing verdict. No performance/scored/serving
conclusion, official full-shape qualification or authenticated driver SASS is
claimed by this author build.

KB context (read only): `dev/kb/testfirst_host_fifo_2026-10-31.md`,
`dev/kb/bf16_i1_minimum_testfirst_entry_20261031.md`; no KB edits are in scope.
