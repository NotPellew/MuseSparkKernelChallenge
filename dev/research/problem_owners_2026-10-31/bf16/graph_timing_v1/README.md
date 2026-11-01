# Real BF16 graph timing successors v1

Executable source delivery, **not self-reviewed or READY**. Read BACKLOG.md and
`dev/kb/bf16_graph_timing_v1_20261101.md`. I1 and I2 have separate preregistrations,
manifests, seals, one-use claims, native artifacts and output directories. A
review/execution of I1 does not select I2. Shared Python code is pinned by each
manifest. Root must retain these exact bytes for each release.

`entry.py --inspect` is stdlib-only and verifies the selected manifest and binary
as bytes. `entry.py` without that flag is REAL H200 work, for root only. The
implementation author ran source/stdlib tests only. No design-only entry, no
compiler/JIT or native compatibility fallback is provided.

## Root commands after independent exact review and final owner review

Stage the single `.so` named by the selected `prereg.json` from its fetched
artifact path, with its SHA256 and PyInit module stem unchanged. Stage all small
manifest-listed source/checker/backend/receipt dependencies. The binary itself
is separately SHA256-pinned and can be staged anywhere; do not assume ignored
results directories sync. Read `I1/SEAL.json` or `I2/SEAL.json` for MANIFEST_MD5.

```
python3 dev/research/problem_owners_2026-10-31/bf16/graph_timing_v1/entry.py --packet I1 --binary /absolute/staged/bf16_tinyo_v2_2ce16cb04921.so --output /absolute/fresh/results --seal-md5 MANIFEST_MD5 --inspect
python3 dev/research/problem_owners_2026-10-31/bf16/graph_timing_v1/entry.py --packet I1 --binary /absolute/staged/bf16_tinyo_v2_2ce16cb04921.so --output /absolute/fresh/results --seal-md5 MANIFEST_MD5
```

For I2 replace packet and binary with I2 and
`bf16_i2_o8_d54e66441272.so`. No implicit selection of the other packet.
The first real call exclusively creates `I1/ONCE.json` or `I2/ONCE.json`; never
delete it to retry. Each run creates its output directory exclusively, copies
the artifact to each process's own path, and requires exact hash/module/mapping
and mode/format/geometry gates. I1 also checks the actual native host-function
pointer against its executable mapping. I2 has no pointer-inspect ABI; its
available boundary is native mapping + exact ABI mode + nsys template/geometry.
These gates do not authenticate driver-loaded SASS. ABI/runtime incompatibility
is INVALID, never a new build. Receipt JSON and subprocess rc must both pass.

Root supplies live price/GO, exclusive access, supported clock operational
controls and host lifetime/teardown through existing root helpers. This entry
does not start a VM, queue, set clocks, SSH or duplicate host teardown. The
declared host cap is **2520 s per selected packet**; no automatic retries.

## Fixed experiment

Six independent blocks use all six A/B/AA permutations, fresh process per arm.
AA loads its own same-code copy using the correct PyInit stem. W seed is fixed;
X uses a separate seed per block. Profile jobs all use the same separate X seed.
Actual W/X/payload/tables/layout hashes must match across corresponding arms.
One throwaway warm process precedes timing. Every process runs the actual
official checker eagerly, on poisoned and changed-input graphs, and after all
replays. These are four narrow checks of this route, not an old suite rerun.
The default activation includes the reference generator's probe logic; the
changed-input gate adds a known one-hot row. No universal output bit equality.

8192 cold-L2 replays per clean/profile process, chunks of 128. L2 capacity is
queried from the actual driver. Flush allocation is max(2*L2+1MiB,1GiB), touched
before every start event, outside the complete-op graph interval. Gross event
latencies are retained without a fixed-cost subtraction; conclusions concern
gross complete graph latency only. There is no eager performance estimate.
One median per process; six paired ratios and log-t 95% intervals (df5).
A/A CI must fit within [1/1.01,1.01]. A/B lower CI >1.01 gives GROSS_GRAPH_GAIN;
upper CI <1/1.01 gives GROSS_GRAPH_REGRESSION; otherwise INCONCLUSIVE.
An unstable A/A yields INCONCLUSIVE_AA. Any missing gate yields INVALID/rc3.
No scored speedup or serving acceptance follows from these verdicts.

Every clean and profiling job has its own 100ms P4 raw log, before/after
supported-pair and actual readback gates (1830 SM / 3201 memory MHz, no clock
mutation). Exact existing P4 semantics are applied only to samples inside the
actual replay window: >=10 busy samples, constant clocks, no slowdown bits.
Unsupported readback or insufficient samples are fatal, with no rescue/retry.

Separate nsys A/B/B/A processes follow all clean timings. CUDA graph node traces
are captured via cudaProfilerStart/Stop around replay loops only; setup/checks
are outside collection. Missing/empty SQLite, wrong symbols/counts/geometry,
unexpected GPU ops, fallback, path mismatch or profile P4 failures are fatal.
The parser keeps every kernel and CPU API duration, measured before/after gaps,
available API-to-GPU queue intervals, unknown queue/gap causes explicitly marked,
source-model floors and duration/floor. `operations.csv`, `time_moved.json` and
each profile's `lanes.html` are generated solely from raw SQLite/receipts.
Single-stream operation has no observed cross-stream edges to draw. Internal
decode/MMA/prologue phases are not separately instrumented or claimed measured.
Profiling remains descriptive and separate from the clean timing verdict.
Request bytes, allocation capacity and unmeasured HBM traffic are distinct.

## Cap ledger (prospective, not measured runtime)

23 worker processes = warm1 + clean18 + profile4. Their caps are warm60,
clean18*60=1080, profile4*90=360 seconds. Four separate nsys exports have
4*30=120 seconds; one stdlib analysis has60. Initial two clock commands plus
22 jobs*four before/after clock commands =90*5=450 seconds. Telemetry stop
waits are22*5=110 seconds; operational/copy/startup/final slack280 seconds.
Total **2520 seconds**. There are22 P4 logger processes and90 read-only clock
command processes, no new native compilation. The23 workers include four
nsys-launched Python workers; four nsys profile wrappers are additional processes.
Including entry1, workers23, wrappers4, exports4, analysis1, loggers22 and clock90
gives145 known processes (140 direct children of entry plus entry and4 profile
workers). Any nsys internal helper processes remain inside its declared stage cap.
Stage command receipts retain
actual argv/rc/caps. Raw profiler results stay out of git.

## Local source verification

Use the actual `dev/gpurun`, with OKC_MEM=1G, OKC_NOLOCK=1,
OKC_SKIP_STALE_LOCK_CLEANUP=1, MAX_JOBS=1, and private ignored disk-backed
TMPDIR/TORCH_EXTENSIONS_DIR/CUDA_CACHE_PATH below this directory's `.cache/`.
`test_source.py` exercises real CLI/command/sequence/semantic and profile parsing
with explicitly fabricated process/SQLite/P4 records. All such controls are
SYNTHETIC, not CUDA evidence. `seal.py --packet I1` and `--packet I2` refuse an
existing seal. Code changes after sealing require a new packet identity.
