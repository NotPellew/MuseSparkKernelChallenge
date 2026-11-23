# BF16 I2 regression / I1 prepare failure: bounded learning

Task date 2026-11-01. Source/data-only analysis; no new timing packet, original
module/native/compiler/GPU/remote/ops/queue/git/child execution. Existing source,
seals, raw packets and caches preserved. No full-batch receipt re-adjudication.

TRIED — I2 actual parser-v4 **GROSS_GRAPH_REGRESSION** preserved. MEASURED accepted
A/B .969949773280747 CI [.9564549153258677,.9836350335100088], A/A1.0022606487756796
CI [.9969328565353295,1.0076169137160418],24 recorded passing checks/arm. New stdlib
extraction verifies all164104 profile event rows against four raw SQLite traces,
including durations, signed gaps and launch-end queue proxies. MEASURED complete
operation6.495041870117188→6.821550964355469us; flush delta+.003099121094us is
separate and outside clean graph event timing. No CPU/GPU/profile/clean overlap sum.
Actual E1004, payload12582912B both, sidecar524288B vs20404B; logical metadata
requests524288B vs36784B. Source-verified query2=60000 means60regs/local0 both;
query1=4 possible blocks/SM, dynamic shared4096B both. Physical HBM, achieved
occupancy and causal stalls remain UNPROVEN. Source hypotheses: prefix-dependent
loads/two broadcasts/bounds overhead, or physical savings smaller than logical
requests imply. No instruction-level causal claim.

DO-NOT-RETRY — close this exact compact-prefix implementation/fixture as a loss;
no better draw, old INVALID analyzer rescue or production promotion. REVISIT only
the distinct lossless one-word begin/count descriptor:18+6bits cover the full
G4096/count32 capacity;234 bounded edge roundtrips pass as SOURCE arithmetic.
New request/dependency path is not implemented or timed. A future new matched
complete-operation falsifier can assess practical benefit, not uniquely prove
shuffle-stall causality. No release is commissioned.

TRIED — I1 original full natural BOARD prepare ran once, MEASURED303.6648007629999s
and **INVALID at unchanged300s admission**; no postfailure contact/resolved family.
Worker480/host600 bounds did not extend admission. Compiler-exec count UNKNOWN.
All38 loader calls returned;76 records have ordering but no timestamps. Fetched
returned artifact hashes match all38 receipts. Ninja38C++/36CUDA-rule/38link tasks
are ccache-facing task records, not compiler counts. Per-build intervals are not
summed across overlapping four-worker inner prepare. Log ours156s/v18_107s/prep304s
plus source timers leave39.6648–41.6648s unassigned under rounding/clock assumptions;
module setup/clone/observer/screen costs are possibilities, not measured causes.
Even lower rounded ours+v18=262s already exceeds natural adoption deadline260s.
All27 preset entries log prepare-deadline skips; accepted inner v12_o1 metadata
does not establish outer adoption. Current BOARD compressedMMA differs raw I1
control; old diagnostic3.326x is not production gain.

DO-NOT-RETRY — no old continuation, cap extension, pruning or forced winner.
ONE proposed next falsifier: new fresh-process full natural prepare/contact,
same source/seed/observers/all plans and natural220/260/admission300 gates, against
a prospectively pinned pre-existing compatible **build-only** cache. It tests
cache-conditioned admission and natural selection, not cold viability or speed.
Cache/platform/path/version/invalidation/native identities and safe immutable
snapshot/overlay recipe remain prerequisites; existing fetched files are not a
complete reusable recipe. No cache copies or runtime packet made here. Missing
actual compiler instrumentation stays UNKNOWN; failed admission or NOT_SELECTED
must stop the new contact, without retry. Full BOARD A/B remains premature.

Evidence, reports, raw/authority input hashes and artifact seals:

- `dev/research/problem_owners_2026-10-31/bf16/i2_regression_analysis_v1/REPORT.md`
  with RESULTS.json, per-process role/API/interval CSVs, INPUTS.json, SEAL.json.
- `dev/research/problem_owners_2026-10-31/bf16/i1_prepare_failure_analysis_v1/REPORT.md`
  with RESULTS.json, complete loader sequence/pairs, Ninja task/build CSVs,
  source timers, bounded cache inventory, INPUTS.json, SEAL.json.

Both use actual dev/gpurun1GiB/MAX_JOBS1/CPU+stale opt-outs/private ignored
disk caches, HOME unchanged. Local1/cap3 and remote I4actual2 counters unchanged;
future I1/I3 compiler executions UNKNOWN. No hardware-readiness/serving claim.
