# Sliding latency lane — 2026-10-28

Owner: Kimi implementation takeover from Astra/Sol. Only `sliding/` is owned;
Git read-only. No submit/withdraw. Attention checks used by this lane: **0 / 2**.

## Status

**Current:** no candidate met the REAL WIN/no-per-shape-REAL-LOSS gate, so hard3
remains the best file. Final measured outcomes and raw evidence are below,
ending with jobs 0362/0363. **Frozen md5: none. Check id: none.** Base hard3
md5 `8c222e4322b21dd8276caeada0aea432`; source and Apache attribution retained.
All lane background waits are complete. Full soak/sanitizer gates were not run
for candidates that failed the performance gate.

**MEASURED (source inspection)**: hard3 already has `OKC_IDXFIRST=1`, issues historical KV before Q norm/RoPE, and `OKC_STN=3` (per-request ring). See original hard3 lines 327, 634, 2476–2538. The report's early-issue suggestion is already present in this implementation; it is not an unimplemented fix. Q8 batch32 already selects 4 splits/request (128 CTAs) in `_TUNED`.

Phase instrumentation uses existing phase sites plus narrower marks. `phase.py` reports both instrumented and uninstrumented times, same-CTA clock64 deltas, CTA-start skew via globaltimer, and last-finishing-CTA intervals. Its phase times are diagnostic and cannot be subtracted directly from the uninstrumented intercept. First-tile residual wait is after Q setup, **not** total cold KV service latency. Final output interval includes normalization, sigmoid, workspace reset, and stores; it does not isolate DRAM store completion.

## Fence / progress constraints

Keep every hard3 fence. No fence optimization proposed. `NP_READ_PROXY_FENCE` decision in `dev/kb/infra.md` read; no new read-only bulk-refill site introduced. No cooperative-launch K3 change (known loss); no page-table hoist from rejected W2. Existing hard3 per-request grid wait remains subject to its residency guard and upstream review limitations.

## Gates required

Phase 0 measurement first, then candidate construction. >=5 independent paired cold-L2 graph blocks plus separately built A/A, abstat verdict; no per-shape REAL LOSS; synccheck and memcheck (report existing upstream issues explicitly), >=2000 changing-input replays, nearby shapes, at most two `okc check` runs. No claimed estimate becomes a measured result without evidence.

## Live jobs / prepared tools (07:16 UTC)

- H200 phase job **0276-sol-att-phase** queued (exclusive, 20m). Block with `bash h200/remote_dev.sh wait --host okc-h200p 0276-sol-att-phase --timeout 3600`. Fetch `problems/attention_decode/sliding/results/phase.json` after success.
- `ab.py`: >=5 independent blocks, 512 MiB cold-L2 read + 300 us gate, separately compiled A/A, alternating side and mode order, fresh seeds per block, abstat on shape and actual six load-time sums. Optional nearby timings. No timing results yet.
- `gate.py`: eager and graph reference gates; sliding sanitizer cases; >=2000 changing-QKV replays per scored sliding shape against four reference-approved base states; new cache bytes checked every replay. This is stronger than upstream fixed-input `vj_soak.py`.
- **MEASURED local compiler limitation**: CUDA 13.4 device compilation/ptxas ran, but full extension build fails in nvcc-translated PyTorch `List_inl.h` under local GCC 15. Logs `compile_phase.log`, `compile_phase_retry.log`; `-Wno-template-body` does not repair instantiation. Not a successful full compile. No local GPU timing/correctness claim.
- VM cap status at 07:16 UTC: 7.26 h of 8 h (MEASURED, `vmctl.sh status`). If `devbox_ensure` returns 3, append jobs to next-window queue and proceed offline; no forced start.

**MEASURED local device-only compile**: `device_compile_phase_retry.log`, CUDA 13.4 `nvcc -arch=sm_90a --cubin`, all 20 kernel instances compiled with no spills reported. Full PyTorch host build is still unverified locally. The extraction strips only Torch/ATen host includes and host launch/binding code; explicit instantiations preserve `__grid_constant__`.

## Phase 0 — MEASURED, H200 job 0276 (07:17:54–07:19:33 UTC, rc 0)

Raw evidence: `results/phase_job0276.json` (25 gated, cold-L2 replays per shape; six reference passes). Times below are µs. Phase intervals are the median of the last-finishing CTA's stamps across replays; medians need not sum exactly. Instrumentation changes scheduling and is **not** an additive decomposition of the fitted intercept.

| B / q | uninstrumented net | probe overhead | CTA start skew | first-KV residual wait | Q norm/RoPE/pack | request wait/detect | finalize + output/reset |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 / 1 | 4.576 | 0.192 | 0.128 | 0.128 | 0.224 | 0.896 | 0.576 |
| 1 / 8 | 6.560 | 0.256 | 0.160 | 0.032 | 0.608 | 1.600 | 0.800 |
| 16 / 1 | 8.160 | 0.448 | 0.256 | 0.512 | 0.256 | 1.312 | 0.800 |
| 16 / 8 | 11.456 | 0.832 | 0.160 | 0.128 | 0.672 | 1.472 | 1.120 |
| 32 / 1 | 9.792 | 0.768 | 0.256 | 0.192 | 0.256 | 1.152 | 0.704 |
| 32 / 8 | 14.432 | 1.568 | 0.160 | 0.128 | 0.672 | 1.472 | 1.440 |

Other MEASURED critical-path ranges across these six shapes: entry→segment 0.288–0.512; page/raw issue 0.256–0.736; page wait/barrier 0.064–0.224; initial KV issue 0.160–1.056; raw-Q residual 0.032–0.064; RoPE table 0.096–0.160; new-KV norm/store 0.032–0.096; patch 0.032–0.096; consumer setup 0.032–0.128; first tile compute 0.512–0.992; remaining tiles/drain 0.032–7.072; partial reduction issue 0.224–0.928; partial publication barrier 0–0.064; final CTA sync 0.064–0.160. Clock64 values and per-CTA distributions retained in raw JSON.

**Boundary:** the probe measures store issue and CTA completion, not DRAM output-store completion. It measures CTA-start spread, not the host launch-to-first-CTA latency. The instrumented event net minus device span leaves an unattributed event/launch/tail residual; it is not a pure launch measurement. The cold first-tile service overlaps Q setup, so its residual is not its total load latency. The earlier commentary's “~0.1–0.3 µs” omitted b16/q1's 0.512 µs critical CTA; the table above is authoritative.

**CLAIMED followups suggested by these data:** deeper ring + one physical CTA/SM may cut the repeated tile chain on many-request shapes; distributed publication flags may cut the atomic request-counter tail. Neither is a measured improvement yet.

## Phase 1 candidates (UNTESTED)

- `cand_ring4.py`, `cand_ring6.py`: sliding module with stages 4/6, >=116 KiB dynamic smem (one physical CTA/SM on H200), split count floor(SMs/requests), last-CTA finalize. Resource-based dispatch only when 8 <= request/KV-pairs <= SMs/4, to avoid underfilled waves at large batches. All other shapes use original CUDA with original flags. No new in-grid waits.
- `cand_ready.py`: per-split release flags in unused `ws_cnt[4096:8192]`; designated split 0 acquires every active split's flag, CTA-syncs, finalizes FP32 workspace and clears flags. Active splits only (empty splits never signal). Host sets `p.resident=-1` only after checking occupancy and only on a **cooperative launch**. Fallback uses original finalization if grid cannot be resident. Full-layer module compiles the new device branch out. Every original fence stays. No async-proxy flag/workspace access; generic red→CTA barrier→release flag→acquire loads→CTA barrier→generic finalize. This new protocol requires independent review before any freeze.

All are standalone copies with retained Apache-2.0 license and attribution. `make_candidates.py` regenerates them from pinned hard3. No precision changes. Nothing frozen. No check consumed.

## Queued experiments (07:29 UTC)

- `0286-sol-att-build` CPU lane: warm default and sliding modules under judge CUDA 13.0; no kernel launches.
- `0287-sol-att-ab` exclusive: initial 32-replay screen then **all three** candidates each get five independent blocks + five A/A blocks (24 reps, six scored sliding shapes). Verdicts in `results/ab_{ring4,ring6,ready}/verdict.json`. Screen is never an adoption verdict. The initial geomean is over six sliding shapes, not the attention board's six load sums.
- `0289-sol-att-gate` exclusive: only selects an initial REAL WIN with no per-shape REAL LOSS; then full scored + nearby five-block A/A, reference tests, >=2000 changing-input replays per scored sliding shape, synccheck and memcheck on changed sliding routes. Full-score load sums in `results/full_<winner>/load_verdict.json`. Does not freeze or run `okc check` automatically.
- **MEASURED local device-only compile**, `device_compile_flags.log`: ring4, ring6, ready compile with each candidate's actual `_LAB_FLAGS` (CUDA 13.4, sm_90a). This supersedes the earlier default-flags device compile. Local full host-extension build remains blocked by GCC15/PyTorch incompatibility. None of these local results is a judge-toolchain result.

Unattributed instrumented event net minus device-span residual (µs), in table order: 0.640, 0.544, 0.928, 0.864, 0.960, 0.928. Includes event/launch/tail effects; **not** a pure launch-cost measurement.

**MEASURED judge-toolchain build**: `0286-sol-att-build` rc 0, 07:27:59–07:33:11 UTC. `BUILD_OK base`, `BUILD_OK ring4`, `BUILD_OK ring6`, `BUILD_OK ready`; both default and dedicated sliding modules compiled/loaded in the H200 judge image. This is compile evidence, not execution evidence. Independent review boundaries and protocol argument are in `PROTOCOL.md`.

`0291-sol-att-small` queued before cap: if ready has a small-grid per-shape REAL WIN but fails the all-shape no-regression gate, it generates `cand_small_ready.py` from the measured result, restricting the flagged q_len family to fewer than eight request/KV-pairs. It then runs a fresh five-block full-scored+nearby A/A, reference, changing-input soak and sanitizers. This script prints `SMALL_READY_NO_QUALIFIED_SMALL_GRID` without creating a candidate if the evidence does not support that next experiment. The restricted route's results cannot be inferred from the parent experiment. Nearby cases now include batches 4 and 7, long sliding context, page 64, edge data and scales; sanitizer includes batch4 q1/q8 to exercise the cooperative flag protocol even if instrumentation reduces occupancy.

## Invalid initial A/B batch — harness correction (MEASURED, job 0287)

`0287` ran 07:52:38–07:52:50 UTC. It failed **baseline correctness before timing** for all three experiments (relative L2 1.0). Root cause (source verified): `replica_core.capture` returns an unexecuted capture output; `ab.py` and `screen.py` omitted the first graph replay before reference checking. Both drivers now explicitly replay + synchronize before checking. This was a lab driver defect, not candidate evidence. **No abstat verdict exists from 0287.** Full log saved as `results/job0287.log`. Phase 0 is unaffected: it replays during timing and explicitly replays before its final reference check.

`0289` and `0291` had no qualified input results and performed no gates / specialization. They are superseded by the retry pipeline. No judge checks consumed.

## Astra takeover — 2026-10-28, offline continuation

### Retrieved results / verdicts

**MEASURED:** re-read remote logs for 0286 and 0287 with `--tail 0`, saved as
`results/job0286.log` and `results/job0287.log`, and fetched the remote results
directory back into this lane. 0286 has all four `BUILD_OK` markers. 0287 has
baseline relative-L2 1.0 before any timing for ring4, ring6 and ready. Thus their
verdict is **INVALID EXPERIMENT / NO VERDICT**, not NOISE, REAL LOSS, or a failed
candidate-correctness result. Remote 0287's rc=0 masked failures because its
batch script caught every error; the repaired batch now returns failure if any
A/B run fails. The missing initial replay was already fixed by Sol; source
inspection confirms both A/B and screen now execute capture before checking it.

No new H200 GPU job was started. The cap instruction remains in force; read-only
`vmctl.sh status` reported RUNNING / started-today 7.97 h / cap 8 h at takeover.
No forced start, `okc check`, submit or withdraw was attempted.

### Reviewed and prepared candidates

`PROTOCOL.md` contains the new owner's complete ready review against CUDA 13.0 /
PTX 9.0. **MEASURED source/spec inspection:** no new flag-path ordering/progress
defect found for ordered launches. Publication is generic reduction → all-thread
CTA barrier → per-split release → acquire every active split → finalizer CTA
barrier → generic reads/reset. Active splits, speculative restart, flag bounds,
reset lifetime and the actual cooperative launch were traced. This is **not** a
hardware correctness pass or a freeze. No original fences changed.

**MEASURED source finding:** q8 baseline uses distributed cooperative finalization,
whereas ready chooses one designated CTA. `ready` therefore changes two mechanisms.
The new controls are:

| candidate | change | current md5 (UNFROZEN) | validation |
|---|---|---|---|
| `cand_last.py` | Original last-arriver counter/finalizer on sliding noncluster paths; original split plan | `5ef6033615bea59336442c94dda13e46` | CPU source/route checks only; CUDA body identical to hard3 |
| `cand_fin4.py` | Same route as last; sliding `fin_nc1` issues four independent output-load passes together instead of two | `a9a0ee3ca1fba1e9272fa5b50978a424` | Local CUDA 13.4 device-only compilation, 20 instances, no spills reported |

**CLAIMED mechanism:** `last` may avoid the measured distributed request-wait tail;
`fin4` may shorten serial workspace/gate load rounds in the measured finalize
interval. Either may lose through reduced epilogue parallelism, register pressure
or code placement. Neither gain is measured. `fin4_vs_last` will distinguish
load grouping from the finalizer selection. Ring4/ring6/ready bytes are unchanged:
`d6fd103154851a95039049e9d7031f8f`, `aa3b051108032f62f9c3877697158251`,
`789c32a7c6cda4f54a42341da6e24250`, respectively.

Compile evidence: `device_compile_followup.log` and
`results/device_compile_followup/cand_fin4/device.cu`. This does not establish a
CUDA 13.0 full host build, timing, or GPU correctness. `make_candidates.py`
regenerates all five candidates; `DIFF_last.patch` / `DIFF_fin4.patch` expose the
new changes. Full-layer dispatch remains on each candidate's original module.

### Harness and offline validation

- `ab.py` supports `--base-file` for the fin4-vs-last control, with separately
  named/built A/A copies. It invalidates old derived verdicts before rerunning,
  and checks candidate/base hashes before and after the block series.
- `qualify.py` rejects stale-source or incomplete A/B evidence. The gate now
  requires an actual six-load-sum REAL WIN and no scored/nearby REAL LOSS before
  proceeding to correctness/soak/sanitizers. The conditional small-ready path
  uses the same checks. All gate scripts still require human/owner review before
  any freeze/check; none calls the judge.
- `gate.py` additionally checks cleared flag storage on every changing-input
  replay and tests short requests with padded page-table metadata, forcing the
  speculative-length restart and empty trailing splits. These GPU additions are
  PREPARED, not executed.
- **MEASURED CPU checks:** `offline_validate.py` passed the pinned base hash,
  Apache header and all 36 original fence statement lines in their exact order;
  active-split/bounds enumeration; finalizer row coverage; and rejection of stale
  evidence, nearby/load regressions and load NOISE. Evidence:
  `results/offline_validation.log`, `results/offline_manifest.json`. Python and
  shell syntax checks passed. No GPU conclusion follows from these checks.

### Next-window queue (appended, not live job ids)

Authoritative state: `h200/next_window/queue.txt`; copied entries in
`NEXT_WINDOW_QUEUE.txt`. Five idempotently appended labels, each <=20 min:

1. `astra-att-build2` (CPU): judge-image modules for all candidates, including last/fin4.
2. `astra-att-ab2` (exclusive): corrected five-block + A/A ring4/ring6/ready trials.
3. `astra-att-followup` (exclusive): five-block + A/A last/base, fin4/base and fin4/last.
4. `astra-att-gate2` (exclusive): eligible best candidate's full/nearby block trial,
   load-sum gate, references, 2000 changing-input replays per shape, sanitizers.
5. `astra-att-small2` (exclusive): only creates/tests restricted ready if its actual
   block evidence qualifies the small-grid specialization.

Sync entries name individual lane files; they do not sync the repository or stale
local result directories. Do not duplicate these jobs when the next window opens.
After results arrive, inspect every shape and load CI, hash-match source, verify
all runtime gates, then spend at most the two remaining attention checks on a
qualified candidate. **Frozen md5: none. Check id: none.**

## Box resumed — 2026-10-28 08:41 UTC

Orchestrator lifted the cap for this session and authorized direct batched queueing
of follow-up work. The five entries are now real FIFO jobs: **0309** build,
**0310** corrected initial A/B, **0311** last/fin4 controls, **0312** winner gates,
**0313** conditional small-ready. Blocking `remote_dev.sh wait --timeout 7200`
processes are active for all five; their receipts go to `results/job03xx.log`.
Do not enqueue duplicates. Original candidate bytes remain unchanged while jobs
run. No new check has been consumed; no candidate is frozen.

## Kimi implementation takeover — 2026-10-28 08:50 UTC

Read this handoff, `PROTOCOL.md`, `dev/kb/infra.md`, the attention roofline
sections 4–6, and the primary CUDA 13.0 release/acquire and cooperative-launch
documentation. Re-checked the ready source's publication chain, active-split
calculation, flag bounds/reset, other `resident` uses, actual selected-kernel
occupancy query, and cooperative launch. **MEASURED source/primary-spec review:
no new cross-CTA ordering or progress defect found; runtime remains UNTESTED.**
No candidate bytes changed, no new jobs queued, no judge check consumed.

**MEASURED job state:** 0309 finished rc 0 with `BUILD_OK` for base, ring4,
ring6, ready, last and fin4. At 08:48 UTC, 0310–0313 remained FIFO-queued behind
12 unrelated exclusive jobs. Attached fresh blocking waits to the existing ids;
no duplicate experiments. Local queue inspection is not a performance verdict.

### Prepared, unqueued latency controls (09:07 UTC)

`make_latency.py` generates two standalone controls from pinned hard3, both with
the original split counts and finalizer plan on noncluster sliding routes:

- `cand_gatepre.py`, md5 `06c778feea9ede8b7ceceb2d502509f5`: split 0 issues one
  `prefetch.global.L2` per gate row after historical KV/Q setup and before the
  tile loop. The pattern follows the existing C1 gate prefetch; no data or
  precision operation changes. **CLAIMED mechanism:** hide finalizer gate-load
  latency. Full layers and cluster routes retain the original module.
- `cand_finwarm.py`, md5 `7eb812ce9be863d5044b1162e6654bd2`: enables the
  existing `OKC_FINWARM` dry finalizer call in the dedicated sliding module.
  **CLAIMED mechanism:** overlap cold finalizer instruction/data access with the
  tile chain. It may instead add too much prologue work. Cooperative routes are
  unchanged by the existing guard. **OPEN protocol concern:** the dry call still
  performs ordinary workspace loads; another CTA may already be issuing its FP32
  reductions to those addresses. Do not queue/freeze this variant unless that
  potentially racing read is removed or justified; compile success does not
  settle it.

**MEASURED offline only:** CUDA 13.4 sm_90a device-only compilation succeeded
for all 20 instances of each file with zero reported spill loads/stores
(`device_compile_latency.log`). `offline_validate.py` passed the pinned source,
Apache header and exact 36 original fence statement sequence for all eight
candidates (`results/offline_manifest.json`). Neither file is queued, GPU-tested,
or frozen; the five original candidate md5s remain unchanged. No check consumed.

## Job 0310 verdicts — MEASURED 09:21 UTC

The corrected capture/replay precheck passed for every A/B block. Five
independent A/B blocks and five separately built A/A blocks, 24 cold-L2 gated
replays per shape, give the following B/A results (A/A band in parentheses):

| candidate | six-shape geomean [95% CI] | verdict | per-shape ratios in b1q1, b1q8, b16q1, b16q8, b32q1, b32q8 order |
|---|---|---|---|
| ring4 | 1.06661 [1.05684, 1.07647] (±1.85%) | **REAL LOSS** | 0.99882 N, 1.00404 N, 1.04626 L, 1.11050 L, 1.13728 L, 1.11112 L |
| ring6 | 1.09011 [1.07829, 1.10206] (±1.62%) | **REAL LOSS** | 0.99677 N, 0.99993 N, 1.08920 L, 1.13448 L, 1.21012 L, 1.12597 L |
| ready | 1.13372 [1.11573, 1.15199] (±1.44%) | **REAL LOSS** | 1.07966 L, 1.23276 L, 1.13962 L, 1.11085 L, 1.12417 L, 1.12102 L |

N = NOISE, L = REAL LOSS. Raw hash-bound evidence is in
`results/ab_{ring4,ring6,ready}/{ab,verdict}.json`; full remote log is
`results/job0310.log`. The deeper-ring/one-CTA placement and the distributed
flag finalizer are therefore rejected on scored shapes, not merely unqualified.
Ready has no small-grid REAL WIN, so `batch_small_ready.sh` must not specialize
it. Neither candidate proceeds to gates or `okc check`. No frozen improvement.

## Jobs 0311–0313 verdicts — MEASURED 09:24 UTC

Five A/B + five A/A blocks again passed all capture/reference checks:

| experiment | geomean [95% CI] | verdict | interpretation |
|---|---|---|---|
| last / base | 1.04747 [1.03260, 1.06256] | **REAL LOSS** | q8 b1/b16/b32 = 1.17817/1.08684/1.07575, all REAL LOSS; q1 all NOISE |
| fin4 / base | 1.04529 [1.03288, 1.05784] | **REAL LOSS** | q8 all REAL LOSS; b16q1 also REAL LOSS; other q1 NOISE |
| fin4 / last | 0.98386 [0.96711, 1.00090] | **NOISE overall** | q8 b1/b16/b32 = 0.96951/0.96503/0.98237, each REAL WIN; q1 NOISE, no regressions |

Thus four-pass output-load grouping is a real improvement **within the losing
last-CTA finalizer**, but does not recover the baseline's distributed q8
finalization. No q1-only specialization has a REAL WIN. Do not combine last or
ready with gatepre/fin4. Raw evidence: `results/ab_{last,fin4}/`,
`results/fin4_vs_last/`, and `results/job0311.log`.

Job 0312 printed `GATE_NO_STATISTICALLY_QUALIFIED_CANDIDATE`; job 0313 printed
`SMALL_READY_NO_QUALIFIED_SMALL_GRID`. Neither ran full/nearby gates,
references, soak, or sanitizers. Full logs saved. No check consumed, no freeze.

### Next batch (09:27 UTC)

`cand_gatepre.py` (md5 above) is the only newly queued control. Judge-image CPU
build job **0331-kimi-att-gatepre-build** and exclusive five-block + A/A job
**0332-kimi-att-gatepre-ab** were queued after `devbox_ensure` and a scoped
sync. Its sm_90a SASS contains `CCTL.E.PF2`, confirming the prefetch was not
compiled away. Job 0331 finished rc 0 with `BUILD_OK gatepre` at 09:29 UTC.
**MEASURED source correction (09:31):** hard3 already issues the same gate-row
prefetch at original lines 2455–2459. The queued candidate is therefore a
**second, later prefetch / placement experiment**, not first-time gate
prefetching; its verdict must be interpreted that way. `batch_gate.sh` now
accepts an explicit already-qualified name; no gates run automatically for this
candidate. `finwarm` remains unqueued for its workspace-read protocol concern.
`cand_last_gatepre.py` was compile-tested locally but is not queued because
last is a measured loss.

### Distributed q8 barrier batch (09:44 UTC; final protocol 10:02)

The measured ready/last q8 losses motivated preserving distributed output while
removing the hot request counter. Current standalone candidates:

- `cand_dist8.py`, md5 `0ed0e3368723af1a24c0c5e01c5b2c0b`: nonflat sliding
  cooperative q8 grids use 64-bit sense flags and distributed output, capped at
  2048 total split flags. Split 0 advances epoch only after fan-in proves all
  active CTAs read the old value. Legacy parity counters are cleared for
  fallback safety.
- `cand_dist8s.py`, md5 `c506c39b055e4d5925dbc878ad4967a2`: same, but only up
  to 16 splits/request; b1's 33-split request retains the original barrier to
  avoid quadratic fan-in. q1 is original in both.

Each aligned flag is `(bp << 32) | (epoch+1)`. A remapped flag from another
request/layout has the wrong high word; a stale same-request flag has the wrong
epoch. No host layout state, reset operation, or capture-order assumption is
needed. `PROTOCOL.md` records the release/acquire, active-set, epoch, storage,
fallback and forward-progress review. The path relies on hard3's existing
all-resident guard, not a new cooperative API launch. **CLAIMED mechanism:**
reduce request wait/detect without ready's serialized output or a reset tail.
It may lose through `nact^2` flag loads.

**Pre-A/B corrections:** jobs **0337 and 0339 were both cancelled while queued;
neither ran**. Jobs 0336/0338 were compile-only and are superseded as full-file
build evidence. The final 64-bit protocol supersedes the earlier 32-bit and
host-invalidation versions. No dist8 GPU execution has occurred.

**MEASURED offline only:** all 20 final instances of each compile on CUDA 13.4
sm_90a with zero reported spills (`device_compile_dist8.log`). Provenance and
all 36 original fence lines pass. `gate.py` decodes the 64-bit value and checks
every active flag on every sense-route soak replay, with parity counters clear;
original-barrier and >2048-flag routes are excluded. Its multi-shape reference
sequence exercises layout transitions. Runtime tests are PREPARED. Final build
**0349-kimi-att-dist8c-build** and A/B **0350-kimi-att-dist8c-ab** were queued
at 10:02 UTC after `devbox_ensure` and scoped sync. No full gates, judge check,
or freeze yet.

### Gate-prefetch verdict / final dist8 build (10:07 UTC)

**MEASURED job 0332:** the second, later gate prefetch is **NOISE**, geomean
0.99757 [0.98548, 1.00981], A/A band ±1.32%. Per-shape b1q1/b1q8/b16q1/
b16q8/b32q1/b32q8 = 0.98820/1.00170/0.97939/1.00358/1.00033/1.01259,
all NOISE, no REAL LOSS. Five A/B + five A/A blocks and all reference checks
passed (`results/ab_gatepre/`, `results/job0332.log`). It does not qualify for
full gates or combination. The placement hypothesis is not a measured win.

**MEASURED job 0349:** final 64-bit dist8/dist8s judge-image build rc 0,
`BUILD_OK` for both. A/B 0350 remains pending. `gate.py` now also captures the
three scored q8 graphs and interleaves 12 replays across their layouts, checking
reference outputs and decoded flag state; this is PREPARED, not yet run.

### Job 0350 verdict / stage-only next batch (10:20 UTC)

Five A/B + five A/A blocks passed all capture/reference checks. **MEASURED:**

- `dist8`: geomean 1.01543 [1.00144, 1.02961], **NOISE overall**, but b1q8
  1.05168 and b16q8 1.02167 are **REAL LOSS**. Other q8 b32 = 1.00850 NOISE;
  all q1 NOISE. A/A band ±1.91%.
- `dist8s`: geomean 1.00386 [0.99042, 1.01748], **NOISE overall**, but b16q8
  1.02876 is **REAL LOSS**. b1q8 1.00163 and b32q8 1.01268 NOISE; all q1
  NOISE. A/A band ±1.69%.

Thus distributed flag fan-in costs more than it saves on the cooperative q8
barrier, including the <=16-split route. Neither qualifies for gates or a
judge check. Raw evidence: `results/ab_{dist8,dist8s}/`, `results/job0350.log`.
No runtime correctness failure was reported by the A/B prechecks; full
sanitizers/soak were not run because the performance gate failed.

`make_stage.py` now isolates ring depth from the ring4/ring6 split+placement
loss. `cand_st4.py` md5 `8f75f514acd33510333b20ab612595fe` and `cand_st6.py`
md5 `24c376c39e2a15ccc16ef5ba49693a2d` use STN=4/6 with hard3's original split
plan and no forced one-CTA smem floor. All 20 instances of each compile with
zero reported spills; original fences and Apache header pass. `batch_stage.sh`
will run five A/B + A/A blocks for both. These are UNTESTED, not wins. Judge
build **0362-kimi-att-stage-build** and A/B **0363-kimi-att-stage-ab** were
queued at 10:23 UTC after `devbox_ensure` and scoped sync.

## Final outcome — MEASURED 10:43 UTC

Job 0362 built st4/st6 successfully on the judge toolchain. Job 0363 completed
five A/B + five A/A blocks with all reference prechecks passing:

| candidate | geomean [95% CI] | verdict | per-shape REAL LOSS |
|---|---|---|---|
| st4 | 1.01851 [1.01028, 1.02681] | **REAL LOSS** | b16q8 1.04623, b32q1 1.01879, b32q8 1.04911 |
| st6 | 1.02855 [1.01186, 1.04552] | **REAL LOSS** | b16q8 1.05292, b32q1 1.04621, b32q8 1.06775 |

Other shapes were NOISE. A/A bands were ±1.70%/±1.64%. Raw evidence:
`results/ab_{st4,st6}/` and `results/job0363.log`. Deeper stages lose even with
hard3's original split plan; the ring hypothesis is rejected both combined and
isolated. Neither proceeds to full gates.

**Lane summary:** ring4/ring6/ready/last/fin4 are REAL LOSS; st4/st6 are REAL
LOSS; dist8/dist8s have per-shape REAL LOSS; the second gate prefetch is NOISE
with no qualifying win. `fin4_vs_last` proves q8 load grouping helps within the
last-CTA route, but that route itself loses to hard3. No measured fixed-latency
improvement was found. **No frozen file, no frozen md5, no `okc check`, no
submit/withdraw. Attention checks remain 0 / 2.**

Open problems for a future owner:

- Fixed q1/q8 latency remains at hard3's phase-0 levels. A new mechanism must
  beat hard3, not merely the rejected last/ready routes.
- Distributed q8 output is essential; last and ready lose by serializing it.
  Distributed flag fan-in also loses, so flag count/reset elimination alone is
  not enough.
- `finwarm` remains unqueued because its dry finalizer performs potentially
  racing workspace reads. Do not run it without resolving that protocol issue.
- The sense-aware and interleaved-shape gates are prepared but unexecuted for
  dist8 because its performance failed. Its 64-bit source protocol review must
  not be mistaken for a hardware correctness or performance pass.
- Existing hard3 residency-guard limitations and every original fence remain
  unchanged. No precision changes were made anywhere in this lane.

Local final checks: `git diff --check`, Python compilation, shell syntax,
source hashes, Apache header, and all 36 original fence statement lines pass.
All lane background tasks are complete.
