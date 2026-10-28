# Sliding latency lane — 2026-10-28

Owner: Astra takeover from Sol implementation sub-agent. Only `sliding/` is owned,
plus the explicitly requested append to `h200/next_window/queue.txt`; Git read-only.
No submit/withdraw. Attention checks used by this lane: **0 / 2**.

## Status

**Current:** phase 0 is MEASURED (0276); all original candidate modules built on
the judge toolchain (0286), but 0287 failed the baseline precheck and produced
**no valid abstat verdict**. The capture-check fix is prepared; five next-window
jobs are appended. `ready` has now had a source/primary-spec protocol review;
runtime correctness, performance and sanitizers remain unqualified. Two new
offline candidates (`last`, `fin4`) isolate finalizer choice and output-load
grouping. No frozen improvement or new check id. Base hard3 md5
`8c222e4322b21dd8276caeada0aea432`; source and Apache attribution retained.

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
