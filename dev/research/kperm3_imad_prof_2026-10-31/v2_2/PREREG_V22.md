# KPIP v2.2 reduced raw-counter first attempt

Prospective correction BEFORE any KPIP GPU data. READY FOR INDEPENDENT REVIEW ONLY, not self-certified or an H200 release. Old v1/v2/v2_1/parallel collector and their seals remain immutable. Root owns operation; fixtures are diagnostic only and cannot become candidates/checks/submits.

## Question, population and interpretation

Collect an attributed whole-MoE raw-counter bundle for exactly B_rnx4w_kperm3, B_L5wF and B_L6F, at scored indices3,5,11 (T16,T32,T256),3profiled eager launches per shape and arm. All3arms/shapes/launches mandatory. T16 is included, not a new bs16 add-on.2warm calls per shape are marked warm/unchecked, never part of the profiled population. Prepare/path prechecks and fresh-input/post-profile checks unchanged in precision. All9profiled outputs plus newK/V and historical metadata are individually checked by the official reference semantics. No stale later input or last-only replacement is allowed.

Success label RAW_COLLECTED means ONLY safely completed attributed raw collection with these identity/correctness checks. It supports no speed, preference, promotion/parking, mechanism absence/closure, or internal-stage causal inference. ncu durations, ratios, clock spread, per-pipe percentages and PC sample classes are descriptive. Whole-kernel instruction-count differences do not isolate the KPERM stage. KPERM user's correct expert+layer A/B+A/A -> separate timeline -> repeated-scale-work C sequence remains separate and unreplaced.

## Frozen acquisition and data integrity

- Shape/launch/flush/seed/arm source pins from canonical v2 are unchanged:3,5,11;3launches;512MiB read-only flush; timed4242+idx/fresh9100+idx/post9300+idx. No optionalAcontext arm in this release. Entry requires/sets KPIP_REDUCED=1 and refuses any conflicting override BEFORE Python/import/output creation.
- Single1800s attempt, collection clamped to+1600s;200s finalization reserve retains upstream caps(P4=20s, analyzer120s, twoSMIstamps15seach, final30s). Each collection cap480s; exports240/240/120 are clamped to remaining collection window. Caps are fail-stops, not a promise the full worst-case sum fits. No retry/coverage cut/alternate directory after a failure.
- Runtime children use Python-I; source closure checked before launcher import and before/after collection. Tools/Python exact paths and hashes recorded. Built code has runtime mapping path/dev/inode/hash receipts; no fabricated prebuilt binary preimage. Baseline after markerJIT+warm; mid/post mapping changes fail. GPU memory-loaded cubins/PTX are outside mapped.so hashing; marker cubin hash is recorded when exposed. Scope is disclosed in driver receipt, not hidden.
- Profiled-output population, phase ordering, warm roles, check counts, source identity, final input/history facts, mapping identities/main binary binding and absence of mid/final mapping failures are consumed by the analyzer. No arbitrary sample prefix, missing first launch, duplicate cell, foreign kernel, wrong marker/template, malformed/nonfinite counter or unsupported required metric can qualify.
- Required duration/clock/total instruction/cycle/geometry fields are finite positive; per-pipe ALU/FMA counts may legitimately be zero and must be finite nonnegative with units/presence. A missing counter is not zero-filled. Optional unavailable metrics remain UNAVAILABLE; incomplete source-PC attribution remains unavailable rather than invented.
- Relative duration spread>3% and relative clock split>2% are displayed warnings, NOT raw collection acceptance filters. Absolute1830/3201MHz readback is a root precondition on supported steps, not an inferred relative lock. Per-arm P4 is recorded as context; INVALID/INSUFFICIENT P4 cannot support performance claims and does not reject otherwise correct raw counters. Tool failure/timeout still rejects.

## Terminal authority and operational wrapper

analysis.json and verdict.txt are INTERMEDIATE analyzer outputs. Only supervisor verdict.json with terminal=true, job_status.json verdict, VERDICT, last stdout line AND outer job exit status jointly authorize RAW_COLLECTED. End-stamp/seal downgrade rewrites finalJSON toINVALID, retaining intermediate diagnostics labeled analysis_status. Any nonzero/timeout/killed outer status is INVALID even if a positive file exists. Never grep any RAW_COLLECTED substring as acceptance.

Root command after independent approval, inside okc_dev at repo root, exclusive queue, fresh price<$2/GPU-h, supported1830/3201clockreadback and at most1start/hour:

    timeout --signal=TERM --kill-after=5s 1800s env KPIP_V22_SEAL=<reviewed literal MD5SUMS digest> OUT=h200/results/kpip_v22_attempt1 bash dev/research/kperm3_imad_prof_2026-10-31/v2_2/run_prof_v22.sh

OUT must be unused. The root's outer timeout starts BEFORE shell-bootstrap hashing. Queue timeout1860s is an operational backstop, not expanded experiment budget. Parent-owned outer process/cgroup contains this entire invocation, and root requires outerrc0, complete files, matching exact seal and elapsed<=1800s before accepting raw collection. If the supervisor itself is hard-killed, userspace cannot guarantee its own cleanup; outer queue/cgroup must own descendants. Stop VM/fetch after reviewed queue drains, no keepalive or paid idle. No okc check/submit.

## First-contact risks and failure rules

No newversion has run ncu/CUDA or imported a real arm here. Exact live ncu schema/unit spelling, filtered marker/population, fullprepare cost, new cache-clone GPU headroom, binary rehash cost and ncu injection-library timing are unknown. First H200 attempt is fatal on mismatch; preserve raw files as INVALID, no widening/allowlisting/retry after seeing it. Any future contract change is a new prospective version/review. No A/A/nsys/fullJ2 prerequisite is invented for raw-counter acquisition; they are required separately for timing/adoption claims.

## Evidence before hardware

KernelLab driver's unchanged-source25/25CPU boundary checks include real driver main/reference collect under fakeCUDA, first/last output/KV corruptions, history/metadata changes and real mapping dlopen probes. Root binding19/19actual analyzerCLI synthetic controls/negatives, legacy36/36,4oldreject/newdiagnostic cases, actual old/new supervisor fake-tool late-stamp/seal controls and a reduced-mode refusal pass. These are CPU/fake-tool results, not runtime qualification, real counters or statistical power. Full tests/logs are pinned; private ignored runtime caches are excluded. No kernel math or weight packing changed.
