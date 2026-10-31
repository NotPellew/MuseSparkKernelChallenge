# Independent NEW Sol review: J2v2 / alygg77 v3

**Verdict: NEEDS FIX. Shared harness not ready; alygg77 v3 not release-ready. J2 and J2' are not candidate-ready; nothing is hardware-qualified by this review.**

Review recorded **2026-10-31 12:04:26 UTC / 13:04:26 CET**, after `date -u`. Scope: actual v3 release, all previous B1–B3 and S1–S3, with the prior report used as a checklist, not inherited acceptance. Read TASK.md, AGENTS.md, RUN_TEMPLATE.md and relevant infra.md before implementation review. Sole repository write: this report. CPU scratch: `/tmp/review_j2v3_sol_cpu/`; supplied suite scratch: `/tmp/j2v2_selftest.DgW4/`. No git, GPU, SSH, VM, H200, queue, okc, package changes, downloads, installs, external messages or delegation. CPU processes used `CUDA_VISIBLE_DEVICES=""` and bytecode suppression or isolated bytecode paths. Other edits were preserved.

All executed test outcomes below are **MEASURED CPU**, with named evidence. Synthetic durations are fixtures, never GPU timings. Budget/deadline calculations are **CLAIMED arithmetic from source caps**, not measured runtimes. Source observations and deductions are identified separately.

## Release identity and closure

MEASURED: `closure_before.json` and `closure_after.json` in the review scratch record the checks before and after this review.

| Object | MD5 / result |
|---|---|
| `j2v2/MD5SUMS_v3` | `bb8064896cd3baae24575cd79ee9cead`; all **54/54** listed files match |
| `j2v2/PREREG_J2v2_ADDENDUM2.md` | `ee4ce8610d1fd0129ba02ac80db5b817` |
| `alygg77_ab_2026-10-31/v3/manifest_alygg77_v3.json` | `9338d72e4fb41dadc8a17e57059bb12d`; **29** explicit pins and **34** distinct combined pins including arms/expects match |
| alygg77 v3 `MD5SUMS` | all **4/4** files match; wrapper `6f299731112da69110bf307c8b513c31` |
| A / B / AA | `1c7a451ee56156b7d8ca58f37b3cdf97` / `b0efa5047bf805ee423581472309ba7c` / `5febaab3df91a884a819969066130d1b` |
| expect A/AA / B | `1942daade7ba953863ffc81380851cea` / `e4d741f4fe411418377e06616fdbe2ca` |
| stack10-vs-rnx2 v3 TBD manifest | `61774995de6966003f98ce4d66a781f0`; actual `load_manifest` rejects B's TBD hash |
| TASK / AGENTS / RUN_TEMPLATE / infra | `fd60f5fbaca73610af6b7b2d67e581f7` / `2c27b9f874666b07205668f3db11943a` / `b3de84c51ad33acb1b0e9bc77a57e41b` / `03b817a04b63bc3fad045ba0632fa5a3` |
| prior v2 review / author v3 handoff | `54d4b92557e80fc9fd4fdd3b2e937403` / `0d8aff6221307bdaadfdf798032bf5cc` |

Here and below `j2v2/` means `dev/research/portable_jobs_2026-10-31/j2v2/`. `alygg v3/` means `dev/research/alygg77_ab_2026-10-31/v3/`.

The retained `j2v2/MD5SUMS` is v2 HISTORY, not the v3 closure. Its hashes intentionally differ from edited shared sources. The frozen regression copy's MD5SUMS equals that historical file byte-for-byte, and its listed files verify. It is not appropriate to report the old in-place closure as passing now. V3's wrapper names the v3 manifest and full hash explicitly (`alygg v3/box_job_v3.sh:12-15`); that manifest pins the v3 shared code/addenda/expects. No v3 entrypoint depends on the old MD5SUMS for acceptance. Old concrete v2 manifests fail current shared-code pins before GPU work. This is a distinguishable hash-sealed v3 release, rather than permission to execute historical queue lines. Keep the v3 entrypoint explicit after resealing fixes.

## Severity-ranked findings

### F1 — HIGH / BLOCKER — B1: the actual alygg compose reader rejects every completed compose tune

**Locations:** `j2v2/routes.py:72-73`; `problems/decode_layer/ext/alygg77/cand_alygg77_decode.py:12315-12345,13882-13888`; `j2v2/ab_block_r.py:130-147`; `j2v2/nsys_drv.py:73-83`.

The released candidate assigns `st['compose_selection']=[]` and appends a record per token count. The reader calls `.items()` on that populated list. Later prepare wrappers preserve this list. Consequently the real final-state reader raises `AttributeError`, which both drivers turn into a route-family gate failure. A healthy candidate cannot pass the enforced v3 gate. A warm-up with `--gate report` can continue, but cannot make subsequent enforced blocks pass.

**Cheapest proof, MEASURED:** `boundary_proofs.py` extracts the actual candidate's `_policy_variant` and the compose `prepare` at line 12315; only tensor operations, parent preparation and tuner measurements are replaced with CPU recorders. It produces a list with six records; the unchanged `static_receipt` raises `'list' object has no attribute 'items'` (`boundary_proofs.log:1-2`). `actual_aly_entry.py block` and `actual_aly_entry.py nsys` feed that state through the unchanged real `ab_block_r.py` and `nsys_drv.py`, using preloaded CPU-only torch/reference/local_check fakes: both exit **3, zero captures** (`actual_aly_block.log`, `actual_aly_profile.log`, last lines). These are actual harness-boundary tests, not live preparation.

Why the green suite missed it: `testenv/synth.py:31-54` builds a static receipt directly from expectations, never calls the alygg reader, and omits `compose_selection`. The regression fake candidate covers stack10-shaped dispatch, not the real alygg prepare representation.

**Fix:** read/validate the actual list schema, retain tuner diagnostics separately from dispatch identity (F4), and add this extracted-prepare-to-real-reader-to-driver test. Reseal code/addendum/manifest/closure. This routine gate repair needs no new user permission.

### F2 — HIGH / BLOCKER — B3: profile acceptance does not establish the promised cold replay / complete graph-node coverage

**Locations:** `j2v2/nsys_ledger.py:143-181,210-225`; `j2v2/testenv/fake_nsys.py:26-27,116-133`.

The export/stats order is repaired: `abjob.py:366-390` profiles, force-exports sqlite, runs stats on sqlite, then accepts. CSV headers and finite positive totals/instances/central/extreme durations are now checked, as are NVTX ranges, replay counts, stable kernel-node multisets and positive kernel durations. These are real improvements.

Remaining holes:

- Flush association is a count plus a one-sided overlap check. A replay with **no preceding flush** is accepted: `if before` skips it. There is no one-flush-group-per-replay association. Moving every non-graph flush to after all replay kernels, still within its NVTX range, preserves the count and passes actual `accept` (`boundary_proofs.log:15`). Thus the claimed coldflush exclusion/coverage can be fabricated without rejection. The clean producer normally launches flushes in order; this finding concerns the independent evidence boundary.
- Only `CUPTI_ACTIVITY_KIND_KERNEL` contributes graph nodes. Real graph memsets/memcopies are separate activity tables. The supplied real sqlite contains **eight graph-node memsets**, all omitted by `load_sqlite`, while it accepts the fixture's graph coverage (`more_proofs.log:4-6`). The faithful-schema fake instead inserts `[CUDA memset]` into the KERNEL table. It therefore does not test this real activity boundary. Missing/zero memory-operation durations and missing memory nodes cannot be rejected by a parser that never reads them.
- Kernel signatures compare node IDs alone, without operation kind, stream or name. Changing a replay's stream while preserving its node IDs also passes (`boundary_proofs.log:16`). That matters to the promised stream ledger and repeated graph identity; it is not evidence that the actual driver naturally changes streams.

**Cheapest reproduction:** run `boundary_proofs.py` for the synthetic-export mutations and `more_proofs.py` for the supplied real sqlite; neither invokes nsys or a GPU. A zero-duration kernel is correctly rejected by the current parser (`more_proofs.log:7`), so absence/zero must remain failure rather than becoming an unknown-time placeholder.

**Fix:** associate every replay with its preceding identified flush group and assert separation plus coverage; consume graph memory-operation tables with version/schema checks; require complete typed node identities per replay, including stream/name or operation metadata. Preserve unknown role/floor as unknown, while missing activity/duration is INVALID. Add mutations at these actual sqlite boundaries, then reseal.

### F3 — MEDIUM / BLOCKER for the promised independent acceptance — S2/B3: profiler receipt rechecks are weaker than clean-block rechecks

**Locations:** `j2v2/nsys_ledger.py:185-207`; compare `j2v2/abjob_common.py:221-258`; `j2v2/abjob.py:386-392`.

The clean parent now independently checks expect MD5s, both gate-reason lists, finite positive bounded prepare times, prepared and post-state receipts, route traces/static identity and recomputed fingerprints. Failed children are rejected before JSON acceptance (`abjob.py:301-307`). The prior clean-block S2 defect is fixed for the exercised inconsistencies.

The mandatory profile acceptor instead checks the child's `gate_why_after=[]` without re-gating `receipt_after`, converts prepare time to float without a finite/positive check, and permits a missing `route_trace` because `gate_routes(..., trace=None)` skips tracing. Its receipt `iters` is not tied to the expected CLI replay count; `report` later trusts that field (`nsys_ledger.py:382-383`).

**MEASURED actual acceptance mutations:** starting from a valid exported profile fixture, actual `accept` accepts each of: prepare time NaN; prepare time -1; deleted `route_trace` with its fingerprint consistently recomputed; `receipt_after.att_ok=false`; and `iters=1` despite the checked sqlite containing four replays (`boundary_proofs.log:9-14`). No candidate or repository file was changed. A later report may reject the wrong `iters`, but the supposed independent accept stage has already accepted it; the other demonstrated inconsistencies need not fail later.

**Fix:** share the strict finite/positive prepare and post-state validation with the clean parent; require a dictionary trace and complete coverage; validate receipt iteration count and candidate identity against expected arguments. A fingerprint is a consistency hash, not an independent authenticity attestation. Add semantically inconsistent receipt mutations to profile acceptance; don't rely on the producer's scalar PASS.

### F4 — MEDIUM — B1: route fingerprints include tuner noise; allowed-policy and trace checks also have fail-open edges

**Locations:** `j2v2/routes.py:68-73,207-210,228-270,274-290`; `j2v2/abjob.py:319-324,406-408`; `j2v2/PREREG_J2v2_ADDENDUM2.md:17-25`.

The reader includes `compose_selection`, whose actual records contain the measured `us` arrays, in the static object hashed by `fingerprint`. Fixing F1 by merely allowing the list would therefore make ordinary tuner measurement variation change the alleged route fingerprint, even when all selected routes stay identical. MEASURED: changing only one diagnostic tuner duration in an otherwise identical synthetic static object changes the fingerprint; both route gates pass (`boundary_proofs.log:3`). A “one fingerprint per arm” rule over this unnormalized object would incorrectly reject stable routes. Current `route_fp_distinct` cannot reliably be interpreted as policy drift.

There are also independently reproducible coverage weaknesses (`more_proofs.log:1-3`): removing the compose-enabled map still passes through defaults and skips trace-policy checks; a nonempty status-code map with an unrelated key and value zero passes; a T128 trace containing both graft and VJ leaves passes despite enabled graft policy. The latter exploits trace aggregation by T across both layer shapes and a check that requires only some graft-family leaf. These are malformed/ambiguous receipts admitted by the validator, not claims that the pinned healthy prepare produces them. `gate_partial` checks exact stack10 traces and forbidden leaves, but does not enforce alygg policy consistency before that shape is timed; the full check runs later. Nsys has its full trace check before profiling.

**Estimand verdict:** a predeclared prepare-time adaptive policy is a valid *whole-file algorithm arm*. Variation among allowed policies does **not inherently unbalance AB/BA scheduling**: order balancing remains fixed, and fresh prepares are part of that arm. Once the gates are repaired, it supports only an aggregate diagnostic comparison of the adaptive programs under the observed policy mixture. It supports neither a fixed prepared-policy arm nor a per-route causal claim. No measurement here establishes tuner stationarity or that every route was sampled in balanced order. The current source also only annotates profiler fingerprints not seen in clean blocks; it does not INVALID them (`abjob.py:406-408`). Such profiles must not be presented as attribution of the clean blocks' exact policy.

**Fix:** fingerprint only semantic dispatch choices/configurations and retain tuner timings as diagnostics. Validate actual emitted policy keys/types and status keys against plans, with explicit source-grounded defaults only where the candidate truly permits absent entries. Preserve per-shape capture identity and enforce that shape's policy trace before timing. Either retain the sealed adaptive-program estimand with honest mixture reporting, or preregister a new fixed-policy/causal experiment before data. No routine gate fix or continued work under the existing GO needs a redundant permission question.

### F5 — MEDIUM / S1 deliverable failure: generated lane SVGs are malformed

**Locations:** `j2v2/nsys_ledger.py:328-340`; `j2v2/selftest.sh:88-89`.

Kernel names are interpolated into XML text/title without escaping `<`, `>` and `&`. Template kernel names therefore break the SVG. The selftest counts filenames without parsing/rendering them.

**MEASURED cheapest proof:** all **48/48** lane SVGs from this review's successful `out_nsys_good` selftest fail `xml.etree.ElementTree.parse`, first error `not well-formed (invalid token)` (`svg_and_pins.log:1`). This was CPU XML validation, not browser work.

**Fix:** XML-escape all dynamic text and attributes, and validate generated diagrams with actual template names. Script-produced invalid files do not satisfy the requested lane-diagram deliverable.

### F6 — MEDIUM — S1: operation/floor/clock presentation remains incomplete

**Locations:** `j2v2/nsys_ledger.py:258-315,352-367,375-407`; `dev/research/timing_table/tt/roles.py:30-44`; `dev/research/timing_table/tt/floors.py:5-8,27-28,77-88`.

The new ledger does copy per-node durations, offsets, stream IDs, waits and role floors from script-read data; it provides per-shape comparisons and diagrams, rather than only a pooled top-kernel list. Missing A/B operations produce blank times/deltas, not invented zero durations; unmapped roles have no per-operation floor. These are useful honest behaviors.

It is not yet the complete lowest-level operation/queue/dependency ledger:

- Memory activities are omitted (F2). Per-node launch queue/submission/wait operations and synchronization/event edges are not read. “Wait before” is a timestamp gap, not a proven blocked dependency or host queue residence. Cross-stream arrows say `[inferred]`, and the report explicitly discloses inference; retain that qualification. Same-stream gaps also need observational language: timing proximity does not establish their cause. Independent medians are a summary, not one physically realized replay schedule.
- Every kernel mapped to the same role receives that role's entire reference-component floor. MEASURED: attention prep, forward and combine names all receive the same full attention floor (`more_proofs.log:8`). That is a **logical role floor**, not the physical byte/FLOP work of each kernel. Repeating it across phases or treating each kernel's ratio as hardware efficiency is invalid. The achievable-bandwidth curve is explicitly `PLACEHOLDER job 0245 curve`, and the FLOP rate is nominal; those provenance/qualification labels are lost in the ledger (`more_proofs.log:9`). No routing receipt is supplied to `layer_floors`, so its MoE terms are lower-bound reference terms, not measured actual bytes/routes.
- A profiler sampler is now present, but `clock_receipt` merely summarizes SM clocks and throttle counts; it neither checks memory clocks/busy-sample stability nor invalidates bad profile clocks. A fabricated 100 MHz/throttled sample is returned as descriptive data (`boundary_proofs.log:17`). The clean P4 validator remains hard-gated separately. This limits nsys time attribution, even if clean timing is valid.

**Fix:** include all operations and known queue/event facts; label unavailable causes unknown and timestamp hypotheses inferred. Supply physical work/floors only with source/routing support; otherwise keep a clearly labelled shared logical/group floor, with curve and routing provenance. Gate profile clocks with the applicable P4 checks and include supported-clock readback evidence from the release. Do not turn ncu durations or sample shares into times.

### F7 — MEDIUM / release-envelope condition — S3: post-block reserve is repaired, but a full success envelope and GO-end guard are not supplied

**Locations:** `j2v2/abjob_common.py:263-271`; `j2v2/abjob.py:77-88,99-125,175-200,265-278,356-403`; `j2v2/run_job.sh:40-43`; `j2v2/QUEUE_LINES_v3.md:5-8,16-19`; `alygg v3/README_v3.md:24-29`.

**CLAIMED source arithmetic:** the new **8,700 s** reserve correctly equals three initial analyses + four complete profile/export/stats/accept sequences + diff/report. It is decremented coherently at post-block stages. Both warm-ups and blocks leave this reserve. Hangs at `nvidia-smi -L` and default SOL are now individually bounded. Deadline clipping ends INVALID, not a passing late result. This closes the old 2,700-vs-8,700 reserve defect.

However, `budget_floor=13,140 s` assumes only **120 s per block**, rather than each declared **1,200 s** block cap, and omits preflight/termination overhead. All sequential internal stage caps total **27,000 s**: preflight 900 + warm-up 3,000 + blocks 14,400 + post-block 8,700, before sampler/setup/pin/kill overhead. Thus **14,400 s is a fail-stop ceiling, not proof that every successful stage may consume its cap and finish**. Builds are inside the warm/block/profile subprocess caps, not extra free time. Slow successful blocks can exhaust the attempt. That behavior is honest only when explicitly treated as INVALID with no retry; it does not justify claiming the complete worst-case success envelope fits.

The proposed outer **15,300 s** cap leaves **900 s** beyond the internal budget. Default SOL uses up to **600 + 30 s** termination grace, leaving **270 s** for wrapper checks/cleanup/internal overrun; that margin has not been established by hardware/release evidence here. `${SOL_TIMEOUT_S:-600}` is externally overridable, so the purported fixed SOL ceiling is not actually fixed unless the release constrains that environment. Clock-lock/readback/start/stop work is not in the supplied concrete queue command, and no concrete release spec/end guard is included.

The task's controlling GO end is **Monday 2026-11-02 02:00 UTC**, overriding the later historical end in AGENTS. **CLAIMED arithmetic:** a fresh job starting at **2026-11-01 21:45 UTC** would use the entire 15,300 s until that boundary, leaving zero additional stop margin (`more_proofs.log:10`). Neither wrapper checks that end or the time it actually starts from the queue. Enqueue time is not start time.

**Fix:** document the supported success envelope versus deliberate fail-stop truncation; account for preflight, sampler/kill/check/cleanup, freeze or clamp SOL's cap, and put fresh price/GO-end plus supported-clock readback/fresh-directory constraints in the concrete release. Guard actual job start so its envelope plus stop margin fits before 02:00 UTC. The existing GO already authorizes ready work; this is a routine release/gate condition, not a request for another GO. I did not run release/queue/box validation or change any cap.

## Closure of every prior main finding

| Prior item | New verdict | Evidence / remaining boundary |
|---|---|---|
| B1 nested projection routes / compose identity | **Partial; blocker remains** | Actual stack10 dispatcher routes and declined-route tracing work in CPU extraction; exact nested Lt configurations and gld status trace now gated. Actual alygg reader fails (F1); fingerprint/policy checks need F4. |
| B2 executed SOL dependency closure | **Resolved for this released decode path** | Pins immediately pre/post, fresh pyc prefix/fields path, real SOL and wrapper pin mutation proofs below. Unpinned submission is unreachable here. |
| B3 profile schema/semantic acceptance | **Partial; blocker remains** | Real export-before-stats order; strict numeric CSV checks, sqlite/NVTX/replay gates pass exercised negatives. Flush/node holes F2 and receipt holes F3 remain. |
| S1 operation ledger / waits / floors / lanes | **Partial, standing deliverable incomplete** | Scripted per-node files and sampler added; real memory ops omitted, broken SVGs F5, queue/floor/clock limits F6. Inferred arrows are not dependency proofs. |
| S2 independent raw-side acceptance | **Clean blocks resolved; profile acceptance unresolved** | Clean expect/fingerprint/prepare/post-state rechecks and failed-child checks exercised. Profile mutations still accepted (F3). |
| S3 sequential budget / release | **Reserve resolved; release condition outstanding** | 8,700 reserve and timeouts real; fixed full envelope/GO-end constraints need F7. No retry implied. |

Earlier repaired contracts remain present: `block_<i>.json` naming and exact block counts; balanced fresh-process AB/BA plus A/A; the raw and A/A-corrected 1% decision band; positive finite equal-length samples; separate final prepare gates; late-load attempts counted before calling loaders; fresh OUT refusal; TEST-only fake guards and labels; mandatory separate both-arm nsys processes, apart from clean CUDA-graph timing; and one final INVALID/result path. The new CPU suite exercised these, not actual H200 preparation or runtime.

The profile gate now stops a failed prepare before captures; the clean driver enforces after each side's prepare. Stack10 unexpected traced routes stop before the affected shape's timing; full coverage/post-state are rechecked after the run. Alygg's weaker partial policy check is described in F4. Unsupported families and route-reader errors fail closed; missing policy/trace data must also do so at independent acceptance boundaries.

## B2: actual SOL execution, cache and unpinned submission proof

**Locations inspected:** `j2v2/abjob.py:24-55,242-250,409-412`; `j2v2/run_job.sh:33-44`; `h200/sol_check.py:35-53,111-143`; `dev/tools/sol_gate_v211.py:60-105,144-148`; `dev/tools/sol_gate.py:44-48,75-78,104-143`; `h200/replica_core.py:208-213,276-285,327-331`.

`sol_boundary.py` copies the current manifest closure into an isolated mirror, invokes the **actual sol_check** with installed CPU torch and an audit hook, and mutates only mirror files. Its one raw decode block uses synthetic 1 us samples. MEASURED (`sol_boundary.log:1-8`):

- Baseline: **FLAG, rc 1, 24/24 rows flagged**; all declared pins match; every opened mirror repository source/data file is pinned. The supplied broader good-OUT audit also passes, with **12 repo reads, zero missing new pins** (`/tmp/j2v2_selftest.DgW4/regress.log`, final B2 case).
- The mirror's deliberately unpinned `problems/decode_layer/submission.py` starts as an execution canary and is then replaced with invalid Python. Neither version is opened or executed; the floor/flag results are unchanged. `resolve_problem` gets `muse_decode_layer` from the pinned TASK header, so its first-line fallback does not run. Candidate declarations use named manifest arms; the pinned registry has no decode compression entry leading to this submission. This differs from the handoff's explanation: the relevant fallback is TASK-header problem-name resolution, not simply “no candidate named.” **No requirement to pin this unreachable file is introduced.** A future TASK/registry/adapter change needs a fresh closure audit.
- Weakening the mirror's pinned reference floor and parsed TASK floor changes direct SOL to **PASS, rc 0**. The v3 pre/post pin checks reject those changed dependencies. Running the exact extracted wrapper `pins_ok` function gives **0 unchanged / 1 mutated replica_core / 0 restored** (`svg_and_pins.log:2-4`). This proves an effective boundary, not just a declaration of required filenames.
- A poisoned default reference `.pyc` with matching source timestamp/size is ignored when using the wrapper's fresh `PYTHONPYCACHEPREFIX`; results stay FLAG and source pins match. Fresh interpreter processes avoid module-cache reuse. The fresh fields-cache path is not read on this floor-only path; no acceptance depends on stale routing-field data.

Dynamic imports were traced through sol_gate_v211 → sol_gate → replica_core → decode reference/checks/nvfp4; TASK and registry reads are covered. External Python/torch/environment packages remain environment assumptions, not repository pins. This is a bounded audit of these actual decode artifacts, not a proof for every future SOL adapter/registry entry. No secret values were inspected or printed.

## keep2 and future integration constraint

MEASURED (`boundary_proofs.log:6-8`): regenerating AA from pinned A yields exact pinned AA bytes, with seven renamed loader call sites. Full `tt_lt__lt_build` and `_gld_lt_prepare` ASTs remain equal between A and AA; inverse header/trailer/name normalization yields A. The two kept calls therefore preserve complete source transformation, name, flags, kwargs and default-cache behavior for these current arms, not name-only identity. No loader identity concession was added. Native extension loading was not rerun in this review; prior loader evidence is not upgraded to H200 qualification.

Integration-awareness only: `dev/kb/prepare_fast_2026-10-31.md` currently hashes `c35da61d6078a58072209b5aa1ce63b8`; `APPROVED_BASES.json` is empty. No prepare_fast candidate is a v3 arm. Its future `_gld_lt_prepare` → `_gld_lt_build` relocation requires review of the complete actual `load_inline` identity and the invoked dependency/source-transform chain, including arguments, flags, effective build/cache identity, and lifecycle. Equality of a function name or a raw source string is insufficient. Conversely, wrapper-AST inequality alone would not establish changed call identity after a reviewed relocation. A future integration needs a new sealed arm/expect/closure and separate review; do not weaken current validation to admit an unreviewed delta. Corrected rnx3w remains outside this review; no base qualification is granted.

## Candidate and hardware boundary

| Package / claim | Verdict |
|---|---|
| Shared J2v2 v3 harness | **NEEDS FIX**, F1–F7 as applicable; green CPU suite is insufficient. |
| alygg77 v3 concrete comparison | **NOT RELEASE-READY**; F1 fails actual final-state reading before captures. After repairs/new seal it can be a whole-file diagnostic comparison under the declared adaptive arm. |
| J2 stack10 vs rnx2 | **NOT CANDIDATE-READY**; actual v3 manifest remains deliberately rejected TBD. |
| J2' rnx2 vs rnx2w | **NOT CANDIDATE-READY**; recipe/TBD, no concrete qualified reviewed release supplied. |
| Serving portability / causal KPERM3 claim | **NOT ESTABLISHED**. Whole-file alygg changes several systems and is not a causal KPERM3 arm. |
| Hardware / performance qualification | **NOT PERFORMED**. No GPU or measured speedup in this review. |

An allowed adaptive-policy mixture can support the whole-file diagnostic estimand after repair. It cannot become evidence for a single route, isolated KPERM3 benefit, real TP8/EP8 serving, preservation of every activation/layout constraint, or a board-equivalent weighted score. Nonportable comparator paths remain diagnostic liabilities. Candidate qualification still needs the appropriate full/nearby correctness, switch-state, queued-replay and live prepare/clock evidence for exact sealed files. A clean harness does not release TBD candidates or qualify the separately reviewed rnx3w/prepare_fast work.

## CPU evidence and reproducibility

All scripts below live only in `/tmp/review_j2v3_sol_cpu/`. Invoke with `CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 <script>`; scripts create exclusive scratch artifacts and some require fresh scratch names to rerun. They are review proofs, not production helpers.

- Supplied `selftest.sh` completed **rc 0, SELFTEST OK**, with **65** `ok` lines; nested regression completed **23/23**. Logs: `selftest.log`, `/tmp/j2v2_selftest.DgW4/regress.log`. The claimed count is reproduced, but includes controls, static source-order checks, synthetic receipt generators and schema fixtures; it is not 23 independent real candidate negative-to-positive executions. In particular the old good CSV/header controls and the real-sqlite parser test have no old-bug execution equivalent, as their comments disclose.
- `boundary_proofs.py` / `boundary_proofs.log`: actual extracted compose prepare/reader and stack10 dispatch tracing, keep2 regeneration/full-loader comparison, independent profile receipt and sqlite mutations, cap arithmetic. `actual_aly_entry.py` / `actual_aly_{block,profile}.log`: real entrypoint failure before any capture.
- `sol_boundary.py` / `sol_boundary.log`: actual SOL audit and source/data/cache mutations in a copied closure. `svg_and_pins.log`: exact wrapper pin function mutations and XML validation of actual selftest outputs.
- `more_proofs.py` / `more_proofs.log`: policy/status/trace holes, real fixture memory-node omission, zero-duration rejection, logical-floor/curve qualification, GO-end arithmetic, and historical manifest equality.
- `closure_before.json` / `closure_after.json`: requested hashes, listed closures and combined manifest pins. Frozen production/reviewed source closure stayed unchanged. This report is the only repository artifact created.

No hardware gate or release was attempted. No performance number, box readiness, candidate legality/portability qualification, external review completion, or successful live nsys invocation is inferred from CPU fakes or old receipts.
