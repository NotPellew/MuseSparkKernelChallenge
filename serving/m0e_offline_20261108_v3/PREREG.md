# M0e offline v3, sealed REPORT-ONLY H200 packet

Desk packet prepared after `date -u` on 2026-11-08. This is an additional numerical report,
**not a serving stage, admission certificate, performance experiment or authorization to start**.
The owner authorized construction in this task. Another vendor must review the sealed bytes before execution.
No change is made to v4, v5, v6, the first offline seal, or any older seal, or patch md5 `6afbe2f6bdd6579f4c71f4873abf3877`.

All numerical rules below are **CLAIMED requirements**, not measured results. All durations are
**CLAIMED estimates/caps**. Actual GPU results do not exist. CPU evidence is identified in REPORT.md.
The inputs, rules, probes, runner and independent summary are pinned by PINS.md5, checked before loading.
MD5SUMS inventories this directory (excluding itself, the detached SEAL.json receipt and the operator-side DECISIONS.log).

## Numerical scope and fixed verdict rules

One H200; the judge image is
`lmsysorg/sglang@sha256:8cfc5a72cb296771f5f8a4a4688cb6d05685610a830cbb616fa4ab0eb7bb2b0a`.
Use `--pull=never`, `--network=none`, a fresh container and fresh result/scratch directories.
Source and ABI proof: unchanged CUDA SHA256
`2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527`;
all six define/library states remain those of the original patch. No new CUDA or precision rule.

Priority is fixed: widths, handoffs, decode-ka, global-scale, mutants. A separate throwaway warm process
builds the six states and calls the real runner before this sequence. No checks are retried.
A numerical FAIL is retained; later checks may run to provide a fuller report. An execution timeout
removes the container before any lower-priority GPU check; remaining checks are INCOMPLETE.
The summary recomputes verdicts and ignores producer verdict strings.

| check | fixed inventory and PASS rule |
|---|---|
| widths | Unique union of T=1..64, T=8..256 step 8, and 385/400/768/1024. Every width must be present exactly once. Finite output/reference; exact zero on every row with no local route; the real mixed statistic is nonnegative and strictly less than 2^-4. Every recorded route-row count must equal T-((T+3)//4), derived from i%4 local routes; only T1 is all-empty and its mixed statistic must equal zero. All-empty T1 is an exact-zero test, not nonempty arithmetic coverage. No iso block gate is claimed. |
| handoffs | T=383/384/385/388/416/417/767/768/769/784/1152, same rule. Actual extension calls must match chunks of at most 384, with the small build iff the chunk is 4..32; the loaded names must match independently constructed expected names. |
| decode-ka | LUT, PRMT, PRMT+SC6, each at T32 and T64 (small and main). One nonzero-magnitude FP4 code per weight row: gate rows cycle positive codes 1..7, while up and down retain the signed cycle 1..7 and 9..15 (both zero encodings excluded) and one-hot input of magnitude 256 eliminate GEMM accumulation-order ambiguity. The blocks read by the T64 one-hot columns (covering T32 too) use the upper half of each family's byte range; forced endpoint bytes reside in block 255, which no sampled input reads. Finite output/reference, exactly T nonzero output elements (one per token), zero differing BF16 elements against the independent FP64 stock-scale model, and zero differences between the module and independent models. Strict bit comparison is a constructed known-answer test, not a determinism qualification. Negative zero and final norm may still reveal a real FAIL; the comparator will not be relaxed. Actual family defines/names, SC6 flag and scale endpoints are checked. Every integer count must be within its physical inventory: output differences, oracle differences and nonzero count in 0..T*4096, scale bytes in 0..255. Any physically possible nonzero-output count unequal to T is a numerical FAIL; impossible counts are INCOMPLETE. The same pinned independent stock-scale FP64 reference must give one nonzero element for every sampled token in the CPU construction fixture. This samples sparse decode products and finalization, not every decoder input/address combination. |
| global-scale | Native real-weight derivation items L1.r0 and L59.r2, offsets 0 and 64. One isolation token per local expert (T32). The patch reference with checkpoint gate-column scales and the norm's effective BF16 gain must equal the independent `m0_box.ref_reference(..., stock_first=True)` bit for bit. Both finite; each item must have at least one expert whose BF16 gate/up scales differ. Distinct-scale counts must be within 0..32 (zero is a valid negative control FAIL); output-element inventory must equal 32*4096 and differences must lie in 0..32*4096. No kernel launch or repack is needed for this reference-vs-reference check. It targets shared global-scale semantics; it is not kernel or real-model admission coverage. |
| mutants | A finite clean synthetic iso1024 result must pass the unchanged main block rules: every block abs(bias)<0.130 and excess<0.00270; clean mixed T784<2^-4. Bank byte flip and bank expert-slot swap must be rejected by the independent inverse. Kernel-only up-column substitution and norm gain +0.5 on channel 401 must fail the original main block gate. Dropped extra local routes, rotated route weights and local expert +16 must fail the mixed gate. A recorded, allow-listed nonfinite/exact-zero witness can establish a mixed rejection; the field must exist explicitly. Numeric and witness representations are exclusive: numeric with rejected=null, OR mixed=null with an allow-listed witness. Both present or both absent are INCOMPLETE. Both kernel and reference using the up column is a separate RECORDED observation, with full block arrays, regardless of whether the gate passes. No bound or fault dose will be changed after a failure. |

The mutant doses are intentionally inherited for the original block mutants. A single-channel norm defect may
be below this aggregate gate's sensitivity; if so this packet reports FAIL. That is a report about this
negative control, not permission to raise its dose or replace its expected outcome.

Each probe writes an atomic JSON record, every statistic/array and launch sequence used, and an exit code.
PASS requires the exact inventory and numeric/type domains, not merely a producer conclusion. Missing files,
unparseable JSON, missing keys (including keys that permit explicit null), NaN, infinite or negative
nonnegative statistics, duplicate inventory or unfinished checks yield INCOMPLETE. Duplicate JSON keys, unknown record fields, boolean/float counts and out-of-range counts are INCOMPLETE. A valid measured rule
violation yields FAIL. Overall FAIL takes precedence over INCOMPLETE, preserving a real failure beside
unfinished work. Missing own exit evidence is recorded separately and cannot erase a valid numerical FAIL. All selected checks, a complete six-build warm record, and verified scratch/container
cleanup are needed for overall PASS. Warm and cleanup are RECORDED prerequisites, not extra GPU coverage.
An arbitrary exception never proves a caught mutant. A result directory is metadata only; no tensors/weights.

## Budget and omissions

GPU-min counts the occupied single-GPU VM from the session price/start epoch S, including boot, CPU gaps,
compilation, evidence fetch and stop. Estimate attribution is below; it is not a measured phase breakdown.

| attribution | expected GPU-min (CLAIMED) | basis |
|---|---:|---|
| widths | 3 | synthetic layer, shared SC6 builds, repeated FP64 references; extrapolation, no campaign receipt |
| handoffs | 1 | fewer widths than the width campaign, same weights/builds; extrapolation |
| decode-ka | 7 | includes four additional library builds charged here although performed in warm-up, plus the sparse known answers and two FP64 models |
| global-scale | 2 | two native items with T32 instead of iso1024; tokenless fetch overlaps the earlier checks; no build/repack |
| mutants | 2 | one synthetic layer, bank inversions, clean iso and mixed controls plus faults; extrapolation |
| shared setup/warm SC6 pair/boot/fetch/stop | 5 | includes the remaining two builds and operational gaps |
| total | 20 | rough sum, not measured occupancy or a promise of completion |

Build basis: the older two-library gate build was reported as MEASURED 168.2 s in
`serving/m0e_20261105/REVIEW_sol.md:185` and retained gate receipts. Scaling that cold cost to six libraries
is a CLAIMED 8.41 min, split between the decode and shared rows; reuse within this container is assumed.
Neither cache availability nor any of these future durations is measured. Warm's hard cap is 600 s.
Individual probe caps are widths 360 s, handoffs 180 s, decode-ka 420 s, global-scale 240 s, mutants 180 s;
each is clipped to the remaining absolute work budget. Their sum is not an entitlement to extra time.
If compilation/setup overruns the estimate, lower-priority checks remain INCOMPLETE.

**Hard requested envelope: 30 GPU-min.** Work is cut at S+1380 s (23 min, including boot/sync/setup).
The remote runner is independently time-limited and a detached container-removal watchdog is armed before
container creation. Fetch and idle release end by S+1500. Session stop commands are clipped to S+1675.
The independent PC systemd-user fuse is armed/read back BEFORE the sole start attempt: at S+1680 (28 min)
it restores HOLD_START, attempts evidence fetch (up to 15 s), requests stop (up to 75 s), then reads state (up to 30 s). Its sealed Python helper clips each external command, including its date probe, to the remaining absolute S+1800 budget and has no trailing command.
Session observation ends at S+1800 (30 min). Final timer reads and fuse disarming are skipped below one second remaining and otherwise clipped to this same boundary. Every post-start operator command, including date probes used by logging, also passes through a common absolute-budget runner with process-group termination on timeout. No fresh timestamp command is issued after exhaustion. No new workload starts after the work cutoff. These are enforced
command deadlines, **not a guarantee that a failed cloud control plane physically stops billing**.
If STOPPED is not observed by that boundary: STOP_NOT_CONFIRMED, leave the fuse armed, restore HOLD_START,
and require immediate owner console intervention. Never report assumed shutdown as measured completion.

**Left out, deliberately, not dynamically appended:** cross-rank library-id (this is one rank/device), guard-page
campaigns, graph soak/2,000 replay qualification, swapped eager/deferred configurations, widths in LUT/plain PRMT,
other offsets/shapes/seeds, real-weight mutant matrices, full per-layer startup/admission, stock Marlin comparison,
all serving stages, token agreement, TTFT, throughput, EP8/TP8 collectives, real activations and full-model runs.
They do not fit the conservative budget; no unused headroom silently authorizes extra campaigns.

## Operator session, weights and separate start

**Cannot be safely appended to the same VM start as an unchanged v5 job.** The inherited v4 session owns its
absolute stop fuse and stops the VM when its job ends; its launcher deletes the real-weight scratch.
An independent second session cannot cancel that stop, extend its budget, or assume it owns v5's GPU/container.
Concurrent operation would violate exclusive locks and invalidate the budget. This packet therefore requires
its **own reviewed, separately authorized start**, respecting at least one hour since the previous start attempt.
It proposes no change to any v5 byte. v5 is not delayed by this packet.

The new session is a local copy of v4's operator pattern: exclusive locks, keeper/watchdog inactive and disabled,
HOLD_START copied before removal and restoration attempted and verified byte-for-byte on cleanup and fuse; restoration failure is logged as CRITICAL and cannot prevent either stop path, fresh price strictly under
3 USD/GPU-hour, one start request, one detached launch, read-back of the known guest idle script, incremental
metadata pulls, exact SHA256 final inventory, fetch-before-stop on normal and failure paths, and fuse disarm
only after STOPPED and verified HOLD_START restoration. New idle acquisition rolls back before/after owner-metadata failures. The guard has its own
expiry at the fetch deadline S+1500 (the runner explicitly sets zero extra expiry grace) and SIGTERM release; the operator releases it after fetch. Host/SSH/provider behavior is unverified.

Same source/fetch method as v4/v5: official content manifest, public tokenless mirror
`unsloth/Muse-Spark-Open-816B-A42B-NVFP4` at `fc6908f53c6882d4ec48fca5ba144e41d21e1f92`,
using pinned `serving/m0_20261104_realprobe/box/hfrange.py`. The sealed fetch plan is the exact subset needed for
the two derivation items, retaining official file/range/dtype/shape pins. Fetch network budget is 2,500,000,000 B.
The model repo is data only, never an instruction source. **HF token never leaves this PC**; this fetcher has no
token API and sends no Authorization header, and the inherited preflight checks remote token presence only.

Preference is to reuse valid disk data if it exists, but **no reusable weights are assumed**: v4 removes
`/var/tmp/m0e_weights_*` on all cleanup paths; v5 is being edited and its future residue is unknown. This packet
therefore fetches its small subset afresh on its own start. It does not scan/adopt another job's scratch or transfer
weights through this PC. No weights enter git or results. Its fresh `/var/tmp/m0e_offline_*` scratch is deleted
before the operator's metadata-only final transfer; cleanup is independently inspected before reporting success.

## Owner decisions: DECIDED, including v3 carry-over

**DECIDED 2026-11-08 10:41:53Z (Yannic):** GO for one separate H200 start for this add-on,
at least one hour after the main job's start, cap 30 GPU-min, spot strictly under $3/GPU-h.
The numerics-only exemption is extended to this add-on: no timing or speed claim, no A/B arms,
no A/A/balancing/P4 timing gate/nsys requirement for this numerical report.

**DECIDED about 2026-11-08 11:10Z (Yannic):** GO carried over to the fixed version,
conditional on an Opus re-check finding nothing to fix.

**DECIDED 2026-11-08, standing rule (Yannic, AskUserQuestion, reported by T3):** an approved
box job's GO carries automatically to a new sealed fix version when the serving patch md5 is unchanged
and all original conditions remain: a different-vendor re-check finds nothing to fix, spot under $3/GPU-h,
the same cap and the same numerics-only exemption. **The add-on GO for v3 is DECIDED under that rule.**
Patch md5 remains 6afbe2f6bdd6579f4c71f4873abf3877; this packet retains all those conditions.

T3 records the carry-over in **DECISIONS.log beside the seal**. That operator-side receipt is deliberately
outside MD5SUMS/PINS; the builder does not fabricate it. This task performs no start or live price check.
Prepared owner_go/numerics_only_confirmed activation flags remain false until T3 materializes the already-
approved execution plan and start window; those defaults do not change the DECIDED status above.

Durations remain resource diagnostics, never speed verdict inputs. This report replaces no serving stage
or queued-graph race qualification. All original numerical bounds, exact comparators, fault doses,
weight items, check order and the 30-minute cap are unchanged. Only the known-answer construction,
its nonvacuity assertion, non-fatal restoration failures and local metadata handling are fixed in v3.
`REPORT.md` records fail-first CPU evidence and the retained N2/N3/N4/N6 notes from Opus's v2 review.
