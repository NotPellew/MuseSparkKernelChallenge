# Independent exact Sol review: rnx6w / rnx6 and J1b warm / J3 cold v5

Review snapshot: **2026-10-31 19:43 UTC / 20:43 CET**, following live `date -u` (the seal records the exact completion time).
New independent review in the freed Sol slot. No children, Kimi session, new peer rnx6 review, provider workaround,
hardware, CUDA initialization, native compiler, network, SSH, VM, queue, okc, installation or real git action.
Only this report and `rnx6_v5_review_sol_scratch/` were written. Existing sources and other agents' work were untouched.
The pinned author repair map and prior Sol rnx5 report were regression leads; they were not independent proof.
Report identity is sealed in `rnx6_v5_review_sol_scratch/REVIEW_SEAL.json` before any peer comparison.

| Artifact | Separate verdict |
|---|---|
| rnx6w, qualifying candidate/source portability | **PASS at source/CPU review scope.** F3 is repaired; no remaining candidate blocker found. One-layout, terminal dispatch, tiny FP32 router, BF16 boundaries and worker cleanup are preserved. **Not runtime-qualified or approved as an ALLOWED_BASES entry.** |
| rnx6 | **DIAGNOSTIC ONLY / NONQUALIFYING**, as intended. Its multi-layout source policy is preserved. It cannot be promoted to a serving candidate. |
| J1b warm v5 | **NEEDS FIX / NOT RUN-READY** as the sealed correctness package: B1 operational exception path; B2 strict-nonfinite artifact parsing. |
| J3 cold v5 | **NEEDS FIX / NOT RUN-READY**, for the same shared wrapper and gate defects. |

Correctness-only scope: no A/A, P4, nsys or timing qualification prerequisite is invented. Root alone releases actual H200
work. This report grants no hardware GO, judge check, submission, base promotion or both-scale-state qualification.

## Minimal causal blockers, ranked

### B1 — MEDIUM: wrapper exception publication bypasses its hard end and can block indefinitely

**Sites:** `dev/research/portable_jobs_2026-10-31/j1b_v5/j1b_run_v5.py:186-192`, especially the synchronous
`os.write(1, ...)` at **:190**. An exception reading the settled job log at **:139-142** reaches this handler.
Both sealed jobs use this wrapper. The normal path correctly uses `_out(..., H_END)` at **:168-169**; the exception
path does not. Its `finally: os._exit(3)` runs only after the blocking write returns. It also bypasses the verdict sidecar.

**Concrete scenario / cheapest proof:** an owned fixture job unlinks its own `J1B_RUN_LOG`, then exits normally.
The wrapper's subsequent `getsize(log)` raises `FileNotFoundError`. Supply the wrapper a stdout pipe that is already
full and deliberately do not drain it. This is a real inherited output sink and the unchanged wrapper, not a fake
`os.write`, fake timeout, edited launcher, or changed production source. Removing the log is the controlled I/O-fault
injection; it does not allege that the current kernel deletes logs.

**MEASURED:** `wrapper.log:11` / `wrapper_results.json` record the actual wrapper still alive at **33.020 s**, with
its declared deadline **1 s** and hard extra **30 s**, no sidecar and no result. Only the owned wrapper PID needed
probe cleanup; no owned job/descendant remained alive. Thus this is a bounded-attempt/publication defect, **not evidence
that the new containment helper leaked work**. The unblocked same-fault control exits INVALID/3 normally
(`wrapper_more.log:1`; its `wrapper_more_artifacts/exception_unblocked/wrapper.out` names `FileNotFoundError`).

The normal backpressure control ends INVALID/3 at **31.020 s**, with the prewritten sidecar amended to say publication
was incomplete (`wrapper.log:9`). TERM during normal publication also ends with rc 3 (`:10`). These controls isolate
the bypass to the exception handler; the earlier normal-path F1 defect is substantially repaired.

**Fix direction:** route last-resort output through the same absolute-deadline-aware publisher, or exit immediately
without waiting on stdout. Best-effort INVALID sidecar recording must precede output and must not become a new wait.
Keep settlement before publication. Carry the actual job tag into this failure path. Add this owned I/O-fault plus full
stdout control to the wrapper checks. No new kernel behavior or unrestricted cgroup claim is required.

### B2 — LOW: exponent overflow bypasses strict nonfinite decoding and can still produce gate PASS

**Sites:** `dev/research/portable_jobs_2026-10-31/j1b_v5/gate_v5.py:175-182`, especially **:177**:
`json.loads(s, parse_constant=_no_const)` rejects literal `NaN` / `Infinity`, but does not validate float conversion.
JSON `1e999` is converted to Python positive infinity without invoking `parse_constant`. `gate_hooks` at **:896-919**
checks hook identity, return status, record count and interpreter but does not recursively reject nonfinite control
values. `core` scans the candidate receipt and driver info/rows, not the separately loaded hook-control object.

**MEASURED actual CLI proof:** put `"t": 1e999` in the positive control's `records[0]` entry whose `what` remains
`ninja.build`; keep its successful rc, count, pins and every other artifact unchanged. `t` is an actual field emitted
by the hook at `j1b_driver_v5.py:110-116`. The real warm and cold CLI gates both return **PASS / rc 0**:
`overflow_hook.log:4,7` and `overflow_hook_results.json` preserve the exact file contents and results.
Finite `123.0` timestamp controls PASS (`:2,5`); literal `NaN` controls return INVALID/3 (`:3,6`).

A matching exponent-overflow value in the candidate receipt is caught later and classified FAIL/1, rather than
rejected at decode as INVALID (`schema_results.json`, both `overflow inside candidate receipt only` records).
The hook-control case is the minimal false-PASS witness. This is **artifact hygiene / the declared strict-nonfinite
contract**, not evidence that nonfinite GPU outputs pass numerical checks or that a missing build control can pass.

**Fix direction:** reject nonfinite results in a `parse_float` hook, or recursively validate the entire decoded value
inside the common `loads_strict` used by every artifact reader. Preserve literal-constant rejection. Test finite,
`NaN`, `Infinity`, and exponent-overflow values in info, rows, printed receipt, expectation and hook-control files,
with the sealed INVALID/3 classification. Avoid limiting the scan to schema-selected objects.

## F1-F4 repair disposition and actual boundaries

### F1: normal signal/deadline/containment/publication repair works; B1 remains

The wrapper installs TERM/INT/HUP handlers before setup/launch (**:57-62**), latches cancellation, and checks it
before launch (**:112-114**). The source imports the exact pinned root helper, md5
`b99d7eb73536804e2844ad6baf9c07ca`, after checking that identity (**:101-108**). The job starts in a new session with
PDEATHSIG (**:119-120**). The inherited helper's `contain` at
`dev/research/h200_explore_2026-10-31/xp1_warm_v2/xp1_warm_launcher.py:109-136` reaps, discovers the wrapper's /proc
ppid closure, sends CONT/TERM then KILL, reaps again and returns surviving non-zombies. The wrapper settles before
reading or forwarding output (**:135-142**), invalidates killed/surviving descendants (**:145-151**), writes a
sidecar before normal publication (**:162-169**) and bounds publication with the same absolute hard end.

**MEASURED owned-PID controls:** normal PASS and numerical FAIL retain job rc 0; INVALID retains rc 3; rc/verdict
mismatch and missing verdict become INVALID; active-job timeout and TERM clean owned children; setsid and double-fork
survivors are killed and invalidate the run. Prelaunch cancellation starts no job. A large log forwards a tail of
**32,768 of 5,000,038 bytes**, not the entire log. Evidence: `wrapper_results.json`, `wrapper_more_results.json` and
both wrapper logs. The probe controller kills only PIDs recorded by its own fixture and its own wrapper.

The sidecar's initial PASS/rc 0 is not a final delivery result: blocked/cancelled publication appends an exit-3 line
and the process exits 3. The measured normal-path controls exercise that mapping; consumers must retain the process
rc and publication amendment. B1 is the remaining exception path.

**Concrete limitations, not invented cgroup closure:** wrapper SIGKILL/OOM can leave grandchildren after only its
direct child gets PDEATHSIG. Work handed to an external service/IPC daemon or outside the visible ppid tree is not
owned by this mechanism. Kernel-uninterruptible survivors and a continuing fork race are not proved stoppable.
The helper's finite retry loop reports survivors INVALID; it cannot guarantee they disappear. No cgroup isolation,
unrestricted containment, real compiler cancellation or OOM path was tested or inferred. The advisory wrapped-env
guard is not an authorization mechanism. These limitations are disclosed in the prereg and are distinct from B1.

### F2: CLOSED at the pinned normal warm/cold source and CPU trace boundary

The driver emits markers at its real host-call proxy (`j1b_driver_v5.py:425-435`), stores every event and its exact
count (**:453-457**), and gets `capturing` from PyTorch's stream-capture query. `local_check.py:83-89` makes the eager
call; **:114-138** makes the graph warm call, capture call, refills static inputs from a fresh seed, replays and
numerically checks the final output. CUDA replay makes no Python call/event. No synthetic replay event is required.
Actual capture, launch and fresh-final-replay numerical behavior remain a hardware boundary.

`gate_v5.py:242-291` recomputes ordered operations and frozen picks; **:801-886** validates marker phase/order/index,
exact event keys/count/order, per-T paths, dense o/un children, conditional dense pr/Lt obligations and backend/build.
Missing in-order evidence and bad markers are INVALID; wrong/extra/reordered dispatch evidence is FAIL.

**Independent controls, avoiding circular fixtures:** the author's S4 and fake driver construct events using
`gate.expected_call`; they prove receipt-chain behavior, not agreement of the gate with real dispatch. My
`source_trace.py` instead extracts and executes the pinned candidate's actual `kernel_fn`, `dense`, `_after_attention`,
bucket/v18/RR/O1 predicates, the driver's actual `_HostCalls` class and the actual checker call-order functions.
Tensor arithmetic, device kernels, extension launches and numerical checking are inert CPU fixtures. Emitted events
come from the candidate source statements and call markers, never from `expected_call`. Prepared state/build maps
are fixture inputs; this is host-dispatch proof, not GPU execution evidence.

**MEASURED:** both exact disk controls PASS. Source-derived traces at **T=1..512** agree with the gate in each normal
warm/cold prepared-state fixture (`trace_recheck.log:2-5` and JSON). These are source-policy checks over nearby T,
not timing data or tuning of serving buckets. Focused disk mutations reject missing dense o/un, missing warm pr/Lt,
wrong picks, missing capture, incorrect capture flags and duplicate calls (`trace_results.json`). Extra/reordered
operations, invented names, wrong valid routes, backend and build are independently checked by `trace_extra_results.json`.
No active RR, Marlin, arbitrary table-state or both-scale-state hardware qualification follows from these controls.

### F3: CLOSED for candidate bookkeeping and gate classification

`cand_stack10rnx6w.py:15963-16020` records not-supported, rejected ids/tolerance and launch-error outcomes; **:15474-15477**
makes rejected/launch-error outcomes nonqualifying even beyond the structured-error check. The corresponding diagnostic
candidate changes are the same patch at the shifted locations. `gate_v5.py:676-697` validates the status/admission
relationship and rejects attempted failures; final-state facts must agree at **:783**.

**MEASURED real boundary:** `rr_probes.py` runs the real prepare with CPU build/repack fixtures, the real `_np_rr_check`
with tiny CPU tensors and a controlled `_after_attention` launch, the real `_prep_receipt`, the real driver's independent
`facts`, and the actual disk gate. This keeps failures in the actual ids/tolerance/exception code, not a hand-invented
receipt. Row events are constructed separately from candidate/driver/checker source as described under F2.

* Exact outputs: qualifying true, passed/vacuous status, disk PASS.
* IDs mismatch, numerical tolerance miss and launch exception: structured rr_check errors, qualifying false,
  `np_rr_ok=False`, no `rr_used_T`, disk FAIL.
* NP_RR off: not_supported with reason, no error, qualifying true and cold disk PASS.
* No rr_check admission: `np_rr_ok=None`, not_passed_or_not_run, qualifying true and cold disk PASS.

Evidence: `rr.log:2-8`, `rr_results.json` and the per-outcome artifact directories. All numerical launches are controlled
CPU fixtures. On WGS the exact positive check is vacuous for RR fusion, as the receipt explicitly says; it is not an
active-fused-RR test. Warm fixes the expected normal admissions/status more tightly, so lawful skip classifications
were tested at the cold boundary that admits them. No runtime RR acceleration or numerical qualification is claimed.

### F4: tuple grammar, negative counters and literal constants repaired; B2 remains

`gate_v5.py:205-226` checks inner tuple arity, all-string elements, bucket/name/value enums and duplicate keys.
Receipt violations are FAIL; malformed driver snapshot picks are INVALID. `:707-708` rejects negative selftest
counters. The strict decoder rejects literal NaN/Infinity in real files, including nested diagnostics; no traceback
PASS was observed. `schema_results.json` records CLI positive controls and receipt tuple arity/type/enum/duplicate,
negative-counter and nonfinite-file probes for both modes. These are focused new probes, not a rerun claim for the
complete author suite. Receipt mutations can also trigger stored-fact/expectation mismatch checks; their output
explicitly includes the new F4 grammar/count rejection. B2 concerns an independent missing decode case.

## Preserved candidate behavior and untested runtime boundaries

**MEASURED in-memory regeneration and independent AST comparison:** both candidates regenerate byte-for-byte through
`make_stack10r6.build`, without writing generated sources. Exactly four top-level definitions differ from their pinned
rnx5 parents: NP_VARIANT, `_np_rr_check`, `_np_qualifying`, and the added `_np6_rr_reject`. All other top-level ASTs,
embedded CUDA/C++ strings, arithmetic, precision code, routes and prepare/cleanup logic are unchanged
(`preservation_results.json`). This establishes preservation of the previously reviewed code, not new hardware proof.

Current source sites below refer to rnx6w:

* **One layout and terminal backend:** `_ma_prepare:13446` uses WGS-only retained streams/placeholders for accepted scales;
  `_np_layout_plan:15324` selects Marlin-only for rejected scales; prepare **:14791-14818** chooses the corresponding
  build set. `_np_release_agent_layout:15401` drops agent storage/guards before fallback bank construction.
  `_np_moe_backend:15367` checks the terminal backend against held storage; `_after_attention:16200` consumes it.
* **BF16 / tiny FP32 precision:** original FP32 router weights at **:14761**; eight-token threshold at **:16028**;
  FP32 normalization-before-dot helper **:16099-16113** and real consumer **:16232-16234** remain unchanged.
  Attention output rounding **:1066**, completed qkv/gate, o, pooler and unpooler BF16 rounding, MoE BF16 gate/up and w2
  boundaries are identical to rnx5w. NP_O1 stays false (**:15809**); gluev2/tuner enablement is rejected before threads
  start (**:14788**, helper **:15416**), preserving the TP-boundary restriction.
* **Threads:** only successfully started workers are tracked (**:14800-14805**); late joins occur before a returned
  receipt (**:14932-14936**) and BaseException uses `_np4_join_all` (**:14937-14939**, helper **:15497**). The in-process
  failure join is intentionally unbounded; the operational outer owner therefore still matters.

**MEASURED focused preservation controls:** healthy warm returns WGS only and qualifies; rejected scales return only
Marlin and do not qualify as the WGS path; sweep failure releases the agent and scratch guards; mandatory bank failure
raises; a late worker is joined before a nonqualifying fallback state returns. No fixture worker remains alive.
Changing informational `moe_pick` cannot change tested terminal routes. Diagnostic rnx6 reports its multiple tagged
representations and stays nonqualifying (`preservation_v2.log`, `preservation_results.json`). These are tagged CPU
layouts, not measured H200 allocations. Source identity preserves other already-reviewed partial-start/failure cases;
I did not rerun the broad unchanged suites.

The bad-scale warm expectation remains excluded from the sealed job because its sanctioned generator is absent.
Cold also has no such run arm. Both-scale-state **hardware** qualification remains ABSENT. Real retained tensor aliases
across layers, TP8/EP8 collectives, 60-layer storage, serving integration, compiler/memory ordering, real loader activation,
empty-cache hook positive control, cold no-build behavior, queued replays/sanitizers and H200 numerical/error rates
remain UNTESTED. There is no measured speedup in this review.

## Identity, evidence and reproducibility

`pins_before.json` / `pins_after.json` verify **46 identities and 24 release-manifest members**; `identity_drift.json`
is empty. All supplied candidate/generator/test, prereg, wrapper and manifest identities match before and after.
The root containment helper, checker/reference/checks/nvfp4, vendored loader/ninja, old candidate parents, author map,
prior Sol report and imported CPU test helpers are included in the snapshot.

| Identity | MD5, before = after |
|---|---|
| rnx6w | `57576f4278b7f570239cd0f2631bf603` |
| rnx6 | `339a1ebc314805682291d96ea8ec5d68` |
| generator | `30e4b88f3bdd09301ba4902ff79bc116` |
| supplied test | `6d0c0ca83709b96926ebd6c77ea95c69` |
| warm MD5SUMS | `b1a3166557415a47253fa1c3309459a3` |
| cold MD5SUMS | `2e95bd86e5fec45b51a3025f55cc7850` |
| warm prereg | `2060443c420acbcec1a9a0dffb332384` |
| cold prereg | `651a660ae9b7aae6704187988ad87073` |
| outer wrapper | `920edfb9b67d03ee5574c967cc490c06` |
| prior Sol review | `a2f6195d09cd4fd1eb667e755c0097ba` |

All CPU jobs used **actual `dev/gpurun`** through scratch `run_cpu.sh`: 8 GB MemoryMax, no swap, CPU lock opt-out,
stale-cleanup opt-out, empty CUDA visibility, disabled bytecode and private disk-backed caches under ignored `.cache/`
(root `.gitignore:6`). Each job has an outer 240-second cap. Candidate probes make CUDA initialization and extension
build entry points fatal; final candidate logs confirm CUDA remained uninitialized. No production driver, complete job
shell, compiler or positive-control build was launched. Wrapper tests substitute only owned small shell jobs. No global
pkill or unrelated cleanup was used. Job-shell source inspection retains rc/tee handling and the ordinary FAIL/job-rc-0
mapping; the inherited shell tails were not newly executed here.

The author **CLAIMS 128/128**, including 46 old-fail/new-pass, 14 new-only, 68 KEEP, and prior 65/65/selftests (pinned
repair map and author log). Those counts remain **author CPU evidence**, not this independent review's test count or
hardware evidence. I imported safe CPU fixtures and ran focused witnesses; I did not run the test main or its cleanup.

One preservation probe initially expected a late build to raise; the existing contract actually joins it and returns
a nonqualifying fallback. The original failed probe log is retained, and `preservation_v2.log` records the corrected
assertion against that documented contract. The initial trace controls used fixture RR/O1 predicates; the final
`trace_recheck` uses the actual extracted source predicates and agrees throughout. Neither refinement changes any
reviewed source or hides a release failure.

Reproduction: from repo cwd, use `bash <scratch>/run_cpu.sh .venv/bin/python <scratch>/<probe>.py` for candidate/trace/
RR/schema probes, and system `python3` for wrapper/pin probes. Use fresh scratch artifact directory names before
rerunning: owned fixture outputs are intentionally not silently reused. Inspect probe source first. Final results are
in `*_results.json` and accompanying logs; no hardware or network access is needed. B1 and B2 need new sealed package
versions and focused rechecks before a RUN-READY verdict. The candidate-source PASS stands separately.
