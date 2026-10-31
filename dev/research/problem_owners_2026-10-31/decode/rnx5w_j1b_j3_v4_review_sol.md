# Independent Sol review: rnx5w/rnx5 and J1b warm / J3 cold v4

Snapshot: **2026-10-31 18:15:41 UTC / 19:15:41 CET**, after live `date -u`.
Blind review: no new rnx5 peer report read or compared. The pinned author repair map, pinned prior Sol v3 report,
and original rnx3 Sol/Kimi reports were regression leads, not accepted proof. Report MD5 is recorded externally
in `rnx5w_j1b_j3_v4_review_sol_scratch/REVIEW_SEAL.json` before any peer comparison.

| Artifact | Separate verdict at this review's boundary |
|---|---|
| rnx5w | **NEEDS FIX for qualifying-base bookkeeping** (F3). One retained layout, terminal dispatch, tiny FP32 router and preserved BF16 math **PASS at source/CPU scope**. No GPU numerical failure is asserted. |
| rnx5 | **DIAGNOSTIC ONLY / NONQUALIFYING**, as intended. No source regression found in its diagnostic layout/dispatch policy; it cannot qualify as a serving base. |
| J1b warm v4 | **NEEDS FIX / NOT RUN-READY** as the declared qualifying correctness job (F1, F2, F4). |
| J3 cold v4 | **NEEDS FIX / NOT RUN-READY** (F1–F4). |

These are correctness-only jobs: no performance A/A, P4 clock or nsys prerequisite is invented here. There is no
hardware action, base promotion, ALLOWED_BASES change, judge check or submission approval.

## Minimal causal blockers

### F1 — HIGH, both jobs: the new deadline stops supervising before publication/cleanup, and wrapper signals orphan the session

**Sites:** `dev/research/portable_jobs_2026-10-31/j1b_v4/j1b_run.sh:25`–`:29` supervises only while `$BG` exists;
`:39`–`:43` waits for that process, copies the entire job log to stdout, then checks/kills survivors. There is no
TERM/INT/HUP/EXIT cleanup trap. `:18`–`:24` starts work and acquires the SID before the deadline clock starts.
Both jobs use this same wrapper.

**MEASURED actual-wrapper CPU proof:** `wrapper_probes.py` runs the unchanged wrapper with owned shell jobs,
private PID files, unique output directories and a private git-denial stub (no real git). With a declared
one-second deadline, the job exits after writing a large log and leaving an owned background child. The parent
deliberately does not drain the wrapper's stdout pipe. The wrapper blocks at the real `cat "$LOG"`; it is still
alive after the probe's four-second bound, with the child alive and no cleanup/verdict. Evidence:
`wrapper_results.json:34`–`:40`. The cause is ordinary output backpressure, not a fake cat implementation.

In a separate probe, TERM to the wrapper exits it with signal status while its own job session remains alive
(`wrapper_results.json:26`–`:32`). The probe then kills only its recorded owned PID/process groups. No unrelated
cleanup ran. This matters to cancellation/disconnection and to the claim that the wrapper is the final deadline
owner, especially when prepare is legitimately waiting on unbounded compiler cleanup.

**Positive controls:** a clean job preserves PASS/exit zero; a hung job is killed and returns INVALID; an ordinary
same-session survivor is killed and invalidates the result (`wrapper_results.json:2`–`:24`). Thus v4 fixes the old
unwrapped inner cp/tee/rm gap while the job is running; it does not enclose its own final path.

**Fix direction:** keep deadline/ownership supervision alive through cleanup and final publication; install
signal/exit cleanup immediately after launch, clean before forwarding a potentially blocking log, and make final
publication bounded. Validate cancellation and backpressured output with these valid controls. No kernel watchdog
or candidate process machinery is needed.

**Declared setsid limitation, assessed separately:** an owned `setsid sleep` escape produces wrapper PASS/exit zero
with the escaped child alive (`wrapper_results.json:42`–`:48`). This contradicts an unrestricted “no survivors”
interpretation. No setsid/start_new_session call was found in the reviewed vendored SGLang compile sources or the
installed torch cpp-extension helper. Therefore escape alone is a **conditional release-containment limitation**,
not evidence that the fixed candidate normally escapes. A cgroup/process-tree owner would close it; otherwise
the release must explicitly restrict the supported child chain and not claim containment beyond the session.
The signal and publication failures above already block the supplied standalone wrapper without assuming escape.

### F2 — MEDIUM, both gates: route evidence can omit required operations/capture calls or duplicate calls and still PASS

**Sites:** `j1b_v4/gate_v4.py:603`–`:604` only checks stored event count against the self-reported count;
`:605`–`:670` validates events independently; `:671`–`:673` requires only some layer/qkv/pr/moe event, with no
per-call grouping, order or multiplicity and no required dense o/un operations. `:657`–`:658` checks that BFP is
available when reported, not that an admitted frozen BFP pick actually ran. Event `pick` is typed but never
compared to receipt `mm_pick` or candidate policy. `:661`–`:670` enforces some v18/Lt routes only if the matching
event remains present.

**MEASURED disk-boundary proofs:** both real gates PASS when every dense event is removed, including o/un and
the large-T Lt pr event (`adversarial_v2.log:3`, `:20`). Both PASS duplicated traces, a qkv pick named
`invented_pick`, and BFP qkv changed to mm (`:4`, `:6`–`:7`, `:21`, `:23`–`:24`). Cold also accepts invented
dense operation names (`:22`); warm happens to catch this variant through its mandatory Lt event rule.

`final_parser_probes.py` supplies a correctly shaped control with one complete eager cycle and two complete graph
cycles (pre-capture warm call plus capture, as the actual checker runs). Both gates PASS that control, but also
PASS removal of a graph cycle and duplication of an eager cycle (`final_parser_results.json`, corresponding named
records). These are coherent evidence mutations, not allegations that the current driver fabricates results.
They demonstrate that the advertised missing/duplicate/invented-trace obligation is not implemented.

**Positive controls:** missing moe events are INVALID, event T/backend mismatches reject in the focused suite,
and independently changed final error state/stored receipt FAIL (`adversarial_v2.log:9`, `:13`–`:14`, `:26`,
`:30`–`:31`). R3's new final-receipt reread and ordinary state-change detection do work.

**Fix direction:** identify each host call/capture phase and validate the exact operation sequence/count and
branch-required children for the pinned source. Derive route expectations from the recorded prepared picks and
availability, including actual o/un and Lt obligations, and validate pick/name enums. Reject incomplete/truncated
evidence instead of allowing a self-declared prefix. This concerns qualification evidence, not arithmetic speed.

**Replay limit is not itself a new blocker:** `local_check.py:114`–`:138` really warms, captures, refills static
inputs with a fresh seed, replays and checks the final replay outputs. Host Python dispatch/tracing does not run
during `g.replay()`. Under immutable captured routes, absence of Python replay events is expected; graph nodes and
final numerical checking are the relevant hardware boundary. Do not demand synthetic replay host events.
Likewise one-directional rr/o1 trace checks cannot hide enabled RR/O1 in the normal rnx5w arm: source and its warm
expectation pin both off; diagnostic rnx5's RR coverage remains only conditional.

### F3 — MEDIUM, rnx5w receipt and cold job: an admitted RR numerical-check rejection remains qualifying and cold PASSes

**Sites:** `cand_stack10rnx5w.py:15984`–`:16000` disables RR and returns on ids/tolerance/exception failures without
a structured attempted-check error. `_np_qualifying:15435`–`:15475` does not inspect `np_rr_ok=False` or a missing
passed RR result. `gate_v4.py:454`–`:464` requires inverse completion only for pr_check and requires merely a
non-None rr boolean when rr_check was admitted; `:483`–`:494` allows a non-passed RR check when no RR T is used.
`BAD_COLD:73` excludes `RR off`; warm includes it and also pins a passed vacuous check.

**MEASURED actual-boundary proof:** `rr_boundary.py` runs real prepare with the author's CPU build/repack fixtures,
then the **real** `_np_rr_check` with tiny CPU tensors and an owned `_after_attention` launch fixture. Its negative
arm returns a numerical disagreement on the second call. The real helper prints `rel out 2.00e+00 ... RR off`,
sets `np_rr_ok=False`, and records no structured error. The **real** `_prep_receipt` still stores
`qualifying=true`. The **real driver `facts`** reads that state, and the **real cold disk gate** accepts the actual
receipt and observed facts plus the actual rejection log: PASS. Evidence: `rr_boundary.log:2`–`:3` and
`rr_boundary_results.json` (valid arm then tolerance arm). Hardware builds, matmuls and correctness rows are
fixtures; the rejection, receipt, qualification, independent state extraction and parser are real source.

**Controls:** the same chain with matching outputs PASSes; warm rejects this tolerance arm. A real helper exception
also leaves the source qualifier true, but cold catches its literal `failed` log phrase and FAILs
(`adversarial_results.json:222`–`:246`). The finding is specifically the admitted numerical rejection that escapes
both structural and text gates, not a claim that all exception logs pass.

**Fix direction:** record attempted RR launch/numerical failures as structured check outcomes and make them
nonqualifying; require an admitted check to have a passed result or explicit supported skip/error. Distinguish
non-admission from a failed attempted check. Keep lawful RR-off fallback. On normal WGS RR is never consumed, so
this is **qualification bookkeeping**, not evidence of an active bad RR path or a new portability defect.

### F4 — LOW/MEDIUM, schema completeness: known nested receipt values still admit malformed/non-finite facts

**Sites:** `gate_v4.py:99`–`:100` gives mm_pick only `list[list]`; `:500` accepts any signed integer attempt count;
`:161`–`:174` checks listed field types but does not recursively validate otherwise accepted nested fields.

**MEASURED:** both gates PASS a known `mm_pick` entry `[NaN, "qkv", "bfp"]` in receipt and observed snapshots, and
both PASS `bfp_selftest.attempted=-1` (`final_parser_results.json`). Both also accept a NaN extra diagnostic
`moe_worst` receipt value (`adversarial_v2.log:15`, `:32`). In contrast required elapsed/budget/phase fields reject
nonfinite values, and omitted required bfp/np_rr_ok fields reject in the focused suite.

**Fix direction:** validate inner tuple arity/types/enums and nonnegative counters; reject non-standard NaN/Infinity
at JSON decode, or explicitly separate unrestricted diagnostics from qualifying facts. This does not demonstrate
non-finite GPU output acceptance. The malformed known route-control entry overlaps F2 and prevents claiming a
fully strict qualifying receipt schema.

## R1–R7 repair disposition

| Prior finding | Current exact-source/CPU disposition |
|---|---|
| R1 nested BFP/pr-check failures | **CLOSED for the requested BFP/pr scope.** Actual self-test launch errors reach structured errors; independent zero-output tolerance probes also do so. Choice drops and pr_check errors/changed picks are now receipts and reject. F3 is a remaining adjacent RR boundary, not a denial of this repair. |
| R2 gate-output tee status | **CLOSED.** Both actual shell tails propagate driver timeout/signal, driver tee and gate tee failures to INVALID/exit 3. Ordinary numerical FAIL remains FAIL/job exit zero. |
| R3 stored receipt/facts and actual routes | **PARTIAL.** New receipt_post reread, directly observed mutable errors/coverage and route events work. Exact operation/capture evidence and frozen BFP picks remain open (F2). |
| R4 typed schema/admission | **PARTIAL.** Required top-level state/receipt fields, finite phase triplets/durations, exact MoE coverage and many inverse admission checks work. Admitted RR rejection F3 and nested known-field schema F4 remain. |
| R5 whole-job deadline | **PARTIAL.** Active job session timeout and same-session survivor cleanup work. Wrapper signal/final-publication containment F1 remains. |
| R6 loader/control/interpreter | **Source repair substantially complete; bounded limitations below.** Hook pins/call-site compatibility are enforced before candidate load; control rc, records, ninja hash and final interpreter identity are gated. Real empty-cache positive control/runtime behavior untested. |
| R7 malformed artifact/taxonomy | **CLOSED for the requested API/classification.** Wrong-typed info becomes INVALID/rc 3; no traceback PASS. Final receipt change is FAIL; printed/stored receipt mismatch INVALID, as newly preregistered. F4 concerns accepted nested values rather than escaping the API. |

**R6 boundary detail:** driver `:376`–`:379` checks the installed loader/ninja hook before `lc.load_module` at `:397`.
Pinned vendored loader uses `_build_lock` at `loader.py:147` and `ninja.build` at `:178`; their actual file hashes
match the gate constants. The control's rc and actual nonempty records are checked at gate `:684`–`:697`.
However `--python-pin` goes to the **post-work gate**, not the driver; equality is checked at `:699`–`:709`, after
candidate execution. Python selection is repeated through `$PY`, rather than launching its resolved pinned path.
This is not full interpreter enforcement before load. In an unchanged job environment the final gate prevents
a changed interpreter from qualifying, so I do not make a separate false-PASS blocker of the disclosed late check.
If pre-load interpreter closure is a hard release obligation, pass/enforce the pin in every driver before load.
No actual H200 Python/SGLang/library/build closure or empty-cache control was executed here.

## Preserved portability and honest fallbacks

All candidate locations below use rnx5w. Both candidates regenerate **in memory byte-for-byte** from their pinned
rnx4 parents through the real generator, without writing any generated candidate. Independent AST stripping shows
`dense`, `kernel_fn`, `_after_attention` change only by guarded trace statements. Other math/source bodies are
unchanged (`source_and_bfp_results.json:2`–`:38`). NP5_TRACE defaults to None; no runtime/timing gain is inferred.

* **One MoE representation:** `_ma_prepare:13445` uses WGS-only code/scale streams in slots 12/13 for the accepted
  suffix, with 16-byte placeholders elsewhere. `_np_layout_plan:15323` selects Marlin-only for rejected scales;
  prepare `:14730` onward skips agent builds/repacking there. Failing/unvalidated agent routes release the agent
  layout and scratch guards before mandatory Marlin construction (`:14888`–`:14901`, release helper `:15400`).
  Real CPU-fixture prepares in the supplied/inherited preservation checks cover healthy warm/cold, rejected scales,
  build/sweep/coverage/non-admission failure and mandatory-bank failure. Returned layout facts remain lawful.
* **Terminal backend:** `:15347`–`:15377` requires complete planned checks and a held layout; `_after_attention`
  uses its terminal backend and the layer suffix at `:16180` onward and `:16225`–`:16238`. Informational moe_pick
  cannot revive a rejected agent. Diagnostic rnx5 holds multiple representations and always qualifies false.
* **BF16 boundaries preserved:** attention PV rounding via `pr8:1061` and finalizers; completed qkv/gate rounds at
  `:13815`–`:13820`, o at `:14166`, pooler at `:14195` (router stays FP32), unpooler at `:14440`; MoE gate/up and
  w2 use `yb16`, including WGS `:8229`, `:8245`–`:8246`. Disabled gluev2 branches are guarded by raises.
* **Tiny router:** original FP32 weights at `:14760`, threshold eight at `:16008`; `_r_rstd_k` normalizes the FP32
  stream before `_r_logits_k`'s dot (`:16014`–`:16046`); the real consumer replaces routing at `:16212`–`:16214`.
  O1 stays false (`:15805`), avoiding pre-TP norm sums. NP_TUNE/forced/table gluev2 enablement is rejected before
  build threads; both switch outcomes are either lawful fixed paths or explicit rejection, not silently promoted.
* **Workers:** initial started threads are tracked, joined before return, and joined on BaseException/mandatory
  failure/partial-start failure (`:14800` onward, `:14931`–`:14938`, helper `:15493`). The scoped v18 executor is
  unchanged. The retained CPU regression exercises late/partial-start failures with simulated builds; earlier
  independent deterministic-Event evidence is consistent with the unchanged cleanup. No real compiler/device hang
  was exercised; the in-process join is intentionally unbounded and needs F1's real outer owner.

Rejected-scale Marlin source behavior is supported, but its expectation is explicitly excluded from the sealed
warm run: no sanctioned bad-scale generator exists. J3 also runs only the normal-scale expectation. Neither job
qualifies both switch states on hardware. Actual multi-layer storage/caller alias release, collectives, TP8/EP8
and serving behavior remain untested.

## Evidence, identity and reproduction

Writes are only this report and its new assigned scratch. No source/package/helper repair, real git, network,
installation, compiler, CUDA initialization, GPU, H200/SSH/VM/queue/okc action, external message or child agent ran.
All CPU test launches used **actual `dev/gpurun`** through scratch `run_cpu.sh`, with OKC_NOLOCK=1, OKC_MEM=8G,
OKC_SKIP_STALE_LOCK_CLEANUP=1, MAX_JOBS=1, CUDA visibility empty, bytecode disabled and private disk-backed caches
under ignored scratch `.cache/`. CUDA lazy initialization and extension builds were made fatal in candidate probes;
`torch.cuda.is_initialized()` remained false. Module imports were CPU-only, prepare builds/packing/launches mocked.

**MEASURED CPU evidence:**

* `safe_author.log:128`–`:129`: **65/65** selected supplied candidate/gate checks met old/new/KEEP expectations,
  including the embedded preservation suite. This is deliberately **not a claim to have rerun all author 84**:
  `test_jobs` contains process-global `pkill -f "sleep ..."` cleanup, incompatible with the no-unrelated-cleanup
  scope. Those jobs were replaced by owned-PID actual-wrapper/tail probes. Author 84/84 remains author evidence.
* `selftest.log`: all eight named selftests and final ALL PASS. A private git-denial executable makes the reviewed
  scripts' root lookup fall back to the already known cwd; no real git invocation ran.
* `tail_results.json`: both actual source tails, real disk gates, PASS/FAIL controls, PASS-then-timeout/signal and
  both tee failures. `T0=0` in this shell fixture makes its printed job-age field synthetic and irrelevant.
* `adversarial_results.json`, `final_parser_results.json`: parser acceptance/rejection mutations plus controls;
  `source_and_bfp_results.json`: regeneration/AST and actual BFP tolerance controls; `rr_boundary_results.json`:
  actual RR-to-receipt-to-independent-facts-to-gate chain; `wrapper_results.json`: ownership/publication probes.

One scratch rerun initially stopped on its own existing artifact directory; the final rerun uses a new artifact
directory. One source-inspection helper initially passed a Python list to ast.dump; the corrected helper passed.
These were probe errors, with their original logs retained, not changes to reviewed code or acceptance criteria.

`pins_before.json` / `pins_after.json` independently enumerate **86** source/dependency identities, the three
manifests and **23** manifest members. All release manifests/members, candidate parents, checker sources, vendored
loader/ninja, author map and prior pinned review match their expected hashes before and after. One administrative
file changed concurrently: OWNER_AUTONOMY acquired a provider-routing banner (7371d6b4… -> 4c8bb4ad…);
`identity_drift.json` records it. I read the new banner and routing policy; it has no effect on this no-child Codex
review. No executable or declared release dependency drift was accepted.

| Identity | MD5, before = after |
|---|---|
| rnx5w | `2c8233043f6f2ccb0215dc0b0df7d4a4` |
| rnx5 | `48ae98287140375f32b1e404d1d52b6f` |
| generator | `ee0acffdc432e99e0c1e6d2e34c575a3` |
| supplied CPU test | `3dbcd2d4477b9f80a45f7ed87285d1bc` |
| MD5SUMS_stack10r5 | `1c8101e59a8604dd4d12ad4103f996e9` |
| j1b_v4/MD5SUMS | `d040c7c60dcbcce953a212eccb732b45` |
| j3_cold_v4/MD5SUMS | `cad15a4750f5ca8afcc88dbd49aa9f22` |
| warm prereg | `57322cd077cd6200f7758556c175465f` |
| cold prereg | `aedf73e3cfc99ebd93178cc7b9d93044` |

To replay, use a fresh subdirectory inside the assigned scratch and adjust output roots first (fixtures are
intentionally not silently reused). Run each Python script via `bash <scratch>/run_cpu.sh .venv/bin/python
<script>` from repo cwd; parser/pin/wrapper scripts also support system python3. The selftest runs under that
same wrapper. Read the probe source before replaying; no installation or hardware action is required.

**Qualification boundary:** source/CPU PASS is not runtime qualification. The exact scored row key matrix,
capture/fresh-final-replay checker source, rc/tee handling, final state reread, precision and one-layout source
preservation are real improvements. Real loader activation/control, actual scale switch states, cold no-build,
H200 numerics, queued-replay stress/sanitizers, compiled memory ordering, prepare duration and serving remain
UNTESTED. Current qualifying-base/job verdicts remain NEEDS FIX as stated above.
