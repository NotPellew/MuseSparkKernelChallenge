# M0e offline packet: desk implementation and CPU evidence

**Sealed REPORT-ONLY packet, not GPU coverage or a serving-stage pass.** First `date -u` was
MEASURED 2026-11-08 10:16:04 UTC. Final numerical assertions in this document refer to the receipts under
`tests/out/`; future costs and durations are CLAIMED in PREREG.md. No GPU, Docker, VM, vmctl, OKC, weight
fetch, Git mutation, external messaging, or v5 edit was performed in this implementation task.

Patch md5: **MEASURED `6afbe2f6bdd6579f4c71f4873abf3877`**, byte-identical to v4, retained locally here.
Seal hashes are in `SEAL.json` and the final handoff, avoiding a circular hash of this report.
PINS.md5 is repository-root relative; MD5SUMS is packet-relative. Nothing in the older packets was resealed.
The last KB sections and the supplied prior reviews were read as source/CPU context, not current GPU evidence.

## Review findings and disposition

| defect/gap in the supplied scaffold or its proposed use | fix in this packet |
|---|---|
| Repeated widths (the low graph buckets also occur in T1..64) waste bounded time and complicate exact inventory. | Sorted unique width union, mechanically enforced. |
| No observed chunk/build path receipt; small-vs-main and family coverage can be assumed from a name or intended defines. | Extension proxy records each real ABI call's width/build; scorer independently constructs the chunk sequence and expected library names. Decode records actual defines as well. |
| decode-ka runs only T64, missing the small build; random bytes determine the family without a hard family gate. | T32 and T64 per family; explicit endpoints force each scale family; independently expected defines and library names are checked. |
| Sparse known answers can collapse to zero after stock-scale first rounding; a zero-vs-zero result is vacuous. | Exact one-hot magnitude 256, plus mandatory nonzero output per case. Strict original zero-difference expectation is kept. This remains sampled, sparse end-to-end coverage, not an exhaustive device decoder proof. |
| decode-ka uses only the patch's own oracle, leaving a shared decoding/rounding error invisible. | Compare the GPU and the module oracle to the independent FP64 stock-scale model, recording both difference counts. |
| No independent summary, exact inventory/type validation, malformed-result classification, or required exit records. Default JSON can emit NaN and stringify unsupported values. An exception leaves no check result. | Separate stdlib scorer recomputes all verdicts, validates domains, requires explicit nullable fields, rejects duplicate/missing inventory, and requires check exits. Strict atomic JSON; exception type becomes INCOMPLETE, never a caught mutant. Unparseable/nonfinite JSON is INCOMPLETE. Real FAIL is preserved beside incomplete work. |
| Global-scale needs an unspecified externally prepared artifact and builds/packs unused kernels; `ref_models` computes an unused second model. | Fixed native range contract and loader, two named derivation items/offsets; actual effective gain from a real norm. Direct stock-scale reference only; no unnecessary build/pack or pickled norm. No held-out/admission claim. |
| Mutants return booleans with no clean baseline or decision-bearing raw arrays; mixed routing faults are absent. | Clean block/mixed controls, full bias/excess arrays, inverse witnesses, three mixed-route mutants. One-sided excess and strict unchanged thresholds. Shared wrong-column semantics are a separate RECORDED observation. |
| A one-channel norm fault is assumed to cross an aggregate block gate. That is not generally guaranteed. | The expected rejection and dose are preserved; an uncaught fault is a real FAIL. No sensitivity claim is made before H200 execution. This limitation is exposed rather than hidden by changing the test. |
| library-id compare trusts the supplied expected_name, derives inventory from the builder, and can conflate malformed rank/identity evidence. | Optional cross-rank campaign removed from the executable CLI. Required single-device build/name checks are independently derived, but no library-id coverage is claimed. |
| guards replaces shared scratch and does not restore it, and can say PASS while ignoring arithmetic failures in its calls. | Optional guard campaign removed from the executable CLI and explicitly uncovered. |
| soak adds comparisons between replays, assumes eager/graph bit identity and lacks the retained paired configuration campaign. It must not silently stand in for established race qualification. | Optional soak removed from this bounded packet and explicitly uncovered; no race-free/determinism claim. |
| No bounded image/weight/runner/operator integration exists for this scaffold. | Exact-digest pull-never runner, fresh output/scratch/container, deadline clipping, independent GPU-container watchdog, metadata-only summary and fetch, checksum pins, ordered checks, timeout removal, no retries. |
| Kimi v4: idle acquisition can strand the flag before owner metadata/expiry setup succeeds. | New local guard copy refuses hostile metadata before touching the flag and installs rollback before acquisition writes; expiry, existing-flag restoration and acquisition failure are exercised on CPU. |
| New runner's initial integration omitted a summary on setup failure. | Fail-first injected overlay failure reproduced it. Cleanup now writes a receipt and runs the host summary on setup, numerical, timeout and normal paths. |

The earlier v1 defects listed in `serving/m0e_20261105/REVIEW_sol.md` (uninitialized norm, hard-coded offset,
wrong effective gain, empty mixed reduction) were already fixed in v4. Those fixes were retained or replaced
by the explicit native real-item loader; they are not represented as newly discovered defects here.

## CPU results and fail-first evidence

**MEASURED, one managed session:** `20261108T101649-m0e-offline-packet-2d606466b0b7`.
Full command output is retained in its managed artifacts. CUDA_VISIBLE_DEVICES was empty; no compiler or
GPU was called. Faked H200/docker responses in runner fixtures are test data only. Fixtures clone the packet
into private managed scratch and never acquire the real workspace GPU lock or touch the real idle flag.
Expected outcomes are the rule text (strict inequality, exact zero, complete inventory, missing is not null,
unknown is not STOPPED), not values obtained by running the scorer under test.

| suite | fail-first baseline | final result | receipt |
|---|---|---|---|
| summary and stop rules | MEASURED 3/25 pass, 21 failures + 1 error, exit 1 | MEASURED 25/25 pass | `fail_first_final_fixture.log`, `fixtures_final.log` |
| actual idle guard | MEASURED 2/3 pass on v4; hostile owner symlink strands flag, exit 1 | MEASURED 3/3 pass | `idle_before.log`, `idle_fixtures_final.log` |
| actual shell runner with fake commands | MEASURED 4/5 pass before setup-failure summary fix, exit 1 | MEASURED 5/5 pass | `runner_before.log`, `runner_fixtures_final.log` |
| extracted real session cleanup + fake absolute clock/stop | added regression coverage | MEASURED 6/6 pass | `operator_fixtures_final.log` |
| actual summary CLI on disk records | added regression coverage | MEASURED 7/7 pass | `summary_io_final.log` |
| total final fixtures | | **MEASURED 46/46 pass** | the five final suite logs |

The summary baseline is the initial scaffold integration that trusted `record['verdict']`, not a historical
claim that v4 had this separate summary module. Its exact tiny implementation is retained at
`tests/out/baseline_summary.py`; `M0E_FIXTURE_BASELINE=1` reruns the same final fixtures against it and v4's
unchanged stop plan. The original runner fail-first receipt predates the later warm/cleanup inventory
extensions; it is the actual initial execution receipt, not a reconstructed GPU run.

Development-only fixture mistakes: the first runner fake accidentally used a recursive PATH-based Python
shebang, so that managed invocation was cancelled; the fake now uses an absolute interpreter. An initial
extracted-cleanup fixture omitted its fake ssh/remote globals and raised NameError; those fake inputs were
supplied, with no product expectation changed. Those attempts are not product failures or passing evidence.
No numerical bound, fault dose or expected verdict was relaxed.

**MEASURED device identity:** `device_code_proof.json`, verdict IDENTICAL. The v4 proof was run read-only,
with its output redirected here, against a private tree built from this packet's patch. CUDA/C++ text,
CUDA SHA256, child source, every load_inline keyword, six define states and PDL all equal retained M0d.
CUDA SHA256 is `2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527`.
This is source/build-input identity; no SASS, compilation or physical execution was performed.
Static syntax receipts are in `static.json`. MEASURED `preparation_audit.json`: the actual preparation helper generated runnable pin/sync checks on a private repository clone; all checks passed, copied-operator drift was refused, start/waiver defaults stayed false, and v4 matched its original seal. Range shape-byte arithmetic and exact subset identity also passed. This is desk preparation, not a service/VM session.

## Budget, session and weight decisions

**CLAIMED expected GPU-min:** widths 3; handoffs 1; decode-ka 7 (including its four additional cold builds);
global-scale 2; mutants 2; shared startup/SC6 warm pair/fetch/stop 5; total 20. These are extrapolations,
not H200 measurements of this file. PREREG.md gives the basis, clipping and exact command deadlines.
Hard requested envelope 30 GPU-min; work cut at S+23 min, independent stop fuse at S+28 min, observation
ends S+30 min. A cloud failure is STOP_NOT_CONFIRMED; this cannot guarantee physical billing shutdown.

**Same-start answer: NO for the unchanged self-stopping v4/v5 operator pattern.** This packet is designed
for its own start. It neither alters v5 nor assumes its absolute stop fuse, exclusive locks or budget can be
reassigned. Its numerics-only waiver basis must be explicitly confirmed for this separate job before start.

**MEASURED plan arithmetic:** `manifest/fetch_plan.json` contains 14 native ranges totaling 1,811,961,856 B,
a strict subset of v4's plan at the same official/mirror identities. No weights have been downloaded here.
No leftovers are assumed because the inherited launcher removes its weight scratch. Accordingly, the runnable
plan fetches this subset tokenlessly on the VM; it does not adopt v5's mutable scratch. Weights never enter
results or git. The PC's HF token is never read or transmitted by this packet.

## Remaining unverified and intentionally omitted

- All actual H200 checks and their correctness/margins, including small/main handoffs, known-answer bits,
  real-weight reference agreement, and whether every mutant is caught. A norm-channel mutant may produce FAIL.
- Cold build duration, GPU/host memory peaks, image availability on the VM, native source match in the installed
  image, actual public-range accessibility and throughput, runtime module/library loading, and every expected cost.
- Live SSH recovery, systemd fuse/readback, clock skew, idle-script variant/lease failure paths beyond the CPU
  fixtures, daemon cleanup under device failure, exact remote inventory transfer and physical STOPPED latency.
- Full session end-to-end under real services; the CPU fixtures use fakes and extracted cleanup functions.
- Optional library-id across ranks, guard-page arithmetic/integrity, graph soak, swapped build configurations,
  other widths/families/seeds/offsets, real-weight mutants and startup, all serving stages, token counts/agreement,
  TTFT/throughput, full-model or EP8/TP8 serving, and any timing/speed claim.
- Exact sealed-byte cross-vendor review and the owner's explicit confirmation that the v5 numerics-only grant
  applies here, followed by separate start GO and fresh price. This document grants none of these.
