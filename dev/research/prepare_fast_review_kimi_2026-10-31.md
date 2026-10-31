# Independent review: prepare_fast generator, scheduler, and diagnostic draft

Reviewed 2026-10-31; probe completion 12:44:56 UTC. This is a NEW source/CPU-scope review, not a continuation and not another review of base F1-F6 or J2. No candidate was emitted or promoted. The corrected rnx3w remains an unreviewed successor here and was not used as an approval input.

Only this report and `/tmp/prepare_fast_review_kimi_2026-10-31/` were written. No code fixes, git, GPU/compiler, torch import, H200/SSH/VM/queue/okc, installs/downloads, external messages, or subagents were used. Python was run with `CUDA_VISIBLE_DEVICES=""`; the CPU tests use AST extraction and fakes, never a candidate-module import.

## Overall verdict

**NEEDS FIX before this generator is used for successor emission.** The six current diagnostic artifacts reproduce exactly and their declared source changes are consistent with the reviewed rnx2/rnx2w snapshots, but the generic AST verifier is fail-open (F1), scheduler startup cleanup is not exception-safe (F2), and the approval record is not a versioned approval guard (F3). A late compiler failure also leaves contradictory receipts (F4).

The existing old/unapproved emission refusal works and `APPROVED_BASES.json` is still empty. That does not cure the generic guards that a later approved-successor emission would rely on. All numerical, real-compiler, memory/time, SASS, and H200 claims remain held.

## Severity-ranked findings

### F1 — HIGH / successor-emission blocker: AST postconditions accept no-op, incomplete, and duplicate-shadowed output

**Sites:** `problems/decode_layer/prepare_fast/pf_patch.py:253-269`, `:272-302`; `problems/decode_layer/prepare_fast/pf_extract.py:90-98`.

`verify()` checks only subsets:

- `changed <= exp_changed` and `removed <= exp_removed` (`pf_patch.py:280-283`);
- added nodes are restricted by **name only** (`:284-288`), not required to equal the exact expected set;
- protected nodes are checked only if present in the base (`:294-299`), so absence is silently accepted;
- repeat-numbered top-level keys plus name-only addition checking permit a pre-existing scheduler helper to coexist with a newly inserted definition instead of rejecting the collision.

**Concrete triggers and measured boundary proof:** `/tmp/prepare_fast_review_kimi_2026-10-31/probe.py`, output `probe.log:130-154` and `:43-50`:

1. `verify(src0, src0.text, items, ...)` returned `problems=[]` with zero changed/added/removed nodes for items 1, 3, and 1+3. Thus a completely unpatched result satisfies the alleged postconditions.
2. Removing the top-level `kernel_fn` and running the item-3 build still returned `problems=[]`; `must_equal` had no `kernel_fn` entry.
3. Adding a successor-private top-level `_PF_ACTIVE` before `prepare` produced two `_PF_ACTIVE` definitions after item 1 and still returned `problems=[]`. This is the duplicate/wrong-scope-shadowing class that the barrier must reject, even though this particular insertion order makes the new definition win.

This does **not** show that the six current artifacts accidentally omitted an edit; their independent byte regeneration passed. It shows that the generic verifier cannot establish that fact by itself and can accept a future partial generator or successor collision.

**Cheapest regression proof:** keep the three probes above as negative generator tests; no scheduler or compiler is needed.

**Fix direction:** require exact equality, not subsets, for the expected changed/added/removed sets; require every protected node to exist and match; reject pre-existing names introduced by the scheduler/_gld extraction and reject duplicate/shadowed definitions in the final relevant namespace. A no-op, missing protected node, or collision must fail before any output. Keep exact scoped anchors; do not loosen them for rnx3w.

### F2 — HIGH: thread-construction/start failure masks the original error and skips arch-env/global cleanup

**Sites:** `problems/decode_layer/prepare_fast/pf_sched_block.py:136-152`, `:282-311`, `:397-401`.

`start()` sets the architecture environment and `_PF_ACTIVE` before creating/starting workers, and appends every `Thread` object to `self.threads` before knowing whether `th.start()` succeeded. `close()` then blindly calls `join()` on every object. Python raises `RuntimeError("cannot join thread before it is started")` for an unstarted object. The raise occurs before environment restoration, `closed=True`, and `_PF_ACTIVE=None`. In the actual `prepare()` wrapper, that cleanup exception can also replace the original prepare/start exception.

**Concrete trigger:** resource exhaustion or an injected failure on the second `Thread.start`, after the first worker started. This is precisely an error path for which the brief requires complete lifecycle cleanup.

**Measured boundary proof:** `probe.py` drove the real scheduler with a deterministic second-start failure and released the first worker by an event. `probe.log:121-129` records:

- initial error `RuntimeError('injected thread.start failure')`;
- close error `RuntimeError('cannot join thread before it is started')`;
- `TORCH_CUDA_ARCH_LIST` still `9.0a` instead of `PREVIOUS`;
- `closed=false` and `_PF_ACTIVE` still pointing at the scheduler.

No worker remained alive after this particular close error; the finding is cleanup/exception correctness, not a fabricated live-thread result. Ordinary successful, dependency, promote, cancel, not-admitted, and prepare-error paths did join their workers in the CPU tests.

**Cheapest regression proof:** the existing deterministic two-worker start-failure probe, asserting original-exception preservation, restoration of the previous environment, cleared active scheduler, and no live workers.

**Fix direction:** track successfully started workers separately and join only those; make cleanup `finally`-based so environment/active restoration happens even if one join fails. Preserve the primary start/prepare exception while reporting cleanup failures secondarily. Make a repeated close after a partial startup safe.

### F3 — HIGH / policy barrier: approval is bare-hash presence, with no versioned record validation and a base-hash TOCTOU

**Sites:** `problems/decode_layer/prepare_fast/pf_patch.py:306-318`, `:346-351`, `:354-375`.

`approved()` turns any `{"approved": [{"md5": ...}]}` entry into an accepted record. `main()` checks only `rec is not None`; it does not validate corrected-base status, review references, explicit approval, a schema/version, or the reviewed generator/scheduler tool closure. The manifest records tool hashes, but the approval decision is not bound to them.

**Measured boundary proof:** in isolated scratch, `approved()` accepted a record containing only the rnx2w md5 (`probe.log:37-42`). No candidate emission was performed. The real approval file remains empty, so this is a latent successor-gate defect, not a claim that current emission succeeded.

There is also a source-visible time-of-check/time-of-use gap: `main()` hashes the base at `pf_patch.py:364`, approves that value, then `build()` reopens and rereads the base at `:307`. A concurrent replacement between those reads can cause emission of text whose hash was never approved. The later manifest would describe the replacement, but it does not retroactively enforce the gate.

**Concrete trigger / cheapest proof:** for the record issue, the completed bare-record probe suffices. For the double read, a scratch-only second-read substitution test should assert refusal before output; the two independent reads are already explicit source proof and no candidate emission is needed to establish the race window.

**Fix direction:** use a strict, versioned approval schema with reviewed/sealed successor hash, required review/approval references, and approved tool-closure hashes/version; reject malformed or duplicate records. Read the base bytes once, hash and parse those same bytes, and reassert the content hash immediately before any write. Keep the current old/unapproved refusal ahead of diff/manifest/candidate creation.

### F4 — MEDIUM: a first-batch build that is late and then fails is missing from top-level `builds_err`

**Sites:** `problems/decode_layer/prepare_fast/pf_patch.py:184-189`, `:201-205`; `problems/decode_layer/prepare_fast/pf_sched_block.py:195-200`, `:237-268`.

`join_group()` snapshots failures at the deadline. A task still running then is put only in `_pf_late`; if it raises afterward, `_worker` records the exception in the scheduler task, but the generator never merges that final error into `np_failed`/`errs`. Although `close()` runs before `_prep_receipt`, the top-level receipt therefore says no build error while the adjacent prepare_fast receipt says `state="error"`.

**Concrete trigger and measured proof:** the real extracted rnx2 prepare/scheduler was held at the tiny-MoE build past `NP_BUILD_S`, then released at the genuine-bank boundary with an injected compiler exception. `probe.log:111-119` (and raw receipts at `:33-34`) shows:

- top-level `builds_late=["_moe_tiny"]`, `builds_err=[]`;
- prepare_fast `_moe_tiny.state="error"`, `err="OSError('late tiny compiler failure')"`;
- `ma_ok=false` and no live workers at return.

Backend disablement remained conservative; the defect is receipt completeness and the base/delta diagnostic comparison, not a newly enabled backend.

**Cheapest regression proof:** retain this event-gated late-then-fail lifecycle test and compare both receipt levels.

**Fix direction:** after the final join and before `_prep_receipt`, merge final first-batch scheduler errors into the top-level failure set (or derive that receipt from final task states) without changing the established late-build dispatch policy.

## Separate verdicts

### Source preservation and identity: current artifacts PASS in source/fake scope; generic guard FAILS per F1

MEASURED by `/tmp/prepare_fast_review_kimi_2026-10-31/artifact_check.py` (`artifact_check.log:17-72`): all six delivered `.delta.diff` and `.manifest.json` pairs regenerated **byte-for-byte** from the pinned bases and tools. Result md5s matched the manifests, including rnx2w item 1 `953dd39ef8623f953c95453bb70a165e`, item 3 `1cbbe7cf904659f6ef4f77192e2f15ac`, and items 1+3 `07033942d115c529504d27b9923fbd79`.

The actual invoked chain was traced, not inferred from raw source equality:

- `_np2_v18_prepare` -> `_np2_v18_load` -> `_np2b_v18_prepare` -> its four consumer jobs;
- `tt_lt_prepare_cublaslt` -> `tt_lt__lt_state` -> the unchanged `tt_lt__lt_build` and unchanged `tt_lt__LT_CPP`;
- qbig/olayer/rl consumers -> the same builders now sharing scheduler/consumer once-cells;
- `_gld_lt_prepare` -> extracted `_gld_lt_build`, with the original and extracted `load_inline` call ASTs exactly equal (`probe.log:51-109`).

The base has nine syntactic `load_inline` call sites; `_build` is not part of this prepare batch, while the four MoE kinds invoke the shared `_ma_ext` site as selected. The real extracted prepare under fakes recorded 11 calls for rnx2 and 8 for rnx2w with equal name/source/flags/kwargs to the base. `tt_lt__lt_build` KEEP identity is intact; unchanged `_gld_lt_prepare` AST is not the right comparator after extraction.

No current change to reference/comparator logic, mandatory correctness checks, BF16 activation boundaries, FP32 router behavior, TP boundaries, or device-code strings was found. No new layout, validation trimming, or lazy timed JIT was introduced. These are AST/fake-loader conclusions only: real torch cache/version behavior, real compiler identity, and SASS equality were not measured.

### Approval barrier: current old/unapproved refusal PASS; future versioned gate FAILS per F3

`pf_patch.py:365-375` refuses old/unapproved bases before `build()`, output-directory creation, or any diff/manifest/candidate write. The delivered generator tests exercised that refusal in temporary directories. The reviewed `APPROVED_BASES.json` is empty (`e336d840a5dd1e9c7fdd6446c4aaab1d`), and no rnx2/rnx2w/rnx3w candidate was emitted by this review.

### Lifecycle and exception behavior: ordinary CPU paths PASS; overall FAILS per F2/F4

The delivered suite and source trace support bounded workers, device-bound builder execution, architecture env set before normal worker starts, once-cell owner/joiner behavior, same exception rethrow, dependency skip propagation, consumer promotion, cancellation of unstarted work, close joining started work, and next-prepare retry of failed once-cells. `add()` requires dependencies to precede dependents, so the accepted graph cannot contain a dependency cycle; no normal-path deadlock was found.

Only **serialized per-layer prepare** is assumed. This review makes no concurrent/reentrant prepare or multi-device process guarantee. `PF_WORKERS=5` is fixed in the delivered block; fake zero-time records say nothing about safe real compiler RAM/CPU use or wall-time savings.

### Item 3: declared delta PASS in source/fake scope; guarantees conditional on corrected successor and real loader trace

The delta removes `_sgl_jit_probe`, `SGL_JIT_PROBES`, `SGL_CRASH_FLAG`, and the two eager warm-bank branches. It leaves the genuine `!ma_ok` and `np_moe_bad` mandatory-bank paths in place. Healthy rnx2w drops the optional bank and retains the WGS representation; a genuine fallback still builds one bank exactly as the base policy dictates. Non-admission remains distinct from an attempted compiler error.

The two expected failures are old-base defects, not generator qualification: F2 can return with neither valid backend after mandatory-bank failure, and F3 can leave unchecked MoE builds enabled when checking is not admitted. The delta does not repair them and must not be used to approve those bases. Healthy multi-layer/fallback representation policy and no-backend behavior remain conditional on the corrected successor.

The remaining SGLang imports (including the v18 unquant import) mean a broad real-world claim of “no SGLang JIT attempted” needs an actual loader-entry trace. Removing the explicit probe/bank is source-proven; a process census showing no nvcc is not sufficient to prove no attempt.

### Diagnostic plan: DRAFT is NOT RUN-READY

The draft has the right causal skeleton: corrected A plus independent A2, separate B1/B3/B13, a worker-count arm, fresh-process balanced rotations, cold/warm cache separation, path gates, and raw per-build/lane records. Material preparation still required:

1. **Exact dispatch and no-attempt proof:** instrument actual SGLang JIT loader entry points, not only nvcc command lines; log all `load_inline` identities and assert the intended per-T MoE/backend, bank/layout, v18, and Lt dispatch after prepare and again in analysis. Distinguish optional non-admission from an attempted/failed compile.
2. **Cache regimes:** prove the actual cache directories and warmth/coldness, keep warm-ups out of measured ext dirs, and add an all-warm regime for reuse/overhead. Keep the SGLang-cold >300 s arm descriptive with its external 1500 s cap; do not turn it into an intrinsic prepare bound.
3. **Paired analysis:** use per-block paired effects with an absolute A/A-derived band and a sealed statistical rule; the current per-arm medians plus “larger arm’s range” are not a sufficiently precise paired readout. No re-rolls or selective invalid-block replacement.
4. **Resource evidence:** record actual cgroup/CPU affinity and memory limits, available memory, compiler-process counts, and process-tree/cgroup peak RSS. A 100 ms sampler alone can miss peaks. Pre-register lower-worker arms rather than declaring an unmeasured lower count “the answer” after a memory failure.
5. **Floor and global attempt envelope:** if the table promises single-TU floors, measure those serial TUs in the same sealed run or mark `no floor`. Specify numeric per-arm and whole-run timeouts covering warm-up, every block/arm, the 1500 s cold pass, analysis, and profiling, plus a bounded external cleanup/INVALID policy. The current approximate queue-timeout sentence is not an enforceable global envelope.
6. **Required timing evidence:** the no-clock/no-nsys exclusions at `spec/PREPARE_DIAG_SPEC_draft.md:41` and `:50` are not accepted. Any subsequent kernel timing needs clean unprofiled CUDA-graph timing with the required clock log, then a separate per-kernel nsys pass on BOTH arms, with script-derived per-operation execution/wait/floor tables and lane diagrams. The prepare-build lane table already in the draft is useful but does not replace that requirement.

The 58-78 s schedule range is **CLAIMED** from earlier build wall times under an unchanged-per-build-duration model. This review measured no real prepare speedup, real compiler resource fit, or SASS equality.

## Reproducible CPU evidence and limits

- Official suite run once: `CUDA_VISIBLE_DEVICES="" OKC_NOLOCK=1 dev/gpurun problems/decode_layer/prepare_fast/tests/run_all.sh` under Python 3.14.4. Result: **55 tests, OK, 2 expected failures**, 18.882 s test time. No unchanged suite was rerun to accumulate green counts. Python 3.12.14 was present; its claimed earlier run was not independently repeated.
- Independent probes: `probe.py` sha256 `0f20be4e74e8bafaec62b1461b198238b63f7c15005b5513a14d791cd0c0aef1`; raw `probe.log` sha256 `1eeb0c7e03a4fbd35c51e0dc56d0ba36aeb564a6d4b65aefe3f7fbe4f0904a2d`.
- Artifact regeneration: `artifact_check.py` sha256 `c8bfe9c5b181273f5e3a2164b0e4a7cb714134584b15cba0ce20e2aeff5c4527`; raw `artifact_check.log` sha256 `a028da003d41a1b43ae413807e443edf4c287531c306e896e5746fea7ee2aa2a`.
- The gpurun wrapper printed permission warnings while trying to remove unrelated stale locks; the suite/probes themselves returned success. Those warnings are not evidence for or against this package.
- Limits: no torch/GPU/compiler, real nvcc/ninja/FileBaton behavior, real SGLang loader execution, RAM/CPU timing, H200 correctness, serving-scale lifecycle, or SASS was exercised. Fake timing is not an efficacy measurement.

## Package pins before and after

`md5sum -c MD5SUMS` passed before and after all review probes. Requested pins remained:

- `pf_patch.py` `d33d1cd22fd2e9940c0275dc202e2d00`;
- `pf_sched_block.py` `0ddd9b01ec11ef167f6fe65faa675c7d`;
- `pf_extract.py` `eec9741da2d07b4415bbf0df3314c90a`;
- `MD5SUMS` `ce66fc203389cd28eccbbda83edc7104`;
- `APPROVED_BASES.json` `e336d840a5dd1e9c7fdd6446c4aaab1d` (empty approval list);
- rnx2 `6e47bc19e6871d9d35e0a66f95344e15`; rnx2w `ae0e81fbe59dafdd818c769df12174a2`.

**Final hold:** fix and independently re-review F1-F4, adapt the exact anchors/profile to the corrected reviewed rnx3w successor without loosening approval, then obtain real compiler resource evidence and the required H200 correctness/diagnostic results. No production candidate or speed claim is supported now.
