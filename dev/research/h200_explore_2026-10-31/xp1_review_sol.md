# XP1 focused source / CPU review — Sol

Reviewed 2026-10-31, closure read-back 13:50:08 UTC and reconfirmed after writing this report. Scope: the one synthetic exploratory H200 attempt, not candidate, serving, board, or production qualification. No source fixes, git commands, GPU execution, compiler, H200/SSH/VM/queue/okc operations, downloads, external messages, or sub-agents were used. Only this report and isolated CPU scratch were written. Other workers' files were preserved.

## Two verdicts

**(a) Exact standalone 35-minute job: HOLD for the termination/deadline hole in finding 1.** The CUDA payload and warm-up have no identified source blocker to an empirical diagnostic attempt. Root can discharge this safety hold with a concrete external whole-attempt watchdog that also cleans nested process groups, including on normal termination, plus the already-required supported-clock / lock read-back prerequisite. The unknown GPU single-step, static-cudart/ctypes, and torch capture interaction is legitimately tested by this attempt: a fail-stop warm-up `INVALID` is an acceptable outcome. It is not necessary to qualify production behavior first.

**(b) Headline `ALU9_*` interpretation with profiler/clock controls: HOLD.** The current job can emit a successful headline without the required profile, sample completeness, finite A/A, or measurement-window clock evidence. Findings 2–7 need correction or explicit pre-data narrowing/resealing. Finding 8 weakens the claimed exact twin assertion but does not establish that the actual pinned twins differ.

No additional base approvals, J2/integrity framework, vendor board reviews, serving/decode qualification, or automatic rerun is requested. Changes to this sealed package/preregistration need new seals before data; this report approves no later revision implicitly.

References below use `X = dev/research/h200_explore_2026-10-31/xp1_alu_headroom/` and `C = dev/research/h200_explore_2026-10-31/common/`.

## Severity-ranked findings

### 1. P1 — The outer attempt does not bound or reliably terminate its nested children

**Locations:** `X/xp1_job.sh:22–28,40,51–54`; `X/XP1_PREREG.md:61`.

The script traps only `EXIT`, sends only TERM to the current timeout PID, never waits/escalates for that group, and has no TERM/INT handler or whole-attempt deadline. Each GNU `timeout` creates a separate process group. An outer wrapper that kills the job's group therefore does not itself kill the active inner group. Even if cleanup forwards TERM through the inner timeout, a TERM-resistant descendant can survive until the inner timeout's kill grace; this is not a proven bound within the outer wrapper's grace. Clearing `CHILD` after the main process exits also loses ownership of any surviving descendants on normal completion.

**MEASURED CPU proof:** scratch `cleanup_proof.py` copies the job's trap/step pattern and starts one idle TERM-resistant Python child. TERM of the outer group produced parent rc `-15` while the child remained alive in the inner timeout group. The proof explicitly killed its own group afterward; no proof processes remain running. See `cleanup_result.json`.

The declared child caps sum to exactly **2,100 s = 35 min** (source arithmetic), leaving no budget for read receipts, logger shutdown, P4 analysis, final analysis, or kill grace. The receipt commands and final analyzer are uncapped. A 35-minute queue timeout alone cannot fix the nested-group escape.

**Smallest correct fix:** use the root's external supervisor/cgroup that enforces the entire attempt's wall deadline and kills/reaps all owned processes both on failure and normal completion. Alternatively, add explicit TERM/INT forwarding to the active inner process group, bounded escalation and wait, and a shared deadline that reserves final analysis/cleanup time. A larger queue timeout is only budget slack, not descendant containment. No resistant descendant may keep GPU work alive after the attempt ends. Preserve rc 3 / `INVALID` on timeout or cleanup failure.

### 2. P1 — Profile failure is informational, and 12 of 16 headline cells lack the required paired profile

**Locations:** `X/xp1_job.sh:42–54`; `X/xp1_analyze.py:6–7,47–129`; `X/xp1_run.py:38–41,307–338`; `X/XP1_PREREG.md:42–43`.

`NS` records missing nsys, failed profiling, failed stats export, or failed sequence report, but the job always runs the analyzer and exits only `RA`. The analyzer never reads profile status or `nsys_kernels.json`. Consequently a failed profiler child can coexist with `XP1 VERDICT ALU9_HIDDEN` and exit 0. This is a real failed-child hole, unlike build/warm/measurement failures, which the shell does stop.

The profile has ten arms × three sizes × eight reps, versus ninety arms × six sizes in timing. Within H1, it covers only **four** cells: MIX0, U4/U8, qkv BF16/pooler BF16. All eight MIX1 H1 cells and all four MIX0 12-bit H1 cells lack paired profile evidence. The o-BF16 profile is outside H1. This is insufficient for the stated sixteen-cell controlled headline; it does not require profiling every ladder arm to fix it.

**MEASURED CPU proof:** the existing fabricated-data producer, with no nsys artifacts at all, yields `ALU9_HIDDEN`, no invalid reasons, 1,080 rows. Scripted set intersection finds `profiled_H1=4`, `H1=16`.

**Smallest correct fix:** before data, either profile same-U control/twin and N9 MIX0/MIX1 at all four H1 sizes, or narrow/reseal H1 to the paired cells actually profiled. One compact complete H1 schedule is eight arms × four sizes × eight reps. Keep other knee rows explicitly exploratory without complete profile coverage. Require profiler/export/report success, the expected exact schedule/counts, and a strict passing trace contract for a valid headline. Failed/missing profile must force the final verdict and process exit to `INVALID`/3, while retaining raw timing for inspection. Print the final verdict after incorporating this status, not before it.

### 3. P1 — Completeness and finiteness are not gates; NaN A/A and one-sample data can pass

**Locations:** `X/xp1_analyze.py:53–76,81–106,113–129`; `C/xp_common.py:120–127`; `X/xp1_run.py:255,374–386`.

The analyzer trusts B1's self-reported arm list and size keys, never checks the sealed ninety-arm/six-size inventory or byte sizes, never checks exactly one hundred samples per arm, and uses `zip` without checking equal lengths. It does not check finite/positive samples, ratios, intervals, overhead, or valid block metadata. The A/A check is applied after rounding and a NaN deviation does not compare greater than the tolerance. Numerical and emulation artifacts are not read at all; neither are `arm_info.json` or the build receipt. B1/B2 can agree on the same arbitrary SO hash without matching the build/warm identity.

**MEASURED CPU proofs** using the actual analyzer, without replacing its bootstrap:

- All lists shortened to one value, while metadata still says 100 reps: `ALU9_HIDDEN`, no invalid reason.
- All twin samples replaced by NaN: `ALU9_HIDDEN`, no invalid reason.
- Only ten arms and the four H1 sizes retained: `ALU9_HIDDEN`, only eighty output rows instead of 1,080.
- The fabricated passing input has no numerical, emulation, arm-info, or build artifacts; it still passes. This last proof concerns analyzer acceptance; the normal shell does correctly stop an actual warm/measurement nonzero rc.

**Smallest correct fix:** check fixed arm identities/order-independent sets, six fixed names/bytes, both block IDs, matching per-block arm metadata, and exactly 100 finite positive net values per arm before any arithmetic. Require positive finite controls, ratios and CI endpoints; compare A/A using the unrounded median. Require strict boolean successful SASS/numerics/emulation receipts with expected coverage: 540 captured arm/size checks plus all ninety arms on each of five ragged patterns per warm/measurement process. Match SO identities to build/warm/each measured/profile process. Convert malformed/missing data to `INVALID`/3. A few explicit schema/count checks suffice; no new framework is needed.

### 4. P1 for interpretation — The subtracted “empty graph” contains a real scalar-add kernel

**Locations:** `C/xp_common.py:109–117`; `X/xp1_run.py:278–296`; `X/XP1_PREREG.md:22–23`.

`measure_overhead()` captures `_tmp.add_(1)`, not an empty graph. Its event interval contains a real GPU operation. Subtracting the full scalar-add duration from every arm is not justified as removing only fixed replay cost. It can inflate arm/control ratios and trigger nominal-floor rejection. Only already-subtracted samples are retained; the before/after baseline is recorded, but the after value is unused and there is no finite/positive or drift check.

**Source-grounded consequence, illustrative rather than GPU-measured:** kernel times 10 and 10.28 µs have ratio 1.028; subtracting an extra 1 µs from both gives 9.28/9 = 1.0311, crossing the sealed 1.03 boundary. This does not claim that the unknown scalar-add cost is 1 µs on H200. The same convention in an older bandwidth probe is not evidence that this graph is empty.

**Smallest correct fix:** calibrate the intended actual empty/empty-node graph overhead, preserve gross event samples and baseline samples, and require finite positive net values with a predeclared before/after baseline rule. If the intended observable is instead “time above a scalar-add graph,” say so and fix the headline rule/floor interpretation before data. This is not a blocker to testing whether capture itself works in the bounded warm-up.

### 5. P2, required clock prerequisite — P4 does not establish the requested clocks or cover the measured interval

**Locations:** `X/xp1_job.sh:7,20–21,25–26,31–41,44–47`; `X/xp1_analyze.py:64–74`; pinned `dev/research/timing_table/tools/p4_validity.py:36–77`.

The root-owned clock preflight is only a comment in this package. Nothing here records that the physical device supports the **1830/3201** lock pair, or checks that the measured busy samples equal that supported/read-back target. P4's intended contract is constancy and slowdown bits, not target selection: independently constant but different clocks across B1/B2 can both pass. The analyzer only checks the word `VALID`.

Logging starts before warm/measurement process startup and ends after return, so it **does include prepare, reference, and warm effects**. That is conservative when the logger runs throughout. However P4 discards timestamps; ten early samples can satisfy it even if the logger dies before the clean timing windows. The script does not check logger liveness or log span. The nsys pass has no P4 logger of its own, so profile durations have no comparable clock receipt.

**MEASURED CPU proof:** ten identical-timestamp samples at SM 900 MHz / memory 1000 MHz, with no slowdown bits, return P4 `VALID`. This is a limitation of applying the helper without an XP1 window/target check, not a claim that those clocks will occur.

**Smallest correct fix:** root first reads physical supported clocks, verifies this exact pair, locks and reads it back at a supported step; unsupported must stop before the attempt. Retain that receipt. Record monotonic/UTC markers around the actual clean/profile windows and check logger coverage/liveness plus sufficient busy samples and equality to the read-back target in both blocks and the separate profile. The existing whole-process logs can remain; do not invent millisecond clock certainty from 100 ms sampling. Check each P4 result before proceeding to another long block rather than only at final analysis.

### 6. P2 — The trace contract accepts arbitrary predecessors and invalid durations as a verified flush/replay sequence

**Locations:** `X/xp1_nsys_report.py:27–41,46–76,78–101`; `X/xp1_run.py:328–338`.

The parser drops stream/context identity, silently skips unparseable rows, and equates any nearest earlier non-`alu_stream` event with the cold flush. It verifies only the sequence of stream-kernel names against a self-reported schedule, not the fixed schedule, expected flush work, per-cell eight reps, positive finite durations, or stream ordering. It can label another stream's memcpy as the flush. `wait_after_us` is computed transiently but never exported; only one selected cell is drawn, with a hardcoded “stream 0” label. Thus the per-operation/wait report is incomplete. The claimed clean-event-minus-kernel estimate is not implemented either.

**MEASURED CPU proof:** a one-event schedule plus a trace containing a preceding HtoD memcpy on stream 7 and an `alu_stream` of **negative duration** on stream 99 returns rc 0, `sequence_check=PASS`, `kernel_us_med=-0.1`. The fabricated SVG parses as valid XML; the adjacent Python f-strings at lines 98–99 are legal and are **not** an XML defect.

**Smallest correct fix:** impose a simple strict trace contract: fixed schedule/counts, finite starts/positive durations, explicit stream/context identity, recognized complete reduction-flush sequence before each replay, correct ordering/no unexplained intervening operations, and complete stream-kernel coverage. If torch's flush has multiple stages, include all known stages instead of calling its last stage the entire flush. Preserve the per-event rows and measured gaps before/after; draw actual stream IDs. Wait causes remain `INFERRED`: host synchronization, producer readiness, reduction dependencies, and launch latency cannot be distinguished from a gap alone. Either implement the promised cross-pass estimate with its limitations or remove it before data. This needs a small strict parser, not J2's parser.

### 7. P2 — Initial file closure is good, but final closure and build-to-loaded-module identity are not asserted

**Locations:** `X/xp1_job.sh:17–18,51–54`; `X/xp1_build.py:12–15`; `X/xp1_run.py:361–364,383–386`; `X/xp1_analyze.py:75–76`.

The shell checks manifest entries before importing experiment code, which is good. It prints rather than asserts the manifest's own expected seal, performs no final closure check, and does not compare block SO hashes to the build receipt or warm/profile loads. The runtime SASS gate disassembles the supplied SO, but its output is not saved as full SASS and does not retain its SO hash. Concurrent accidental replacement is therefore not reliably excluded by the result itself.

**Smallest correct fix:** assert the root-reviewed manifest seal plus all entries before build/import and after the attempt; record/hash the SO at each load and match to the build identity, including warm/profile. Check the same closure before final success. Retain the full disassembly/architecture receipt from that SO alongside the gate summary. Compiler/tool versions may remain receipts for this isolated diagnostic; source, flags and sm_90a-only command are already recorded. No broad dependency-hashing framework is required.

### 8. P2 / control assertion weakness — Twin “SASS identity” is only opcode-histogram equality

**Locations:** `X/xp1_run.py:58–64,86–88`; `C/sass_hist.py:26–39`.

The parser discards predicates, operands, immediates, addressing, and instruction order. Equal dictionaries therefore do not assert identical instruction bodies. This is weaker than the preregistered exact-twin claim.

**MEASURED CPU proof:** changing a twin LOP3 immediate from `0x3c` to `0xff` while keeping its opcode histogram unchanged still yields SASS gate `pass=True`.

**Smallest correct fix:** compare normalized full instruction bodies for the two N0 symbols (account only for expected symbol/relocation differences), then retain that comparison. The pinned CUDA source makes TAG mathematically inert, so this is not evidence of an actual bad twin; it is an assertion gap.

## Positive controls and source checks

- **MEASURED CPU:** the ten existing CPU unit tests passed in 7.014 s. The uint32 wrap, byte selection, rotate direction, numpy/torch checksums, packed-BF16 RNE, representative analyzer verdicts, and rejection of a folded-op histogram were exercised. No full compile was repeated. The author's compile/no-spill result remains author-reported, not newly measured by this reviewer. The checked-in ten-test suite does not contain an nsys parser test; the separate trace proof above exercises its actual CLI.
- `X/xp1_kernels.cu:23–70` matches `X/xp1_ref.py:18–141`: the selectors all use nibbles below eight; constants wrap as uint32; self-funnel shift is a rotate; int64 torch arithmetic masked to 32 bits matches the low-word result. Packed BF16 multiplication uses finite sanitized positive normals, exact FP32 products of BF16 operands, then RNE in the references. Full GPU chain/reference agreement is still empirical.
- `X/xp1_kernels.cu:74–105` guards both ragged loads and their consumption with the same index test; the fixed 512 threads all participate in warp reduction and the CTA barrier. Each block writes its own partial. No atomics, cross-CTA synchronization, zero-node dependency, or obvious out-of-bounds path was found for the fixed sizes and ragged input. Positive occupancy is gated before graph construction; the partial buffer exceeds the hardware-resident grid requirement. Occupancy/register/grid changes with N are declared, not silently treated as fixed.
- `X/xp1_run.py:136–143,219–228,262–275` passes the **actual torch current CUDA stream handle** through correctly declared ctypes pointer/size arguments. Eager launches precede capture. Graphs retain their output buffers and the source stays alive. The build is an explicit sm_90a-only nvcc shared library; default static-cudart linkage and torch's runtime/capture interoperability are GPU questions, not an identified API misuse. Warm failure stops before either long block (`xp1_job.sh:32–39`); other uncaught Python/CUDA failures also make that step nonzero.
- Controls are same-U N0 plus a separate named twin/graph. B1/B2 are fresh processes; each has balanced forward/reverse arm order over one hundred repetitions, opposite starts, discarded warm rounds, and per-rep paired ratios. This is appropriate for the short question. The same seeded input across processes is a controlled synthetic stimulus, not output reuse.
- `C/xp_common.py:90–107` genuinely submits a reduction reading a 256 MiB buffer before every measured replay. Flush, event recording and graph replay use the torch current stream, establishing the intended order. The reduction result is materialized; this is not an optimized-away host allocation. Exact trace realization and eviction behavior remain empirical. The profile pass independently submits flush then replay for every scheduled event.
- Every loaded arm is checked against the requested load count and broad op-count/mix limits; attributes gate nonzero occupancy and local bytes. `N=9` must be quoted with the **actual SASS** instructions per word, not equated to nine emitted instructions. Source-level XOR cancellation was considered, and SASS deltas plus random captured-graph reference checks help catch it.

## Interpretation limits, not additional release blockers

The 4.8 TB/s floor uses **logical input bytes and a declared nominal model**. A 256 MiB flush is an eviction procedure, not a physical HBM traffic counter or proof of zero cache/compression effects. Keep below-floor rejection as a conservative model/timing alarm, and label x-floor/effective bandwidth accordingly; do not claim measured physical HBM bandwidth. Profile duration and clean event duration come from different passes and must not be presented as an exact decomposition of one observation.

XOR partials keep output writes observable, but global XOR can miss permutations and paired errors; homogeneous patterns containing a multiple of four identical words cancel to zero. This is a checksum diagnostic, not elementwise production qualification. The random inputs, independent references, live SASS and ragged checks are useful controls; no full-output redesign is required for this bounded attempt.

A knee can include changes in register pressure, occupancy, instruction scheduling, and reduction overhead. It does not independently price a physical execution pipe, establish real NVFP4/GEMV/MoE throughput, or settle the scaled-decode REVISIT condition in a coupled real kernel. No serving claim follows. An infrastructure failure or missing controls means `INVALID`, not a neutral ALU result or a win.

## Closure and retained CPU evidence

Both before and after the review, **MEASURED** from the package directory:

```text
MD5SUMS       a20b0b96c2cf1f37ee8a2634cc5a1b87
XP1_PREREG.md d12a303e246dfc4a8a263d1cef107d39
md5sum -c MD5SUMS: all 13 entries OK
```

The closure includes kernels, runner/ref/analyzer/profile/build, job/preflight/tests, both common helpers, and the pinned P4 helper. No package file was changed by this review. Isolated evidence: `/tmp/xp1-review-sol.fQTuAN/` contains `unit_tests.txt`, `proofs.py`, `proof_results.json`, individual fabricated result directories, `cleanup_proof.py`, and `cleanup_result.json`. These are CPU proof artifacts, not H200 measurements or a new reusable framework. The report's final MD5 is returned separately to avoid a self-referential seal.
