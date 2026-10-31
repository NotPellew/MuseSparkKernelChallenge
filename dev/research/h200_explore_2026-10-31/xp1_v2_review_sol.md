# XP1v2 timing release — independent scoped review (Sol)

**HOLD for the exact ONE 1800 s timing attempt sealed by manifest `8ec18c8ea2c8cf4b5490c52331c2e5ea`, preregistration `54cbe27d6fc8aaa39e8a679d07ea98de`.** Two CPU-demonstrable profiler compatibility defects would turn otherwise successful clean measurements into mandatory INVALID: the default nsys integer-template spelling is unrecognized, and the actual torch flush requires a semaphore memset forbidden by this trace contract. Correct these before spending the attempt. The baseline drift implementation also differs from the sealed rule.

Review date/read-back: **2026-10-31 14:35:04 UTC**, after `date -u`; seals reconfirmed after writing. This is a review of a small synthetic causal experiment, not serving/J2/candidate qualification. GPU behavior of the new null graph remains a legitimate empirical question; an unexpected fail-stop device outcome is acceptable. Known host-side format/API defects are different: their cheapest proofs already run on CPU.

Read TASK.md, AGENTS.md, the original XP1 F1–F8 review, warm-v2 review, batch0766–0768 adjudication, current KB, the sealed v2 files and actual imported v1/common/containment dependencies. Only this report and `/tmp/xp1v2-review-sol.rni9qa/` were written. No GPU, compiler, SSH, VM/queue/okc/git/network operation, package edit or subagent was used. CPU name demangling used `cu++filt`, not a compile/disassembly/device operation. Other workers' files and old seals were preserved. Root-supplied context is VM STOPPED, next start no earlier than **15:10 UTC**; I did not inspect/change that state or request box time.

Paths: **V** = `dev/research/h200_explore_2026-10-31/xp1_v2/`; **X** = sibling `xp1_alu_headroom/`; **W** = sibling `xp1_warm_v2/`; **C** = sibling `common/`; **S** = `/tmp/xp1v2-review-sol.rni9qa/`. All measurements below are CPU/control-flow or existing local receipt observations, never new H200 timing.

## Severity-ranked findings

### 1. P1 — Actual nsys template names cannot form any replay group

**Locations:** `V/xp1v2_launcher.py:107–109`; `V/xp1v2_nsys_report.py:29,74–80`.

The export requests default `cuda_gpu_trace`, whose installed report helper selects `demangledName`. The regex accepts either mangled `alu_streamILi...` or demangled **bare** numeric parameters, such as `alu_stream<4, 9, 0, 0>`. NVIDIA's actual spelling is `alu_stream<(int)4, (int)9, (int)0, (int)0>`.

**MEASURED cheapest proof:** CPU `cu++filt` of the real symbol from job0766's build log, `_ZN3xp110alu_streamILi4ELi9ELi0ELi0EEEvPK4int4xPj`, produced that cast-qualified name (`S/demangled.txt`). Existing fetched H200 nsys CSVs also use `(int)` template parameters: `h200/results/ft2/bf16/n_cuda_gpu_trace.csv:41`, `h200/results/s8d_nsys/s8d_T1_cuda_gpu_trace.csv:3`. Local report selection is `/opt/nvidia/nsight-systems/2026.3.2/target-linux-x64/python/packages/kernel_helper.py:154–158`. Changing only the template spelling in the otherwise passing 384-group fixture makes the **actual report CLI** return 3 with **zero groups**, not 384 (`S/trace_nsys_cast_ints/`). The original bare-number control returns 0.

**Cheapest fix:** explicitly export `cuda_gpu_trace:mangled` using the supported mangled-name report option, or accept the observed cast-qualified spelling. Add the exact CPU demangler output to the parser control. Keep exact arm/schedule matching and mandatory profile failure. This is a first-attempt operational block, not a request for prior GPU qualification.

### 2. P1 — The corrected torch flush includes a required memset, which the parser rejects

**Locations:** `V/xp1v2_common.py:80–85`; `V/xp1v2_run.py:128–132`; `V/xp1v2_nsys_report.py:52–53,83–93`; `V/XP1V2_PREREG.md:17`.

The API repair is correct, but its CUDA implementation is not restricted to 1–3 reduction kernels. For this `(65536,1024)` float32 reduction over dim 0, native torch splits across CTAs and initializes global-reduction semaphores with `cudaMemsetAsync` before launching the reduction. Default `cuda_gpu_trace` includes that memory operation, with empty launch dimensions. `read_rows()` unconditionally flags it, and C5 also rejects it as a non-reduce flush stage.

**SOURCE proof:** installed torch **2.14.1+cu130**, matching job0766, has the split decision in `.venv-judge/lib/python3.12/site-packages/torch/include/ATen/native/cuda/Reduce.cuh:1158–1182` and the explicit memset at `:1260–1266`. CPU arithmetic for the fixed shape/H200 properties gives vector width 4, block `(32,4,1)`, grid `(8,264,1)`, and **32 semaphore bytes** (`S/extra_results.json`). These are source-derived launch predictions, not measured v2 GPU launches. A fetched example of the real native sequence is already present at `h200/results/ft2/bf16/n_cuda_gpu_trace.csv:40–41`: `[CUDA memset]` followed by `reduce_kernel`.

**MEASURED CPU boundary:** inserting a same-stream semaphore memset before each reduction in the valid 384-group fixture makes the actual report CLI return 3 (`S/trace_semaphore_memset/`). It fails even with the bare-number names that avoid finding 1.

**Cheapest fix:** predeclare and validate the actual complete flush sequence, including the bounded semaphore memset and any reduction stages, with stream/context/device/order and operation-specific fields. Include its time and gaps in the per-operation output. Do not silently filter memory operations or weaken “flush” to any preceding operation. This needs a few explicit cases, not a new trace framework. Reseal the source and prereg before data.

### 3. P2 — Before/after baseline drift uses OR where the sealed rule says AND

**Locations:** `V/XP1V2_PREREG.md:26`; `V/xp1v2_analyze.py:190–195`.

The declared invalidation requires drift **>10% AND >1 µs**, both before/after and mid-run. The before/after branch uses `or`; the mid-run branch uses `and`.

**MEASURED CPU proof:** exact baseline samples 3.0 → 3.4 µs, unchanged mid-baselines, otherwise valid fabricated data, return INVALID for both blocks (`S/an_0p4us_13percent_drift/`). This crosses the relative threshold but not the absolute threshold. It should not fail under the current sealed text.

**Cheapest fix:** change that `or` to `and`, with the 0.4 µs case and a case exceeding both thresholds as controls, or deliberately adopt/reseal the stricter policy before data. This is a false-INVALID/rule-consistency defect, not a false performance win or containment defect. No post-data reinterpretation or rescue is approved.

### 4. P2 — C1–C7 still overstate identity, dimensions, ordering and full-flush verification

**Locations:** `V/xp1v2_nsys_report.py:49–51,65–70,89–97`.

Identity is only equality of strings, so empty device/context/stream values all pass. Only grid X and block X are checked for the reader; Y/Z are ignored. Starts must be nondecreasing, but an operation may end after a later operation starts on the same stream. Flush signatures are compared only with one another; uniformly omitting a stage is not checked against an independently expected complete sequence.

**MEASURED actual-CLI proofs:** all 384 groups with blank identities pass; reader grid Y = 2 and block Y = 2 pass; a flush duration extending across later same-stream operations passes (`S/trace_blank_identity/`, `trace_bad_y_dims/`, `trace_overlapping_same_stream/`). Both the two-reduce-stage fixture and the same fixture uniformly missing its first stage pass (`trace_two_stage/`, `trace_valid/`). The latter proves a completeness-assertion gap, not that native torch actually has two reduction kernels here.

**Cheapest fix:** require present valid identity fields, exact reader `(grid,1,1)/(512,1,1)`, nonoverlap on the one declared stream, and the complete flush sequence fixed from the actual dependency in finding 2. Retain rejection of foreign streams/contexts/devices, negative/nonfinite durations, unknown operations, wrong schedule/counts and trailing work. These are scientific trace-gate gaps; they do not establish that the pinned producer launches wrong dimensions.

### 5. P2 — Numerical coverage and saved-SASS equality remain count/self-report checks

**Locations:** `V/xp1v2_analyze.py:125–144`; `V/xp1v2_run.py:32–44`; `V/XP1V2_PREREG.md:13,18`.

Numerics are checked for 540 successful size rows and five successful 90-arm pattern summaries, not the expected distinct identities. SASS gate rows likewise need only count 90. Saved full-SASS files are checked for equal twin bodies, but their bytes are never hashed against `sass_full_md5`, nor compared across processes; only the processes' reported digest strings are compared.

**MEASURED CPU proofs:** starting with the **real job0766 numerical receipt**, replace one size row by a duplicate of another: 540 rows / **539 distinct arm-size pairs** still produce `ALU9_HIDDEN` in an otherwise passing fixture (`S/extra_results.json`, `duplicate_real_numerics/`). A changed saved B1 SASS file, retaining equal control/twin bodies and the old reported digest, also passes (`S/an_sass_file_hash_mismatch/`). A 539-row receipt and `ok=1` instead of JSON true correctly fail; these positive rejection controls distinguish the missing identity/hash checks from absent checking altogether.

**Cheapest fix:** compare the sized `(size,arm)` set/count with the fixed 540 pairs; require exactly `random, zeros, ones, alt80, max7f`; compare SASS-row arm identities with the 90-arm set; recompute each saved SASS digest and compare actual digests across processes. Preserve strict boolean success. These are small receipt checks.

**Scope distinction:** unchanged `X/xp1_run.py:208–257` actually executes the full numerical loops and fails before returning on any mismatch. I independently confirmed job0766 has all **540 distinct expected pairs** and five named 90-arm patterns. The count-only gap is not evidence that this pinned producer skips a check. Likewise there is no payload writer replacing the built SO. This finding limits the advertised independent receipt/identity guarantee; it is not another empirical warm-up requirement.

## F1–F8 repair boundaries and positive evidence

| Prior item | Current result for this release |
|---|---|
| F1 containment/deadline | Repaired for catchable signals and normal exit, within the previously reviewed userspace assumptions. Actual v2 CLI proofs below include the newly owned logger. |
| F2 mandatory full H1 profile | Structurally repaired: fixed **384 groups = 8 arms × 4 sizes × 12**, covering all **16 N9 cells**, with separate control/twin and both mixes. Missing/failed profile/export/report is hard INVALID. Operational parser defects 1–2 prevent using it as released. |
| F3 finite/count/ratio/A/A | Fixed 90 names, six names/byte sizes, block/reps, exactly 100 finite positive gross values, matching block metadata; finite clean ratios/CIs; unrounded A/A. Numerical receipt identity caveat is finding 5. |
| F4 subtraction | Gross values retained; actual null-reader baseline, before/mid/after samples; net = gross − median(before+after); gross EXPOSED guard and profile contradiction implemented. Drift mismatch is finding 3. The baseline is not an empty graph. |
| F5 clocks | Real timestamp parser, per-block and separate profile logs, target equality, slowdown mask, coverage/sample density/gap checks. Profile uses the longer process window including numerics, not ten samples squeezed into its short capture range. Physical supported-clock/lock prerequisite stays root-owned. |
| F6 trace | Fixed schedule, positive durations, identity equality, arm matching, same X dimensions, per-op gaps and actual stream lane. Findings 1–2 and 4 prevent claiming complete closure. |
| F7 closure/loaded identity | Initial seal/20 entries asserted; post-work seal/entries checked before analysis; fresh output tree; build SO hash compared with warm/B1/B2/profile load-path hashes. Full SASS retained. Saved-file cross-check caveat is finding 5; `/proc/maps` is only a pathname-presence assertion, not a hash of mapped memory. |
| F8 exact A/A bodies | Full ordered instruction text plus both encoding words compared for U2/U4/U8; the immediate mutation missed by v1 is rejected. No compiler run was repeated by this reviewer. |

**MEASURED CPU suite:** all **18 supplied tests passed** (`S/supplied_tests.txt`, 19.824 s). They reproduce v1 short-list, NaN twin, missing profile, constant-wrong-clock and foreign-memcpy/negative-duration bypasses, then reject them in v2; hidden/exposed/profile-contradiction controls work. Additional independent tests reproduce v1's **ten-arm/four-size** false pass (80 rows), and exact A/A **1.01501** rounding false pass. V2 rejects the exact unrounded boundary (`S/old_boundary_results.json`). V2 also rejects 99/100 profile control samples, missing profile artifacts, short lists and NaN samples (`S/boundary_results.json`). Missing raw CSV makes the report child nonzero; the launcher converts a failed child into final INVALID/3, even when the child exception itself exits 1.

**MEASURED full flush API:** the actual `Timer2.flush_l2()` method ran on a CPU float32 tensor of the full `(65536,1024)` shape with sink `(1024,)`. All **268,435,456 bytes** are within the reduced tensor. Distinct first/last-row sentinels contributed to all 1024 results; every result was 65539. CUDA remained uninitialized. The invalid v1 no-dim/out overload still raises TypeError in the supplied negative control. Code records the start event **after** the flush, so gross samples contain the replay event interval, not flush execution time; `Timer2`'s “one flush + one replay” docstring at `:75` is imprecise.

**MEASURED gross guard:** clean net N9 ratios fixed at 1.04 while gross CI lows stay at most **1.007152** produce **16 AMBIG / ALU9_MIXED**, not EXPOSED (`S/extra_results.json`). The separate profile contradiction control also returns MIXED. Thus the explicit protection against a subtraction-only exposure is actually exercised.

## Actual launcher, logger ownership and wall bound

`V/xp1v2_launcher.py:58–60,75,97–115,124–132` reuses the pinned subreaper and ancestry-based containment, runs each logged wrapper as an owned step, and performs normal-exit as well as failure/signal sweeps. No production command was invoked in the following **actual launcher CLI** tests: isolated stdlib executables stood in for build/GPU/nsys/smi and produced explicitly fabricated receipts. The real logged wrapper, trace report and analyzer ran. Evidence is `S/launcher_results_combined.json`, per-case logs and `launcher_control.txt`.

- Clean fabricated full chain: final **0 / ALU9_HIDDEN**, all ten steps, no descendants, logger dead. This is a control-flow control only, not an approved timing result.
- Fake profile exit 7: final **3 / INVALID**, no stats/report/analyze steps; logger dead. This verifies the mandatory profile boundary in the actual launcher.
- Normal measure exit leaving a double-forked, session-escaped TERM-resistant child: **3 / INVALID**, descendant killed, logger dead, no descendants. Repeated external TERM during a live logged measure: same clean termination and INVALID.
- Actual CLI `--deadline 51`, unchanged **45 s reserve** and **4 s TERM grace**: measure cap reduced to 5.2 s; full attempt ended after **10.1 s**, escaped descendant and logger dead. This tests absolute deadline arithmetic without waiting 1800 s.

Work-step caps sum to **1680 s** by source arithmetic. There is also a direct 20 s clock-readback command at `V/xp1v2_launcher.py:84` outside `Attempt.step`; it is ancestry-owned at final cleanup and runs before build, not near the late deadline. The shared remaining-budget calculation still limits later steps. Final reserve and an external queue timeout ≥1860 s provide the reviewed catchable-TERM cleanup path. As in the warm review, uninterruptible I/O/kernel stalls and externally SIGKILLing the launcher are not an unconditional whole-tree guarantee. I found no new ordinary TERM/normal-exit containment blocker. Tolerated nsys leftover daemons are killed first and recorded; survivors remain fatal.

The shipped `--help` entrypoints for run/launcher/analyzer import successfully under `python -I` from outside the repository. Launcher mode/block/reps invocations are consistent with their parsers; preflight path traversal resolves to the repo root. I did not execute the compile preflight. Default nsys report columns and nanosecond units match existing H200 CSV headers and the installed report; findings 1–2 concern names and operation types, not imagined column-name incompatibility.

## Clock and scientific interpretation limits

`V/xp1v2_logged.py:12–13` queries timestamp, SM, memory, reasons, **power then utilization**, matching `parse_smi()`'s sixth-column utilization and `%Y/%m/%d %H:%M:%S.%f` format. Existing H200 timestamps use that exact format; older files with a different power/util column order are not silently substituted for the new logger's query. Valid CPU logs parse and pass; dead-window gaps, late start, slowdown bits and constant 900/1000 MHz fail. Busy samples in both blocks and profile must equal the same **1830/3201** pair. Clock analysis happens at final analysis, so a bad earlier window may consume later steps before INVALID; it cannot produce a passing timing verdict.

The profile clock gate uses `proc_profile.t_process_start` through profile end, including its numerical lead-in (`V/xp1v2_analyze.py:176–179`). It does **not** require ten 100 ms busy samples inside a subsecond profile range; the CPU short-window control demonstrates why that would be physically insufficient. This is sampled process-window evidence, not submillisecond clock certainty. Root must retain supported-step verification and fresh lock/readback for the actual device; the launcher itself checks idle equality but does not prove the physical support list or successful lock application. Earlier receipts record 1830/3201 and the unsupported direct memory-lock option, not a newly measured lock here.

The null graph calls the real U4/N0 reader with n16=0 and grid=1. Source `X/xp1_kernels.cu:95–104` still executes CTA shuffles, shared-memory reduction/barrier and an output store. It measures **launch plus minimal CTA work**, not a literally empty graph or a universally separable fixed launch cost. The sealed gross retention, explicit net convention, gross guard and independent profile are suitable for this bounded diagnostic once the concrete defects are corrected. Quote both gross and adjusted ratios; do not describe adjustment as proven removal of only replay overhead.

The prereg's limits appropriately keep hardware-pipe attribution **CLAIMED**, occupancy/register changes part of the arm, the 4.8 TB/s number a nominal logical-byte alarm, profile/clean times separate observations, and XOR checks a diagnostic. Nothing here establishes physical HBM bandwidth, complete eviction, elementwise model correctness or a serving speedup. No full serving/J2 gate is added. No automatic retry, post-data rule change or forced rerun is approved.

## Seals and closure

**MEASURED before and after CPU work:** manifest **`8ec18c8ea2c8cf4b5490c52331c2e5ea`**, prereg **`54cbe27d6fc8aaa39e8a679d07ea98de`**; **all 20 manifest entries OK**. Reconfirmed after report write. Old XP1 manifest remains `a20b0b96c2cf1f37ee8a2634cc5a1b87`; warm-v2 manifest `712d30f883bcb43049c86bb9ddd6db55`; original review `a3450a32a328ad801ffcb157f61d6fe0`; warm review `db35b4b69c5f0af12ccc46c3fe58d288`; batch read-out `1673e5864fd94639c61ba814820dc332`. The new manifest pins v1 code/common/containment dependencies; despite prereg `:5`'s parenthetical, it does **not** list XP3 or the review reports themselves.

All own CPU jobs completed; cleanup proof receipts contain no surviving descendants. The exact released bytes remain HOLD. A corrected, newly sealed release needs review of those concrete changes before its one attempt; this report does not approve a future revision implicitly.
