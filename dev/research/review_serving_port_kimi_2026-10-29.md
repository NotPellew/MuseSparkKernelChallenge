# Independent review: c1b MoE serving port and single-H200 rehearsal

Scope: the generated c1b port, its three integration edits, the patch rules, and the rehearsal/analysis jobs. This was a read-only code review; no box or H200 job was run.

Evidence checked locally:

- `python3 serving/tools/check_patch.py serving/rehearsal_2026-10-30/out/patch_c1b.diff`: **CLEAN**. Four allowed Python files, 231,918 bytes, longest added line 367.
- `make_port.py --check`: generated port is up to date. c1b MD5 is `832a2eae...`; generated port is `668b5eb5...`; patch is `be89fae6...`.
- `md5sum -c serving/rehearsal_2026-10-30/MD5SUMS`: all entries pass.
- `test_offline.py`: `OFFLINE_TEST OK`. This validates only its synthetic trace/result case, not D1-D7 enforcement or real torch traces.

## BLOCKER

### B1. The default/queued `split` layout is not a viable rehearsal or submission configuration

**Locations:** `serving/sglang/python/sglang/srt/environ.py:1771-1773`, `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:4442-4473`, `serving/sglang/python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py:139-144`, `h200/next_window/queue.txt:348-352`.

`split` materializes both the skinny copies (`w[10:12]`) and WGS copies (`w[12:14]`). Each set is 0.84375 GiB/layer, so `split` retains 1.6875 GiB/layer: 104.625 GiB for 62 expert layers before attention, projections, embeddings/head, drafter, scratch, or KV. The extra copy is +50.625 GiB on 60 layers. The queue's own later note estimates about 122 GiB against the about 119 GiB static budget and says `rh-ours` is **NOT released**, yet the default remains `split` and `rh-ours` remains queued.

**Failure scenario:** weight preparation or static KV allocation OOMs on the 62-layer rehearsal; the real model has the same structural problem. A submission with the current default is not ready regardless of kernel correctness.

**Fix:** make `wgs` the default and the only release candidate, remove (do not merely leave optionally held) `rh-ours`, and make `rh-wgs` a required arm. Add a memory-budget assertion/report. `wgs` does keep only one permuted weight set after the native parameters are deleted, so it is the correct structural alternative; its small-T performance and H200 correctness still need the planned measurements.

### B2. The summarizer does not implement D1-D7 and can return success without deciding anything

**Locations:** `serving/rehearsal_2026-10-30/summarize.py:95-188`, `serving/rehearsal_2026-10-30/jobs.sh:67-69`, `serving/rehearsal_2026-10-30/README.md:85-103`.

The only implemented threshold is the clock check. D1's GO/NO-GO bands, D2's TTFT gate, D3's startup budget and per-layer prepare parsing, D4/D5 agreement decisions, D6's 30% overhead rule/Amdahl bound, and D7's determinism comparison have no decision code. The program writes tables and returns 0. `jobs.sh summary` also returns 0 when neither result directory exists, and a failure summarizing `shard62` can be masked by a later successful `det` iteration.

**Failure scenario:** the queue labels `rh-summary` as “rules D1-D7,” but the result contains no rule verdicts and gives no nonzero status for missing or failed decisions. A reader can mistake printed ratios for a validated GO, especially now that the relevant candidate is `ourswgs`, not `ours`.

**Fix:** add an explicit `decisions` object and report section for every D1-D7 rule, using `ourswgs` versus `stock` as appropriate. Missing inputs, failed arms, bad clocks, absent profiles, or an uncomputable rule must produce `INVALID`, never a silent pass. Return nonzero for any required job/decision failure and accumulate both summary failures in `jobs.sh`.

### B3. An arm rejected by its own fast-path validation is saved as `ok: true`

**Locations:** `serving/rehearsal_2026-10-30/rehearse.py:233-256`, `serving/rehearsal_2026-10-30/rehearse.py:265-281`, `serving/rehearsal_2026-10-30/summarize.py:31-37`, `serving/rehearsal_2026-10-30/summarize.py:109-116`.

`result.json` is written in `finally` before the fast-path/fallback checks set `rc=3`. Thus a run with an unexpected Marlin fallback exits nonzero but leaves `ok: true`, often with no `error`. The summarizer then includes it without rejecting it. The ours-arm check also requires only `n_fast > 0`; it does not require all 62 layers to have committed.

**Failure scenario:** a partially initialized or fallback-contaminated arm is manually summarized later, or an orchestrator proceeds from the JSON rather than the process status, and its timings/agreement are presented as valid.

**Fix:** perform all validation before the single final JSON write; persist `ok=False` and a descriptive error whenever `rc != 0`. Require the expected fast-layer count (62 here), zero fallbacks, every required rung/turn/repeat, and the selected layout in the log. Make the summarizer reject required arms whose stored `ok` is false or whose required data are incomplete.

## SHOULD-FIX

### S1. A startup timeout leaks the live server process group and poisons later jobs

**Locations:** `serving/rehearsal_2026-10-30/rehearse.py:120-149`, `serving/rehearsal_2026-10-30/rehearse.py:235-264`.

`start_server` owns the `Popen` handle locally and raises on a health timeout. The outer assignment never completes, so outer `p` remains `None` and `finally` does not call `stop_server`.

**Failure scenario:** a build, prepare, graph capture, or cooperative kernel hangs but the server process stays alive. The rehearsal exits with an error while the server and GPU workers remain alive; subsequent jobs fail the GPU-idle preflight or contend for port 30000.

**Fix:** wrap the entire post-`Popen` health loop in `try/except/finally` and kill the process group on every unsuccessful exit. Also ensure external job-timeout cleanup terminates the whole group.

### S2. Missing profiles and failed trace analysis do not fail D6 or the arm

**Locations:** `serving/rehearsal_2026-10-30/rehearse.py:177-197`, `serving/rehearsal_2026-10-30/rehearse.py:252-256`, `serving/rehearsal_2026-10-30/summarize.py:158-180`.

The profiler runs in an unjoined daemon thread. A late `/start_profile` error can miss the turn's `errs` check. After a 180-second wait, any number of traces—including zero—is accepted and `ok` becomes true. The summarizer catches `SystemExit` from trace analysis, prints a row, and continues toward exit 0.

**Failure scenario:** D6 has no usable c=16 trace or too few target steps, yet the rehearsal is recorded as successful and no 30% decision is possible.

**Fix:** join and check the profiler request, require exactly one valid trace per requested profile rung, require successful analysis and sane step counts, and mark D6 `INVALID` otherwise. Audit the printed bucket attribution on a real torch trace before using the shares; the offline test's synthetic correlation/layout is not evidence of real-trace attribution.

### S3. The final summary is not ordered after all required inputs

**Locations:** `h200/next_window/queue.txt:349-357`.

`rh-summary` is chained only to `rh-det-ours`; `rh-stock`, `rh-det-image`, and `rh-det-stock` are independent lines. The `rh-wgs` comment says to rerun the summary, but there is no final summary line after all arms. `rh-ours` is chained to `rh-wgs` despite its comment saying it depends only on the port check.

**Failure scenario:** the CPU summary runs after the determinism arm but before stock or other required arms finish, producing an incomplete report that is not automatically regenerated. An optional WGS failure also blocks the split line through an unintended dependency.

**Fix:** remove the non-viable split line, explicitly order all required arms before one final summary, and have the summary itself require the complete manifest (`stock`, `ourswgs`, all three determinism arms, both starts/passes, and the port-check result).

### S4. Raised build/self-test errors fall back, but hangs have no fallback or bound

**Locations:** `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:4068-4096`, `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:4535-4577`, `serving/PORT_PLAN_moe.md:389-400`.

The `try/except Exception` correctly handles a `load_inline` exception or a numeric self-test miss. It cannot handle a stuck compiler/build lock or a stuck cooperative self-test kernel; the executor context and final synchronize wait indefinitely. The earlier plan explicitly called out this hang risk and a watchdog, but the port has none.

**Failure scenario:** startup consumes the rehearsal job or judge window instead of falling back to Marlin. Combined with S1, one hang can block the remaining rehearsal.

**Fix:** run build/prepare with an external, process-level deadline and reliable process-group cleanup; a thread cannot safely cancel nvcc or a CUDA kernel. Keep the ordinary exception fallback, and treat a deadline as a loud rehearsal failure rather than claiming it returned to stock.

### S5. The H200 port check can print `PORT_CHECK OK` after its stock-Marlin comparison failed

**Locations:** `serving/rehearsal_2026-10-30/port_check.py:201-239`, `serving/rehearsal_2026-10-30/port_check.py:367-400`.

The entire Marlin comparison is inside an informational `try/except`; an exception appends `marlin_error` but does not increment `bad`. The refusal tests cover eps and several tensor/precondition changes, but not a forced extension-build exception, forced self-test miss, wrong norm class/form, or inexact gain.

**Failure scenario:** the advertised side-by-side H200 comparison never ran or crashed, while `jobs.sh portcheck` still exits 0 because the log contains `PORT_CHECK OK`. The specific fallback cases most relevant to this review remain unexercised end to end.

**Fix:** make failure of the required Marlin comparison increment `bad`. Add fault-injection cases for build error and self-test failure plus wrong norm class/eps/gain, and compare each fallback's outputs bitwise with the unpatched stock path on identical weights and inputs.

## NOTE

### N1. Shared scratch is safe only under the current serialized-forward assumption

**Locations:** `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:4272-4289`, `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:4335-4350`, `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:3968-3995`, `serving/sglang/python/sglang/srt/models/muse_spark.py:861-875`, `serving/sglang/python/sglang/srt/models/muse_spark.py:899-909`.

There is one roughly 157 MiB scratch set per device shared by all layers and graph sizes. Normal launches use the current torch stream, the grid is static, output allocation uses torch, and launch checking/synchronization is compiled off. The model joins the router side stream before calling the experts, so the current judge topology has no identified concurrent fast-MoE writer.

**Failure scenario:** a future overlap path replays two fast-MoE graphs or runs two model forwards concurrently on one device; counters, intermediates, and sum-of-squares buffers race. A single-H200 serialized test cannot detect this.

**Fix:** retain and enforce the one-forward-stream invariant. If concurrent execution is ever enabled, key scratch by execution stream/context and add concurrent graph-replay tests. This is not a demonstrated bug under the current judge flags.

### N2. Gate-only scales match stock, but “the norm cancels the gain exactly” is too strong

**Locations:** `serving/sglang/python/sglang/srt/layers/quantization/modelopt_quant.py:2685-2711`, `serving/sglang/python/sglang/srt/layers/quantization/marlin_utils_fp4.py:478-515`, `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:4355-4361`, `serving/sglang/python/sglang/srt/layers/muse_spark_fp4_moe.py:586-595`.

Stock Marlin collapses the real `[E,2]` scales to column 0 and rounds the global scales through BF16; the port does the same for both w13 and w2. Using the up column instead would be wrong for stock compatibility. When gate and up differ, the port intentionally inherits stock's approximation rather than implementing separate-scale true-model math.

Strictly, `rms_norm(c*y) = c*y / sqrt(c^2*mean(y^2) + eps)` is not exactly scale-invariant when `eps != 0`, quite apart from finite-precision effects. This is not a new port-versus-stock error because both use the gate column and eps 1e-8, but it invalidates an unqualified claim of exact true-model equivalence.

**Fix:** keep the gate-column implementation and the real-format differing-column tests. Tighten comments to say “matches stock Marlin's collapsed-scale math,” not “cancels exactly.”

### N3. Atomic-order nondeterminism remains a submission correctness risk, not just a measurement detail

**Locations:** `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:919-941`, `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:1322-1331`, `serving/rehearsal_2026-10-30/README.md:54-55`, `serving/rehearsal_2026-10-30/README.md:92-103`.

The builder measured run-to-run BF16 last-bit changes from the float-atomic sum of squares; stock Marlin uses `use_atomic_add=False`. Random-weight shard agreement cannot establish the real model's token agreement.

**Failure scenario:** a last-bit output difference changes a low-margin greedy token on the real model and cascades, failing an effectively exact stock-agreement check even if every kernel self-test passes its relative-L2 tolerance.

**Fix:** use D4/D7 to decide whether a deterministic sum-of-squares implementation is necessary, then confirm on the real 8-GPU check. Do not weaken the output-agreement gate based on the kernel's 1e-2 self-test tolerance.

## Direct answers / verified points

- **Rules:** the structural checker is clean, and the edits stay in allowed source paths outside `model_loader`. I found no request/output caching, replay of prior responses, hidden-workload behavior, timing-harness modification, extra routed-expert change, or activation-precision reduction. Static weight/scratch reuse at inference is ordinary model state, not cross-request answer caching.
- **Fallback on raised failures:** for checked preconditions, extension exceptions, self-test misses, wrong norm class/eps, and inexact gain, `prepare_layer` returns `None` before the caller deletes native parameters. The caller then executes the existing stock Marlin repack. The successful path binds the same norm module and checks its identity at forward. I found no path that assigns `layer.fast_moe` without a successful prepare. Bit-exact fallback is therefore sound by control flow; S4/S5 are the remaining hang and test-coverage caveats.
- **EP8:** `local_expert_offset` and the contiguous expert map are checked at load. CUDA routing subtracts the offset, maps non-local IDs to `-1`, and masks their weights/contributions. The existing outer TP all-reduce remains. I found no EP8-only indexing defect in this code. Rank-to-offset wiring, collectives, imbalance, and real global IDs still require the 8-GPU run.
- **CUDA graphs:** no normal-path host synchronization or data-dependent grid was found. Chunking is host-static for a given input shape, and allocations go through torch. The shared-scratch serialization assumption is stated in N1.
- **Memory:** `wgs` is a genuine one-copy serving layout after the six native parameters are deleted; `split` is not. There is a transient checkpoint-plus-repack peak during preparation, but no persistent checkpoint copy on success.

## Verdict: single-H200 rehearsal

**FIX FIRST as currently queued.** Do not release `rh-ours`/`split`. Before relying on the rehearsal, make WGS the candidate arm, implement D1-D7 decisions and nonzero failure propagation, fix persisted arm validity, and repair startup/profile cleanup and final job ordering. The port-check and fallback/determinism diagnostics can be run independently after their gates are fixed, but the current full pipeline cannot support its claimed GO/NO-GO conclusions.

## Verdict: Nov 5 submission readiness

**NOT READY.** The submitted default cannot fit as written, no H200 WGS end-to-end result exists yet, and real 8xH200 EP8 correctness/agreement is unverified. Minimum readiness gates are: default to WGS and demonstrate real-model memory fit; pass H200 WGS reference/graph/end-to-end tests including small T and prefill chunking; obtain valid D1-D7 results with startup and TTFT inside budget; resolve or bound nondeterministic output disagreement; and pass `okc serve check` on the real 8xH200 model with the judge flags, including real gate/up scales, EP8 routing, agreement, TTFT, and load time. Until those pass, this is a promising kernel port, not a submission candidate.
