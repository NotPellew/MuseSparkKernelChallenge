# Independent Sol review: gate measurement batch

Written after `date -u`: **2026-11-04 17:30:00 UTC**.

**Verdict: BLOCKED for the sealed batch supplied.** There is a deterministic reproduction failure that makes a complete, numerically identical run return DOES NOT SUPPORT. Separately, the separation experiment can establish separation on its measured tensors; its proposed extrapolation does not establish safe replacement bounds over 480 pairs. The measurements remain useful after the narrow producer correction and a clear restriction on the inference. No additional box scope or heavy validator is requested.

Scope: independent source review, retained receipts, stdlib checks, and a small CPU-only check in the already-local judge image. No VM/box, GPU, OKC, network requests, token use, installs, Git writes, or child agents. Only this review file was written in the repository. I did not read the concurrent review.

## Findings, ranked by severity

### B1 — P1, MEASURED: a perfect reproduction is unconditionally rejected

Evidence: `box/gate_probe.py:99`–`107`, `:110`–`120`, `:178`–`179`, `:219`–`220`; `manifest/expected_gates.json:8`–`34`; `box/gate_summary.py:193`–`203`. Paths without a prefix in this report are under `serving/m0_20261104_gate/`.

`module_values()` deliberately omits `batch` at T1–T7 because those batches are not individually gated. However, the pinned expected file includes their recorded batch measurements, and `reproduce()` requires every expected field. Every completed item therefore gets seven missing-value mismatches, independently of its CUDA outputs. The source replay did record those values: `serving/m0_20261104_realprobe/box/realprobe.py:354` always computes `batch`, including T < 8.

**MEASURED stdlib reproduction:** extracted the actual `reproduce()` function by AST; supplied the actual pinned expected values as `got`, removing only the seven fields the actual producer omits. All 21 items returned seven mismatches, **147 total**. First:

```text
['T1', 'batch', 0.0003328543904301153, None]
```

Realistic outcome: spend the first start, obtain complete valid tensors, and stop/go to Yannic with a false “not reproduced” result. This is **always exit 1 for an otherwise complete run**, not an always-exit-3 defect. Exit 0 is unreachable with the shipped producer and manifest.

Cheapest correction: record the T1–T7 batch measurements for reproduction while continuing to exclude them from individual batch gates. Preserve the expected data and strict comparison. The existing stand-in cannot catch this: `tests/fixtures_cpu.py:286` starts with empty expectations and `:297` constructs the eventual expected fields from the producer's own `module` dictionaries, inheriting the omission. A focused check against the real expected schema suffices. Changes require a new seal, not editing the supplied seal in place.

### B2 — P1 for the replacement-bound inference, CLAIMED extrapolation: R = 4 is a heuristic, not a bound on false fallback or defect coverage

Evidence: `PREREG.md:112`–`137`, `:176`–`178`, `:194`–`199`; `local/make_plan.py:24`–`26`; `box/gate_summary.py:107`–`161`.

The implemented maximum-noise/minimum-defect comparison is a reasonable **descriptive separation test on these tensors**. It does not justify the proposed fixed formula as a safe future self-test bound:

- The 21 pairs are selected from four layers, enriched for previously observed failures, plus four lowest-passing-rank controls. This is helpful for reproducing the known failure, but not a random or worst-case sample of the other 56 layers. Many rows share weights, gain profiles, and seeded inputs. A large row count does not supply independent samples of layer-dependent noise. The accepted limitation in section 9 is real; it cannot simultaneously justify a 480-pair extrapolation.
- `sqrt(2 ln N)` describes maxima under additional assumptions about independent, similarly scaled light-tailed variables. Neither independence nor a common tail/variance is established for these statistics. Here significant-element counts vary; intermediate BF16 flips propagate through GEMM2 and normalization; `ulpmax` and `excess` need not be bounded by one final-output step. Stock A/A is recorded, but only the first stock output contributes to the tables (`box/gate_probe.py:171`–`188`). There is no demonstrated basis for saying a factor two covers unsampled noise.
- The normal-BF16 spacing ratio is a property of a **local relative perturbation**, not a lower bound on a final rounded defect statistic. **MEASURED CPU in the judge image:** applying the same multiplier 1.0038 to BF16 `[1.0, 1.5]` and rounding gives `[1.0, 1.5078125]`: grid moves `[0, 1]`. A defect response can disappear rather than merely halve. `excess` has an explicit one-step dead zone; signed bias can cancel; a scale defect's effect also depends on channel energy and normalization. The twofold mantissa argument does not cover these changes.
- At the allowed limiting separation D = 4N, the midpoint is B = 2N. Even granting the two claimed factors, future noise can reach B and a future defect can fall to B. There is no residual margin, and no family-wide probability calculation across pairs, units, cases, and statistics. Thus “near zero” false fallback across 480 pairs is unestablished.

Realistic failure: a legitimate unsampled layer has a broader or biased error distribution, exceeds the reported midpoint, and falls back; alternatively, a real localized defect lands within one BF16 step or has lower significant-channel energy and evades the selected statistics. Neither is ruled out by R = 4 on the sampled layers. This repeats the logical issue in the rejected rule-A reasoning: a plausible rounding explanation does not prove that a relaxation preserves the intended detector (`serving/m0_20261103/README.md:133`–`144`). It is not evidence of a new defect in frozen M0d.

**“For some statistic” is not inherently an invalid fork.** All four statistics and their units are declared before the run. `separation()` reports every comparison, takes the weakest defect instance, and creates a bound for every statistic that separates something. Different defects can validly have different detectors. A final gate can require all selected tests to pass: adding tests does not lose the measured defect catches. But it unions their false-fallback events, so individual sample margins do not establish the combined rate. No held-out validation remains after selecting the useful statistics and thresholds on the same data.

What is fixed: statistic definitions, units, five required defect IDs, R, and the midpoint formula. At the report layer there is no manual threshold choice: the summary emits a bound for every unit/statistic pair that separates at least one required defect. Dropping emitted tests or changing those bounds later would be additional choices after seeing data. The future implementation still needs an explicit rejection predicate (including signed versus absolute bias), full versus short sweep placement, treatment of zero-noise/undefined statistics, and behavior outside the measured units. In particular, block calibration here uses 32 rows per expert in iso1024, while today's isolation has one/four rows per expert (`box/gate_summary.py:123`–`125`; frozen module `:3604`–`3605`). Its block bound cannot be transferred to iso32/iso128 without a different noise regime. The prospective design must make these choices explicit.

Minimal disposition within the present scope: keep the raw separation report and call the midpoints **provisional sampled-data candidates**. Do not treat SUPPORTS as qualification of the fixed future bounds or a near-zero 480-pair fallback rate. Section 7 already limits SUPPORTS to measured separation; retain that restriction consistently in the decision handed to Yannic. This review does not request fetching the remaining layers or adding another measurement batch.

### R3 — P2, MEASURED: C1–C3 do not establish the claimed dominant-element rounding cause

Evidence: `PREREG.md:151`–`158`; `box/gate_summary.py:88`–`103`; `box/gate_lib.py:68`, `:105`, `:114`–`120`.

C1 deletes **every** one-grid-step disagreement in the failing unit and tests the remaining norm. It does not require the failing row's dominant element to flip, require that flip to account for the failed bound, or exclude a systematic one-step implementation error. C2 has the same limitation and is vacuously true if stock has no failed gates. C3 needs just one dominant stock flip anywhere, which can be unrelated to every M0d failure.

**MEASURED CPU counterexample using the actual statistics and `claims()`:** oracle = ones of shape `[128,4096]`; output = every element one BF16 step higher. Actual row rel L2 = **0.0078125**, counterfactual = **0**, dominant energy share = **1/4096**, and zero rows have dominant share >= 0.5. Combining its actual failed-gate records with a stock record containing one unrelated dominant flip makes **C1 = C2 = C3 = True**. The stock record here is a deliberate summary-level control, not executed stock Marlin. This proves what those predicates fail to require.

Realistic alternative cause: an epilogue, scale, or norm bias moves many outputs by a step. The counterfactual erases that error just as it erases benign rounding. An unrelated stock rounding event does not explain it. Conversely, C1 can fail because of a different newly-worst row even if a dominant flip explains the original failure. The retained vectors and element tables are valuable for T3's manual assessment; the automatic wording overstates their predicates.

Minimal disposition: describe C1/C2 as “one-step removal makes the sampled failed gates pass” and C3 as a stock witness. If claiming the stronger dominant-element explanation, link the failed unit's actual dominant-element contribution to that failure using the already collected vectors. Even that remains evidence consistent with rounding, not proof against all one-step defects. The original diagnosis itself leaves that causal ambiguity open (`serving/m0_20261104_realprobe/DIAGNOSIS_fallback.md:171`–`187`).

### R4 — P2, MEASURED scope gap: the required defects validate selected examples, not the self-test's full purpose

Evidence: `PREREG.md:91`–`108`; `box/gate_probe.py:249`–`287`; frozen `muse_spark_fast_moe.py:4081`–`4115`.

Two required cases are output-space outward bumps, one increases a routing weight on one isolated expert, one changes 16 W2 scale blocks on the largest-gain channel, and one doubles the output group containing that channel. These are useful controls, and K-scale16 genuinely exercises repacking/kernel execution. The `frac` adjustment is fixed two-pass code, not discretionary tuning after seeing the run; it is nevertheless an error synthesized toward an L2 target, not a naturally occurring repack/build defect.

No required case directly exercises a wrong expert map, wrong weight-code permutation/repack, wrong per-channel norm implementation, or wrong kernel build/rounding mode. Expert 5, row 7, and the gain-max channel are fixed; the mid-channel scale change, single scale-block error, four-step element error, and faithful iso32 expert bump can all fail detection without changing SUPPORTS. Those omissions do not prove the detector misses gross map/repack errors; they mean this experiment does not establish that it catches them. Gain-max perturbations can be much easier to see than equally real corruption elsewhere.

The no-local-route exact-zero invariant is also absent from this probe; `reproduce()` explicitly skips `empty` (`box/gate_probe.py:114`). Keep that existing self-test invariant in any later design rather than considering it replaced by this experiment. No-local rows also expose a metric difference: `gate_lib._rel()` returns the absolute error when the reference norm is zero (`:58`–`61`), whereas the module's `_row_rel()` returns infinity for any nonzero output (`:4034`–`4038`). Thus the candidate statistics are not a replacement for that exact-zero check.

Minimal disposition: interpret a pass only as detection of the named planted examples. Do not claim the original self-test's wrong-repack/scale/map/norm/build protection is preserved from this list alone. No new cases are demanded in this report-only run.

### R5 — P2 data-handling discrepancy, MEASURED by source: a small amount of real scale data reaches results

Evidence: `box/gate_lib.py:159`–`166`; `box/gate_probe.py:259`–`265`, `:324`–`326`; contrary statement `README.md:48`.

`scale_bytes_defect()` returns `before`/`after` lists, and each item JSON saves those lists. For a complete run that is **693 original FP8 scale-byte entries** (21 x (16 + 1 + 16), including overlap), plus their modified versions. These are actual checkpoint scale values, serialized as integers. The literal “No weight byte is written there” promise is false. There is no Git operation in the batch, but these JSON records are ordinary text and not excluded by the repository's binary-weight ignore patterns (`.gitignore:23`–`24`); fetching/committing results could retain them.

This is bounded diagnostic metadata, not bulk weight export or a full tensor dump. Correct the promise or retain only change counts/ranges instead of raw before/after bytes if the literal no-weight-bytes policy is intended. The three kept full vectors are **outputs**, computed from seeded synthetic inputs. They are appropriate evidence for this diagnosis and are not raw weights. That is not the same issue as the scale-byte lists.

## Fidelity and reproduction assessment

**MEASURED source/pin checks:** the supplied PREREG, PINS and MD5SUMS identities match; `md5sum -c --quiet serving/m0_20261104_gate/PINS.md5`, the batch-local MD5SUMS, and the 5,526-entry base-tree check all passed. Frozen module remains `36e9d2b9711455b78be3d1de0f9525e4`; patch remains `d3dc7926f67935872d8a0234ffd25c6b`. All 104 fetch-plan entries exactly equal their reused realprobe entries; computed payload is **19,025,420,288 bytes**. Every PINS path is covered by SYNC_FILES. Python AST parsing and both shell syntax checks passed.

**Real path, by source:** `measure_item()` loads real slices, constructs the real post-expert norm, and calls pinned `rebuild_fast()` (`box/gate_probe.py:139`–`152`). That helper chooses defines from those scale bytes and calls the frozen `_load_kernel`, `_build_weights`, and `FastMoe` constructor (`realprobe.py:411`–`424`), paralleling `_prepare` at frozen module `:4132`–`4145`. Execution is the real `_run`, not a returned oracle or fallback. Both M0d Arm-A define tuples are recorded. The base-plus-four-overlay tree is checked before Docker starts (`box/run_gate.sh:88`–`97`). This is a faithful numerical replay, not a qualification of the full prepare/admission lifecycle.

The synthetic/isolation seeds and dimensions match the self-test (`box/gate_probe.py:165`–`166`; frozen module `:4087`–`4108`). iso1024 is explicitly additional; it runs via the real 384-token chunking in `_run` (`:3806`–`3810`). These are self-test Gaussian/routing inputs, not real activations or the judge's complete input distribution. The widths cover today's full self-test, not every judge serving bucket; that is a scope limit rather than a demand to expand this run.

**Stock is stock, by source:** `B.marlin_stock` creates its own cloned Marlin state, prepares it with the stock repacker, calls `_marlin_expert_outputs`, then stock fused normalization/weighted sum (`serving/m0_20261103/box/m0_box.py:536`–`564`). It does not dispatch through the fast prepare hook. AST comparison confirmed `_marlin_expert_outputs` is unchanged between base SGLang and the overlay. The oracle uses the frozen FP64 `_reference`; it is the self-test's oracle, not an independent proof of that oracle.

**Defect fidelity:** K-expert changes `tw` before the real kernel on rows routed only to expert 5; K-scale cases rebuild the FastMoe from cloned modified scale bytes and keep the true-byte reference. Q/O cases intentionally modify outputs and do not test injection inside the kernel. Scale edits stay in 0x40..0x7E when the original real scales satisfy SC6; they should preserve PRMT/SC6 selection. `same_build` is recorded but not enforced. These “rebuilds” normally repack weights and reuse `_LOADED` extensions for equal defines (frozen module `:3738`–`3745`), rather than compile altered kernel source. I found no intended unrelated code change from injection; a changed define tuple must be noticed in the raw record before interpreting it as an isolated scale experiment.

**The 1e-9 reproduction claim:** apart from B1, the seed construction is correct. With the same CUDA generator implementation/image, H200, defines, and bit-identical BF16 oracle/output tensors, the same metrics should reproduce to this tolerance. The same seed across CPU versus CUDA does not reproduce the same tensors. Deterministic M0d merge and retained synthetic soak evidence make repeatability plausible, not proven for every real slice and this execution order. Oracle reductions and stock also have their own determinism conditions; stock A/A is measured separately and is not required to reproduce a historical stock record. No real CUDA output or 1e-9 agreement was verified in this review. A mismatch after B1 is fixed is a failure of reproduction, not by itself a refutation of rounding.

## Waste, limits, cleanup, secrets

**Source assessment:** scratch and results are fresh mktemp directories; weights are outside the repository, mounted read-only into the container (`box/run_gate.sh:80`–`84`, `:150`–`153`). The range fetcher enforces 25e9 response-body bytes with thread-safe reservation/counting, validates pinned content-address/range headers, and refuses a leftover completed slice (`hfrange.py:101`–`124`, `:252`–`320`, `:531`–`542`). Headers/TLS framing are outside that payload cap. Reused files are verified before use; the pinned source record hash also matched `1ca7aee07061208de28e44cffc43817e`.

`detached.sh:13`–`19` guards one launch per operator directory and records the launcher's exit independently of SSH. The documented setsid/nohup shape detaches all descriptors. The launcher starts an identity-bound watchdog, sets stage end at launch + 840 s and hard end at +960 s, and clips stages/cleanup (`run_gate.sh:33`–`42`, `:158`–`182`; `rp_lib.sh:136`–`183`). Cleanup stops the fetcher, deletes this run's scratch, removes this run's container, and asks the daemon/filesystem to verify absence; failure returns 6 (`run_gate.sh:100`–`130`, `:186`–`200`). I found no guaranteed always-exit-3 path: the real blocking defect is B1's always-negative complete result. CPU fixtures cannot prove sm_90a compilation, sufficient measurement time, or successful real completion.

**Limits outside this launcher:** it does not start/stop the VM, obtain a price quote, count the two starts, enforce their cumulative 45 GPU-minutes, or enforce an hour between start attempts. README `:9`, `:61`–`72` assigns those to the operator. Its “worst case 20” total includes claimed operator overhead, not an enforced wall-clock cap on the entire VM session. A reviewed operator must still provide the strict-under-$3 price gate, cumulative budget, independent VM stop/fuse, and final STOPPED/HOLD_START receipts. This review does not grant a start or verify those live conditions. No operator/fuse script was supplied as part of this directory for review.

**Retained state, not live state:** the prior report explicitly records both the older leftover container's removal and scratch absence, plus the newer launcher's verified cleanup (`h200/results/realprobe2_20261104T141417Z/OPERATOR_REPORT.md:1077`–`1091`). It ends STOPPED with HOLD_START restored and keeper/watchdog timers disabled/inactive (`:1133`). It also states remote post-run pins were not verified (`:87`). Thus no retained evidence here requires deleting an old directory or reusing a cache; current VM state remains UNKNOWN. The prior stale incremental-only fetcher PID file was an evidence-fetch issue (`:1102`), not proof of a live leftover fetcher.

**Token route:** SYNC_FILES lists repository sources and manifests, no HOME/HF cache; Docker forwards only explicit PYTHONPATH/scratch/fetch paths. The HTTP client uses stdlib `http.client` with explicit User-Agent/Range headers and no token lookup or Authorization header (`hfrange.py:149`–`166`, `:202`, `:267`). I found no path in these scripts that fetches, forwards, or logs an HF token. The previous presence-only audit recorded no token file/variable (`OPERATOR_REPORT.md:85`). I did not inspect secrets or audit the current VM/container environment, so this is a source-route assessment, not a live absence claim.

**Results size:** the 21 items produce 103,068 data rows plus block tables and bounded JSON dumps; a 10 MB compressed-results estimate is plausible but unmeasured. Full vectors and top-element dumps are bounded; no weight tensor or raw downloaded .bin is copied to results. R5 is the small raw-scale exception. The batch contains no Git command and does not itself commit anything.

## Fresh verification and limits of this review

The CPU tensor probes ran once with `docker run --rm --pull=never --network=none`, no GPU device, 2 GB container memory and two CPUs, using image ID `sha256:8cfc5a72cb296771f5f8a4a4688cb6d05685610a830cbb616fa4ab0eb7bb2b0a`. MemAvailable was checked >= 10 GiB before launch. Work directory **`/tmp/gate_sol_review_w3mzshir`** was uniquely created for this review and removed by its owning TemporaryDirectory context; the ephemeral container exited 0 and was removed. No other directory was deleted. The probes executed the actual `gate_lib`/`gate_summary` functions on CPU tensors; they did not build a kernel or run stock Marlin.

Reproduce B1 without torch or a work directory:

```bash
python3 -B -I - <<'PY'
import ast, json, pathlib
p = pathlib.Path('serving/m0_20261104_gate/box/gate_probe.py')
tree = ast.parse(p.read_text())
ns = {}
exec(compile(ast.Module(body=[n for n in tree.body
    if isinstance(n, ast.FunctionDef) and n.name == 'reproduce'],
    type_ignores=[]), str(p), 'exec'), ns)
expected = json.loads(pathlib.Path(
    'serving/m0_20261104_gate/manifest/expected_gates.json').read_text())['gates']
counts = []
for tag, exp in expected.items():
    got = {lab: dict(vals) for lab, vals in exp.items() if lab != 'empty'}
    for t in range(1, 8):
        got[f'T{t}'].pop('batch')
    counts.append(len(ns['reproduce'](exp, got)))
print(len(counts), counts, sum(counts))  # 21, seven per item, 147
PY
```

Unverified: real noise/defect separations, CUDA generator replay, real output determinism, runtime/JIT cost and exit status, current mirror availability, price, current VM leftovers, hard-end recovery under an actual device/daemon hang, final fetch size and stop. These remain box/operator evidence, not conclusions from green CPU stand-ins.
