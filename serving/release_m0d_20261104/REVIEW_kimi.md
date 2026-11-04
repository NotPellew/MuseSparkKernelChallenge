# Independent final review — frozen serving release M0d

Review written 2026-11-04T04:46:19Z after `date -u`.

**Verdict: READY-WITH-RISKS for the stated purpose: one first, unscored `okc serve check` of the frozen patch.**
**This is not approval for a scored `okc serve submit`.** No concrete code, rules, licence, or packaging blocker was found, so a HOLD is not justified. The two high-risk unknowns below are precisely what the first check must resolve; they must not be described as already-qualified behavior.

The frozen artifact was not modified. No OKC run/check/submit or quota query, box, GPU, `dev/gpurun`, install, child agent, or git mutation was used. Only `okc serve help ...` was invoked. Git was read-only. Analysis files are under `/tmp`; this is the only repository file written by this review.

## Evidence conventions and identity

- **MEASURED (source/CPU):** independently inspected source or a command run in this review.
- **MEASURED (retained):** a number independently extracted or recomputed from the retained H200 JSON/CSV receipts. The GPU work itself was not rerun by this reviewer.
- **CLAIMED:** a packager/operator assertion, an inference, or a scenario that the available evidence does not establish.

Fresh identity checks, MEASURED (CPU):

```text
md5sum serving/release_m0d_20261104/patch.diff
  d3dc7926f67935872d8a0234ffd25c6b
sha256sum serving/release_m0d_20261104/patch.diff
  d14cf52b514976e647e96d956449d76e58672f77b44c67b6d792f3c3e68651a7
md5sum serving/m0_20261103/out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py
  36e9d2b9711455b78be3d1de0f9525e4
sha256sum <that module>
  fb3d585c2fde507982c2bad61fe19f035b72be108cf7a9175db7ac0c9dd76c52
git -C serving/sglang rev-parse HEAD
  a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f
```

`python3 -I serving/tools/check_patch.py serving/release_m0d_20261104/patch.diff` and `... --selftest` passed: CLEAN, 229,966 bytes, four Python files, +4,218/-0, longest added line 367. The retained clean-export apply receipt also matches (`receipts/check_a_apply.log:2-43`). The similarly named module in the `serving/sglang` working tree is an older overlay and was not used for this review.

Citation roots: `muse_spark_fast_moe.py` means `serving/m0_20261103/out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py`; the two other hook filenames mean the sibling frozen files under `layers/` and `layers/quantization/`. Unqualified SGLang subpaths are under `serving/sglang/python/sglang/srt/` (or `serving/` for `tools/`). Unqualified stage filenames and `OPERATOR_REPORT.md` are under `h200/results/m0qual_20261104T001640Z/`; unqualified `MANIFEST.md`, `OPENING_CHECKLIST.md`, and `receipts/` are under `serving/release_m0d_20261104/`.

## Findings, ranked by severity

### K1 — HIGH: real-weight agreement is uncalibrated, and M0d's synthetic gap is systematically larger than stock A/A noise

**MEASURED (retained):** the 453 M0d cases in `02_numerics/run/stage_numerics.json` are finite and their independent module-oracle comparisons are bit-equal, but M0d is not stock-bit-identical. Independent extraction (`python3 -I /tmp/m0d_review_extract.py`) found:

| quantity | M0d result | case |
|---|---:|---|
| worst batch relative L2 vs Marlin | **0.0010260065** | late, default, T1, offset 96 |
| worst row relative L2 vs Marlin | **0.0028710310** | board, default, T16384, offset 96 |
| worst isolated-expert relative L2 vs Marlin | **0.0019999402** | early, default, iso32, offset 96 |
| minimum bit-identical share vs Marlin | **0.9304199219** | late, default, T1, offset 96 |
| worst batch relative L2 vs module oracle | **0.0010232958** | late, default, T1, offset 96 |
| worst row relative L2 vs module oracle | **0.0029680460** | board, default, T16384, offset 96 |

At the serving verify widths, the same JSON's paired stock A/A records give:

| T | M0d max batch vs stock | stock A/A max batch | M0d min bit share | stock A/A min bit share | stock soak repeatable? |
|---:|---:|---:|---:|---:|---|
| 8 | 0.0007489303 | 0.0 | 0.9594116 | 1.0 | yes |
| 32 | 0.0006789836 | 0.0003827344 | 0.9684753 | 0.9915771 | no |
| 128 | 0.0007051585 | 0.0002843452 | 0.9694366 | 0.9946671 | no |
| 256 | 0.0008299414 | 0.0002793118 | 0.9510860 | 0.9940472 | no |

Across all paired cases, stock A/A max batch error was 0.0003827344 and minimum bit share 0.9915771; M0d's overall extrema are above. T1 is also important for the scored run: stock A/A was exactly repeatable in this fixture while M0d reached 0.0010260065 batch error and 0.9304199 bit share. Stock's determinism is **input-inventory dependent**: all eight stock 60-layer chains were bit-repeatable, while the separate stock soak was not repeatable at T16/32/128/256 (`06_startup/run/stage_startup.json`, `03_soak/run/stage_soak.json`). Do not generalize either result to the real server.

**Not established:** real checkpoint activations, real logit margins, stock-vs-stock agreement under the judge's scheduler, M0d-vs-stock token agreement, or the judge's numerical agreement threshold. `serving/RECON_2026-10-27.md:96-124` says the bar is self-calibrated, not a published tolerance.

The rehearsal does not calibrate this. `serving/rehearsal_2026-10-30/make_shard.py:7-20` explicitly says random, well-formed weights, one rank, and near-zero draft acceptance. Its own limits state that random logits overstate token flips and cannot show real-model agreement (`serving/rehearsal_2026-10-30/README.md:220-228`). It also used an earlier candidate, not M0d. The recorded 0/80 image-self, 0/160 candidate-vs-image, 16/88 candidate-self, 0/16 stock-self, and 0/53 candidate-vs-stock identical-turn counts (`h200/results/serving_rehearsal/det/summary_det.json:4-55`, `.../shard62/summary_shard62.json`, decisions D4/D7) therefore cannot estimate a real-weight pass probability. Acceptance 1.004566 everywhere is similarly uninformative (`report_shard62.md:7-12`).

**Failure scenario (CLAIMED):** a small M0d logit difference crosses a real top-1 margin, DFLASH acceptance changes, and a 220-token conversation diverges beyond the stock-self allowance. At c=16 the judge could reject agreement even though every component self-test and replay soak passed.

**Likelihood, plainly:** material and unquantifiable. The evidence does not support calling failure either likely or unlikely, and it does not support presenting the check as likely to pass. A failure would be unsurprising, especially where stock is nearly exact; the synthetic A/A comparison is a warning, not a probability model.

A first agreement failure with healthy serving would show that this artifact/configuration did not meet the judge's bar on that sample. It would **not** by itself prove M0d mathematically wrong, identify a layer or shape, distinguish a systematic gap from stock's own variability, or show that all fallbacks stayed off. A pass would establish only the c=16 check sample, not c=1/4/32, reruns, held-out conversations, or race freedom. This is packager F8 and its INFO severity is understated.

### K2 — HIGH: exact M0d has never run as a real 816B, TP8/EP8, drafter-on server

**MEASURED (retained/source):** the qualification was one H200 with synthetic weights (`OPERATOR_REPORT.md:5-10,193-207`; `MANIFEST.md:42`). The earlier 62-layer one-GPU rehearsal exercised the full server architecture but random weights and an earlier kernel, so it does not close this gap.

Real launch differences and their consequences:

- **Weights and layouts.** The judge loads the real 816B NVFP4 checkpoint with the flags at `serving/RULES.md:22-29`. The fast hook requires the native, contiguous checkpoint-layout tensors before stock's Marlin repack (`muse_spark_nvfp4_moe.py:129-154`; `muse_spark_fast_moe.py:3827-3855`). Those shapes match the released metadata (`serving/REAL_WEIGHTS_2026-10-27.md:84-100`), but no real tensor has gone through M0d's startup oracle. A guard or self-test miss leaves that layer on stock.
- **Scale ranges.** PRMT requires every local scale byte in 0x08..0x7E and SC6 requires 0x40..0x7F (`muse_spark_fast_moe.py:3313-3320,3398-3404,4132-4136`). Three full real layers plus a four-expert breadth sample support PRMT/SC6, not a census of every expert in all 60 layers (`REAL_WEIGHTS_2026-10-27.md:84-93,290-298`). An unscanned outlier selects plain PRMT or the LUT build rather than requantizing. The actual LUT build was absent from the earlier register inventory and has 20 B spills; this is F7, a performance/validation risk, not a demonstrated correctness failure.
- **Norm gains.** `_kernel_norm_weight` accepts only an exactly representable BF16 effective gain (`muse_spark_fast_moe.py:3899-3906`). Not every real layer's gain was checked. Failure is a stock fallback, not a wrong gain.
- **EP rank offsets.** Native synthetic numerics cover every offset 0/32/64/96/128/160/192/224 (72/36/36/129/36/36/36/72 cases respectively). The guard requires one contiguous 32-expert block and checks the expert map (`muse_spark_fast_moe.py:3858-3873`). Real EP8 NCCL, routing density, and rank imbalance were not exercised. The stock all-reduce remains downstream (`models/muse_spark.py:750-774`).
- **Layers 0 and 61.** The target selects FP4 experts only when the quant exclusion does not match (`models/muse_spark.py:220-226,624-644`). The released exclusions make layers 0 and 61 BF16 stock; layers 1-60 are the intended fast set (`tools/tiny_muse/PROVENANCE.md:48-57`). The 60-layer qualification therefore does not cover the two BF16 layers or their interaction with the rest of the real model.
- **Drafter.** DFlash's MLP is dense `gate_up_proj`/SiLU/`down_proj`, not `MuseSpark1xFp4Experts` (`models/dflash.py:430-465,543-616`). The patch does not alter the drafter, selector, acceptance, or sampling. Real DFLASH acceptance and its feedback into routing and RNG are untested; random rehearsal acceptance is not a substitute.
- **Memory fraction.** The measured 60 banks total 49.219 GiB with one 0.1534 GiB scratch set (`06_startup/run/stage_startup.json`), but real projections, KV cache, draft state, NCCL, and 0.85 static fraction were not represented. Only one fast weight bank is retained per successful layer (`muse_spark_fast_moe.py:3926-3939`; `muse_spark_nvfp4_moe.py:137-142`).
- **Full graph/server behavior.** Native launches use the current stream and cooperative occupancy checks (`muse_spark_fast_moe.py:3225-3258`), and concurrent-MoE server modes are refused (`:3664-3677`). No exact-M0d full graph capture, mixed prefill/decode scheduler run, NCCL collective, or multi-turn 220-token request exists.

**Failure scenario (CLAIMED):** a real-rank routing pattern or full-server graph sequence exposes an illegal access, a hang, a real-weight self-test fallback on only some ranks/layers, or a TTFT regression that the isolated component tests cannot predict. This is a validation gap, not an observed defect.

### K3 — MEDIUM: a green check can be partly or wholly stock, and mixed fallback is not directly tested

**MEASURED (source/retained):** `prepare_layer` returns `None` for anticipated preparation failures; the quant method then performs the original stock repack (`muse_spark_fast_moe.py:4121-4186`; `muse_spark_nvfp4_moe.py:129-154`). Twelve single-process controls passed, including default-on, master-off, bad shapes/map/epsilon/TP, forced self-test failure, overlap refusal, missing NVCC, and watchdog exit 70 (`05_controls/run/stage_controls.json`).

A per-layer choice is final: a successful layer has one WGS bank and no Marlin weights; a refused layer has only stock Marlin. Both paths return this rank's BF16, post-expert-normalized, top-k-weighted partial and use the unchanged all-reduce (`muse_spark_fp4_moe.py:578-626`; `models/muse_spark.py:750-774`). Thus a fast/stock mixture does **not** mix incompatible layouts within one layer or change collective topology. Per-rank give-up state is process-local (`muse_spark_fast_moe.py:3607-3611`); there is no cross-rank agreement check and no mixed-rank test. Source reasoning says the result should be numerically different rather than structurally corrupt, but real mixed-rank output/startup behavior is unmeasured. Timing skew can still make peers wait at startup barriers.

**Detection:** yes, a passing check can have run entirely on stock. A result near stock speed is only a fallback hint, and a >5% gain is not proof that every layer/rank took M0d. The success/fallback log has an expert offset but no layer index (`muse_spark_fast_moe.py:4156-4159,4172-4184`). If complete per-rank logs are exposed, require 60 fast-path successes and zero fallback warnings per rank; this is weaker than a profile because repeated offsets have no layer identity. Positive confirmation should show the custom WGS kernels at layers 1-60 on every rank and no Marlin expert kernels there. Whether OKC exposes enough logs or a profile is UNKNOWN; the result-schema names in the checklist are explicitly unverified (`OPENING_CHECKLIST.md:43-49`).

**Failure scenario (CLAIMED):** an unwritable extension directory makes every rank latch stock, the check passes correctness, and the team mistakes it for M0d evidence; or one rank/layer silently falls back and produces a numerically mixed model whose agreement was never qualified.

### K4 — MEDIUM: most judge-produced speculative graph widths lack direct numeric coverage

**MEASURED (source/retained):** judge flags fix `--max-running-requests 32 --cuda-graph-max-bs-decode 32` and eight draft tokens (`serving/RULES.md:22-29`). With speculative decoding, the default request buckets are 1..8 and even 10..32 (`arg_groups/cuda_graph_hook.py:624-656`). The target runner uses `captured_req_width` and TARGET_VERIFY (`decode_cuda_graph_runner.py:299-334`), producing:

```text
T = 8, 16, 24, 32, 40, 48, 56, 64, 80, 96,
    112, 128, 144, 160, 176, 192, 208, 224, 240, 256
```

The numerics stage covers only T8/16/32/128/256 from that list; timing adds T64 with a captured-output gate. There is no direct numeric case for **T24, 40, 48, 56, 80, 96, 112, 144, 160, 176, 192, 208, 224, or 240**. The full startup self-test sizes are at `muse_spark_fast_moe.py:3600-3605`; mixed graph/eager coverage is only the slots recorded in `03_soak/run/stage_soak.json` (graph T1/8/32/128/256/400, eager T16/385). The implementation is shape-generic and chunks prefill at 384 (`:3793-3811`), with useful boundary tests at 17/31/32/33, 127/128/129, 255/256/257, and 383/384/385, but that is not equivalent to executing every real graph bucket.

**Failure scenario (CLAIMED):** a partial concurrency batch selects an unqualified bucket and hits a shape-dependent native defect or stale shared-scratch state. A c=16 check need not cover all of these buckets, and the scored c=1/4/32 rungs remain untested by it.

### K5 — MEDIUM: startup build location and deadline behavior remain judge-environment risks

**MEASURED (source/retained):** the box supplied fresh writable `HOME`, `TORCH_EXTENSIONS_DIR`, and `TRITON_CACHE_DIR`, `MAX_JOBS=2`, and container options that the judge is not known to supply (`receipts/check_d/box_vs_judge_default.log:8-18`). The frozen module inherits the judge's default Torch extension directory; no real default-directory build was performed. Eight racing rank builds took 124.5 s in the qualification (`OPERATOR_REPORT.md:45-47`), and cold stock's first T1 call took 214.88 s with Ninja/NVCC active (`:193-200`). These are environment-dependent measurements, not guarantees.

The build timeout is 1,200 s, the per-layer deadline 1,500 s, and hang grace another 300 s (`muse_spark_fast_moe.py:3588-3596`). The claimed check deadline is 35 minutes (`RECON_2026-10-27.md:56-57`). A compiler lock/build stall can therefore consume most of the check before stock fallback, stock JIT, checkpoint loading, and graph capture; a watchdog exit is a failed launch, not fallback.

**Failure scenario (CLAIMED):** the default extension directory is unwritable or a shared build lock stalls, causing all-stock serving, a 35-minute deadline miss, or watchdog exit 70. The fact that stock also JIT-builds makes a usable NVCC plausible, not proven.

### K6 — LOW: “every failure falls back” is broader than the actual fail-safe coverage

**MEASURED (source):** ordinary preparation errors are caught, but the fast-module import is outside `prepare_layer`'s catch (`muse_spark_nvfp4_moe.py:129-136`), and `threading.Timer(...).start()` is outside its `try` (`muse_spark_fast_moe.py:4175-4178`). An import error or thread-start resource failure can therefore abort startup instead of returning `None`. After successful preparation, the six native parameters are deleted (`muse_spark_nvfp4_moe.py:137-142`); forward metadata errors and native `TORCH_CHECK` failures raise with no stock path (`muse_spark_fast_moe.py:3780-3811,3175-3258`). These fail loudly rather than silently producing a wrong mixed-format result, so this is not a HOLD, but the packager wording needs this qualification.

### K7 — LOW: the checklist is safe on quota, but some diagnosis wording overclaims

**MEASURED (CPU/source):** these installed-help forms all match the checklist:

```text
okc serve check <patch.diff> [--no-wait]
okc serve status [job] [--wait] [--json]
okc serve jobs [--json]
okc serve submit <patch.diff> [--no-wait]
okc serve leaderboard [--json]
okc serve diff [dir]
```

`okc serve status` without a job is valid. The md5/size/SHA reassertion, explicit Yannic GO for check and separately for submit, exact-byte submission, no duplicate/re-roll rule, and “next check only for a distinct justified artifact” branches are sound (`OPENING_CHECKLIST.md:17-41,51-100`). No branch inherently wastes a check or recommends an identical re-roll.

Corrections to carry verbally:

- `OPENING_CHECKLIST.md:77` says a 2x TTFT loss “would not come from MoE op time.” That is too strong: T16384 has zero clean timing rounds, and isolated synthetic op time does not include real weights, all layers, NCCL, contention, or server effects. Treat the cause as open.
- Branch A's statement that real NCCL/DFLASH “accept M0d” (`:59`) must be conditional on proving the fast path ran; otherwise it may accept stock fallback. A2 and section 3 partly correct this, but speed alone is not positive coverage.
- “At this stage no kernel ran” (`:85`) is not universally true after a startup self-test; use the exact traceback instead.
- There is no explicit infrastructure-cancelled/invalid-result branch distinct from candidate startup failure. Do not force such a result into A-E or retry blindly; preserve the response and ask for a decision.

### K8 — LOW: judge/box image identity is asserted, not independently proven

**CLAIMED (retained):** local image ID `8cfc5a72...` and box ID `11244d80...` differ while the tag is the same (`MANIFEST.md:20,52`). The packager relies on a KB statement that the repository digest matches; it was not re-verified. This does not show a wrong image, but until the digest is proven, byte-level toolchain equivalence is a CLAIMED premise. A materially different CUDA/PyTorch/user environment could change build, numerics, or startup behavior.

## Complete preparation/failure-branch map

There is no literal Python `FAILURE` symbol in the frozen module. This table covers every Python refusal/exception class and its return/downstream behavior. `None` is overloaded: in the internal predicate helpers it means success; from `prepare_layer` it means use stock.

| trigger | immediate result | latch / downstream |
|---|---|---|
| master switch off | fast module is not imported; execution reaches the stock alias/repack loop | `layer.fast_moe` remains the constructor's `None`; stock `_forward_marlin` (`muse_spark_nvfp4_moe.py:129-154`; `muse_spark_fp4_moe.py:130-131,599-626`) |
| `_check_shapes`, `_check_ep`, `_check_norm`, SM/SM-count, serving-mode, or norm-gain refusal | predicate returns a reason; `_prepare` returns `None` at 4131 | no global latch; current layer stock, later layers may try fast (`:3827-3896,3899-3906,4125-4131`) |
| internal `_check_shapes` / `_check_ep` / `_check_norm` returns `None` | **success**, not failure | preparation continues (`:3855,3873,3887`) |
| prior `_GIVE_UP` | `_prepare` raises at 4124; `prepare_layer` catches and returns `None` | current and all later layers stock in that process |
| extension build/load exception | exception is re-raised at 4138-4140; outer `prepare_layer` returns `None` at 4184 | `_GIVE_UP` is set; current and later layers stock (`:3689-3745,4136-4140`) |
| weight packing, oracle, synchronization, nonfinite/row/batch/expert/self-test, routing-coverage, or empty-local test exception | outer `prepare_layer` catches and returns `None` | current layer stock; generic non-deadline exceptions do not latch later layers (`:4041-4118,4142-4154,4180-4184`) |
| `_StartupDeadline` from build/repack/self-test | outer `prepare_layer` returns `None` | `_GIVE_UP` is set if absent; current and later layers stock (`:3614-3620,3693-3704,4180-4184`) |
| startup still blocked at deadline + 300 s | watchdog calls `os._exit(70)` | no fallback; process/server fails (`:3593-3596,3748-3754`) |
| fast-module import or watchdog construction/start failure | exception can escape the quant hook | no guaranteed stock fallback; startup failure (`muse_spark_nvfp4_moe.py:130-136`; `muse_spark_fast_moe.py:4175-4178`) |
| post-preparation forward metadata/native error | exception propagates | no stock weights remain; request/server can fail, never silently substitute stock (`:3780-3811`; `muse_spark_nvfp4_moe.py:137-142`) |

For ordinary caught failures, the original layer tensors are not freed by the fast hook; the stock repack consumes them. On success, the one WGS bank replaces them. No per-forward dynamic fallback exists.

## Rules, spirit, and licensing

**MEASURED (source/CPU): no patch-rule or anti-gaming blocker found.**

- The diff changes only four allowed Python files under `python/sglang/`, none under `model_loader/`; size, line length, file types, and base blobs pass (`receipts/check_a_apply.log`, `check_a_blobs.log`, `check_c_rules.log`).
- Router/top-8 selection, attention/window/KV cache, all non-expert norms, sampling, scheduler, and DFLASH are untouched. The fast path requires top-8 and BF16 input/output (`muse_spark_fast_moe.py:3564-3568,3780-3801,3827-3855`). It folds the existing post-expert norm before the top-k sum; the stock pre-expert norm and downstream all-reduce remain (`muse_spark_fp4_moe.py:597-626`).
- NVFP4 codes are permuted, not requantized. PRMT and SC6 are accepted only under exact byte-range guards; global scales follow stock's BF16-cast gate column/down scale (`muse_spark_fast_moe.py:3313-3320,3398-3427,3815-3824`). Completed GEMM/SiLU boundaries and the output remain BF16, with FP32 norm/top-k accumulation. This is a reduction-order difference, not a lower-precision activation format.
- One layout per layer is retained; fallback layers keep only Marlin and successful layers only WGS. There is no output cache/replay, judge/harness introspection, network access, timing manipulation, live-input-derived preparation, or background compiler surviving a normal return. The compiler runs synchronously in a bounded child during startup and is joined/killed (`:3689-3745`).
- **The `_process_weights_for_marlin` hook is defensible under “not weight loading.”** It is in the quantization method that already performs stock's post-load layout transform, not checkpoint discovery, reading, mapping, or the loader (`muse_spark_nvfp4_moe.py:118-160`; `model_loader/loader.py:1012-1015,1074-1085`). The machine-readable recon explicitly records “repack after load is allowed” (`serving/RECON_2026-10-27.md:128-141`). A reviewer who interprets the parenthetical more broadly is still a residual interpretive risk (F6), but replacing one lossless post-load layout with another is within the stated kernel-optimization purpose.
- **Licence/notice:** module lines 5-7 give the upstream repository/commit, Apache-2.0, and a prominent NotPellew modification notice; lines 29-61 retain the complete upstream NOTICE including copyright, third-party entries, and MIT permission text. The retained byte comparison passed (`receipts/check_f_licence.log:1-26`). This addresses the earlier B1 finding. SGLang's Apache-2.0 `LICENSE` accompanies the base/applied tree, while the modified source carries the required notices; there is no demonstrated Apache-2.0 §4 violation. The full Apache text is not duplicated inside the new module, a packaging observation rather than a proven defect.

## Independent reconciliation of the operator evidence

The extractor used for the following is `/tmp/m0d_review_extract.py`; it reads only retained JSON/CSV and writes `/tmp/m0d_review_extract.json`. Reproduce with:

```bash
python3 -I /tmp/m0d_review_extract.py > /tmp/m0d_review_extract.log
```

- **Artifact/report identity, MEASURED (CPU):** `OPERATOR_REPORT.md` md5 `ca6797931f80cf904e650efbf7038489` and `SUMMARY.json` md5 `ee15e2c14ca95455a01dc8cc4b549b74` match the manifest. Summary and per-stage verdict/exitcode files agree: qualification PASS, problems []; timing and nsys are REPORT, not PASS. Numerics/soak/startup P4 logs are INVALID but were report-only; the separate timing clock rule governs clean timing.
- **Numerics, MEASURED (retained):** exactly 453 M0d cases (357 default, 96 swapped), zero nonfinite, all oracles finite, independent-reference bit equality 1.0. Fifteen stock-defect records concern the x2^-20 fixture: M0d and Marlin are bit-identical to each other while both differ from the independent exact result by 1.0. This is a documented stock subnormal-edge defect, not an M0d regression; it also shows that matching the module's stock-boundary oracle is not matching exact mathematics at that edge.
- **Soak, MEASURED (retained):** 14 default/swapped runs at T1/4/8/16/32/128/256 give 28,000 queued and 672 synced replays, zero failures/nonfinite, zero queued/synced differing bits, minimum bit share 1.0, and max-vs-synced 0.0. Maximum error against the module oracle was 0.0011081548. The 2,000-step mixed chain and 308 prefill repeats (50 each at 383/384/385/400/768/1024 and 8 at 16384) also have zero differing bits. No witness files exist because no mismatch was recorded. These are internally consistent counters, not newly rerun tensors.
- **Chains, MEASURED (retained):** all eight 60-layer chains (T1/8/32/256 × raw/residual), each with 20 synced + 20 queued replays, have 60 zero-difference entries per layer, zero final differences, and zero residual-stream differences. Stock's eight corresponding chains were also bit-repeatable; this does not contradict its different soak inventory being nondeterministic.
- **Timing, MEASURED (retained recomputation):** parsing all 52,470 `timing_raw.csv` rows and 5,830 `timing_rounds.csv` rows reproduced every clean-round count and every reported M0d/stock median/p10/p90 to within **3.01e-8** ratio units and **0.033 ns** absolute median difference (CSV rounding). The serving T8/32/128/256 clocks are VALID; the reported medians 0.528758564 / 0.607806062 / 0.367233878 / 0.335195267 are supported. The other valid ratios T1 0.501278185, T4 0.505421466, T16 0.460790272, T64 0.467000525, T385 0.365048135, and T1024 0.714931929 also reconcile. There were 11,601 expected-clock reads out of 11,660.
- **Timing limits:** T16384 has 0/30 clean rounds and only the diagnostic all-round ratio 1.000722623. `p4_self` is INVALID. p10/p90 are sample quantiles, **not confidence intervals** or a formal reproducibility bound. M0d/M0c differences at T8/T32 are comparable to the measured candidate A/A offsets, so their cause is not isolated (`OPERATOR_REPORT.md:199-202`). No valid long-prefill performance conclusion is available.
- **Startup/controls:** JSON supports 60 prepares in 34.35 s, 49.219 GiB banks, one 0.1534 GiB scratch set, and all 12 controls passing. Only layer 0 ran the full small-T sweep; its pooled headroom is 1.32x against the custom 0.001 pooled bound, not “4x judge margin” and not a real-weight result. The reported 2.23 GiB reserved-minus-allocated residue should be cleared after model loading: `get_available_gpu_memory` defaults to `empty_cache=True` (`utils/common.py:432-452`) and is called at `model_runner.py:1292`, before KV sizing. F10 is therefore informational, not a demonstrated KV loss.

## Packager F1–F10 rating assessment

| finding | assessment |
|---|---|
| **F1 INFO — diff order/bare hunk headers** | **Correct.** Default `git apply`, `patch -p1 --fuzz=0`, and the checker accept them; content is otherwise accounted for (`receipts/check_b_format.log`, `check_b_alt_appliers.log:1-7`). |
| **F2 LOW — six trailing-whitespace NOTICE lines** | **Correct.** Strict `--whitespace=error` fails, default mode accepts; judge strictness is unknown, not a demonstrated rejection (`check_b_alt_appliers.log:18-29`). |
| **F3 MEDIUM — silent stock/fallback** | **Correct severity, overly broad wording.** Not literally every failure falls back: import/thread-start and post-preparation errors can abort, and watchdog exit is intentional. Detection guidance needs K3's stronger qualification. |
| **F4 LOW — box-only build environment** | **Correct as a standalone environment rating.** Keep the associated 35-minute timeout consequence visible as K5; “stock also JIT-builds” is only an inference that the default directory works. |
| **F5 INFO — different image IDs** | **Correct as an evidence limitation.** Same repository digest remains CLAIMED, not independently established. |
| **F6 LOW-MEDIUM — repack-hook interpretation** | **Correct/conservative.** The explicit post-load repack allowance and use of stock's own repack method make the hook defensible; no official clarification exists. |
| **F7 INFO — omitted LUT register inventory / NaN-payload test scope** | **Correct.** Actual LUT spills affect an unanticipated fallback-scale configuration; finite-output gates reject NaNs, while the CPU emulation is not a NaN-payload proof. Real-weight PRMT selection is expected, not a complete 60-layer census. |
| **F8 INFO — exact-token agreement unknown** | **Under-rated: HIGH.** It is the largest admission risk, and synthetic M0d-vs-stock error exceeds stock A/A noise at serving widths. It is not a concrete blocker for spending the first diagnostic check, but it blocks calling the artifact judge-ready. |
| **F9 INFO — layers 0 and 61 stay BF16 stock** | **Correct.** Source selection and released exclusions agree. |
| **F10 INFO — caching-allocator residue** | **Correct.** The subsequent default-emptying memory query resolves the stated KV-sizing concern; no correctness issue was found. |

## What could not be verified

No real official checkpoint tensors, real server logit margins or token agreement, TP8/EP8 NCCL execution, exact-M0d full-server CUDA graph capture, mixed-rank/layer fallback run, c=1/4/32 behavior, 220-token property, real TTFT/throughput, default-judge-directory compilation, judge result schema/log exposure, image repository-digest equality, or OKC serving result was available. The retained native receipts are internally consistent and the timing arithmetic independently reconciles, but this review did not rerun any GPU workload or independently authenticate the remote box's full transport inventory. No concrete blocker was found; the verdict remains **READY-WITH-RISKS for the first diagnostic check only**.
