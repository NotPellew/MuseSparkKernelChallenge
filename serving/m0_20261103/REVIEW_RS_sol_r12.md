# R-S (Sol), Round 12 independent review

**Batch blockers: NONE found in the executable delta.**

**Diagnosis: UNSOUND as written as a closed, exclusive root-cause claim.** The stream-K arrival-order mechanism and raw-chain amplification are sound explanations for the T8 failure. They do not establish that the failed native chain contained no race. The analysis also attributes a norm atomic to code that does not execute, and overstates the calibration's perturbation independence.

**Single-H200 box batch: OK TO RUN, assuming the local A/B/D preflight subsequently passes on these exact inputs.** This admits the fixed experiment, including both chain rules; it does not certify the diagnosis or native/serving correctness. The analysis corrections below are necessary before reporting the old failure as conclusively explained, but do not require changing the kernel or weakening either proposed gate to run this diagnostic qualification batch.

Written after `date -u`: **2026-11-03 15:41:13 UTC** (MEASURED). Paths below are relative to `serving/m0_20261103/` unless stated otherwise. Source constants, hashes and fresh CPU results are labelled MEASURED(source/CPU); existing GPU receipts are MEASURED(retained), not executions by this reviewer. Kimi's parallel output was not read.

## Findings requiring correction in the analysis

### R12-S1 — P2: the T256 norm-atomic explanation is false for the active candidate path

**Locations:** `box/README.md:50-51`, `tests/r12_analysis/streamk_shares.py:10-11`; the overly broad closure is at `README.md:17-20` and `box/README.md:65-69`. **Confidence: high.**

MEASURED(source): the M0c module `out_m0c/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:229` sets `OKC_WGSFINSS=1`. Its WGS phase-B epilogue at `:2231-2255` writes output rows without a norm atomic. The active final pass at `:2878-2880`, `:2918-2933` uses warp shuffles and a fixed-order sum of warp partials. The `atomicAdd(ss_cur(), ...)` occurrences elsewhere in the source are not this path. Consequently the claimed explanation for the tiny T256 spread, and the proposed need to replace those norm atomics at `box/README.md:129-130`, are unsupported.

The share-count port itself matches the active job ordering, costs, stage mapping and range partitioning (`module :578-602`, `:2513-2548`). I reran its CPU computation without its final repository write: **all retained per-input rows matched exactly** (MEASURED CPU). But those are sampled CPU board routings, not the exact CUDA inputs of the failed chain or the whole soak inventory. In particular, the soak also includes `hot_input` (`box/m0_box.py:586-592`, `:1400-1401`). Feeding that exact job-count structure into the same port at T256 gives **four 64-token jobs, 64 phase-B units, 56 units with three shares** (MEASURED CPU). Thus “none at T256” is true of the sampled board routings, not of every input in the cited soak. This is an alternative possible source of T256 nondeterminism, not a measured attribution of a particular observation.

**Concrete correction:** remove the inactive norm-atomic attribution; qualify share counts by routing/inventory; add the hot-input count to the CPU analysis. Replace “not a race” / “therefore” with “consistent with stream-K nondeterminism amplified by the raw chain; an additional race remains unexcluded.” Keep the old failed session failed. No native rerun is required to establish these source corrections.

### R12-S2 — P2: calibration does not generate the claimed independent per-layer flip patterns

**Locations:** `tests/r12_analysis/chain_amplification.py:59-72`, `tests/r12_analysis/chain_rule_calibration.py:28-35`, and the calibration description at `box/README.md:98-103`. **Confidence: high.**

`flip_to` seeds temporary generators from `gen.initial_seed()` and the candidate flip probability; it never advances the supplied replay generator. Identical layer outputs in one replay therefore receive identical perturbations, rather than independent draws. Additionally, each bisection probability gets a different random pattern, so the realized error is not monotone in the searched probability and is not guaranteed to reach the target. The calibration discards each realized injection error at `chain_rule_calibration.py:35`.

MEASURED CPU proof using only these extracted helper definitions: on a BF16 random tensor of shape `[8,4096]`, tensor seed **17**, generator seed **1000**, and requested error **1.32e-4**, repeated calls left the parent RNG state unchanged and produced identical outputs; each realized error was **6.797674754779092e-5**. This is a counterexample to the helper's target/independence claim, not a recomputation of the GPU calibration.

**Concrete correction:** draw a fresh base seed per layer; reuse one fixed uniform mask/direction realization while searching its inclusion threshold; retain achieved injection errors and their distribution. Recalibrate before claiming independent-layer margins. Alternatively describe the existing receipt accurately as a correlated-perturbation example and withdraw the independent-noise claim. Do not change the frozen acceptance constants after observing the next native result.

This does not invalidate the recorded ratios for the experiment actually performed. It limits their generality. The independent fresh-pattern CPU toy fixtures also pass, and Rule B supplies the essential protection when Rule A saturates.

## Diagnosis: what is supported

MEASURED(source): the split-unit path issues `red.global.add.v4.f32` into the shared fixup at `module :2455-2465`. Completion uses release/acquire stage counts and reads/zeros the accumulated tile at `:2260-2335`. With finite operands and a zero initial accumulator, changing the order of two FP32 partials does not change their sum; three or more can change it. Subsequent BF16 boundaries can expose that difference. This is an intentional numerical nondeterminism mechanism; its existence does not prove all synchronization correct.

MEASURED(retained), independently extracted from repo-root `h200/results/m0qual_20261103T142420Z/03_soak/run/stage_soak.json:69-85`: default T8 synced spread is **1.3201880112603703e-4**, queued-vs-synced **1.4779577513232285e-4**. Both configurations show similar T8 spreads. These support the mechanism without excluding a rarer or chain-specific race. At swapped T1 the synced sample is only **1.7213039061977461e-9**, while queued reaches **4.093544289920465e-4** (`:174-190`): a useful warning against interpreting a short synced sample as exhaustive.

MEASURED(retained): the stock A/A JSON confirms **0/48** differing cases across T1/T4/T8, **9/70** differing at T32, and **20/50** at T128. The statement about larger T must allow the documented deterministic buckets; it is not every T above the boundary. Stock behavior corroborates that nondeterminism is a numerical property to measure, not proof of M0c's synchronization.

The oracle experiment demonstrates that a small perturbation can become order-one through this repeated raw map (`tests/out/r12_chain_amplification.log:3-6`). Its raw-chain result supports amplification as an explanation, not a reconstruction of the failed **0.5525097383381662** native observation. That run retained no per-layer tensor witness (`OPERATOR_REPORT.md`, abnormal-conditions section). Exclusive attribution therefore remains UNKNOWN.

## Rule B: input identity and buffer lifetime

**No snapshot alias/overwrite defect found.** `chain_layout` at `box/m0_box.py:2701-2706` selects the previous queued output for a raw layer, or that replay's saved residual state for a residual layer. The first raw input is the unchanged captured `sx`. For residual layers the exact same `rmsnorm_bf16` expression is recomputed from the saved state; the normalized tensor itself is not saved, so identity here relies on that deterministic PyTorch reduction and BF16 conversion, rather than a native byte-comparison receipt.

Both capture and eager checks call the same closure at `:2746-2748`: same `keep[l]`, prepared weights, extension configuration, offset-adjusted ids and routing weights. The closure ignores the formal `b/c` arguments, but its captured ids/weights are the same immutable tensors passed to capture; this does not substitute different data.

Each module `_run` allocates a separate output (`module :3702`), separate from its shared scratch (`:3705-3711`). All captured layer outputs are retained. Queued observations use distinct preallocated buffers, copied after each replay on the current stream before the next replay; recomputation starts after synchronization (`box/m0_box.py:2765-2781`). Raw preceding-layer snapshots and saved residual states are not overwritten by later graph replays or eager scratch reuse. Fresh CPU checks additionally confirmed every saved tensor remained unchanged by recomputation.

`rel` obtains host scalars (`:617-621`), so eager comparisons complete before proceeding to the next layer. NaN is sticky in the per-layer maximum (`:2732-2735`). Rule B is effective against a queued-only layer-output error, including after raw-chain saturation. It is not an independent mathematical oracle: the same implementation and scratch are reused, so shared systematic defects or reproducible persistent corruption can agree in both paths.

MEASURED(source): the fixed bound is **1e-3** (`:2690-2691`), matching the earlier single-layer soak bound. MEASURED(retained): the worst cited small-T synced spread is **4.287699477516821e-4**. The bound leaves sensible empirical room for two runs to differ, and I found no reason to relax it. This observed spread is not a universal bound on the chain's different inputs. A native failure must remain a failure requiring investigation.

## Rule A, fixtures, and unchanged scope

MEASURED(source): **c=4**, floor **1e-3**, **20 synced / 20 queued** box replays, and residual-only gating are fixed at `box/m0_box.py:2685-2693`; `:2788` gates Rule B on both structures. There is no result-dependent tuning. MEASURED(retained): the existing calibration reports maxima **1.06 raw / 1.13 residual** at the chosen floor (`tests/out/r12_chain_rule_calibration.log:3,12`), subject to R12-S2.

Reporting raw Rule A while gating the residual chain is justified: raw saturation removes its power to see a late race, whereas Rule B still tests that layer's local computation. Residual structure reduces amplification, although these repeated synthetic weights omit attention, TP communication and trained-layer variation. Equal replay counts are a useful sampling choice, not a theorem of exchangeability: S excludes its reference replay, and synchronized and queued execution can have different scheduling even without a memory race.

**Fresh MEASURED CPU:** full suite **340/340 OK, exit 0**, using isolated Python, CUDA hidden, bytecode disabled, one CPU math thread and private temporary fixture directories. Repository writes were guarded; the final wrapper completed and removed its temporary tree. Core command:

```sh
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -B -I serving/m0_20261103/tests/box_fixtures_cpu.py
```

The R12 fixtures reject queued slice-loss errors and NaN, pass amplified nondeterminism and the small rare-event case, and exercise the real `run_chain` with an inert graph. I also added in-memory independent probes using its CPU toy and real rule functions: queued-only slice loss at the **first / middle / last** layer of a **12-layer** chain failed in both structures, with Rule B identifying precisely **layers 1 / 6 / 12**. MEASURED Rule-B errors were **0.132835 / 0.132151 / 0.124066** raw and **0.132881 / 0.116218 / 0.133525** residual. These are injected CPU errors, not GPU observations. No fixture source was edited.

MEASURED source/CPU: the full comparison with `reviewed_r11/` found only the intended shared-file changes: both READMEs, driver, preflight, pin file, fixture file and the enclosing manifest. Driver AST changes are confined to startup, its helpers/constants, summary formatting and the replay-count argument default/addition. `run_m0_qual.sh`, all three modules, overlays/patches, generator, port tail and build-matrix scripts are byte-identical. The pin delta changes only the driver hash. Both shell scripts pass `bash -n`. New analysis/receipt files do not enter the box execution path.

MEASURED retained: `tests/out/r12_startup_smoke.log:1-8` exercises real local `main()` with the deterministic stub and all four chain records; this is plumbing evidence. Local A/B/D still lack a passing receipt (`box/local_preflight_r12_blocked.log`); the disk refusal is preserved and was not bypassed here. A/B/D must pass before the conditional batch admission is used. Run C input identity is independently confirmed, not inferred from its previous pass.

## Reviewed identity

MEASURED source/CPU: all current manifest **342/342**, frozen R11 manifest **311/311**, and box pins **17/17** entries authenticate. The current manifest is relative to this artifact directory; box pins are relative to repo root.

```text
MD5SUMS_ALL                 6909bc812cd2cbf0ba6fd8a6b6ea19b0
reviewed_r11/MD5SUMS_R11     6c2b7bfa34fea001ad794c403cde0dce
box/m0_box.py               57cefe6d861b2d7aab0c5cf66b862c34
box/PINS.md5                ec4f39ddc8818c8e2815f71350050504
box/local_preflight.sh      7f418562820a00d43c7c21935f098e65
tests/box_fixtures_cpu.py   962e4fa51102fa00de5d1ad4e1dcf37a
box/run_m0_qual.sh          63670d1370bc359fcff63d0093387adc
M0c module                  52478b9e2cb8161ff7a35a3ddf0698f2
```

## Residual risks

1. The failed native chain's exclusive root cause remains UNKNOWN. Matching single-layer spreads and an amplification model cannot rule out a concurrent rare race; no failed-chain tensor witness exists.
2. Rule B can miss errors below its fixed tolerance, errors never sampled, or common-mode defects shared by eager and graph execution. It tests agreement, not exact mathematical correctness on every intermediate input.
3. The calibration is limited as described in R12-S2. Rule A can reject a legitimate rare, strongly amplified event; its current floor is empirical and must not be relaxed after a failed run.
4. Saving every layer adds inter-replay copies and changes execution spacing. The new chain still stresses shared scratch between its layers, but it does not cover every uninstrumented graph-boundary scheduling pattern. Failed native runs should retain the first offending layer's input/output/recomputed output for diagnosis.
5. Passing this batch would establish only its synthetic single-GPU scope. Real-weight TP8/EP8 serving, token agreement, throughput and TTFT remain separate qualification work. This review grants no VM start or other operator authorization.

No Git, OKC, VM/box actions, installs, compilation, GPU execution, or child agents were used. The fixture shell probes exercised refusal paths and started no containers. No sm_90a code was executed. The only repository write is this review.
