# Sol delta review, round 2

Written after `date -u`: **2026-11-04 18:20 UTC**.

**Verdict: BLOCKED as a decision-bearing batch under the sealed rules.** The unconditional reproduction failure is fixed. An honest run can now reach exit 0; I found no replacement unconditional exit-1/3 bug. However, C3 can still reject useful, correct measurements for an unsupported reason. The weight-byte exclusion also has a concrete reversible-digest hole. These need small pre-data dispositions, not more measurements or heavier validation. The numerical experiment itself is useful.

Reviewed identities, **MEASURED**: PREREG_v2 `278b904a38b749d08d27ca4fe228ea74`, PINS_v2 `055428d13a32d019fe78245cf7677834`, MD5SUMS_v2 `cd0a1fe02606fe5d8c8e5fd35ff23f8a`. Both seals verify. Frozen module `36e9d2b9711455b78be3d1de0f9525e4` and patch `d3dc7926f67935872d8a0234ffd25c6b` verify unchanged. Paths abbreviated below are under `serving/m0_20261104_gate/`.

## Findings, severity ranked

### B1 — P1 decision blocker: C3's hard 4x cutoff is not supported by the cited measurements

**MEASURED source:** `PREREG_v2.md:147-152,168`; `box/gate_summary.py:110-123,241-242`. The rate ratio is an actual hard verdict gate. It is not just context T3 can assess in the raw tables.

**CLAIMED, unsupported inference:** “flip rate scales as L2 squared” requires a common distribution of flip amplitudes, energy shares and other errors, and a suitable mean-square metric. The cited evidence is medians of worst-row L2 and batch L2 on different proxy cases, conditioned on FAST admission (`serving/m0_20261104_realprobe/DIAGNOSIS_fallback.md:147-156`). It establishes neither this dominant-channel event rate nor a 4x limit on it. Two correct FP32 accumulation orders can produce the same kind of rounding error at different rates. A rate outside the band does not refute the per-instance one-step explanation or the measured separation.

**MEASURED count sensitivity, actual `claims()`:** with equal 1,000-row denominators and stock count 1, M0d count 4 gives C3=True; count 5 gives C3=False. All other evidence can remain identical. This is a real small-count failure mode, although I do **not** claim these will be the actual counts.

**Expected flips in 25 instances:** UNKNOWN from retained evidence. The 25 instances were selected for M0d gate failures; they are not 25 independent random dominant rows. In particular, 25 / 2.25 = 11.1 expected stock flips is unjustified: it ignores conditioning on M0d's failures and the unknown joint relationship between the arms' rounding boundaries.

For scale only, **CLAIMED toy model**, not a calibrated estimate: treating all batch error as equal-amplitude dominant flips gives p approximately `(batch_L2 / one_flip_floor)^2`. Independently recomputed Q3 batch medians over 182 oracle-carrying cases are stock **0.0002383587654**, M0d **0.0004039322140**. Using the retained L1/L59 typical floors 0.00471 / 0.00395 gives stock p about 0.0026–0.0036, or **0.064–0.091 flips in 25 unselected rows**, versus M0d 0.184–0.261. Even that simplifying model predicts a 91–94% chance of zero stock flips in 25 unselected rows. It cannot predict the conditional 25 failures.

**Important denominator correction:** C3's implementation pools **all cases**, not those 25 instances. There are **51,534 rows per arm** before the share>=0.5 filter. Its actual event count could be hundreds, making the specific small-count problem less likely. The retained receipts do not give the needed filtered count/rate; neither “25” nor “51,534” supplies it. The unsupported fixed cutoff remains a problem even with large counts.

**Realistic failure:** all 25 counterfactual explanations and all six required defect detections succeed, but a legitimate 4.1x rate ratio forces “cause not confirmed,” consumes the first start and stops the chosen direction for a reason unrelated to its purpose.

**What I would set before the data:** C3's counts, rates and ratio **report-only**, retaining the per-instance C1/C2 evidence. I would not substitute another arbitrary ratio band. A stock witness is useful corroboration; absence or a different rate warrants interpretation, not this automatic refutation. This changes no collection scope.

### B2 — P2 safety blocker under the stated no-input-values rule: a single-byte digest is a recoverable scale value

**MEASURED source:** `box/gate_lib.py:160-170`; `box/gate_probe.py:301-306`. Required/report-only status does not affect serialization. Every item still emits K-scale1's `sha256_before`, computed from **one original scale byte**. Exhausting 256 possibilities recovers it exactly; within the SC6 range there are even fewer possibilities. The count identifying doubling versus halving also reveals a coarse category.

**MEASURED CPU reproduction using the actual functions:** plant byte 0x6B at the selected location, call `scale_bytes_defect(..., kblocks=1)`, serialize the actual returned `scale_change` in a K-scale1 item record, then call the shipped `weight_leaks()`. Result:

```text
weight_leaks -> []
[i for i in range(256)
 if sha256(bytes([i])).hexdigest() == record['sha256_before']] -> [107]
```

These are test values, not checkpoint bytes. The same recovery works for the real serialized record. A complete run exposes 21 selected original scale values this way, plus their modified values via the corresponding digest. This is a small leak, not bulk weight export, but it defeats “no input weight value” (`PREREG_v2.md:190-191`).

The direct round-1 `before`/`after` arrays and gain values **are removed**. The new positive control genuinely catches that old shape. The scanner is nevertheless a sentinel regression, not a general exclusion proof: `tests/fixtures_cpu.py:189-218` recognizes runs of at least eight sentinel bytes, a few key names, and two sentinel floats. A realistic one-block diagnostic `{"original": [107]}` also passes it. The scanner is run by CPU fixtures, not against real results by the launcher.

**Minimal disposition:** omit tiny-region content digests from K-scale1's retained metadata; positions, change counts and `same_build` suffice. Do not describe an unkeyed digest of a one-byte input as excluding that input's value. No new leak-scanning framework is needed.

### R3 — P2 design risk: two-sided bias fixes sign coverage, but “some statistic” can still SUPPORT a systematically biased clean arm

**MEASURED source:** `PREREG_v2.md:138-143` asserts a systematic one-step shift inflates bias so the required defects cannot separate. That assertion is false for the implemented OR across statistics (`box/gate_summary.py:177-196`). Two-sided bias fixes the old negative-sign omission; it does not make bias a required detector.

**MEASURED CPU counterexample with actual BF16 statistics and actual summary:** construct ordinary rows near 1.5, with dense one-step outward shifts on a row and an expert block; use mixed inward/outward one-step shifts on the planted expert's unit. Add a peaked one-step witness for both arms. Apply the actual fixed-share bumps and +/-0.0038 scalar perturbations; model the scale/group arithmetic controls as channel/group doubling. A tiny two-step error on an insignificant channel gives strictly positive legitimate excess, so this is not an N=0/infinite-ratio artifact. Both arms have the same pattern in this logical control.

Observed:

```text
cause of the dense biased failing row: F2
N(row:bias) = N(block:bias) = 1.0
N(excess) = 4.967660172e-9
Q-expert, Q-row, K-expert, K-expert-neg: caught by excess alone
all six required defects: doses in band and caught
candidate bounds: excess and ulpmax; NO bias bound
actual gate_summary.main: exit 0, SUPPORTS
```

This used one fixture item through `--manifest-dir`, with the producer's complete case/table sizes and actual `claims`, `noise`, `separation` and verdict code. It is a logical CPU control, **not** a real-weight/kernel execution; it does not allege this pattern exists in M0d. Its purpose is to disprove the new asserted implication. Replicating units does not change that implication.

**Realistic design risk:** coherent one-step epilogue error is absorbed into “legitimate noise”; planted perturbations push some errors beyond one step and are caught by excess. A candidate gate then has no effective bias check and accepts the original dense one-step error. That error is outside the expressly accepted **unbiased, sparse** one-step limit. A held-out false-fallback test alone does not reveal a missed defect of this kind.

Before interpreting the report, either require the intended bias-sensitive fixtures to demonstrate bias separation, or explicitly withdraw the assertion that their separation rules out systematic one-step bias. The existing raw signed-bias tables permit the latter disposition without new GPU work. Under the user's strictly named-fixture/achieved-dose interpretation, the reported separation is still true; it must not silently become the stronger claim about the replacement gate.

## Round-1 closure and the honest-run question

**MEASURED: CPU suite passes 61/61** in the already-local judge image, CPU only, `--pull=never --network=none`, repository mounted read-only; MemAvailable exceeded 10 GiB before launch. No GPU access was passed. Syntax, seals, and the pinned base-tree checksum also passed.

- **Sol B1 / Kimi B1: CLOSED.** `module_values()` now records small-T batches (`box/gate_probe.py:101-110`); `gating()` excludes them only from gates (`:113-119`); `assemble_got()` retains the historical labels and excludes only new iso1024 (`:122-127`). Re-running my AST/schema reproduction gives **147 mismatches for round 1's omission, zero for round 2's complete values**, over all 21 expected items.
- **The new regression is real and catches the old bug.** `tests/fixtures_cpu.py:492-507` independently reads the retained `stage_q1.json`, checks its full md5 `1ca7aee07061208de28e44cffc43817e`, and compares its fields to the sealed expectations. It then drives the actual producer functions with FP64 stand-in metric returns (`:509-555`). I mutated only that imported producer back to omitting T1..T7 batches: **R2 failed with 147 mismatches**, while gating tests R3/R4 stayed green. Thus it tests the schema boundary that was broken. It does not pretend to execute CUDA or regenerate retained tensors.
- **Sol B2: CLOSED for the newly authorized inference.** Heuristic R, candidate-only bounds, failure-enriched sampling and the independent held-out re-probe are explicit (`PREREG_v2.md:98-116,172-174`). No 480-pair false-fallback guarantee is claimed. The new specific systematic-bias assertion is R3 above, not a reopening of that accepted limitation.
- **Sol R3: substantially improved, with R3 above still open.** The dominant-only counterfactual, element facts and F1/F2/REFUTES are measured directly (`gate_lib.py:186-220`). F1, dense F2, and three-step REFUTES controls execute successfully. All three historically failing expert gates are **iso32**, so treating their expert unit as one worst row is correct for this inventory. T8 batch and pooled cases use their entire unit. A REFUTES result on real tensors is a legitimate negative finding, not a script failure. C2 can validly hold with no stock gate failures.
- **Sol R4: CLOSED in the agreed scope.** Future exact-check classes and current arithmetic fixtures are explicitly separated (`PREREG_v2.md:24-36`). No new integration-fault injections are requested. The no-local-route invariant is restored (`gate_probe.py:228-234`). The same modulo remap sends every local ID to the next, disjoint 32-expert range, including rank 7's wraparound. Retained Q1 records report exact-zero PASS for all 21 items. Stock's result is reported; only M0d's exact zero controls EMPTY.
- **Sol R5 / Kimi B2: direct raw-byte bug fixed; not fully closed under the stronger exclusion promise**, because of B2 above.

**Dose bands:** no deterministic always-fail defect found. Q-expert/Q-row measure mean steps over nonzero elements, so their fixed-share bands are plausible with thousands of elements, independent of energy concentration. The kernel-path K-expert +/- bands `[0.0019,0.0076]` are **reachable**: CPU final-store scaling of BF16 1.5 by 1+/-0.0038 gives dose **0.0052083333333**, in band in both directions. The shipped end-to-end stand-ins also support with both K signs present.

However, the mantissa-factor argument is **not a universal band proof**. Scaling BF16 1.0 by 1.0038 and re-rounding leaves it unchanged, dose zero. On a peaked unit, nonmovement of high-energy elements can put an accurately planted fixture below the lower band. Retained real-weight emulation already has a related +0.0038 expert perturbation at **0.0016990147094**, below 0.0019 (`serving/m0_20261104_realprobe/diagnosis/emulate_excused.json:78-81`). That earlier control uses rounded oracle outputs, other experts and multiple isolation sizes; it does **not** prove this batch's iso1024 expert 5 will be out of band. Its point is to falsify the general band justification, not predict failure.

K-expert here changes FP32 routing weights **before the final store**, so its exact dose also depends on unrounded values. Thirty-two isolated rows per expert make total invisibility less likely than on one peaked row. K-scale16 keeps SC6/PRMT range by construction, and `same_build` is now enforced; K-scale16 and O-group16 require only a nonzero measured effect. A dose miss in the real batch would mean **fixture qualification failed**, not that the statistic failed to catch a valid specified-dose defect. The raw table should preserve that distinction even though both currently feed exit 1. I could not verify any real H200 dose, cause class or statistical separation locally.

**Reproduction at 1e-9:** the case seeds, metrics, labels, native slices, gains, defines and frozen oracle match the original replay path (`gate_probe.py:159-200,235-254`; `realprobe.py:334-424`). This is equality of deterministic BF16 outputs followed by the same FP64 metric, not a demand that two independent noisy kernels agree to 1e-9. It is plausible under the same image/H200 and intended deterministic merge, but remains unmeasured for this new execution order. A historical metric mismatch must be called reproduction failure, not evidence against the rounding mechanism.

**Stock arms:** stock really uses its independently prepared Marlin weights and stock finalize (`serving/m0_20261103/box/m0_box.py:536-564`), not M0d fallback. Both stock calls run; their bit equality is recorded (`gate_probe.py:191-208`). Only the first contributes statistics. This is adequate for the stated numerical report, with A/A disagreement visible to T3; it is not a timing A/B. The stock small-T finalize masks nonlocal slots before normalization (`serving/sglang/python/sglang/kernels/ops/muse_spark_v12/fused_post_expert_norm_weighted_sum_triton.py:77-99`). No structural stock empty-route failure was found by source inspection.

## Safety, limits and what is still unverified

**MEASURED source/CPU controls:** the selected 104 fetch ranges exactly match the pinned realprobe plan, totaling **19,025,420,288 bytes**. The launcher passes a **25,000,000,000-byte response-body cap** (`run_gate.sh:146-148`). The pinned fetcher's locked reservations/counting and range validation are unchanged (`hfrange.py:101-124,252-320`); CPU fixtures refuse the real plan under 1 GB before any request and accept exactly a fake cap. Headers/TLS overhead are outside the payload cap. This review used no external network or token; fake HTTP was loopback inside the network-disabled container.

The detached invocation binds every descriptor away from SSH and records the launcher result independently; `launch_once` prevents a second launch in the same operator directory (`box/detached.sh:13-20`). Hard end remains launch+960 s, with stage end +840 s and identity-bound watchdog escalation (`run_gate.sh:33-42`; `rp_lib.sh:136-183`). Fresh scratch/results/container names, fetcher stop, scratch removal, daemon-verified container absence, and cleanup exit 6 remain wired (`run_gate.sh:80-132,186-200`). These are source/CPU assurances; I did not execute the detached launcher on a VM. They do **not themselves stop the rented VM**.

**Operator requirements remain binding:** price strictly below $3/GPU-h, one authorized first start, record elapsed billable time against **45 minutes across both starts**, fetch evidence and stop the VM, and go back to Yannic on a nonsupporting result. The launcher's 16 minutes excludes boot, sync and fetch-back; the claimed 20-minute first-start envelope is not a measured bound on those steps. No fresh price/VM state was checked, as prohibited.

**HF token route:** the sync inventory names only repository sources/manifests, not HOME or HF cache; Docker passes only explicit path variables (`SYNC_FILES.txt`; `run_gate.sh:150-153`). The pinned stdlib client constructs explicit User-Agent/Range headers, never discovers credentials or sends Authorization (`hfrange.py:150-166,202,267`). There is no token-transfer/use path in the reviewed batch. Absolute token absence on an existing VM/image or in a different operator sync cannot be certified without inspecting them; none was inspected or contacted here.

**Left open after data:** no discretionary thresholds remain inside this summary's present formula: all separating unit/statistic candidates are emitted, using weakest instances, both bias signs and fixed R. Choosing a subset later, making candidates deployable, changing units/minimum-significance handling, placement in short/full sweeps, or proving future exact checks are still design work. The held-out layer/rank choice must genuinely remain unused for calibration; a later widening after failure is explicitly prohibited. None of this review qualifies real activations, TP8/EP8 serving, token output or performance.

Review work used a unique `/tmp/m0gate_review2_sol_*` directory, removed after completion; only files created by this review were removed. No VM/box, GPU, OKC, install, token use, Git write or child agent was used. Only this review remains as a repository change from this review.
