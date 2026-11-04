# Independent review R-K (Kimi), round 12: M0c nondeterminism and startup chain

Review time: **2026-11-03T15:59:21Z**, after `date -u`. Paths are relative to `serving/m0_20261103/` unless stated otherwise. I did not read the parallel Sol review.

**MEASURED(source/CPU)** below means independently inspected source or an independently executed CPU-only check in this review. **MEASURED(retained)** means a supplied H200/sm_120 receipt, not a GPU execution by this reviewer. Unexecuted native behavior and builder cost estimates are **CLAIMED** or **UNKNOWN**, as marked.

No OKC, Git command, box/VM action, install, network request, child agent, GPU execution, CUDA compilation, or repository write other than this report was used. Python checks were CPU-only with isolated mode, bytecode writing disabled and CUDA hidden.

## Verdicts — blockers first

| Item | Verdict |
|---|---|
| Atomic/norm nondeterminism and raw-chain amplification diagnosis | **SOUND**, with the normal limit that the retained evidence does not prove the absence of an additional race. |
| New startup chain as an any-depth queued-race gate | **UNSOUND**: B-R12-1 is an executable false-PASS on both raw and residual chains. |
| Single-H200 box batch | **BLOCKED as a queued-race qualification run**, even assuming the local preflight passes. The other stages are unchanged, but a full rerun now would give startup PASS more meaning than the test supports. |
| Deterministic merge before serving submission | **NOT YET on the present L2 evidence.** First add the M0c A/A arm to the 8-GPU check. Build the fixed-order merge if M0c/M0c token disagreement or pass/fail flipping exceeds stock A/A, especially at c=1. It will not fix M0c's systematic stock difference. |

B-R12-2 below is a blocker for using the 8-GPU session to decide the merge question, not a second single-H200 blocker.

If T3 deliberately narrows the startup claim to “detect output-local queued errors above 1e-3” and makes every broader race claim report-only, the remaining box measurements could proceed under that weaker, pre-registered scope. That is not the currently documented any-depth race test.

## B-R12-1 — a small early queued-only race passes both chains after material amplification

### Where the gate goes wrong

**MEASURED(source):**

- Rule B permits every output-local difference up to **1e-3** (`box/m0_box.py:2690-2693,2723-2736`).
- After a corrupted layer, later layers are recomputed on their own already-corrupted queued inputs (`:2727-2731`). They therefore show no new local discrepancy; upstream amplification is invisible to Rule B.
- Rule A divides by an already large natural spread at later layers, and raw Rule A is not gated at all (`:2693,2715-2720,2788`). Thus it does not close the small-early-error hole.

This is not an aliasing concern with the queued snapshots. It is a direct consequence of the threshold and pass logic.

### Independent executable counterexample

**MEASURED(CPU, this review):** I used the shipped `ToyChain` and the real `chain_rule` / `recompute_rule`, with the fixture's ordinary per-layer nondeterminism enabled (`P=1e-3`). I injected a queued-only BF16 perturbation at layer 1 in one replay and paired that replay against the identical seed without the injection to measure its isolated downstream effect.

For a nominal **9e-4** local corruption:

| Chain | Rule A max ratio | Rule B max | Overall PASS | Direct race-caused final rel L2 |
|---|---:|---:|---|---:|
| raw, trial 0 | 1.893 | 9.679e-4 | **YES** | **1.00075** |
| residual, trial 0 | 1.565 | 9.564e-4 | **YES** | **1.81693e-2** |

Two further trials at 9e-4 also passed both chains. A 5e-4 injection passed all three trials on both chains as well. In a deterministic-chain variant, a measured 5.2676e-4 local event produced raw final spread **0.76391**, Rule B PASS, raw Rule A FAIL but report-only, and therefore overall raw PASS.

The injected event is a queued-only corruption by construction, not harmless nondeterminism relabeled as a race. These are logic counterexamples on the shipped CPU model, not a claim that a native H200 defect with this exact signature exists. They disprove the test's claimed general any-depth race coverage.

### Concrete fix

1. Add these early **5e-4 and 9e-4 queued-only, background-nondeterminism cases as must-FAIL fixtures on both chains**. The present fixtures exercise large approximately 9e-2 local races, which do not cover this hole (`tests/box_fixtures_cpu.py:2177-2199`).
2. Replace Rule B's single eager sample plus universal 1e-3 bound with a per-input A/A statistic: run **two** eager reruns on each exact queued input, record queued-versus-eager and eager-versus-eager distances, and gate the former against the latter per layer. Pre-register the multiplier/floor from native H200 A/A measurements on the actual raw and residual chain states; do not reuse the raw-chain saturation ratio or a loose factor without checking these fixtures.
3. Require both properties in a native startup-only check before the full batch: pure nondeterminism PASS and the new small-race controls FAIL. Raw Rule A cannot substantiate a race PASS while it remains report-only (`box/m0_box.py:2787-2788`).
4. If no numerical threshold separates those distributions, do not use this chain as a race-qualification gate. The clean strong alternative is the deterministic fixed-order merge, followed by exact/tightly bounded graph-versus-eager comparisons and a bit-repeatability soak.

The current Rule B is still useful for its narrower purpose: the queued copies are made on the replay stream and synchronized before recomputation (`box/m0_box.py:2772-2777`), the raw/residual input indices are correct (`:2701-2706`), `_run` allocates a fresh output (`out_m0c/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:3694-3712`), and NaNs remain fail-closed (`box/m0_box.py:2732-2735`). A **greater-than-1e-3 output-local** queued error at any layer is caught independently of upstream amplification. That narrower fact does not close B-R12-1.

## B-R12-2 — the current 8-GPU helper cannot measure M0c A/A token agreement

**MEASURED(source):** the helper starts stock A, one candidate and stock B (`box/full_depth_8gpu.sh:171-174`). Its comparisons establish stock A/A and candidate-versus-stock A, but there is no second independent M0c run and no M0c-versus-M0c comparison. Running it unchanged would leave the central deterministic-merge question unanswered.

**Concrete fix before the 8-GPU session:**

- Add a second freshly started candidate arm using the same patch, preferably in balanced order stock A / M0c-1 / stock B / M0c-2, with every candidate teacher-forced from stock A exactly as the current candidate is.
- Keep the existing stock A versus stock B and each candidate versus stock A comparisons; add a direct M0c-1 versus M0c-2 comparison using the same complete-request inventory and 220-token checks (`box/full_depth_client.py:225-261`).
- Report per-rung exact-request agreement, token-level agreement and first-divergence position for all three pairs, plus the count of requests where M0c-1 and M0c-2 differ in whether they match stock A (an admission pass/fail flip). Keep c=1 as the clean serial attribution case; at c>1 use stock A/A to account for scheduling/batching variability.

This needs a small fixture proving that a candidate-only A/A mismatch is reported and cannot disappear inside the stock comparisons.

## 1. Diagnosis assessment

The builder's mechanism is convincing and is supported by independent source inspection:

- Split units add FP32 partials with `red.global.add.v4.f32` (`out_m0c/.../muse_spark_fast_moe.py:2455-2460`). The finisher later reads and re-zeroes the slot (`:2305-2323`). Two additions from an initial zero commute; three or more need not associate in FP32, so arrival order can change the final BF16 rounding.
- The analysis script faithfully mirrors the relevant cost, prefix and stage-range arithmetic (`tests/r12_analysis/streamk_shares.py:37-90` versus module `:2514-2548`). Its >=3-share counts track the measured T dependence. The routings are board-generated CPU routings, not a replay of the exact H200 soak inputs, so this is strong supporting evidence rather than a per-output causal trace.
- **MEASURED(retained H200 soak):** default T8 synced spread is **1.320188e-4**, versus queued **1.477958e-4**; default T256 synced is **5.473489e-8**, versus queued **2.546715e-5** (`h200/results/m0qual_20261103T142420Z/03_soak/run/stage_soak.json:78,85,162,169`). The similar T8 magnitudes support ordinary nondeterminism rather than a queued-only race. T256's 20 identical old-chain replays did not prove general determinism.
- The separate post-expert norm uses FP32 `atomicAdd` (`out_m0c/.../muse_spark_fast_moe.py:1762-1766` and the other phase paths), explaining why the split-unit count alone is not the whole story.
- **MEASURED(retained sm_120 FP64-oracle injection):** a 1.51e-4 layer-1 event becomes **1.418** on the raw T8 chain, but **2.309e-2** on the residual MoE output and **1.547e-2** on the residual stream (`tests/out/r12_chain_amplification.log:3-6`). This makes the old raw-chain 0.553 plausible without invoking a race. It is an oracle injection model, not a per-layer witness from the failed native chain.
- **MEASURED(retained H200 numerics):** stock A/A is repeatable in the reviewed T1/T4/T8 records and becomes nonzero from T16 (`box/README.md:52-58` and `stage_numerics.json`). This agrees with the builder's serving-relevant distinction.

**Conclusion:** SOUND as the diagnosis of the observed startup failure and small-T spreads. It is not proof that every possible queued race is excluded; that is precisely why the startup gate needs B-R12-1 fixed.

## 2. Serving risk and the deterministic-merge recommendation

### What the present numbers do and do not establish

**MEASURED(CPU from retained H200 JSON):** for default, standard T8 cases, M0c-versus-stock median rel L2 is **5.15499e-4** (20 cases), about **3.9x** the T8 synced nondeterminism of 1.32019e-4. Across all 433 M0c stock-compared records the median is **4.64907e-4**. These confirm the builder's approximately 4.8e-4 / 4x order-of-magnitude statement when the scopes are kept straight.

At T8 stock is repeatable while M0c is not. Therefore run-to-run candidate variability is a genuine admission-flakiness risk at the small decode sizes: a greedy near-tie can change even when the systematic error is larger. At T>=16 stock also varies, so making only M0c deterministic cannot create stock A/A repeatability there.

The L2 ratio is **not a token-mismatch probability**. It cannot tell us whether the additional variance changes zero, some, or many of the 220-token greedy sequences. Nor does the residual oracle model establish the real trained model's token behavior.

A deterministic merge selects one accumulation order; it does not make that order stock Marlin's order. It should remove M0c A/A variance, but there is no evidence that it will reduce the systematic M0c/stock median. It can make a wrong candidate repeatably wrong just as readily as repeatably right.

### Recommendation

**Do not build the merge speculatively just because the raw chain failed.** Obtain the repeated full-depth token evidence first. Then:

- **Build before serving submission if** M0c-1/M0c-2 exact-token agreement is worse than stock A/A at c=1 or c=4, if the two candidate runs flip stock-match pass/fail, or if repeated official admission is otherwise unstable. At c=1, a stock A/A of 100% with candidate A/A below 100% is direct evidence for this decision.
- **Do not use the merge as the fix if** M0c A/A is token-stable but both candidates differ from stock in the same way. That is the systematic-error regime and needs numerics work, not determinism.
- If an 8-GPU repeated-arm check cannot be run before submission, the conservative choice is the fixed-order merge rather than relying on a lucky nondeterministic admission draw—but exact stock agreement still has to pass.

Prefer **Option F (fixed-order)** for this purpose. Its **2-4% T8 cost is CLAIMED, unbuilt and unmeasured**. Option D's exactness/determinism for up to five FP32 partials over the stated exponent-span condition is also only CLAIMED; do not assume it without the proposed bit-repeatability soak. Both options must include the norm sum, not only the stream-K merge (`box/README.md:119-141`).

## 3. Artifact verification and next-session waste checks

- **MEASURED(CPU):** current `MD5SUMS_ALL` is `6909bc812cd2cbf0ba6fd8a6b6ea19b0`; all **342** entries authenticate. All **17** `box/PINS.md5` entries authenticate. The requested driver and fixture hashes match: `box/m0_box.py` `57cefe6d861b2d7aab0c5cf66b862c34`, `tests/box_fixtures_cpu.py` `962e4fa51102fa00de5d1ad4e1dcf37a`; frozen `reviewed_r11/MD5SUMS_R11` is `6c2b7bfa34fea001ad794c403cde0dce`.
- **MEASURED(CPU):** all three modules and all three patches are byte-identical to frozen r11. M0c remains `52478b9e2cb8161ff7a35a3ddf0698f2`, patch `e5e50ca09275fbea44f8acd5ab5e54a3`; M0b and M0 are also unchanged. AST comparison found only the expected chain/startup/summary definitions changed in the driver.
- **MEASURED(CPU, independently rerun):** `tests/box_fixtures_cpu.py` completed **340/340 OK**. Those fixtures do not include B-R12-1's small early race.
- **MEASURED(retained):** local preflight A/B/D has **not passed** in r12. `box/local_preflight_r12_blocked.log` records refusal at about 3 GB free against the 5 GB gate. The review verdict explicitly assumes T3 frees space through its normal ownership path and obtains a real `LOCAL_PREFLIGHT OK`; do not bypass that gate. The startup smoke used a deterministic two-layer stub and therefore cannot validate nondeterminism discrimination.
- **MEASURED(CPU):** the build-matrix inputs are unchanged, including all matrix-relevant driver definitions, so skipping run C is reasonable. The local-preflight delta itself only adds checks for the four new chain records.

No additional box-script blocker was found in this delta. The immediate avoidable wastes are (1) spending a full H200 qualification run before the startup test can detect the demonstrated small-race class and (2) spending an 8-GPU full-depth run without an M0c A/A arm.
