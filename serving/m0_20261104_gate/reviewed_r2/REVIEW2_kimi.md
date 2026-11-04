# Round-2 delta review: M0d gate measurement (Kimi)

Written 2026-11-04T18:27:34Z after `date -u`. Scope: round-2 seals and sources, both round-1 reviews, the retained realprobe2
record, and independent CPU-only reproductions. No VM, box, `okc`, install, external network, token, git write or child agent.
Only this review file was written in the repository. My unique work directory was `/tmp/gate_review2_kimi_CkcC46`.

**Verdict: BLOCKED as sealed — the B1/B2 implementation fixes pass, but the verdict logic can reject a sound result solely on a
dose-band technicality.** This needs only a small decision-rule delta and re-seal, not more items, defects, hardware or machinery:
make the K-expert/K-expert-neg numerical dose bands and C3's global rate ratio report-only, while retaining achieved-dose
separation. Do not make that change after seeing the data.

Evidence labels: **MEASURED (review)** is source inspection or a command I ran; **MEASURED (retained)** is an earlier real-weight
or H200 receipt; **CLAIMED** is a realistic scenario or extrapolation, not an observed round-2 H200 result.

## Findings, ranked by severity

### 1. BLOCKER — K-expert dose membership can turn even infinite statistical separation into `DOES NOT SUPPORT`

**MEASURED (retained) + MEASURED (review).** The earlier real-weight L1 r0 experiment's nominal 3.8e-3 expert scaling achieved
relative L2 **0.0016990147 to 0.0072028995** over 12 instances
(`serving/m0_20261104_realprobe/diagnosis/emulate_excused.json:78-81`; injection at `diagnosis/emulate_excused.py:100-105`).
Round 2 instead requires every K-expert and K-expert-neg instance to have `rel` in **[0.0019, 0.0076]**
(`PREREG_v2.md:65-66,76-85`; `box/gate_summary.py:30-32,161-168`). Thus the new lower cutoff already excludes a real retained
measurement, albeit from the earlier oracle-output injection rather than the new kernel-path injection.

The new injection is closely comparable: isolation leaves one local route, and the kernel applies `topk_w` after the per-route
norm, before the final BF16 store (`muse_spark_fast_moe.py:3035-3057`; `_isolation` at `:4017-4025`). It is not bit-identical to
the old FP64-output experiment, so the exact round-2 doses remain unverified; the retained result establishes that falling below
the band is realistic, not merely a constructed possibility.

I called the actual round-2 functions with the retained minimum and arbitrarily strong defect statistics:

```text
dose_ok('K-expert', dose.rel=0.0016990147094213333) -> False
with bias/excess/ulpmax/batch all infinitely separated:
  doses_in_band=False, bias_ratio=inf, caught=False
```

This follows from `box/gate_summary.py:171-187`: `caught = doses_ok and any(stat separates)`. One such instance in either required
sign makes the whole run exit 1 at `:236-249`, implementing `PREREG_v2.md:84-85,169`.

**Realistic failure scenario (CLAIMED):** L1 r0 achieves about 1.7e-3 relative output movement while signed bias is about 0.95
ULP, far above the retained legitimate maxima; every cause check and every other defect passes. The summary nevertheless says
`DOES NOT SUPPORT`, and T3 stops a sound statistical design because final BF16 rounding diluted one nominal input perturbation.
That is a misleading decision, not useful negative evidence.

Keep recording the nominal factor and achieved dose and require separation **at that achieved dose**. A zero-dose defect cannot
separate anyway. The fixed-grid Q-expert/Q-row bands are different: they validate an exactly planted share and are not subject to
this final-rounding dilution.

### 2. HIGH — C3's global stock/M0d flip-rate ratio is another technical stop, not a necessary detector-validity gate

**MEASURED (review).** C3 pools every non-pooled row with dominant share >= 0.5, requires nonzero rates in both arms, and requires
the M0d/stock rate ratio in [1/4, 4] (`box/gate_summary.py:97-123`; `PREREG_v2.md:147-152`). Failure forces exit 1 even when all
25 per-instance causes, all stock-failure counterfactuals and every achieved-dose separation pass
(`box/gate_summary.py:239-249`). Fixture M9g confirms that branch; my independent run passed all 61 fixtures, including that
negative control.

The global rate is useful diagnostic evidence, but it is not the statistic being qualified and is not tied to the 25 failed units.
C2 separately checks every actual stock gate failure (`box/gate_summary.py:113-114,122`). A sparse stock sample can have a zero or
more-than-4x-different concentrated-row flip rate without invalidating M0d's one-step failures or the arithmetic detector.

**Realistic failure scenario (CLAIMED):** stock has fewer concentrated-row flips on these particular seeded inputs, C3 is zero or
just outside the ratio band, and all direct measurements support the replacement. The current verdict throws that evidence away.
Make C3 report-only. If it fails, T3 may not claim a comparable stock dominant-flip rate, but that alone should not mean the fix
is unsound.

### 3. MEDIUM — F1/F2/REFUTES describe disagreement with the oracle, not which side rounded; pooled F1 is not one single flip

**MEASURED (review).** `instance_facts()` correctly computes row gates on the worst row and batch/pooled gates over every row
(`box/gate_lib.py:186-220`). The sealed failures contain 22 row gates, three one-row `iso32` expert gates, one T8 batch and one
28-row pooled gate (`manifest/items.json:6-368`): there are **zero** multi-row `iso128` expert failures. Thus the suspected
multi-row iso misclassification does not affect this item list. The T8 and pooled counterfactuals use the full aggregate, as they
should.

I also ran the actual classifier on peaked BF16 rows. With one dominant one-step disagreement it returned F1 both when stock
matched the oracle (`m0d_equals_stock_at_dom=False`) and when M0d and stock were identical to each other but both differed from
the oracle (`True`). A pooled case with dominant flips on two rows also returned F1 with `cf_dominant_only=0`. This is exactly
what `box/gate_lib.py:203-220` implements: it removes dominant one-step disagreements per row, while reporting the dominant step
count of only the worst row.

This is not a blocker for the stated rounding-discrepancy diagnosis. It does constrain the language:

- F1 means “the dominant-element one-step counterfactual explains this gate,” not “the kernel was wrong at one element.”
- On batch/pooled units it can involve dominant flips on multiple rows; `n of 25` is not a count of single-element failures.
- The recorded `m0d_equals_stock_at_dom` (`box/gate_lib.py:212-215`; `PREREG_v2.md:157-158`) must be read in the JSON before
  assigning kernel-side versus oracle-side rounding. The Markdown summary does not print that field (`box/gate_summary.py:258-262`).

### 4. LOW — the leak scan is a fixed-schema regression, not a general real-weight detector

**MEASURED (review).** B2 is closed in the producer: scale records now contain positions, counts and SHA-256 digests only
(`box/gate_lib.py:160-170`), and the item record retains `gain_argmax` but no gain value (`box/gate_probe.py:167-175`). Round 1's
`before`/`after` arrays are gone. My full fixture run passed P4c/P4d and all other checks.

However, `weight_leaks()` recognizes deny-listed keys, the one sentinel byte sequence and the one sentinel gain
(`tests/fixtures_cpu.py:184-218`). I extracted that actual function and supplied the retained real L1 r4 effective gain **14.875**:

```text
{'observed_norm_eff_max': 14.875} -> leaks []
{'gain_max': 14.875}              -> ['x.json: key gain_max']
round-1 scale_bytes shape        -> caught by keys and sentinel bytes
```

So the green scan is supporting evidence for the fixed output schema, not proof that an arbitrary future real value would be
recognized. The current source-schema inspection is the substantive B2 closure. No current leak was found.

### 5. LOW — one fault class still needs an explicitly named external owner

**MEASURED (review).** The table assigns repack, scale layout, expert map/EP offset, norm, build, empty routing, memory corruption,
functional arithmetic and the accepted sub-ULP limit (`PREREG_v2.md:22-36`). That closes Sol's R4 as a scope correction without
adding fixtures to this run. It does not name a **shared kernel-and-oracle semantic error**. The diagnosis already says such an
error needs the independent qualification/reference (`DIAGNOSIS_fallback.md:238-240`). Keep that owner explicit; this batch and its
shared-oracle statistics cannot cover it. Real activations/full TP8-EP8 serving behavior likewise remain outside this report, not
new scope for it.

## Round-1 closure checks

- **Kimi B1 / Sol B1: CLOSED. MEASURED (review).** I independently AST-extracted the actual round-1 functions from
  `reviewed_r1/box/gate_probe.py` and the round-2 functions from `box/gate_probe.py`, drove both with values read directly from
  retained `stage_q1.json` (MD5 `1ca7aee0...`) for all 21 items, and compared pass/fail flags. Output:

  ```text
  round1 items 21 mismatches 147 gate_flag_mismatches 0
  first: L1.r0 T1 batch 0.0003328543904301153 -> None
  round2 items 21 mismatches 0 gate_flag_mismatches 0
  ```

  Round 2 records every small-T batch but removes it only from gating (`box/gate_probe.py:97-127`), assembles the retained labels
  and reproduces them at `:130-141,253-254`. The shipped R1-R6 regression also reads the retained real record independently,
  rather than manufacturing expectations from this producer (`tests/fixtures_cpu.py:491-569`).

- **Kimi B2 / Sol R5: CLOSED for the current schema. MEASURED (review).** See finding 4. No scale arrays or norm-gain values are
  serialized now; the positive control catches round 1's shape.
- **Sol B2: CLOSED in substance.** R=4 is explicitly heuristic, bounds are candidates only, neither a 480-pair false-fallback
  budget nor deployment is claimed, and the held-out layer/rank re-probe is the independent test
  (`PREREG_v2.md:87-116,172-176`). The iso1024-to-iso32/128 transfer warning is explicit.
- **Sol R3: CLOSED in substance, with finding 3's wording limit.** Per-instance dominant/all-one-step counterfactuals and F1/F2/
  REFUTES now exist (`box/gate_lib.py:186-220`), two-sided bias is implemented (`box/gate_summary.py:177-187`), and systematic
  one-step bias makes separation harder as intended (`PREREG_v2.md:132-143`).
- **Sol R4: CLOSED as a scope correction.** Exact integration checks are named for later, this run validates only its named
  arithmetic fixtures, and the exact no-local-routes invariant was added (`PREREG_v2.md:22-43,53-74`). It does not establish
  coverage of the future exact-check classes.

Both seal checks passed, including `md5sum -c --quiet serving/m0_20261104_gate/PINS_v2.md5` from the repository root and
`md5sum -c --quiet MD5SUMS_v2` from the gate directory. The requested identities reproduced: PREREG `278b904a...`, PINS
`055428d1...`, MD5SUMS `cd0a1fe0...`; frozen module `36e9d2b9711455b78be3d1de0f9525e4` and patch
`d3dc7926f67935872d8a0234ffd25c6b` are unchanged. My independent command
`PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -I -B serving/m0_20261104_gate/tests/fixtures_cpu.py` finished **GATE_FIXTURES
61/61 OK** (MemAvailable about 15 GiB at launch).

## Can an honest run finish? Walk-through of L1 r0

**MEASURED (review); native CUDA behavior remains CLAIMED until the box.** There is no longer a guaranteed exit-1 or exit-3 path
on a numerically correct complete run.

1. The producer loads the real L1/r0 slices, builds frozen M0d and stock, and records positions/build identity only
   (`box/gate_probe.py:153-174`).
2. For its retained T128 row failure, M0d's row/batch values are measured; small-T batch values are recorded for R but not gated
   individually (`:97-127,185-224`). `assemble_got()` excludes only new iso1024 and adds `T<8 pooled`; my retained-value driver
   gives zero R mismatches.
3. The retained row failure gets a full-unit cause record (`:215-224`). F2 and REFUTES follow the actual full-gate counterfactual,
   not a producer-generated expectation. C1 rejects REFUTES and NOT REPRODUCED (`box/gate_summary.py:115-121`).
4. The no-local-routes construction is exactly the frozen self-test's: remap each local ID by +32 modulo 256 and require M0d exact
   zero (`box/gate_probe.py:228-234`; frozen module `:4110-4114`). For every rank 0-7 this moves a local block to a different
   block. The retained realprobe2 record already reports `empty: pass=True, local_ids=False, max_abs=0.0` for all 21 selected
   items; I independently counted those records. Stock's zero is reported but not gated, as preregistered.
5. Defects and tables are produced at `box/gate_probe.py:268-328`; V checks all 21 records, 19 cases per arm, 13 defects, all 25
   causes and table row counts (`box/gate_summary.py:45-90`). Missing/truncated/killed data correctly gives exit 3, not a verdict.
6. R, EMPTY, C1, C2 and valid-dose separation can all finish truthfully. The two remaining false-stop risks are findings 1 and 2.

The launcher's 16-minute hard end and cleanup behavior are unchanged (`box/run_gate.sh:33-42,158-200`). Price < $3, the cumulative
45-GPU-minute two-start limit and final VM STOPPED remain operator duties, not conditions this review can verify.

## What the result may change

### If it says SUPPORTS

T3 may tell Yannic, **only for these seeded self-test inputs and 21 failure-enriched items on four layers**:

- the retained M0d values reproduced, all 25 failures were explained by one-step disagreements with the oracle, with the F1
  counterfactual count reported as `n of 25`;
- any stock gate failures passed their one-step counterfactuals, and (if C3 passes) the sampled dominant-flip rates were within
  the fixed ratio band;
- the six named arithmetic fixtures separated from the worst observed noise by at least 4x on at least one predeclared statistic
  and unit, **at their achieved valid doses**;
- M0d preserved the exact no-local-routes zero invariant;
- it is reasonable to design exact integration checks plus a narrow arithmetic-statistics gate and to preregister the independent
  held-out layer/rank re-probe.

T3 may **not** claim M0d correctness, kernel-side rather than oracle-side error, coverage of every arithmetic defect or kernel
build, coverage of repack/map/norm/build/memory classes, real-activation or full TP8/EP8 correctness, a 480-pair false-fallback
rate, or deployable/global thresholds. Candidate midpoints are not deployable, and iso1024 block bounds do not transfer to
iso32/iso128 (`PREREG_v2.md:98-116,172-174`).

### If it says DOES NOT SUPPORT

- R, EMPTY, C1/C2 or genuine achieved-dose separation failure is meaningful negative evidence about the corresponding reproduction,
  invariant, one-step explanation or proposed statistical detector; it is still not proof that frozen M0d itself is wrong.
- **C3 alone or one K-expert dose band alone does not refute the fix.** Under the current seal it honestly means only “this packet
  failed its preregistered support predicate.” Interpreting it as “the sound fix was refuted” would be misleading. That is why I
  block the current decision rule rather than recommending a post-hoc exception.

### Verdict-gate disposition I recommend

| Gate | Disposition | One-line reason |
|---|---|---|
| V complete | **Keep** | Partial evidence must never receive a verdict. |
| R reproduced | **Keep** | The retained failures must be the same measured events. |
| EMPTY exact zero | **Keep** | It is deterministic and independent of statistical tolerance. |
| C1 no REFUTES / NOT REPRODUCED | **Keep** | It directly tests the one-step cause on each retained failing unit; F1 itself is not required. |
| C2 stock-failure counterfactuals | **Keep** | It checks every actual stock failure rather than a proxy count. |
| C3 global rate ratio | **Report-only** | It is ancillary population behavior and can reject an otherwise sound detector. |
| Q-expert/Q-row fixed-share dose bands | **Keep** | They verify exact grid-step fixture construction, with negligible binomial risk. |
| K-expert/K-expert-neg rel bands | **Report-only** | Final BF16 rounding makes nominal-to-achieved relative L2 unstable; require achieved-dose separation instead. |
| K-scale16 nonzero and `same_build` | **Keep** | These prevent vacuous evidence and a build-confounded scale experiment. |
| O-group16 nonzero | **Keep** | A no-op output-store fixture is not evidence. |
| Required-defect separation | **Keep** | This is the actual predeclared detector test at achieved dose. |
| F1 count, oracle-side flag, signed-bias summaries, candidate bounds | **Report-only (already)** | They inform design but are not independent validity predicates or deployable limits. |

## What remains open to choice after the data

For **this verdict**, nothing: no gate demotion, dose exception, statistic selection, threshold adjustment or reinterpretation may
be chosen after seeing the raw tables. If the current seals are used unchanged, every exit-1 branch goes back to Yannic as written.

After a SUPPORTS result, the later replacement design still has to choose and seal its exact-check implementation, final rejection
predicate, selected candidate statistics/bounds and units, sweep placement, and zero-noise/undefined-statistic behavior before the
held-out start. The held-out layers/ranks and predicate must be fixed before that start. A held-out false fallback goes to Yannic;
it must not trigger widening or re-tuning on the held-out data (`PREREG_v2.md:104-116`).

## What I could not verify

- Actual H200 M0d/stock/oracle vectors, native 1e-9 reproduction, C1-C3 outcomes, real round-2 noise, achieved K-scale/K-expert
  doses and separations, native runtime/memory and detached cleanup. The 61/61 stand-in fixtures are not sm_90a arithmetic.
- Whether the earlier retained 1.699e-3 minimum will recur for fixed expert 5 through the new kernel path; the original real-weight
  slices used by the CPU diagnosis are not retained locally. It is evidence of a realistic band failure, not a predicted certain one.
- Current spot price, VM state, the two-start accounting and final STOPPED receipt.
- General leak detection for arbitrary future schemas; only the current producer schema and supplied positive controls were checked.
