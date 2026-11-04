# PRE-REGISTRATION v3: the gate measurement (written 2026-11-04 18:40 UTC, `date -u`, before any box run)

Round 3, after `REVIEW2_sol.md` and `REVIEW2_kimi.md` (both BLOCKED on decision logic) and T3's decisions 1-5. These are
**pre-data** changes to the decision logic and one data hole. No measurement, item, defect, statistic, budget or
behaviour changes otherwise.
- **No box run has happened.**
- **Kept unchanged:** `PREREG.md` (e88c6709) and `PREREG_v2.md` (278b904a). Round 2 is frozen in `reviewed_r2/` (its
  `MD5SUMS_v2` verifies there), round 1 in `reviewed_r1/`.
- **This file supersedes v2 / v1 where it says so;** everything else in them holds.
- **Sealed** in `PINS_v3.md5`, which the launcher checks first.
- **Fixed in advance:** every rule below. No threshold is chosen after seeing data.

## 0. What changed, and why

| # | change | finding |
|---|---|---|
| 1 | The verdict gates follow `REVIEW2_kimi.md`'s disposition table exactly (section 1). C3's rate ratio and the K-expert / K-expert-neg relative dose bands become **report-only**. K-expert and K-expert-neg still need a **nonzero** achieved dose, and separation is computed at the dose actually achieved. A regression shows the retained real-weight dose 0.0016990147 (below the old band) with separation now **supports**; a zero-dose / no-op K-expert still fails. | Kimi 1-2, Sol B1, T3 1 |
| 2 | **No content digest of scale bytes is retained.** A digest of one byte (K-scale1) reveals the byte by enumeration. The same reasoning applies to the 16 low-entropy scale bytes of K-scale16 / K-scale16-mid, so all scale digests are removed. The records keep positions, change counts and `same_build`. The leak-scan fixture now also flags any `sha256_*` key and any 64-hex digest of a one- or two-byte string, under any key. | Sol B2, T3 2 |
| 3 | **PREREG_v2 section 6's claim is withdrawn:** "a systematic one-step shift ... inflates `N(bias)`, so the bias-detected defects cannot separate, and the result is does not support". It is false: other statistics can catch those defects (Sol's counterexample). No bias verdict gate is added. A sealed, mechanical report field **`bias statistic viable: yes / no`** is added instead (section 3). | Sol R3, T3 3 |
| 4 | "Supports" now says **one-step disagreement with the oracle**, not kernel-side error. Kimi's "may tell Yannic" and "may not claim" lists are adopted, adapted to these gates. Pooled / batch F1 can involve several rows' dominant flips. | Kimi 3, T3 4 |
| 5 | The fault class without an owner gets its external owner (section 5). | Kimi 5, T3 5 |

## 1. Verdict gates (replaces PREREG_v2 section 7's gate list; the exit codes stay)

| gate | disposition |
|---|---|
| V complete | **gate** (else INCOMPLETE, exit 3) |
| R reproduced | **gate** |
| EMPTY: M0d's no-local-routes output exactly zero | **gate** |
| C1: no instance REFUTES or NOT REPRODUCED (F1 itself not required) | **gate** |
| C2: every stock gate failure passes once its one-step disagreements are removed | **gate** |
| C3: the dominant-flip rate ratio M0d / stock in [1/4, 4] | **report-only** |
| Q-expert / Q-row fixed-share dose bands ([0.8, 1.25] x 0.465 / 0.97 steps) | **gate** |
| K-expert / K-expert-neg relative bands ([0.5, 2] x 3.8e-3) | **report-only**; a nonzero achieved dose (`rel` > 0) is a **gate** |
| K-scale16 nonzero dose and `same_build` | **gate** |
| O-group16 nonzero dose | **gate** |
| Required-defect separation at the achieved dose (PREREG_v2 5, R = 4, two-sided) | **gate** |
| F1 count, oracle-side flag, signed-bias summaries, candidate bounds, `bias statistic viable` | **report-only** |

**Verdict:**

| condition | verdict | exit |
|---|---|---|
| the fetch failed closed | FETCH FAILED CLOSED: no verdict | 4 |
| V fails | INCOMPLETE: no verdict | 3 |
| R, EMPTY, C1, C2 or any required defect (its gated dose, then its separation) fails | **DOES NOT SUPPORT** (to Yannic) | 1 |
| otherwise | **SUPPORTS (narrow)** | 0 |

## 2. Data handling (adds to PREREG_v2 8)

- Scale-defect records hold positions (expert, channel, k-blocks) and change counts (doubled / halved) only. There is no
  content digest of any scale or weight region.
- The kept full vectors remain outputs of seeded synthetic inputs.

## 3. Systematic bias: the claim withdrawn, one mechanical field added

**The withdrawal.** PREREG_v2 section 6's sentence that a systematic one-step shift cannot reach "supports" is
withdrawn. Under the "some statistic separates" rule, a clean arm with a coherent one-step bias can still support, when
the planted defects are caught by `excess`, `ulpmax` or `batch` instead.

**`bias statistic viable: yes / no`** (sealed, computed by `gate_summary.py`, printed at the top of `SUMMARY.md`):
- **yes** iff each dense bias-sensitive required defect (**Q-expert, K-expert, K-expert-neg**) has its gated dose AND
  separates on the **signed-bias statistic itself** (two-sided |bias|, iso1024 block unit) by the same R = 4, at the
  dose achieved.
- **no** otherwise.

**The design rule this fixes now:**
- The replacement self-test **may use the signed-bias statistic only if this field says yes**.
- If it says no, "supports" still stands for exactly what it says (section 4), but the bias statistic is **out of the
  planned design**.

The **signed bias of the clean arms, per arm** (mean, most negative, most positive, positive / negative share over
iso1024 blocks) is printed prominently at the top of `SUMMARY.md`, next to the field.

## 4. What "supports" may claim (replaces PREREG_v2 7's meaning)

**SUPPORTS (narrow)** means: every failing gate was a **one-step disagreement with the oracle**, and the named
arithmetic-class defects separated from noise at their achieved dose, on these 21 items.
- It is not proof of a kernel-side error: either side's rounding can produce the disagreement.
- F1 means "the dominant-element one-step counterfactual explains this gate".
- On the T8 batch and pooled units, F1 can involve dominant flips on **several rows**. "n of 25" is not a count of
  single-element failures.
- Before assigning kernel-side or oracle-side rounding, read each instance's `m0d_equals_stock_at_dom` in the item JSON.

**If it says SUPPORTS, T3 may tell Yannic**, only for these seeded self-test inputs and 21 failure-enriched items on four
layers:
- The retained M0d values reproduced. All 25 failures were explained by one-step disagreements with the oracle; the F1
  counterfactual count is reported as "n of 25".
- Every stock gate failure, if any, passed its one-step counterfactual. C3's dominant-flip rates and their ratio are
  reported, not gated.
- The six named arithmetic fixtures separated from the worst observed noise by at least 4x, on at least one predeclared
  statistic and unit, **at their achieved doses**. The doses were: Q-expert / Q-row within their fixed-share bands;
  K-expert / K-expert-neg nonzero (their nominal relative band reported); K-scale16 nonzero with the build unchanged;
  O-group16 nonzero.
- The `bias statistic viable` field is yes or no, with its consequence (section 3).
- M0d preserved the exact no-local-routes zero invariant.
- It is reasonable to design exact integration checks plus a narrow arithmetic-statistics gate, and to preregister the
  independent held-out layer / rank re-probe.

**T3 may NOT claim:**
- M0d correctness;
- kernel-side rather than oracle-side error;
- coverage of every arithmetic defect or kernel build;
- coverage of the repack / map / norm / build / memory classes;
- coverage of a shared kernel-and-oracle semantic error (section 5);
- real-activation or full TP8 / EP8 correctness;
- a 480-pair false-fallback rate;
- deployable or global thresholds;
- a comparable stock dominant-flip rate, when C3 is outside its band.

Candidate midpoints are not deployable. iso1024 block bounds do not transfer to iso32 / iso128.

**If it says DOES NOT SUPPORT:** an R, EMPTY, C1 / C2, gated-dose or separation failure is meaningful negative
evidence about that reproduction, invariant, one-step explanation, fixture or detector. It is still not proof that
frozen M0d is wrong. A gated-dose failure means the fixture did not qualify, not that a statistic failed on a valid
defect; the raw table keeps that distinction. It goes to Yannic as written; no gate is demoted after the data.

## 5. Coverage (adds one row to PREREG_v2 section 1's table)

| fault class | owner (external to this batch) | tested by THIS batch? |
|---|---|---|
| **shared kernel-and-oracle semantic error** (both compute the same wrong thing, so every oracle comparison passes) | **the M0d qualification's independent reference**: `serving/m0_20261103/box/m0_box.py` `ref_models`, which shares no helper with the module and must equal the module oracle bit for bit (`indep_bit_equal == 1`, gated in the qualification's numerics); plus the serving agreement checks against stock | **no** (no shared-oracle statistic can see it) |

## 6. Unchanged

Items, inputs, statistics, planted defects and their doses, R = 4, the candidate-bound formula and its "not deployable"
status, the held-out re-probe rule, data handling, the launcher, budget (expected about 11 GPU-min CLAIMED, worst case
about 20) and every exit code.
