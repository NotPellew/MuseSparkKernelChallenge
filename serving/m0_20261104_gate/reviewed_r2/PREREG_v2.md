# PRE-REGISTRATION v2: the gate measurement (written 2026-11-04 18:05 UTC, `date -u`, before any box run)

Round 2, after `REVIEW_sol.md` and `REVIEW_kimi.md` (both BLOCKED) and T3's decisions 1-5 of 2026-11-04.
- **No box run has happened.** `PREREG.md` (round 1, md5 e88c6709) is kept unchanged. Round 1 is frozen in
  `reviewed_r1/` (its `MD5SUMS` verifies there).
- **This file supersedes PREREG.md where it says so;** PREREG.md sections 1 to 3 and 8 to 9 hold otherwise.
- **Sealed** by md5 in `PINS_v2.md5`, which the launcher checks first.
- **Report only.** Step 1 only; the new self-test is not designed here.
- **Fixed in advance:** every rule and threshold below. No threshold is chosen after seeing data.
- **Labels:** MEASURED / CLAIMED.

## 0. What changed, and why

| # | change | finding |
|---|---|---|
| 1 | **The certain false verdict is fixed.** The producer records `batch` for every T (T1..T7 included), as the batch's replay did; it gates only what the module gates. On a perfect run the reproduction has zero mismatches. **Regression from the retained real record:** the producer's own `module_values` / `assemble_got` / `reproduce`, driven by `stage_q1.json`'s values (not by this producer), give 0 mismatches on all 21 items. The same harness on round 1's producer gives 147 (MEASURED). The producer's gating also reproduces the batch's own pass / fail flag for every gate (`tests/fixtures_cpu.py` R1-R6). Every other exit-1 / exit-3 path was checked against the real schema the same way (section 7). | Sol B1, Kimi B1, T3 1 |
| 2 | **No weight or scale byte in any result.** The scale defect records only positions, counts and sha256 digests. The norm gain's max / median values are dropped; only its argmax position is kept. A leak-scan fixture fails on any deny-listed key, any run of the input scale bytes, or the input gain value. It catches round 1's record shape (positive control). | Sol R5, Kimi B2, T3 2 |
| 3 | **The cause test tests the cause, per failing instance** (section 6). It records directly the dominant element's share, its grid distance for M0d and for stock, how many other elements differ, and two counterfactuals: every one-step disagreement removed, and **only the dominant one-step disagreements removed**. It classifies each instance as F1 / F2 / REFUTES and counts them. Also added: the no-local-routes exact-zero invariant, two-sided bias, and dose-gated defects. | Sol R3, Kimi 1 / 3, T3 3 |
| 4 | **The direction of the fix is fixed (T3), and the coverage stated** (section 1). Integration faults go to future exact checks; only functional kernel arithmetic goes to a narrow statistical gate. The required defects are now the arithmetic class only. A toward-zero kernel defect (K-expert-neg) was added. | Kimi 2, T3 4 |
| 5 | **The verdict is narrowed** (sections 5 and 7). R = 4 stays fixed and is not re-derived. Bounds are CANDIDATES only and are never deployed from this batch. The second start's re-probe on held-out layers and ranks is the independent test. The sqrt rule encodes no false-fallback budget, and its margins are reported on both sides. | Sol B2, Kimi 3, T3 5 |

## 1. Coverage: which fault class goes to which check (T3 decision 4)

| fault class | future check (not built here) | tested by THIS batch? |
|---|---|---|
| wrong repack (nibbles, rows, bank layout) | EXACT: inverse repack compared byte for byte with the native tensors; bank hash, guard bytes | **no** |
| wrong scale bytes / scale layout | EXACT: the same inverse-repack byte compare | **no** (K-scale16 here is a kernel-arithmetic stand-in, below) |
| wrong expert map / EP offset | EXACT: map and offset identity; one-hot response per local expert | **no** |
| wrong norm (weights, eps, centre) | EXACT: known-answer norm plus the existing norm guards | **no** |
| wrong build / defines / library | EXACT: define allowlist, loaded-library digest | **no** |
| no-local-routes output | EXACT: zero (the existing invariant) | **yes, as an invariant** (section 6) |
| memory corruption / stale scratch | EXACT: guard bytes, bank hash, repeated known-answer calls | **no** |
| **functional kernel arithmetic** (accumulation, rounding, epilogue, routing-weight application, dequant arithmetic with correct bytes, output store) | **narrow STATISTICAL gate** | **yes**: the noise of the candidate statistics on real weights for both arms, and the required arithmetic-class defects of section 4 at their achieved dose |
| defects at or below one BF16 ULP that are unbiased and sparse | none can see these against one FP64 oracle | no (an accepted limit) |

So a SUPPORTS here says nothing about the exact-check classes; those checks are designed later.

## 2. Items (PREREG 2 unchanged) plus one exact invariant per item

The same 21 items (9 fallbacks, 8 forced-sweep failures, 4 controls), the same 25 failing instances, the same inputs.

**Added per item:** the module's own no-local-routes batch (its `_self_test` construction: `_synthetic(8, …, seed 999)`
with every local route remapped out of range). Both M0d and stock run it, and exact zeros are recorded.

## 3. Statistics (PREREG 3 unchanged), with these additions

**Dose** of a planted defect is measured against the arm's own clean output on the defect's unit, so legitimate noise
does not count:
- `steps`: the mean grid move over the unit's nonzero elements;
- `rel`: `||defective - clean|| / ||clean||`;
- `moved`: the share of elements that moved.

## 4. Planted defects (replaces PREREG 4): arithmetic class only, each dose-gated

**Fixed parameters:** local expert 5, row 7, `j*` = the channel with the largest post-expert-norm gain.
`share_E = 0.465` and `share_R = 0.485` are the qualification's own first-pass shares (its `(target/ref)^2`).
Fixed shares replace the rel-L2 tuning: on peaked rows that tuning is bimodal, so it would plant an unstable dose.

**Required:**

| id | arithmetic fault it stands for | how | unit | dose rule (every one of the 21 instances) |
|---|---|---|---|---|
| Q-expert | one-sided rounding / epilogue error on one expert | the qualification's bump rule (seed 11) on M0d's output: share_E of nonzero elements +1 step away from zero, iso1024 block 5 | block | `steps` in [0.8, 1.25] x 0.465 |
| Q-row | the same on one row | share_R, +2 steps, T128 row 7 | row | `steps` in [0.8, 1.25] x 0.97 |
| K-expert | routing-weight application error, through the kernel | `tw` of expert 5's rows x (1 + 3.8e-3), M0d rerun on iso1024 | block | `rel` in [0.5, 2] x 3.8e-3 |
| K-expert-neg | the same toward zero (a negative subtle shift) | `tw` x (1 - 3.8e-3) | block | `rel` in [0.5, 2] x 3.8e-3 |
| K-scale16 | dequant arithmetic on a block scale, through the kernel | expert 5's W2 FP8 scales for channel `j*`, k-blocks 0..15, x2 (or /2 to stay in 0x40..0x7E); FastMoe rebuilt from those bytes; oracle from the true bytes | block | `rel` > 0 **and** the build is unchanged (`same_build`) |
| O-group16 | output store / epilogue corruption | T128 row 7, the 16-wide output group holding `j*`, x2 | row | `rel` > 0 |

**Report only:**
- Q-expert-neg: share_E, -1 step;
- Q-expert-tuned, Q-row-tuned, Q-expert-iso32: the qualification's faithful tuned versions;
- K-scale1, K-scale16-mid;
- O-elem4.

**Why the bands:**
- [0.8, 1.25] for fixed shares: binomial spread over at least 4,096 elements is under 2 %, so any larger deviation means
  the defect was not planted as specified.
- [0.5, 2] for a relative scale: a relative change `e` moves a BF16 element by `e |v| / ulp(v)` steps, which spans a
  factor 2 across mantissa positions (Sol's [1.0, 1.5] example shows an element can stay put).
- For K-scale16 and O-group16 the effect depends on the channel's weights, so there is no nominal dose. They must change
  the output, and K-scale16 must keep the build.

An instance outside its band is not evidence: its defect counts as **not caught** (section 5). That covers both a weak
(under-dosed) fixture and an accidentally strong one.

## 5. Separation (replaces PREREG 5's decision use; its R and noise definition stay)

**The rule:**

```
worst noise   N(s)     = max over BOTH arms, all 21 items, every legitimate unit, of |bias| / excess / ulpmax / batch
                          (units: rows of every case; iso1024 blocks; batches with T >= 128)
weakest defect D(s, d) = min over the 21 instances of |s| on the defect's unit     (TWO-SIDED: a negative bias counts)
d is caught           iff every instance's dose is in band  AND  some s has  D(s, d) >= R x N(s),   R = 4 (fixed, not re-derived)
```

**What this rule is:**
- R = 4 is a **heuristic** separation factor (PREREG 5's reasoning), not a bound on false fallback or on coverage.
- The sample is failure-enriched and covers four layers. Rows share weights, gains and seeds, so they are not
  independent samples of layer-level noise.
- A missed defect is the costlier error. If the two sides do not separate, the result stays **does not support**.

**Candidate bound** (reported only):

```
B(s) = sqrt(N(s) x min over the defects s catches of D(s, d))
```

For each B the summary reports both margins: noise side `B / N` and defect side `D / B`.
- **The sqrt rule encodes NO false-fallback budget.** It is the geometric midpoint, nothing more.
- **Candidate bounds are never deployed from this batch.** A bound computed on iso1024 blocks (32 rows per expert) does
  not transfer to iso32 / iso128 (1 / 4 rows), a different noise regime.

**The held-out test (the second start).** The re-probe will use layers and ranks NOT used here to derive bounds.
**Any false fallback there goes to Yannic, never to a wider bound.**

## 6. Validity, cause and invariants (replaces PREREG 6)

**V Complete.** All of the following, or **INCOMPLETE: no verdict** (exit 3):
- PREREG 6's list, plus per item the no-local-routes record and one cause record per failing instance;
- the 13 defect records.

**R Reproduced.** Unchanged (relative difference <= 1e-9 on every recorded value), now with the small-T batch values the
replay recorded.

**C1 Cause, per failing instance.** The unit is the failing gate's rows: the worst row for a row / one-row iso32 gate;
every row of the case for the T8 batch and pooled gates. Recorded: the dominant element's energy share, its grid distance
for M0d and stock, whether M0d equals stock there, the count of other differing elements, and three gate values (as
measured; all one-step disagreements removed; only the dominant elements' one-step disagreements removed).

| class | meaning |
|---|---|
| **F1** | the dominant element differs by exactly one step, and removing that alone (per row of the unit) brings the gate under its bound: a dominant-element one-ULP flip |
| **F2** | not F1, but removing all one-step disagreements brings the gate under its bound: one-step rounding, not dominant-only |
| **REFUTES** | removing all one-step disagreements still leaves the gate failing: the failure needs errors larger than one step. **This refutes the cause for that instance.** |

**C1 holds iff** all 25 cause records exist and **none is REFUTES**. The F1 count ("n of 25") is reported in the verdict.
What would refute the dominant-flip explanation specifically, per row: the dominant element is unchanged, or it differs
by 2 or more steps, or removing its one step does not pass the gate. Those instances are F2 or REFUTES and are counted.
F2 is still rounding. A systematic one-step shift on many elements (Sol's counterexample) is F2 here. It is caught by
section 5 instead: it inflates `N(bias)`, so the bias-detected defects (Q-expert, K-expert, K-expert-neg) cannot separate,
and the result is **does not support**.

**C2 (stock).** Unchanged: every module gate stock fails passes once its one-step disagreements are removed.

**C3 (stock shows the same mechanism at a comparable rate).**
- Rate per arm = rows whose dominant element (share >= 0.5) differs by exactly one step, over rows with share >= 0.5.
- Both rates must be > 0, and M0d / stock must lie within [1/4, 4].
- Basis: the diagnosis measured M0d's L2 distance to the oracle at about 1.5x stock's. A flip rate scales as L2^2, so
  about 2.3x; the band allows up to 4x either way.
- Outside the band, M0d and stock behave differently from the claim.

**EMPTY (exact invariant).** For every item the no-local-routes batch has no local route, and **M0d's output is exactly
zero**. Stock's result is reported.

**Oracle side (report).** Per instance, whether M0d equals stock at the dominant element. Equal and both off the oracle
means the oracle's own rounding is the odd one out.

## 7. Verdict (replaces PREREG 7)

| condition | verdict | exit |
|---|---|---|
| the fetch failed closed | **FETCH FAILED CLOSED: no verdict** | 4 |
| V fails | **INCOMPLETE: no verdict** | 3 |
| R fails | **DOES NOT SUPPORT (not reproduced)** | 1 |
| EMPTY fails | **DOES NOT SUPPORT (M0d broke an exact invariant)** | 1 |
| C1, C2 or C3 fails | **DOES NOT SUPPORT (cause not confirmed)** | 1 |
| any required defect not caught (dose out of band, or not separated) | **DOES NOT SUPPORT** | 1 |
| otherwise | **SUPPORTS (narrow)** | 0 |

**SUPPORTS (narrow) means exactly this:** the cause was confirmed (no instance needs more than one-step errors; F1
reported as n of 25), and the named arithmetic-class defects separated from noise at their achieved dose, on these 21
items. It says nothing about the exact-check fault classes. Its bounds are candidates only.

**DOES NOT SUPPORT** goes to Yannic; T3 stops.

**Every exit-1 / exit-3 path checked against the real schema** (MEASURED, `tests/fixtures_cpu.py`):
- reproduction: R2 / R5, from the retained record;
- gating against the batch's own flags: R3 / R4;
- completeness constants equal the producer's: R6, plus the stand-in run's completeness;
- the dose bands of the fixed-share bumps hold by construction: P4;
- the cause records exist for every instance: P5;
- the empty invariant is produced: P4b.

The launcher still exits 6 when cleanup is not verified.

## 8. Data handling (adds to PREREG 8)

- Results hold outputs, statistics, positions and digests only.
- No input weight value: no scale byte, no norm gain value. The fixture P4c scans every result file for this.
- The kept full vectors are **outputs** of seeded synthetic inputs (oracle, M0d, stock), as both reviews accept.

## 9. Budget (unchanged)

Expected about 11 GPU-min (CLAIMED); the launcher's hard end is launch + 16 min, about 20 GPU-min worst case including the
operator's steps. One start. The 45-minute two-start total is the operator's to enforce.
