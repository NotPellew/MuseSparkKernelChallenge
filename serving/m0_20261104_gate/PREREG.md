# PRE-REGISTRATION: the gate measurement on one H200 (written 2026-11-04 17:20 UTC, `date -u`, before any box run)

Step 1 of option 1 in `serving/m0_20261104_realprobe/DIAGNOSIS_fallback.md` (Yannic's approval 2026-11-04 ~15:50 UTC).
**Report only.** No patch, module (36e9d2b9), seal or earlier result changes. The new self-test is NOT designed here.
This file is sealed by md5 in `PINS.md5`; the launcher refuses to run if it changed. Every rule and threshold below is
fixed now. **No threshold is chosen after seeing data.** Labels: MEASURED / CLAIMED.

## 1. Questions

1. Are the batch's failing self-test gates one-BF16-ULP rounding disagreements (the claim in DIAGNOSIS sections 0 to 2),
   for M0d and in the same way for stock Marlin, on the self-test's own inputs?
2. Do the candidate statistics (section 3) separate legitimate rounding noise from the planted defects (section 4) by the
   required factor (section 5), measured on the same statistic and the same real weights?

## 2. Items (fixed; `manifest/items.json`, made by `local/make_plan.py` from the batch record `stage_q1.json` md5 1ca7aee0)

21 (layer, rank) items: the 9 fallbacks, the 8 FAST items with forced-sweep failures, and 4 passing controls.

- The failing gate instances are the 25 that the batch recorded. Their values must reproduce (section 6).
- Each control is fixed by a rule: per sampled layer, the lowest rank whose full sweep passed every gate in the batch.

| item | role | batch sweep | failing gate instances (batch values) |
|---|---|---|---|
| L1 r0 | fallback | full | T128 row 5.4775e-03 (serving) |
| L1 r3 | fallback | full | T400 row 6.5727e-03 (serving) |
| L1 r6 | fallback | full | T400 row 6.7606e-03 (serving) |
| L2 r0 | fallback | full | T400 row 5.9775e-03 (serving) |
| L2 r1 | fallback | short | T128 row 5.6735e-03 (serving); T256 row 6.6459e-03 (forced) |
| L31 r3 | fallback | short | T385 row 6.0198e-03 (forced); T400 row 6.5568e-03 (forced); iso32 expert 3.5387e-03 (serving) |
| L31 r6 | fallback | short | iso32 expert 3.7718e-03 (serving) |
| L59 r2 | fallback | short | iso32 expert 4.2254e-03 (serving) |
| L59 r6 | fallback | short | T128 row 5.7899e-03 (serving) |
| L2 r4 | forced | short | T400 row 5.6711e-03 |
| L2 r7 | forced | short | T385 row 6.2217e-03 |
| L31 r1 | forced | short | T32 row 5.2262e-03 |
| L31 r4 | forced | short | T256 row 6.5147e-03; T400 row 6.0519e-03 |
| L31 r7 | forced | short | T8 batch 1.5706e-03 |
| L59 r0 | forced | short | T385 row 5.2521e-03 |
| L59 r4 | forced | short | T5 row 6.4339e-03; T385 row 6.1821e-03; T400 row 6.4616e-03; pooled T<8 1.7853e-03 |
| L59 r5 | forced | short | T385 row 5.6152e-03; T400 row 6.2346e-03 |
| L1 r1 | control | full | none |
| L2 r2 | control | short | none |
| L31 r0 | control | full | none |
| L59 r1 | control | short | none |

**Per item, on the H200:**
- **M0d:** the FastMoe is built by the frozen module's own functions from the slice's bytes, with no self-test, as
  `realprobe.rebuild_fast` did for the batch's recomputation.
- **Stock:** Marlin, prepared as the qualification prepares it (`m0_box.marlin_stock`) and run **twice**. Its A/A
  bit-equality is recorded.
- **Oracle:** the module's own FP64 `_reference`.
- **Inputs:** the self-test's own constructions with the module's seeds: `_synthetic` at T = 1..8, 16, 17, 32, 128, 256,
  385, 400; `_isolation` at 32 and 128. Added: `_isolation` at 1024 (seed 7000 + 1024), which gives 32 rows per expert,
  the block unit the candidate statistics need.

## 3. Statistics (exact on the BF16 grid; `box/gate_lib.py`)

All are computed for each arm (M0d, stock) against the oracle's BF16 output, on rows, on iso blocks (block e = local
expert e's rows) and on batches.

**Terms:**

- `ord(v)` is the position on the ordered BF16 grid.
- `n_j = |ord(out_j) - ord(ref_j)|` is the distance in grid steps ("ULPs").
- `m_j = sign(ref_j) (ord(out_j) - ord(ref_j))` is the signed move away from zero; it is `|ord(out_j)|` when `ref_j = 0`.
- `step_j` is one grid step at `ref_j` toward `out_j`.
- A significant element has `|ref_j| >= 2^-8 x max |ref|` over the unit.

**Statistics:**

| statistic | definition |
|---|---|
| `rel` | `||out - ref|| / ||ref||`, the module's row / expert / batch statistic |
| `cf_rel` | `rel` with every `n_j = 1` element replaced by `ref_j` (the one-ULP counterfactual) |
| `excess` (beyond one ULP) | `|| max(0, |out_j - ref_j| - step_j) || / ||ref||` |
| `bias` (signed mean error in ULPs) | the mean of `m_j` over significant elements. Defined on a row only when the row has at least 32 significant elements. |
| `ulpmax` | `max n_j` over significant elements |
| `batch` | `rel` over a batch, only for T >= 128: T128, T256, T385, T400, iso128, iso1024 |

**Recorded per item:**
- every row, for both arms (`_rows.csv.gz`);
- every iso block, for both arms (`_blocks.csv`);
- per case: the module's gate values and their counterfactuals, which gates fail, stock A/A, and the dominant-element
  one-step count;
- element-level evidence for each case and arm's worst row: up to 64 differing elements with both bit patterns and
  signed distance, the 8 largest oracle elements, the energy share and the one-ULP floor;
- for each of the 25 failing instances, the worst row's full oracle, M0d and stock vectors (4,096 BF16 patterns each).

## 4. Planted defects (on real weights, on the box; `gate_probe.planted`)

Fixed parameters: local expert 5 and row 7 (the qualification's), `j*` = the channel with the largest post-expert-norm
gain, k-blocks 0..15.

**Required.** Each must be caught (section 5).

| id | what | how | unit |
|---|---|---|---|
| Q-expert | the qualification's "one expert off" | OracleExt's rule on M0d's output: seed 11, a `frac` share of nonzero elements moved 1 step away from zero, `frac` tuned in its two passes toward rel L2 = sqrt(2.8e-3 x 5.2e-3) = 3.82e-3; on iso1024 block 5 (32 rows) | block |
| K-expert | the same expert defect through the kernel | `tw` of expert 5's rows x (1 + 3.8e-3) in iso1024, M0d rerun | block |
| K-scale16 | a wrong block scale, through the kernel | expert 5's W2 FP8 scale bytes for output channel `j*`, k-blocks 0..15, x2 (byte + 8; byte - 8, i.e. /2, where +8 would leave 0x40..0x7E); FastMoe rebuilt from the modified bytes; oracle from the true bytes; iso1024 | block |
| Q-row | the qualification's "one row off" | OracleExt's rule, step 2, `frac` tuned toward 1.5 x 5.2e-3 = 7.8e-3 (cap 1), on T128 row 7 | row |
| O-group16 | a 16-wide output group wrong by x2 | T128 row 7, elements `16 floor(j*/16)` .. +15 doubled | row |

**Report only:**
- K-scale1: one k-block of channel `j*`;
- K-scale16-mid: channel 2048, k-blocks 0..15;
- O-elem4: row 7's dominant element +4 steps;
- Q-expert-iso32: the faithful iso32 row-5 version of Q-expert.

## 5. The separation rule (fixed now)

For each required defect `d` and each statistic `s` in {`bias`, `excess`, `ulpmax`, `batch`} on `d`'s unit:

```
worst noise  N(s)    = max over BOTH arms, all 21 items, every legitimate unit:
                         |bias|, or excess / ulpmax / batch
                       units: rows of every case; iso1024 blocks; batches with T >= 128
weakest defect D(s,d) = min over the 21 instances of s on the defect's unit
                        (bias must be > 0; an undefined value counts as 0)
s separates d           iff  D(s,d) >= R x N(s),  with  R = 4
d is caught             iff  some s separates d
```

**Why R = 4, from the arithmetic and not from these results:**
- **Defect side, a factor 2.** A relative perturbation `e` moves an element by `e |v| / ulp(v)` grid steps, and
  `ulp(v) / |v|` spans a factor 2 in BF16 (2^-8 to 2^-7). The same defect on unsampled weights with less favourable
  mantissas can therefore read up to 2x weaker than the weakest instance measured here.
- **Noise side, a factor 2.** The noise maximum is taken over 21 of the 480 (layer, rank) pairs.
  - For statistics made of independent one-step events, the maximum grows about like `sqrt(2 ln N)`; going from about
    1.3e3 to 3e4 blocks multiplies it by about 1.2.
  - Statistics dominated by one dominant-element step are capped by the one-step arithmetic.
  - Factor 2 covers both cases.
- So `R = 2 x 2 = 4`.

**Future bound (fixed formula, reported, not applied here):** for each statistic that separates the defects it catches,
`B(s) = sqrt(N(s) x min over those defects of D(s,d))`. That is the geometric midpoint, which leaves at least 2x on each
side when R >= 4.

## 6. Validity and the claim tests (fixed now)

**V Complete.** All of the following, or **INCOMPLETE: no verdict** (exit 3). A partial run is never called complete.
- all 21 items;
- each item has 18 cases plus the pooled T<8 gate, both arms, all 9 defects;
- the row table has 4,908 lines (2 x 2,454 rows) and the block table 192;
- the measure stage exited 0;
- the fetch receipt is present.

**R Reproduced.** Every gate value the batch recorded for each item (row, batch, expert, pooled; 18 labels) is
reproduced by this run's M0d output to a relative difference <= 1e-9. Otherwise: **DOES NOT SUPPORT (not reproduced).**

**C1 (M0d).** Every one of the 25 failing gate instances fails here too and **passes once its one-step disagreements are
removed** (the counterfactual `cf` value is below the bound).

**C2 (stock).** Every module gate that stock fails on these inputs, if any, passes once its one-step disagreements are
removed.

**C3 (stock).** Stock shows the mechanism: at least one row with share >= 0.5 whose dominant element differs from the
oracle by exactly one step, over all items.

**Reported, no threshold** (the claim says only "lower but non-zero"):
- M0d vs stock: gate failure counts, dominant-flip counts, one-step and multi-step element counts;
- the systematic `bias` per arm (mean and positive share over iso1024 blocks). This is the risk named in DIAGNOSIS 3.
  Any systematic offset enters `N(bias)` directly, so it can only make separation harder.

## 7. Verdict (`box/gate_summary.py`; T3 reads the raw tables, the summary only applies sections 5 and 6)

| condition | verdict | exit |
|---|---|---|
| the fetch failed closed (pin, content address, HTTP, cap) | **FETCH FAILED CLOSED: no verdict** | 4 |
| V fails | **INCOMPLETE: no verdict** | 3 |
| R fails | **DOES NOT SUPPORT THE FIX (not reproduced)** | 1 |
| C1, C2 or C3 fails (stock and M0d behave differently from the claim) | **DOES NOT SUPPORT THE FIX** | 1 |
| any required defect not caught (the separation fails) | **DOES NOT SUPPORT THE FIX** | 1 |
| otherwise | **SUPPORTS THE FIX** | 0 |

**DOES NOT SUPPORT** goes to Yannic; T3 stops. **SUPPORTS** means only that the measured statistics separate noise from
these defects by R. The new self-test, its bounds by section 5's formula, its reviews and its re-probe are later steps
with their own pre-registration.

The launcher exits 6 when its cleanup could not be verified, whatever the verdict.

## 8. Budget, mechanics, data handling

- **Time:** the launcher's hard end is launch + 16 min, with stages until hard end - 120 s. CLAIMED total about 11
  GPU-min including boot, sync and stop; worst case 20.
- **Weights:** the ungated mirror (unsloth @ fc6908f5) with no token. Every request is checked against the pinned
  official oids by `serving/m0_20261104_realprobe/box/hfrange.py`.
- **Transfer:** plan 19.03 GB (104 slices); cap 25e9 B, enforced by the fetcher.
- **Scratch:** weights live only in `/var/tmp/gate_weights_*` and are deleted first in cleanup, with verification
  (`rp_verify_cleanup`).
- **Execution:** the launcher runs detached from SSH (`box/detached.sh`, with an exit-code file); evidence is written per
  item as it completes.

## 9. What this cannot show (accepted)

- The other 56 layers, and inputs other than the self-test's.
- Real activations.
- Agreement with stock at the token level (that is the separate check).
- Defects below one ULP that are unbiased and touch few elements; no oracle comparison of BF16 outputs can see those.
