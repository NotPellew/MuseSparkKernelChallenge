# PRE-REGISTRATION: M0e box smoke test (written 2026-11-05, `date -u` 21:40 UTC; NOT RUN)

**What this is.** One sealed box session for the M0e patch (`patch.diff`, new self-test, GPU code byte-identical to M0d).
- It is a **smoke test**, not a fallback-rate estimate. Zero failures in 20 held-out items bounds the per-item
  false-fallback rate only at **13.9 %** (one-sided 95 %, `1 - 0.05^(1/20)`, independent items assumed). At that rate
  only about 30 % of layers would have all 8 ranks fast.
- **Nothing here authorizes a start.** A third start needs Yannic's separate yes, a fresh price strictly under $3/GPU-h
  and the operator session in `box/operator/`.
- **Seals:** `PINS_m0e.md5` and `MD5SUMS_m0e`; the launcher checks `PINS_m0e.md5` first. No earlier seal is edited.

**Labels:** MEASURED = a named record or command. CLAIMED = estimate with its basis.

## 1. What runs

| stage | what | basis for its time |
|---|---|---|
| preflight | pins, base tree, H200, Docker, image, `/var/tmp` space; fresh `h200/results/m0e_<UTC>_<id>/`; the M0e patch applied to the pinned base tree; patched files against `manifest/tree_m0e.md5`; the container's assembled CUDA SHA256 must equal M0d's `2db4a3d2...` | gate run: about 5 s (MEASURED in its launcher log) |
| fetch (host, beside everything) | 24 items, 141 ranges, 21,743,400,960 B, cap 25e9, Part A items first | 77 s at 283.5 MB/s (gate, MEASURED) to 238 s at 91.5 MB/s (realprobe, MEASURED) |
| `01_warm` | build the SC6 (main, small) libraries, then a throwaway preparation on a synthetic layer in its own process (RUN_TEMPLATE 4) | 168.2 s for the same two builds (gate `01_m0dwarm`, MEASURED) + about 15 s (CLAIMED) |
| `10_part_a` | 4 derivation items: small-build clean iso1024 block statistics and the planted defects on the small build | CLAIMED 6 s per item from the gate's 3.07 s mean per item (MEASURED, 21 items incl. stock); about 25 s |
| scorer `part-a` (host) | derives the small-build bounds, writes `small_bounds.json` and its SHA256; **frozen before Part B starts** | seconds |
| `20_part_b` | 20 held-out items: production admission, then defects through both builds, the mixed-route mutants, once the real hook and forward | CLAIMED 5 s per item; about 100 s |
| cleanup, scorer `final` | scratch deleted, container removed, both verified; the verdict | gate: about 30 s (MEASURED) |

**Items** (`manifest/items.json`):
- **Part A, derivation:** L1.r0, L31.r3, L59.r2, L59.r6. These layers were already used; nothing from them is called held out.
- **Part B, held out:** all 8 ranks of layers 17 and 44, plus L6.r3, L24.r5, L38.r1, L52.r7. No bound, diagnosis or
  design choice has used these layers.

**EP emulation.** One GPU stands for one EP8 rank: during admission, `get_parallel()` reports EP size 8 and the item's
rank (`m0e_probe.ep_rank`). Everything else is the real code: the real `MuseSpark1xFp4Experts`, its `create_weights`,
the real post-expert norm, the published Marlin server config.

## 2. Statistics, bounds and defects (fixed before data)

**Block gates.** iso1024 (seed 8024): `selftest.block_stats`, equal to the sealed `gate_lib` definitions (CPU fixture C1).
Per expert block: two-sided |signed bias| over significant elements, and excess. Admit iff |bias| < b and excess < e.

**Main build: b = 0.130, e = 2.70e-3, fixed.**

**Small build: derived in Part A by this rule, and nothing else:**
- N = the worst clean value over 4 items x 32 blocks (|bias| and excess, separately).
- D = the weakest valid-dose required defect for that statistic:
  - bias: Q-expert, K-expert, K-expert-neg;
  - excess: K-scale16, O-group16.
- **Separable iff D / N >= 4 for both statistics.** Then bound = sqrt(N x D).
- The artifact is hashed. Part B refuses to start if its hash differs or if it says not separable.

**If Part A does not separate:**
- The verdict is **NOT SEPARABLE**. Part B does not run, and the fetcher stops.
- M0e is not proposed for release, and T3 goes to Yannic. No other small-build rule may be tried in this session.

**Mixed-route check: bound 2^-4, fixed.** Rationale (first principles):
- If every BF16 rounding point inside a route differs from the reference by at most one step, the per-row error over
  the route weight sum is at most about 2^-6.
- The weakest designed defect, a dropped second local route, gives at least 0.25.

**Planted defects (doses as the gate batch):**

| defect | where | assigned statistic | valid dose |
|---|---|---|---|
| Q-expert | output, block 5, 46.5 % of elements +1 step | bias | steps in [0.8, 1.25] x 0.465 |
| K-expert / K-expert-neg | through the kernel, block 5 route weight x (1 +/- 3.8e-3) | bias | rel > 0 |
| K-scale16 | through the kernel: rebuilt bank with expert 5's down scales on the gain-argmax channel x2 for 16 k-blocks | excess | same build and rel > 0 |
| O-group16 | output, block 5 row 7, the 16-wide group at the gain argmax x2 | excess | rel > 0 |
| mixed: dropped second local route / weight rotation among a token's local slots / expert e -> e + 16 | kernel inputs, T784 (main -> main -> small) | mixed statistic | (by construction) |

- In Part A all defects run on the small build. In Part B every defect runs on both builds.
- A defect is **detected** iff its assigned statistic is at or above the bound for its build. A mixed mutant is detected
  iff its statistic is at or above 2^-4.

**Hard path check (both builds, every item).**
- Both libraries carry the expected extension names: define tuple plus the M0d CUDA hash.
- The main build has no `-DOKC_WGSDAI=0`; the small build has it.
- Launch counts, recorded per library: the main iso1024 run is exactly [384, 384, 256]; the small run is exactly
  32 x [32].

## 3. Verdicts (precedence top to bottom; `box/m0e_score.py final`)

| verdict | exit | when |
|---|---|---|
| FETCH FAILED CLOSED | 4 | the fetcher refused or aborted |
| INCOMPLETE | 3 | any of: a planned item missing, duplicated or failed; an unplanned item; a stage crash, timeout or skip; no frozen artifact; no hook record; cleanup not verified |
| INVALID | 7 | any of: a path check failed; an invalid dose; a nonfinite required statistic; the artifact differs from its hash or recomputation; Part B ran with other bounds or after a non-separable Part A |
| NOT SEPARABLE | 5 | Part A: D / N < 4 for either statistic |
| FAIL | 1 | any of: a clean held-out item not admitted (a **false fallback**, from any check, either build, or an integrity stop); a required defect or mixed mutant not detected; the real hook or forward check failed |
| PASS (smoke) | 0 | none of the above |

- **Any false fallback goes to Yannic as written.** It never leads to a wider bound, a re-run, a re-cut or a demoted
  fixture.
- A new dominant disagreement in a clean item is kept as a witness, not judged benign after the fact.
- Fabricated-result fixtures: `tests/fixtures_scorer.py`, 25 / 25 (MEASURED).

## 4. What a PASS shows, and what it does not

**A PASS shows:**
- on 20 held-out items, the production admission admits every clean layer;
- every required defect and mutant fails its gate at a valid dose on both builds;
- the real hook frees the checkpoint layout and serves the same bits as the runner.

**A PASS does not show:**
- a low fallback rate (13.9 % bound);
- token agreement with stock;
- real activations or routing;
- TP8 / EP8 collectives or the 60-layer startup;
- coverage of the stated blind spots (`DESIGN_m0e_selftest.md` section 4).

**The agreement probe precondition is dropped.** The probe cannot run before 2026-11-10 17:00 UTC.
- **What that gives up:** this box spend happens without knowing whether M0d's numerics agree with stock well enough
  for the redesign to pay off at all.
- A PASS here can still be followed by a failing agreement check. Both must pass before any scored run.

## 5. Time and budget

**Expected, about 8.6 GPU-min (CLAIMED):**

| step | seconds | basis |
|---|---|---|
| start to SSH | 63 | MEASURED, gate start 2 |
| sync, verify, pins, preflight | 30 | gate: 12 s MEASURED; M0e adds about 0.4 MB of files |
| launcher | about 375 | the table in section 1; gate launcher 366 s MEASURED with a 262 s stock warm-up that M0e drops |
| fetch-back and stop | 46 | MEASURED, gate start 2 |

**Worst case:**
- normal path: **20.0 GPU-min** = 1.1 + 1.5 + the 16-minute launcher hard end + 1.4;
- if the operator's stop path fails: the independent VM-stop fuse fires at start + 22 min, about 22.5 GPU-min.

**Budget:**
- MEASURED: 11.72 of the 45 approved GPU-min are used.
- Worst case normal path: 11.72 + 20.0 = 31.72 (13.28 left). Fuse case: 34.2.
- **Both fit.**

## 6. Data and operator

**Data:**
- Real weights live only in `/var/tmp/m0e_weights_*` and are deleted by the launcher; deletion is verified.
- Records hold statistics, positions and change counts only. There is no weight or scale value and no digest of one
  (`gate_lib.scale_bytes_defect`).

**Operator: `box/operator/session.py`, derived from the gate start-2 session (`box/operator/SESSION_DIFF.md`).** Kept:
- detached launcher, incremental pulls;
- elevated remote rsync for root-owned `serving/`, three-minute fetch retries;
- VM-stop fuse at start + 22 min, price strictly under $3/GPU-h within 20 s of the start;
- HOLD_START restored, one start attempt.

The start window is read from `paths.json`. T3 sets it only after Yannic's GO, and an empty window refuses to start.

## 7. Pins

`PINS_m0e.md5` lists every input:
- this prereg, the patch, the probe, the scorer, the launcher and its starter;
- the manifests and the patched-tree list;
- the reused pinned files: `realprobe.py`, `rp_lib.sh`, `hfrange.py`, `gate_lib.py`, the realprobe manifests, the base
  tree list.

`MD5SUMS_m0e` covers this directory except `tests/out/`.
