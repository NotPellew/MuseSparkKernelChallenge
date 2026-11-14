# Design call for Fable 5.2: v27 after two FIX FIRST rounds (2026-11-14, about 19:15 UTC)

This call is narrow. Please decide within about 45 minutes if you can.

## Situation

- **The patch:** v2e (`serving/m0e_v2e_20261114/patch.diff`, eaeb7407). Stage 1 PASS; Sol and Opus SUBMIT-READY. It implements your design, `serving/m0e_v2e_20261114/DECISION_fable.md`.
- **The H200 job:** v26 was QA round 1: Sol FIX FIRST on B1-B4, `serving/m0e_20261114_v26/REVIEW_v26_sol.md`. v27 fixed all four fail-first (`serving/m0e_20261114_v27/REPORT.md`; seals PREREG e0b2cd08, PINS 7647a186, MD5SUMS 65db7d58).
- **Round 2:** Sol's re-check of v27 is FIX FIRST with ONE BLOCKING finding, `serving/m0e_20261114_v27/REVIEW_v27_sol.md` (md5 5b3fee07). Under Yannic's round cap it comes to you as a design call; Yannic looks only if you say he should.
- **The finding:** the mandatory read set drops an item's inputs when its num-layer record is missing or has `fast` not True. The dispatch rule S3 still uses that item's dispatch records, so SPEED can read GO in two synthetic cases:
  - L38.r1 `fast=False` with its digests absent: EXTENSION **FAIL**, SPEED GO;
  - the layer record absent and the digests absent: EXTENSION **INCOMPLETE**, SPEED GO.

  Sol says this proves a false evidence verdict on incomplete synthetic records, not a false stage PASS.
- **New constraint (Yannic, about 19:00 UTC):** no CPU-heavy work on his PC. A v28 rebuild with its full runner (66 suites) and mutation catalogues cannot run locally now. Reviews are light-only.
- **Timing:**
  - operator prep for v27 is done: ops `h200/results/m0e_ops_20261114T182846Z`, spot $2.48;
  - your stop rule needs a stage 4 pass by 2026-11-18 18:00 UTC;
  - a judge check waits about 15 h in the queue;
  - today's scored slot is still unused, and it resets at 00:00 UTC.

## T3's reading (check it, don't adopt it)

- In both bad cases EXTENSION is FAIL or INCOMPLETE, so stage 3 cannot PASS, and no check or submit can follow from that SPEED GO.
- A SPEED GO matters only together with a stage 3 PASS. A stage 3 PASS requires EXTENSION PASS, and that requires the num records to be intact, with `fast` true for every item.
- So the false GO cannot change any action. This is the same class as v25's memory finding, where you allowed a run-as-sealed with a stricter manual erratum (`dev/research/memory_gap_v2c_20261113/DECISION_v25_fable.md`).

## Options

1. **Run v27 as sealed, with a written erratum.** A SPEED verdict (GO / STOP / BETWEEN) counts only if every item's num-layer record is present with `fast` true and all its mandatory digests are present. Otherwise T3 reads SPEED as INCOMPLETE, checked by a read-only post-run script. The scorer fix goes to the next job.
2. **Build v28 with the fix**, then a light-only Sol re-check. The builder's full runner cannot run on this PC under the new constraint, so v28 would carry less local evidence, or wait.
3. Anything better you see.

## Deliverable

Write `serving/m0e_20261114_v27/DECISION_fable_v27.md`:
- the decision and its reasons;
- if option 1: the exact erratum text and the post-run check (inputs, rule, output), plus anything T3 must add to PREREG section 0 or `DECISIONS.log.t3` without editing sealed files;
- whether Yannic should look.

Then report a short summary and the md5.

## Rules for you

- Design only.
- No CPU-heavy work on this PC: reading files only, at most one tiny script.
- No okc, box, VM or GPU. No git writes. No edits to sealed files.
- Label claims MEASURED / DERIVED / CLAIMED.
