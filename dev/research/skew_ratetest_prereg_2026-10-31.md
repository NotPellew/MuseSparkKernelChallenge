# PRE-REGISTRATION: stack10 vs old router-row skew, fresh K=30 run (KernelLab, 2026-10-31)
Written BEFORE any K=30 data exists. Scorer: `dev/research/kl_skew_ratetest.py` (md5 a44c94a2 at writing; record the md5 of this file and the scorer in the run's job line). No change to rule, n, alpha or sides after data exists; a change = new pre-registration + new run.

## Data
- Fresh run with the existing skew-cases harness, same inputs per case as `h200/results/s10_skew/cases`.
- Sides (7): NEW = s10on, s10off, s10def; OLD = s9on, s9off, s8d, s8doff.
- Cases (6): S8, S9, U9, S16, U16, S16F.
- K = 30 **eager** calls per side x case (NEW n=90, OLD n=120 per case). Graph calls: record, report descriptively only (old sides have none).
- Call order interleaved: round-robin over sides, side order shuffled per round with a fixed seed written in the job line. No side runs as one block.
- Validity: all 42 side x case files present, no error/trap, exactly 30 eager calls each. Any miss = INVALID, rerun whole thing, no partial salvage, no re-scoring.

## Rule (per case; family = 6 cases, alpha = 0.01 per test, **no multiple-test correction**, on purpose: this is a safety gate, so being uncorrected only makes FAIL easier)
- Router row = bytes of `rids` + `rwts` per call.
- T1: no new frequent row. Every row with >= 10 % of NEW calls must also occur in OLD. (Not "modal NEW == modal OLD": S8 is ~50/50 bimodal, a modal test flips by chance.)
- T2: rate of calls whose row != OLD modal row, NEW vs OLD, Fisher exact two-sided. FAIL if p < 0.01.
- T3: harness reference check passes on every call, alternate rows included (from the run's compare log, existing rel-L2 bound per case).
- T4: modal-row calls only, rel-L2 of (hidden, stream) to the fp64 mean of all modal-row calls (NEW+OLD). Mann-Whitney two-sided. FAIL if p < 0.01 AND median NEW > median OLD.
- Verdict: PASS = all 4 tests ok in all 6 cases. FAIL = any one. INVALID as above.

## Power (simulated, 2000 runs, T2 only, n 90 vs 120)
False alarm: 0.4 % at 5 %/5 %, 0.9 % at 10 %/10 %, 0.6 % at 50 %/50 %.
Detect: 10 % -> 29 % (the S16F point estimate) 83 %; 5 % -> 20 % 79 %; 5 % -> 15 % 42 %; 50 % -> 70 % 61 %.
So this run catches a ~3x rise in a 5-10 % alternate rate; it will not prove "same" for small shifts.

## What the verdict means
- PASS: stack10 not distinguishable from stack9/8d at this power. Submit decision goes back to Yannic.
- FAIL: no submit; localize (which case, which side).
- The 10-30 re-score stays labelled **descriptive**, next to the original FAIL. "No submit" stands until this run or until Yannic decides.

## Descriptive re-score of the existing data (eager only, K=5; NOT gate evidence)
`kl_skew_ratetest.py h200/results/s10_skew/cases/pt --descriptive`: T2/T4 ok in all cases; S16F alt rows 4/15 vs 2/20 (p 0.37).
T1 would trip on **U9**: row 59f3c9e appears only in stack10 (s10on call 0, s10def call 3; 2/15 vs 0/20, Fisher p 0.18). Not significant at this n; the K=30 run decides it.
