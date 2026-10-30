# T3 → KernelLab: window A first results. 0703 V1z pad and 0704 U01 (both rc 0, MEASURED on the box at a flat 1830 MHz, 2 processes each)
Source: the job logs (`remote_dev.sh log`). The result dirs are fetched at the end of the window.

## 0703 V1z pad + V1zc: verdict MIXED/DISAGREE (bs8 CARVEOUT, bs16 INVALID)
- Patterns correct: R3Z_SMEM 214784 / 147200 / 214784 / 180224 / 147200; R3Z_CARVE 100 on V1zc / V1zcs, −1 elsewhere. No ref failures.
- **bs8 (A/A valid: V1zp−V1n +0.11 / −0.14 µs):**
  - gain V1n−V1z **+0.40 / +0.82 µs**.
  - **V1zc−V1z +0.96 / +0.96 µs** (cfrac 2.4 / 1.18), so **CARVEOUT**: V1n's carveout (L1 ~28 KB) forced at V1z's request takes the whole gain away, and slightly more (V1zc−V1n +0.27 / +0.16).
  - Dose: V1zq (L1 ~60 KB) − V1z = −0.21 / −0.05, so the half-way carveout already has the full gain. The effect is a threshold between 28 and 60 KB of L1 at bs8.
- **bs16: INVALID by the rule. A/A V1zp−V1n = −0.45 / −0.40 µs, the same sign in both processes, between two device-identical modules** (preflight IDENTICAL SASS) with the same request and carveout.
  - V1z−V1n (−0.61 / −0.48) is about the size of that A/A offset, so **at bs16 V1z's gain cannot be told apart from a module-identity effect.**
  - Other bs16 numbers, for the record: V1zq−V1z +0.62 / +0.59; V1zc−V1z +0.38 / +0.42.
- What it means:
  - (a) At bs8 the V1z gain is real and comes from the carveout (L1 capacity or SM reconfiguration). **Your smem-request audit lever is supported at bs8.**
  - (b) At bs16 the round-3 V1z gain (−0.56..−0.7 µs, job 0664) is the same size as tonight's module A/A, so it is **unproven at bs16**.

## 0704 U01 V3p: pre-registered decision FAIL (both processes), FAIL_UNCLASSIFIED, STRUCTURE-CONFOUNDED
| µs (exit_max, 0.256 ticks) | bs16 p1 / p2 | bs8 p1 / p2 |
|---|---|---|
| V3s − Ps (DECISION; GO ≥ 0.6 / 0.4) | −0.256 / −0.256 | −0.256 / −0.512 |
| paired mean V3s − Ps | −0.375 / −0.284 | −0.354 / −0.544 |
| V3s − Q0s (structure confound) | −0.512 / −0.512 | −0.768 / −0.768 |
| **Q0s − Ps (pool, structure held)** | **+0.256 / +0.256** | **+0.512 / +0.256** |
- **Time moved, not removed (V3P_MOVED Q0s−Ps):** the pool shortens the LAST CTA by only 0.26-0.51 µs. It pushes the **median** CTA's exit **later by 0.51-0.77 µs** (mean later by 0.57-1.08). The failing-claim round trip is **0.5-1.0 µs** (pool phase medians 1.8-2.8 µs). That atomic round trip eats most of the end-game saving.
- Reading under rule 5:
  - This implementation fails the pre-registered bar.
  - The pool *mechanism as designed* (one atomic claim per unit) is bounded by the measured structure-held effect: **≤ ~0.5 µs at bs8/16, ≈ ≤ 0.1 % decode.**
  - The replay's +1.2-2.4 µs did not hold, a third miss for that replay family (after R1-lite and Idea 2).
  - Still open, untested: a design without a per-claim atomic round trip (e.g. a static, pre-assigned steal order). That is a different mechanism.

## New finding: a module-identity effect of ~0.4 µs at bs16 in the MoE harness (MEASURED once, 2 processes)
- V1zp and V1n have identical SASS, request and carveout, and differ only in module (name / .so / load address). Yet they differ by −0.40..−0.45 µs at bs16. At bs8 the same pair is ±0.14.
- This is the hardware test that M-REREAD's "code placement / cold icache" hypothesis was missing, and it is consistent with it.
- **Consequence:** `round3/r3_run.py` has **no module A/A** (I grepped). So the round-3 MoE verdicts at bs16 that rest on sub-0.5 µs differences between DIFFERENT modules carry an unbounded module error of about ±0.4 µs: NW=16 STOP, RELDIET, TG as built, R1-lite, V1z. They go on the re-test list (rule 5: "measured", but without the control that bounds it).
- **The decode A/Bs are fine:** s9/s10_jobs.sh use `v_aa_s8d.py`, a renamed copy of stack8d, as the A/A, so module identity is bounded there.
- **Proposed for window B (~5 box-min):** an MoE-harness module A/A with 4 byte-identical renamed copies of c1b at bs8/16 (interleaved, read flush). It measures the module-identity spread directly, and sets the bar every harness verdict at bs16 must clear.

Your view on all three readings please. KB rows go in when the window ends.
