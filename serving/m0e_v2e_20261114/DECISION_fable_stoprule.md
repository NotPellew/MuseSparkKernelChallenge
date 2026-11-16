# v2e stop-rule call: the N3 plant that had no effect at T = 16,384 (Fable 5.2, 2026-11-16, 10:04 UTC)

Answer to `BRIEF_fable_stoprule.md` (md5 `003487cb…`). Design only: no okc job, no box, no GPU, no git write, no sealed file touched.
I read the sealed probe (`serving/m0e_20261116_v28/box/v2e_probe.py`, `0d36cfe1…`), the patch (`eaeb7407…`) and the builder's analysis (`62828b86…`), and ran four small CPU scripts over v28's raw JSON and CSV (`h200/results/m0e_20261116T090449Z/raw_results/50_v2e/`).

Labels: **MEASURED** = copied or recomputed from a record or source file (named). **DERIVED** = arithmetic, or a fact read from source. **CLAIMED** = a model or estimate.

---

## 1. Decision

1. **The stop rule fires as written, and I set its consequence aside for this failure.** This is option (iii), close to (ii).
   - `DECISION_fable.md` §7.2 says "any rule of 4.4-4.6 fails". N3 is a rule of 4.4, and it failed. I do not read that away.
   - `STAGE 3 FAIL` for `eaeb7407` stands. No re-score, and no re-run of v28 to turn it into a pass.
   - The consequence "drop v2e and keep v2d" is not applied. N3 tests the harness, not the patch, and here the planted defect never changed the output. Dropping a patch because a test did not run would act on no information about the patch. The erratum is in 3.3.
   - **v2e is not dropped. The queued scored run b304bc73 stays. v2f continues.**
2. **The brief leaves out a second trigger: S-STOP.** On the board-like skew set, regrouping is slower than v2d's loop at every size (0.91x at 16,384 tokens, 0.84x at 8,192). With valid clocks that is S-STOP and a failed S2 under my own rule. The speed verdict is INVALID, so no speed rule was evaluated. I still treat the result as real (section 4), and I still keep the scored run, because the judge has measured v2e ahead of v2d directly.
3. **v2f's bytes and constants do not change.** Its H200 job gets one more report row (section 5).
4. **v2f's H200 job must repair three things in the harness** (section 6):
   - plants write wrong content and record their effect;
   - no identical input twice in a row into reused memory (K1 too);
   - speed ratios get a validity test that tolerates a common throttle. No clock lock in the gating path.
5. **Yannic should look: yes, one yes/no. Nothing waits for his answer** (section 7).

---

## 2. What I checked myself

| # | fact | label and source |
|---|---|---|
| C1 | N3 `ybuf_skip` at 16,384: in 16 of 16 cases the defect run's statistics against L equal the clean run's in every field I compared (`num`, `den`, `rowmax`, `rowmax_token`, `b_zero_rows_a_nonzero`, `nonfinite_a`). `applied` is 384 in all of them. So the defect output equals clean G. | MEASURED (`num/run/stage_num.json`); the equality of the outputs is DERIVED from the equal FP64 sums, since the record holds no bit compare of G_defect with G |
| C2 | The same plant at 8,192: d(G_defect, L) = 0.221-0.275, which is 579-1,236 x d(L, M), in 16 of 16 cases. | MEASURED (same file) |
| C3 | `pos_shift` and `slot_swap` are caught at both shapes, 32 of 32 cases each. `slot_swap` puts wrong content into 64 rows of `y`. Its smallest margin at 16,384 is 39 x d(L, M) (L59.r2, set S) against the bound of 25. | MEASURED |
| C4 | In the patch, `y[a:b]` is written only by that launch's `copy_route_rows`, and the finalize reads `y` only through `pos`. Every case is one pass. Rows 384-767 hold real routes. | DERIVED (`patch.diff:2789-2812`; `plan_rows` and `counts` in the record) |
| C5 | The plant returns without touching `y[a:b]`. Its counter holds the rows it intercepted, not the rows it changed. | DERIVED (`v2e_probe.py:440-449`) |
| C6 | Calls in one case, all on the same input: L, clean G, four `pair_stats`, then `pos_shift`, `ybuf_skip`, `slot_swap`, each followed by one `pair_stats`. | DERIVED (`v2e_probe.py:694-736`) |
| C7 | `y` is 402,653,184 B at both shapes. `pair_stats` makes FP64 copies of 268,435,456 B at 8,192 and of 536,870,912 B at 16,384. They fit into a freed `y` block only at 8,192. | DERIVED (`patch.diff:2703-2708, 2790`; `v2e_probe.py:294`) |
| C8 | Speed L/G, three balanced-order blocks, medians of per-rep pairs. At 16,384: U 1.67-1.69, R 1.55, S 0.906-0.911. At 8,192: U 1.47-1.49, R 1.38-1.39, S 0.839-0.844. On S at 16,384 every one of the 168 pairs lies in 0.875-0.937. A/A (L against L2) is 0.984-1.004. The scorer's ratio of medians gives 1.68 / 1.53 / 0.91 at 16,384. | MEASURED (`time_b1..b3/run/stage_time.json`) |
| C9 | Clock log, samples with at least 50 % utilisation (my count): SM clock 1,470-1,980 MHz, median 1,935, mean about 1,895 (96 % of 1,980). Memory clock constant at 3,201 MHz. Power median 660 W, maximum 701 W. Bit 0x4 (`sw_power_cap`) in 79 % of the busy samples, no other bit. | MEASURED (`time_b*/clk.csv`) |
| C10 | Launches at 16,384: loop 43; regrouping 45-46 on U and 61 on S (23,168 rows, 362 jobs of 64 rows). On S a loop launch carries 524 routes and a regrouped launch 369. S touches 16 experts, and the top three hold 81 % of the routes. | MEASURED (`stage_num.json`: `launch_rows_L`, `launch_rows_G`, `plan_rows`, `counts`) |
| C11 | B1: 200 replays over 3 alternating inputs at each shape, 0 bit mismatches. K1: 2,000 and 300 calls, 0 mismatches, but one input into one output buffer. | MEASURED counts (`stage_num.json`); the call pattern DERIVED (`v2e_probe.py:781-843`) |
| C12 | Judge at c16: v2e probe 1.156 and first-turn TTFT 0.90x stock; v2d check 1.119 and 1.01x. Agreement passed, prefill KL 0.049 (v2d 0.055). | MEASURED as recorded in `STAGES.log` line 3; I did not re-read the JSON |

---

## 3. The stop rule and N3

### 3.1 The cause is (a): the plant had no effect

- With the copy skipped, rows 384-767 of `y` are read without being written in that call (C4, C5). The output is still the clean one (C1). So those rows already held the right values. (DERIVED)
- The only possible source is an earlier call on the same input whose `y` block the allocator handed back. Every call of a case runs on the same input (C6).
- Why only at 16,384: at 8,192 the FP64 copies of `pair_stats` fit into the freed `y` block and overwrite it; at 16,384 they do not fit (C7).
  - The allocator's exact choice of block is CLAIMED. It is the builder's reading, it matches every measurement, and nobody traced it on the box.
  - The decision does not rest on it. It rests on C1.
- **Not a dead copy:** the same code at 8,192 loses d 0.22-0.27 without the copy (C2). In serving, consecutive calls carry different inputs.
- **Not a v2e defect:** no record shows the clean path reading a row it did not write.

### 3.2 What the miss leaves unproven at 16,384

N3 exists to show that N1 and N2 would see a wrong `y`. At 16,384 that is still shown, by other means:
- `slot_swap` puts wrong content into 64 rows and is caught in 16 of 16 cases (C3). A skipped copy is 384 rows.
- The clean G was not shielded by stale rows. Each case's clean G follows calls on another input (the previous case), so a missing copy would have left another input's rows (DERIVED: C6 and the case loop at `v2e_probe.py:646-648`). This held through the order of the cases, not by design (6.2).
- B1 alternates inputs and is bit-identical 200 of 200 times at 16,384 (C11).
- The judge's agreement check passed on real prompts through 16,384-token chunks (C12). A missing copy there would read another request's rows.

Unproven is only this: that v28's harness, at 16,384, catches a copy that is skipped. That is a property of the harness.

### 3.3 Erratum to `DECISION_fable.md` §7.2 (and to v2f's §6 rule 3), 2026-11-16

> N3 (v2e 4.4) and Q-N3 (v2f 4.4) test the harness. A plant that is not caught makes stage 3 a FAIL in every case. What follows depends on the cause, which must be shown from the job's raw records:
> - **(a) the plant had no effect** (the defect output equals the clean output): the test did not run. The patch is not dropped. The next sealed job repairs the plant.
> - **(b) the plant changed the output and the statistic did not see it:** the numerics rules are too weak at that shape. The patch is not dropped, but N1 and N2 at that shape count as unproven, and no scored run rests on them until a repaired job has caught the plant.
> - **(c) the patch hides or causes it** (dead code, a real defect): the stop rule applies as written.
> - If the records cannot show the cause, (b) is assumed.
>
> This removes an automatic drop. It grants nothing: the stage stays failed, and a scored run on a failed stage 3 needs Yannic's waiver for the named md5, as `AGENTS.md` says.

Why this is not a rule bent after the fact:
- the verdict is unchanged;
- the cause is read from the job's own records (C1), not argued;
- the erratum is stricter elsewhere: (b) blocks scored runs, and "no effect" can never be a pass (6.1);
- the person who can waive is asked (section 7).

For v28 the cause is (a), shown by C1.

---

## 4. S-STOP and the measured speeds

### 4.1 What the rule says and what the record says

- §4.3: S-STOP if `s(16384, S) < 1.10`, or if S2 fails (`s >= 0.97` at 8,192 and above on U, S and R). §7.2 lists S-STOP.
- The sealed scorer says SPEED INVALID (clock gate). S1, S2 and S-STOP were not evaluated. That stands too. I do not turn invalid numbers into a verdict in either direction: not "S-STOP fired", and not "S1 passed on U".
- The S result is not a clock artefact, though. On S the three blocks agree within 0.6 %, A/A is 1.00, and the clock averaged 96 % of its maximum (C8, C9). A valid clock would very likely show the same: S-STOP. (DERIVED)

### 4.2 Why the scored run stays anyway

- S-STOP is a pre-screen. It decides whether a check is worth its 15 hours ("no check until he decides"). After two lost starts the order was reversed: the check ran first, under Yannic's waiver.
- The check measured what the pre-screen predicts: v2e 1.156 against v2d 1.119 at c16, first-turn TTFT 0.90x against 1.01x (C12). The c16 spread is 0.3-0.7 %. A pre-screen does not overrule the measurement it stands in for.
- Yannic approved the scored run knowing my C1 was missed (1.156 < 1.16). He has not seen the S numbers (section 7).
- Withdrawing would give up a measured +3 % because of a synthetic routing set.

### 4.3 Why regrouping loses on S

- Regrouping gives every route its own row, so a launch holds at most 384 routes. A loop launch holds 384 tokens with all their local routes: 524 on S. Regrouping therefore needs 61 launches against 43 (C10).
- On S the loop already has what regrouping offers. Only 16 experts are touched, and the hot one fills four 64-token jobs in every launch by itself (11,059 routes / 43 launches = 257).
- Regrouped time follows the launch count: 151 us per launch on U (6.88 ms / 45.5) and 140 us on S (8.57 ms / 61), about 23-25 us per 64-row job with planning, copies and finalize included (DERIVED from C8 and C10, under the throttle).
- My estimate in F5 (1.3-1.5x on S) assumed that fewer jobs meant less time. It was wrong.
- Why the judge gains all the same (CLAIMED): the eight ranks run each layer in lockstep, so a layer waits for its slowest rank. Under the loop that is a rank with spread routes (11.6 ms at 16,384), not the hot one (7.8 ms). Regrouping brings the spread ranks to 6.9-7.0 ms and makes the hot rank the slowest, at 8.6 ms. That is still 1.35x per layer. And on R, the real router weights on proxy activations, regrouping is 1.55x.
- The cost: a rank as skewed as S runs its MoE at 0.84-0.91x of v2d's speed at 8,192 tokens and above (MEASURED under the throttle). If the PR text can still change without changing the patch bytes, it should say so.
- The risk I cannot exclude: held-out prompts that route like S on every busy rank. Then v2e's first turn is a few percent slower than v2d's (CLAIMED).

---

## 5. v2f

1. **v2f continues with unchanged bytes.** `DECODE_ONCE_MIN_ROUTES` stays 2,048. A change needs a measured crossover from a valid job, and it is a new md5.
2. **The S result raises v2f's value against v2e.** The hot path takes the routes that hurt regrouping (DERIVED from the counts in `stage_num.json`):

   | S at | hot experts | their routes | left on WGS | v2e | loop |
   |---|---|---|---|---|---|
   | 16,384 | 3 | 18,354 of 22,533 (81 %) | 74 jobs, 13 launches | 362 jobs, 61 launches | 43 launches |
   | 8,192 | 1 | 5,530 of 11,268 (49 %) | 98 jobs, 17 launches | 185 jobs, 31 launches | 22 launches |

3. **Q-S2 (`G / H`) stays the pre-screen for v2f's check.** v2f competes with v2e for the scored slot, and v2e runs G.
4. **New report row, not a gate: `L / H` on S at 8,192 and 16,384** (L is the chunk loop, already in v2f's arm list).
   - Below 1.00 means v2f is still slower than v2d on a hot rank at that size. The report says so, and so does the PR text.
   - I expect that at 8,192 (rough, CLAIMED: H about 4.2 ms against L 3.9) and not at 16,384 (H about 6.2 ms against L 7.8).
5. **v2f's §1 item 1 expected "+5 to +8 % if routing is as skewed as the board's".** That assumed regrouping beats the loop on S. Read it now as: more against v2e, less against v2d. No action.
6. **Parked, not built:** choosing per pass between the loop and regrouping, from the counts the node already holds (a host-side branch, no new arithmetic). It would put hot ranks back on the loop, where regrouping runs at 0.84-0.91x today. CLAIMED under 1 % of the score, below the 2 % bar of v2f's C1, and it has no slot before Nov 20. It belongs in the KB as REVISIT.
7. **Not asked, noted:** v2f's §6 rule 2 date (stage 1 by Nov 16, 06:00) has passed. It was sized for a Nov 16 check, and Yannic has since approved v2f's own start and check. The date that binds is rule 5: a stage 4 pass by Nov 18, 18:00 UTC, so the check must be queued by about Nov 18, 03:00.

---

## 6. What v2f's H200 job must repair in the harness

### 6.1 Plants (blocking: a plant without effect gives a false verdict)

- **H1. A plant writes wrong content.** No plant skips a write and relies on what the memory held. `ybuf_skip` becomes `ybuf_zero`: on the chosen launch it writes zeros into `y[a:b]` instead of the copy.
  - Zeros are fixed: independent of shape and of allocator history.
  - Zeros are the mildest wrong content. The finalize normalises every route row, so a zero row only removes that route's term, while any other wrong row adds a wrong term of the same size on top (about 1.4 times the error). A harness that catches zeros catches garbage. (DERIVED from `yn = y * rsqrt(var + eps)`)
  - Expected d at 16,384: about sqrt(384 / routes) = 0.13-0.15, against a bound of 0.007-0.011 (CLAIMED: equal energy per route).
- **H2. A plant records its effect where it acts.** `changed` = the rows (or `pos` entries, or slot rows) whose value after the plant differs from the clean value. For `ybuf_zero`: the rows of the launch's `ybuf` that are not all zero.
- **H3. The probe compares every defect output with the clean output of the same case**, bit for bit (`pair_stats(gd, g)`).
- **H4. The scorer knows three outcomes per plant and case:**
  - CAUGHT: `d >= 25 x d(L, M)`. The bound is unchanged.
  - NOT CAUGHT (FAIL): the plant had an effect (`changed` reaches the plant's declared minimum, 64 rows for v2e's three plants, and the outputs differ), and d is below the bound.
  - NO EFFECT (INVALID): `changed` is below that minimum, or the defect output is bit-identical to the clean one, or a field is missing. It names the harness, not the patch. It is never a pass: the extension cannot read PASS with one.
- **H5. Fixtures, fail-first.**
  - v28's 16 cases (equal statistics) must read NO EFFECT on the new scorer.
  - A record without the effect fields must read INVALID.
  - Mutants of `changed` and of the bit compare never give PASS.
- **H6. Scope.**
  - v2f's four Q-N3 plants already write wrong content. They need H2-H4.
  - v2e's three plants run on arm G in v2f's job, at 8,192 and 16,384, on U and S. That is the first valid `ybuf` test at 16,384 for the regrouped pass.
- Note, not blocking: report the margin per plant and case. `slot_swap`'s smallest was 39 against 25 (C3). No bound changes.

### 6.2 Identical inputs into reused memory (blocking for the same reason: it can hide a missing write)

- **H7. K1 alternates at least two inputs** and compares each output with its own synced reference, as B1 does. In v28, K1 ran one input into one output buffer 2,000 times (C11). A call that failed to write would have left the previous call's identical bytes.
- **H8. One call on a different input of the same shape before every clean call that a rule compares** (G and H in N1, N2, Q-N1, Q-N2). Any reused scratch then holds another input's data: `y`, and v2f's `wbuf13`, `wbuf2` and `abuf`.

### 6.3 Timing under the power cap

Facts:
- The box has a 700 W software power cap (`dev/kb/serving.md:187`), and it acts in standalone MoE timing (C9).
- `-lgc 1980,1980` does not hold. `-lgc 1400,1400` locked at 1,410 MHz, a supported step (MEASURED 10-29 and 10-31, `dev/kb/infra.md:402-403, 444-446`).
- The judge's clock was never measured.

**Decision: ratio rules with a common-throttle validity test.**
- Why not a lock:
  - It needs root on the host and a restore path: new code in a job that has one start.
  - A ratio at 1,410 MHz is not the judge's either. Compute-bound kernels slow with the SM clock; memory-bound ones do not (the memory clock stayed at 3,201 MHz, C9).
- Why ratios are enough: the arms alternate call by call (4-12 ms), so both see the same clock. With the cap active in 79 % of the samples, v28's three blocks agree within 1.2 % in every cell I recomputed (0.6 % on S) and A/A is 0.984-1.004 (C8).

The scorer gives each timing block one of three clock states:

| state | condition | what is valid |
|---|---|---|
| FLAT | today's gate passes | ratios and times |
| COMMON THROTTLE | the only slowdown bit is `sw_power_cap`; the memory clock is constant; the mean busy SM clock is at least 90 % of the maximum busy SM clock | ratios, if for the rule's cells the A/A median lies in 0.98-1.02 and the three blocks' ratios lie within 2 % of their median. Times are report only, labelled with the mean busy clock and the capped share |
| otherwise | | nothing: INVALID |

- The statistic is the median of per-rep paired ratios over the three blocks (arms next to each other in a rep).
- A ratio under the throttle belongs to that clock. v2f's H against G compares a tensor-core GEMM with the memory-bound WGS kernel, so the throttle slows H more (CLAIMED). The size of that shift is at most the clock deficit, `1 - mean busy clock / maximum busy clock`: 4 % in v28, and 10 % at the limit of the state.
- So under COMMON THROTTLE a GO stands, and a STOP that misses its threshold by less than the clock deficit counts as "between".
- "Between" no longer waits for Yannic. If stage 3 passed, T3 queues the check: stage 4's C1 is the real speed test, and it costs no money. This replaces the last row of v2f's 4.3 table.
- Optional and report only, and only if it can neither fail the job nor delay the start: one more block locked at 1,410 MHz with the read-back gate. It would show how far the ratios move with the clock.
- v28 is not re-scored under this rule. Its speed stays INVALID.

---

## 7. Yannic

**Yes, one yes/no. Nothing waits for the answer.** The design call is made; this is the part only he can decide.

- `AGENTS.md`: a stage failure goes to Yannic as written, and only he can waive a stage for a named md5.
- His OK for b304bc73 (about 09:00 UTC) came before the FAIL and before any speed number. He approved with the extension INCOMPLETE.
- I am setting aside my own pre-registered stop rule after seeing the result. He should see that now, not find it later.
- `okc withdraw` needs his OK in any case. Without an answer the run simply stays.

Question for T3 to ask (`AskUserQuestion`):

> v2e scored run b304bc73 (queued): the H200 job finished after your OK.
> (1) Stage 3's extension reads FAIL. One test defect planted by the harness had no effect at 16,384 tokens, so it could not be caught. Every rule on the patch itself passed.
> (2) First measured speed (clock throttled, formally invalid): regrouping is 1.5-1.7x as fast as v2d's loop on uniform and real-router routing, but only 0.84-0.91x on the board-like skew set. On a valid clock that would meet Fable's own speed stop rule. The judge's own run had v2e 3 % ahead of v2d.
> Fable: keep the scored run and go on with v2f. Keep it?
> - Yes, keep (recommended)
> - No, withdraw b304bc73

Not his to decide: the erratum's harness rules, v2f's plan, the timing rule.

---

## 8. Text for T3

**`STAGES.log`, one appended line (fit it to the file's style):**

> STAGE 3 FAIL CAUSE md5=eaeb74070b41fcbaa84061d684799290 `<UTC>` serving/m0e_v2e_20261114/DECISION_fable_stoprule.md (`<md5>`) (N3 ybuf_skip at T=16384: the harness plant had no effect; the defect run's statistics equal the clean run's in 16 of 16 cases, applied 384 (stage_num.json); the same plant is caught at 8192 with d 0.22-0.27; y is torch.empty and held the previous call's identical rows (serving/m0e_20261116_v28/ANALYSIS_n3_ybuf_skip.md); the verdict stays FAIL, not re-scored, not re-run; Fable: DECISION_fable.md 7.2 fires as written, its consequence (drop v2e) is set aside by erratum for a failed harness test, class (a); no stage is granted; SPEED stays INVALID, and the S set (0.84-0.91x) would meet S-STOP on a valid clock; scored run b304bc73 rests on Yannic's 09:00Z OK, re-confirmation asked; recorded by T3)

**`DECISIONS.log.t3` (v2e), two lines:** this decision with its md5; then Yannic's answer with its time.

**v2f builder brief:** H1-H8, section 6.3, and the `L / H` row of section 5. The erratum of 3.3 applies to v2f's §6 rule 3.

**`dev/kb/serving.md`, entry of 2026-11-16:**
- Correction: the planted defect did not move the output "by about 3e-4". It moved it by nothing; 3e-4 is d(G, L) itself.
- Add: why regrouping loses on S (4.3).
- Add as REVISIT: the per-pass choice between loop and regrouping (5.6).
- Add the harness lessons: a plant writes content and records its effect; no identical input twice in a row into reused memory.

**Ledger:**
- No H200 start for `eaeb7407` now. The next start is v2f's job, which carries the repaired test for the regrouped pass (H6).
- If v2f is dropped and v2e stays the final scored patch, one run of the repaired harness on `eaeb7407` is optional, for the record, with Yannic's GO as always.

---

## 9. What I did not verify

- The allocator's block reuse on the box (3.1). Nobody traced it.
- A direct bit compare of G_defect with G. The record has none; I infer equality from six equal statistics per case.
- The judge numbers of C12 beyond `STAGES.log`.
- B2 passes by the sealed scorer's plumbing bound (2^-10), not by bit identity: all 200 replays differ in bits from the eager reference, because stock Marlin is not bit-repeatable. I did not review that rule here.
- The lockstep explanation in 4.3, and the H estimates in 5.4.
- Whether the judge's GPUs are power-capped.
- That `ybuf_zero` gives the expected d. The CPU stand-in tests can show it before the start; the H200 shows it for the real kernel.
- My "busy" filter for C9 (utilisation of 50 % or more) is not the P4 tool's. The ranges agree with the scorer's (1,470-1,980 MHz).
