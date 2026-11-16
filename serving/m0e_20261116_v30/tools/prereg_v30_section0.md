# PRE-REGISTRATION: M0e v30 box job, v29 plus the fix of Sol's v29 B1 (Q-S1 on the rule shapes only), on the v2f patch {{NEW8}} on SGLang 297e54fd (made by tools/repin_v30.py from this template; NOT RUN)

## 0. v30: what changes against v29 (this section governs; v29's pre-registration below governs everything else)

**Why v30.**
- Sol's light QA of v29 (PREREG 8b207d72, PINS 7f8fe58a, MD5SUMS 138c89d6; `serving/m0e_20261116_v29/REVIEW_v29_sol.md`) is
  FIX FIRST with one BLOCKING finding, B1, a false SPEED STOP.
- Q-S1's launch check pooled every timing shape, report-only ones included.
- **MEASURED** through v29's sealed scorer CLI: if one U cell's H launches a decode-once kernel at the report-only shape
  4,096 or 12,288, the result is EXTENSION PASS / SPEED STOP. Q-STOP holds only "Q-S1 launches", with no INVALID or
  INCOMPLETE finding. A report-only anomaly could therefore trigger v2f's STOP.
- v30 is v29 plus that fix. v29 stays sealed and unused.

### 0.F The fix (`box/v2e_score.py`, speed)

- **Q-S1 (the launch part and the ratio) reads the rule shapes only, 8,192 and 16,384, as v29's section 0.Q states.** A U
  cell at a rule shape whose H launches a decode-once kernel is Q-S1's STOP, as before.
- **At a report-only shape the path rule applies instead.** A U cell whose H does not take its one-pass path (it decodes,
  or its launches or hot list are wrong) makes SPEED **INVALID**, not STOP.
- Every other rule is v29's.
- **Fixtures, fail-first** (`tests/fixtures_v2e_score.py`, Sol's reproducer):
  - RS1 (4,096) and RS2 (12,288) read SPEED INVALID on v30 and SPEED STOP on v29; the runner's control
    `ff_v29_report_shape_stop` checks the latter.
  - RS3 keeps the rule-shape STOP at 8,192, alongside QS1c at 16,384.
- **Sol's note N1, a one-liner:** the report (`V2E.md`) lists the per-block A/A medians (G / G2). The gate still reads the
  pooled median, as v29 pre-registers; the per-block values are for reading the run.
- Notes N2 and N3 need no change.

**Unchanged from v29:**
- the patch (v2f **{{NEW}}**; STAGE 1 PASS recorded in `serving/m0e_v2f_20261115/STAGES.log`);
- the harness repairs H1-H8, the clock rule, every Q-rule and its bounds;
- the items, the stages and their caps (`EXT_JIT=480`, `EXT_JIT_FORCED=480`, `EXT_JIT_FAST=300`);
- the memory part, the stop plan and every operator file;
- **Cap: 60 GPU-min** and the worst case of **59.0 GPU-min**.

**The GO: none in this packet.** T3 reports that the start runs under Yannic's existing GO for v2f, after Sol's re-check of
this seal. A further BLOCKING finding in that re-check goes to Fable 5.2 (AGENTS.md "Review gates", T3's ruling).

**Local tests on this PC follow Yannic's CPU rule** (2026-11-14):
- everything pinned to CPUs 6,7,14,15 with `taskset`, `nice -n 19` and `ionice -c 3`;
- every container with `--cpuset-cpus=6,7,14,15 --cpu-shares=2`;
- one heavy job at a time.
