# Design call: box job v25 after its second FIX FIRST (memory report, Sol's B1)

Written 2026-11-13 06:05 UTC (`date -u`) by the design sub-agent (Fable 5.2) for T3, under the round cap (AGENTS.md
"Review gates", Yannic 2026-11-13). Decision only: nothing built, no GPU, no VM, no okc, git read-only. One CPU check of
my own, dev-job session `20261113T055832-m0e-v25-design-call-fable-8ba05bb622fd` (finished; artifacts `b1_check.py`
a7f8529b, `b1_check.json` 2bc05a10 under `~/.local/state/dev-job/jobs/<that id>/artifacts/`).

Labels: **MEASURED** = a file or my own run. **SOURCE-READ** = code I read. **CLAIMED** = my inference. Paths without a
directory are under `serving/m0e_20261113_v25/`.

## 1. Decision

**Option (a): run v25 as sealed, now. No v26, no builder, no third review round.** One addition: before the start, T3
records the erratum of section 4 in its log. It can only make the memory result stricter.

The memory part's status word is advisory. The stage verdicts are read as sealed. Whether the fix works is decided by the
judge's own memory figures from v2d's scored run.

## 2. Why

**What B1 can and cannot do.**

| fact | evidence |
|---|---|
| Sol's four controls reproduce on the sealed report (md5 82a74f8a): PASS, exit 0 | MEASURED `b1_check.json` |
| In all four, stranded, SGLang's number and the hook median of all three arms equal the clean record's | MEASURED same |
| The peaks and `nvml_used` are read only by the consistency checks, never by a value or a line | SOURCE-READ `box/mem_report.py:86-93, 102-104` against `:174-178, :206-220` |
| Sol's two checks (E1, E2 in section 4) flag 4 of 4 controls; the clean record passes both | MEASURED `b1_check.json` |
| On a real allocator the peaks do not move across `empty_cache` (50,331,648 B before and after) | MEASURED by Sol, `nvml_readings.json` in its audit job |

So B1 can leave the word PASS on a record whose diagnostic readings are impossible. It cannot change a number or one of
the three lines. Sol says the same (`REVIEW_v25_sol.md:13`).

**Why not (b), v26 with Sol's minimal fix.**
- **The class is open, so one more round would probably not close it.** MEASURED: of 1,440 single-counter mutants of the
  clean PASS record, 185 still read PASS. E1 and E2 catch 24. Of the 161 left (swaps counted from both sides), 111 are on
  diagnostics. They include NVML used = 10^15, above the device total, in each of the 12 arm snapshots, and P0's
  `max_reserved` swapped with NVML used in each arm. These are the two kinds B1 names. CLAIMED: a reviewer who applies
  B1's standard again finds them on v26.
- None of the 161 moves a derived value by more than 1 MiB (the bounds are 256 MiB). On the four non-PASS baselines no
  counter mutant reads PASS (MEASURED by the builder, re-run by Sol, `tests/out/run_final/mutation_mem_report.log`: of
  5,340 counter mutants, 4,272 are on those baselines and judged, 0 false PASS; the other 1,068 are on PASS records and
  are not judged).
- **It buys no evidence.** The report is a pure function of the retained raw records and runs on the PC
  (`box/mem_report.py:6`, `--out`), so a stricter check can be applied to this run's readings at any later time.
- It costs one more round: 1 h 26 min at today's pace (MEASURED, ledger 04:27:35Z to 05:53:20Z), plus a new operator
  prep. It would still make today's slot; time is not what decides this.
- It is the ev1-ev3 pattern. My spec for this part said "a plain report with these three lines, not a new fail-closed
  scorer" (`DECISION_fable.md:193-194`). The 91 fixtures and 8,606 mutants made it a scorer again. The remedy is to stop
  certifying diagnostics (section 7), not to add invariants.

**Why not (c).**
- Any v26 is new sealed bytes: a new operator prep and the review the GO asks for. It is not "now" either.
- Dropping the part throws away the only evidence about the fix before the scored slot is used.
- Dropping only the word costs a build and a review to remove what the erratum already makes advisory.

**Risk of a false stage verdict: none from this finding.**
- SOURCE-READ (my diff of v23 against v25, packet path normalised): the stage probes, both scorers and the verdict writer
  are v23's bytes, except one md5 literal each in `box/m0e_score.py:30` and `box/stage2b_score.py:59`. The launcher
  differs in comments, `IMG_PULL` 900 to 600, `LAUNCH_WINDOW` 3520 to 1890, the memory section,
  `mem_part || true` after `S3_RAN=1` (`box/run_m0e.sh:546-547`) and the report after `verdicts.py` (`:675-679`). The job
  exits with `verdicts.py`'s code, taken before the report runs (`:673-674, :687`).
- MEASURED: v23's run gave STAGE 2 PASS, STAGE 3 PASS, exit 0 (`h200/results/m0e_20261111T232344Z/raw_results/VERDICTS.md`).
- Not re-read by me: the operator files' diffs. Sol's two reviews found nothing blocking on deadlines, cleanup or cost.
- A known risk that this decision does not change: with the shorter window, a slow image pull clips stage 2b, which then
  fails closed as "not run". That wastes the start; it cannot give a false PASS.

**What the memory part gives that the judge's run does not.**
- About 3 hours earlier, and before today's only scored slot is spent: whether v2d still strands on real weights, with
  the real kernel, in the judge image (yesterday's scored run took 3 h 08 min from submit to result: MEASURED, ledger
  20:19:32Z to 23:27:24Z).
- The cause: the v2c arm as a positive control in the same process layout. The judge reports totals only
  (`memory_usage.weight` 82.16 against 69.85, `kvcache`, `token_capacity`: MEASURED,
  `serving/m0e_v2c_20261111/scored_run_8439879335a2402c_20261112T234649Z.json`, `result.launch_settings.derived`).
- Hook seconds per layer.

All three come from the raw numbers and the three lines, which B1 leaves intact. What it cannot give is the real figure
(60 layers, 8 ranks, the server). Only the judge measures that (`PREREG_m0e.md:240-242`).

**Time.** v25's operator prep is done (ledger 05:20:06Z, `h200/results/m0e_ops_20261113T051840Z`). After a price check the
start can follow at once; results about 20 min later (CLAIMED). The serving backlog grew from 269 to 511 between
11-12 20:19Z and 11-13 05:46Z (MEASURED, ledger), so an earlier submit is worth having.

## 3. Rules: does (a) break one?

| rule | wording | what (a) does |
|---|---|---|
| AGENTS.md "Review gates", bullet 1 | "a review finding blocks a start only if it could give a false stage verdict or a wrong evidence verdict, ..." | Sol tags B1 a wrong evidence verdict, so by the letter it blocks. |
| AGENTS.md "Review gates", round cap | "after 2 FIX FIRST rounds on the same artifact, the question goes to Fable 5.2 as a design call. Yannic looks only if Fable says he should." | This file is that call. The sealed PREREG says the same (`PREREG_m0e.md:26-27`), and `tools/seal_v25.py:116` checks the sentence is there. |
| Yannic's GO (ledger 2026-11-13T00:27:14Z; `DECISIONS.log.t3:2-3`) | "only after stage 1 and Sol's review of the sealed job are clean by the new rule" | **My reading:** "the new rule" includes its round cap, so the review condition is met through this call. I do not claim Sol's review is clean; it is FIX FIRST. Every other term is unchanged: md5 11cb23e8, ONE start, spot under $3/GPU-h, cap 60 GPU-min, v16's 20 items, the numerics-only exemption. |
| STAGES.md:176 | "Only Yannic can waive a stage" | No stage is waived. Stages 2b and 3 run in full on the sealed path. |
| STAGES.md:133-134 | "Never widen a bound, re-run or re-cut to turn it into a pass. A new rule means a new prereg and a new run." | Nothing is widened or re-cut. The erratum binds no stage, is written before any data exists, and can only remove a PASS. |
| RUN_TEMPLATE.md item 1 | "A rule change = a new prereg + a new run (never a re-cut)" | The sealed rules stand. The erratum is recorded and committed before the start. |
| `PREREG_m0e.md:34-37` | "The memory report must not certify a result from readings that do not fit together ... otherwise the arm is unusable, so the memory result is **INCOMPLETE, never PASS or FAIL**." | The sealed list under it (`:39-57`) is what the code checks. Sol shows the list is narrower than this sentence in two points. **Without an erratum, (a) could print a PASS this sentence forbids. So (a) needs a PREREG erratum. It needs no waiver.** |

**Who decides the erratum:** T3 records it. Yannic does not have to decide it: it is stricter than the seal, costs
nothing, and changes no stage verdict and no GO term.

## 4. The erratum (T3 appends it to `DECISIONS.log.t3` and the ledger, then commits, all before the start)

`DECISIONS.log.t3` is outside the seal (`tools/seal_v25.py:71, :300`), so the seals stay valid. Commit before the `up`
sync starts, not during it.

```
<date -u>Z ERRATUM to PREREG_m0e.md section 0 of v25 (251a51ec), recorded before the start, outside the seal (Fable 5.2
design call under the round cap: dev/research/memory_gap_v2c_20261113/DECISION_v25_fable.md, md5 <md5 of that file>).
It can only make the memory result stricter. It changes no sealed byte, no stage verdict and no exit code.
Known limit of the sealed memory report (Sol, REVIEW_v25_sol.md B1): box/mem_report.py does not check
  E1: in every arm, P2e.max_allocated = P2.max_allocated and P2e.max_reserved = P2.max_reserved (only empty_cache runs
      between the two snapshots);
  E2: in every arm and every snapshot, max_allocated <= max_reserved <= total.
For this run both are read from the raw records 60_memory/<arm>/run/mem_<arm>.json after the run. If E1 or E2 fails in
any arm, the memory result is INCOMPLETE, whatever the sealed report printed. E1 and E2 never turn INCOMPLETE or FAIL
into PASS. Where this erratum and the sealed list differ, the stricter one governs.
The memory status is advisory: it gates neither stage (as sealed), and it is reported only together with the three
lines, the raw readings and E1 / E2. The judge's memory figures from v2d's scored run decide whether the fix works.
The start rests on this design call (AGENTS.md "Review gates", round cap; PREREG section 0), not on a clean review:
Sol's review of v25 is FIX FIRST. Every other GO term is unchanged: md5 11cb23e8d49abd6c166fbf2f553a08b0, ONE start,
spot under $3/GPU-h, cap 60 GPU-min.
```

## 5. How the result is read (written down now, before the run)

| the run shows | memory result as reported | v2d's scored run |
|---|---|---|
| stage 2 or 3 is not PASS | not relevant | no; the failure goes to Yannic as written |
| stages PASS; sealed PASS; E1 and E2 hold | "PASS (advisory)", with the three lines and the raw table | goes ahead under Yannic's OK of 00:27Z |
| stages PASS; sealed PASS or FAIL; E1 or E2 fails | INCOMPLETE (erratum) | goes ahead, unless the tripwire fires |
| stages PASS; sealed INCOMPLETE for any reason (Sol's N1 included), or the part did not run | INCOMPLETE as written; raw numbers quoted as raw; no re-run, no changed bound | goes ahead, unless the tripwire fires |
| only line 3 (load time) fails | FAIL | goes ahead; a note for the PR text |
| **tripwire**, whatever the status word, when stock's and v2d's records are complete: v2d's stranded or SGLang's number is above stock's + 0.25 GiB (line 2's bounds), or v2d has fewer fast layers than v2c | as it reads | **hold the submit and ask Yannic, yes/no** |

Why the tripwire: it means the fix did not work on real weights, or v2d lost fast layers. A v2d run would then be a
second draw of v2c, and the rest of the UTC day is better spent on the cause. This is my recommendation to T3; the
PREREG does not ask for it.

## 6. Does Yannic need to look? No

- No stage verdict path changes, and no GO term: same md5, one start, the same price and GPU-minute caps.
- The open finding concerns the label of a report-only part, and the erratum closes it for this run with a stricter rule.
- Nothing is waived that only he can waive.
- T3 lists this call under "Decisions made" in its next report. He is asked only if the tripwire fires or a stage fails.

## 7. Builder

**None before the start.**

After the run, a read-only reader (a cheap sub-agent or T3's own script; CPU, stdlib):
- Input: `60_memory/{stock,v2c,v2d}/run/mem_<arm>.json`, `60_memory/memory_report.json`, `MEMORY.md`, `report_exitcode`
  of the v25 results. No sealed file is edited and nothing is re-run on the box.
- Output, copied by script: per arm and snapshot all eight raw readings; stranded, SGLang's number, the hook median and
  the fast / stock / SC6 counts; E1 and E2 per arm with their numbers; the sealed status and reasons verbatim.
- One line each for section 5's row and the tripwire (v2d minus stock for both values against 0.25 GiB; fast layers v2d
  against v2c).

Only if a later box job is built (for example for a v2e patch):
- `box/mem_report.py` gets E1 and E2, with Sol's four controls as fixtures that must read INCOMPLETE.
- The PREREG states the scope in one sentence: the consistency rules protect the inputs of the three lines (allocated,
  reserved, free, total, the hook seconds); the peaks, the inactive split bytes and NVML are printed as diagnostics and
  are not certified. No further invariant on a diagnostic is added.
- The probe also records NVML's own total, and the PREREG states N1's isolation assumption.
- The mutation test judges counter mutants on PASS records only for those inputs.

## 8. Not verified

- Nothing ran on a GPU here. The memory part has never run on the H200; this is its first real run.
- Whether `P0 allocated > 0` and the outside-allocator rule (Sol's N1) hold in the judge image with the real hook. Either
  can give a false INCOMPLETE. That costs the label, not the raw numbers.
- That a third review would raise the leftover cases: CLAIMED from the mutant list, not from Sol.
- That today's scored slot is unused, and the spot price: T3's facts; I ran no okc and no price check.
