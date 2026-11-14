# Design call: box job v27 after its second FIX FIRST (extension scorer, Sol's B1: dispatch provenance)

Written 2026-11-14 19:18 UTC (`date -u`) by the design sub-agent (Fable 5.2) for T3, under the round cap (AGENTS.md
"Review gates", Yannic 2026-11-13). Decision only: nothing built, no GPU, no VM, no okc, git read-only, no sealed file
touched. One light check of my own: dev-job `20261114T191304-fable-v27-speed-erratum-check-d4182c3d5f88` (one-shot,
`--light`, under a second; artifacts retained). I added two files: this one, and the check script of section 5, which is
outside the packet. MEASURED at 19:18 UTC, after both were written: the three seal md5s are unchanged, `md5sum -c`
passes on PINS and MD5SUMS, and the operator prep's sha256 list (109 files) still passes.

Labels: **MEASURED** = a file or my own run. **SOURCE-READ** = code I read. **DERIVED** = follows from source-read
facts. **CLAIMED** = an inference, or someone else's number I did not re-measure. Paths without a directory are under
`serving/m0e_20261114_v27/`. Bytes I read (MEASURED md5): PREREG e0b2cd08, PINS 7647a186, MD5SUMS 65db7d58,
`box/v2e_score.py` 265ccd04, `box/v2e_probe.py` 242063a6, `box/verdicts.py` e4593226, `REVIEW_v27_sol.md` 5b3fee07.

## 1. Decision

**Option 1: run v27 as sealed. No v28, no third review round.** Before the start, T3 records the erratum of section 4
(rule E-D). It can only make the SPEED verdict stricter. After the run, T3 applies the check of section 5 before SPEED is
reported anywhere.

Two things stay as they are:
- The start still needs Yannic's separate GO (`PREREG_m0e.md:18-19`). This call does not give it.
- The stage verdicts and the exit code are read as sealed.

## 2. Why

**What Sol's B1 can and cannot do.**

| # | fact | evidence |
|---|---|---|
| 1 | Sol's five rows are what the sealed scorer printed (EXTENSION / SPEED): PASS / GO, FAIL / INCOMPLETE, INCOMPLETE / INCOMPLETE, FAIL / **GO**, INCOMPLETE / **GO** | MEASURED by Sol (`REVIEW_v27_sol.md:11-17`). I re-read the words from the five retained `v2e_report.json`; I did not re-run the scorer |
| 2 | The waiver has one trigger: `num.items[<item>].layer.fast` is not `true`. Then `reads_num` drops that item's inputs | SOURCE-READ `box/v2e_score.py:210-213` |
| 3 | The same condition makes the extension FAIL (false fallback) or INCOMPLETE (no num record) for that item. EXTENSION is never PASS while the waiver is active | SOURCE-READ `box/v2e_score.py:334-344` |
| 4 | Stage 3 is PASS only when Part B and the extension both PASS. SPEED never changes an exit code | SOURCE-READ `box/verdicts.py:75-82, :85` |
| 5 | Conversely, EXTENSION PASS means all 8 items have `fast` true. Speed's own `stage_checks` (the same function on the same files) then enforced the full read set. A SPEED word beside a stage 3 PASS has complete provenance | DERIVED from 2-4 and `box/v2e_score.py:277-299, :536` |
| 6 | The sealed probe cannot write Sol's two GO records. A dispatch entry exists only after `fast is not None`, and `layer.fast` is that same test. Each dispatch record's inputs are digested into `loaded` before the record is made. An exception leaves `{"error": ...}`, which S3 reads as missing. One process writes the record, atomically, once; nothing retries or merges it | SOURCE-READ `box/v2e_probe.py:67-70, :261-267, :499-501, :622-626, :633-645`, `box/run_m0e.sh:655-656`, `box/v2e_score.py:642-644` |
| 7 | So on every record the probe can write, a sealed GO / STOP / BETWEEN implies rule E-D of section 4. The erratum changes no verdict on such a record | DERIVED from 5 and 6 |
| 8 | A real false fallback already reads SPEED INCOMPLETE: the probe leaves that item's dispatch as `{}`, so S3 is missing | DERIVED `box/v2e_probe.py:633, :640-641`, `box/v2e_score.py:601-603` |

So B1 can leave a SPEED word on a record that the probe cannot write and that has already failed, or is incomplete, at
stage 3. It cannot move a stage verdict, an exit code or a decision:
- **GO** starts something only together with a stage 3 PASS (the stage 4 request). Fact 3 excludes that.
- **STOP** drops v2e (stop rule, `serving/m0e_v2e_20261114/DECISION_fable.md:326`). In B1's cases stage 3 is FAIL, which
  drops v2e anyway, or INCOMPLETE, which goes to Yannic as written. S-STOP does not read S3
  (`box/v2e_score.py:607-610`), so its timing evidence is whole either way.
- **What is left without an erratum:** a wrong word in a report that Yannic reads after a stage has already failed. E-D
  removes it.

T3's reading in the brief is right. One addition: the waiver can leave STOP or BETWEEN standing as well as GO, so E-D
covers all three words.

**Why not option 2 (v28).**
- **It buys no evidence.** The scorer is a pure function of the retained raw records and also runs on the PC
  (`box/v2e_score.py:2-3`). The stricter rule can be applied to this run's records afterwards. E-D does that.
- **It cannot be qualified now.** v27's evidence is the 66-suite runner (46.5 min, 17:37:09 to 18:23:40 UTC,
  `REPORT.md:9`) and two mutation catalogues. Yannic's rule of 19:01 UTC forbids all of it on this PC. The seal's own
  contract is "ONLY after every test has run on the final bytes" (`tools/seal_v27.py:2`). A v28 sealed without them is
  a weaker artifact than v27, for a fix that changes no outcome. Waiting has no known end.
- **The class is open.** The catalogue mutates one leaf at a time (`tests/mutation_v2e_score.py:2-7`) and found 0 false
  GO in 11,203 mutants (the builder's number). Sol's rows need two coordinated changes: the flag or the record, plus
  the item's 27 digests. CLAIMED: a third round with the same standard finds another compound case, as on v25.
- **It costs** a new seal and seal control, a new operator prep (the current one is bound to v27's hashes) and a third
  review. `serving/tools/STAGES.md:170-171`: "Harness reviews make a run safe to start; they are not evidence about
  the patch. Do not add review rounds on a patch that has not met real weights." v2e has not met real weights.

**Why not something else.**
- A wider erratum ("SPEED counts only with EXTENSION PASS") would undo the sealed independence of speed from N1-N5
  (`PREREG_m0e.md:60-61`) and discard true timing evidence. E-D restores exactly the dropped condition.
- Removing S3 or SPEED from the job, or running the suites on another machine: new sealed bytes, or new infrastructure
  in a gating path. The costs of v28 for the same nil gain.

**Risk of a false stage verdict from this finding: none.** Sol says the same (`REVIEW_v27_sol.md:19`). Cost cap and VM
safety: Sol MEASURED the launcher, operator, session and deadline files byte-identical to v26's
(`REVIEW_v27_sol.md:36`). I did not re-read them.

**A risk this decision does not change:** v27's stricter rules (exact shared references, exact read sets) have met real
probe records only in the local dry run, with a stand-in kernel (`REPORT.md:54-58`). A false INCOMPLETE on the H200
would waste the start. It cannot give a false PASS.

**Time** does not decide this. For the record (T3's figures): the operator prep is done, spot was $2.48 at 18:29 UTC,
and stop rule 4 needs a stage 4 pass by 2026-11-18 18:00 UTC, with about 15 h of queue per check.

## 3. Rules: does option 1 break one?

| rule | wording | what option 1 does |
|---|---|---|
| AGENTS.md "Review gates", bullet 1 (`AGENTS.md:113`) | "a review finding blocks a start only if it could give a false stage verdict or a wrong evidence verdict, ..." | Sol tags B1 a false evidence verdict on synthetic records. By the letter it blocks. |
| Round cap (`AGENTS.md:114`) | "after 2 FIX FIRST rounds on the same artifact, the question goes to Fable 5.2 as a design call. Yannic looks only if Fable says he should." | This file is that call. The sealed PREREG says the same (`PREREG_m0e.md:10-11`). |
| The GO (`PREREG_m0e.md:18-19`, `DECISIONS.log.t3:2`) | "The H200 start needs Yannic's separate GO, which T3 asks for once this job is sealed and Sol's QA has passed it (the impact rule, ...)" | Not given yet. **My reading:** the impact rule includes its round cap, so T3 may ask now. I do not claim Sol's review is clean; the GO question says so (section 7). |
| `serving/tools/STAGES.md:176` | "Only Yannic can waive a stage" | No stage is waived. Stages 2b and 3 run in full on the sealed path. |
| `serving/tools/STAGES.md:133-134` | "Never widen a bound, re-run or re-cut to turn it into a pass. A new rule means a new prereg and a new run." | Nothing is widened or re-cut. E-D binds no stage, is written before any data exists, and can only remove a SPEED word. |
| `h200/spec/RUN_TEMPLATE.md:8` | "A rule change = a new prereg + a new run (never a re-cut)" | The sealed rules stand. The erratum is recorded and committed before the start. |
| `PREREG_m0e.md:48-49` | "A missing or malformed `loaded` map, a missing or malformed digest ... is **INCOMPLETE, never PASS or GO**" | The sealed read set is "per item that took the fast path" (`:43`), so the code follows the letter. S3 still reads such an item's dispatch records. **Without an erratum, the run could print a GO this sentence was written to forbid. So option 1 needs the erratum. It needs no waiver.** |

**Who decides the erratum:** T3 records it. Yannic does not have to decide it: it is stricter than the seal, costs
nothing, and changes no stage verdict and no GO term.

## 4. The erratum

T3 appends it to `DECISIONS.log.t3` and to the ledger `dev/research/T3_TASKS.md`, then commits, all before `session.py`
starts.
- `DECISIONS.log.t3` is outside the seal (`tools/seal_v27.py:77, :339`) and outside the box sync (MEASURED:
  `h200/results/m0e_ops_20261114T182846Z/local_sync_sha256.txt` has no line for it).
- **Do not edit `REPORT.md`.** It is in the sync list, and its sha256 is checked again at the start
  (`box/operator/SYNC_FILES.txt:10`, `box/operator/session.py:188, :204`). An edit refuses the start.
- **Add no file under `box/`, `manifest/`, `offline/` or `tools/`.** They are synced as whole directories; keep them
  exactly the sealed set.
- **Nothing is added to PREREG section 0.** The file is sealed (e0b2cd08). The erratum lives outside it, as v25's did.

```
<date -u>Z ERRATUM to PREREG_m0e.md sections 0.B2 / 0.B3 of v27 (e0b2cd08), recorded before the start, outside the seal
(Fable 5.2 design call under the round cap: serving/m0e_20261114_v27/DECISION_fable_v27.md, md5 <md5 of that file>).
It can only make the SPEED verdict stricter. It changes no sealed byte, no stage verdict, no EXTENSION verdict and no
exit code.
Known limit of the sealed scorer (Sol, REVIEW_v27_sol.md B1, md5 5b3fee07): box/v2e_score.py reads_num drops an item's
inputs from num's mandatory read set when num.items[<item>].layer.fast is not true, while dispatch_rule (S3) still
reads that item's dispatch records. On such a record SPEED can print GO, STOP or BETWEEN without that item's digests.
For this run rule E-D is read from the raw records after the run:
  E-D1: for every item of manifest/items_ext.json, 50_v2e/num/run/stage_num.json has items[<item>].layer.fast = true;
  E-D2: for every item and every dispatch shape T (753, 3012, 4096, 6144, 8192, 8704, 12288, 16384), that record's
        `loaded` map has a well-formed md5 for x_<T>, ids_<item>_<T>_U and tw_<item>_<T>_U, each equal to the md5 the
        stock stage wrote (50_v2e/stock/run/stage_stock.json, `inputs`).
If E-D1 or E-D2 fails for any item, or the check has not run, a SPEED verdict of GO, STOP or BETWEEN is read as
INCOMPLETE, whatever the sealed files printed (VERDICTS.md, verdicts.json, 50_v2e/v2e_report.json, V2E.md). E-D never
turns INCOMPLETE, INVALID or NOT RUN into a verdict. Where this erratum and the sealed rules differ, the stricter one
governs. SPEED is reported as the sealed word together with E-D's result.
Reader: dev/research/v27_speed_erratum_20261114/speed_erratum_check.py (md5 93a6c0ac03258432cebe18e61fd3ed88). The
wording above governs; the script only reads it out.
The start rests on this design call (AGENTS.md "Review gates", round cap; PREREG section 0), not on a clean review:
Sol's re-check of v27 is FIX FIRST with one BLOCKING finding. Every other term is unchanged: patch md5
eaeb74070b41fcbaa84061d684799290, ONE start, spot strictly under $3/GPU-h, cap 60 GPU-min, and Yannic's separate GO
for the start (PREREG section 0), which this call does not give.
```

## 5. The post-run check

`dev/research/v27_speed_erratum_20261114/speed_erratum_check.py`, md5 93a6c0ac03258432cebe18e61fd3ed88. 86 lines,
standard library, read-only, milliseconds. It sits outside the packet on purpose (section 4).

- **Inputs:** `--packet serving/m0e_20261114_v27` (only `manifest/items_ext.json`, the sealed item list) and
  `--results <dir holding 50_v2e/>`, that is the session's `raw_results` (`box/operator/session.py:72-79, :110`; with
  the current prep: `h200/results/m0e_20261114T182846Z/raw_results`).
  - E-D is read from the raw records `50_v2e/num/run/stage_num.json` and `50_v2e/stock/run/stage_stock.json`, never
    from the scorer's report.
  - The sealed SPEED word is read from `50_v2e/v2e_report.json` and from `verdicts.json`. If the two differ, SPEED is
    INCOMPLETE.
- **Rule:** E-D1 and E-D2 as worded in section 4. It can only replace GO / STOP / BETWEEN by INCOMPLETE.
- **Output:** one JSON object on stdout: per item `D1_fast_true`, `D2_digests_ok` and the first bad keys; `E_D_holds`;
  `sealed_speed`; `extension`; `stage3`; `speed_as_reported`; `notes`.
- **Exit:** 0 = the sealed SPEED word stands; 3 = SPEED is INCOMPLETE by the erratum, or a note needs reading; anything
  else = the check did not run, and a sealed GO / STOP / BETWEEN is not accepted until it has.

```bash
python3 -I -B dev/research/v27_speed_erratum_20261114/speed_erratum_check.py --packet serving/m0e_20261114_v27 \
  --results h200/results/m0e_20261114T182846Z/raw_results > h200/results/m0e_ops_20261114T182846Z/speed_erratum_check.json
```

Save the output in the ops directory, not inside `raw_results` (that directory is the fetched inventory).

**MEASURED on Sol's five retained record sets** (`.../20261114T182938-sol-v27-controls-07aea4a6712b/artifacts/provenance_bypass/`;
outputs in my dev-job's artifacts, `<control>.json` and `output.log`):

| control | EXTENSION (sealed) | SPEED (sealed) | E-D1 items | E-D2 items | SPEED as reported | exit |
|---|---|---|---|---|---|---|
| clean | PASS | GO | 8 of 8 | 8 of 8 | GO | 0 |
| flag_only (`fast` false, digests present) | FAIL | INCOMPLETE | 7 of 8 | 8 of 8 | INCOMPLETE | 0 |
| digests_only (`fast` true, digests absent) | INCOMPLETE | INCOMPLETE | 8 of 8 | 7 of 8 | INCOMPLETE | 0 |
| combined (`fast` false, digests absent) | FAIL | **GO** | 7 of 8 | 7 of 8 | **INCOMPLETE (erratum E-D)** | 3 |
| missing_layer (layer record absent, digests absent) | INCOMPLETE | **GO** | 7 of 8 | 7 of 8 | **INCOMPLETE (erratum E-D)** | 3 |

Both of Sol's GO rows read INCOMPLETE. The clean record keeps GO.

No review round is needed for this script before the start. It runs after the run, on the PC. A wrong check can only
withdraw a SPEED word falsely, or fail to withdraw one that starts nothing (section 2). If T3 wants a second reading, one
light pass by another vendor can run beside the GO question; it does not block.

## 6. How the result is read (written down now, before the run)

| the run shows | SPEED as reported | what follows |
|---|---|---|
| stage 2b not PASS, or stage 3 NOT RUN | as printed | the failure goes to Yannic as written (stop rule 2) |
| stage 3 PASS, sealed GO, E-D holds | GO | T3 asks Yannic for the stage 4 GO (`serving/m0e_v2e_20261114/DECISION_fable.md` section 5) |
| stage 3 PASS, sealed STOP, E-D holds | STOP | v2e is dropped, v2d stays (stop rule 2). No re-run |
| stage 3 PASS, sealed BETWEEN, E-D holds | BETWEEN | to Yannic with the table; no check until he decides |
| stage 3 PASS, sealed INCOMPLETE or INVALID | as sealed | no speed verdict; to Yannic with the reason (PREREG 0.X, 4.3). No re-run to make it one |
| stage 3 FAIL, INCOMPLETE or INVALID; E-D holds | the sealed word, as information only | the stage rule decides: v2e dropped, or to Yannic as written. SPEED starts nothing |
| E-D fails under a sealed GO, STOP or BETWEEN (Sol's two rows) | INCOMPLETE (erratum E-D) | as the row above; stage 3 cannot be PASS here. Tell T3: the probe is not expected to write such a record |
| stage 3 PASS and E-D fails | INCOMPLETE, with the script's UNEXPECTED note | fact 5 says this cannot happen. If it does, the scorer or this check has a defect: no stage 4 request; back to me first |

## 7. Does Yannic need to look? No, beyond the GO he gives anyway

- No stage verdict path changes, and no GO term: same patch md5, one start, the same price and GPU-minute caps.
- The open finding concerns a word that is reported beside the stages. The erratum closes it for this run with a
  stricter rule.
- Nothing is waived that only he can waive.
- He is asked for the H200 start as always. **That question must carry the fact that Sol's review is not clean**, so his
  GO covers it. Suggested text (yes/no):

  > GO for ONE H200 start of the sealed v27 job (v2e eaeb7407; stages 2b and 3 with the extension, then the memory
  > report; cap 60 GPU-min, spot under $3/GPU-h)? Sol's re-check is FIX FIRST with one finding: SPEED can print GO on a
  > record the probe cannot write, with stage 3 already FAIL or INCOMPLETE. Fable's call under the round cap: run as
  > sealed, with a stricter erratum for SPEED.

- If he prefers a v28 instead: nothing is lost but time. It then waits until the suites may run again.
- T3 lists this call under "Decisions made" in its next report.

## 8. Builder

**None before the start.**

Only if a later box job reuses this scorer:
- **One precondition per item, shared by every reader of its records.** `dispatch_rule` returns "missing" unless the
  item's `layer.fast` is true, as the timing loop already does for its loads (`box/v2e_score.py:557-559`). The read set
  and S3 then cannot disagree about an item.
- Sol's five rows become fixtures; rows 4 and 5 must read SPEED INCOMPLETE.
- The catalogue gains pair mutants for this coupling: each item's flag, or its layer record, together with its digests.
- No further invariant is added. The class closes by sharing the precondition, not case by case.

## 9. Not verified

- I ran no suite and did not re-run the sealed scorer. Runner 66/66 and both catalogues are the builder's numbers; Sol's
  independent runner was cancelled under the CPU rule (`REVIEW_v27_sol.md:30`).
- Nothing ran on a GPU. The real WGS kernel on the H200 is untested (`REPORT.md:64-66`).
- The operator files, the deadlines and the cap: Sol's audit, not mine.
- The spot price, the queue length and the unused scored slot: T3's facts.
- That the session itself fits the CPU rule: I expect so (rsync, ssh, hashing 109 files; CLAIMED). T3 judges.

Notes for T3, outside the call:
- The prepared `paths.json` already holds `earliest_utc` 2026-11-14T18:28:46Z, a time in the past. The harness does not
  wait for the GO. The only gate is that `session.py` is not run before Yannic's GO; the prep report says the same.
- `tools/seal_v27.py` would now refuse on two extra top-level files (`BRIEF_fable_v27.md` and this file): `files_of`
  exempts only `REVIEW_*` (`:151-153`). The start does not use it; `check_pins.sh` and the sha256 list check listed
  files only (`box/operator/check_pins.template.sh:5-10`, `box/operator/session.py:187-188`). Do not re-run the seal.
- dev-job printed "managed scratch uses 189.3 GiB (warning threshold: 60 GiB)" when I ran the check.
