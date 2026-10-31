# Sol pre-run review: portable J1 / J2 jobs

Reviewed 2026-10-31T09:44:30Z (UTC). **J2 is not cleared to run.** J1 is reviewed post hoc as source, not as an observed result of job 0761. No GPU, candidate import, CUDA compilation, box/SSH, network, okc or git operation was performed. This report is the only repository file written. All runtime statements below are **reasoning** unless explicitly marked **MEASURED CPU**. Synthetic timing values below are gate-test inputs, never kernel measurements.

Paths `j1_driver.py`, `j1_job.sh`, `j2_job.sh`, `selftest.sh` and `J2_PREREG.md` below are relative to `dev/research/portable_jobs_2026-10-31/`.

## Reviewed identity

**MEASURED CPU:** full MD5s match the brief and `MD5SUMS`:

| File | MD5 |
| --- | --- |
| J2_PREREG.md | f5e0db00ef2da33a7257a5e5f5b9a847 |
| j1_driver.py | f7786e83d0a16990b23e906008cb0293 |
| j1_job.sh | ca6520ee95758cececbf3014af9de93d |
| j2_job.sh | 9b9e977830f858cfcb12dabb0b23704f |
| selftest.sh | 97d75969f070c5fd4c61ce4c35905184 |
| MD5SUMS | 183b6553bc1a2c30b88e7e1aeda13e8b |
| stack10/cand_stack10.py | 1c7a451ee56156b7d8ca58f37b3cdf97 |
| stack10r/cand_stack10rnx.py | d52a58ab264ab2efdad98893d684b775 |
| stack10r/cand_stack10rn.py | bb17b9e882a190cf3c7e666b501c6841 |
| ext_alygg77/stack10_aa.py | 27309670df58cabb26f14a60d0eb0003 |

The last four paths are under `problems/decode_layer/`. The pinned block driver, merger, abstat and P4 hashes also match. Additional measured checker identities: `problems/decode_layer/local_check.py` = `a550142cb72965365387119ec406c46a`; `problems/decode_layer/reference.py` = `be6f964884beda49f74101dc55670507`.

I read the root/decode TASK and AGENTS instructions, `h200/spec/RUN_TEMPLATE.md`, the relevant runner/queue implementation and RUNBOOK section 10a, the author's answer, and the two supplied prior reviews. Existing candidate findings B1/B2/B3/S1 remain context; this report does not re-review or clear them. A timing result from this rnx cannot establish legal or serving-ready “compliance.”

## BLOCKER

### B1. J2 still masks failed stages; a scorer crash can finish with exit 0

**Location:** `j2_job.sh:9`, `:52-54`, `:59-62`, `:73-85`, `:98-100`; prereg validity promise `J2_PREREG.md:28-29`.

**Failure scenario — reasoning:** `set -uo pipefail` does not stop on errors. Timed child return codes are replaced by successful `echo` commands; the log gate does not reject the appended `rc=...` line. A child that writes JSON and BLOCK DONE but fails during teardown therefore violates V1's rc-0 requirement without being rejected. Warm-up failures are also ignored. More directly, a killed/failed scorer or a failed verdict parser leaves `V` empty. The final case only rejects strings beginning INVALID, so the shell emits `J2 VERDICT <timestamp>` and exits 0. The queue records rc 0 as `done` (`h200/remote_dev.sh:450-456`).

**MEASURED CPU:** running the unchanged J2 shell through its fake-data path with six files per arm, passing logs/P4, and negative A/B ratios made abstat raise `ValueError: expected a positive input, got -0.97`. The verdict parser then raised FileNotFoundError. Final output was `J2 VERDICT  2026-10-31T09:42:55Z`, **shell rc 0**. This demonstrates the error path, not that an ordinary H200 run will generate that input.

**Fix:** explicitly check and preserve each mandatory stage's status, including warm-up, blocks, scorer and verdict parser. Require a nonempty, finite, schema-valid result and an allowlisted final verdict. Route failures to one INVALID exit path; clean up the sampler on failure/signals. Do not equate a successful display command with its child's status.

### B2. The mandatory decode 1% decision floor is still missing

**Location:** `j2_job.sh:77-83`; `J2_PREREG.md:34-40`; `dev/tools/abstat.py:239-245`, `:265-275`; requirement `h200/spec/RUN_TEMPLATE.md:9`.

**Failure scenario — reasoning:** V5 constrains A/A's *center* to within 1%, but it never imposes a 1% minimum on the claimed A/B difference. Abstat uses its observed A/A band, which can be much smaller. A precise sub-percent effect is therefore called COMPLIANCE_WINS/COSTS despite the standing decode noise floor.

**MEASURED CPU:** the supplied `selftest.sh` passed while printing COMPLIANCE_WINS at B/A `0.9961` (synthetic -0.39%, CI `0.9943..0.9979`). A separate fabricated full-chain test with B/A `0.995`, A/A `1.0`, six blocks each, printed COMPLIANCE_WINS at -0.50%, CI `0.9950..0.9950`, rc 0.

**Fix:** seal a revised decision rule applying the decode floor as well as A/A uncertainty. In particular, a claimed win must have its CI beyond the required 1% boundary; define the symmetric cost rule explicitly. An A/A center check is a separate validity gate, not that floor. This requires a new preregistration/hash before running.

### B3. Both jobs can accept fallback execution as the intended path; J2's gate is neither side-specific nor immediately after prepare

**Location:** `j1_driver.py:55-65`, `:112-117`, `:139-145`; `j2_job.sh:32-41`, `:59-69`; `problems/decode_layer/rebase/lab/ab_block.py:48-55`, `:77-103`.

**Failure scenario — reasoning:** J1 trusts two early diagnostic lines and the router's presence, rather than final prepared state. In rnx, those lines are printed at `problems/decode_layer/stack/stack10r/cand_stack10rnx.py:14767-14775`, **before** attention self-test, v18 and Lt preparation (`:14777-14781`). The self-test can subsequently set `att_ok=False` and select FA3 (`:14930-14944`); v18 can fail without any banned phrase (`:13596-13599`), and Lt can silently skip or fail (`:16786-16800`, `:16822-16824`). J1's string gate still passes. J2 does not even require the np1b all-True line. A similar attention fallback exists in A (`stack10/cand_stack10.py:14918-14932`). Correct numerics do not restore the intended timing comparison after such a switch.

J2 counts one ON and one OFF anywhere in the combined log. It neither associates them with A/B nor validates the O1 T-set, actual RR applicability, v18/Lt selections or attention route. It checks only **after the complete block has been timed**. Thus a wrong path consumes a whole block and can reach analysis with an apparently valid receipt.

**MEASURED CPU:** extracted, unchanged J1 `gates()` returned no reasons for a good early log followed by “attention self-test failed in every mode: FA3 path”, “v18 prepare failed” and “pinned pr plans failed”. The exact extracted J2 `gate_log()` returned rc 0 for a fabricated AB log associating OFF with prepare A and ON with prepare B, plus `att_ok False ma_ok False bfp False bank False` and fallback messages.

**Fix:** after each side's *complete* prepare, assert a preregistered state/dispatch receipt before capture/timing, with side identity and applicable T buckets. Include the final attention, RR/O1, MoE/suffix, v18 and Lt states that affect this comparison. Preserve and validate those receipts again in analysis and profiling. Keep pinned candidates unchanged by doing this in the harness. A printed early path is not a final runtime gate.

### B4. Source sealing is incomplete, especially the correctness contract

**Location:** `j1_job.sh:18-22`; `j2_job.sh:19-25`; imports `j1_driver.py:105-108`, `problems/decode_layer/rebase/lab/ab_block.py:22-23`; `h200/spec/RUN_TEMPLATE.md:8`.

**Failure scenario — reasoning, not a mutation probe:** change `local_check.py` to reduce SCORED or accept every check, or change `reference.py`/its `checks.py` dependency to loosen correctness. J1 only prints the first two hashes; J2 does not pin them at all. Both jobs can run while every enforced pin still passes. J1's G1 accepts any nonempty all-PASS list (`j1_driver.py:50-52`), so a reduced shape list is not caught by its own gate. J2's imports likewise remain outside its asserted scorer closure. No J1-specific sealed preregistration fixes the cold-gate contract; MD5SUMS checks the current manifest's contents, but the manifest's own identity is not asserted by the job.

**Fix:** seal J1's intended cold-gate contract and pin the executed checker/reference dependencies and manifest/recipe identity before loading. For J2, extend the asserted harness/scorer closure to the local checker, reference and relevant local dependencies (including checks/nvfp4). Preserve the exact source receipts with the run; assert expected coverage independently. Existing J2 candidate/scorer/prereg pins are useful and should stay.

### B5. Raw block integrity is not validated before the merger discards correctness

**Location:** `j2_job.sh:68-73`; `problems/decode_layer/rebase/lab/merge_ab.py:18-24`; `dev/tools/abstat.py:56-65`.

**Failure scenario — reasoning:** a log/JSON mismatch, changed block identity, malformed net timing or wrong input data can pass the log checks. Analysis requires only six named nonempty files and appropriate log strings. It never requires `ok is True` in JSON, the complete shape set, exactly 30 finite positive observations per side, expected paths, expected order/reps metadata or the absence of extra merger-matching files. The merger drops `ok`; abstat truncates unequal arrays and will accept ratios of two negative net times. Negative net observations are possible in principle because the block driver subtracts measured replay overhead without a positivity gate (`ab_block.py:93-95`).

**MEASURED CPU:** the unchanged complete J2 fake-data chain accepted six files per arm containing only **one** shape, **one** observation per side, `ok=false` and wrong A/B metadata, with passing log strings. It emitted COMPLIANCE_WINS B/A `0.9700`, rc 0. This is an analysis-boundary test. Under normal execution the pinned driver prints BAD for `ok=false`, and the new shell **does reject that normal case**; the fabricated mismatch does not show otherwise.

**Fix:** validate the raw artifacts against an exact run manifest before merge: six indices per arm, three orders each, pinned identities, all expected shapes, correct repetitions, true correctness receipts and finite positive net timings. Reject extra blocks. Preserve correctness and side/path metadata through analysis instead of treating log text as its replacement.

### B6. J1's no-load-after-prepare counter misses failed calls

**Location:** `j1_driver.py:98-103`, `:139`, gate `:53-54`.

**Failure scenario — reasoning:** the wrapper records a call only after `orig()` returns. If a runtime extension load does work and then raises, and its caller catches that error and produces a numerically valid fallback, the attempt is invisible to G2. The claim “zero load_inline calls after prepare” can therefore be false even when G2 passes. This is a counter/gate defect; I have not established that this particular pinned candidate swallows such an after-prepare failure.

**MEASURED CPU:** ran the unchanged driver's main with injected CPU-only torch/checker modules, no real candidate import. Each eager check attempted `cx.load_inline`, whose stub raised; the checker caught it and returned success. The driver executed 36 eager + 36 graph checks, reported `load_inline_after_prepare 0`, printed J1 RESULT PASS and exited 0.

**Fix:** record the attempt and its starting phase before invoking the original loader; record completion/failure in a finally/error path. Gate on attempts after prepare, not successful returns alone. Continue to state the documented limitation that other JIT APIs are not covered.

## SHOULD-FIX

### S1. The nsys pass remains optional in practice and cannot yet deliver the promised time-moved attribution

**Location:** `j2_job.sh:86-96`; `J2_PREREG.md:25-26`, `:45`; `problems/decode_layer/local_check.py:89-111`, `:114-138`.

**Failure scenario — reasoning:** missing nsys explicitly skips the pass; failed profile/export commands also do not prevent the timing verdict. With nsys installed, `--time` starts an inner torch CUDA profiler under nsys. Whole-process kernel sums include prepare/tuning, eager correctness, reference work, graph capture and replay. There are no shape/replay ranges to isolate the scored execution, and no script here constructs the promised repeated per-kernel delta table or time-moved ledger. A large prepare/reference kernel can be mistaken for timed work. CUPTI nesting failure is a risk, not a reproduced failure.

**Fix:** preflight the actual profiler and API before expensive timing, check every profile/export, and use a dedicated ranged replay driver without an inner profiler. Validate both arms' intended paths and nonempty exports, isolate/normalize scored replay kernels, and generate the per-kernel attribution by script. Keep it separate from clean event timing. This is classified SHOULD-FIX following template items 8/9, while still being Yannic's standing deliverable.

### S2. J1's verdicts need careful interpretation; per-case evidence and coverage counts are incomplete

**Location:** `j1_job.sh:27-48`; `j1_driver.py:11`, `:127-149`; `selftest.sh:9-12`; `J2_PREREG.md:9`.

**Failure scenarios — reasoning:** a normal numerical FAIL intentionally exits the J1 shell with 0; PASS_FALLBACK does too. The queue's `--after-ok` tests **exit status**, not the text (`h200/remote_dev.sh:419-420`), so that alone cannot enforce the prerequisite “PASS rnx”. J2 does not read a J1 receipt. Neither FIFO order nor `--after-ok` is sufficient qualification for J2's pinned B.

A caught infrastructure/CUDA RuntimeError inside a case becomes ERROR and then FAIL rather than INVALID; a crash on one candidate plus a numerical failure on the other is aggregated as FAIL. PASS_FALLBACK is explicitly an rn result and does not establish anything successful about rnx. A cold prepare longer than the TASK's 300-second limit can still receive PASS; the time is deliberately recorded, not gated (`j1_driver.py:17-18`). Thus PASS is a scoped numerics/G1-G4 result, not a judge-budget, legality, serving or all-switch-state qualification.

The actual loop is **36 eager + 36 graph = 72 total**, not the 72 + 72 in the header/author's answer/fake fixture. It prints only `res[-1]` per shape. An eager failure followed by graph success is counted but its seed/shape/message is never printed or saved. The info JSON stores counts and aggregate reasons, not the individual results.

**MEASURED CPU:** timeout-stub tests of the unchanged shell produced: rnx timeout + rn PASS => PASS_FALLBACK, rc 0; rnx timeout + rn FAIL => FAIL, rc 0; both no-result failures => INVALID, rc 3. Full CPU-stub execution with one eager-only failure reported FAIL but omitted its unique message; one injected case exception gave 71 checks and FAIL. This confirms that ordinary failures are not directly converted to raw PASS rnx, but that result classes and queue completion are different things.

**Fix:** retain structured per-candidate/per-seed/per-mode results and distinguish numerical rejection from incomplete/error execution. Require the exact expected counts. Use an explicit J1 receipt/qualification wrapper for any J2 chain, requiring PASS for the same candidate hash; never infer it from queue `done`. Report prepare-budget qualification separately. Correct the doubled coverage claims.

### S3. J2 is not parametrized for unchanged rnx2 / WGS-only runs

**Location:** `j2_job.sh:13-17`, `:25`, `:36-39`; `J2_PREREG.md:7-17`, `:30-31`, `:38-44`.

**Failure scenario — reasoning:** supplying a new candidate path/hash via the environment does nothing: A, B, AA and pins are hardcoded assignments. Replacing rnx in place fails its md5 pin, correctly. Editing the file/pins requires editing/resealing the prereg too. A WGS-only layout may legitimately change RR/O1 applicability; the current universal “both RR ON” gate cannot encode that designed difference. A future rnx2-vs-rnx2w comparison also needs an A/A copy of the new A rather than the fixed board copy. No such future variant was reviewed here.

**Fix:** make one unchanged driver consume a sealed run manifest with A/B/AA paths and full hashes, per-side expected dispatch/state, output location and decision rule. Each variant/comparison gets its own preregistration/manifest hash and a fresh results directory. Parameterization must preserve hard pins and designed path differences; merely weakening the current grep is insufficient. Keep the title neutral until the candidate findings are actually resolved.

### S4. Timeouts are now proposed, but the full release/budget is not validated

**Location:** `j1_job.sh:9`, `:32`; `j2_job.sh:6`, `:52-53`, `:59-61`, `:91-93`; author's proposed queue lines in `dev/research/GROKBOT_answer_2026-10-31_1015_j1_j2_portable_jobs.md:40-44`.

**Failure scenario — reasoning:** the supplied 45m/150m queue budgets are reviewable improvements, but they are proposed lines, not a release spec I could validate. J2's serial child caps alone sum to **27,600 seconds = 460 minutes**: `2*1200 + 12*1500 + 4*1800`, excluding cache setup, analysis and unbounded nsys stats. The ~95–105-minute estimate is CLAIMED by the author, not measured here. Enough slow successful stages can exhaust the outer 150m before required profiling/finalization. Inner timeouts have no kill-after or signal cleanup. The actual runner applies the total timeout to the whole shell and escalates after ten seconds (`h200/remote_dev.sh:487-494`); that prevents a successful outer status on timeout, but does not supply the script's missing final INVALID receipt.

**Fix:** provide the actual exclusive-lane release specification, bound stages and termination grace consistently with the total budget, reserve analysis/profile time, and validate the release using the required check path. No release spec was supplied, so `release_batch.sh --check` was not run. I did not read or change any live queue state.

### S5. Test hooks can emit production-looking results without test mode

**Location:** `j1_driver.py:88-89`; `j1_job.sh:19-24`, `:31-32`; `j2_job.sh:24-25`, `:44-45`, `:87`.

**Failure scenario — reasoning:** inherited `J1_FAKE=pass` activates the fake driver even when J1_TEST is unset, and `J2_FAKE_DIR` bypasses GPU execution even when J2_TEST is unset. Real pins can still pass, and final verdicts have no synthetic-data marker. A forgotten test environment can therefore create a convincing production-looking PASS or speed claim.

**Fix:** reject fake hooks in production, require explicit test mode, and give every test result an unmistakable test-only tag that cannot satisfy a release gate. Extend selftest to assert exit status, a nonempty exact final verdict and the negative cases in this review; its current string checks alone cannot catch B1/B2.

### S6. J1's absolute output override does not contain its cold caches

**Location:** `j1_job.sh:16`, `:28-32`.

**Failure scenario — reasoning:** with `J1_OUT=/tmp/run`, `d` is absolute but each cache is set to `$PWD/$d/ext` (and analogous triton/sgl paths), while logs go to `/tmp/run/rnx`. This becomes a different repository-relative `.../tmp/run/...` location, outside the checked results directory; the empty-directory check no longer establishes empty caches there. The fake selftest cannot expose it because no JIT occurs.

**Fix:** normalize OUT to one absolute path before constructing children/cache paths, check directory creation errors, and use those normalized paths directly. Normal default relative-path execution does not have this concatenation defect.

## NIT

### N1. “FREE” is stronger than the statistical conclusion; the aggregate is not the board formula

**Location:** `J2_PREREG.md:37-40`; `j2_job.sh:80-83`; `problems/decode_layer/rebase/lab/merge_ab.py:30-31`; `problems/decode_layer/TASK.md:52`.

**Failure scenario — reasoning:** NOISE can mean an imprecise interval with meaningful cost still possible; COMPLIANCE_FREE suggests equivalence without an equivalence test. The chosen aggregate is abstat's weighted geometric mean of shape ratios, while the board first sums weighted sliding/full times within each load. Treating the former as the board's decode-step improvement would be incorrect.

**Fix:** label NOISE as inconclusive/within the decision band, keep raw B/A direction explicit, and label the preregistered aggregate as its own statistic. Add load-time-sum ratios if a board-equivalent effect is needed. The existing explicit B/A label is good.

## Previous eight blockers: item-by-item disposition

| Prior alygg77 blocker | J1 / J2 disposition |
| --- | --- |
| 1. Merger ignored block filenames | **Fixed in J2:** writes `block_1.json` through `block_6.json`, matching the merger. Exact raw manifest validation remains B5. J1 has no merger. |
| 2. Failures masked to exit 0 | **Repeated in J2, B1.** J1 deliberately returns 0 for completed FAIL; that is a completion convention requiring a separate prerequisite check, S2. |
| 3. Numerically invalid blocks accepted | **Partly fixed:** normal BAD log lines are rejected. JSON `ok`, shape/repetition/timing/identity integrity still unchecked and discarded at merge, B5. J1 uses real eager and graph checks, with scoped evidence gaps S2. |
| 4. Reusable results directory | **Fixed for normal sequential runs:** both refuse nonempty OUT before work; no results-directory deletion. Absolute J1 cache containment remains S6. This is not an atomic reservation against two simultaneous invocations. |
| 5. No sealed prereg/source pins | **Partly fixed:** J2 has an asserted sealed prereg plus main arm/scorer pins; J1 checks package MD5SUMS and candidates. Correctness dependencies/complete J1 contract remain B4, and the decision floor remains B2. |
| 6. No side-specific path gate | **Repeated in substance, B3:** combined early greps are present, but not final-state per-side gates before timing. |
| 7. No P4 clock receipt | **Fixed for clean J2 timing:** 100ms sampler plus checked P4 exit; INVALID and INSUFFICIENT rejected. J1 is explicitly numerics-only. Profiler/cleanup limitations remain B1/S1. |
| 8. No reviewable timeout | **Partly fixed:** proposed 45m and 150m queue lines now exist. Actual release/spec and full bounded envelope remain unvalidated, S4. |

## Checks that pass and evidence boundary

- **MEASURED CPU:** `bash -n` passed for all three shell scripts. `py_compile` passed for J1 driver, block driver, merger, abstat and local_check; all bytecode was written under a temporary directory and removed. No candidate was imported.
- **MEASURED CPU:** the supplied selftest exited 0, reporting all nine checks OK. It catches the tested RR/A/A-path/clock/late-build failures and nonempty J1 OUT. Its success does not clear B1/B2; its own successful example demonstrates B2.
- **Reasoning:** the clean block path is unprofiled event timing of CUDA-graph replays with a read-only 256MiB cold-L2 flush outside the interval and median empty-replay subtraction (`ab_block.py:56-75`, `:89-95`). It replays/synchronizes the capture before reference checking (`:26-38`, `:81-85`). No eager-versus-graph confusion was found in that clean timing path.
- **Reasoning:** J2 explicitly warm-loads A/B and A/AA in separate processes. It then uses six fresh processes per arm, three AB and three BA orders, interleaved AB-arm/A/A-arm blocks, with 30 alternating repetitions. This fixes important structure from the previous job; warm-up success still needs enforcement.
- **MEASURED CPU/source comparison:** A/A differs from board A only by its lab header, nine loader-call replacements and the extension-name-prefix wrapper (`ext_alygg77/stack10_aa.py:16781-16785`). It is separately loaded/prepared by the block driver. Runtime noise/path equivalence is still something the actual A/A must establish.
- **Reasoning:** J1's ordinary no-result crash/timeout is not directly promoted to PASS rnx; the parent requires both rc 0 and a result marker for that branch. PASS_FALLBACK is visibly tagged rn. The mixed outcomes and queue-status caveats are S2, not a claim that every crash becomes PASS.
- **Reasoning:** P4 examines busy SM/memory constancy and slowdown bits, with at least ten busy samples (`p4_validity.py:52-77`). J2 checks its exit. It does not request or pretend to validate a 1980MHz lock. The brief's current 1830MHz / failed startup clock gate is **supplied context, not independently measured**. Even a valid flat-1830 receipt supports only the stated relative comparison, not judge-comparable absolute timings.
- The numerics-only J1 header explicitly explains the no-nsys/no-clock choice. No bit-identity gate, ncu duration used as time, okc invocation or network install was found in these scripts.
- Extra CPU probes extracted unchanged gate functions, exercised the full J2 fake chain, injected CPU-only modules into the unchanged J1 driver and stubbed J1's timeout command. Their findings are recorded above; extra probe artifacts were temporary and removed. The supplied selftest retained its own `/tmp/pj_selftest.mCUt` directory. No stub GPU test, release check, live clock verification, numerical H200 check or timing was run.

**Operational conclusion:** preserve job 0761's evidence as a scoped cold/numerics observation and inspect its exact per-candidate outcome; this review cannot certify its actual result. Do not infer J2 eligibility from J1 queue completion, fallback success or early path strings. Repair the harness gates, seal the revised contracts, and re-review J2 before release. No box intervention or automatic retry was performed or requested by this report.

VERDICT: NEEDS FIX
