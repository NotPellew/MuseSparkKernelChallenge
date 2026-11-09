FIX FIRST

Independent narrow correctness re-check under decisions A–E and the report-only contract. Written after `date -u` returned **Mon Nov 9 12:23:28 UTC 2026**.

**MEASURED scope:** source inspection and CPU tests on scratch copies, no GPU, compiler, VM, vmctl, okc, external network or Git mutation. This is the only repository file written. No test expectation was weakened. Both reusable managed sessions finished successfully; their records have `session_open: false` and their scratch directories are absent. The final archive control also completed in a one-shot managed job which removed its scratch.

Evidence directories:

- `ART1`: `/home/yannic/.local/state/dev-job/jobs/20261109T120559-m0e-v15-sol-review-69105ef56786/artifacts/`
- `ART2`: `/home/yannic/.local/state/dev-job/jobs/20261109T121522-m0e-v15-sol-fault-checks-6b399ab620cd/artifacts/`
- `ART3`: `/home/yannic/.local/state/dev-job/jobs/20261109T122610-m0e-v15-sol-archive-success-cont-d4d5eb079218/artifacts/`

Source references below are relative to this v15 directory. **MEASURED** means observed source/CPU/retained-record evidence; **CLAIMED** identifies the runtime implication or an unmeasured duration. Fault reproductions use external command stubs and a file clock, not actual disk exhaustion or GPU faults. They require no other writer in `~/okc_dev`.

**Blocking issues**

**1. An unsuccessful optional inventory check can delete correct verdict inputs; an unsuccessful restore then changes PASS to INCOMPLETE.**

**MEASURED source:** `box/report_only.sh:90` does not check the post-decode inventory command's exit status. A timeout, read error, or failed output write is consequently treated as changed inputs by `:91-93`. The recovery at `:95` recursively deletes every archived input before attempting extraction. If extraction fails or times out, `:99` only records a report-only finding, and `:101` deletes the backup anyway. Returning 0 does not undo the loss of mandatory records. The normal scorer then reads those missing inputs (`box/m0e_score.py:594-603`).

**MEASURED reproduction:** `ART3/independent_archive.py` sources the copied production `decode_report_only`, uses a passing stage-3 fixture, and supplies a successful decode stand-in that writes **nothing** to any verdict input. Three cases execute the real archive/list/remove/restore path:

- Control: **27 files before and after, byte-identical, PASS / exit 0**.
- Make only the post-decode inventory command return **137** without its listing: the function needlessly restores the unchanged inputs, but this control still passes when extraction succeeds.
- Keep that inventory timeout and make `tar -xf` return **2**, modeling a continuing restore I/O failure: **27 files become 0**, the shell function still returns **0**, and the real scorer writes **INCOMPLETE / exit 3**. It reports missing fetch state, warm-up and Part B records, and identity pins.

Receipt: `ART3/independent_archive.json:2-43` (the supervised decode exit is **0 in all three cases**); injection and exact production invocation: `ART3/archive_fault.sh` and `ART3/independent_archive.py`. The earlier ART2 version used a stand-in that GNU timeout could not execute; it is superseded by this successful-launch control, whose results reproduce the same input loss. Reproduce in a fresh managed copy with `python3 -I -B <retained independent_archive.py>` and its `DEV_JOB_SCRATCH/repo` layout. The stubbed read timeout and extraction failure are explicit in the retained script; neither mutates an input before the production recovery deletes it.

**Why blocking / CLAIMED:** slow or failing I/O in report-only safeguarding can make a correct run fail and destroy its verdict/fetch records, within E. This is not merely an inaccurate report about a failed optional process.

**Smallest fix:** distinguish an incomplete inventory check from a completed comparison that found changes. On verification error, leave the original inputs intact and report the check failure. Never delete the authoritative inputs before a replacement has been extracted and verified successfully; retain the backup on any recovery failure. Prefer making the decode process's verdict-input mounts read-only, with only `25_decode/` writable, so optional recovery cannot become the writer of authoritative records. Add the failed-inventory/failed-extraction control without changing numerical expectations.

**2. The optional steps do not have the claimed whole-step deadlines: unbounded setup can consume cleanup time, and the companion tree cap uses time measured before that setup.**

**MEASURED source:** `decode_report_only` runs an unbounded `mkdir` at `box/report_only.sh:59`, before checking spare time at `:63-67`. Its `mktemp` and comparisons are also outside an enclosing timeout (`:71,91,97`). Thus summing the individual timeout caps at `:54-56` does not bound the whole function, including the path which skips decode. It runs before mandatory cleanup (`box/run_m0e.sh:382-387`; `box/flow.sh:23-24`).

The companion reads `left` at `box/report_only.sh:128`, then runs an unbounded `mktemp` at `:133`, and computes the tree timeout from that **old** `left` at `:134-138`. The tree subprocess itself is supervised, but its timeout can already extend beyond the absolute deadline. The subsequent `install` and hash commands at `:146-152`, and eligibility at `:208`, also lack an enclosing timeout. Main cleanup has already disabled the watchdog (`box/run_m0e.sh:410-413`).

**MEASURED reproduction:** `ART2/independent_reserve_extended.py` extends the supplied file-clock reproduction, retaining the production report-only functions, pinned `rp_lib.sh`, production cleanup and real scorers. It adds only a slow-success setup-command stand-in:

- With **HARD_END=1000**, entry **850**, and ordinary setup, decode skips; cleanup ends at **860**, verified, scratch removed, **PASS / exit 0**.
- Charge **150 seconds** to the optional `mkdir`, then let it succeed. The spare-time check finally skips decode at **1000**. Cleanup ends at **1001**, unverified, scratch remains, and scoring gives **INCOMPLETE / exit 3**.
- Companion case: mandatory work/cleanup finish at **790**, **PASS / exit 0**. Charge **150 seconds** to its `mktemp`; the clock reaches **940**. Its tree still receives the stale **90-second** cap and ends at **1030**, past both its **910** body deadline and **1000** HARD_END. The already-written numerical summary remains PASS.

Receipts: `ART2/independent_reserve_extended.log:1-3` and `ART2/independent_reserve_extended.json`; runnable wrapper: `ART2/reserve_fault.sh`. The pre-cleanup case also has its original receipt in `ART2/independent_reserve.json:2-24`. These are host control-flow models without a live watchdog; they do not measure filesystem latency or cloud shutdown. An independent watchdog abort would not establish successful mandatory scoring.

**Why blocking / CLAIMED:** optional I/O can still spend mandatory cleanup/scoring time, and the companion's advertised local deadline is not enforced over its setup. Neither reproduction requires changing a numerical result or another program writing in the job directory. The PC stop plan's independent deadlines are unchanged; this finding does **not** claim an observed 90-GPU-minute overrun.

**Smallest fix:** supervise the entire optional worker, including directory creation, temporary-file creation, comparisons, copies and receipt I/O, against an absolute deadline outside the mandatory parent flow. Check available time before optional filesystem work, recompute caps after any setup, and skip promptly when it cannot fit. Keep timeout/recovery from deleting authoritative inputs (issue 1). Add the slow setup cases to R1/R3; the current fixtures charge only the already-timed subprocesses.

**Notes and answers**

**Original v14 reproductions — MEASURED closed, broader isolation still blocked above.** The fresh supplied isolation suite passes **8/8** on v15 (`ART1/test_report_only_isolation.log`). The same suite on copied v14 passes **4/8**, failing precisely D1 crash, D2 hang, D3 sticky-error model and R1 snapshot reserve (`ART2/failfirst_isolation_v14.log:1-9`). In v15, Part B saves all **20** items and retains PASS with identical summaries under those decode injections. `part_b_item` has no decode call (`box/m0e_probe.py:514-538`), and the separate stage writes its own records (`:541-595`). Its launcher call follows Part B's saved exit and stopped fetcher (`box/run_m0e.sh:377-385,398-404`). The old snapshot is absent from `flow.sh`; the companion tree is built after cleanup and both verdicts. Those exact fixes work, but do not close issues 1 and 2.

**Reserve and tight schedule — MEASURED source/retained evidence; forecasts CLAIMED.** Part B's nominal cap remains **420 s**, margin **25 s**, with the same `cap_for` and stage-3 **min(start + 960 s, HARD_END)** calculation (`box/run_m0e.sh:330-333,377,390-399`; pinned `../m0_20261104_realprobe/box/rp_lib.sh:37-42`). This matches v12/v13; report-only work runs afterward. The **942/960 s** forecast does not reduce Part B's own allowance. It remains a forecast, not a measurement of v15.

The **360 s** reserve correctly sums the listed cleanup caps (**245 s**), final scorer caps (**90 s**) and an assumed **25 s** for short operations (`box/report_only.sh:31-40`; cleanup `box/run_m0e.sh:170-203`; final scorers `:421-424`). Retained v12 records show Part B ended at **21:59:49 UTC**, verified cleanup and launcher completion at **21:59:53 UTC**: approximately **4 s** for the observed cleanup/scoring tail (repository-root `h200/results/m0e_20261108T210612Z/raw_results/20_part_b/run/stage_part_b.json:1`, `cleanup_receipt.json:1`; `h200/results/m0e_ops_20261108T210612Z/poll_1794175201.attempt1.stdout:1-5`). This is ample measured headroom for that run, not a bound on slow I/O. Issue 2 invalidates the unconditional whole-step reserve claim.

**Strict producer/scorer records — MEASURED source/CPU.** `load` and `load_items` are AST-identical to v13 (`ART2/source_audit.json`); Part B's strict schema requires both `main` and `t32` clean/defect records and no decode field (`box/m0e_score.py:176-189,461-492`). The changed producer writes those fields (`box/m0e_probe.py:521-529`). The CPU producer dry run catches **10/10** defects and passes mixed/self-test/decode controls; its actual generated records pass **11/11** schema controls (`ART1/dryrun_probe_cpu.log`, `schema_vs_dryrun.log`). The complete GPU admission/meter/envelope path is not established by these CPU stand-ins.

The fresh full mutation sweep gives stage 3 **84,370** mutations, **73,963** not PASS, **10,407** justified PASS; stage 2b **7,112**, **6,898** not PASS, **214** justified PASS; **zero unexpected PASS and zero crashes**. All **10,043** report-only mutations preserve PASS and byte-identical `summary.json` (`ART1/mutation_scorers.log:3-6`, `mutations.json`). Moving the whitelist from item fields to `25_decode/*` is justified for stored report data: the verdict is computed before `write_report_only` (`box/m0e_score.py:593-605`), and neither verdict reads companion records. The **9,911** decode and **132** companion whitelist survivors test stored-data isolation, not the shell execution/recovery paths in the blockers (`tests/mutation_scorers.py:128-145`).

**Companion, fetch and stop plan — MEASURED source/stubs.** The companion's own tree build verifies the exact base inventory, applies the sealed patch and verifies its tree manifest (`box/companion_tree.sh:14-28`). Fresh companion tests pass **51/51**, including real copied-tree construction and stubbed container failure/timeout/signal paths (`ART1/test_companion.log`). They preserve existing verdict files. The companion has only its own output directory writable in its container (`box/report_only.sh:157-159`). Its failed container-removal case remains a report-only cleanup finding, not proof that the GPU is idle.

The operator session, stop plan, idle guard, detached launcher and preflight equal v12 after packet-path normalization (`ART2/source_audit.json`); stop controls pass **27/27**. The independent stop/fuse offsets and budget arithmetic are not changed by v15 (`box/operator/stop_plan.py:22-34`). No physical stop or billed duration was measured. Fetch is stopped before decode, but its saved records are exposed to issue 1's destructive recovery.

**Other fresh controls and seals — MEASURED.** CPU fixtures **91/91**; scorer **146/146**; stage 2b **112/112**; arm **14/14**; flow **33/33**; idle guard **105/105**; operator paths **22/22**. Logs are in ART1, with the completed CPU/idle/operator reruns in ART2. Initial scratch invocations lacked `check_patch.py` or historical idle-script inputs; after copying these read-only supporting files, affected suites passed without editing expectations.

Fail-first scorer controls return v14 **130/146**, v13 **43/146**. The deliberately broken F15a scorer returns **144/146**, failing exactly Z8/Z15 because it incorrectly makes the report-only decode exit affect the verdict (`ART2/failfirst_F15a.log:412,465`). Seal negative controls pass **17/17** (`ART2/seal_nc.log`). These failures are contract violations, not missing-input crashes.

All requested v2–v15 PINS and MD5SUMS verify on copies: **28 manifest checks / 1,270 entries / zero mismatches** (`ART2/all_seals.json`). The copied seal tool succeeds and regenerates exactly PREREG **153e54c5291ca121375911e2e5062fa4**, PINS **b674e9aeae4ef7fd4177099a84853696**, MD5SUMS **841c3bbf4771634cdd4493210522fce7** (`ART2/seal_v15.log:2-4`). The original v15 PINS were also checked from the repository root, MD5SUMS from inside v15; all match. The patch remains **8c74d628c594bf6cc44854312005b360**.

Fresh `prove_device_code` returns **IDENTICAL**, CUDA SHA256 **b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9**, with pinned extension identities/build arguments (`ART1/prove_device_code.log:3`, `device_code_proof.json`). Both old-tree controls return **DIFFERENT / exit 1** for identity differences (`ART2/identity_v12.log`, `identity_v13.log`). This rechecks assembled source/build inputs and retained compiler receipts; no compiler or GPU was run.

**Could not verify / CLAIMED live facts:** real H200 arithmetic, real-weight admission for these exact bytes, sticky-device faults/races, GPU activity after a killed process or failed container removal, actual Docker kill/removal behavior, companion pytest/import behavior in the judge image, actual slow-I/O/full-disk timings, v15 stage durations, final operator preparation, live VM/idle-script/clock state and E's live premise, fetch/SSH timing, spot price, physical shutdown or billed GPU minutes. No live organizer rules were fetched under the network prohibition. This is a source/CPU harness review, not a stage-2b/3 qualification pass.
