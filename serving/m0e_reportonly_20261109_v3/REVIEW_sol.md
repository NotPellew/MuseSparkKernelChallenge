FIX FIRST

Independent narrow correctness re-check. Written after `date -u` returned **Mon Nov 9 18:35:06 UTC 2026**. Patch `8c74d628c594bf6cc44854312005b360` is unchanged. Source references below are relative to this packet unless otherwise stated.

**MEASURED scope:** tests ran on private copies in dev-job `20261109T182205-sol-reportonly-v3-review-98487be149ac`. No GPU, VM, vmctl, okc, external network, credentials, Git mutation or production-test modification. This review is the only repository file written. The session is finished: `session_open=false`, `scratch_removed=true`. The copied repository occupied 129 MiB. Recorded starts of the summary and publication suites had 16,799,680 and at least 10,485,760 KiB MemAvailable, respectively. No compiler or model run was started.

`ART` means `/home/yannic/.local/state/dev-job/jobs/20261109T182205-sol-reportonly-v3-review-98487be149ac/artifacts/`. Scripts and receipts are retained there. MEASURED means source, CPU execution or retained-file verification; CLAIMED identifies implications for the unrun VM.

## Blocking issues

### 1. Host processes started after the “final” sweep can survive a COMPLETE publication and watchdog disarm.

**MEASURED source:** `box/ro_lib.sh:391` sweeps and snapshots the host sessions. It subsequently starts the summary's host Docker client at `:404-406` and further host Docker clients through `:408`. Those are recorded in `host_sessions.live.txt` by `:89-96`, but are never swept. A successful `timeout` invocation does not terminate a command's remaining descendants. The summary reads the earlier snapshot and sweep only (`box/ro_summary.py:597-654`); it does not reconcile them against the later live ledger. `ro_disarm` then stops the watchdog and publishes at `box/ro_lib.sh:419-438`.

**MEASURED reproduction:** `ART/post_sweep_child.py` runs the unchanged `ro_cleanup`, session helpers and GNU timeout. Its Docker stand-in executes the real provisional summary, then leaves one owned, real `sleep 120` child of the **host client**, with its descriptors redirected, before returning the summary's exit code. The container-state stand-in reports absence. The no-child control and injected-child case both publish **COMPLETE / zero findings / cleanup_verified=1 / .cleanup_done**, with the watchdog-stop stand-in called. In the injected case the host child remains alive. Its client session appears in the live ledger and is absent from the swept ledger. Receipt: `ART/post_sweep_child.json:13-22`; the control is at `:2-11`. The driver KILLs its child afterward.

This is a **fault-injection/control-flow result**, not a claim that the real Docker client normally creates such a child. It exercises the remaining host supervision boundary, outside the new summary container. The supplied adapted v2 “late survivor” test does not cover this: its Python wrapper is no longer called on v3 (`tests/fail_first_v3.py:111-169`), and its passing receipt has `child_alive=false`.

**Why blocking / CLAIMED:** a host process owned by this job can remain after the launcher has published verified completion and surrendered its watchdog. Container absence cannot certify host-client descendants.

**Smallest fix:** perform and gate a bounded host-session verification after the last host Docker call, before disarming/publishing; cover every session appended after the earlier snapshot. Alternatively, make each post-sweep host command verify/terminate its whole session before returning. Include the resulting final coverage in readback, and retain the watchdog/INCOMPLETE state on failure. Add this host-client-child fixture alongside the in-container-child fixture.

### 2. Contradictory container evidence is silently accepted; other missing or malformed required evidence still permits COMPLETE.

**MEASURED source:**

- `box/ro_summary.py:678-687` ignores malformed container-final rows and loads valid rows into a dictionary: a later duplicate overwrites an earlier contradictory state.
- The decode and companion container names are checked only against name patterns (`:393-394`, `:514-516`), without matching them to `batch_env.txt` and the cleanup inventory. A different valid name therefore describes an unverified container without a finding.
- Missing/malformed decode container evidence and missing fetch evidence can add findings without clearing decode completeness (`:387-394`, `:424-427`, `:492-494`). Companion final-state evidence similarly adds a finding without clearing completeness (`:506-507`).
- Setup patch/image findings (`:566-569`) do not enter the overall completeness condition at `:716-717`; only `tree_rc` does.

**MEASURED reproductions:** use the unchanged `tests/test_summary.py:74` complete fixture on separate copies, then call its `summarize` helper:

1. Replace `containers_final.txt` with:
   ```text
   m0e_ro_dec_1_2 PRESENT_OR_UNKNOWN
   m0e_ro_dec_1_2 absent
   m0e_ro_comp_1_3 absent
   garbage
   ```
   Result: **exit 0 / COMPLETE / zero findings / cleanup verified**. Receipt: `ART/independent_summary.json:63-68`.
2. Change only `10_decode/container_name.txt` to `m0e_ro_dec_999_999`, or only the companion name to `m0e_ro_comp_999_999`. Leave the cleanup inventory naming the original containers. Both give **exit 0 / COMPLETE / zero findings**, still reporting **141 GPU passes**. Receipt: `ART/additional_summary.json`.
3. Delete the decode name, decode final state, companion final state or fetch-state file; alternatively write garbage to the decode final state or patch md5. Each still returns **exit 0 / COMPLETE**, now with a finding. Receipts: `ART/independent_summary.json:12-61`.

The mutation suite passes because its acceptance condition is a change in **status OR findings** (`tests/test_summary.py:441-447`), not enforcement of INCOMPLETE for every missing/malformed required record. It also does not exercise the valid-name substitution or contradictory duplicate-row examples above.

**Passed-count qualification — MEASURED:** a garbage GPU log correctly gives INCOMPLETE, but the Markdown still prints the XML's “141 passed” alongside evidence problems (`box/ro_summary.py:756-762`; `ART/bad_gpu_log/rendered_excerpt.txt`). That is a raw JUnit count, not a fully reconciled earned-pass count.

**Why blocking:** COMPLETE and verified cleanup are accepted from mutually inconsistent supervision records, including an unchecked container identity, with no finding in the strongest cases.

**Smallest fix:** strictly parse the entire container-final record, reject malformed/duplicate rows, and reconcile each step's container identity with the environment and cleanup evidence. Track required-evidence validity separately from observation findings, and require all validity flags for COMPLETE. Preserve COMPLETE for fully recorded numerical/test failures as intended. Gate earned-pass counts on valid run evidence, or explicitly label unreconciled counts as unvalidated XML claims.

### 3. The operator timeout kills only its direct child; the independent fuse has no hard kill escalation.

**MEASURED source:** `box/operator/session.py:23-31` uses `subprocess.run(..., timeout=...)` without a new session/process-group cleanup. Its actual stop/status calls run `bash h200/vmctl.sh` (`:38`, `:162-164`); that shell starts further processes. Timing out the shell does not end its descendants. The generated independent fuse at `:221` uses bare `timeout 180 bash ... stop` and `timeout 60 bash ... status`, without `--kill-after` or a KILL signal. GNU timeout can therefore wait indefinitely after TERM. No service-level runtime bound is supplied at `:224`.

**MEASURED reproduction:** `ART/process_boundaries.py` AST-extracts and executes the unchanged `cmd` function with an owned shell/helper stand-in, not vmctl. The command returns **124 after 0.3007 s**, while its real Python child is still alive. Separately, the fuse's exact timeout form, scaled to **0.3 s**, remains running after **1.0 s** when its owned command ignores TERM. Both are ordinary real-process/coreutils tests, with no network or privileges. Receipt: `ART/process_boundaries.json:2-22`. The driver KILLs all of its surviving processes afterward.

**Why blocking / CLAIMED:** a timed-out control command can continue past its assigned end and overlap the next stop attempt or fuse. A wedged fuse command can prevent its later status call and outlive the declared control-plane ceiling. The stop-plan arithmetic/28 green fixtures assume callbacks actually end within their passed timeout; they do not establish this property of the real command wrapper. This issue is inherited from the v16 operator, but is within this packet's explicit stop/budget review scope.

**Smallest fix:** supervise an owned process group/cgroup for each operator command and terminate/verify all descendants on timeout, within the same absolute end. Give the fuse hard KILL escalation inside its existing total allowances (not additional time after them), and bound its full service lifetime. Add a real shell/grandchild timeout test and a TERM-ignoring fuse test.

## Notes and answers to the remaining questions

**The three v2 findings — MEASURED:** the seven supplied reproductions hold **7/7 on v3**, with the unchanged COMPLETE control passing, and hold **0/7 on v2**, with its control still passing. The expired-end sweep returns in **0.01 s**. The decode done-list/log bypass is closed. The original bad-ledger/sweep cases are closed. The literal prior late-summary-child path is removed by the container, but the broader final-supervision claim is not closed: issue 1. The per-PID sudo fallback is removed; the broader all-path deadline claim is not established: issue 3 and the audit below. Earlier v1 cases also hold **11/11**, with **2/2 controls** passing. Receipts: `ART/v2_repros_v3.log`, `v2_repros_v2.log`, `v1_repros_v3.log`.

**Cleanup margin — MEASURED counterexample; separate from the blockers:** the 137-second worst case and **2.12x** margin at `PREREG.md:176-188` are not bounds of these bytes. The sweep is passed the fixed `HARD_END-56` (`box/ro_lib.sh:347-349,391`); its wait at `:181` can consume all time until that end, rather than ten seconds from entry. The watchdog wait at `:421-423` likewise waits to a fixed phase end, not three seconds from entry.

`ART/cleanup_margin.py` sources the real cleanup/sweep, injects one owned survivor and models sleeping by advancing a fake clock. Cleanup starts at fake epoch **1110**, with **HARD_END=1400** (the full **290-s** reserve); the sweep's end is **1344**. It withholds publication correctly but returns at **1343**, consuming **233 fake seconds**, refuting **137**. Receipt: `ART/cleanup_margin.json`. No real 233-second wait occurred; the driver removes its real survivor. This stays within the reserve and is **not** a measured whole-job overrun. The intended phase envelope from CLEAN_AT to CL_JOB_END is **270 s**, leaving **20 s**: approximately **1.07x**, conditional on the unbounded work below completing. Either clip each phase's actual wait to its stated duration as well as its absolute end, or correct the worst-case/margin accounting. The Z1 all-command-cap scenario does not cover this slow-survivor wait.

**Single-deadline audit — MEASURED source:** the design is not universal even beyond issue 3. The host /proc scan and per-session processing have no shared deadline inside their scans (`box/ro_lib.sh:65-79,167-187`). Builtin record reads/copies/writes and publication have no timed wrapper (`:55-56,434-437`), and publication happens after watchdog disarm. The launcher retains fresh five-second setup timeouts and untimed date/hostname/cat/I/O calls (`box/run_ro.sh:47-48,72-73,116,124,143`). Its detached outer safety timeout ends at **HARD_END+30**, not HARD_END (`box/detached.sh:22-24`). Operator `utc()` starts an untimed date command (`box/operator/session.py:18`), and final-fetch local hashing/file movement is outside the remote-command deadlines (`:83-95`). The host sampler's final sleep can cross its own end (`box/operator/host_memory.sh:4-11`). These are source audit limits; I did not turn arbitrary filesystem stalls or process-table scale into additional blocking findings.

The fetcher's HTTP calls/thread joins are not independently clipped to its logical fetch deadline, but its launcher-owned session has an outer TERM plus KILL timeout (`box/ro_lib.sh:213-226`) and cleanup/session sweep (`:230-240`). In-container commands similarly have their step timeout plus container teardown. These are useful containment layers; they do not establish the operator/fuse guarantees in issue 3.

**The 139 allowances — MEASURED:** independently enumerated all accepted mutations against the copied current summary; all **139** and their individual labels are in `ART/allowance_audit.json`. Their limited rationales remain defensible:

| Accepted category | Count | Qualification |
|---|---:|---|
| Scaled decode statistics | 32 | Observations change; an in-bound change need not add a finding. |
| Signed negative bias | 12 | Signed observation. |
| Positive numerical duration/time/size | 6 | Diagnostic, not budget certification. |
| Timestamp strings | 4 | Labels, not timing qualification. |
| Build defines | 22 | Includes structural mutations; diagnostic only. Does not validate compiler flags. |
| Fetch fields other than status | 35 | Includes structural mutations; diagnostics. Item observations have separate records. |
| Text durations/caps | 21 | No runtime or budget certification follows. |
| Nonempty pytest version text | 1 | Version label; probe exit and run evidence are separate. |
| Late-signal record | 3 | Cannot certify absence of a signal. |
| Scratch-removal text | 3 | Redundant with the matching receipt's scratch-absence claim. |

Their justification does not fix issues 1-2: the overall mutation strategy also needs multi-record consistency and stricter completeness assertions.

**Other executed checks — MEASURED:** copied summary **88/88**, including **1,192 mutations / 1,053 changed / 139 allowed / zero crashes / zero unwhitelisted unchanged**; deadlines **15/15**; operator **47/47**; stop plan **28/28**. M23 and M24 are caught, each with its real-code scenario passing (**11/11** checks each). These coexist with the new counterexamples. I did not rerun the full 334-check launcher suite, all remaining mutants, the full idle-guard suite or the CPU probe dry run.

An initial operator run was **46/47** because my managed shell's restrictive umask changed a permissions fixture. A seal check then found bytecode generated by my first fixture import. These were copy/setup errors: rerunning with umask 022 and inherited PYTHONDONTWRITEBYTECODE, after removing only my copied bytecode, gives **47/47** and **SEAL CHECK OK**. No expectation or test source was changed. Logs: `ART/operator.log`, `operator_rerun.log`, `seal.log`, `seal_rerun.log`.

**Seals/main results — MEASURED live read-only verification:** `ART/live_final_seals.json` records all checks below, including the required root-relative PINS and packet-relative MD5SUMS checks. Every check exits **0**.

| Packet | PREREG md5 | PINS md5 | MD5SUMS md5 | Verified entries, pins / files |
|---|---|---|---|---|
| v3 | 46a963f1b03da07eaebad0c97658be9b | 1cd071e2fa8c3c06d71dbe4702449df3 | 6db2223039751f75962356dc7fc803bf | 46 / 57 |
| v2 | 401af2520c7129780b2a056288ce3838 | bc4c5c0de6110fb51b709dcb4572b6d6 | 2176ec55c2526e1a06ee36eeb0afb1d1 | 43 / 52 |
| v1 | b383537c1e9d8b72a9ff5617129f989b | 0bd644d48804f288dc2786ca6c366d8a | 3330b229cc076273bc0068acfae56f69 | 40 / 48 |
| v16 | d7eb8e2320302a198e324ac53503b805 | 21a7e352b67796e80e12f47b5fbc2aad | d5d155e1bfc41c862d1add51d4cc367e | 39 / 51 |

All **118 main-job result files** match both before/after inventories from **both v2 and v3**. The copied complete seal checker passes, including companion/offline seals and input relations.

**Outside-job scope — MEASURED source:** no new path to overwrite main-job result files was demonstrated. Container mounts and tree/scratch deletion target this job's paths. This is not literally “no outside-job writes”: setup may chown shared `h200/results` and `.gpu.lock` (`box/run_ro.sh:101-102`), opens that lock (`:134`), and the established operator/idle-guard protocol writes shared HOLD_START, start-attempt/log state and its identity-bound idle flag. Those are existing infrastructure operations. Issue 1 prevents certifying that no owned box-side host process remains.

**Could not verify:** physical H200/real-weight arithmetic, the actual GPU cases, judge-image pytest formats/dependencies, cold builds, real Docker/sudo fault behavior, HTTP fetching, SSH/cloud/fuse execution, physical shutdown, price/exclusivity/start-rate state or billed GPU minutes. Expected **9.85-13.10 GPU-min** remains CLAIMED; **29.50 min** is stop-plan arithmetic, not a proven hard runtime/billing ceiling for this implementation. No live operator session ran.

