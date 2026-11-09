# M0e report-only job for patch 8c74d628, v2 (the fix round): preregistration (written 2026-11-09, `date -u` 15:55 UTC; NOT RUN)

**What this is.** v2 of the separate report-only job. It REPLACES the first packet,
serving/m0e_reportonly_20261109/, which stays sealed and unedited and must not be started:
- Sol's re-check of the first packet was FIX FIRST (serving/m0e_reportonly_20261109/REVIEW_sol.md, four blocking
  issues). Section 1 lists the fixes.
- The job is unchanged in what it observes (section 3): the decode-width rows, the companion SM90 GPU regression test,
  and the desk margins.
- Its timing, its caps and its 30-GPU-minute budget are unchanged (section 8).

It is REPORT ONLY, as before: no stage verdict, nothing here changes the main job's verdicts (serving/m0e_20261109_v16/
STAGES.log: stages 2b and 3 PASS). A FAIL or a finding goes to Yannic and the reviewers as written.

**Labels:** MEASURED = a named record or command. CLAIMED = an estimate or a design intent.

## 0. Decisions (verbatim as relayed by T3)

**Decision F** (serving/m0e_20261109_v16/PREREG_m0e.md, 12:36:36 UTC): "Decision (F): the main box job runs ONLY stages 2b
+ 3 on the final patch 8c74d628. The decode rows and the companion GPU test move to a separate, later, report-only job on
its own H200 start."

**The first packet's decisions.** Yannic decided via AskUserQuestion. T3 relayed it on 2026-11-09 and gave the time as
"~14:45 UTC". The message reached the builder at `date -u` 13:42 UTC, so the time is probably CET. It is recorded as
relayed:

> - build the separate report-only job from your plan (serving/m0e_20261109_v16/REPORT_ONLY_JOB_PLAN.md);
> - run it on its own H200 start once it is sealed and Sol's re-check finds nothing to fix;
> - spot < $3/GPU-h, numerics-only exemption.

His answers to the plan's four questions are all YES:

> 1. the cap is 30 GPU-min;
> 2. the margins report is a desk script in this packet, run on the PC from the main job's fetched results, with no box time;
> 3. a judge image without pytest is a finding only, and nothing gets installed;
> 4. the numerics-only exemption extends to this job.

**This fix round** (T3, 2026-11-09, received at about 15:21 UTC), as relayed:

> "The GO carries over under the standing rule: same patch, same conditions, 30 GPU-min cap. Record it as decided."

**DECIDED.** The GO carries over to this packet (v2) under the standing rule for FIX FIRST-fixed versions:
- the same patch, md5 8c74d628c594bf6cc44854312005b360;
- the same conditions: its own H200 start once it is sealed and Sol's re-check finds nothing to fix, spot strictly under
  $3/GPU-h, and the numerics-only exemption (no timing claim; no A/A arm, balanced order, P4 clock gate or nsys pass);
- the 30-GPU-minute cap.

T3 keeps the `DECISIONS.log` outside MD5SUMS and outside the sync list (section 7).

## 1. The fix round: Sol's four blocking issues, and what changed

Fail-first for each: tests/fail_first_v2.py, and REPORT.md section 2.

| # | Sol's finding (MEASURED in his review) | v2's fix | proven by |
|---|---|---|---|
| 1 | A TERM during the host tree build left the tree builder's foreground grandchild (`sleep 120`) running, while the cleanup said verified. Cleanup killed only the timeout leader; nothing checked host children. | **R6.** Every host child runs in its OWN session (`setsid`), recorded with its start time from the first command on; the traps are set before any command. The cleanup KILLs the running step's whole session at once. Then it sweeps EVERY recorded session from /proc: KILL, wait at most 5 s, verify empty (with a `sudo -n kill` fallback for a sudo-run docker client). A surviving process is a finding and cleanup is NOT verified (exit 6). The watchdog is stopped only after a verified cleanup, and its end is verified. The summary requires the sweep's receipt `host_sessions_main.txt` (still_running = 0) and `watchdog_final.txt = stopped`. | Sol's reproduction A1 (real GNU timeout): first packet BROKEN, v2 holds. Launcher scenarios T2, T2b, T3, X10 and check K9; mutants M12, M13. |
| 2 | Missing, empty or garbage pytest logs gave COMPLETE with no finding; the test whitelisted every `.log`. | A run's evidence requires its log: present, UTF-8, nonempty, "collected N items" once with N = the planned count, and pytest's final summary line as its LAST line (truncation is caught). Its counts must equal the JUnit's, and its per-case result lines must name exactly the planned cases with the JUnit's outcome. The exit code must be recorded and agree (0 = no failure or error, 1 = some; anything else is not a completed run). The decode step's process log must hold a `done` line for every item its stage record lists. The outcome lines must match the exit records. The summary's test whitelists only named files, each with a reason. | Sol's A2 cases. Fixtures L1-L9, D1-D3. Mutants M15, M16. |
| 3 | A malformed JUnit could report 141 passed: a wrong root, one case 141 times, or declared totals contradicting the cases. A short inventory was COMPLETE. | Strict JUnit:<br>• pytest's envelope (`<testsuites>` with exactly one `<testsuite>`, or a bare `<testsuite>`), well formed, no DTD;<br>• every case a direct child of the suite, with a classname and name, unique, at most one outcome, no unknown child;<br>• declared tests, failures, errors and skipped equal the cases' counts;<br>• the cases EXACTLY the planned inventory (`manifest/companion_inventory.json`: 141 GPU and 72 CPU node ids, derived by `tools/make_inventory.py` from the companion's sealed collection log `evidence/pytest_collect.log`, md5 e85a3b2e).<br>Anything else is INCOMPLETE. A fully recorded run with real failures stays COMPLETE with findings. | Sol's A3 cases. Fixtures J1-J9, Y16, Y16b. Mutants M17-M20. |
| 4 | `official/config.json` and `official/hf_quant_config.json` were read without checking their sealed md5s (PINNED_MANIFEST.json `small_official_files`). Drifted copies passed `check_pins` and reached the probe. | The probe reads each config's bytes ONCE, checks its md5 and size against PINNED_MANIFEST (whose own md5, 657f5e26..., is pinned in the probe and in PINS), and parses exactly those bytes; a mismatch refuses (the stage records CRASH; nothing is observed). Both configs are also in PINS.md5, so the launcher's start check and `check_pins` refuse drift. The stage record carries the verified md5s and the summary requires them. | Sol's A4 as two separate drift fixtures (eps 1e-8 to 0.125; group_size 16 to 17), PINNED_MANIFEST unchanged: first packet BROKEN, v2 refuses in check_pins (rc 1) and in the probe. Mutants M21, M21b, M22; fixture C1. |

**Unchanged and confirmed by Sol:** the 11 named dependency files are unused or neutralised (his review, notes). This
packet changes nothing about them.

## 2. Inputs (pinned; `tools/seal_ro.py` recomputes every relation)

Everything of the first packet's section 1 (the patch, the manifests, the companion's 8 test files and test/pytest.ini,
v12's guard, the external pins), plus:
- `serving/m0_20261104_realprobe/manifest/official/config.json` (961e27a1) and `hf_quant_config.json` (dd082323), in
  PINS, equal to PINNED_MANIFEST's sealed expectations;
- `manifest/companion_inventory.json` (the planned 141 + 72 node ids), equal to `tools/make_inventory.py --check`.

## 3. What it observes (unchanged)

**2.1 Decode-width rows** (box/ro_probe.py, its own container):
- for the 20 held-out Part B items, the FastMoe built without load-time checks;
- for T = 1 and T = 8, 32 runner calls per item, one per local expert;
- `block_stats` per expert and pooled, reported as values and as fractions of the MAIN bounds (0.130, 2.70e-3).

**2.2 The main job's t32 / t1024 margins:** a desk script on the PC, read only, no box time (section 9).

**2.3 The companion SM90 GPU regression test** (its own container):
- GPU_RUN.md's CPU files (72 cases), then its GPU file (141 cases, cold builds);
- a missing pytest is a finding only, and nothing is installed.

## 4. The tree (unchanged)

box/ro_tree.sh, one tree for both steps:
- the main job's launcher steps, then the patch;
- then the companion's test files, md5-verified;
- both containers mount it read only.

## 5. Isolation and supervision

Unchanged from the first packet, with one rule added:

| rule | what it says |
|---|---|
| R1 | Every external command is bounded by an absolute deadline. |
| R2 | The cleanup and summary (200 s) are reserved first; the companion's 455 s are reserved before the decode step; each teardown sits inside its window. |
| R3 | A step that cannot fit is not started. |
| R4 | Only this job's own scratch, tree and containers are deleted, by recorded name. |
| R5 | A TERM goes straight to the cleanup. |
| **R6 (new)** | **Every host child runs in its own recorded session, and the cleanup kills it and verifies it gone (section 1, #1).** |

**The decode container's mounts** are this packet and the realprobe dir (read only), its record dir, the fetch state, the
tree and the scratch: never the repo root. Nothing is shared with the main job's results, scratch, containers or ops
dirs.

**The cleanup at every cap** takes 188 s, inside the 200-s reserve. That is 177 s as before, plus the session sweep
(8 s) and the watchdog's verified stop (3 s).

## 6. The report (box/ro_summary.py; no verdict)

**COMPLETE** means:
- every planned observation ran to its end and left complete, consistent records (section 1, #2 and #3, for the
  companion's runs);
- the cleanup was verified, which includes the host-session sweep and the watchdog's stop.

**INCOMPLETE** is anything else.

Findings are listed in both cases. Exit codes are unchanged: 0 COMPLETE, 3 INCOMPLETE, 2 refused, 6 cleanup not
verified, 143 signal.

## 7. Operator side (unchanged)

- `box/operator/session.py`: the main job's v16 session with the same 14 substitutions as the first packet's, for this
  packet's paths. See SESSION_DIFF.md, and tests/test_operator_ro.py O1.
- The same stop plan (BOX_HARD_END 1170; ceiling S+1770 = 29.5 min).
- The same price gate, fuse, HOLD_START handling, locks and idle-flag release.
- `tools/prepare_ops.py`'s permission and path checks.

**The box names are the first packet's** (ops `m0e_ro_ops_<UTC>`, results `m0e_ro_<UTC>_<id>`, containers
`m0e_ro_dec_*` / `m0e_ro_comp_*`, fuse `m0e-ro-stop-<stamp>`). Only one of the two packets may ever start: this one.

## 8. Budget against the 30-GPU-minute cap (unchanged; durations CLAIMED, bases MEASURED)

| row | GPU-min | $ at the $3 ceiling |
|---|---|---|
| expected: S to launch 104 s + launcher 455-650 s + launcher end to STOPPED 32 s | **9.85 to 13.10** | 0.49 to 0.66 |
| every launcher step at its cap (the launcher ends at S+1170) + 32 s | 20.03 | 1.00 |
| bounded rows a-e | 21.58 / 23.73 / 24.48 / 27.00 / 28.00 | 1.08 to 1.40 |
| arithmetic ceiling (the session's last local command) | **29.50** | 1.48 |

**Bases (MEASURED)** are the main job's:
- S to launch: 104 s;
- launcher end to STOPPED: 32 s (h200/results/m0e_ops_20261109T130658Z/events.jsonl);
- the SC6 build 53.5 s; the fetch 62.1 s; Part B 1.3 s per item.

The v2 additions cost under a second in the expected case (CLAIMED). The sweep's 5-s wait only applies to processes that
are still alive, and the evidence checks run in the summary.

## 9. Gates before the start

1. Sealed: SEAL.json, and `tools/seal_ro.py --check` OK.
2. **Sol's re-check of THIS packet (v2) finds nothing to fix.** That is the carried-over condition.
3. T3's operator preparation, `tools/prepare_ops.py`, which refuses on any failed check. Then T3 sets `earliest_utc`.
4. The session's own gates:
   - the VM STOPPED, and the timers inactive and disabled, twice;
   - pins and sync hashes twice;
   - the 1-h start rate;
   - the price strictly under $3/GPU-h, at most 20 s before the start;
   - the fuse armed and read back.

## 10. Desk margins (MEASURED; recomputed by this packet's desk/margins.py)

| run | clean max bias / bound | clean max excess / bound | smallest defect / bound | defects below bound |
|---|---|---|---|---|
| t32 | 0.270 (L17.r5) | 0.088 (L17.r5) | 3.58x (L17.r0, Q-expert) | 0 of 100 |
| t1024 | 0.607 (L24.r5) | 0.130 (L52.r7) | 3.38x (L17.r2, Q-expert) | 0 of 100 |
