# M0e report-only job for patch 8c74d628, v3 (the second fix round): preregistration (written 2026-11-09, `date -u` 17:50 UTC; NOT RUN)

**What this is.** v3 of the separate report-only job. It REPLACES v1 (serving/m0e_reportonly_20261109/) and v2
(serving/m0e_reportonly_20261109_v2/). Both stay sealed and unedited, and neither may be started.
- Sol's re-check of v2 was FIX FIRST again (serving/m0e_reportonly_20261109_v2/REVIEW_sol.md, three blocking issues).
- This round fixes them **structurally** (section 1): one absolute end per phase (rule D), one container per step
  (rule C), and publication last (rule P).
- What it observes is unchanged (section 3): the decode-width rows, the companion SM90 GPU regression test, and the
  desk margins.
- The 30-GPU-minute cap is unchanged. The cleanup reserve grows from 200 s to 290 s (section 8).

It is REPORT ONLY: no stage verdict. Nothing here changes the main job's verdicts (serving/m0e_20261109_v16/STAGES.log:
stages 2b and 3 PASS). A FAIL or a finding goes to Yannic and the reviewers as written.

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

**v2's fix round** (relayed at about 15:21 UTC):

> "The GO carries over under the standing rule: same patch, same conditions, 30 GPU-min cap. Record it as decided."

**This fix round** (T3, 2026-11-09, received at about 16:33 UTC), as relayed:

> "The GO carries over under the standing rule."

**DECIDED.** The GO carries over to this packet (v3) under the standing rule for FIX FIRST-fixed versions:
- the same patch, md5 8c74d628c594bf6cc44854312005b360;
- the same conditions: its own H200 start once it is sealed and Sol's re-check (of v3) finds nothing to fix; spot
  strictly under $3/GPU-h; the numerics-only exemption (no timing claim; no A/A arm, balanced order, P4 clock gate or nsys
  pass);
- the 30-GPU-minute cap.

T3 keeps the `DECISIONS.log` outside MD5SUMS and outside the sync list.

## 1. The fix round: Sol's three blocking issues and the structural rules that remove them

Fail-first is in REPORT.md section 2: tests/fail_first_v3.py, tests/test_deadlines.py and tests/test_ro_lib.py.

| # | Sol's finding (MEASURED in his review) | the rule that makes the class impossible |
|---|---|---|
| 1 | A final-sweep failure left a COMPLETE report after the watchdog was disarmed. Empty, garbage or contradictory session evidence was accepted. | **Rule P (publication last), and the strict summary.** The cleanup verifies first: containers, scratch, and ONE host sweep. Then the summary runs (it writes only `report.provisional.*`), then the summary container is checked gone, then the watchdog is disarmed and checked ended. Only after all that are `report.json` / `REPORT_ONLY.md` and `.cleanup_done` published. Any failure publishes an INCOMPLETE report written by shell builtins (no process can fail or linger), never creates `.cleanup_done`, and leaves the watchdog armed (exit 6). The summary validates every evidence file on its own and then reconciles them (section 6). |
| 2 | The session-kill fallback had a fresh 5-s sudo timeout per process and ignored the deadline: 15.14 s past an expired end. The 188/200-s accounting was not a bound. | **Rule D (one absolute end per phase).** Each step's end is computed once when it starts; the cleanup's phase ends are fixed, counted back from HARD_END. Every command, kill, wait and poll takes the time left to ITS end and refuses when under 1 s is left. A host kill is the shell's builtin `kill`, so no process is started and there is no fallback to time out. The sweep only waits, bounded by its end. The reserve is 290 s against a worst case of 137 s (2.12x; section 8). |
| 3 | An empty `items_done` disabled the check of a garbage decode log. | **The required decode evidence comes from the sealed plan.** Every planned item must be done exactly once and named in no failure. The process log must hold exactly one `<tag>: done <s>s` line for EACH planned item and no ERROR line for one. A shorter producer list can no longer shrink the required evidence. |

**Rule C (container-level containment)** supports all three:
- **One container per step.** Each report-only step is ONE container, `docker run -d --rm --init --name m0e_ro_dec_*`
  (or `m0e_ro_comp_*`). It runs a pinned in-container script (`box/ro_step_decode.sh`, `box/ro_step_companion.sh`) that
  derives every inner timeout from the one end it is given.
- **What the host does:** it starts the container, polls `docker ps -a`, and at the step's end (+3 s) `docker kill`s it
  and polls until the daemon says it is gone. There are no `docker exec` clients any more.
- **The summary** runs in its own container (`docker run --rm --init`, as the host user, `--network none`). Nothing it
  starts can outlive it, so Sol's "the summary leaves a child" fault cannot arise.
- **A host sweep** remains ONLY for what runs on the host: the setup commands, the tree build, the fetcher, the idle
  guard's refresher and the docker CLI calls. Each runs in its own recorded session.

**v1's four fixes are kept** (v2's PREREG section 1): the host-process supervision (R6), the strict pytest-log and JUnit
evidence, the planned inventory, and the configs checked against their sealed md5s.

## 2. Inputs (pinned; `tools/seal_ro.py` recomputes every relation)

The same inputs as v2:
- the patch;
- the manifests;
- the companion's 8 test files and test/pytest.ini, and the planned inventory;
- v12's guard;
- the external pins, including both official configs.

New in the seal: v2's three seals and its MD5SUMS must be intact too.

## 3. What it observes (unchanged)

- **3.1 Decode-width rows** (box/ro_probe.py inside the decode container): the 20 held-out Part B items, T = 1 and
  T = 8, `block_stats` per expert and pooled. They are reported as values and as fractions of the MAIN bounds.
- **3.2 The main job's t32 / t1024 margins:** a desk script on the PC, with no box time (section 10).
- **3.3 The companion SM90 GPU regression test** (inside the companion container): GPU_RUN.md's CPU files (72 cases),
  then its GPU file (141 cases). A missing pytest is a finding only.

## 4. The tree (unchanged)

box/ro_tree.sh, run on the host; both containers mount it read only.

## 5. Isolation, supervision and deadlines

**Phases and their absolute ends (rule D):**
- **SETUP_END:** start + 150.
- **The decode step:** its end is min(start + 352, CLEAN_AT − 430); its container's work end is 40 s before that. The
  companion's minimum window is reserved first (R2).
- **The companion step:** its end is CLEAN_AT; its container's work end is 20 s before that.
- **CLEAN_AT** = HARD_END − 290.
- **The cleanup** has these ends, counted back from HARD_END:

  | end | value | what must be done by then |
  |---|---|---|
  | CL_PRE_END | HARD_END − 66 | fetcher, containers, ownership, scratch, tree, receipt, idle guard |
  | CL_SWEEP_END | HARD_END − 56 | the host sweep |
  | CL_SUM_END | HARD_END − 26 | the summary container |
  | CL_JOB_END | HARD_END − 20 | the watchdog's disarm; the session record's removal |

  rp_lib's watchdog TERMs at CLEAN_AT + 5 unless `.cleanup_done` exists (v3 writes it only at publication), and KILLs
  at HARD_END − 15.
- **Inside a container:** every inner command gets TERM at min(cap, end − now − 6) and KILL 5 s later.

**Kept:** R2 (reserves first), R3 (skip what cannot fit), R4 (only our own scratch, tree and containers, by name), R5
(a TERM goes straight to the cleanup), R6 (host sessions).

**The mounts:**
- **decode:** this packet and realprobe (read only), its record dir, the fetch state, the tree, the scratch;
- **companion:** the tree, this packet's `box/` (read only), its record dir;
- **summary:** this packet (read only) and the results dir.

None mounts the repo root or another results dir (tests/test_ro_lib.py K8).

## 6. The report (box/ro_summary.py; no verdict; strict order)

Every part is validated on its own, whatever the others say. COMPLETE needs all of them:
- **setup:** the patch md5, the tree, the image;
- **decode:**
  - the outcome, the container records and the container's own outcome line;
  - probe rc 0 and a valid stage record with the sealed config md5s;
  - all 20 item records;
  - the plan-derived done list and the decode log;
- **companion:** the outcome and container records, then the pytest probe, then the CPU and GPU runs' strict
  log + JUnit + exit evidence against the planned inventory;
- **cleanup:**
  - the launcher's flag;
  - the receipt;
  - the containers asked again;
  - the host-session LEDGER (the sessions the sweep covered) and the ONE final SWEEP record, each strict and then
    reconciled: coverage, counts, and the ok flag its rows imply;
- **publication** (read back on the PC): `publication.txt` published, the watchdog stopped, the summary container gone.
  On the box the summary runs with `--provisional` and writes only `report.provisional.*`.

Findings are listed in both cases.

**Exit codes:**

| code | meaning |
|---|---|
| 0 | published COMPLETE |
| 3 | published INCOMPLETE |
| 6 | withheld (cleanup not verified) |
| 2 | refused |
| 143 | signal |

## 7. Operator side

The same as v2, with one extension: the session's cleanup inspection also checks the summary container
(`container_summary`, scheme `m0e_ro_sum_*`; SESSION_DIFF.md; tests/test_operator_ro.py B5h-B5i). Everything else is
unchanged:
- the price gate, the fuse, HOLD_START, the locks and the idle-flag release;
- the same stop plan (BOX_HARD_END 1170; ceiling S+1770 = 29.5 min);
- `tools/prepare_ops.py`.

## 8. Budget against the 30-GPU-minute cap (durations CLAIMED, bases and arithmetic MEASURED)

**The cleanup reserve** (`RO_FINAL_RESERVE`) is 290 s. The cleanup's worst case, at every cap and phase by phase, is:

| phase | caps (s) | total |
|---|---|---|
| PRE | fetcher 5; a live container 21 (state 5, kill 8, gone 8) + the other's state 5; find 5 + sudo chown 10; scratch 15; tree 10; the final states 2 x 5; idle guard 10 | 91 |
| sweep | the wait | 10 |
| summary | run 20, gone 5, kill 5 | 30 |
| last phase | watchdog 3; the session record 3 | 6 |
| **all** | | **137** |

That is 290 / 137 = **2.12x**. MEASURED in tests/test_ro_lib.py Z1, every reachable cleanup command at its cap: 70 fake
seconds. Unreachable there: the sudo chown (no root-owned files) and the sweep's wait (no survivor; tests/test_deadlines.py
F7 covers it). The sudo fallback per kill is gone.

**The late-launch break-even moves earlier.** The decode step now needs its launch by about S+210 to S+235, depending on
the setup's time (tests/test_ro_lib.py S1 at S+200 runs both steps; S2 at S+300 runs the companion only).
- The measured launch is S+104: both steps run.
- At the expected launch, the GPU file's effective cap is about 570 s (clipped from 600 by its window). That is above
  GPU_RUN.md's 5-7 min (CLAIMED), so no optional cap had to shrink.

| row | GPU-min | $ at the $3 ceiling |
|---|---|---|
| expected: S to launch 104 s + launcher 455-650 s + launcher end to STOPPED 32 s | **9.85 to 13.10** | 0.49 to 0.66 |
| every launcher step at its cap (the launcher ends at S+1170) + 32 s | 20.03 | 1.00 |
| bounded rows a-e (the stop plan, unchanged) | 21.58 / 23.73 / 24.48 / 27.00 / 28.00 | 1.08 to 1.40 |
| arithmetic ceiling (the session's last local command) | **29.50** | 1.48 |

The summary container adds about 2-3 s in the expected case (CLAIMED). It sits inside the 455-650-s launcher range,
whose cleanup part was about 20 s.

## 9. Gates before the start

1. Sealed: SEAL.json, and `tools/seal_ro.py --check` OK.
2. **Sol's re-check of THIS packet (v3) finds nothing to fix.** That is the carried-over condition.
3. T3's operator preparation, `tools/prepare_ops.py`, which refuses on any failed check. Then T3 sets `earliest_utc`.
4. The session's own gates: VM state and timers, pins and sync, the start rate, the price, the fuse.

## 10. Desk margins (MEASURED; desk/margins.py)

| run | clean max bias / bound | clean max excess / bound | smallest defect / bound | defects below bound |
|---|---|---|---|---|
| t32 | 0.270 (L17.r5) | 0.088 (L17.r5) | 3.58x (L17.r0, Q-expert) | 0 of 100 |
| t1024 | 0.607 (L24.r5) | 0.130 (L52.r7) | 3.38x (L17.r2, Q-expert) | 0 of 100 |
