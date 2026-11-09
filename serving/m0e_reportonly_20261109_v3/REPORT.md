# M0e report-only job v3 (second fix round for Sol's FIX FIRST): built and sealed (written 2026-11-09, `date -u` 18:16 UTC; NOT RUN)

**What changed.** Sol's re-check of v2 (serving/m0e_reportonly_20261109_v2/REVIEW_sol.md) found three blocking issues.
v3 removes their classes with three structural rules (PREREG.md section 1):
- **D, one absolute end per phase.** No kill fallback exists any more; the sweep only waits, bounded by its end.
- **C, one container per step,** including the summary.
- **P, publication last.** A failure publishes the launcher's INCOMPLETE report, writes no `.cleanup_done` and leaves
  the watchdog armed.

The summary validates every evidence file on its own, and the decode evidence comes from the sealed plan. v1 and v2 are
not edited (their seals and MD5SUMS verify), and neither may start.

**The GO** is recorded in PREREG section 0 as DECIDED. It carries over under the standing rule.

## 1. Seals (`tools/seal_ro.py`, 2026-11-09 18:15:30 UTC; 47 relations OK)

```
46a963f1b03da07eaebad0c97658be9b  serving/m0e_reportonly_20261109_v3/PREREG.md
1cd071e2fa8c3c06d71dbe4702449df3  serving/m0e_reportonly_20261109_v3/PINS.md5
6db2223039751f75962356dc7fc803bf  serving/m0e_reportonly_20261109_v3/MD5SUMS
```

PINS has 46 lines and MD5SUMS covers 57 files; `--check` OK.

## 2. Fail-first (MEASURED)

**Sol's v2 reproductions** (his scripts; each must break on v2's code and hold on v3's):

| issue | reproduction | v2 | v3 |
|---|---|---|---|
| 1 | a final sweep reporting a survivor | **BROKEN**: COMPLETE | INCOMPLETE |
| 1 | the session ledger garbage / empty | **BROKEN** x2: COMPLETE | INCOMPLETE x2 |
| 1 | contradictory sweep totals | **BROKEN**: COMPLETE | INCOMPLETE |
| 1 | late survivor (the real cleanup, a child the kill cannot end) | **BROKEN**: COMPLETE, watchdog stopped, `.cleanup_done` | INCOMPLETE, watchdog armed, no `.cleanup_done` |
| 2 | sweep with an expired end, the kill failing, a slow sudo | **BROKEN**: 15.16 s | 0.01 s, ok=0 |
| 3 | an empty done list with a garbage decode log | **BROKEN**: COMPLETE | INCOMPLETE |

**Earlier reproductions kept:** v1's 11 still break v1 and all hold on v3.

**Mutants** (each caught):

| class | mutants | caught by |
|---|---|---|
| D, one end | M25 a per-call sudo kill fallback (v2's) | S1b (back in 1.17 s on the real bytes) |
| D | M26 the container poll on a fresh count | F4 |
| D | M27 the sweep's wait on a fresh count | F7 |
| D | M28 `ro_t` not clipped | F1a, F1b |
| D | M2 inner caps that are fresh allowances (both clips removed) | X4 |
| C, containment | M11 the decode container mounts the repo | S0 (K8) |
| C | M12 kill only the leader, no sweep | T2 |
| C | M13 a host child outside its session | T2 |
| P, publication | M23 publish without verification | X1 |
| P | M24 disarm the watchdog first | X1 (K10) |
| P | M32 the publication record not required | V5, V6, V7 |
| strict summary | M29 the decode log checked against the producer's list | Sol's issue-3 case |
| strict summary | M30 the ledger not required | Sol's ledger cases |
| strict summary | M31 the sweep totals not reconciled | Sol's contradictory case, V4 |
| kept | M1, M3-M10 (launcher); M15-M22 (logs, JUnit, configs) | their scenarios / fixtures, re-expressed for v3's code |

**Three harness defects** surfaced while building the fail-first checks and were fixed:
- K9 and K10 read their evidence after the harness's own kill;
- K6 read a withheld run's report, which made M8 pass vacuously;
- F5 (test_deadlines) waited with the fake `sleep`, which returns at once; it now uses `/usr/bin/sleep`.

## 3. Suites on the final bytes (MEASURED; tests/out/RUN_STATUS.md, 18:03:46-18:15:14 UTC)

| suite | result |
|---|---|
| syntax / ruff | 43 files / clean |
| stop plan / operator / idle guard | 28/28 / 47/47 / 105/105 |
| launcher (test_ro_lib) | 334/334 (34 scenarios, 15 mutants) |
| summary | 88/88; mutation test 1,192, 0 crashes, 0 uncaught (139 allowed, 10 reasons) |
| deadlines | 15/15 |
| dry run / desk margins / inventory | OK / OK / OK |
| Sol's v1 repros: v1 / v3 | 0/11 hold (as required) / 11/11 |
| Sol's v2 repros: v2 / v3 | 0/7 hold (as required) / 7/7 |
| mutants M15-M22 / M25-M32 | 10/10 / 8/8 |
| v1 / v2 / main results / this packet's md5s | unchanged, all four |
| prepare_ops dry run (scratch) | 0 problems |

## 4. Budget against the 30-GPU-minute cap (durations CLAIMED, bases and arithmetic MEASURED)

**The new cleanup margin:**
- Reserve: 290 s.
- Analytic worst case: 137 s (PREREG section 8), so **2.12x**.
- MEASURED in tests/test_ro_lib.py Z1, every reachable cleanup command at its cap: 81 fake s in the final run, so 3.6x.
  A development run gave 70 s; PREREG section 8 cites that one.

| row | GPU-min | $ at $3/GPU-h |
|---|---|---|
| **expected** | **9.85 to 13.10** | 0.49 to 0.66 |
| every launcher step at its cap | 20.03 | 1.00 |
| bounded rows a-e | 21.58 / 23.73 / 24.48 / 27.00 / 28.00 | 1.08 to 1.40 |
| **arithmetic ceiling** | **29.50** | 1.48 |

No cap changed. At the measured launch (S+104), the GPU file's effective cap is about 570 s, clipped by its window.
**The decode step's late-launch break-even** is now about S+210 to S+235 (the session's cutoff is S+300).

## 5. Remaining unverified

- **No GPU, container, VM or real-weight run of these bytes.** Untested so far:
  - the real docker `--rm --init` and `kill` semantics, and container-start times;
  - the image's pytest output formats;
  - the decode rows and the 141 GPU cases.
- **The container emulation** runs a step synchronously in fake time unless a scenario marks it real. A container that
  overruns is therefore caught in the stub world by the timing checks, not killed at its end in fake time. Real-hang
  scenarios (D5, T1) do exercise the kill.
- **Two cleanup paths are covered only by fixtures** (CLAIMED to cost what is budgeted): the sudo chown (no root-owned
  files in the stub world) and the sweep's full wait (F7).
- **The cleanup measurement varies by run** (70 and 81 fake s): concurrent stubs share the fake clock.
- **Still pending:** Sol's re-check of v3 (the GO's condition), T3's operator preparation and `earliest_utc`, the box
  state, the start rate and the price.
