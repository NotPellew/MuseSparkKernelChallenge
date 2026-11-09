# M0e report-only job v2 (fix round for Sol's FIX FIRST): built and sealed (written 2026-11-09, `date -u` 16:15 UTC; NOT RUN)

**What changed.** Sol's re-check of the first packet (serving/m0e_reportonly_20261109/REVIEW_sol.md) found four blocking
issues. This packet fixes all four (PREREG.md section 1). The first packet is not edited (its seals and MD5SUMS verify)
and must not be started.

**The GO** is recorded in PREREG section 0 as DECIDED. It carries over under the standing rule: the same patch 8c74d628,
the same conditions (its own H200 start once sealed and Sol's re-check of v2 finds nothing to fix; spot under $3/GPU-h;
the numerics-only exemption) and the 30-GPU-minute cap.

**Work scope:**
- CPU only; no GPU, VM, `vmctl`, `okc`, network, git writes or sub-agents;
- older packets and `h200/results/m0e_ops_*` not modified.

## 1. Seals (`tools/seal_ro.py`, 2026-11-09 16:15:10 UTC; 44 relations OK)

```
401af2520c7129780b2a056288ce3838  serving/m0e_reportonly_20261109_v2/PREREG.md
bc4c5c0de6110fb51b709dcb4572b6d6  serving/m0e_reportonly_20261109_v2/PINS.md5
2176ec55c2526e1a06ee36eeb0afb1d1  serving/m0e_reportonly_20261109_v2/MD5SUMS
```

- PINS has 43 lines; it now includes both official configs. MD5SUMS covers 52 files.
- `--check` OK.

## 2. Fail-first (MEASURED; tests/out/sol_repros_*.json, fail_first_v2_mutants.json, fail_first_ro_lib.json)

**Sol's reproductions.** Each runs on private copies; the first packet is never written. Each must break the contract on
the first packet's code and hold it on v2's.

| # | reproduction | first packet | v2 |
|---|---|---|---|
| 1 | TERM during the tree build, a foreground grandchild, real GNU timeout | **BROKEN**: grandchild alive, cleanup verified | holds: grandchild killed, verified gone |
| 2 | GPU log missing / both logs missing / GPU log empty / GPU log garbage | **BROKEN** x4: COMPLETE, 0 findings | holds x4: INCOMPLETE |
| 3 | non-JUnit root / one case 141 times / declares 142 + 1 failure / declares 141 over 140 | **BROKEN** x4: COMPLETE | holds x4: INCOMPLETE |
| 4 | config.json eps drift / hf_quant_config.json group_size drift | **BROKEN** x2: check_pins rc 0, probe reads 0.125 / 17 | holds x2: check_pins rc 1, the probe refuses |

**Mutants per class** (each a copy of v2's code with one rule removed; each caught):

| class | mutant | caught by |
|---|---|---|
| 1 processes | M12 the cleanup KILLs only the running step's leader, no sweep (the first packet's pattern) | T2, Sol's TERM-during-tree |
| 1 | M13 a step's command outside its own recorded session | T2 |
| 2 logs | M15 the pytest logs are not required | Sol's 4 log cases, and L1 a truncated log |
| 2 | M16 the log's counts are not reconciled with the JUnit's | L4 |
| 3 JUnit | M17 the envelope is not checked | J7 a valid suite inside a non-pytest root |
| 3 | M18 duplicates are not refused | J8 the full inventory plus a duplicate |
| 3 | M19 the declared totals are not reconciled | Sol's declares-failure case |
| 3 | M20 the planned inventory is not required | J9 a consistent run of 135 of 141 |
| 4 configs | M21 the stage reads the configs through realprobe, unchecked | the drifted config.json in stage_decode |
| 4 | M21b the verified loader skips its md5 compare | the same |
| 4 | M22 the configs left out of the pin list | `md5sum -c` of the pin list after the drift |

The first packet's 11 launcher mutants (M1-M11) are still all caught.

**Not counted as a fail-first:** a "kill, but ignore the verification" mutant. No unprivileged test can create a process
that survives SIGKILL. The verification itself is exercised by T2, X10 and check K9, and by summary fixtures H1-H5.

## 3. Suites on the final bytes (MEASURED; tests/out/RUN_STATUS.md, 16:08:58-16:14:50 UTC)

| suite | result |
|---|---|
| syntax / ruff | 38 files / clean |
| test_stop_plan_ro / test_operator_ro / test_idle_guard | 28/28 / 45/45 / 105/105 |
| test_ro_lib | 227/227 (28 scenarios, 13 mutants) |
| test_summary | 68/68; mutations 1,179: 0 crashes, 0 uncaught, 144 whitelisted value-only |
| dryrun_ro_probe_cpu / desk_margins / inventory | OK / OK / OK |
| Sol's reproductions: first packet / v2 / v2 after the seal | 0 of 11 hold (rc 1, as required) / 11 of 11 / 11 of 11 |
| fail-first mutants M15-M22 | 10/10 |
| old broken-summary controls | fail 6 and 3 named fixtures, 0 tracebacks |
| md5s of this packet / the first packet / the main results | unchanged / unchanged / unchanged |
| prepare_ops dry run | 0 problems |

## 4. Budget against the 30-GPU-minute cap (unchanged from the first packet; durations CLAIMED, bases MEASURED)

| row | GPU-min | $ at $3/GPU-h |
|---|---|---|
| **expected** | **9.85 to 13.10** | 0.49 to 0.66 |
| every launcher step at its cap | 20.03 | 1.00 |
| bounded rows a-e | 21.58 / 23.73 / 24.48 / 27.00 / 28.00 | 1.08 to 1.40 |
| **arithmetic ceiling** | **29.50** | 1.48 |

The cleanup at every cap is now 188 s inside its 200-s reserve.

## 5. Remaining unverified

- **No GPU, container, VM or real-weight run of these bytes.** Untested so far:
  - the real image's pytest summary-line and JUnit formats. Both are parsed strictly, so a different format reads as
    INCOMPLETE, with the raw logs kept;
  - the 141 GPU cases, the decode rows on real weights, and real docker kill semantics.
- **Process supervision rests on sessions.** A child that calls `setsid` itself would escape the sweep; none of this
  job's commands does (CLAIMED from the code).
- **Session-id reuse** is guarded by the leader's start time only (CLAIMED negligible within a 30-min job).
- **A root-owned docker client** (if docker runs through sudo) is killed via `sudo -n kill`. That path is exercised only
  through the test stub.
- **A TERM inside a short command substitution** waits for that command, at most its cap (at most 35 s).
- **The box names** (`m0e_ro_*`) are shared with the first packet; only v2 may start.
- **Still pending:** Sol's re-check of v2 (the GO's condition), T3's real operator preparation and `earliest_utc`, the box
  state, the start rate and the price at start.
