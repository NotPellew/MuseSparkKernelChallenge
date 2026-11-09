# M0e companion job v3 (structural fixes, T3 decisions A and B): built and sealed (written 2026-11-09, `date -u` 21:09 UTC; NOT RUN)

Sol's re-check of companion v2 (`serving/m0e_companion_20261109_v2/REVIEW_sol.md`) said FIX FIRST on three issues. T3
decided to change the design rather than patch. The decisions are recorded verbatim in PREREG section 0, and the GO carries
over. Companions v1 and v2 and v16 are not edited; their seals verify. Everything outside the listed changes is companion
v2's bytes, which `tools/seal_companion.py` proves.

> **For any future main job:** both `session.py` gaps are v16's. Any future main job must take this packet's three
> `session.py` regions: the scoped runner, the cleanup split with the stop sequence in `finally`, and the scoped fuse.
> It must also take `tests/test_operator_procs.py`.

**Consequence of decision A, stated plainly:** the desk verdict no longer reads the log. So a log that contradicts a
consistent JUnit is not detected. The log is attached (bytes, md5) for a human, marked "not checked".

## 1. Seals (`tools/seal_companion.py`, 2026-11-09 21:08:54 UTC; `--check` OK)

```
ac235dd14710844383d81838d39e90d9  serving/m0e_companion_20261109_v3/PREREG_m0e.md
14a97e0a087949e5b36ee1d9c702bd85  serving/m0e_companion_20261109_v3/PINS_m0e.md5
f148ca596c2869dcc064a118924c1063  serving/m0e_companion_20261109_v3/MD5SUMS_m0e
```

## 2. `session.py` against v16 (−7 +107 lines, 7 difflib hunks, all inside three regions)

| region | hunks (v16 -> v3 lines) | what |
|---|---|---|
| **runner** | after 22 -> 23-96; 25-29 -> 99-101 | v2's process-group helpers and environment marker are gone. New `cg_root`, `cg_state`, `cg_procs`, `end_scope`, `run_scoped`; `cmd()` runs every command through `run_scoped()` (same signature, outputs and events). |
| **cleanup** | 137; after 153; after 157; after 177 -> 253-264 | v16's `cleanup()` is split into `cleanup_recover`, `cleanup_hold` and `cleanup_stop` (AST-identical to v16's body, statement for statement). A new `cleanup()` records SIGTERM / SIGINT (`deferred`) and runs the HOLD restore, then the stop sequence, in nested `finally`. |
| **fuse** | 221 -> 308-321 | v16's script prefix kept. Each call runs through `fuse_call BOUND NAME` in its own scope, with `RuntimeMaxSec` = BOUND − 5 s and `TimeoutStopSec` = 2 s, then a kill through the unit and a check. Stop 180 s, status 60 s. If the user manager does not answer, the call falls back to `timeout(1)`. The independent timer unit is unchanged. |

**How `run_scoped()` works:**
- Each command runs under `systemd-run --user --scope --collect --slice=app.slice --unit=m0e-op-<stamp>-<n>`: one cgroup
  per command.
- `RuntimeMaxSec` (timeout − reserve/2) and `TimeoutStopSec` (reserve/4) keep it inside its deadline even if the session
  dies.
- On a timeout or an interruption: TERM through systemd, a grace, then `cgroup.kill`. After a normal exit, leftovers are
  killed with `cgroup.kill`.
- The cgroup is then verified empty or gone (`cgroup.events`). A finding is logged when it isn't, or when anything was
  left after the exit.
- SIGINT / SIGTERM are masked during the cleanup.
- No PID is ever signalled, except the session's own unreaped child.
- If the scope was not created (systemd's "Running as unit" line is missing), the command never runs: rc 125.

The seal tool also refuses a change outside these regions, a changed cleanup step, a PID signal, a missing `finally`, and
a fuse without `RuntimeMaxSec` (NC16-NC26).

## 3. Fail-first (MEASURED; final run)

**Sol's reproductions** (companion v1: P1, P10, F1; companion v2: N1, N2, I1, C1, F6), and the requested cases. Each
version's code is extracted from its own `session.py`:

| case | v1 | v2 | v3 |
|---|---|---|---|
| **P1** (Sol v1): shell + sleeping child, 0.3 s | alive | gone | rc 124, gone, 0.249 s |
| P2: TERM-ignoring tree, 2 s | alive | gone | gone, 1.706 s |
| P3 / P4: the child left the group (setpgid) / the session (setsid) | alive | gone | gone, 1.13 / 1.15 s |
| **P5**: setsid + `env -i` on the timeout path (v2's stated residual) | alive | **alive** | **gone** (closed) |
| D1: double fork on timeout | alive | gone | gone |
| P6: rc 0, a child left (env kept) | alive | gone | gone, finding logged |
| **N1** (Sol v2): rc 0, an env-cleared child in the same session | alive | **alive, no finding** | gone, finding logged |
| **N2** (Sol v2): rc 0, a setsid + `env -i` child | alive | **alive, no finding** | gone, finding logged |
| D2: rc 0, double-forked setsid + `env -i` grandchild | alive | alive | gone, finding logged |
| P7: interruption during a command | alive | n/a | gone, re-raised |
| **I1** (Sol v2): interrupt at 1.55 s inside the cleanup's grace | n/a | **child alive** | held until empty, re-raised at 1.755 s, gone |
| I2: three interrupts during the cleanup | n/a | n/a | completes, gone |
| **P10** (Sol v1): stop callback, TERM-ignoring CLI child | alive | n/a | rc 124, gone, 0.875 s |
| **C1** (Sol v2): interrupt during cleanup's release | n/a | **escaped: no stop call, no HOLD restore** | recorded; HOLD restored; stop + status ran; STOPPED |
| H1: the session KILLed 1 s into a 3-s command | n/a | n/a | the scope's RuntimeMaxSec ended it at 2.91 s |
| S1: the scope's name is taken | n/a | n/a | the command never ran, rc 125, NOT_CONTAINED logged |
| **F1** (Sol v1): fuse stop ignores TERM (scaled bounds 10 / 8 s) | still running at 22 s, status never reached | n/a | done in 8.29 s, status ran, nothing left |
| F2: both fuse calls ignore TERM | n/a | n/a | 12.45 s (≤ 18) |
| **F6** (Sol v2 note): the fuse stop's child does setsid + `env -i`, ignoring TERM | n/a | **left alive** | killed with the scope, 1.36 s |
| F7: user manager down (fallback) | n/a | n/a | bounded, 9.03 s, status ran. Residual: uutils `timeout` KILLs only the direct child |

**Boundary checks:**
- **R1 (PID reuse):** the runner calls no `os.kill`, `os.killpg`, pidfd or `pthread_kill`, and the fuse kills only by unit
  name.
- **U1 (bystanders):** an unrelated unit and a plain sleeper outside every unit both survived everything.
- **Z:** no `m0e-op-*` / `m0e-fuse-*` unit was left.

**Parser (decision A).**
- **Kept:** the JUnit fixtures C1-C8, J1-J10, D1, T1, T2, I1, I2, L1, X1-X4, R1, R2, E1-E4, ID1-ID3, with their mutants.
  New: L0 (an empty log) and C3, now INCOMPLETE (all skipped, K).
- **Dropped, being log-only:** L2-L10, SOL1-3, S4-S10, F1-F6, M1-M3, K1-K3, and mutants M6-M8, M17-M20, M24-M31, M34.
  These 31 cases and Sol's three v2 log cases (SOLV2a-c) now form property A: each gets exactly the verdict of the same
  record with a plain one-line log. 34/34 hold.
- **What changed for Sol's log cases:** companion v1's parser claimed "COMPLETE, 141 passed" on SOL1-3, and v2's claimed a
  log-checked "PASS, 141 passed" on SOLV2a-c. v3 gives the JUnit's verdict and marks the log as not checked.
- **v15's reader** calls 16 JUnit defect fixtures clean that v3 rejects.

## 4. Suites (MEASURED; tests/out/RUN_STATUS.md, 21:04:31-21:08:21 UTC)

| suite | result |
|---|---|
| stage1 / syntax / ruff | 3/3 CLEAN / 9 sh + 25 py / clean |
| dryrun_flow | 8/8 |
| test_stop_plan | 28/28 |
| test_operator_paths | 22/22 |
| test_idle_guard | 105/105 |
| **test_operator_procs** | **28/28** |
| **test_desk_companion** | **68/68** (38 fixtures, 20 mutants, property A) |
| dryrun_launcher | 27/27 |
| prep1 / test_seal_rules / seal_rules | OK / 28/28 / 9 changed files proven |
| integrity (7 packets) / hygiene | unchanged / clean |

## 5. Budget against the 30 GPU-min cap

The deadlines are unchanged. systemd now enforces them for every process the session starts.

| row | GPU-min | $ at $3/GPU-h |
|---|---|---|
| **expected** (CLAIMED) | **7.62 to 10.35** | 0.38 to 0.52 |
| every launcher step at its cap | 19.87 | 0.99 |
| bounded rows a-e | 21.08 / 23.23 / 23.98 / 26.50 / **27.50** | 1.05 to 1.38 |
| **arithmetic ceiling** | **29.00** | 1.45 |

**Enforcement (MEASURED):**
- **Commands:** with TERM ignored by the whole tree, a command returns by its timeout (0.875 / 2.538 / 5.048 s for
  1 / 3 / 6-s timeouts), and nothing is left in its scope. A session KILLed mid-command has its scope ended by systemd at
  2.91 s of 3.
- **The fuse's calls:** bounded at 180 s and 60 s by their scopes. Scaled: 8.29 s of 10, and both TERM-ignoring 12.45 s of
  18.
- **Cost:** about 3.6 ms per command for the scope.
- **Sealed PREREG:** it cites the same tests' first green run (0.875 / 2.536 / 5.031 s, 3.01 s, 8.48 / 12.93 s,
  2.5 ms).

## 6. Not verified

- **No GPU, VM, container or image run:** the real `vmctl`, nebius, `ssh` or `rsync` were not run under the scoped runner.
- **The image's pytest output:** irrelevant to the verdict now, but the JUnit layout is pinned (fail closed).
- **Deliberate cgroup escape** (a process writing itself into another cgroup of the user's subtree): out of scope.
- **The fallback path** (user manager not answering) does not contain descendants.
- **Still pending:** Sol's re-check of v3, T3's operator preparation (both required steps), `earliest_utc`, the price, the
  box state and the start rate.
