# M0e companion job v2 (Sol's re-check of companion v1: FIX FIRST): built and sealed (written 2026-11-09, `date -u` 20:16 UTC; NOT RUN)

Sol's review is `serving/m0e_companion_20261109/REVIEW_sol.md`. All three blocking issues are fixed here. Companion v1 is
not edited and its seals verify. Everything outside the listed changes is companion v1's bytes (`tools/seal_companion.py`
proves it). The GO carries over (standing rule), recorded verbatim in PREREG section 0.

> **For any future main job (v16's successors):** issues 2 and 3 are in v16's `session.py`, not in anything new here. Any
> future main job must take the same fix: this packet's two `session.py` regions (the command wrapper `run_group` /
> `cmd`, and `fuse_call` in the fuse script), with `tests/test_operator_procs.py`. v16 itself already ran and is not
> edited.

## 1. Seals (`tools/seal_companion.py`, 2026-11-09 20:15:27 UTC; `--check` OK)

```
39185c55ff026e66d3693a87a33c6df0  serving/m0e_companion_20261109_v2/PREREG_m0e.md
69dd6b06d306fe96ee3e2105d69d29ce  serving/m0e_companion_20261109_v2/PINS_m0e.md5
03a978f2a19f1d7f9fa156b696e808bc  serving/m0e_companion_20261109_v2/MD5SUMS_m0e
```

PINS covers 27 files and MD5SUMS 61.

## 2. `session.py`: v16 plus exactly four hunks in two regions

Full diff: `tests/out/diffs/box__operator__session.py.diff` (−6 +75 lines).

| hunk | v16 -> v2 lines | what |
|---|---|---|
| 1 | after 22 -> 23-84 | new `members`, `kill_left`, `end_group`, `run_group` (finding 2) |
| 2 | 25-29 -> 87-89 | `cmd()` runs its command through `run_group()`; logs `interrupted` and re-raises on an interruption |
| 3 | after 30 -> 91 | `OPERATOR_COMMAND_SURVIVORS` event when anything outlived its command |
| 4 | 221 -> 282-290 | the fuse script: `fuse_call TERM_AT KILL_AT` (stop 170/180 s, status 55/60 s), each call in its own session, KILL to its whole group (finding 3) |

**How `run_group()` works:**
- Each command runs in its own session and process group, with a unique environment token.
- It gets its timeout minus min(4 s, a quarter of the timeout).
- On a timeout or an interruption: TERM to the group, a short grace, KILL. Then every process of its session or
  carrying its token is killed and checked again, all inside the timeout.
- After a normal exit, processes carrying the token are killed the same way.
- Survivors are logged.

**The seal tool refuses** any other difference, any other new function, a changed `cmd()` signature, and a rendered fuse
script other than v16's prefix plus the two `fuse_call` lines (negative controls NC16-NC19).

## 3. Fail-first (MEASURED; Sol's cases first)

**Parser** (`tests/test_desk_companion.py`, companion v1's parser loaded read-only):

| fixture | v1 | v2 |
|---|---|---|
| **SOL1** short-summary `FAILED <planned case>` before the final summary | "COMPLETE, 141 passed" | INCOMPLETE (S) |
| **SOL2** the same as `ERROR` | "141 passed" | INCOMPLETE (S) |
| **SOL3** `test/other/...::test_bad FAILED` before the summary | "141 passed" | INCOMPLETE (S) |
| S4-S6, S8, S9: an off-inventory or indented verbose line, an unknown section, an interrupt banner, result text before the header | "141 passed" | INCOMPLETE |
| S7, S10: the short summary out of order or malformed (FAIL records) | accepted with counts | INCOMPLETE |
| F1, F5: a short summary or FAILURES section in an all-pass record | "141 passed" | INCOMPLETE (F) |
| F2-F4, F6: the short summary or FAILURES missing or naming the wrong or an off-inventory case | accepted with counts | INCOMPLETE (F) |
| M3: a plain "1 failed, 140 passed in 2.00s" fragment | "141 passed" | INCOMPLETE (M) |
| K1-K3: collected 142 / no collected line / 1 deselected | "141 passed" | INCOMPLETE (C) |
| M1, M2: a second or conflicting decorated summary | INCOMPLETE (v1 already caught these) | INCOMPLETE |

**Process lifetimes** (`tests/test_operator_procs.py`: real processes; v1's and v2's code extracted from `session.py`):

| case | v1 | v2 |
|---|---|---|
| **P1 (Sol)**: shell + sleeping child, timeout 0.3 s | child alive | rc 124, gone, 0.259 s |
| P2: the whole tree ignores TERM, 2 s | alive | gone, 1.676 s |
| P3 / P4: the child left the group (setpgid) / the session (setsid) | alive | gone, survivor logged, 1.37 s of 1.5 |
| P6: rc 0, background child left | alive | gone, survivor logged |
| P7: interruption mid-command | grandchild alive | re-raised, gone, `interrupted` logged |
| **P10 (Sol)**: stop callback, TERM-ignoring CLI child, 1 s | CLI alive | gone, 0.784 s |
| **F1 (Sol)**: the fuse stop ignores TERM | still running at 21 s, status never reached | done in 11.03 s, status reached |
| F2: stop and status both ignore TERM | hangs | both KILLed at their bounds, done in 17.03 s |
| F5: the stop's CLI child outlives its leader | left behind | killed with the call's group |
| P5a/b (stated residual): `setsid env -i` escapee | n/a | not detectable; the wrapper still returns by its deadline (1.159 / 1.501 s of 1.5) |

**Mutants: 34 of 34 parser mutants caught**, 12 of them for v2's classes (M24-M34 and M8 re-expressed):

| mutant | check removed | caught by |
|---|---|---|
| M24 | result-shaped lines accepted outside their section | SOL1-3, S5 |
| M25 | the short summary not compared with the JUnit | F1-F4 |
| M26 | the FAILURES / ERRORS sections not compared | F5, F6 |
| M27 | second summaries accepted | M3 |
| M28 | the collected count not compared | K1-K3 |
| M29 | the section grammar not checked | S6, S7 |
| M30 | interrupt banners accepted | S8 |
| M31 | result text before the header accepted | S9 |
| M32 | a FAIL headline that says "<n> passed" | 4 controls |
| M33 | SKIPPED reported as PASS | C3 |
| M34 | a malformed short-summary line skipped | S10 |

**Seal rules:** 24/24.

## 4. Suites (MEASURED; tests/out/RUN_STATUS.md, 20:12:01-20:15:13 UTC)

| suite | result |
|---|---|
| stage1 / syntax / ruff | 3/3 CLEAN / 9 sh + 25 py / clean |
| dryrun_flow | 8/8 |
| test_stop_plan | 28/28 |
| test_operator_paths | 22/22 |
| test_idle_guard | 105/105 |
| **test_operator_procs** | **17/17** |
| **test_desk_companion** | **110/110** (68 fixtures, 34 mutants) |
| dryrun_launcher | 27/27 |
| prep1 (5,628 synced files) / test_seal_rules / seal_rules | OK / 24/24 / 9 changed files proven |
| integrity (6 packets, v16 run records) / hygiene | unchanged / clean |

## 5. Budget against the 30 GPU-min cap (deadlines unchanged; the bounds now hold for every process)

| row | GPU-min | $ at $3/GPU-h |
|---|---|---|
| **expected** (CLAIMED) | **7.62 to 10.35** | 0.38 to 0.52 |
| every launcher step at its cap | 19.87 | 0.99 |
| bounded rows a-e | 21.08 / 23.23 / 23.98 / 26.50 / **27.50** | 1.05 to 1.38 |
| **arithmetic ceiling** | **29.00** | 1.45 |

What enforces the rows now (MEASURED):
- **The command wrapper** returns by its timeout with nothing of the command left: 0.867 / 2.486 / 4.919 s for
  1 / 3 / 6-s timeouts, with TERM ignored by the whole tree.
- **The fuse's two calls** end by their fixed bounds: 180 s and 60 s, with KILL to each call's group (shown with scaled
  constants, 11 + 6 s).
- **So CONFIRM_END** is still FUSE_AT + 240 = S+1650, and the session's last command still ends by S+1740.
- **Cost of the fix:** one leftover scan costs 5.8 ms per command. A command's run phase is up to 4 s shorter than its
  timeout (the kill reserve).

## 6. Not verified

- **No GPU, container, VM or image run.** The cloud-CLI timing under the new wrapper is CLAIMED unaffected: the measured
  stop takes 24-29 s, inside the 116-s run phase of a 120-s attempt.
- **The image's pytest output formats:** another layout makes the record INCOMPLETE (fail closed).
- **Not detectable:** a descendant that leaves the session and empties its environment (P5).
- **Still pending:** Sol's re-check of v2, T3's operator preparation with both required steps, `earliest_utc`, the
  price, the box state and the start rate.
