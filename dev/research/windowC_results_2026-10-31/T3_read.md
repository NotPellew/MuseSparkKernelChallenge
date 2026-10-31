# Window C results: T3's read (2026-10-31 ~08:25 CET, written before KernelLab's read)

Jobs 0757 preflight, 0758 `wc-s10-skew-k30`, 0759 `wc-s10v-d32s-bal`: all rc 0, fetched with complete logs, VM stopped 07:19:57Z, HOLD_START re-armed (`h200/results/windowC_S_2026-10-31/watch_final.log`, `h200/results/vmctl.log`).
The power falsifier part did not run: the 1400 MHz lock reads 1410 (a supported step) and the `--tol 0` gate aborted it before any arm ran. Clocks were restored. Details in the KB infra row.

Labels: **MEASURED** = a file or number in the repo. **CLAIMED** = an estimate or a hypothesis.

## 1. Pre-registered verdicts (as computed; never re-cut)

| test | pre-registration | verdict line | meaning by its own rule |
|---|---|---|---|
| K=30 skew rate test | `skew_ratetest_prereg_2026-10-31_v3.md`, scorer v3 cf72aa22 | `RATETEST FAIL S8 T1,S9 T1,S9 T2,U9 T1,U9 T2,S16 T1,S16 T2,U16 T1,U16 T2,S16F T1,S16F T2 K=30` (`h200/results/s10_skew_k30/scorer.log`, md5 4e7a8364) | "FAIL: no submit; localize (which case, which side)" |
| balanced d32-sliding A/B | `h200/results/s10v_d32s_bal/README.md` (aeb14cae) | `S10VD32S VERDICT STACK10 blocks ab=12 aa=12` (`analysis.txt`, md5 742bc3c7) | stack10 itself is slower at d32 sliding by about the pooled amount; gate B1.1 stands |

**Yannic's rule** (2026-10-31, AskUserQuestion): "submit stack10 only if both pass". Neither passed, so **stack10 is not submitted and v2bw4 stays on the board**. Everything below explains the two results. None of it changes either verdict.

## 2. K=30 FAIL localized (MEASURED; descriptive per the prereg's "localize")

Script: `k30_localize.py` → `k30_localize_out.txt`; `k30_paths.py` → `k30_paths_out.txt`. Both read the fetched `pt/` files.

- **The whole FAIL comes from one side, `s10on`.** It is the LAB-only file `repro/s10_o1on.py`: `cand_stack10.py` plus two lines that force O1 on after the check, marked "never submit".
  - In each of the 6 cases, `s10on` gives one router row that no other side ever gives, on 30 of 30 calls.
  - Remove that side and every alt-row count matches OLD.
- **`s10def` (the submit file `stack10/cand_stack10.py`, md5 1c7a451e) behaves like OLD, and so does `s10off`.**
  - Same modal row in every case.
  - The same alternate rows at the same rates:

    | case | s10def | s10off | OLD sides |
    |---|---|---|---|
    | S16F | 4/30 | 4/30 | 2–5/30 |
    | U9 | 1/30 | 0/30 | 2–3/30 |

  - In S8, `s10def` gives the O1-on row (as s9on, s8d and s9onB do) and `s10off` gives the O1-off row (as s9off and s8doff do).
- **Root cause: `s10on` ran another code path (MEASURED).**
  - The per-call records say `s10on` ran `no RR`, o1=False, rr=False on all 180 calls. Every other side ran its expected path, with RR on everywhere and O1 on at T=8 for on/def.
  - `run.log:30`: `[path] T <= 8: O1 OFF, RR OFF ... T 9..16: RR OFF`. `run.log:34`: `[np2] v18 skipped at 232s (deadline 150s)`.
- **Why `s10on` ran another path (MEASURED).**
  - `s10on` was loaded first, on a cold box. Its "moe vs Marlin check" ran from t=22.5 s to t=231.7 s (`run.log:28`). The file's own deadline `NP_CHECK_S = 170 s` (`cand_stack10.py:342`) then skipped the RR and O1 checks, so RR and O1 stayed off. The LAB force sets `o1_ok = True and np_rr_ok`, which reads False.
  - In window B the same side was loaded first on a warm box: prepare took 8.0 s and the path was O1 ON / RR ON (`h200/results/s10_skew/cases_run.log`).
  - The later sides took 0.7 s for the same check here. Why the first cold check took 209 s was not measured.
  - CLAIMED: a cold Marlin JIT. The file's comment says a cold JIT once made it about 60 s.
- **The harness gap (MEASURED by reading the code).** `skew10_rr.py` records each call's (path, o1, rr). It only flags paths that vary within a side and an A/A copy whose path differs from s9on. It never compares a side's path with the expected one. Window B's `skew10.py:288-291` did, with `V.fail("wrong path")`.
  - The window C port dropped that check, so the compare printed `SKEWRR COMPARE OK`.
  - Fix for any rerun: a hard path gate per side (INVALID on a wrong path), plus a warm-up load before the timed sides.
- **What this means for B1.3 (CLAIMED, descriptive only).** The run shows no sign of a stack10-specific race in the submit file. Its alt-row rates equal OLD's. The run still cannot clear the gate: its pre-registered pooled test FAILed, and a clean answer needs a new pre-registration and a new run with the path gate.

## 3. d32-sliding A/B: stack10 is really slower there (MEASURED)

- **Valid run.** 12 + 12 fresh-process blocks, 100 reps each, every block reference-checked `ok`.
- **stack10 ran its full path in all 12 ab blocks.** `[path] ... O1 ON ..., RR ON` appears 12 times. The logs contain no "skipped" or "deadline" lines. Prepare took 0.7–0.9 s for stack10 and about 11 s for the first-loaded v2bw4.
- **Numbers** (`analysis.txt`):

  | arm | AB | BA | order effect | pooled |
  |---|---|---|---|---|
  | ab | B/A +0.565 % [+0.494, +0.637] | +0.143 % [+0.036, +0.249] | +0.42 pt [+0.31, +0.54] | **+0.354 % [+0.204, +0.504]** |
  | A/A | −0.029 % | −0.029 % | 0.000 pt | −0.029 % [−0.074, +0.015] |

  abstat v2.1 (context only): 1.00354 [1.00202, 1.00506].
- **Reading.** stack10 is slower in both orders, and more so when it is timed second. The A/A has no order effect. Window B's +0.39 % "order-dependent loss" was therefore a real stack10 effect, with an order interaction specific to stack10. CLAIMED: some state the first candidate leaves behind costs stack10 more than v2bw4. Not tested.
- **Size in context** (CLAIMED from window B, not re-measured). The window B aggregate was −1.75 % (stack10 faster; B1.1 REAL WIN), and d32 sliding is 1 of 12 shapes. The judge check b51f1ab5 read 2.144× on one draw, against the v2bw4 mean of 2.1091.
- **Mechanism: unknown (untested hypothesis).** FT-1 P1 in window B saw +0.464 µs at d32 sliding in one process (`h200/results/ft1/decode/ft1_decode.csv`, shape idx 4). It is not localized to a kernel.

## 4. A side finding that matters beyond stack10: cold-start fallback (MEASURED on the dev box only)

- **All our decode files have prepare deadlines that silently degrade the path when the prepare runs late.**
  - The relevant stages: RR and O1 checks, v18 and the gld plans (`NP_CHECK_S` 170 s, `NP2_V18_S` 150 s).
  - On a cold dev box, the first prepare crossed them. The same file then ran RR OFF / O1 OFF, a slower configuration (CLAIMED: we never timed it).
- **Judge-side evidence (MEASURED, 4 judge logs).** The checks finish at 92–100 s, with about 70 s of margin to `NP_CHECK_S`, and every log shows the full path:
  - `stack10/profiles/cand_stack10.b51f1ab584ea41e1.log`: prepare 94.9 s, O1 ON, RR ON;
  - `stack/profiles/cand_stack8d.7b0386c2ece04d7a.log`: 100.4 s, same path;
  - `np2rr_v2b/profiles/cand_v2bw4.{72eeacf8,98626206}.log`: 96.4 s and 95.9 s, RR check done.

  So it has not hit a judge run we can see. It is a robustness item for upstreaming: a fallback should be logged loudly and tested.
- **Lesson for our own A/B jobs.** Any A/B or skew job must gate on the printed `[path]` line of every side, and should warm the caches with a throwaway load first. Otherwise a cold first-loaded side measures a different configuration.

## 5. What I propose next (for the KernelLab comparison, then Yannic)

1. **No stack10 submit** (Yannic's rule; both verdicts fail). v2bw4 stays.
2. **If stack10 is pursued** (Yannic's call, a new round):
   - the d32-sliding loss is the only real blocker; the K=30 FAIL is explained by a harness path artifact on a never-submit side;
   - the path would be: (a) localize the d32-sliding loss with a causal arm (e.g. stack10 with v2bw4's d32-sliding configuration: the carveout idea in KB `D-V1Z-INLAYER-T8`); then (b) a K=30 rerun with the path gate and a warm-up load, under a new pre-registration (v4: same rule, the path gate added to validity); then (c) the 12-shape A/B.
   - Box cost (CLAIMED): about 30–40 min for (b) + (c).
   - Value: about 1.7 % on the decode aggregate if the carveout keeps the other 11 shapes' wins.
3. **Harness fixes, desk only:** a path gate in `skew10_rr.py` (INVALID on a wrong path) and in `ab_block.py` (assert the `[path]` line per side); a warm-up load in both.
4. **The power falsifier:** lock to a supported step (1410) and gate on the read-back value. A rerun only with Yannic's OK; it is low priority, since the power lead is closed by measurement.
