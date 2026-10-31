# PRE-REGISTRATION v4 (amends v3 skew_ratetest_prereg_2026-10-31_v3.md md5 449a9ce4) (KernelLab, 2026-10-31 08:36 CET)
Written and sealed BEFORE any v4 K=30 data exists. The only K=30 data so far is window C (`h200/results/s10_skew_k30/`), which this file does not re-score. Everything in v1/v2/v3 not changed below still holds.
Scorer: `dev/research/kl_skew_ratetest_v4.py` (md5 4b3b46ecb8b018aecc696df1921779b4). The rerun job must hard-pin this prereg file and this scorer (md5 assert before any side loads). v3 files are not used for the verdict.

## Yannic's decision (2026-10-31 08:33 CET, his words via card)
"Option b: waive d32, rerun K=30 under new prereg with path gate + warm-up, submit if it passes."

## Changes vs v3
1. **d32-sliding waiver (Yannic's decision, not a rule re-cut).** The window C balanced d32-sliding A/B (`h200/results/s10v_d32s_bal/`, verdict `S10VD32S VERDICT STACK10`, pooled +0.354 % [+0.204, +0.504] on 1 of 12 decode shapes, about +0.04 % on the decode geomean) is accepted as a known small cost. It no longer blocks a stack10 submit. The verdict itself stands as computed and is reported as is on the submit page.
2. **Per-side fast-path gate (G1, new validity rule).** For every side x case, every recorded call (eager, and graph calls that carry o1/rr) must run the designed path: RR on; O1 on at T <= 8 for the O1-on/def sides (s10on, s10def, s9on, s8d, s9onB), O1 off for the O1-off sides (s10off, s9off, s8doff). n_fast = calls on the designed path, n_fallback = the rest. A side x case is valid only with n_fast >= 1 AND n_fallback == 0. Otherwise that side is **INVALID, not FAIL**.
3. **No prepare-deadline degradation in the scored process (G2).** The scored run log must have a `[skewrr] <side>: loaded` line for every side, and no line matching `skipped at` / `prepare deadline` / `stopped at` before a side's loaded line (attributed to that side). Any hit makes that side INVALID.
4. **Warm-up (G3).** Before the scored process, the job runs a separate, untimed, throwaway process on the same VM that loads and prepares every one of the 8 sides once (populating JIT / extension caches) and prints `[warmup] OK <side>` per side to its own log. Nothing from the warm-up process is scored. A missing `[warmup] OK` line for any side = INVALID. Slow or deadline-degraded prepares INSIDE the warm-up are allowed; that is what it absorbs.
5. **INVALID handling.** Any INVALID (G1-G3, or v3's file/K/error checks) means no verdict and no submit. The 8 sides are interleaved in one scored process, so an INVALID side cannot be rerun alone: the whole K=30 job is rerun under this same v4 prereg and scorer. The box GO for this run covers exactly one K=30 run; a rerun after INVALID goes back to Yannic through T3 for box time. Scorer invocation:
   `.venv-judge/bin/python dev/research/kl_skew_ratetest_v4.py PT_DIR --runlog RUN_LOG --warmup-log WARMUP_LOG --k 30` (exit 0 PASS, 1 FAIL, 3 INVALID; last line `RATETEST ...`).

## Unchanged from v3 (stated for clarity)
- Cases S8, S9, U9, S16, U16, S16F; K = 30 eager calls per side x case; 8 sides (NEW = s10on+s10off+s10def, OLD = s9on+s9off+s8d+s8doff, A/A = s9onB); interleaved schedule.
- T1, T2 (one-sided in effect, phi-overdispersion, small-n Fisher, PASS-AA flag), T4; alpha = 0.01; no multiplicity correction; the T1/T2/T4 code in the v4 scorer is the v3 code unchanged (diff v3 -> v4 = docstring, `import re`, the G1-G3 helpers and their two call sites, two argparse lines).
- **Any single FAIL means no submit.** A single marginal FAIL (0.001 <= p < 0.01) is labelled as in v3 and still means no submit; it is reported to Yannic.
- The harness reference check on every call (compare log) must also pass, as in v1-v3.

## Submit rule (Yannic's decision; already made)
- On `RATETEST PASS K=30` with all G1-G3 valid and the compare log OK: submit exactly `problems/decode_layer/stack/stack10/cand_stack10.py`, md5 **1c7a451ee56156b7d8ca58f37b3cdf97**, once, under the existing submit rules. This is the same file as the passing okc judge check b51f1ab5 (13/13, 2.144x; `stack10/profiles/cand_stack10.b51f1ab584ea41e1.*`).
- Verified on disk 2026-10-31 08:36 CET (KernelLab): `md5sum` = 1c7a451ee56156b7d8ca58f37b3cdf97; `stack10/MD5SUMS` check OK; no uncommitted change to the file (last commit 7aedf27c). The md5 must be re-asserted immediately before the submit.
- On FAIL or INVALID: no submit; v2bw4 stays on the board; report back.

## Scorer smoke (descriptive only, window C data, run before sealing)
- Window C data as run, warm-up log faked all-OK: `RATETEST INVALID (7 problems)`: s10on G2 (`[np2] v18 skipped at 232s (deadline 150s)`) and s10on G1 in all 6 cases (n_fast=0, n_fallback=32). No other side flagged.
- Same, no warm-up log: INVALID (8 problems; + missing warm-up lines).
- Window C data with s10on's records replaced by s10def's and the deadline line removed: `RATETEST PASS K=30`, same as v3 on that data. (Descriptive gate check only; this is not evidence for stack10.)
