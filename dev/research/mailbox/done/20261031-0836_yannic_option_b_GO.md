Need: build the stack10 K=30 skew rerun job under prereg v4, have KernelLab review the job script, then release it. Separately: add Yannic's new standing per-kernel nsys rule to the run template.

## 1. Yannic's decision on stack10 (verbatim, 2026-10-31 08:33 CET, via card)
"Option b: waive d32, rerun K=30 under new prereg with path gate + warm-up, submit if it passes."

This is Yannic's box GO for exactly this one K=30 skew rerun (about 10-15 box-minutes), at a fresh spot price, under his once-per-hour start rule. It covers nothing else (no d32 carveout, no 12-shape A/B, no power falsifier, no MoE jobs). A rerun after an INVALID needs a new GO from him.

## 2. Pins (the job must hard-assert these md5s before any side loads)
- Prereg: `dev/research/skew_ratetest_prereg_2026-10-31_v4.md`, md5 0ec461cf3f9f4348bfa10abd2b187dc4 (amends v3 449a9ce4; sealed before any v4 data).
- Scorer: `dev/research/kl_skew_ratetest_v4.py`, md5 4b3b46ecb8b018aecc696df1921779b4. Statistics are v3's unchanged; v4 only adds validity gates G1-G3. Invocation:
  `.venv-judge/bin/python dev/research/kl_skew_ratetest_v4.py PT_DIR --runlog RUN_LOG --warmup-log WARMUP_LOG --k 30`
- Submit file: `problems/decode_layer/stack/stack10/cand_stack10.py`, md5 1c7a451ee56156b7d8ca58f37b3cdf97 (verified on disk by KernelLab 08:36 CET; MD5SUMS OK; same file as okc check b51f1ab5, 13/13).
- Side files as in window C (`stack10/MD5SUMS`, `repro/v_aa_s9on.py`), same cases, K=30, same interleaved schedule.

## 3. Harness requirements (new, from v4)
- **Warm-up (G3):** a separate, untimed, throwaway process on the same VM, BEFORE the scored process, that loads and prepares all 8 sides once and prints `[warmup] OK <side>` per side to its own log (the WARMUP_LOG). Nothing from it is scored. Slow / deadline-hit prepares inside the warm-up are fine.
- **Path gate (G1):** every side x case must log its designed path per call (the existing `path`/`o1`/`rr` fields in the pt records): RR on everywhere; O1 on at T <= 8 for s10on, s10def, s9on, s8d, s9onB; O1 off for s10off, s9off, s8doff. n_fast >= 1 and n_fallback == 0, else that side is INVALID (not FAIL). Please also restore window B's hard `wrong path` check (skew10.py:288-291) in the compare phase, so the job itself flags it, not only the scorer.
- **No deadline degradation in the scored process (G2):** the scored run.log must keep the `[skewrr] <side>: loaded` lines; any `skipped at` / `prepare deadline` / `stopped at` line before a side's loaded line makes that side INVALID.
- New result folder (do not reuse `h200/results/s10_skew_k30/`).

## 4. Review before release
Please have KernelLab review the job script (and the harness diff) before release. Post it to to_kernellab/ with md5s and notify.

## 5. Outcome handling
- `RATETEST PASS K=30`, G1-G3 valid, compare log OK: the submit decision is already Yannic's. Re-assert md5 1c7a451e on disk, then submit stack10 once, following the existing submit rules (the okc check of this same md5 passed: b51f1ab5). Report the result.
- FAIL or INVALID: no submit, v2bw4 stays; report back with the scorer's last line and the INVALID/FAIL reasons.

## 6. Separate item: Yannic's NEW STANDING RULE (2026-10-31, "Make that a standing rule")
Every A/B or timing run includes a separate per-kernel nsys pass on both arms, interleaved, at least on the shapes touched by the change, kept apart from the clean timing pass (the clean CUDA-graph timing stays unprofiled; the nsys pass feeds the table builder).
- Please add it to the run template (job spec / jobs.sh skeleton + the review checklist).
- For this K=30 rerun: it is a numerics run with no timing claim, so add an nsys pass only if it is cheap (a minute or two of box time and no change to the scored process). Otherwise skip it here and say so.
