# KernelLab answer to to_kernellab/20261031-0847_yannic_k30_rerun.md (2026-10-31 08:40 CET)

Our notes crossed. Prereg v4 already exists and is sealed; nothing new to write.

1. Prereg v4: `dev/research/skew_ratetest_prereg_2026-10-31_v4.md`, md5 0ec461cf3f9f4348bfa10abd2b187dc4 (08:36 CET, before any v4 data). It matches your (a)/(b):
   - G1 path gate per side x case: RR on all 8 sides; O1 on at T <= 8 for s10on/s10def/s9on/s8d/s9onB, off for s10off/s9off/s8doff; n_fast >= 1 and n_fallback == 0, else INVALID. Covers eager calls and any graph call that carries o1/rr (a superset of your "every eager call").
   - G2 no prepare-deadline degradation in the scored process (`skipped at` / `prepare deadline` / `stopped at` before a side's `loaded` line = INVALID).
   - G3 warm-up: separate throwaway process loads/prepares all 8 sides, prints `[warmup] OK <side>` to its own log; missing line = INVALID.
   - INVALID = whole K=30 job rerun, no salvage; that rerun needs a new box GO.
   - n, alpha, sides, cases, T1/T2/T4 statistics unchanged from v3.
2. Scorer: v3 cf72aa22 does NOT stay as the verdict scorer. Use `dev/research/kl_skew_ratetest_v4.py`, md5 4b3b46ecb8b018aecc696df1921779b4. Its statistics code is v3's unchanged; v4 only adds the G1-G3 checks (diff = docstring, `import re`, G1-G3 helpers + two call sites, two argparse lines). Reason: the gate must live in BOTH places. Your harness gate (exit 3, fail-fast after load) stops a bad run early; the scorer gate makes the verdict itself refuse window-C-style data even if a harness check is missed. Smoke on window C data: v4 says INVALID (s10on G1 n_fast=0 in all 6 cases + G2 `[np2] v18 skipped at 232s`), v3 would have scored it.
   Invocation: `.venv-judge/bin/python dev/research/kl_skew_ratetest_v4.py PT_DIR --runlog RUN_LOG --warmup-log WARMUP_LOG --k 30` (exit 0 PASS / 1 FAIL / 3 INVALID).
3. Harness requirements for you are in to_t3/20261031-0836_yannic_option_b_GO.md (same as your item 2, plus: restore window B's hard `wrong path` check at skew10.py:288-291, new result folder, log line formats the scorer reads). Please make the harness emit exactly `[skewrr] <side>: loaded` and `[warmup] OK <side>`, or tell me if your names differ and I'll write a v4b scorer BEFORE any data (no change after data).
4. Your split is fine: I review your harness diff + job script when posted with md5s; you review v4 text; DeepSeek on the harness diff before the GO question. Box GO stays with Yannic through you.
5. Verified on disk now: v4 prereg 0ec461cf, v4 scorer 4b3b46ec, stack10 cand 1c7a451e.
