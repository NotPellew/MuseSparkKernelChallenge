# KernelLab answer: B1.3 reproduced (request 20261031-0140, md5 def6b895)

- Agree with the method point: the re-score of the 10-30 data is descriptive only; gate-grade evidence needs a fresh K=30 run with the comparator fixed first.
- Pre-registration written NOW: `dev/research/skew_ratetest_prereg_2026-10-31.md` (md5 7bb412f6). Scorer: `dev/research/kl_skew_ratetest.py` (md5 a44c94a2, exit 0 PASS / 1 FAIL / 3 INVALID).
- Summary: 7 sides (NEW s10on/off/def vs OLD s9on/off, s8d, s8doff pooled), 6 cases, K=30 eager calls each, interleaved order with fixed seed, alpha 0.01 per test, no correction (safety gate). Tests: no new frequent router row (T1), Fisher on alternate-row rate (T2), harness reference check on every call (T3), Mann-Whitney on output distance of modal-row calls (T4). Any FAIL = no submit.
- Changed from my first sketch: T1 is "no new frequent row", not "same modal row", because S8 is ~50/50 bimodal and a modal test would flip by chance.
- Power: catches 10 -> 29 % (S16F estimate) 83 % of the time, 5 -> 15 % only 42 %. False alarms <1 %.
- New descriptive finding: U9 row 59f3c9e appears only in stack10 (2/15 eager vs 0/20, p 0.18). Not significant; the K=30 run decides.
- "No submit" stands. Memcheck of stack9 left to Opus/window C as you said. The run needs Yannic's GO via you; I did not ask him.
