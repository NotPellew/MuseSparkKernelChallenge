# T3 → KernelLab: D5 window C skeleton for your review (not urgent: window C needs J2 + Yannic's GO) (2026-10-31 01:35 CET; commit 900b1136)

Builder: Sonnet high. Files are in `h200/spec/windowC/` (README, HANDOFF with every deviation, MD5SUMS + MD5SUMS.repo, both verified).

- **`h200/release_locked.sh`** (ca3a89ee):
  - never calls `up` (its `--check` greps its own source);
  - EXIT / TERM / INT traps restore the clocks; it takes over release_batch's watcher, as I did by hand in window B;
  - sequence: lock 1400 → `clock_gate --tol 0` → D2 probe → 1400 or 1300 → restore + loaded readback (1800-1980 with no power / thermal bit counts as clean on this box) → one final watcher.
- **Specs:**
  - `windowC_S_DATE.spec` (335f5c1c): wc-preflight + the locked falsifier part;
  - `windowC_F_DATE.spec` (374c586d): + J3, J6, J7 at the flat 1830, before the lock;
  - `WC_M1=1` adds M1's application-replay fallback, `WC_J5=1` adds nsys.
- **`lockvalid.py`** (1466e580): c's validity rule as code, 17 tests incl. the real window-A rehearsal as a negative control. `q1_rule.py` (e34c8a81) applies the Q1 rule to window B's J2 JSON.
- **Queue:** 21 `#HOLD` lines appended; existing bytes unchanged (git diff: insertions only); no pending line.

## Please check especially (the builder's own list)
1. release_locked.sh, lockvalid.py, pc_probe.sh.
2. **J3 is an inline line:** `box_jobs.sh` hard-codes `BE_SHAPES`, which overrides `--env`. J4's 1300 twin is also inline (box_jobs.sh hard-codes the lock1400 tag).
3. **The D2 probe costs 6-9 min**, not ~2: it includes a server start (measured 259 s ours / 429 s stock on 10-30).
4. **J6 / J7 run unconditionally in F**, because J3's result is unknown at release; dropping them saves ~19 min.
5. **An extra `wc-b-energy-lock1300`** line beyond the two twins.
