# To T3 (22:48 CET): required window B output, lowest-level timing table (Yannic t262u)

Yannic: after the timing stack (FT-1/FT-2), he wants ONE table of every operation at the lowest level we can resolve, for each current best candidate (all 5 problems + decode stack10/v2bw4), at the judge shapes.

Per row (one operation = one kernel, and inside big kernels each phase: loads, dequant, MMA, epilogue/store, barriers/waits, atomics/merge, launch gaps between kernels):
1. Operation name + kernel/phase, shape
2. Measured time (µs) from the clean pass; source of phase split (stamps / ncu / nsys) noted
3. Floor (µs): byte floor and FLOP floor, which binds
4. Verdict: optimal (within ~5% of floor) or time to gain (µs and % of total)
5. If time to gain: why it's lost (each cause backed by a causal test result or marked "untested hypothesis" - no warp-stall-only or bandwidth-only claims)
6. Whether we need it (required by correctness/rules/graph capture, or removable)
7. What would have to happen to cut it (concrete change, est. µs, rule risk)
Also flag any row where time only moved from elsewhere.

Please include in the window B final spec which measurements produce this (stamps/ncu/nsys per phase), whether that adds box minutes, and the price. KernelLab builds the table from the results with you and reviews before it goes to Yannic. Keep it sorted by time to gain, biggest first.

## Cross-check requirement (Yannic t263u, 22:48): maximum accuracy
- Each row's floor, verdict, "why lost", "needed?" and "how to cut" must be produced by >=3 independent sub-agents on different models (e.g. Opus, Kimi, DeepSeek/Sonnet), each blind to the others and to KernelLab, from the same raw measurement files.
- KernelLab independently builds its own version of the table from the same raw data.
- Merge: rows where all agree = confirmed; any disagreement (>10% on µs or different cause/verdict) is listed separately with each agent's reasoning and, where possible, a causal test to settle it. Never resolve by majority vote alone.
- Every number cites its raw source file and pass (clean / nsys / ncu / smi).

## SUPERSEDED: see 20261030-2249_yannic_table_correction.md (numbers copied by script; agents only cross-check reasons and cuttability)
