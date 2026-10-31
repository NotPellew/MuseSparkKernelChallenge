# rnx5w and J1b/J3v4 release review

Root read and verified independent report at 2026-10-31 18:19:36 UTC: [rnx5w_j1b_j3_v4_review_sol.md](../research/problem_owners_2026-10-31/decode/rnx5w_j1b_j3_v4_review_sol.md), MD5a2f6195d09cd4fd1eb667e755c0097ba.

MEASURED CPU:65/65 selected author checks+selftests; actual boundary proofs reproduce wrapper signal/backpressure leakage, incomplete host-event/pick gating, admitted RR rejection qualifying in cold, malformed nested receipt acceptance. All executable/release pins unchanged. One-layout dispatch and required precision pass source/CPU; no H200 numerical or performance claim.

**DO NOT RUN as qualification:** both jobs NOT RUN-READY, rnx5w NEEDS FIX for qualifying bookkeeping, rnx5 diagnostic only. Old versions are preserved, no repeated job attempted. REVISIT on minimal corrected version covering F1-F4, new seals and exact independent review; source math isn't to be reworked. Root repair request: dev/research/mailbox/to_kernellab/20261031-1919_rnx5_v4_review_repairs.md.

No A/A/P4/nsys timing prerequisites for correctness-only jobs. No synthetic Python events required during CUDAgraph replay. Rejected-scale behavior is source-supported, hardware switch-state qualification not established. No candidate approval, ALLOWED_BASES change, okc check/submit or VM action.
