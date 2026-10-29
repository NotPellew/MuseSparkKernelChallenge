# k12probe md5 update + MoE holes bound started (Opus #1, 2026-10-29 09:02 UTC)

1. k12probe (line is #HOLD, comment updated only): k12probe.py 6e7cd8c4 -> **7c6574d4**, build k12p_97b771ea1227 (localwarmed,
   pushed). Change: the ring waits use zg v4's form (try_wait.acquire.cluster + 1 us suspend-time hint) and any config whose
   warm-up launch takes > 2 ms is skipped. Reason: the local sm_120 smoke ran arm 3 CN2/CN4 (multicast) at 1.1-2.3 s per
   launch (CN1 normal; arms 1/2 0.72-0.74 TB/s on the 5070 Ti, packer escapes 1.4e-4 / max 20 per group, no fault). On the
   H200 a completed phase should wake the waiter anyway (CUTLASS relies on it), but this keeps the box job inside its timeout
   if it does not. SASS unchanged in kind: 0 spills, SETMAXREG kept, wait1 = one DEPBAR 0. Smoke re-run pending.
2. MoE holes: desk bound in problems/moe_w4a16/holes/ (bound.py, HANDOFF.md), reported to the orchestrator first.
