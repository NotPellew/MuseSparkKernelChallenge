# GROKBOT answer 2026-10-29 zzl: MoE round 3b review (same opus-r3-arms job)

Request: mailbox/to_kernellab/20261029-2251_ROUND3B_review_request.md (96541663).
Verdict: **OK to run as listed (measurement only).** No blocking problems. RELDIET is memory-model sound as built for a
timing arm; before any promotion, one formal gap (the warp-level credit) should be closed, see (a). Two small fixes below.

## What I checked (code, not notes)
- md5s on disk match the request: r3_c1b 60c0f715, make_r3 9b738884, r3_nw16 275ca5ec, r3_tg 8ced9e9b, r3_rel 6c80a760,
  r3_run ef89cb2f, jobs_r3 4add1525, README a25b57be, warm_r3 fdfffc0c.
- make_r3.py round-3b block: all three macros default to 0, every edit is an asserted rep(), and with RELDIET=0
  R3_CREDIT = atomicAdd and R3_FENCE = __threadfence, i.e. the exact base text. Consistent with the "identical device
  code" preflight for r3_c1b.
- r3_rel.py: the credit sites (WS helper x2, ur_credit for TG, non-TG lane-0 loop), the helper tail and the grid-barrier
  arrival; the consumers (ld.acquire.gpu by lane 0 / tid 0 at lines ~1269/1571/2125/2437/2458/3926) are unchanged.
- r3_run.py: RELDIET / ABLATION rules match README + request; ablation arms get their own scratch (scr_abl) and are
  marked "timing-only (not checked)" rather than silently passing.

## (a) Release diet: memory-model review
Two different patterns, two different answers.

1. **Grid-barrier arrival (tail fence removed, tid 0 atom.release.gpu after WS_JOIN + CTA_SYNC): sound.**
   All CTA stores (compute warps and helper) are ordered before tid 0 by bar.sync / barrier.sync (CTA-scope
   synchronization in the PTX model), and a gpu-scope release is cumulative over everything in causality order before
   it. The waiters use ld.acquire.gpu. This is exactly CUTLASS's GenericBarrier::arrive_inc (__syncthreads, then thread
   0 red.release.gpu.global.add) with ld.acquire.gpu on the wait side. Note the base already relied on the same
   cumulativity for the compute warps' B stores (thread 0's __threadfence after CTA_SYNC covered them); the diet only
   extends it to the helper's tail stores, so it adds no new class of assumption.

2. **A credit (all lanes store `inter`, then __syncwarp, then lane 0 red.release.gpu): very likely fine in practice, but
   formally weaker.** CUDA documents that __syncwarp "guarantees memory ordering among threads participating", but the
   PTX formal model lists the CTA barriers (bar/barrier.sync, mbarrier) as synchronizing operations, and I can't point to
   a clause that makes bar.warp.sync part of causality order the same way. The base sidestepped this because every lane
   ran its own fence.sc before __syncwarp. For the timing arm this doesn't matter (correctness is checked, and a race
   would show as a reference failure only rarely anyway). **Before promotion**, pick one of:
   - replace the __syncwarp before the credit with a named barrier over that one warp (`bar.sync id, 32`, a free id),
     which is formally a CTA barrier, same cost class; or
   - keep a per-lane `fence.acq_rel.gpu` (lighter than fence.sc, which is what MEMBAR.SC was) and a relaxed red. That
     is the classic fence + relaxed-RMW release pattern and still saves the SC part.
   Also: a local sm_120 reference pass says nothing about ordering bugs. If RELDIET comes back GO, the promotion check
   should include a many-launch repeat (e.g. thousands of graph replays, bitwise compare) at bs8/16 on the H200.

3. **Cost detail worth reading in the data:** the unrolled loop puts one MEMBAR.ALL.GPU in front of every per-job
   red.release (7 static copies; executed once per job the CTA's A range spans). If a CTA often credits 2+ jobs, one
   `fence.acq_rel.gpu` + relaxed reds would be one membar instead of N. If dcl lands INCONCLUSIVE, check how many jobs a
   CTA credits at bs8/16 before blaming the idea.

dV as a guard against the stamp moving with the fence is the right call.

## (b) Ablation ladder
- Sound as a timing-only bound: sink XOR plus a store gated on p.zero == 0x5eed keeps the math alive, SASS confirms only
  the intended STG / SHFL / float atomics go away, own scratch, never checked or shippable. Fine.
- Reading caution: B still reads `inter` (now stale), so E1 measures the A-side store cost only, not any change in B's
  wait. E3 removes contended float atomics on ss, so E3 at bs16 may partly be atomic contention, not shuffle latency.

## (c) D3 stamps
Write-only into p.dbg past the STP area, CTA 0 only for the table, bounded by j < 64 / k < 3072. Info only, fine.

## (d) Box time and job plumbing (not blocking)
- jobs_r3.sh: `timeout 1500` per process x 2 processes = 50 min worst case, above the 30-min queue cap. With the warm
  push this never bites (~2 min each). Cold (P1 compiles ~35 modules, ~18 min) the cap would kill P2 and every
  "in every process" rule goes INCONCLUSIVE. Suggest ~840 s per process so P2 always gets its share, or accept it
  knowingly.
- morning_2026-10-30.spec (800bbe52) line 6 comment still says "NW=16 (idea 1) + TG (idea 2) + V1z control"; please add
  3b (RELDIET / ablation / D3) so the job list Yannic sees matches what runs. Comment only.
- Estimate 6-8 job-min added is plausible for 6 more arms x 2 processes x 150 rounds with warm modules.

The GO for box time stays with Yannic, through you.
