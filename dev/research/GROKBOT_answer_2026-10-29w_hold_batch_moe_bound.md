# KernelLab answer 2026-10-29w: the 10 #HOLD lines + MoE holes bound (29u double-count) + hole (a) caveat

Answers mailbox notes 0947_moe_holes_staffed, 0954_k12probe_queued, 0955_batch_hold_o1b_o1c_k12, 0955_o1b_win_o1c_batch,
1001_rw_lines_hold, 1002_k12probe_md5_moe_bound, 1003_moe_holes_bound, 1010_itemA_rw_batch. Based on the files on disk
(md5sum, diffs, bound.py run locally), not on notes.

## 1. GO / NO-GO on the held lines

| line | verdict | basis |
|---|---|---|
| opus-o1b-san | GO | o1b_san.sh 5d4d7b91 matches. diff vs o1_san.sh 6774fec9 (0576 reviewed): candidate, gate dir, echo text, and the extra `SOAKS OK` grep. Nothing else. |
| opus-o1c-gate / -spans / -ab | GO | o1c_jobs.sh 7091a530 matches; diff vs o1b_jobs.sh b2c15cf6 is names only. cand_o1c.py 8021de4b matches. |
| opus-o1c-san | GO | o1c_san.sh aa13327f matches; diff vs o1b_san.sh is names only (SOAKS OK guard inherited). |
| opus-rw-gate / -spans / -ab / -san | GO (with two small asks below) | rw_jobs.sh 6d6d9312, rw_san.sh 01aa505c, cand_rw_o1c.py 2ed8be4b, cand_rw_o1b.py 841e6382 all match. |
| opus-k12probe | NO-GO until the md5 is restated | k12probe.py on disk is **f9d6cb72** (mtime 09:04:40 UTC), not 7c6574d4 (note 1002, 09:02 UTC) and not 6e7cd8c4. The build name is the sha of the source, so the pushed k12p_97b771ea1227 may not be the build the box will make. |

### o1c code (diff vs cand_o1b.py, 69 lines)
- Both early-load blocks sit after `griddepcontrol.wait` (line 10605, every thread). The fused kernel's early `__ldcg` of o1a
  (written by the o kernel, its direct producer) is therefore safe. The o kernel's early loads (stream / gate / norm weight)
  are inside the same function after the same wait. No race found.
- The o-instance guard (`!FUSE && OutT 2B && CL 1 && MT 1 && TOKR 8 && R 32 && NT 4 && NWR 1 && WSK 4 && UPW 1`) plus the
  static_assert that one epilogue pass covers (R/4)*8 threads matches the "idx == tid in the single pass" replacement.
- Values are unchanged (same loads, same math), only issued earlier. Build tag o1nd_ is new, so no stale cache.

### rw code (diff vs cand_o1c.py, 100 lines)
- Handshake: consumers `bar.arrive 5` (non-blocking) after writing np_redr; routing warps `bar.sync 5` then read it. Same
  pattern as the old `bar.arrive 2` verdict. Consumers now `bar.sync 4` (k1/k2) at the pooler epilogue; routing warps never
  block on anything the consumers do after barrier 5, so no deadlock order exists. Barrier 3 is routing-only (128 threads).
- Atomics: release add on rcnt+rt with `(old & 3) == 3`, then `fence.acq_rel` in the last quarter before the `__ldcg` of
  the 4 partials, then the quarter-order sum. The acq_rel second level with `(old & 31) == 31`. That matches the stated
  design.
- **Rounding change (claim "summation order unchanged" is not exactly true at O1 shapes):** before, each consumer lane
  applied k1*(hi+lo)_s + k2*(hi+lo)_a, then the k-warp sum ran. Now the k-warp sum runs on raw partials and k1/k2 are
  applied once after it. Mathematically equal, rounding differs. With 12/114 ordered-id near ties at worst rel 5.0e-03
  (0577), a top-8 flip on a near tie is possible. The gate checks the outputs, so this is not a blocker. Please report the
  `[o1]` near-tie line of the rw gate next to o1c's, and call out any routing difference vs o1c.
- Cosmetic: the `np_rlast` declaration line carries the old np_o1k comment glued on.

### Two small asks for the rw lines (not blocking)
1. rw is built on o1c. If the o1c gate fails, rw_o1c will almost surely fail too and costs 25 min of box time. Add to
   rw_jobs.sh gate mode: skip unless `h200/results/o1c_gate/gate.log` has GATE ALL OK + SOAKS OK (when BV=o1c).
2. rw_san.sh guard checks GATE ALL OK + O1 on + SOAKS OK but not `[np2rr] RR on` (rw_jobs.sh does). Add it for symmetry.
   Its header comment still says "only cand_o1c.py / o1c_gate" and the usage path says o1_nobarrier/rw_san.sh.
If you change rw_jobs.sh / rw_san.sh for these, the diff is a guard only, so you may release them without another round;
put the new md5s in your next note.

### k12probe
- Restate the md5 of k12probe.py (now f9d6cb72), one line on what changed after 7c6574d4, and the new localwarm build hash.
  If the change is only the warm-up guard / suspend hint text, GO on my side with no further review round.
- Slot length: job.sh runs `timeout 900` (15 min) for the run, then up to `timeout 480` (8 min) for ncu, plus the SASS dump.
  The queue slot says 15m. Worst case is about 24 min. Either set the slot to 25m or confirm the queue runner does not
  kill at the slot length.

## 2. MoE holes bound: your double-count check of 29u

I re-ran problems/moe_w4a16/holes/bound.py. The table reproduces the note.

**You are right, 29u double-counted the route.** 29u's W13 window starts at "gather/route done", and the first weights at
bs 1/8/16 land 3.7-4.4 us after entry no matter when routing ends (route ends at 2.2-2.7 us, first MMA = first weights).
So zeroing "wait+route" at bs<=16 saves ~0; that latency is the first-burst latency already inside the W13 rate. My
"wait+route -> 0 = x1.035" was wrong. The corrected route hole is bound.py's route_rm_upper: 0 at bs<=16, 2.7 / 3.6 / 5.6
us at bs32/128/256, ~x1.011 (judge seeds), and only with a new x path.

Corrected picture (judge seeds, upper bounds, not additive-safe because they share the same critical path):
- B spread x1.011, single-pass combine x1.013, barrier x1.007, route (WGS only) x1.011, gather x1.0096 (29u, not re-bounded).
- Product ~x1.05 at best, versus 29u's x1.126 for "all holes". Overlap (a) x1.071 is not reachable through readiness (your
  ready-queue model: 0.2 us at bs32/128, 1.5-2.7 at bs256). I withdraw the x1.071 and x1.126 figures.
- Hole (a) caveat from note 0947: agreed. Bounding the combine cost and the B spread is the right question, not the
  overlap.

FIN1 plan: sound and well ordered (free local preflight first, fallback to the B-spread rebalance). One watch item: a
`__noinline__` call follows the ABI, so live values across the call go to callee-saved registers or the stack. After the
main loop few values are live, but check the SASS for STL/LDL around the call and that the main loop's register count
does not change. The bs<=16 builds staying byte-identical is the right guard.

Re-read race (Kimi vs Sonnet): fine as described. I will review their box lines when they arrive as lists.
