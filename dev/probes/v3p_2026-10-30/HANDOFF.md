# HANDOFF: U01 V3p falsifier (builder Sonnet 5.5, effort high, 2026-10-30 evening CET)

State: **built, reviewed by me, locally smoke-tested, queued as `#HOLD t3-u01-v3p-a` (last line of `h200/next_window/queue.txt`). Nothing has run on
the H200.** No commit, no okc, no VM start was done by me. Read README.md first (rule, arms, how to read).

## What I took over and what I did with it
A first builder (lower effort) left v3p_stream.py, v3p_run.py, v3p_jobs.sh, warm_v3p.py and two local logs; no queue line, no HANDOFF. Reviewed:
| check | result |
|---|---|
| 1. V3 identical to fp_stream's V3 | KEPT. The V3 arm calls `fp_stream.py` itself (md5 97e6ea4a asserted in v3p_stream.py, v3p_run.py, v3p_jobs.sh); the stamped baseline V3s is the round-2 reviewed `stp_stream.py` (2fecea3a, fp_stream text + asserted edits; ST=1 only adds write-only stamps). The new kernel never replaces V3; it is only the pool arms and their pool-OFF control (Q0/Q0s). |
| 2. pool exactly-once, per job and phase, reset | Logic verified by reading: one counter per (phase, job); every participant makes exactly one failing claim, so claim `size + participants - 1` is the last atomic of that pool and does the reset inside the kernel (no memset node, nothing carried between replays except the zeroed counter); claims never block (no deadlock if CTAs are not co-resident). **Gap fixed:** the first version only compared the issued multiset on the LAST replay; the unstamped P / Q0 arms and a one-off lost reset healed themselves. Now `ulog` is zeroed before every replay of Q0s / Ps / Xs and (count, sum, sum of squares) mod 2^64 of the issued addresses is checked on EVERY replay, plus units consumed per replay and claims per replay == pooled units. Mutation test (`V3P_CORRUPT=1`, bumps the job counter each round) is caught: INVALID, "units consumed [3839, 3840]". |
| 3. flush / interleave / graphs / clocks | KEPT and checked: `torch.sum` over 256 MB `ones` (read-only, same as `round3/r3_run.py:195/229`), rotating order every round, one CUDA graph per arm, events around the replay only. Added: nvidia-smi clock/power/throttle readback at start and after each shape, a 200 ms `clocks.csv` sampler in the job, `V3P_CLOCKS` summary. |
| 4. decision code | **Rewritten.** The old `decide()` never checked stamp completeness (it only recorded it), nothing checked units consumed or pool claims, `--agree` let FAIL beat INVALID, and a missing V3s would crash. Now: INVALID (exit 1) on every failed check (list in README), GO / FAIL / INCONCLUSIVE exactly as pre-registered (GO bs16 >= 0.6 and bs8 >= 0.4 on V3s - Ps exit_max in both processes; FAIL <= 0.2 at bs16 in either). `test_decide.py`: 20/20 synthetic cases incl. every INVALID path and the agree ordering. |

## Defects found and fixed in the kernel (all would have biased the decision against GO, V3p vs V3)
1. **Startup confound.** The first version read `meta[]` (a second cold line) and then the pool tables, and stored them to smem before the barrier init:
   a chain of dependent cold loads, first landing later than V3's by 1 to 2 us (local). Now `row[0]` packs `n | nAs<<16 | (jobA+1)<<32 | (jobB+1)<<48`
   (the one cold line V3 reads) and the pool tables arrive by two `cp.async.bulk` on an mbarrier issued after the first unit. (A lane-copy loop in the
   producer warp was tried first and stalled the producer lane by ~6 us: divergent paths of one warp share the scoreboard.)
2. Consumer end-of-stream test moved off the critical path (`vtot` load + data load + stamp issued together, then the branch); landing stamps and
   the 3 global stamp stores moved after the exit stamp.
3. NS = 2 instantiation added so the multi-slot ring wrap, `pre[]` selection and the sentinel can be tested on sm_120 (the box ring is NS = 3).
4. New stamps 15 to 18: issue / result time of the failing claim in each phase (the atomic round trip the end-game pays).
5. `np` was used before its import in `main()` (would have crashed on the first shape); fixed.

## Local results (RTX 5070 Ti sm_120, NS 1 / 2, grid 70, 32 experts; **iteration only, NOT evidence**; clocks not locked)
See the table at the end of this file (filled after the last runs).

## Open points for the next agent / reviewer
- NS = 3 (the box ring) and 132 CTAs have never executed; sm_90a build is clean (no local memory, no stack, 34 to 52 regs, 12 UBLKCP, 6 ATOMG per instantiation).
- Kernel-structure overhead: even with the pool OFF the new kernel is ~6 ns per unit slower than fp_stream's V3 on sm_120 at NS = 2 (event-time MEAN
  of the paired difference V3 - Q0: -0.26 us at bs8, -0.98 us at bs16 over 400 rounds), and the pool arm gives it back (V3 - P ~ 0). On the box
  the decision uses V3s - Ps as pre-registered; `Q0s - Ps` and `V3s - Q0s` are printed beside it with a `V3P_CONFOUND` flag. If the flag fires,
  read both numbers before calling GO / FAIL (rule 5: a failed implementation closes only this implementation).
- The pool tables are a model artefact; the real kernel would derive the pooled units arithmetically.
- Feed-side upper bound only; a GO means "build the 3-4 day real version with a codegen twin", not "faster".

## Box job
`#HOLD t3-u01-v3p-a|15m|x|...|bash dev/probes/v3p_2026-10-30/v3p_jobs.sh` (last line of queue.txt). Push the builds first if the VM is RUNNING:
`LOCALWARM_NOPUSH=0 LOCALWARM_CACHE=$HOME/okc_v3p_ext bash dev/tools/localwarm.sh dev/probes/v3p_2026-10-30/warm_v3p.py problems/moe_w4a16/round2/stp_c1b.py all`
(built already in `~/okc_v3p_ext`, judge nvcc 13.0.3 image, sm_90a: 2 trace builds + okc_v3p_stream5 + fp/stp stream kernels). Without the push,
process 1 compiles them (up to ~9 min, timeout 540 s) and the 15 min slot is tight. Results: `h200/results/v3p_2026-10-30/` (`v3p_agree.txt` is the verdict line).
Read order after the run: `V3P_AGREE` line, any `V3P_INVALID` / `V3P_CONFOUND` lines, then `V3P_STAMPS` (time moved), then `V3P_CASE`.
