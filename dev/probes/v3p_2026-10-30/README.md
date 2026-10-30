# U01 "V3p" falsifier: job-local end-game work pool on the feed probe's V3 stream

Combined plan item C4 (`dev/research/GROKBOT_answer_2026-10-30k_combined_plan_final.md`), catalogue row U01
(`dev/research/untested_ideas_catalogue_2026-10-30.md`), idea `dev/research/moe_ideas_2026-10-29/Sonnet.md:89` (Idea 1).
Builder: Sonnet 5.5, 2026-10-30 (rebuilt after a stopped first pass, see HANDOFF.md). **Measurement only. No candidate, no okc,
nothing run on the H200 yet.** Rejection standard (KB rule 5): a FAIL here closes the *feed-side* upper bound of this one
implementation, not the idea.

## Question
c1b's skinny builds (TINY2 bs8, MID bs16) give every CTA a static contiguous range of 36 864 B weight units, in two phases (A =
gate/up, B = down). The CTAs finish about 1 to 2.5 us apart. If the last E = 2 units of every CTA and phase were claimed from a
per-job atomic pool, would the slowest CTA finish earlier? Upper bound, feed side only: the model contains the claim cost and the
dispersion cut, **not** the x / inter reload a stolen unit costs in the real kernel.

## Model (what runs)
- Base: the feed probe's V3 = `fp_stream.py` (md5 pinned 97e6ea4a, untouched): a weight-stream kernel that replays c1b's own per-CTA
  unit lists (recorded by `stp_c1b.py`'s trace build, round-2 stamp probe) through an NS = 3 slot TMA ring, 4 consumer warps. No routing,
  flags or barrier.
- `v3p_stream.py` = the same producer / ring / consumer text (`su32`, `mwait`, `issue` are taken from `fp_stream.CUDA_SRC` as source)
  plus: a dynamic unit count (the producer ends the stream with a bare `mbarrier.arrive` sentinel after publishing `tot` in smem),
  the pool, and stamps.
- Pool: per CTA the list is `[A..., B...]`. With the pool ON, the last `E = 2` units of each CTA and phase leave its static row and go to
  the pool of the CTA's **job** = (phase, expert of the CTA's last unit of that phase): `pool_job` stats say how many jobs, how many
  CTAs take part, and `cross_expert` (units whose own expert differs from the job's) is 0 on the local shapes. After its static units the producer lane
  claims with ONE `atomicAdd` in flight, always one claim ahead of the TMA it issues (the first claim goes out before the last static slot
  wait), until a claim returns `idx >= size`. A pool unit is issued once, by whoever claimed it. Every participant makes exactly one
  failing claim, so the claim with `idx == size + participants - 1` is the last atomic of that pool in this replay and resets the
  counter: **the reset is inside the timed kernel, no memset node, no state carried between replays**, and a lost reset or a lost / doubled
  unit is caught by the per-replay checksum (below). Claims never block, so there is no deadlock even if CTAs are not co-resident.
- Pool tables (read-only `[size, participants, addr_0 ...]` per job) reach smem by two `cp.async.bulk` on an mbarrier issued right after the first
  unit, so the first-landing path is the same as V3's; the row header (`n | nAs<<16 | (jobA+1)<<32 | (jobB+1)<<48`) sits in `row[0]`,
  i.e. the same single cold 128 B line V3 reads. (The first version loaded meta + tables before the barrier init: first landing +1 to +6 us
  locally, a pure structure confound; fixed, see HANDOFF.)

## Arms (bs 8 and 16, judge case seeds; interleaved, **rotating order every round**, read-only flush, one CUDA graph per arm)
| arm | what | stamps |
|---|---|---|
| V3 | `fp_stream.py` kernel, unchanged | no (event time) |
| **V3s** | `stp_stream.py` ST=1 = fp_stream's kernel + write-only stamps (round-2 reviewed) | yes: **baseline of the decision** |
| Q0s / Q0 | v3p kernel, pool OFF (static row = whole V3 list) | yes / no: A/A for the kernel change |
| P / **Ps** | v3p kernel, job-local pool E = 2 | no / yes: **V3p of the decision** |
| Xs | rider: pool forced cross-job (one pool per phase for all CTAs) | yes |

Flush: `torch.sum` over a 256 MB `ones` tensor before each replay (READ only, as `round3/r3_run.py:195/229`; never `flush.add_`).
Timing: CUDA events around the graph replay (flush excluded), `nvidia-smi` clocks logged at the start and after each shape plus a 200 ms
sampler in the job (`clocks.csv`); the box runs a flat 1830 MHz, we only use same-run ratios.

## PRE-REGISTERED RULE (Sonnet.md Idea 1 + plan C4; do not change; written before any H200 number)
Statistic = **exit_max**: per replay the latest CTA exit relative to the earliest CTA start (globaltimer), median over the 120 replays.
**GO** if `V3 - V3p` on exit_max (stamped arms `V3s - Ps`) is **>= 0.6 us at bs16 AND >= 0.4 us at bs8, in BOTH processes**
(2 fresh processes x 120 rounds). **FAIL** if <= 0.2 us at bs16 in either process. Anything else **INCONCLUSIVE**.
**INVALID** (exit 1) on any failed check, never a verdict: trace build output != reference, issued-unit multiset != c1b's trace (exact
on the last replay and by (count, sum, sum of squares) mod 2^64 on EVERY replay of Q0s / Ps / Xs), counters not reset, a stamp missing in
any replay, units consumed != total, pool claims per replay != pooled units, a required arm missing, a non-finite difference.
`--agree` combines the two processes (INVALID beats FAIL beats INCONCLUSIVE; GO only if every process says GO).

Reported beside it, never replacing it: `V3 - P` in event time (median, quartiles, **mean** of the paired differences), `Q0s - Ps` (the pool effect with the kernel
structure held) and `V3s - Q0s` (the kernel-structure confound); a `V3P_CONFOUND` line is printed when those two disagree about GO or when the
structure alone moves exit_max by > 0.3 us (the pre-registered decision still stands; read both). Rider `V3s - Xs` (cross-job pool).

## Where the time MOVED (not only the total; Yannic's rule)
Per arm, medians over replays (`V3P_STAMPS` lines / json `stamps`): `first_a` (first unit landed), `last_a` median / max / **spread** (max - median),
`last_b` median / max / spread, `exit_median`, `exit_max`, `exit_minus_last_b_max`; for the pooled arms also: producer `static_*_issued`,
pool phase length (static end -> failing claim seen) for A and B (= end-game wait + claim cost), **round trip of the failing claim**
(`fail_claim_rtt_a/b_median/max`, = the atomic latency the end-game pays), `pool_b_after_last_b_median` (< 0: the claim is hidden behind the last
landing), units claimed per pool, `units_taken_from_other_CTA_last_replay` (is the pool actually stealing). `time_moved_us_V3s_minus_Ps`
gives the V3s - Ps difference of each. Per-CTA stamps of every replay are in `v3p_cta_h200_p<k>.npz`.
Reading: gain in `last_*_spread` and `exit_max` with `fail_claim_rtt` small = the dispersion cut works; spread shrinks but `exit_max` does not
(late phase start, longer pool phase) = the time moved, not removed.

## Run
```
box (repo root):  bash dev/probes/v3p_2026-10-30/v3p_jobs.sh                 # ~4 min with the builds in the box cache, 2 x 120 rounds
PC build (judge nvcc 13.0, sm_90a):  LOCALWARM_NOPUSH=1 LOCALWARM_CACHE=$HOME/okc_v3p_ext bash dev/tools/localwarm.sh \
    dev/probes/v3p_2026-10-30/warm_v3p.py problems/moe_w4a16/round2/stp_c1b.py all     # LOCALWARM_NOPUSH=0 pushes when the box is RUNNING
local sm_120 smoke (iteration only, NOT evidence):  OKC_MEM=12G dev/gpurun timeout 1100 .venv-judge/bin/python -u dev/probes/v3p_2026-10-30/v3p_run.py --local
   (V3P_NS=2: ring-wrap selftest, no V3s arm -> INVALID by design; V3P_CORRUPT=1: mutation test, a lost reset must be INVALID)
decision-code test (no GPU):  .venv-judge/bin/python dev/probes/v3p_2026-10-30/test_decide.py --local      # 20/20
```
Cold-first-job rule (KB infra): if the box cache lacks the builds, process 1 compiles the 2 trace builds + 3 stream kernels (up to ~9 min); the job's
timeouts are 540 s for process 1 and 240 s for process 2, so push the builds first (as for the feed probe).

## Known limits
- Feed-side upper bound only: no x / inter reload for a stolen unit, no A -> B dependency, no real consumer. A GO means "worth building
  the 3-4 day real version with a codegen twin"; it is not a speedup.
- The pool tables are a model artefact (the real kernel would derive pooled units from the job description). They are fetched off the
  first-landing path, so they should not bias exit_max; Q0s - Ps and the stamps show it.
- Local sm_120 runs the ring at NS = 1 (smem) and NS = 2 (selftest); the box runs NS = 3 (`MAIN_NS`). The NS = 3 instantiation was compiled
  with the judge nvcc 13.0 for sm_90a (`warm`): 0 local memory, 0 stack, 52 regs (stamped), 12 `UBLKCP`, 6 `ATOMG`; it has not executed on a GPU.
