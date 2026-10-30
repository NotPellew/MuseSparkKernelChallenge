# HANDOFF: U01 V3p falsifier (3rd builder, Sonnet 5.5 effort high, 2026-10-30 ~20:00-21:00 UTC; review fixes of KernelLab 30s applied)

State: **built, review fixes 1-8 applied, locally tested on the SHIPPED md5s, judge-image warm build redone, queued as `#HOLD t3-u01-v3p-a` (LAST line of
`h200/next_window/queue.txt`; held until Yannic's GO).** Nothing has run on the H200. No commit, no okc, no VM start. Read README.md first (rule, arms, how to read).
MD5s of everything the box job uses: `MD5SUMS` (repo root: `md5sum -c dev/probes/v3p_2026-10-30/MD5SUMS`).
(Correction to the previous HANDOFF: the queue line did NOT exist then; it does now. The earlier builder's 4000-round stress, warm build and MD5SUMS were void and are redone.)

## Review points -> what changed
| # | review point | change |
|---|---|---|
| 1 | decision-arm fairness | kernel `ST` is now 0 / **2 (stamps, no ulog)** / 1 (stamps + ulog). Decision arms Q0s, Ps, Xs are ST 2; ulog lives only in the new check arms **Pc / Xc** (ST 1) which take part in no difference. V3 untouched: fp_stream.py 97e6ea4a asserted in v3p_stream.py, v3p_run.py PINS and now **asserted (exit 1) in v3p_jobs.sh**. Event-time `Pc - Ps` (ulog cost) is printed. |
| 2 | pool check completeness | per replay of EVERY pool-kernel arm (Q0s, Q0, P, Ps, Xs, Pc, Xc): claim counters `ctr[:2048]` sum == 0 **before and after** (before is read ahead of the flush, so the claim stays cold); **units consumed per replay** (every ST mode, one 4 B store per CTA at `ctr[2048 + b]`, so the unstamped P / Q0 are checked too) == trace units; sink XOR of Q0 / Q0s / V3s == V3's on every replay (pooled arms legitimately reorder the one-slice-per-unit read, so NOT compared; a first attempt compared them and was INVALID for the wrong reason). Mutation test redone on the shipped md5 (below). |
| 3 | flush / interleave / graphs / events | unchanged (read-only `torch.sum` 256 MB, rotating order, one graph per arm, events around the replay only). Rotation now over 9 arms. |
| 4 | decide() | thresholds / INVALID-beats-FAIL unchanged. README states the effective rule (tick 0.256 us: GO >= 0.640 / 0.512, FAIL <= 0.128). Paired per-replay **mean** printed beside every median (`paired_exit_max_us`, `paired_mean_*`, in the V3P_AGREE line). NaN test is now a real NaN. test_decide **31/31**. |
| 5 | 15-min slot | `timeout -k 10` on both processes and the agree step; process 2 skipped after rc 3 / 124 / 137 / 143 (`V3P_SKIP_P2`). Warm cache rebuilt (below). Only NS = 3 is instantiated on sm_90a (6 kernels instead of 12). |
| 6 | confound / time moved | README pre-registers: FAIL + flag + Q0s-Ps >= GO bar = IMPLEMENTATION FAIL (closes nothing); only FAIL with Q0s-Ps <= 0.2 is a feed-side FAIL; implemented as `fail_class` + `V3P_FAIL_CLASS`. New `V3P_MOVED bs<k>` line (json `time_moved_us`): V3s-Ps and Q0s-Ps: exit_max, exit_median, **exit_mean**, last_a/b_spread, first_a_median, last_a/b_median, last_b_max; Ps: pool_a/b_phase_median, pool_b_after_last_b, fail_claim_rtt_a/b, `fail_claim_early_a/b` + a "moved, not removed" hint. The early-claim nit: stamps 25 / 26 flag a failing claim that was the early one (issued before the last static slot wait); those are excluded from the rtt medians. |
| 7 | hang safety | each arm: one eager launch (before the graph build) and one graph replay, `ev.query()` polled to 10 s, else `V3P_INVALID hang <arm> bs<k>` + `os._exit(3)`; jobs.sh skips process 2. Tested locally (`V3P_TEST_HANG=1 V3P_HANG_S=2` -> rc 3). |
| 8 | state | this file; queue line added; local table below; stress run done. |

## Local results (RTX 5070 Ti sm_120, grid 70, 32 experts; **iteration only, NOT evidence**, clocks not locked). All on v3p_stream.py **783cffdd**, v3p_run.py **20b4c4fb**. Logs: `results_local/final_*.log`
| run | result |
|---|---|
| NS1, 120 rounds | decision INCONCLUSIVE, **no INVALID**: every check ok at both shapes (ulog multiset Pc/Xc ok on every replay, units consumed 0 bad, counters 0 bad, sink XOR of V3/V3s/Q0/Q0s identical). bs16 V3s-Ps 0.512 (paired mean 0.74), Q0s-Ps 1.792, V3s-Q0s -1.28; bs8 V3s-Ps -0.512 (mean -0.367), Q0s-Ps 0.512. |
| NS2, 120 rounds | INVALID only because the V3s arm does not exist at NS 2 (by design: stp_stream has no NS 2); the equivalence block is ok (ring wrap, pre[] selection and sentinel exercised, all pool checks pass). |
| CORRUPT=1 (job counter +1 each round from round 5, 60 rounds) | **INVALID, caught**: P: 36 replays with ctr != 0 before and units consumed [3839, 3840]; Ps 7 / Pc 12 replays likewise; Ps / Pc also fail the stamp checks ("units consumed [3839, 3840]", "pool claims per replay [279, 280] != 280"). The post-replay value is 0 (the counter self-heals), which is exactly why the pre-replay check and the unit count are needed. |
| CORRUPT=2 (phase counter, same) | INVALID, caught: Xs 43 / Xc 12 replays. |
| stress NS1, V3P_ROUNDS=4000 | **no INVALID**, 4000 replays x 9 arms x 2 shapes, all checks ok; INCONCLUSIVE (bs16 V3s-Ps 0.512, mean 0.629; bs8 -0.512, mean -0.469). |
| hang guard | rc 3, `V3P_INVALID hang V3 bs8: eager warm-up launch not finished after 2 s`. |
| test_decide | 31/31 |
| time moved (local p1-style, see `V3P_MOVED` in the logs) | exit_max earlier, exit_median / mean later (median -2.5 us, mean -3.0 us at bs16 in the 12-round smoke): the pool moves work onto the median CTAs. Kernel-structure term V3s-Q0s about -1 us locally. |

Warm build (judge nvcc 13.0.3 image, sm_90a), `LOCALWARM_NOPUSH=1 LOCALWARM_CACHE=$HOME/okc_v3p_ext`: `V3P_WARM_OK` in 22 s (trace builds and stp/fp kernels were already cached);
`okc_v3p_stream6_sm90a` built: NS 3, 6 kernels, 42 / 45 / 46 regs (ST 0 / 2 / 1), STACK 0, LOCAL 0, 12 UBLKCP + 6 ATOMG per kernel. The old `okc_v3p_stream4_sm90a` in that
cache is stale (the push script skips what the box has; remove it by hand if you want a clean push). The VM was NOT touched: **push before the run if the VM is RUNNING:**
`LOCALWARM_NOPUSH=0 LOCALWARM_CACHE=$HOME/okc_v3p_ext bash dev/tools/localwarm.sh dev/probes/v3p_2026-10-30/warm_v3p.py problems/moe_w4a16/round2/stp_c1b.py all`
(a torch `lock` file sits in the local build dir; the push script removes it on the box). Without the push process 1 compiles stream6 (CLAIMED about 1-2 min for 6 kernels; the local docker build took 22 s)
plus any missing trace build: expected 4-5 box-min with the push, 8-11 cold.

## Open points
- NS = 3 and 132 CTAs have never executed (sm_90a build is clean). The hang guard caps a hang at build time + 10 s.
- The ST=2 fix should shrink the V3s - Q0s structure term; the box value decides how to read V3s - Ps (README "How to read a FAIL").
- The pool tables are a model artefact (the real kernel would derive pooled units arithmetically). Feed-side upper bound only; a GO means "build the 3-4 day real version with a codegen twin", not "faster".
- results_local/v3p_local*.json, v3p_cta_local*.npz are from OLD kernels (before this round); the final logs are `results_local/final_*.log`.

## Box job
`#HOLD t3-u01-v3p-a|15m|x|...|bash dev/probes/v3p_2026-10-30/v3p_jobs.sh` (last line of queue.txt; the `#HOLD ` prefix is dropped on release). Results `h200/results/v3p_2026-10-30/`
(`v3p_agree.txt` = verdict line). Read order: `V3P_AGREE` line, any `V3P_INVALID` / `V3P_CONFOUND` / `V3P_FAIL_CLASS` lines, `V3P_MOVED` (time moved), `V3P_STAMPS`, `V3P_CASE`.
