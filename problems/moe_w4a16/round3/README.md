# MoE round 3: falsifier arms for the Opus MoE study's ideas 1 and 2 (Opus, 2026-10-29)

Study: `dev/research/moe_ideas_2026-10-29/Opus.md` (section 2), compared in `COMPARISON.md` (ideas 1 + 2 rank top).
Measurement only: no candidate, no okc. Base c1b = `problems/moe_w4a16/unitready/cand_push_c1b.py` (832a2eae).
Results go to `h200/results/round3_opus/`. Every timed replay sits behind a **read-only** 256 MB flush (torch.sum).

## Files

| file | what |
|---|---|
| make_r3.py | generator: asserted edits on `round2/stp_c1b.py` (bd1ed7c1 = c1b + dormant probe macros) -> the three files below |
| r3_c1b.py | the probe file (prefix `okc_moe_w4a16_r3_`). Default builds: device code identical to c1b (preflight, all 10 kernels). Adds dormant `OKC_SKSM` (WS tiny builds reserve only the skinny ring as dynamic smem; host-side) and round-3 stamp slots 21-31 under `OKC_STP` (TG segment-switch windows, job-entry / unit / segment counts, the helper's segment-0 credit) |
| r3_nw16.py | r3_c1b.py with TINY / TINY2 / MID at `OKC_NW=16` + `OKC_SKSM=1` (kernel_fn path: preflight and the ncu line; same modules as the V1w arms) |
| r3_tg.py | r3_c1b.py with `OKC_UR=1` added to TINY2 / MID (TG at bs 8 / 16; preflight only) |
| r3_run.py | `arms` (the probe) and `--decide` (the verdicts). Rules in its docstring |
| jobs_r3.sh | box modes `arms`, `ncu`, `decide`; SM clock sampled every 200 ms (no lock) |
| warm_r3.py | judge-image localwarm list: 20 modules (WGS main + the arms); mode `res` prints REG / STACK / LOCAL |
| test_decide.py | CPU test of `--decide` on synthetic data: 23 cases over all five sections (IDEA1, IDEA2, RELDIET, ABLATION, D3), incl. 11 "bad data + would-be STOP / FAIL -> INVALID" cases |
| pf/ | local preflight logs, localwarm log, judge-image res-usage, local sm_120 run |

## Arms (bs 1 / 8 / 16, judge seeds, 2 processes x 150 rounds, rotating order every round)

| arm | defines on c1b's build for M | role |
|---|---|---|
| V1n | (none) = c1b | baseline |
| V1s | `OKC_STP=1` | stamps (A/A vs V1n) |
| V1w | `OKC_NW=16` (was 8) + `OKC_SKSM=1` | **idea 1** |
| V1ws | V1w + `OKC_STP=1` | idea 1 stamps (per-unit cadence, tails) |
| V1z | `OKC_SKSM=1` | control: the smem budget alone (L1 / smem carveout) |
| V1t | `OKC_UR=1` (bs 8 / 16 only; bs1's TINY already runs TG) | **idea 2 first read**: TG as it is today |
| V1ts | V1t + `OKC_STP=1` | TG stamps: segment-switch windows -> the staged-switch replay |

## Rules (registered 2026-10-29 ~21:30Z, before any data)

- **IDEA1 (NW = 16).** GO: paired median (V1w − V1n) ≤ −2.0 µs at bs16 and ≤ +0.3 µs at bs1 and bs8, in both processes.
  STOP: > −0.5 µs at bs16 in either process. INCONCLUSIVE otherwise. INVALID (overrides every verdict, see the fix below): a V1w / V1ws reference failure,
  V1w spilling more than V1n, or an unsteady clock. IDEA3_TRIGGER (info): not GO, but V1ws's A cadence is ≥ 0.04 µs per
  unit below V1s's at bs16 in both processes.
- **IDEA2 (TG + staged switches, first read).** Per CTA from the V1ts stamps: the A / B segment-switch costs
  sw = (landed[n0+1] − landed[n0−1]) − 2 × the CTA's cadence outside that window; entry = first B landed − A done.
  Replay at d = 0.15 µs: B done' = B done − (sw_A − d)⁺ − (entry − d − (spin1 − a0)⁺)⁺ − (sw_B − d − (spin2 − a0)⁺)⁺,
  keeping real readiness waits (a0 = bs1 V1s's first-entry spin: a READY job's ld.acquire round trip, 0.576 µs in 0640).
  gain = end(V1s) − end'(V1ts). GO: gain ≥ 1.0 µs at bs8 and bs16 and the V1ts first-entry spin ≤ max(0.8, a0 + 0.25) µs,
  in both processes. STOP: gain < 0.5 µs or spin > 1.5 µs at bs8 or bs16, in either process. INCONCLUSIVE otherwise.
  - Amended before data vs Opus.md: the spin bound was 0.3 µs, which a ready job cannot meet (0.576 µs MEASURED at bs1);
    the "switch cost ≥ 0.8 µs" condition is reported, not gated (the replay gain already uses the measured costs).
- **Clock.** No lock (the box holds ~1830 MHz under load). Steady = samples inside the timed windows have median ≥ 1700 MHz
  and min ≥ median − 60 MHz. Unsteady or missing samples -> INVALID (was "no GO"; tightened before data, see the fix below).
- **ncu line.** Warp-state stall breakdown (stall reasons per issued instruction, issue-active fraction, regs, smem) of c1b
  and r3_nw16 at bs16 and bs8: information for the INCONCLUSIVE reading and idea 3, not gated.

## Run

- Box: `bash problems/moe_w4a16/round3/jobs_r3.sh arms`, then `... ncu` (queue lines `opus-r3-arms`, `opus-r3-ncu`).
- Release: when the VM is RUNNING, `LOCALWARM_NOPUSH=0 bash dev/tools/localwarm.sh problems/moe_w4a16/round3/warm_r3.py all`
  (the 20 modules are already built in ~/okc_torch_ext; this pushes them).
- Local (sm_120, 1-slot ring, correctness + pipeline only): `dev/gpurun timeout 2700 .venv-judge/bin/python
  problems/moe_w4a16/round3/r3_run.py arms --local`, then `R3_DECIDE_LOCAL=1 ... r3_run.py --decide --local`.

## Gates run on the PC (2026-10-29, MEASURED; no box, no okc)

- **Preflight** (judge nvcc 13.0, `dev/tools/preflight.py`, logs in `pf/`):
  - r3_c1b vs c1b: `identical_device_code` True, all 10 kernels.
  - r3_nw16 vs r3_c1b: TINY / TINY2 / MID regs 95 / 95 / 96, 0 spills, war 2 / 7 / 8 (base 2 / 8-9 / 10); WGS / fallback identical.
  - r3_tg vs r3_c1b: TINY2 / MID regs 142 / 146, 0 spills, war 2 / 2; TINY / WGS / fallback identical.
- **Judge-image builds** (localwarm, `pf/warm_res.txt`): 20 / 20 modules built, every one STACK 0 / LOCAL 0. REG with the
  PRMT suffix: V1n 145 / 149 / 153 (= c1b), V1s 158 / 151 / 157, V1w 96 / 96 / 95, V1ws 96 / 96 / 96, V1z = V1n,
  V1t 145 / 154, V1ts 158 / 163 (bs 1 / 8 / 16).
- **Local sm_120 run** (`pf/local_arms.log`, `results_local/`; 1-slot ring, 6 rounds; timings NOT meaningful):
  - every arm's output passed `reference.check_implementation` at bs 1 / 8 / 16 (19 builds);
  - every stamped replay complete; the round-3 slots 21-24 / 27 are present for all CTAs in the TG builds and absent in
    the others; unit / segment / job-entry counts match the routing;
  - `--decide` ran end to end on the local stamps (verdicts INCONCLUSIVE as expected: 1 process, no clock samples);
  - GPU memory: the first attempt reached 13.6 GB (the full 256-expert reference weights stayed alive) and was stopped;
    `r3_run.py` now frees them in local mode (6.8 GB in total afterwards).
- **test_decide.py**: superseded, see the fix below (23 / 23).

## Round 3b (2026-10-29 ~21:30-22:30Z, orchestrator: more ideas in the same box run; KernelLab zzf reviewed 3a)

Three more dormant macros in r3_c1b.py (default builds still device-identical to c1b, and SASS-identical to the reviewed 3a
file; preflight) and four more arm kinds in the same `arms` job:

| arm | defines | role |
|---|---|---|
| V1r / V1rs | `OKC_RELDIET=1` (+ `OKC_STP=1`) | **Sonnet idea 2, release diet**: A credit = `__syncwarp` + `red.release.gpu` (no `__threadfence`), no helper tail fence, grid-barrier arrival = one `atom.release.gpu`. Output checked |
| V1a1 / V1a2 / V1a3 | `OKC_ABL=1 / 3 / 7` (bs 8 / 16) | **Sonnet idea 3 ablation ladder, TIMING ONLY** (wrong output by design, never shippable, own scratch, no output check): E1 no `inter` stores, + E2 no `ybuf` stores, + E3 no `ss` shuffles + atomic; the removed values' math is kept (opaque sink) |
| V1d | `OKC_STP=1` + `OKC_STPD=1` | **KernelLab D3 rider**: per-B-unit write-only stamp + the job -> pair table -> per-token last-B time |

Rules (registered before data; `r3_run.py` docstring):
- **RELDIET** (as Sonnet.md registered it): dcl = credit_lag(V1s) − credit_lag(V1rs) (helper credit stamp − A done, median
  CTA), dV = paired (V1n − V1r). GO: dcl ≥ 0.25 µs and dV ≥ 0.15 µs at bs8 and bs16 in both processes. FAIL: dcl < 0.10 µs at
  both shapes in both processes. INCONCLUSIVE otherwise; INVALID (overriding FAIL too) on a V1r / V1rs reference failure. dV guards against the
  credit stamp moving only because the fence moved.
- **ABLATION**: cut = paired (V1n − V1a3). GO: ≥ 1.5 µs at bs16 and ≥ 0.5 µs at bs8 in both processes. FAIL: < 0.5 µs at bs16
  in either. Increments E1 / E2 / E3 reported. Read against round 2c's H-HMIO INCONCLUSIVE (helper LDS +0.6 µs at bs16).
- **D3**: info only. Per shape: last-B time max / min over tokens, barrier pass, last exit, early-combine bound
  pass − max_t last_B − 0.5 µs.
- Not added (my call, 3b): Sonnet idea 1's V3p (a new stream kernel + claim / end-marker protocol, 2-3 h + review) and the
  paired-unit consumer (a hot-loop rewrite). V3p is the natural next falsifier if IDEA2 comes back GO.

PC gates for 3b (MEASURED, judge nvcc 13.0 / judge image):
- preflight r3_c1b (3b) vs c1b: identical device code, all 10 kernels; same SASS hashes as the reviewed 3a r3_c1b.
  r3_nw16 / r3_tg: SASS identical to their 3a versions.
- preflight r3_rel vs r3_c1b: **WARN by design** (fence change): MEMBAR 7 -> 17 (TINY2 / MID) / 31 (TINY) static. The
  base's three MEMBAR.SC.GPU (executed by all 32 helper lanes at the credit, the helper tail, thread 0 at the barrier)
  become lane-0 MEMBAR.ALL.GPU (+ MEMBAR.ALL.CTA) + REDG per credited job (the credit loop is unrolled: 7 static copies)
  and one MEMBAR.ALL.GPU + ATOMG at the barrier. war unchanged (2 / 9 / 10), regs unchanged. Memory-model review needed
  before any promotion (cumulativity of a lane-0 release after `__syncwarp` / `WS_JOIN` + `CTA_SYNC`).
- judge-image builds: 35 / 35 modules, every one STACK 0 / LOCAL 0 (`pf/warm_res3b.txt`). Ablation SASS (MID, MEASURED):
  E1 removes the 2 STG.E.U16 `inter` stores (2 opaque sink STGs added, never executed; MUFU unchanged = SiLU kept),
  E2 removes 8 `ybuf` STGs, E3 removes the 4 float atomics and 24 SHFLs.
- test_decide.py: superseded, see the fix below (23 / 23).
- local sm_120 run of the full 3b harness (`pf/local_build3b.log`, `pf/local_arms3b.log`; 1-slot ring, 6 rounds, timings
  NOT meaningful): all 34 local modules built; every CHECKED arm (V1n / s / w / ws / z / t / ts / r / rs / d) passed
  `reference.check_implementation` at bs 1 / 8 / 16, including the release diet; stamps complete; D3 decoded the per-token
  last-B times for 1 / 8 / 13 tokens with local pairs; `--decide` ran every section (INCONCLUSIVE as expected locally).
- jobs_r3.sh: per-process timeout 1500 s (the 30-min queue cap is the outer bound; with the warm push each process takes
  ~2 min, without it process 1 compiles ~35 modules, ~18 min).

## Fix after Kimi's review (2026-10-29 ~22:10Z, still before any data)

Review: `dev/research/review_morning_builds_kimi_2026-10-29.md`. No device-side blocker; the release-diet synchronization was
judged cumulative. One SHOULD-FIX in `r3_run.py --decide`, now done:
- **INVALID takes precedence over every other verdict, in every section** (IDEA1, IDEA2, RELDIET, ABLATION, D3). Before the fix
  a reference / stamp failure could still print STOP or FAIL. Order now: INVALID > missing data (INCONCLUSIVE) > GO > STOP /
  FAIL > INCONCLUSIVE (`_verdict()`).
- INVALID means any of:
  - a reference failure of the baseline V1n, or of an output-checked arm the section uses;
  - missing stamps of a stamped arm it uses;
  - a failed unit validation:
    - IDEA1: res-usage missing or V1w spills;
    - IDEA2: TG segment windows in < 50 % of the CTAs, or a non-finite a0 / gain;
    - RELDIET: credit stamps missing;
    - D3: < 90 % of the replays decoded;
  - an unsteady or missing clock record. This was "no GO" before; it now also blocks STOP / FAIL.
- D3 now prints an explicit `D3 VALID / INVALID / INCONCLUSIVE` status.
- test_decide.py: 23 / 23 synthetic cases. 11 of them are bad data plus a would-be STOP / FAIL:
  - ref, stamp and window failures per section;
  - a baseline V1n failure that invalidates all five sections;
  - a missing clock;
  - D3 decode / ref failures.
- Local check: `--decide` on the local 3b data prints INVALID everywhere. That is correct: no clock samples locally.
- Device files unchanged (r3_c1b / r3_nw16 / r3_tg / r3_rel): the 35 warm modules stay valid.

MD5 after the fix:

| file | md5 |
|---|---|
| r3_c1b.py | 60c0f715 |
| r3_nw16.py | 275ca5ec |
| r3_tg.py | 8ced9e9b |
| r3_rel.py | 6c80a760 |
| make_r3.py | 9b738884 |
| r3_run.py | 4da71a36 |
| jobs_r3.sh | 4add1525 |
| warm_r3.py | fdfffc0c |
| test_decide.py | f12c600e |
| README.md | this file |
