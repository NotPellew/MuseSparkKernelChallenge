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
| test_decide.py | CPU test of `--decide` on synthetic data (7 cases: GO / STOP / INCONCLUSIVE / no clock / ref fail) |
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
  STOP: > −0.5 µs at bs16 in either process. INCONCLUSIVE otherwise. INVALID (no GO): a V1w / V1ws reference failure,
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
  and min ≥ median − 60 MHz. Missing samples -> no GO.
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
- **test_decide.py**: 7 / 7 synthetic cases give the expected IDEA1 / IDEA2 verdicts.
