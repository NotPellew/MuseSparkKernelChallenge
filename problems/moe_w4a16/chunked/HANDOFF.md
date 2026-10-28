# MoE chunked A → B readiness

Owner: implementation sub-agent, 2026-10-28. Five-hour window. Git read-only; no submit or withdraw; at most two MoE `okc check` runs.

## Base and evidence status

- Started from `rebase/cand_vj_hard3.py`, preserving K1, K6, K7 and the four TMA-refill fences. The frozen source was not edited.
- `cand_chunked_base.py` is the A/B base copy. `cand_chunked.py` is the experimental candidate.
- MEASURED from prior jobs, not this lane: constant-lane job 0285 found phase-A/grid-barrier spread; decode job 0252 found the A→B bubble. See `constant/HANDOFF.md` and `decode_layer/rebase/ROOFLINE_np2b.md` §8 OP1.
- Source inspection MEASURED: WGS already has per-(job, 256-column stage) `doneAs` counters, with eight warpgroup arrivals required. Its consumer warps still execute their local A range before their B range. Skinny and fat non-WGS paths instead wait for all of a job's phase-A output through `doneA`.
- Public reference, read-only and never executed: HazyResearch/Megakernels (MIT) publishes each up/gate output block under its reduction-chunk counter and down-projection waits on its own reduction block; Cursor mixture-of-kittens (Apache-2.0) publishes hidden row blocks and has down GEMM wait on the required block count. Ideas only; no code copied.

## Design being tested

Use sixteen 256-column readiness counters per job for non-WGS paths.

- Skinny A publishes one arrival per 16-row unit (eight activated columns); each counter is ready at 32. A phase-B warp waits only for the counters covering its 256- or 512-column K slice, then loads exactly as before. Publications are grouped at chunk boundaries, not emitted per unit.
- Fat A publishes one arrival per 256-row unit (128 activated columns); each counter is ready at 2. Phase B acquires immediately before each 256-K x stage instead of waiting for all 32 units at unit entry.
- Publication uses writer fences, CTA/warp ordering as applicable, `red.release.gpu`, and consumer `ld.acquire.gpu`. The global proxy fence is kept on the publication path as requested; existing K6 WGS fences are unchanged.
- WGS keeps its existing 16 × 256-column `doneAs` counters and K6 publication path. No reduction reorder is introduced in any path. Dead `doneA` bookkeeping was removed after the first smoke pass.

## Evidence and current jobs

- MEASURED local CUDA 13.4 sm_90a compile: TINY/TINY2/MID/WGS and the non-WGS fallback all compiled. Scored variants have zero ptxas spills; WGS remains at 96 registers. This is a syntax/register check only, not H200 execution.
- MEASURED local judge compiler nvcc 13.0.88 (`~/.local/cuda13.0/nvcc13`), device-only sm_90a `-cubin`: TINY/TINY2/MID/WGS and non-WGS fallback all compile. Registers: TINY/TINY2 151, MID 155, WGS 96, all with zero spills. Fallback retains its inherited 255-register/spill class. SASS dumps under `results/judge13/` show `REDG.E.ADD.S32.STRONG.GPU`, `LDG.E.STRONG.GPU`, and `FENCE.VIEW.ASYNC.G`; the repo's filtered-glibc-header shim was used only for the local compile, not shipped or synced.
- MEASURED H200 job `0377-kimi-chk-chunked-small`: CUDA 13.0 build passed in 176.934 s and SMALL_SMOKE_OK at M=1 normal/skewed, 4, 8 normal/skewed, and 16; every reference check passed (relative L2 2.411e-3 through 2.671e-3). This ran the algorithm before dead `doneA` bookkeeping removal, not the exact final bytes.
- Current candidate md5 `1901e886d1db37022dfce4f92231a53f`; base copy remains hard3 md5 `f85f44d2770cd576e65f599e93fe8400`. Exact-final smoke rerun: `0384-kimi-chk-chunked-small2` (queued behind other lanes at last report).
- `run_ab.sh` uses five A/B + five A/A blocks, 24 reps, and adds M=385 to the six scored shapes. `phase_spread.py` compares matched debug builds with five cold-L2 graph replays per shape. `run_gate.sh` covers changing-input soak, the M=385 empty-local tail, synccheck, and memcheck. These have not run yet.
- Infrastructure: the VM stopped during the queue. Two subsequent starts failed with cloud `NotEnoughResources`; another start was aborted. `devbox_ensure.sh` then reported its one-start-per-hour cooldown. Jobs `0384` (exact-final smoke) and `0385` (gate) remain queued in the worker's persisted queue, not measured.
- MEASURED judge check `9fafbf036acf446b`, exact candidate content hash `9f55ebc4c643ce17414b7c7250c287732b45bb85a7f3d2091d041ddc6bf195bb`: all five correctness tests passed; **2.27477× [2.24065, 2.30890]**, score_us 5912.0139, prepare_s 166.121. Per-shape speedups: bs1 2.83574, bs8 2.14386, bs16 1.94855, bs32 1.61717, bs128 2.55602, bs256 2.82968. This is 0.93% below the prior hard3 judge draw (2.2961×), inside the 2% MoE judge-noise band: not an A/B verdict and not evidence of a real loss.
- One permitted MoE `okc check` remains; no submit or withdraw. No candidate is frozen. Full box A/B, spread, soak, and sanitizer evidence is still required before an adoption decision.

## Results (run by Opus #1 for the orchestrator, 2026-10-28 18:35 UTC) — MEASURED
- 0442 `run_ab.sh` (5 blocks + A/A, Holm per shape): **REAL LOSS**.
  * Scored six: 1.0135 [1.0115, 1.0155]; bs1 1.0637 REAL, bs8 1.0238 REAL, bs16 / 32 / 128 / 256 / 385 noise.
  * Analysis: results/chunked_ab_analysis.json.
- 0443 `phase_spread.py`: chunked lets B start earlier at bs8 (first B 52.5 vs 55.0 µs) but B finishes later
  (79.6 vs 78.6). At bs1 nothing moves (first B 25.6–26.1 µs, after the last A finish 23.6–24.6).
  * results/phase_spread.json.
- Preflight vs the base: WARN for the expected publication fences, and the fallback build's spill 4 -> 8. war equal to
  the base (9 / 9 / 10 / 3).
- Verdict: rejected (dev/kb/moe_w4a16.md M-CHUNK).
