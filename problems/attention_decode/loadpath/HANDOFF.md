# full-q8 load-path research — HANDOFF

Owner: Kimi research sub-agent, Yannic-approved investigation. Local session resumed 2026-10-28 16:06 UTC; five-hour usage window ends 21:06 UTC. Research only: no production/frozen edits, no OKC, Git read-only.

## STATUS: FINAL — all planned measurements through 0481 complete; no candidate qualifies, hard3 unchanged

- MEASURED 0422 production-sized-smem control: normal cp d4 177.09 us; grid8 with the same two resident CTAs 178.48 us (no win), grid8 with three micro-only CTAs 167.98 us. D2/qunion/single-VT occupancy arms are slower (193.54–231.17 us), and single-VT still gets only three resident CTAs. The fast micro-only cp grid is not representative of hard3.
- MEASURED full-kernel 0438 (all legal arms reference-checked; `results/deep_summary.json`, `deep_profile0.json`): b16/b32 q8 base 98.192/181.520 us, exposed compute (base-nocomp) 6.240/6.672 us, merge+finalize (base-nofin) 8.176/8.304 us. Grid4/grid6 lose 7.2–18.7%; swaphalf loses 1.5–1.7%. b32 profile: grid wait mean 13.279 us / max 28.256, final work mean 1.346, slowest CTA tail 10.016 us. Q-stage+partition median 3.872 us; page-index ablation is noise. Tail was the target for the subsequent, now-completed assignment/yield/merge experiments below.
- Dynamic-chunk scheduler REJECTED before timing: `dynamic_lab.py` preflight has q8 222 spill stores/512 loads; UNR8=1 still 212/368. Do not queue those builds. 0432's earlier failure was only the 1056-split host guard; corrected to grid6 in 0438.
- MEASURED assignment 0447: SEGK=900 b32 180.640 vs base 181.264 us (−0.34%, A/A +0.23%) and b16 98.608 vs 98.672 (−0.06%, A/A −0.57%); SEGK0/300/1200 are worse and the 900 profile has a worse tail (14.272 vs 11.488 us). NO independent blocks: no robust win. Corrected profile shows red issue ~0.70 us and final work ~1.3 us; the critical tail is grid wait/scheduler imbalance. FPRO prologue stamps require one replay; five-replay FPRO differences are invalid and are not reported as Q-load measurements.
- MEASURED yield 0461: REJECTED, monotonic losses. b16 base/y32/y64/y128/y256 = 98.656/99.328/99.456/102.304/112.128 us; b32 = 180.896/183.408/185.392/191.104/208.976. Yield128 b32 tail grows to 23.104 us. No independent blocks. One-replay base FPRO: actual Q staging 0.768 us, partition 1.024, segment-list build 1.664, Q pass 0.608; Q load is not the main residual cost.
- MEASURED merge 0481 (every arm reference-checked): b16 base/nc2/nc4/lastcta/lastcta2/lastcta4 = 97.520/97.808/97.520/98.752/101.840/105.952 us; b32 = 180.592/181.312/181.440/181.952/185.472/188.656. A/A base2 = 97.952/181.424. nc2/nc4 no win beyond A/A; last-CTA finalize loses and extra copies make it worse. No independent blocks. 0463's host-only harness KeyError was fixed before this successful run.

Base: `../rebase/cand_vj_hard3.py` md5 `8c222e4322b21dd8276caeada0aea432`; measured starting evidence in `../fullq8/HANDOFF.md` (job 0341) and KB A-FQ8-*.

- Exact host-layout measurement: four-stage `Smem<8,true>` = 113,664 B, launch allocation = 114,688 B; five-stage = 131,072 / 132,096 B. Two five-stage CTAs therefore need 15,360 B reclaimed per CTA against the 228 KiB/SM budget.
- Five-stage fit found (MEASURED host layout, ESTIMATED until CUDA/runtime checks): remove 10,240 B of flat-unused fields, then union `q8s` with transient `kvst`/`cs`/`sn`/`ifreq` (their flat-producer lifetimes are disjoint). `results/layout_trim_qunion.txt`: launch 115,712 B/CTA, two CTAs 226 KiB, 2 KiB spare. V^T stays double-buffered; full and sliding both remain supported.
- Arbitrary TMA `tile::gather4` is rejected by ptxas for sm_90a (`results/gather4_sm90.log`, MEASURED compile-only). Larger 1-D bulk copies only help physically contiguous rows.
- `bench.py` + `run.py`: research-only real-page-table KV streams; vector LDG, 16 B cp.async, 128 B / grouped 1-D bulk, depth / CTA / split-grid sweeps, sorted and linear locality controls, checksum validation, cold-L2 graph replay, production hard3/nocomp anchors.
- v6 `bench.py`: the cp.async arm issues its four page-index loads independently before dependent K/V copies (avoids an artificial serial index chain). CUDA-13.0 preflight PASS, zero spills (`results/preflight.log`); local judge-image build PASS and pushed (`results/localwarm.log`). No candidate build or production change.
- MEASURED screen 0400 (b32q8, 12 cold-L2 graph reps, 63 checksum-valid arms; `results/screen_block90.json`, `screen.log`): cp.async d4/d5/d6 c2 = 179.18 / 179.66 / 179.55 us (3.657 / 3.648 / 3.650 TB/s): **no fifth-stage gain**. One CTA d8 = 255.38 us vs two-CTA d4 179.18. Best real arm = split-grid LDG 161.06 us, 4.069 TB/s; best cp.async grid arm 170.48 us, 3.844. Real/sorted/linear cp.async = 3.657 / 3.703 / 3.952 TB/s: contiguity matters, sorting does not. Distributed 128 B bulk = 1.601 TB/s, serial = 0.525; not competitive.
- MEASURED 0404, three independent processes × 15 reps × four shapes, 72 checksum-valid arms (`results/summary.md`): b32q8 production base/nocomp 181.440 / 175.552 us; cp d4/d5/d6 180.256 / 180.736 / 180.512 us (no deeper-ring win); best cp grid 171.392 us (3.846 TB/s); best LDG grid 162.656 us (4.053 TB/s). B16q8 base/nocomp 98.064 / 91.744, best LDG 82.192. B32q1 base 166.624 vs best LDG 163.008: only 2.2% headroom. Real/sorted/linear cp = 3.658 / 3.700 / 3.949 TB/s. Distributed 128 B bulk = 1.600 TB/s; serial = 0.526.
- MEASURED NCU 0405 (`results/ncu_summary.json`): best LDG 4.074 TB/s; real/sorted/linear cp 3.679 / 3.710 / 3.905; all real arms read ~660.5 MB, issue 14–16%, LG/MIO throttle zero. No hidden DRAM amplification or producer-issue bottleneck.
- MEASURED 0418 matched LDG: real/sorted/linear = 160.56/160.77/150.45 us (4.066/4.060/4.339 TB/s); physical contiguity, not sorting, explains the remaining gap to 4.45 TB/s bulk. 0422 is the production-sized-smem negative control above. Screen 0400 is preserved separately because 0404 rewrote block0.

Final deliverable: `dev/research/ATTN_FULLQ8_LOADPATH_2026-10-28.md`, with measured/estimated labels, per-shape outcomes, ranked designs, and raw microbenchmark numbers. No candidate adopted.

## Files

- `README.md`: experiment semantics and reproduce commands.
- `bench.py`, `run.py`, `warm.py`: checked streaming microbenchmark and build.
- `smem_layout.cpp`, `results/smem_layout*.txt`, `results/layout_*.txt`: exact field layout and compile-only reclamation arithmetic; overlays are ESTIMATED until lifetime-checked in CUDA.
- `job_measure.sh`, `job_ncu.sh`, `analyze.py`: three independent blocks, selected NCU arms, summary.
- `make_deep.py` → `deep_lab.py`; `deep.py`, `deep_analyze.py`: full-kernel ablations and per-CTA timestamps.
- `assignment.py`, `yield.py`, `merge.py` and `make_*.py` / `job_*.sh`: reference-checked assignment, yield and merge experiments with preflight/warm logs. `dynamic_lab.py` / `dynamic_unr1_lab.py` are preflight-rejected and must not run.
