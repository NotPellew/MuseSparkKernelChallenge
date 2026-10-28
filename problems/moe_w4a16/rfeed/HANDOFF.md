# R-FEED handoff

Status 2026-10-28: **FROZEN, ready for review; do not submit.** Exact file `problems/moe_w4a16/rfeed/cand_rfeed_ns4_h3_m384.py`, md5 **`6fa0856637e54e1bda5f7f6c9d693749`**, generated from actual hard3 md5 `f85f44d2770cd576e65f599e93fe8400`. Judge `9ccfcb4966f4400c`: **PASS 2.2954604452× [2.2610285385, 2.3298923519]**, prepare_s **212.968**, 5/5. Independent lab: **bs32 0.9898 [0.9841, 0.9955], REAL WIN**, no REAL LOSS, A/A ±0.48%; aggregate NOISE. `0180`/`0182` full correctness and M=385 empty-tail pass; `0188` 2,000-replay soak has clean WGS shapes/counters, synccheck 0, memcheck 0; `0189` confirms only the inherited small-M ≤5.71e-5 class. The dev queue is idle and no background task remains.

- `0067-rfeed-ns4-ab2` is ONE summary block: bs32 ratio mean 1.00961 / median 0.99495, base 136.304 us / NS4 134.496 us, prepare_s 214.880. Initial guards passed; the later full suite failed at bs32 (0.8735) and bs24 (0.8473). It cannot decide adoption alone.
- New team rule supersedes ratio <= 0.97: >= 3 (prefer 5-6) independent paired processes plus a separately built A/A base copy, then `dev/tools/abstat.py`. Any REAL WIN counts if no REAL LOSS and correctness, soak, and sanitizers pass (`dev/kb/infra.md:150-163`).
- `0108-rfeed-focus2` PASS: 24 alternating base/NS4 replays at each bs24/32, fresh-after-mixed reference checks, and both counter layouts all clean. This rules out an immediate mixed-layout defect but not the extended 0067 failure.
- Lab-only failures fixed without kernel changes: `0066` missing global `os`; `0088` recursive counter wrapper; `0089` started before that wrapper fix; `0109` A/A mode-2 tuple indexing. No failed attempt produced a usable block.
- `0117-rfeed-block-smoke2` PASS: every A/B and A/A path, all reference/counter checks, and fresh-after-mixed calls; wrote `results/smoke.json`. (`0114` found the A/A correctness-tuple flattening, fixed before 0117.) `0137-rfeed-ns4-blocks3` completed all five full blocks; fresh bs32 ratios are 0.97979 / 0.98051 / 0.98139 / 0.99414 / 0.99215, so the win is not a one-process outlier. Stats candidate remote md5 `64d1c8e73267f4d2a0f328bac88fb1ff`; original lab md5 `1a81345344ac9f77d21c705fdbc495b4`.

## STEP 0 evidence

The orchestrator's first labels used the wrong shape indices: TASK.md orders shapes `(1,16,32,8,128,256)`, so index 2 is bs32 and index 3 is bs8. Raw `[profile_one]` lines confirm the mapping.

- `0046-rfeed-vj-moe-ncu-i2` = **bs32 WGS**: 148.448 / 151.488 / 153.088 us; 517.34-517.36 MiB read; 3.65 / 3.58 / 3.54 TB/s; DRAM 74.09-76.37%, SM 59.35-61.07%. Long-scoreboard is 17.9% of stall cycles; one-wave SM-idle/tail proxy 5.0%; no spills. This is below the 3.8 TB/s threshold and has feed headroom: initial GO at bs32 only.
- `0055-rfeed-vj-moe-ncu-bs16` = **bs16 MID**: 110.720-112.480 us; 377.42-377.78 MiB; 3.52-3.57 TB/s; long-scoreboard only 7.1%, with barrier/wait dominant. No feed-only change.
- `0047-rfeed-vj-moe-ncu-i3` = **bs8 skinny**: 50.592-52.896 us; 162.15 MiB; 3.21-3.36 TB/s; long-scoreboard 8.4%, with barrier/wait dominant. No feed-only change.

Artifacts: `h200/results/dev_20261028/spec/`.

## Frozen implementation and judge record

Only bs17-32 WGS deepens the weight ring from three to four contiguous 36,864-byte TMA slots. `FT_T=32` halves the maximum x slot so NS4 fits shared memory; base `MMAX=384` is retained. Consumer, combine, arithmetic, and all other shape paths are unchanged. Optional lab/A/A modes are off in the frozen run. The earlier MMAX=32 lab was rejected for deterministic bs24/32 failures.

Judge `9ccfcb4966f4400c`, one of at most 3 R-FEED checks used:

| bs | our median us | SGLang us | speedup |
|---:|---:|---:|---:|
| 1 | 25.767 | 77.088 | 2.992 |
| 16 | 95.912 | 187.280 | 1.953 |
| 32 | 133.913 | 214.016 | 1.598 |
| 8 | 69.700 | 151.184 | 2.169 |
| 128 | 185.461 | 473.872 | 2.555 |
| 256 | 223.522 | 631.952 | 2.827 |

Profiles: `rfeed/profiles/cand_rfeed_ns4_h3_m384.9ccfcb4966f4400c.{json,txt,log}`. The judge check confirms correctness/no large regression; the independent lab decides the small win. Raw `results/h3_ab.json` and verdict `results/h3_ab_analysis.json` preserve five A/B + five A/A blocks.

## Reproduction / next owner

Generate the exact frozen source with:
`python3 problems/moe_w4a16/rfeed/make_rfeed.py --src problems/moe_w4a16/rebase/cand_vj_hard3.py --mmax 384 --out problems/moe_w4a16/rfeed/cand_rfeed_ns4_h3_m384.py`

Verify md5 `6fa0856637e54e1bda5f7f6c9d693749`. Do not edit the frozen file during review. Full analysis and failed-lab history are in `rfeed/NOTES.md` and `dev/kb/moe_w4a16.md` R-FEED rows. Never `okc submit` or withdraw from this lane; the orchestrator handles submits after independent reviews.
