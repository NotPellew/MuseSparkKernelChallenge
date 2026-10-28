# R-FEED notes

## STEP 0 decision: GO at bs32 WGS only; no feed-only work at bs8/16

Evidence is from the unmodified vjeux source on the H200 dev box, graph-node ncu with cold caches. The first two queued labels used the wrong shape indices: `TASK.md` orders the shapes `(1,16,32,8,128,256)`, so job `0046` (index 2) is bs32 and job `0047` (index 3) is bs8. Job `0055` (index 1) supplies the missing bs16 measurement. Raw artifacts: `h200/results/dev_20261028/spec/`.

| shape / job | kernel | duration us | DRAM read | read TB/s | DRAM % | SM % | long-scoreboard share | one-wave SM-idle/tail proxy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bs32 / `0046-rfeed-vj-moe-ncu-i2` | WGS, 132 x 576, 96 regs | 148.448 / 151.488 / 153.088 | 517.34 / 517.36 / 517.36 MiB | 3.65 / 3.58 / 3.54 | 76.37 / 74.86 / 74.09 | 61.07 / 59.86 / 59.35 | 17.9% | 5.0% |
| bs16 / `0055-rfeed-vj-moe-ncu-bs16` | MID skinny, 132 x 288, 153 regs | 111.488 / 112.480 / 110.720 | 377.78 / 377.75 / 377.42 MiB | 3.55 / 3.52 / 3.57 | 74.19 / 73.56 / 74.65 | 50.95 / 50.48 / 51.29 | 7.1% | 6.3% |
| bs8 / `0047-rfeed-vj-moe-ncu-i3` | skinny, 132 x 288, 149 regs | 51.008 / 52.896 / 50.592 | 162.15 MiB each | 3.33 / 3.21 / 3.36 | 70.28 / 67.67 / 70.75 | 46.20 / 44.79 / 46.68 | 8.4% | 5.9% |

The stall share is each reason's ratio divided by the sum of all 20 stall ratios in the fast report, not a direct time percentage. bs32's full stall total is 7.15 cycles/issued instruction: long_scoreboard 1.28 (17.9%), not_selected 1.27, selected 1.00, gmma 0.83, math_pipe_throttle 0.78, wait 0.71, barrier 0.39. bs16's long_scoreboard is only 0.30 / 4.25; wait and barrier each contribute 0.62 (14.6%). bs8's long_scoreboard is 0.38 / 4.51; barrier contributes 0.73 and wait 0.61. Thus bs32 has a credible feed/latency component; bs8/16 do not justify feed-only changes.

The full bs32 report shows 3.58 TB/s, DRAM 74.44%, SM 60.46%, ALU as the busiest compute pipeline at 48.4%, no spills, and one wave. Its average SM active cycles are 249,769.85 / 262,929 elapsed cycles (95.0%); the 5.0% complement is an SM-idle/tail proxy, not a per-CTA phase timer. Corresponding proxies are 6.3% at bs16 and 5.9% at bs8. The whole-graph ncu rows are inconsistent with the node timings and are not used.

### Work/byte distribution from source

- All weight feeds already use contiguous 36,864-byte `cp.async.bulk` TMA copies. This is not an LDG-to-TMA lead.
- bs32 WGS uses three weight slots and cost-weighted stream-K stage ranges (`cand_vj_hard2.py:2533-2546`, `:2743-2770`, `:3140-3171`). Every stage has the same 36 KiB of weights, but CTAs deliberately receive different stage/byte counts according to job n-tile cost. Equal-byte assignment would disturb the compute balance. The ncu reports have no per-CTA byte histogram; none is claimed here.
- bs16 MID uses split skinny jobs and equal unit-count ranges. Each unit is 36 KiB, so static feed bytes already differ by at most one unit per phase. Its hot-expert re-streaming and helper/epilogue barriers are different problems from feed depth.
- At 3.54-3.65 TB/s, bs32 is below both the 3.8 TB/s go/no-go threshold and the 3.84-4.05 TB/s touched-expert TMA probe range (`aa9d638b`). Feed headroom is about 4-7% to 3.8 and 5-14% to the probe range; it is not evidence for a guaranteed 5-10% end-to-end win.

## Variant chosen for STEP 1

Build only a bs17-32 WGS lab variant, starting from `rebase/cand_vj_hard2.py` md5 `4fdf3674fbad4ac4ddcbd160d08cc110`; all other scored paths stay byte-for-byte on the existing extensions. Deepen the WGS weight ring from three to four 36 KiB slots. Specialize that variant to `FT_T=MMAX=32`, which halves its maximum x slot from 32 KiB to 16 KiB and shrinks its Smem routing arrays; this makes the extra weight slot fit without dropping an x ring slot or changing arithmetic, consumer, combine, fences, cooperative launch, or `WS_JOIN`.

Stock WGS uses 231,168 dynamic shared bytes and has only 1,280 bytes free below the 232,448-byte limit, so simply changing 3 to 4 cannot run. The specialization is required for shared-memory feasibility, not for scoring or precision. Base and NS4 are timed by alternating cold-L2 graph replays inside `prepare()` on identical inputs. The original fixed 0.97 adoption threshold was retired by the team rule below; no judge check has been spent.

## 0067: one paired block, not a statistical verdict

`0067-rfeed-ns4-ab2` ran three inputs per shape, six paired rounds with order reversal, and nine timed replays per sample. The times below are medians over all samples; ratio_mean / ratio_median are over the paired per-sample ratios. It is imported into the final abstat input as one summary block, not treated as independent processes.

| bs | base us | NS4 us | ratio mean | ratio median | output rel L2 |
|---:|---:|---:|---:|---:|---:|
| 1 | 25.696 | 25.472 | 0.99809 | 0.99935 | 1.379e-7 |
| 16 | 81.856 | 81.968 | 1.00027 | 0.99961 | 6.759e-6 |
| 32 | 136.304 | 134.496 | 1.00961 | 0.99495 | 0 |
| 8 | 67.328 | 67.232 | 0.99692 | 0.99722 | 6.869e-8 |
| 128 | 195.392 | 195.376 | 1.00014 | 1.00124 | 0 |
| 256 | 224.144 | 224.960 | 1.00026 | 1.00151 | 0 |
| 17 | 90.288 | 87.728 | 0.99695 | 1.00452 | 0 |
| 24 | 113.616 | 111.840 | 1.01752 | 1.00576 | 0 |
| 33 | 113.504 | 113.520 | 1.00017 | 1.00069 | 0 |
| 64 | 183.264 | 181.616 | 0.99682 | 1.00018 | 0 |

Prepare occupancy was one block/SM and cooperative for every module, including NS4. All initial guards passed and `fallback_ms=none`; cold prepare_s was 214.880. The subsequent full reference suite failed at bs32 (relative L2 0.8735) and bs24 (0.8473), so this run cannot be adopted regardless of its timing.

`0108-rfeed-focus2` then passed 24 alternating base/NS4 graph replays at each bs24/32, fresh-input calls afterward, reference checks, and both base and MMAX=32 counter layouts (`FOCUS ALL OK`). Thus there is no immediate mixed-layout defect; the longer independent blocks retain post-replay and fresh-input checks to cover the 0067 failure mode.

## Current decision protocol (supersedes the old 0.97 gate)

`dev/kb/infra.md:150-163` requires at least 3 (prefer 5-6) independent paired processes, a separately built A/A base copy, and `dev/tools/abstat.py`. A REAL WIN is adoptable however small if no shape is a REAL LOSS and correctness, soak, and sanitizers pass. `cand_rfeed_ns4_stats.py` adds the lab-only A/A module under `RFEED_AA=1`; it is not part of a frozen prepare. `block_rfeed.py` writes raw paired samples and correctness rows, and `merge_rfeed.py` combines 0067 plus five fresh blocks. The abstat self-test passes.

## 0137 + abstat: REAL WIN at bs32, no REAL LOSS, correctness still blocked

`0137-rfeed-ns4-blocks3` completed five fresh processes (36 paired samples per shape per process) plus the separately built A/A base copy. `results/ns4_ab.json` contains 0067 plus those five A/B blocks and five A/A blocks. `python3 dev/tools/abstat.py` produced `results/ns4_ab_analysis.json`:

| shape | NS4/base | 95% CI | verdict |
|---|---:|---:|---|
| 1 | 1.0013 | [0.9966, 1.0059] | NOISE |
| 8 | 0.9997 | [0.9983, 1.0012] | NOISE |
| 16 | 1.0000 | [0.9993, 1.0007] | NOISE |
| **32** | **0.9871** | **[0.9795, 0.9948]** | **REAL WIN** |
| 128 | 1.0001 | [0.9987, 1.0015] | NOISE |
| 256 | 1.0011 | [1.0007, 1.0016] | NOISE (effect below A/A band) |
| 17 | 0.9981 | [0.9893, 1.0069] | NOISE |
| 24 | 0.9973 | [0.9897, 1.0050] | NOISE |
| 33 | 1.0001 | [0.9988, 1.0013] | NOISE |
| 64 | 0.9997 | [0.9991, 1.0003] | NOISE |

Overall weighted geomean is 0.9982 [0.9965, 0.9999], NOISE; A/A geomean 1.0002 and band ±0.38%. `regressions=[]`. The targeted bs32 effect is a real ~1.29% win under the team rule, not just replay noise.

Every block's post-replay reference checks and counters passed, but fresh-after-mixed failed in block 4 at bs24 (0.3797) and block 5 at bs24 (0.2608) and bs32 (0.4576). Therefore NS4 is not adoptable in its hard2 form. Review finding 1 (`REVIEW_moe_hard2_correctness_astra_2026-10-28.md`) independently requires the WGS global generic-to-async publication fence on this path. `cand_rfeed_ns4_k6.py` (md5 `1839a4bedcb08b03aaceb214a01d7820`) applies the decode lane's K6 global fences and K7 empty WGS range in the rfeed lab only, with fresh extension names.

## K6, MMAX=384, and actual hard3

K6 alone does not repair the deterministic failures: `0161-rfeed-k6-correct` repeats bs32 0.8735 and bs24 0.8473. Its five-block speed result is nevertheless a REAL WIN at bs32, 0.9828 [0.9783, 0.9873], with no REAL LOSS and A/A ±0.67% (`results/k6_ab_analysis.json`). This separates fence cost from the layout bug.

`FT_T=32` alone frees enough shared memory for NS4. Keeping the base `MMAX=384` avoids the reduced routing/scratch layout. `0180-rfeed-m384-correct` passes all mixed replays, the exact M=385 empty-tail case, and the full suite (`ALL OK`). The earlier MMAX=32 failures were therefore my specialization bug, not evidence that the hard2 publication fence is unnecessary.

Actual hard3 (md5 `f85f44d2770cd576e65f599e93fe8400`) was then used as the source for `cand_rfeed_ns4_h3_m384.py` (md5 `6fa0856637e54e1bda5f7f6c9d693749`). `0182-rfeed-h3m384-correct` again passes mixed replay, fresh-after-mixed, M=385 remote-only-tail, and the full suite. All five `0184` block processes also have clean reference and counter results.

`results/h3_ab_analysis.json`, five hard3 A/B blocks + five A/A blocks:

| shape | NS4/base | 95% CI | verdict |
|---|---:|---:|---|
| 1 | 1.0040 | [1.0000, 1.0080] | NOISE |
| 8 | 0.9989 | [0.9979, 0.9999] | NOISE |
| 16 | 0.9995 | [0.9993, 0.9998] | NOISE |
| **32** | **0.9898** | **[0.9841, 0.9955]** | **REAL WIN** |
| 128 | 0.9998 | [0.9986, 1.0010] | NOISE |
| 256 | 0.9998 | [0.9990, 1.0007] | NOISE |
| 17 | 1.0034 | [0.9854, 1.0218] | NOISE |
| 24 | 0.9977 | [0.9855, 1.0100] | NOISE |
| 33 | 1.0008 | [1.0000, 1.0016] | NOISE |
| 64 | 1.0005 | [0.9999, 1.0011] | NOISE |

Aggregate 0.9986 [0.9970, 1.0003], NOISE; A/A ±0.48%; `regressions=[]`. The hard3/MMAX=384 candidate has a real ~1.02% bs32 win and no real regression.

## Final validation and freeze

`0188-rfeed-h3-soak-san` completed 2,000 replays per scored shape: bs32/128/256 have zero mismatching replays and zero counter errors; synccheck and memcheck both report 0. `0189-rfeed-h3-soak-mag` confirms the inherited small-M block-0 class with max relative L2 5.71e-5, sampled mismatches passing reference, and bs32 stable. The exact M=385 empty-tail regression also passes (`reference_ok=True`, `last_row_zero=True`).

One judge check was spent (no second or third): `9ccfcb4966f4400c`, **PASS 2.2954604452× [2.2610285385, 2.3298923519]**, prepare_s **212.968**, 5/5. Per-shape medians: bs1 25.767 us, bs8 69.700, bs16 95.912, bs32 133.913, bs128 185.461, bs256 223.522. It confirms correctness/no large regression, not the small lab win.

`cand_rfeed_ns4_h3_m384.py` is **FROZEN for review**, md5 **`6fa0856637e54e1bda5f7f6c9d693749`**, byte-identical to the checked file and generated from actual hard3 md5 `f85f44d2770cd576e65f599e93fe8400`. Optional lab and A/A modes are off. No submit or withdrawal. The full resume record and reproduction command are in `rfeed/HANDOFF.md`.
