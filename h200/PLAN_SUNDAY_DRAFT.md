# Sunday 2026-10-25: H200 plan, DRAFT (refine Saturday evening from Saturday's REPORT.md)

> **SUPERSEDED (2026-10-24 ~14:20 UTC) by `h200/PLAN_NEXT.md`** (one plan for 60 or 120 minutes on the current board files; `--day next` is now the default). Kept for reference: the needs_code tables below are still the research backlog; `--day sunday` still runs this plan.

Sunday is the last rental. The order is fixed by one priority: **every file we will submit runs its tests on the H200
and gets a nearby-shape check before anything else.** The final review reruns the scored and nearby shapes, and
withdraws entries that are much slower on nearby shapes. Sunday's prototypes come next, then design profiles.

Run order: `h200/order_sunday.txt` (with `@cut` marks for 60 and 120 minutes). Start command:

```bash
bash h200/prep_rental.sh --day sunday --minutes 60 --pull-min 2      # restarted VM: image cached -> ~2 min setup
bash h200/rental_start.sh okc-h200 --day sunday --minutes 60         # or --minutes 120 (user okc, not root: ssh_setup.sh)
```

- **Same VM restarted (preferred):** the image, the compile caches (`h200/results/.cache`, so first runs start warm)
  and Saturday's results are still on disk. Probes plus container setup take about 2-3 min.
- **New VM:** the pull adds 8-10 min. Treat a 60-minute rental as about 45 min of run_all.
- Saturday's SGLang timing cache is on the restarted VM. The Sunday calibrations overwrite it first, so no Sunday
  number is compared against Saturday's SGLang times.

## 60-minute version (run_all budget ~53 min on a restarted VM)

| r (min) | items | est | decides |
|---|---|---|---|
| 0-2 | P0 (stats, probe_gpu, Triton) | 1.7 m | drift vs Saturday's P0 |
| 2-7 | bf16.sun.calib.submission (+ bf16.sun.calib.r2g if G passed), attention.calib.c1_frozen | 5-7 m | fresh bias; SGLang/FA3 caches for the --no-baseline tournaments |
| 7-15 | decode.sun.tests_coldcompile_lead_nw, decode.sun.duel_all12_f2r2d_nw_vs_lead (+ f3) | 8 m | the decode file to submit: real FA3/C1/h128 paths, cold compile, then f2 vs lead on all 12 shapes |
| 15-25 | bf16.sun.tournament: 10_r2g (incumbent, 0 s if calibrated), 20_r2g2, 30_* G3, 50_* wgmma, F's sweep if F never returned; paired duel at > 0.3% | 7-10 m | the bf16 file to submit |
| 25-29 | attention.sun_lead_vs_r2a_frozen (only if the lead changed since Saturday's S1, else `--skip`) | 4 m | attention file to submit |
| 29-36 | prefill.sun.f1_full8 (only while F1's check has not passed: auto-disabled once it passes) | 7 m | prefill file to submit |
| 36-41 | attention.sun_tournament (frozen leads incl. 05_r2d / 30_v2), prefill.sun.tournament_new (if prototypes) | 5 m | |
| 41-53 | nearby: bf16.sun.nearby_full.r2g (4 m), attention.sun_nearby_lead (3.3 m), moe.nearby.sun_r8_vs_inc (2.5 m; the r8 lead, round 3), decode.sun.nearby_lead_nw (4.3 m), prefill.sun.f1_nearby (3.3 m) | 17 m | submit-safety of every file above (rules: bf16 geo >= 1.10 and min >= 0.97; attention every shape >= 1.00x; moe geo >= 0.98 and no shape < 0.97; decode >= 1.00x and <= 15% below the nearest scored shape; prefill >= 0.97x) |

The planner run (`run_all --dry-run --budget 52m --plan-name sunday --order h200/order_sunday.txt`) fits through
`moe.nearby.sun_r8_vs_inc`. Decode and prefill nearby fall past the line. When the bf16 tournament has no new
files, or attention S1 is skipped, they move up.

## 120-minute version (run_all budget ~110 min)

All of the 60-minute version (~58 min with every nearby item), then:

| r (min) | items | est |
|---|---|---|
| 58-62 | decode.sun.tests_coldcompile_f2r2d_nw | 4 m |
| 62-67 | decode.sun.calib_all12_lead (decode bias, all 12 shapes) | 5 m |
| 67-70 | prefill.sun.r2e_moe_sweep (needed: the old r2e check 9268a22a failed, its tables never came back) | 2.5 m |
| 70-86 | ncu design profiles for the next round: bf16 poo256_full, attention v32_full_h128, decode d32s, moe r8_bs256, prefill g1_full | 15 m |
| 86-98 | decode.sun.tune_r2e_on_h200 (third sweep; a key picked by >= 2 of 3 sweeps goes into the next freeze), moe.lab.sun_r7c8_sweep | 12.5 m |
| 98-110 | remaining profiles (bf16 qkv32 / rou256, decode nsys, attention sd32 / sv16 chain) | 12 m |
| after | SGLang-kernel ncu comparisons, k1pdl duel, moe incumbent nearby, cold compile, flush/gate checks, compress Sunday items once built | - |

## What Saturday changes in this draft (fill in Saturday evening)

| Saturday result | Sunday change |
|---|---|
| bf16 calibration off by > 3% | move `bf16.sun.flushgate.submission` to the top of the test part |
| G passed (or failed) | the manifest switches by itself (calib.r2g becomes the tournament's incumbent; G failed: lead E, and skip `10_r2g` / `20_r2g2` with `--skip`) |
| bf16 ncu: m>=128 cuBLAS below the roof | the wgmma swap-AB cluster split-K GEMM gets written tonight, dropped as `h200/candidates/bf16_proj/50_*.py` (the Sunday tournament glob picks it up) |
| bf16 ncu: m>=128 at the roof | router m>=64 hi/lo kernel instead (also `50_*.py`) |
| moe r8 passed Saturday (fused ok, k3_hoisted=0, duel >= 1.03, nearby >= 0.97) | keep `moe.nearby.sun_r8_vs_inc` (judge reps); `moe.sun_tournament_r3` only for the round-3 twins Saturday did not decide (--skip the rest) |
| moe r8 fell back / k3_hoisted > 0 | skip every r8 item; the MoE track fixes the load first (sass_dep.py with the image's nvcc), Sunday re-runs `moe.sat_r8_vs_inc` + `moe.sat_sass_k3_r8` by name |
| moe bulkring S1_GO / ncu bs32 says bytes in flight | MoE prototype K1 bulk ring, dropped as `candidates/moe_w4a16/[1-9][0-9]_*.py`: `moe.sun_tournament_r3` picks it up (vs the r8 lead) |
| attention r3: 13_/14_ won (rule 5) | Sunday's attention lead = that file (write it into `candidates/attention_decode/LEAD.txt`); `attention.sun_tournament` reads round3/1[0-9]_* (5 files, ~13 min): `--skip` the files Saturday's duels decided (usually 11_, 12_ and the loser of 13_/14_) |
| quack probe H1_GO | prefill T=753 grouped W4A16 prototype `41_*.py` (needs code; `prefill.sun.tournament_new` picks it up) |
| bf16 T5 H5_CONFIRM / lsk_bytes >= 1.5 | the matching bf16 needs_code item below moves to the top of tonight's work |
| prefill probe: D go | prefill prototype `41_f1_w4.py` (picked up by `prefill.sun.tournament_new`, glob `4*_*.py`) |
| prefill F1 passed | `prefill.sun.f1_full8` disables itself; nearby stays |
| attention S1 picked a lead | write its path into `h200/candidates/attention_decode/LEAD.txt`; skip `attention.sun_lead_vs_r2a_frozen` if it is the file S1 already ran |
| attention S2 winners | refreeze `30_r2c_frozen_v2.py` (attention notes: `_build_f2.sh --src cand_r2c.py ...`); the sun_tournament glob picks it up |
| decode duel inconclusive | the all-12 duel stays first; if f3 exists its duel too |
| decode nsys/ncu: N1 / N2 | prototypes as new `*_nw` files plus a paired `--vs LEAD_NW` replica entry (decode has no generic tournament) |
| compress lsk_bytes >= 1.5% | `compress.sun.lskcz_*` entries enable themselves once `tools/lskcz_lab.py` / `sunday/10_lskcz.py` exist; move them above the 60-minute cut |
| ncu blocked on Saturday | Sunday's ncu items are useless on this VM: drop them and give the time to the nearby checks |

The Sunday MoE tournament exists since round 3 (`moe.sun_tournament_r3`: `round3/[2-9]0_*.py` + top-level
`candidates/moe_w4a16/[1-9][0-9]_*.py` vs the r8 lead, fused= parsed). A Sunday prototype only needs to be dropped
there (complete submission file, `# okc:` first line, sm_90 SASS checked with `round3/tools/sass_dep.py`); move
`moe.sun_tournament_r3` above the 60-minute cut in `order_sunday.txt` if it is a submit candidate.

(The MoE Sunday calibration is not in the manifest. Without it the tournament runs the incumbent itself; add
`moe.calib.sat_bf16nw` to the Sunday plans or accept the extra ~2.5 min.)

## Sunday needs_code inventory (from the track manifests and notes)

- bf16: wgmma m>=128 GEMM (biggest lever, ~+2%), router m>=64 hi/lo, G3 from F's finalists (`dev/r2/mkfinal.py`),
  lsk var15/16 launch probe.
- attention: wgmma_verify (+4-8%), refreeze 30_v2, compact_sliding / cluster_combine (picked by the Saturday ncu).
- moe: K1 bulk ring, W2 prefetch before `griddepcontrol.wait` (always), K3 TRT-LLM / humming A/Bs (only if the
  import probe says yes), dequant-once.
- decode: N1 fusions or N2 bf16-kernel port (picked by the Saturday nsys/ncu), N3 MoE table pin, N5 small items.
- prefill: F2 freeze (r2e sweep), D (MoE port), C (wider / TMA deq GEMM), B (dequant on the side stream).
- compress: lsk-cz lab + candidate, router hi/lo lab.

## Sunday / needs_code: research hypothesis tests that need code first

Source: the "top 5 tests" sections of `dev/research/hypotheses_{bf16_proj,moe_w4a16,decode_layer,prefill_layer,
attention_decode}.md`. The runnable ones (existing code) are Saturday entries since the round-3 integration:
bf16 T5 (`bf16.sat.t5_bw_ceiling` + `compress.sat.lsk_bytes`), MoE Test 1's probe (`moe.lab.sat_bulkring`) and the
r8 verification (`moe.sat_r8_vs_inc`, `moe.sat_sass_k3_r8`, `moe.nearby.sat_r8_vs_inc`), decode T3 (the round-3
duels) and the T2 proxy (`decode.sat.nsys/ncu_lead_nw_d1s`), prefill T1 (`prefill.sat.quack_w4_probe`, a new probe
script) + T2's import half (P0 `moe.lab.sat_imports`) + T4 (`prefill.sun.ncu_f1_fa3_s7`), attention Test 1
(`attention.sat_r3n6_vs_r3v2`, `attention.lab.sat_r3b_tune`, `attention.ncu.sat_r3_sv1_sl`). Everything below needs
code; each line says what decides whether to write it and what its first H200 run must show.

| track | test | build | gate (Saturday result) | confirm / refute on the H200 |
|---|---|---|---|---|
| bf16 | T1 lsk + 12-bit planes (m <= 8, m16) | lsk COMP template: czk format-B planes in lsk fragment order, 6-op decode, exception CSR patched before the DSMEM reduce, plain-lsk guard | `lsk_bytes` proj_gain_pct >= 1.5 and T5 not H5_CONFIRM | pooler m1 <= 15.7, qkv m1 <= 10.1 judge-us, probe rows exact / saving < 0.3x theoretical. Entries `compress.sun.lskcz_*` enable themselves |
| bf16 | T3 router m16-256 one kernel hi+lo, no fill | sk MODE 0 HILO, slot partials + last-arriver fixed-order reduce | always (+1.3-2 %) | m128 <= 6.5, m256 <= 7.5 judge-us / nothing beats atomics + fill by >= 0.3 us. Drop as `bf16_proj/50_*.py` |
| bf16 | T2 swap-AB stream-K / split-K m128/256 | CUTLASS SM90 cooperative + StreamK, or CuTe-DSL hopper dense_gemm | `ncu.r2g_multi`: tensor < 60 % and DRAM < 75 % | >= 2 us on >= 2 of qkv/pooler m128/m256 / within 0.5 us of nvjet everywhere |
| bf16 | T4 m16/m32 tails | rides on T1's build; stream-K grid 132 vs 264 | T1 built | qkv32 <= 12.0 or pooler32 <= 17.5 us plain / both lose to r2g |
| bf16 | T5 day-2 | lsk fed by a cp.async.bulk ring | `t5_verdict=H5_CONFIRM` | lsk marginal >= 4.4 TB/s |
| moe | Test 1 exact consumer | bulk-ring probe with the L11 dequant + BF16 mma.sync consumer, then a compact K1 bulk-ring variant (bs32 / bs256) | `sat_bulkring` S1_GO or S1_WEAK | consumer >= 3.6 TB/s or t_both <= 1.15 max(t_mem, t_comp); >= 10 % whole-K1 at bs32 or bs256 / < 3.3 TB/s |
| moe | Test 2 dequant-once tile | K1 CTA-cooperative unit, BF16 smem tile reused by 32/64-token passes (mma.sync first) | ncu bs32 / bs256 issue-bound | >= 15 % K1 at bs256, >= 8 % at bs32/128 / < 5 % |
| moe | Test 3 hot-expert schedule | task-order instrumentation + cost-aware token-pass split | always (bs128 skewed) | >= 20 % tail-imbalance cut and >= 5 % at bs256 / imbalance < 5 % |
| moe | Test 4 compact SASS, same arithmetic | unrolled vs runtime stage loop at the same ring config | `ncu.sat_r8_bs32` / `sun_r8_bs256` no_instruction >= 5 % | >= 3 us or 2 % at bs256, no spills / < 1 us and no_instruction < 5 % |
| moe | Test 5 finalize | BF16 y + current K3; SGLang clustered K3 only if `k3_trtllm=1`; K2-SSQ + light K3 | P0 import probe | > 1 us on >= 3 shapes or > 2 % at bs1/bs32 / whole-graph gain < 0.5 us |
| moe | W2 before griddepcontrol.wait | K2 issues W2 stages before the wait (loads that do not depend on K1 only) | always | paired vs r8 on bs1/8/16 |
| decode | T1 MoE streaming ceiling | `moe_ring_bw` microbench: n experts x T_e tokens through a bulk ring + L11 dequant + mma.sync | with MoE Test 1 | >= 3.4 TB/s at T_e <= 8, >= 3.0 at 15 / <= 2.8 with issue >= 0.8 IPC |
| decode | T2 chain tax | weights-only d1s stage chain: (a) plain, (b) PDL, (c) PDL + pre-stage before the wait, (d) persistent kernel | `nsys/ncu_lead_nw_d1s`: C >= 0.25 or U > 5 us | H3 if (c)-(b) <= -6 us; H7 worth building if (d) <= 60 us and (c)-(d) >= 10 us |
| decode | T5 SASS diet | C1 dec built with a reduced specialization set | ncu no_instruction >= 10 % on a hot kernel | >= 2 us at d16f/d32f/d32s / no_instruction < 3 % everywhere |
| prefill | T1 day-1 kernel | CuTe-DSL grouped W4A16 (quack GemmSm90 + TransformAW4) at T=753, after verifying the judge NVFP4 -> quack mapping (nibble order, e4m3 scales, global scale as tensor_scale) | `quack_w4_probe` H1_GO | T=753 MoE <= 350 us with exact output; `41_*.py` for `prefill.sun.tournament_new` |
| prefill | T2 humming A/B | G1 + act + G2 through humming INDEXED / GROUPED_CONTIGUOUS; check it spawns no nvcc at call time | P0 `humming=1` | T=753 G1+G2 <= 450 us, exact / not installed or >= 600 us |
| prefill | T3b dequant on the router side stream (+ SM carve-out) | `_dequant` after `_routing_kernel` on the side stream, join before the MoE | `ncu_f1_moe16k` / Sunday nsys: >= 0.3 ms serial dequant | >= 300 us at shape 5 or >= 150 us at shape 2 / < 100 us |
| prefill | T5 boundary / norm micro-bench | 2-4 rows per program, recompute pair, `_rownorm` / `_wsum` | always (cheap) | pair <= 720 us at 16K and <= 136 us at 3012 / < 5 % |
| attention | Test 2 dual-consumer WGMMA verify | SM90a N64 prototype, 1 cp.async producer WG + 2 M64 consumers, FV32 first (`wgmma_verify` in SUNDAY_NEEDS_CODE) | `sun_v32_full_h128` ncu (long_scoreboard, tensor < 30 %) | FV32 main <= 230 us, HGMMA in SASS, no spills / > 260 us double-buffered |
| attention | Test 3 SASS / RoPE controlled A/B | compact vs generic SL build (+ executed padding calibration), FP64 mod-2pi RoPE, early vs late page-table issue | `ncu.sat_r3_sv1_sl` no_instruction >= 10 % | >= 1.5 us on a small shape and padding removes it / no repeatable change |
| attention | Test 4 DSMEM vs global merge | SL mainloop with a global-workspace / LSE merge variant | slprof: merge / cbar1 dominant | DSMEM merge >= 30 % faster and >= 1 us (decode) / 2 us (verify) end to end / equal |
| attention | Test 5 PDL / prepare overlap | PDL on our pre/post boundaries, FA3 prepare overlapped with pre (SV1/16/32, FV1) | always (small) | >= 0.3-0.5 us per boundary or >= 1.5 us end to end / within 0.3 us |

