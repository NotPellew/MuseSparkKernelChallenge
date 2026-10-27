# VERIFY moe_w4a16 ideas, 2026-10-27

Reviewer pass on `dev/research/ideas/IDEAS_moe_2026-10-27.md` for `muse_moe_w4a16`, row `problems/moe_w4a16/cand_r19_fc.py`, judge run `9578a411f18646a5` at **1.930×** (profile geomean of the six printed speedups is 1.9300). Leader cited by the list: **2.6196×**. No GPU, no `okc`, no ssh. CPU only, via the repo venv with `CUDA_VISIBLE_DEVICES` empty. `NOTES.md` was moving under the r20 agent while this was written; citations are the lines read here, and a later reader should search the quoted phrase.

Method follows `dev/research/ideas/SECOND_OPINION_BRIEF.md`. A claim is verified only when the file, the arithmetic, or the profile was checked. Other `VERIFY_*.md` and `SECOND_*.md` files were not opened.

Hardware used below: H200, 132 SMs, floor at 4.8 TB/s and 989 TFLOP/s (`TASK.md` lines 44, 70). Scored score is the geomean of six loads, one shape each.

---

## Answers to the six questions

### (a) The 28.31 MB expert and the 4.4 TB/s roof

**28.31 MB per distinct expert is right. 4.4 TB/s is a contiguous-copy measurement, and it is the wrong roof for this gather.**

`reference.py` `speed_of_light_ns` (lines 122–136) and `nvfp4.py` `BLOCK = 16`:

- Values per expert = `3 · 4096 · 4096` = 50,331,648 (W13 is 8192×4096, W2 is 4096×4096).
- Bytes per value = `0.5 + 1/16` = 0.5625.
- **Per expert = 28,311,552 bytes = 28.311552 MB.** W13 = 18.874368 MB, W2 = 9.437184 MB.
- Scale share of the stream = `(1/16) / 0.5625` = **11.11%**, not 6.25%.

`ROUTING_SHARE = 0.75`, so the floor’s weight term is `0.75 · router_distinct · 28.311552` plus `bs · 4096 · 4` activation bytes, over 4.8 TB/s. Inverting the profile `sol` column (which matches `TASK.md`’s floors) recovers the judge’s hidden `router_distinct`:

| shape | sol µs | touched (0.75·d) | distinct | true MB | shape TB/s (true MB / reported µs) |
|---|---:|---:|---:|---:|---:|
| bs1 | 11.42 | 1.936 | 2.581 | 73.07 | 2.211 |
| bs8 | 37.32 | 6.323 | 8.430 | 238.67 | 3.135 |
| bs16 | 52.52 | 8.895 | 11.860 | 335.78 | 3.156 |
| bs32 | 70.76 | 11.978 | 15.971 | 452.16 | 3.319 |
| bs128 | 101.34 | 17.107 | 22.810 | 645.78 | 2.842 |
| bs256 | 108.94 | 18.322 | 24.429 | 691.62 | 2.305 |

The list’s distinct column and “true MB” column match this inversion. Math at the simulated pair counts is 0.3–40 µs, under every floor, so the floor is the memory term and the inversion is valid. There is no saved `topk_ids` for run `9578a411`. A 200-seed CPU run of `generate_input(..., device="cpu")` (ep8, busiest) gives mean distinct **2.56 / 8.54 / 12.05 / 16.17 / 22.58 / 24.79**. That sits next to the judge targets. `PLAN.md`’s 20-seed table (2.60 / 8.80 / 11.85 / 15.65 / 23.10 / 24.15) is the same generator on a small sample. The list used the judge targets, which is the right column for the floor.

**The K1/K2 TB/s column is not one model.**

- bs8–128 match **true** distinct × that GEMM’s bytes / that kernel’s µs (K1 3.16, 3.34, 3.85, 3.15; K2 2.49, 2.66, 3.06, 3.01).
- bs1 matches **0.75×** those bytes (K1 1.66, K2 1.42). True rates are **2.21 and 1.89**.
- bs256 K1’s **1.83** is 0.75 × *all* experts’ W13 / the **cold** kernel’s 188.2 µs. True all-expert W13 / 188.2 µs is 2.45. The cold kernel does not read hot experts. On the 200-seed draw, experts with ≤32 tokens (`KW_TABLE` threshold, `cand_r19_fc.py:3684–3690`) are ~91% of distinct experts, and that cold W13 over 188.2 µs is ~**2.22 TB/s**. bs256 K2’s **1.90** is *true* all-expert W2 / 121.3 µs, a different numerator from K1’s. Both kernels are the cold half; hot traffic is `mkw_gemm` 67.8 + 64.9 µs.

**The rate→score table is the right arithmetic for a model the list does not name.** Uniform rate R on the true bytes, plus 4 µs, against the profile’s SGLang times (already net of the judge’s ~4 µs graph tax, `TASK.md:70`):

| R (TB/s) | +0 µs | +4 µs | +5 µs |
|---|---:|---:|---:|
| 4.00 | 2.763 | **2.589** | 2.550 |
| 4.05 | 2.798 | **2.619** | 2.579 |
| 4.20 | 2.901 | **2.710** | 2.667 |
| 4.40 | 3.039 | **2.830** | 2.784 |
| 4.80 | 3.316 | 3.069 | 3.015 |

The printed table (4.0 → 2.59, 4.05 → **2.62**, 4.2 → 2.71, 4.4 → 2.83) matches the **+4 µs** column. Leader 2.6196 is 4.05 TB/s at +4 µs, or **3.79 TB/s with no addend**. `NOTES.md` says “4.0 TB/s + 5 µs → ~2.59”; this recomputation gives 2.550 at +5 µs and 2.589 at +4 µs. The +4 µs is extra kernel overhead on top of times the judge has already subtracted. It is not the graph tax.

**4.4 TB/s is not the MoE roof.**

- The floor’s peak is **4.8 TB/s**.
- r20b (`NOTES.md` handoff table, job `78ea6fad`): on a 512 MB contiguous buffer, ldg **4.31–4.37 needs 4 CTAs/SM**; cp.async **4.38–4.41**; TMA 1D ≥8 KB **4.37–4.41** at 1 CTA/SM; TMA 1-lane 2 KB only **2.33–2.38**. `NOTES.md` also cites the rental plain-read band 4.40–4.45. That number was not reprinted in the rental `REPORT.md` summary grepped here; r20b’s own table is the measurement in the repo.
- Flat LDG of the touched experts’ codes: **3.6–3.7 TB/s** (`NOTES.md` U rider: “The H200 does not stream these bytes at 4.1+ TB/s with LDG”). K1 weights-only probe at bs16: **3.56 TB/s** (`NOTES.md` around the r17d table).

A uniform 4.4 + 4 µs geomean of 2.83 is a copy-roof fantasy. The rate this access pattern has actually streamed is ~3.6–3.7. At 3.7 TB/s + 5 µs the same formula gives **2.37**. The leader at 2.62 still requires either ~3.8 TB/s with almost no addend or ~4.05 TB/s with a 4 µs addend. That is above the measured gather, and below the copy roof. It is not evidence that 4.4 is available.

Headroom “if maxed at 4.4 + 4 µs” reproduces the list (bs256 +10.9% of geomean, bs1 +8.2%, …). Those percents inherit the roof.

### (b) 21.6 instructions and the 5.7 TB/s issue ceiling

**The ceiling formula is right. “We run at 55% of it” is one mid-shape slice, and instruction cuts have not moved the kernel in proportion.**

4 warp-issues/cycle/SM × 1.83 GHz (`RENTAL_2026-10-27.md` finding 1: SM clock read 1830 MHz) × 32 lanes × 4 B / 21.6 × 132 SMs = **5.726 TB/s**. The printed “7.32e9 / instr_per_code_word” drops the ×32 that the prose includes; the 5.7 result includes it. At 16.5 instructions the ceiling is **7.50 TB/s**, not 7.7. 7.73 is the ceiling at 16.0. At 14 it is 8.83, which matches the printed 8.8. At the 1980 MHz lock the 21.6 ceiling is 6.20 TB/s; the rental says the chip ran at 1830.

21.6 is a real SASS count, for a specific kernel: `DESIGN_r9_prior-art.md` hot-loop section, bs16 K1 `<8,4,2,1,2049>`, 554 instructions per k256 super-step over 32 warp q-words = 17.3, plus a ring-issue block and an x-ring block → **~21.6 dynamic instructions per q-word**, issue ~0.55 IPC/SMSP. `NOTES.md` restates it for the board (“at 21.6 instr per 32-lane q-word … measured 0.55–0.6”) and `DESIGN_r20.md` §2 uses it as the measured column. It was not re-derived from the r19_fc ncu dump. That dump has stall names and DRAM%, not instructions per code word. The live bs16 K1 is the DFL twin `<8,4,2,1,67110913>`, same tile, different `dss`.

ncu is `h200/results/rental_mirror/20261027_083818/exp/moe.nx.ncu.board_multi/r18fb_multi.summary.csv` (r18fb board kernels, not the r19_fc profile):

| kernel | µs | DRAM rd MB | TB/s | DRAM% | occ% | regs | top stalls |
|---|---:|---:|---:|---:|---:|---:|---|
| bs1 K1 `<8,8,2,1,2049>` grid 264 | 18.4 | 36.05 | 2.05 | 43.9 | 22 | 125 | wait 1.47, **long_scoreboard 1.23**, barrier 1.05 |
| bs1 K2 `<8,4,1,1,18945>` grid 396 | 13.6 | 18.05 | 1.39 | 29.0 | 28 | 79 | wait, barrier, **long_scoreboard** |
| bs16 K1 `<8,4,2,1,67110913>` | 78.0 | 234.17 | 3.15 | **66.1** | 23 | 127 | wait, selected, not_selected |
| bs32 K1 `<8,2,2,2,67110913, adapt>` | 105 | 342.31 | 3.42 | **71.7** | 24 | 128 | wait 1.07, barrier 1.06, selected |
| bs32 K2 | 64.2 | 171.47 | 2.80 | 59.3 | 23 | 128 | **long_scoreboard 1.39**, wait, selected |
| bs256 K1 `<8,2,2,4,…,minb 1>` grid 132 | 200 | 415.72 | 2.18 | **45.6** | **12.4** | **221** | wait, selected, barrier |

`RENTAL` finding 4 is accurate for bs16/bs32 K1: 66–72% of DRAM, stalls mostly wait/selected. “Hardly any memory waits” is too clean for K2 and for bs1, where `long_scoreboard` is in the top three. 3.15/5.73 = **55%**, so the sentence is true of the bs16 K1 DRAM rate and of the list’s mid-shape effective rates. It is not true of bs1 (ncu 2.05 TB/s, 36% of the issue ceiling, memory latency co-equal) or of the 221-reg kernel (occupancy).

Elasticity is measured and less than 1. r18b DQL removed 6 of ~16.6 loop instructions per q-word and cut K-alone ~5% (bs16 K1 78.5→75.1). `NOTES.md` states the conclusion: **~0.8% FULL per removed loop instruction per q-word; the rest of the co-bound loss is latency.** A model that keeps “55% efficiency” and scales the ceiling from 21.6 to 16.5 overstates the gain. The same notes call bs32 compute-leaning on the probe split (compute-only ≥ weights-only) while ncu shows the stalls are issue/dependency rather than DRAM. Those two descriptions agree: the warps that load are also the warps that issue.

### (c) I4’s 165 tasks

**Wrong. bs1 is already the 32-row tile the idea says it should become.**

`SI_T = tincl · NRBG` (`cand_r19_fc.py:319`), `NRBG = nrb / (RBG · RB)` (`:1325`), `RBG = NW/KS`, row block = 16 MMA rows, K1 `nrb = 512`, K2 `nrb = 256`. Profile and `DEFAULTS` (`:2061–2062`):

- bs1 K1 `<8,8,2,1,2049, gated, minb 2, sfgen false, adapt false>`, cps 2. RBG = 1, RB = 2 → **32 rows/task, NRBG = 256**. One token tile per expert (NT8 = 1, counts are 1). Tasks ≈ **2.58 × 256 = 660**. A 100-seed draw: **653 tasks, 4.95 / 132 SMs, 2.47 / grid 264**. ncu grid for this signature is 264.
- bs1 K2 `<8,4,1,1,18945, minb 3>`, cps 3. RBG = 2, RB = 1 → **32 rows/task, NRBG = 128, ~330 tasks**, 2.47/132, **0.82/grid 396**. Not 83.
- The “64 tiles” figure is **bs8 K1**: `(8,2,2,1)` → 128 rows/task, NRBG = 64, ~540 tasks. The list applies that geometry to bs1 and then says quartering W128→W32 would create the 660 tasks bs1 already has.

Slot efficiency on the real grid is ~0.82 at bs1 K1 (last of 3 waves half empty). The idea’s 1.25/2 = 62% uses the wrong task count. 2.21/3.2 = 0.69 anyway, so the rate gap does not equal that efficiency. bs8’s real grid efficiency is *worse* (~0.69 on 264 CTAs) and its rate is *higher* (3.13 TB/s), so wave quantization does not explain bs1. ncu on bs1 K1 is 2.05 TB/s DRAM, 44%, with `long_scoreboard`. W32/W64 in mkw are token-tile widths, measured at bs≥32, a different axis (`NOTES.md` r19a K-alone table).

### (d) r20, the TMA producer, and I6 / I7 / I8

**“r20a/r20b refuted the TMA producer” mixes a failed issue pattern with a cleared bulk path. I7 is already in v3. I6 would reorder the queued K1 A/B. I8 would replace the engine.**

- r20a (`3daaaa29`, timed FC 1.927×) lost because the producer issued ~4 small TMA warp-instructions per stage (~110–130 ns each) plus ~30 ns/row tensor-map copies. Probes **1.3–2.8 TB/s**.
- r20b did **not** refute TMA. ≥8 KB, or several issuing lanes, hits **4.37–4.41 TB/s** at 1 CTA/SM.
- v3 is built and locally correct (sm_120 emulation) and **not timed** on H200. One 2304 B TMA per stage, x by `cp.async` from WG0 warps 1–2, DFL release warp, wsk as K2, fused persistent K1+K2 still stage 4. Next judge check is the v3 lab after 00:00 UTC 2026-10-28. H200 agenda item 1 is that K1 A/B. Item 4 is stage-3 K2; the lab post is still TODO (`NOTES.md` agenda: “copy r20c_post, entries `(ws,(k1,df,k2))`”). The K2 engine is in the design and in the source.

`DESIGN_r20.md` §8: stage 1 is wsk K1 + board K2, stage 3 is wsk K2, **stage 4 is bs1 and the bs256 cold side**. “No in-flight work at all” on bs1 and bs256 overstates it: they are not in the current build or the next lab, and they are written down as stage 4. r20’s own stage-3 prediction with bs1 and bs256 left alone is **~2.29×** (`DESIGN_r20.md` §9), not 2.56.

I7’s three mechanisms, against `r20/wsk_post.py:480–498`:

- (a) and (b) are in the comment at 480–481: warp-uniform stage cursor, no div/mod per step, per wgmma only a compile-time offset on the descriptor’s start-address field.
- (c) codes are `ld.shared.v4.u32` (`lds128`, line 483).
- (d) scales are `ld.shared.v2.u32` (`lds64`, line 484) into `scale2x`, not one `LDS.32` plus the 256-entry LUT. The LUT is the `SFGEN` path. Every profiled board kernel has `sfgen=false` and runs PRMT+IMAD (`cand_r19_fc.py:398–421`). `init_lut` at line 1265 is a no-op unless `SFGEN`.

v1 SASS was 98–117 instr/k64 step (25–29 per code word). v3 is **~81 instr/k64 ≈ 20 per code word** (`NOTES.md` agenda step 2). The ≤64 target is still ahead, and step 2 of the session already names RW 2, KPS 4, and fewer LEAs. Shipping I7 as a new patch duplicates that.

### (e) A production NVFP4 MoE kernel in the image

**No legal drop-in. A Humming port is the same kind of work as r20. The 217 s JIT is a real prepare risk on the fallback path, and it is not the cost of `import humming`.**

`TASK.md` rules that bind this: NVFP4 stays NVFP4 (lossless repack only); activations stay BF16 wherever SGLang keeps BF16; prepare ≤ 300 s; no timing/harness tampering; no started processes. `AGENTS.md` lines 26–30: the point is a real speedup that can be upstreamed; lower precision, caching, and work outside the timed call are disqualified even when the judge misses them.

`dev/research/moe_kimi.md` (source-checked against the image revisions) and `NOTES.md`’s research-race paragraph agree:

- FlashInfer `mm_bf16_fp4` is SM100/120 only.
- FlashInfer’s SM90 W4A16 MoE is **MXFP4 (UE8M0 per 32)**. Requantizing the challenge weights to that changes values. That breaks the storage rule and the 1.5% budget, and it is not “the same kernel” upstream.
- DeepGEMM FP4 / mega-MoE is SM100. SM90 `cublaslt_nvfp4_gemm_nt` is dense FP4×FP4. `fp8_fp4` wants FP8 or FP4 activations.
- HPC-Ops grouped ops are FP8.
- `CutlassHummingConfig` quantizes activations (`moe_kimi.md` §2.2). That breaks the BF16 activation rule.
- Humming’s `GROUPED_CONTIGUOUS` path is the closest exact-NVFP4 match (E2M1, E4M3 per 16, BF16 activations). Using it is a port, plus this task’s RMSNorm-before-combine, which that high-level API does not do. Spirit-compatible if the numerics stay exact. It does not beat the list as an S-effort probe.
- `humming-kernels 0.1.12` “may be installed” (`NOTES.md` research-race note). Not confirmed in-image here.

SGLang Marlin `moe_wna16_marlin_gemm` cold-compiles via ninja in **~217 s** (`RENTAL` finding 7). The judge image ships no prebuilt copy. It was fast on the judge because the baseline ran first. `NOTES.md` on the FC fallback: board build ~57 s + 217 s ≈ **274 s**, under 300 s and close, and that path does not also build mkw. FC’s actual prepare was **105.2 s** (FA 102.8, r19a 138.7). A cold Marlin JIT **on top of** the fused prepare (105 + 217) exceeds 300 s. ninja also starts processes, which `TASK.md` rejects. The brief’s “no SGLang JIT in prepare” matches that. `import humming` itself is not that JIT. The ranked row’s “could be +40%” has no measurement behind it.

### (f) “FP8 weights are 3.6%” and “scales are already E4M3”

**Scales are E4M3. The 3.6% figure is not in the code or the notes, and a CPU rounding check does not reproduce it.**

- `reference.py:36–37`: `w13_sf` is `float8_e4m3fn`, one scale per 16 values. `nvfp4.py:1–3` and `quantize` line 83 (`.to(torch.float8_e4m3fn)`, `BLOCK = 16`) say the same. Global scale is fp32.
- The only “3.6%” in `problems/moe_w4a16/NOTES.md` is a shape speedup (`bs128 +3.6%`), not a weight error.

CPU sample, `random_weights` + `dequantize`, 1024×4096, seed 5252, relative L2 of rounding the dequantized bank to `float8_e4m3fn`:

| rounding | rel L2 |
|---|---:|
| one tensor scale, amax → 448 | 1.33% |
| per row, amax → 448 | 2.90% |
| per 16-value block, amax → 448 | 1.97% |
| raw cast of the dequantized values (amax ≈ 0.10) | 4.25% |
| store `e2m1 · e4m3_scale` itself as one E4M3 (24% of products exceed 448) | 40% |

None is 3.6%. The storage rule forbids an FP8 bank whichever of these is intended (`TASK.md`: don’t store weights at a different precision). A 1.33% weight error would also sit against a 1.5% *output* budget, so it would need its own output measurement even if the rule allowed it. This review did not run that output check.

---

## Per idea

### I1. bs256, one dequant-once path at 2 CTAs/SM — PARTLY

The hybrid is real: `KW_TABLE[256] = _hd32(256, cold=128)` (`cand_r19_fc.py:3690`), chain split → cold K1 → cold K2 → hot mkw K1 → hot mkw K2 → combine. Profile bs256 cold K1 is `<8,2,2,2,67110913>` (bucket-128 a2, minb 2, **2 CTAs/SM**), 188.2 µs, not the 221-reg kernel.

The 221-reg / 12% occ / 46% DRAM row is ncu of `<8,2,2,4,…,minb 1>`, which is `DEFAULTS[256]` K1, the board path the hybrid replaced for the cold half. Applying “46% → 60% of DRAM, 1.83 → 2.4 TB/s, 188 → 145” uses the wrong kernel and the wrong 1.83 (see (a)). 188 × 46/60 = 144 only as a percentage identity.

Citations, corrected:

- Hybrid vs board at bs256 is **−13.3 / −11.1 µs on a 317.7 µs board, −4.2% / −3.5%** (`NOTES.md` r19b table and the H2 sentence). The list’s “11%” is not that measurement. Scored bs256 is 300.06 µs. A single path has to beat 300 µs, i.e. beat a ~4% lab win, and the list sets the bar at 11%.
- B0 (DF off) is +5.1 µs at bs256. That part matches “5–6 µs”.
- m1 control: board forced to 1 CTA/SM costs K1 **+20.0 µs at bs256** (`NOTES.md` LA result). Real.
- a4both: K1 **−10.7 µs** vs board, and the note says 1 CTA/SM eats about 2/3 of it. FULL bs256 **−2.1 µs**, bs128 **+5.0**, bs192 slower. Not adopted.
- The “r1a4 within 3% / ties at bs256” sentence is the **pre-launch hypothesis** (`NOTES.md` LA hypotheses: “r1a4 ties/loses at bs128, < 3% at bs256”). The measurement is a **loss**: compute-only 214.1 vs board 204.4, FULL **+26.7 µs**. r1a4 is “RB1, ≤32 tokens, 2 CTAs/SM, xs ring”, not a dequant-once wide tile. The list’s line cite for this (around 824) is the DFw release paragraph.

The combination “dequant-once tile that still fits 2 CTAs/SM” was not the thing that was timed. It is also not supported by the arithmetic in the idea. Corrected gain: **unknown**. The only measured dequant-once FULL delta at bs256 is −2.1 µs (~0.1% of geomean) and it lost on a nearby shape.

Priority **P2**, and only as an H200 ncu question about the **cold** `<8,2,2,2>` kernel (regs, DRAM%, occupancy). Do not build it ahead of the queued r20 K1 A/B. Venue: tomorrow’s H200 session, after agenda item 1. sm_120 cannot speak to the 188 µs.

### I2. Combine, split-H + SSQ — PARTLY

36.0 µs is the profile row at bs256. `OVERHEAD_SWEEP_2026-10-27.md` says the small-shape combine rows are mostly PDL wait (17.7 of 20.4 µs at bs16) and that the 36 µs at bs256 is exposed, 12% of that shape. The profile itself says an overlapping kernel’s time includes the wait, so the 36 µs row is not independently split here. Recoverable moe geomean in that sweep is **~1.5%** (items 1+13), not a new measurement.

The arrival-counter fuse was measured and dropped: “fz … MUCH slower everywhere: … bs256 380→590. Dropped for good (the last CTA serialises the combines).” (`NOTES.md` C5 result). The list cites the C5 launch paragraph; the quote is the result paragraph. `FEATURES['FUSE']=0` at `cand_r19_fc.py:1987`. The code path exists (`_fused` around 2349) and is off. r20’s H200 agenda item 7 is already “FUSE=1 only at the mkw buckets (bs≥256)”.

Split-H + SSQ is the untried variant. Corrected gain: **≤ ~1.5% geomean, and only the non-wait part of the combine**. Priority **P2**, H200, after r20d, and only if agenda item 7 is not already that experiment. Local sm_120 can check a fused epilogue for correctness. It cannot check the 36 µs.

### I3. Stage x once per task at bs≥128 — PARTLY

The sentence “Next levers (not started): … (3) x via a shared-memory tile per CTA at bs128/256 (x L2→SM traffic ~1.5× the weight bytes at NT8=2 RBG=4)” is in `NOTES.md`, and it is the **Round 8 end (2026-10-24)**. The list’s line cite points at the K3-fix job paragraph. Current bs128 K1 is still `(8,2,2,2)`, so the tile in that sentence is the live tile. The “not started” status is not current: the board loads x in k-chunks with an x ring, and mkw stages x for hot experts. RB2 “halves the x-load work” was later measured (`NOTES.md` round 11). There is no bs128 ncu row that splits x sectors from weight sectors. The 4.1% geomean assumes ~13% on both GEMMs at both shapes.

Corrected gain: **unmeasured; 0.5% or 4% are both still open**. Priority **P2 as the ncu sector split the list already asks for**, no kernel. r20 already moves x to `cp.async` into the wgmma B tile. A second x architecture would fork that. Venue: one H200 ncu item, not ahead of the r20 stall split.

### I4. bs1 is a 1.25-wave kernel — WRONG

See (c). Current bs1 K1 is ~660 tasks of 32 rows, ~2.5 waves on a 264-wide grid, not 165 tasks of 128 rows. Quartering the tile is the config that already shipped. The “98%” claim for bs8’s 540 tasks is 4.09/5 = 82% under the list’s own last-wave formula, and ~69% on the real 264-wide grid, while bs8 is the faster shape. The task-tail paragraph cited as the bs1 diagnosis is the Round 8 **bs8** note (`T/G = 5.2`). r12 stream-K on the decode K2 tail was **neutral** (`NOTES.md`: “r12 stream-K neutral”).

Corrected gain: **none for the change as written**. A real ~18% slot tail exists on the 264-grid and does not explain 2.21 vs 3.2 TB/s. Drop. No build. The free task count is done in this file.

### I5. Build routing once per call — PARTLY

`build_routing` runs in every gemm CTA (`cand_r19_fc.py:1327`) and mkw has its own copy. It runs **before** `griddep_wait` (`:1465`), and `griddep_launch` is at `:1309`, so K2’s rebuild overlaps K1’s tail. Combine does not call `build_routing`; it scans ids. “Every kernel” and “paid 3–5× on the critical path” overstate what is exposed. An older graph measurement: prologue (launch + routing, no local pairs) = 6.9 / 7.3 / 7.9 µs at bs1/32/256 vs an empty 5.0 µs, so **~2–3 µs** (`NOTES.md` round-2 prologue line). That includes launch, and it is one kernel.

Corrected gain: **about one exposed prologue, on the order of +0.5–1.5% geomean if the 2 µs is real and still present, not +3%**. Confidence low until a null kernel is timed. Priority **P3**. Building the plan once inside `kernel_fn` and passing it is legal. Moving it to `prepare` is a **RULE-RISK**: the ids are per-call data (`TASK.md` fresh inputs). Venue: a null kernel on the H200 if a slot is free. Not a check.

### I6. Give K2 the new engine first — PARTLY, do not redirect

The mid-shape rate gap is real on **true** bytes: bs8 K2 2.49 vs K1 3.16, bs16 2.66 vs 3.34, bs32 3.06 vs 3.85, bs128 3.01 vs 3.15. The bs1 pair (1.42 vs 1.66) is the 0.75× column. The bs256 pair mixes numerators (see (a)). mkw K2 at bs256 was worse (K2 119 µs, W128 +22, Wm2 +15).

K2-first is stage 3 of `DESIGN_r20.md`, and the K2-alone column is already the planned comparison. The lab post is unwritten. Reordering the session so K2 is timed before the v3 K1 A/B throws away the kill criterion the design wrote down (K1-alone ≥8% at bs16 or bs32). The +9.4% geomean assumes K2 reaches 4.2 TB/s. That rate is above the measured gather.

Corrected gain: **not a separate idea**. Priority **P3 note to the r20 agent: keep K2-alone in the lab post, do not run it first**. Venue: the existing H200 agenda item 4.

### I7. Consumer diet (descriptor +1, address hoist, LDS.128) — ALREADY in r20 v3

See (d). The “mechanisms listed there are role dispatch and RW 2, not these” claim is stale against `wsk_post.py:480–484`. v3 is already ~20 instr/code word versus the board’s 21.6 and v1’s 25–29. The printed ceilings 7.7 at 16.5 and the +9.2% / +21.3% (1.93 → 2.34) assume elasticity 1.0. r18b’s measured elasticity is ~0.8% FULL per removed loop instruction, with the rest latency. Four further instructions at that rate are a few percent on the decode shapes, if they are the same class of instruction, and they are untimed.

Corrected gain: **whatever the v3 SASS still shows after the H200 timing, inside r20, not a second engine**. The ≤64 instr/k64 target stays a step-2 item. Priority **P2 inside the r20 session after the A/B**, not on this list’s rank 2. Venue: local SASS (already the plan), then H200 ncu. sm_120 does not time wgmma.

### I8. Register-ring weights + wgmma, no smem ring — PARTLY, do not start

The two halves exist and the combination does not. The board is ldg → regs → dequant → `mma.sync`. mkw/wsk put weights in smem and LDS them. wgmma RS takes A from registers. mkw lost at bs≤512; r20 v1 lost at the producer. A register ring plus wgmma was not built.

It is an alternative to r20’s smem ring, not a patch. Starting it now redirects the Opus agent off the engine that r20b’s bulk-TMA result was meant to unblock. Register pressure is the reason to wait: the bs256 a4 kernel is 221 regs, and `DESIGN_r20.md` §3 budgets the consumer at ~112 regs after `setmaxnreg`. The +9–11% figure uses the same 55–67% × higher-ceiling model as I7, with elasticity 1.

Corrected gain: **unknown, and not additive with r20**. Priority **P3, parked until the v3 K1 A/B returns**. Venue: H200 only. sm_120 has no wgmma.

### I9. bf16 `y` — PARTLY (the dtype fact is verified)

`y` is fp32 `[bs·8, 4096]` on both the board path (`cand_r19_fc.py:2351`) and the hybrid path (`:3477`). `inter` is already bf16 (`:2350`). The output is bf16. The activation rule points at bf16 wherever SGLang keeps bf16; the idea’s claim that SGLang’s intermediate is bf16 matches `moe_kimi.md` on the baseline. Live-pair traffic at bs256 is ~394 pairs × 4096 × 4 B ≈ 6.5 MB written, not the full 33 MB allocation and not the list’s 10–15 MB. Halving that is ~1–2 µs if the bytes are exposed. 300→296 µs is **+0.22% geomean**, in the neighborhood of the printed +0.3%.

The “2^-9 ≈ 0.2% RMS, budget not at risk, current path 2.5e-3” is a sketch. 2.5e-3 is the local r20 gate versus the fp32 reference (`NOTES.md` handoff), not a measurement of bf16 `y`. The per-row 5× bound is the place a bf16 pre-norm row can fail. Corrected gain: **≤ ~0.3% geomean, after a local rel-L2 check**. Priority **P3**, ride-along, not a round. Venue: local sm_120 correctness first. A check only if it is already in a file that is being checked.

### I10. Fold `mkw_split` — noise, and one variant is a RULE-RISK

1.9 µs, one CTA, `cand_r19_fc.py:3162`. Sweep item 13: **+0.07% geomean**. Folding it into the cold K1 inside the same call is legal. Folding it into the previous call’s tail caches data-derived state across calls. That is a rule break. I1, if it ever deleted the hybrid, would delete the split. Drop as a standalone idea.

### I11. Scale bytes are 6.25% — WRONG percentage, right conclusion

Scale bytes are **11.11%** of the stream (see (a)). At bs256 that is **~77 MB**, not 43 MB. Pre-expanding them to bf16 adds ~11% of the stream, not 6%. The fast path that actually runs is PRMT+IMAD, not the LUT (`:398–421`); `init_lut:1265` only fills the table when `SFGEN` is on, and the profiled kernels have it off. Zero-scale groups are zeroed in both repacks (`:2155` and `:3395`; the list cites `:3382`, which is the mkw repack’s docstring). Drop. Do not spend a round on it. The “net negative” conclusion is stronger than the list states.

### I12 / the 2.56 stack — the product is arithmetic, the factors are not

`1.93 × 1.08 × 1.16 × 1.06 = 2.563`. The multiplication is right. The factors are the list’s own claimed gains: I4’s tile story is wrong, I1’s 188→145 uses the wrong kernel, I7’s 1.16 double-counts r20 and assumes elasticity 1, and bs128 is in both the engine plan and I3. `DESIGN_r20.md`’s own stage-3 forecast with bs1 and bs256 untouched is **~2.29×**. Use that as the in-flight plan’s number. Do not use 2.56.

### L1. Production kernel in the image — RULE-RISK if it changes precision; no drop-in

See (e). Drop the “+40%” ranked row. An `import humming` probe is optional and P3. It is not on the path to 2.62. A legal Humming port duplicates r20. MXFP4 or FP8 activations are a rule break and fail the upstream test in `AGENTS.md`.

### L2. Skip zero-scale groups — unmeasured

The repack proves some scales are zero. The fraction is not measured. A decoder that costs ~2 instructions per skipped group is the same class of instruction the elasticity data says is cheap to remove and expensive to add. Measure in prepare if someone is already there. No build on this list. Priority P3 at most.

### L3. FP8 weight bank — RULE-RISK

See (f). Forbidden by `TASK.md` regardless of the error. The 3.6% number is not a source fact. Drop.

### L4. 4 CTAs/SM, register ring, NW 8, RB 1 — ALREADY-TRIED as a family

r20b: ldg reaches 4.31–4.37 only at **4 CTAs/SM**. The board runs 1–3. “More warps (RB1 at 24 warps/SM) lose everywhere” and “16-warp CTAs lose everywhere (+2..+21)” are measured (`NOTES.md` r18b result and the RB2/16-warp lab). Deeper cp.async rings lost at bs≤32 (Round 8 sweep). The exact “NW 8, RB 1, 4 CTAs/SM, ≤56 KB” line may be unbuilt. The family it belongs to lost, and it would run beside r20. Priority P3 at most, H200 only, not in this session. Corrected gain: not the printed +6%.

### L5. One cooperative kernel at bs1 — ALREADY-TRIED

C3 `304f643c` froze at **1.574×** (`NOTES.md` submit-candidate paragraph). The last-arriver combine is the 380→590 result. The list’s line for the mega-kernel points at an orchestrator warning about a different FP32-weight bug; the 1.574× sentence is the freeze note. Drop.

### L6. Cluster / DSMEM weight sharing — drop

At ≤24.4 experts the HBM stream is one read of each touched expert. Duplicate reads are token-tiles of the same row group, which the scheduler already tries to hit in L2 (`PLAN.md`). A cluster share only helps if two CTAs read the same rows in the same cluster at the same time. No byte model in the list shows an HBM win at the scored shapes. The “duplication starts at bs512” line is too clean for bs256 hot experts (hundreds of pairs, many token tiles per row group), and that still does not create a DSMEM project. Skip.

---

## Overlap with the other agents

- Opus r20 (wsk): I6 reorders it, I7 restates v3, I8 replaces it, I3 overlaps the x path, I2 overlaps agenda item 7. None of these should open a second tree under `problems/moe_w4a16/r20/`.
- Opus attention (small-batch fixed cost, split-KV, pre-kernel PDL): no idea here touches it.
- Grok bf16 (`rk_zero`, cuBLASLt at m=128/256): different problem. I9’s bf16 `y` is the MoE intermediate, not that kernel. Sweep item 7 is the bf16 item and it does not share code with this list.

---

## Shortlist

Ordered by what to do, not by the list’s expected-value table.

1. **Do not fork r20.** The live P1 is the already-queued v3 K1 A/B (H200 agenda item 1), then the stall split (item 2). I7’s remaining diet is that item 2, after the timing, aimed at whatever SASS is still above ~16 instr/code word. Kill criterion stays the design’s: K1-alone at least 8% faster than the board at bs16 or bs32, probes at least 4.2 TB/s of W13. Venue: tomorrow’s H200 session. No new check for an idea on this list before that returns.
2. **I6 as a note, not a redirect.** Keep a K2-alone column in the stage-3 lab post (agenda item 4). Do not time K2 before the K1 A/B.
3. **I1 as a measurement only, P2.** ncu the cold `<8,2,2,2>` kernel that the profile actually runs at bs256. Do not predict +2.1% or +8%, and do not rebuild the hybrid until that row exists. The 221-reg fact is a different kernel.
4. **I2, P2, after r20d, and only the split-H / SSQ variant.** The arrival-counter fuse is dead (380→590). Corrected gain ≤ ~1.5% geomean. Agenda item 7 may already be this. Local correctness only on sm_120.
5. **I3 as one ncu question, P2.** `lts__t_sectors` split by source at bs128 (and the cold bs256 K1). If x is a small share, drop the kernel idea. Do not start a second x path next to wsk.
6. **I9, P3, ride-along.** Flip `y` to bf16 only inside a change that is being tested anyway, and read the rel-L2, including the per-row bound, before anyone quotes 0.2% RMS.

Nothing else on the list is worth a slot in the 2026-10-28 session.

## Dropped

| idea | verdict | why it is dropped |
|---|---|---|
| I4 | WRONG | bs1 is already ~660 tasks of 32-row tiles. The 165 / 1.25-wave figure is bs8’s 128-row geometry applied to bs1. |
| I7 as a new engine | ALREADY in v3 | Descriptor offset, no per-step modulo, and `LDS.128` of codes are in `wsk_post.py`. Residual SASS diet stays inside r20. |
| I8 for now | would replace r20 | Real unbuilt combination. Wait for the v3 K1 result. sm_120 cannot time it. |
| I10 | noise + RULE-RISK on one variant | +0.07% geomean. Folding into the previous call caches ids-derived state. |
| I11 | WRONG share, right “don’t” | Scales are 11.1% (~77 MB at bs256), not 6.25% / 43 MB. Fast path is PRMT+IMAD. |
| I12’s 2.56 | factors fail | Product of the claimed gains. r20’s own stage-3 number is ~2.29 with bs1 and bs256 unchanged. |
| L1 “+40%” | no drop-in; RULE-RISK if requantized | No in-image SM90 NVFP4×BF16 grouped MoE with this RMSNorm. MXFP4/FP8 breaks the storage rule. 217 s Marlin JIT plus FC’s 105 s prepare exceeds 300 s. |
| L2 | unmeasured | Zero scales exist. Fraction unknown. No build. |
| L3 | RULE-RISK | FP8 bank is a different precision. 3.6% is not in the sources; CPU rounding landed at 1.3–4.3% depending on the scale, and 40% if the block product is stored as one E4M3. |
| L4 | ALREADY-TRIED family | 4 CTA/SM is what ldg needed to clear 4.3 TB/s. More warps and 16-warp CTAs lost. |
| L5 | ALREADY-TRIED | Cooperative grid barrier froze at 1.574×. Last-arriver combine 380→590 µs. |
| L6 | no HBM case | One read per touched expert from HBM. Cluster sharing does not shrink that. |
| I5 as a build | P3 measure only | One prologue, not 3–5× on the critical path. Do not move it into prepare. |
| I6 as a reorder | overlaps stage 3 | K2 is slower per byte at bs8–32. That does not justify running it before the queued K1 A/B. |
