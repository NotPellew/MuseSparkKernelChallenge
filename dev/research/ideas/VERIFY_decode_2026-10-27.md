# VERIFY decode ideas, 2026-10-27

Review of `dev/research/ideas/IDEAS_decode_2026-10-27.md` against `problems/decode_layer/cand_o10k_cz_frozen.py` (judge job `50a62b8b7d9f427b`, 1.7943958×, rank 166, 7 attempts). Read-only. No GPU, no `okc`, no source edits.

A claim below is verified only where this file cites the line or the recomputed number. The score is the geometric mean over **6 loads**, each load `46·t_sliding + 16·t_full` (`problems/decode_layer/TASK.md`). The idea used the 1/6 exponent. A 1/12 exponent over the 12 shapes would be the wrong score.

## Bandwidth verdict

The headline in §0.4 is **wrong as a description of this row**. Projections are a large share of the small shapes and they are not at the 4.8 TB/s floor. The demonstrated gap is much smaller than "1.51–3.06 TB/s against a MoE that already does 4.61". On the same lab the idea uses, the pooler (3.06 TB/s of raw BF16) beat the corrected W13 rate (2.31 TB/s). The anomaly runs the other way.

### (a) Which bytes

LAB-CT divided raw BF16 sizes. That is the right denominator for that lab (`cand_r4c_frozen.py`, plain BF16, before compression). It is the wrong denominator for `cand_o10k_cz_frozen` at T ≤ 16.

Live formats, from the judge log of this job (`profiles/cand_o10k_cz_frozen.50a62b8b7d9f427b.log` line 42, adopted list, and line 51 `plans_cz`) and from `CZ_PLAN` (`cand_o10k_cz_frozen.py:12841–12845`) after `O8E_PLANS` (`:11009`):

| bucket | qkv | o | pooler | unpooler | router |
|---|---|---|---|---|---|
| 1 | lskc C132 S=3 PDL 2 | skinny, BF16 | lskc C132 S=2 | plain lsk var 0, PDL 2 | plain lsk hilo var 10 |
| 8 | lskc C132 S=3 PDL 2 | skinny_fused, BF16 | lskc C102 S=2 | plain lsk var 0, PDL 2 | plain lsk hilo var 10 |
| 16 | lskc C138 S=4 PDL 2 | skinny_fused, BF16 | lskc C138 S=2 | lskc C104 S=1 **PDL 0** | plain lsk hilo var 12 |
| 32 | skinnyR, BF16 | skinny_fused, BF16 | plain lsk var 5 | plain lsk var 8, PDL 1 | plain lsk hilo var 13 |
| 128 | cuBLAS BF16 | cuBLAS BF16 | cuBLAS-T BF16 | cuBLAS-T BF16 | skinny BF16 |
| 256 | cuBLASLt BF16 (`LT_FROZEN`) | cuBLASLt | cuBLASLt | cuBLAS BF16 | skinny BF16 |

`o` is never in `CZ_PLAN`. Router is BF16 hi+lo, 8.39 MB, and is not one of the four. C132 is `(NB=1, RBW=1, D=2, HILO=false, MINB=4, COMP=true)` (`:12688`). The d1s profile row `lsk_kernel<1,1,2,false,4,true>` 26.5 µs, 2 calls, is compressed qkv **and** pooler added together. They cannot be split from that profile.

lskc is a 12-bit plane: 1536 B per warp-chunk against 2048 B plain, 0.75×, plus the exception list. This job's pack log: Q=54, exceptions 0.010–0.014% of elements. Negligible next to the 25% cut.

Raw BF16, T ≤ 8: qkv 37.749 MB, o 16.777 MB, pooler 67.109 MB, unpooler slice 8.389 MB, sum 130.023 MB. Compressed qkv+pooler at T=1 are 0.75× of 104.857 MB = 78.643 MB. o and the T=1 unpooler stay raw.

MoE bytes in the idea are **2× high**. NVFP4 + block scales are 0.5 + 1/16 = 0.5625 B/elem (`reference.py:693`, `BLOCK=16`). Two experts: W13 37.749 MB, W2 18.874 MB. The idea's 75.50 MB and 37.74 MB are those figures times 2 (BF16 size × 0.5625 = 1.125 B/elem). The LAB-CT note says the chain is 187 MB (`NOTES.md:740`). 130.023 + 37.749 + 18.874 = 186.647 MB. The inflated MoE sizes would make the chain ~243 MB, which the note does not say.

### (b) Where 53.9 µs comes from

53.90 = 19.09 + 7.33 + 21.94 + 5.54. Those are the isolated cold-L2 times in LAB-CT (`NOTES.md:742`), graph base 5.38 µs subtracted, on the **old board file** `cand_r4c_frozen.py`, plain BF16. They are not this row's judge profile, and they are not a stage attribution of `o10k`.

This row, d1s, profile 0 (`profiles/cand_o10k_cz_frozen.50a62b8b7d9f427b.txt:25–41`):

| row | µs | calls | what it is |
|---|---|---|---|
| `lsk<1,1,2,false,4,true>` | 26.5 | 2 | compressed qkv + pooler, one demangled name |
| `_skinny_kernel` | 7.1 | 1 | o |
| `lsk<1,1,2,false,2>` | 4.8 | 1 | plain unpooler |
| `lsk<1,1,2,true,2>` | 5.0 | 1 | router hilo, not a projection |

Kernel sum 110.7 µs, GPU busy 99.3 µs, scored 82.07 µs. The profile says an overlapping kernel's time includes the wait for the one before it, so the rows add up to more than the wall. The printed time is already the total for that kernel name: 26.5/110.7 = 24.0% with calls=2, so "calls N" is not a multiplier. The same check holds for v32s `nvjet … TNT` 36.3/498.7 = 7.3% with calls=2, and for v16s `splitKreduce` 6.3/399.8 = 1.6% with calls=2. The idea's "6.3×2 = 12.6" and "36.3×2" double-count.

Projection rows on this profile: 26.5 + 7.1 + 4.8 = 38.4 µs, 34.7% of the kernel sum, including PDL waits. Scaled by scored/kernel-sum: 28.5 µs. Adding the router (5.0) gives 43.4/110.7 = 39.2%, which is the idea's own §0.3 "proj 39%". That share and the "53.9 of 82.07 = 66%" sentence cannot both describe this call. 66% is the old isolated sum divided by this row's scored median.

### (c) 4.17 and 4.61

**4.17 TB/s is not the harness rate.** `TASK.md:54` and `h200/replica_core.py` `JUDGE_HW` both use 4.8 TB/s (or 989 TFLOP/s, which is ~0.2 µs here and does not bind). Published d1s floor 40.02 µs × 4.8 TB/s = 192.1 MB. The idea's 167 MB is the zero-`router_load` count (130 + 8.4 + 28.3 + 0.6), which recomputes to 167.3 MB and 34.9 µs at 4.8 TB/s. The published floor is longer because `task.yml`'s `router_load` / `router_distinct` are not in the repo (`reference.py:675–688` charges `touched` and `local_routes` from them). Dividing an under-count by the published 40 µs is what produces 4.17. d32s is the same move: published 84.51 µs × 4.8 TB/s = 405.6 MB, not the idea's 353 MB.

**4.61 TB/s is the 2× byte error, not a measured MoE rate.** LAB-CT weight-only, corrected: W13 37.749 MB / 16.37 µs = **2.31 TB/s**, W2 18.874 MB / 11.28 µs = **1.67 TB/s**. The idea's 4.61 and 3.35 are exactly twice those. A dequant GEMM at 96% of the 4.8 TB/s HBM3e peak is not plausible, and it contradicts the MoE track's own probes: flat read of the touched experts' codes is 3.6–3.7 TB/s, and "the H200 does not stream these bytes at 4.1+ TB/s with LDG" (`problems/moe_w4a16/NOTES.md:872–874`). The 4.40–4.45 TB/s figure in the r20 handoff (`NOTES.md:64`) is a STREAM-like plain read at ≥ 64 KB in flight per SM, not this GEMM. The W13-vs-W2 ratio (~1.38) survives the correction. The absolute rates do not.

On that same LAB-CT chain the pooler at 3.06 TB/s of raw BF16 was the faster stream, not the MoE.

Standalone, different problem, same kernel family (`dev/cz7/NOTES.md:75, 112`): judge poo1 plain 17.62 µs → 3.81 TB/s on 67.11 MB; compressed poo1 F3 15.41 µs → 3.27 TB/s of compressed bytes (4.35 TB/s BF16-equivalent). qkv1 compressed F3 10.71 µs on 28.31 MB → 2.64 TB/s of compressed bytes. qkv m=1 is latency-bound: fewer bytes bought ~0.5–1 µs, not a 25% time cut. Those are bf16_proj times, harness included, not in-layer.

`NOTES.md:656` already says the T ≤ 8 projections are DRAM-bound at "pool stage 22.4 µs ≈ 3.4 TB/s with the router" (67.1 + 8.4 MB). The idea cites that line as the backlog's assumption and does not mention the 3.4. The phrase "per-stage bandwidth only 1.5–3 TB/s" is not in `NOTES.md:741`. That paragraph is the iso table only.

### (d) "lsk depth/tiling never tuned in-layer"

Narrowly true for decode's own A/Bs, false as "depth was never tuned".

Decode TUNE3C / TUNE5 / TUNE10 / TUNE12 changed PDL modes (`NOTES.md:787, 11007–11008, 656, 713`). They did not sweep D or the tile. The frozen plain table is the bf16_proj m=1..128 winners (`LSK_VARS`, `:4141`).

The compressed depth sweep happened on cz7, which is the source of `CZ_PLAN`. Check B's hypothesis was bytes-in-flight (`dev/cz7/NOTES.md:81–93`). Round-2 built D=3 `(1,1,3)` and D=4 `(1,1,4)`; `(1,1,4)` MINB3 was dropped for a 172 B spill (`:79`). Adopted: C132 D=2 MINB4 S=3 for qkv1/qkv8, C132 S=2 for poo1, C138 S=4 for qkv16. `CZ_PLAN` is those winners, and this job adopted them (log line 42). In-layer, O8-5 `cz_all2` already delivered T1 −2.8/−2.5 µs, T8 −2.0/−2.4, T16 −2.6/−4.2 (`NOTES.md:712`), about +1.2% geo, and that is inside the 1.794× row. qkv32 compressed lost to skinny on the bf16 problem (16.86 vs 19.36 is the check note the idea leans on; this row's T=32 qkv is `skinnyR`, not lskc). Pooler PDL in every mode loses +4 to +9 µs (`NOTES.md:713`, TUNE12 at `:656`). The 32 KB smem pre-stage won on the synthetic LAB-CT chain (80.98 vs PDL 88.24) and lost in-layer, because launching the pooler early starves the side-stream router.

So a D ∈ {3,4,5} sweep of this lsk is a repeat of a sweep that already lost, run on a row that already has the winning compressed configs at T ≤ 16. The TMA smem ring was not built. It should not be built before the counter below.

### What is still true

Projections are ~35% of the d1s kernel-sum (router folded in, ~39%) and they are not at 4.8 TB/s. Compressed pooler, outside the layer, is already ~3.3 TB/s of the bytes it actually reads. The open question is in-layer contention and PDL wait, which the profile cannot separate. MoE at small batch is the slower stream once the bytes are corrected (2.31 and 1.67 TB/s on the old iso chain; 23.1 vs 16.6 µs in this profile, and the 16.6 includes the wait for K1). That matches the project's gap notes better than a projection-bandwidth reframing.

## Score model (§0.1–0.2)

**VERIFIED**, with two corrections.

Recomputed from the printed scored medians: geo **1.79439** against reported 1.7943958. Load speedups: d1 2.058, d16 1.839, d32 1.592, v1 2.121, v16 1.637, v32 1.597. Their table matches.

`%/µs = 100 · (1/6) · w / L_ours` is the right derivative. Their printed coefficients are about 0.5% low on the first sliding cells (d1s 0.1447 vs 0.1455, v1s 0.0990 vs 0.0993). Later products use their table, so they are internally consistent and slightly conservative.

**The sentence "10 µs at every sliding shape = 0.436%" is off by 10×.** 0.436 is the sum of the six sliding `%/µs` values, i.e. the effect of 1 µs on each sliding shape. 10 µs on each is **4.38%**. The full-shape twin "0.152%" is the 1 µs figure; 10 µs would be 1.52%. Nothing else in the arithmetic uses that sentence.

"2.40 needs −25.2% off every load" is a time cut (2.40/1.7944 = 1.338 → time × 0.748). Screened 2.2446 needs −20.1% time. Both match.

Board (`lb_muse_decode_layer.json`): `ranked` is **789** (790 row objects, one of them the SGLang baseline at speedup 1). Leader pjmullin3 2.3986, screened 2.244585 (−6.42%). Rank 3 bomboclatdaru 2.3104, screened 2.2376 (−3.2%), so the "shape-sensitive" reading of a 6.4% drop is a guess. Rank 6 caoshiyi 2.2571, 1 attempt. Our row rank 166, 1.7944, 7 attempts, `to_first` 1.3367. The rank cutoffs check exactly: 160 rows ≥ 1.8020, 120 ≥ 1.8780, 100 ≥ 1.9202, 60 ≥ 2.0356. "+1% geo ≈ 15 ranks" is in the right range near us and is not a constant.

"Leaders sit at the byte wall with lossless-compressed projections" (§5) is speculation. Do not plan from it.

## The measurement that settles it

Already booked as **O3b** in `h200/DEV_SESSION_2026-10-28.md`, next to O3 (the nsys chain timeline, backlog D4). Do this before any projection or fusion kernel work. No `okc` from the session.

Shapes, in this order: d1s, d1f, then one T=16 sliding and one T=32 sliding (O3b's set). Add v32s if the clock allows: that is where the four `nvjet` rows live. One captured call per shape, CUDA graph, cold L2, replay. The driver is `h200/remote_dev.sh run`.

ncu, one replay per kernel. Elapsed throughput **includes** `griddepcontrol.wait`, so a waiting kernel looks slow. Read bytes and elapsed rate together, and read them against the O3 nsys timeline (GPU-metrics DRAM throughput vs time) so a wait-then-burst is visible.

```
ncu --target-processes all --replay-mode kernel \
    --kernel-name-base demangled \
    --kernel-name regex:'lsk_kernel|moe_gemm|skinny|nvjet|splitKreduce' \
    --metrics dram__bytes_read.sum,dram__bytes_write.sum,dram__bytes.sum.per_second,dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum,launch__grid_size \
    <graph replay of one call>
```

nsys companion, same replay, for the timeline half (O3):

```
nsys profile --gpu-metrics-devices=all -t cuda,nvtx -o /tmp/decode_o3b_<shape> \
    <same graph replay>
```

Compare `dram__bytes_read.sum` to the format, not to raw BF16:

- lskc weights: 0.75 × N × K × 2, plus the exception list (~0.01% of elements).
- plain lsk, skinny, nvjet weights: N × K × 2.
- MoE W13: `experts_touched × 2 × 4096 × 4096 × 0.5625`. W2: `experts_touched × 4096 × 4096 × 0.5625`.
- Do not divide profile GPU time by raw BF16. Do not multiply a printed profile row by its `calls` count.

Kill the projection-bandwidth round if, on d1s, compressed qkv+pooler read about 0.75× BF16 and the memory-active DRAM rate (nsys burst, not the wait-inflated elapsed) is ≥ 3.5 TB/s, while `moe_gemm` W13 is at or below ~3.5 TB/s of its real NVFP4 bytes. In that case the remaining gap is launch, wait, and the W2 tile, which is I3, not a TMA ring.

## Per idea

Corrected gains use the recomputed `%/µs` and are geo over the 6 loads. "Owner" is the track, not a person.

### I1. Four projection GEMVs to 4.4 TB/s. PARTLY. P3. Do not build.

The +9.4% / +5% arithmetic closes LAB-CT's raw-BF16 iso times to 4.4 TB/s, using a MoE target that is 2× high (§ above). On this row qkv and pooler at T ≤ 16 are already lskc. cz7's D=3 and D=4 builds lost; D=2 MINB4 is what shipped. In-layer compression is already in the score (O8-5, `NOTES.md:712`). o is skinny BF16 (7.1 µs in the d1s profile, wait included). The T=1 unpooler is plain lsk (4.8 µs).

Corrected gain of another D/S pass: **≤ +0.5% geo**, and only if O3b shows an exclusive byte rate under ~3.0 TB/s on the compressed pooler after the wait is removed. The +5% (range +2…+9) does not survive. TMA ring: untried, and it was aimed at a MoE that is not at 4.6. Do not start it off a counter that has not been run.

Venue: the O3b counter on tomorrow's H200. Local 5070 Ti only if a variant is actually written, and then for correctness only. Owner: orchestrator for the counter; bf16_proj if a variant is justified afterwards. Not a judge check.

### I2. Re-tune cuBLAS at T=128/256. PARTLY. P3 for a decode re-sweep.

The 128 µs figure double-counts. v32s profile (`:210–227`): `nvjet` 36.3 (calls 2) + 32.2 + 23.5 = **92.0 µs** total for those four kernels, plus skinny 9.1. 188.7 MB / 92 µs = 2.05 TB/s of raw BF16 if those four rows are the four projections, and the 92 µs includes waits, so the true rate is higher. The 96×64 row is 23.5 µs at v32s and 22.7 µs at v32f; calling it the o-GEMM at 0.74 TB/s is an attribution this profile does not make. v16s `splitKreduce` is **6.3 µs total for 2 calls**, not 12.6 (`:183`).

The algo sweep the idea proposes as step (a) already ran. O9-7 (`NOTES.md:660`): nothing at M=128; at M=256 pooler algorithm a3 saved −10/−17 µs in-layer and is frozen as `LT_FROZEN` (`cand_o10k_cz_frozen.py:12109`, log line 38 `qkv=LT0 o=LT0 pool=LT0`). O9-8 confirmed it. "Never bandwidth-checked" is true only in that they printed time, not TB/s. The time A/B is done.

Extending lsk+cz to M=128/256 is a different bet, and the m=32 evidence goes against it: this row's T=32 qkv is `skinnyR`, and cz7's compressed m=32 pooler was about flat versus plain (`dev/cz7/NOTES.md:100`, poo32 19.09 → 18.5–19.1). x is re-read as M grows (`LSK_MAX_ROWS` comment, `:4143`).

BACKLOG B2 and B3 are this mechanism on the **bf16_proj** problem, already assigned. B3's "sweep missed the no-reduce sibling" was marked wrong there; the sibling is pinned in lab check `9085c5444b1a463d`.

Corrected gain of a decode re-sweep: **~0 to +0.2%** unless O3b/O5 shows one projection under ~2 TB/s of actual DRAM bytes with the reduce separated. The +1.5% (0.6–2.5) is the double-count. Venue: attribute the four v32s `nvjet` rows inside O3b. No second algo sweep, no judge check. Owner: bf16_proj for B2/B3; decode does not re-own it.

### I3. W2 rate at T ≤ 16. PARTLY. P2, conditional on the counter.

The asymmetry is real after the byte correction: LAB-CT 2.31 vs 1.67 TB/s, ratio 1.38. This profile's 23.1 vs 16.6 µs (`:28–29`, variants `<8,8,2,1,2049>` and `<8,4,1,1,18945>`) is the same direction, and the 16.6 includes the wait for K1, so the profile overstates how slow W2 is.

Closing 1.67 → 2.31 on the old 11.28 µs iso is **~3.1 µs**, not a close to 4.4. At d1s that is ~0.45% geo if it transfers in full. The in-layer exclusive gap is smaller. Take **+0.2–0.4%** as the ceiling, not +0.6 and not the +1.1% pre-discount.

"Never looked at" overstates it. Those variant ids are sweep winners, and `MS_ALTS` (`:3461–3466`) already lists W2 alternatives per bucket (`O8_MS_EXTRA` is off, so they are not in this build). Whether bs ≤ 16 W2 `ks` was swept by end-to-end time only is the part that is still open.

Venue: H200 LAB, after O3b, and only if W2's exclusive bytes/s stay well below W13 once the K1 wait is removed. Not a judge check first. Owner: moe.

### I3b. Port MoE r19 (mkw) into bucket 256. PARTLY. P2, admission experiment only.

The −4.2% / −3.5% citation is the intermediate H2 lab (`problems/moe_w4a16/NOTES.md:313`), where bs128 was +9% (worse). The shipped result is later: exact check `5b993804feaf4d88` = 1.928×, bs256 speedup 2.109 against a board-era ~1.90 (`NOTES.md:163, 408–409`), about **−10% of that shape's time** on the MoE problem. The idea's "the measured win is 4%, so cut the old +1.2% down to +0.5%" uses the early lab and misses FC. Neither number transfers 1:1. MoE is only part of the layer. Decode already tried a large-bucket MoE swap: O8-3 adopted a4both at T=256, O8-4/O8-5 dropped it (no judge reproduction; 1–3% slower at T136–200, `NOTES.md:681, 712`). The r19 kernels are not in this file. The profile's bucket-256 MoE is the r15/r17-style `moe_gemm`, not mkw.

mkw wants a second ~0.9 GB lossless NVFP4 permutation (`NOTES.md:243`) and a 38–50 s build (`:228`). This job finished prepare at **169.1 s** (log line 52), admission deadline 250, failsafe 290, judge kill 300 (`TASK.md`, `PREP_DEADLINE_S` at `:10576`). A 45 s build fits the kill on a fast node (169+45 = 214) and can still be refused by the slow-node admission (factor 1.35). The idea's "202 s used / 250 s hard" matches neither this log nor the judge kill. A lossless permutation that **replaces** the NVFP4 layout is what the MoE problem shipped. Keeping both copies is a wider store (`TASK.md:102`).

Corrected gain: **unmeasured**. Quote ~−10% of the MoE-problem bs256 time as the upstream result, then expect a fraction of that in-layer, with a real chance of the a4both outcome (no gain). Do not quote +0.5% as if −4% were the best measurement. Venue: H200, build into a temporary module, time v32 only, decide admission before any check. Owner: moe.

### I4. Fold `combine` into K2 via `fz`. PARTLY. P3, after O3.

The code fact is right, with the tone wrong. `_ms_fused` (`:3422–3454`) does fold combine when `fz` is on: it calls `_ms_gemm2` with `fz=1` and returns at `:3450` without `ext.combine`. `_ms_fused2` (`:3602–3631`) reads `fz` and then uses it only as a DF kill: line 3612 `if fz or not (_ms_is_dfl(v1) and _ms_is_dfl(v2)): df = 0`, comment "o10e: DF only between two DFL builds, separate combine", and line 3630 always calls `ext.combine`. `_ms_moe` (`:3634`) always calls `_ms_fused2`. So the scored path never hits the fold. It is an omitted branch with a comment, not a silent disable of a path the row runs. `fz_ok` is read at `:3434` and never set in this file, so `_ms_fused`'s fold is unreachable here too.

The discount from BACKLOG D1's +1.9% is fair. d1s `moe_combine` is 8.4 µs for 8 × 4096 × 4 = 128 KB, and that 8.4 includes the K2 wait. At T=256, y is 256 × 8 × 4096 × 4 = 33.55 MB fp32, a 7.0 µs floor at 4.8 TB/s, against profile rows of 28.1 µs (v32s) and 29.3 µs (v32f), both wait-inflated. Their −5…8 µs is an upper bound on launch plus a re-read, not on the whole row. Realistic geo **+0.1–0.3%**, and only if O3 shows the combine's exclusive time. The MoE track's fused combine lost on mkw (BACKLOG D1). Rules: fine if the fp32 accumulate stays. Venue: H200 after the O3 timeline. Not a check until the gap is exclusive. Owner: decode.

### I5. `ffn_bnd` into the unpooler epilogue. PARTLY. P3.

`fuse_boundary` lost everywhere, T1 +17 µs, T32 +46 µs (`NOTES.md:1021`). The narrower "last kernel only" design is untried. The 8.4–8.7 µs the idea quotes are the **v32** rows (`:220, :240`). At d32s, `ffn_bnd` is **6.3 µs** (`:108`) and includes the unpooler wait. A −3 µs claim is most of that row. `cbnd` is already `(1, 0, 1, 1)` (attn + ffn + PDL, row_norm off), confirmed in the log as `cb=1011`.

Corrected gain: **+0.1–0.2%** if about 1 µs of d32s/d16s is exclusive. Venue: only if O3 shows that gap. Local 5070 Ti for correctness if it is built. Owner: decode.

### I6. Attention merge into the o prologue. PARTLY. P3.

`wv9t::merge_tu<8>` is 9.4 µs at v32f (`:238`) and 10.0 µs at v16f (`:200`). v32s shows `wv9` 13.0 µs (`:218`); the merge kernel is in the truncated tail, not confirmed at 4 µs. Traffic 8 × 256 × 1024 × 4 = 8.39 MB → 1.75 µs at 4.8 TB/s. The 9.4 µs includes the attention wait, so "7.4 µs is latency, fusing removes it" is not established. Their +0.28% needs −9/−8/−4 exclusive µs.

Corrected gain: **~+0.05–0.1%** if the exclusive merge is a couple of microseconds. Untried. The partial layout belongs to the attention track. Venue: H200, two tracks, after O3. Not a check first. Owner: attention, with decode on the o side.

### I7. `row_norm` into the qkv prologue / force `cbnd`. ALREADY-TRIED. Drop.

The title says qkv prologue. The experiment says force `_cb(plan, 1, T) = 1`, which is the **row_norm** slot of `cbnd = (attn, rownorm, ffn[, pdl])` (`:4197`). That slot is 0 in every frozen T ≤ 32 plan, on purpose. R3-2 (`NOTES.md:780–782`) tested cluster row_norm on against Triton kept (`-rown_p`) and **kept Triton at every T ≤ 32**. The profile still shows `_row_norm_kernel` at 2.0 µs (d1s), which includes its wait. The sweep candidate `all_p = (1,1,1,1)` is still in the file (`:11699`) and is not the plan.

The "2 µs is 2.4% of d1s, so +0.35% geo" treats a wait-inflated row as exclusive work on the critical path. Gain of forcing the slot: **~0**, already measured as a loss. The redundant-per-CTA norm is a different, untried kernel and saves 8 KB at T=1. Do not schedule it. Owner: nobody.

### I8. `qkv_post` into the attention prologue. PARTLY. P3.

`_qkv_post_kernel` is 6.9 µs at v32s (`:222`). v32f's copy is in the truncated "3 more" rows, so 6.9 µs there is not confirmed. wv8f, the fused prologue at T8f, lost: 130.2 vs 127.4 (`NOTES.md:656`). Their +0.1% takes −3 µs of a 6.9 µs wait-inflated row.

Corrected gain: **≤ +0.05%**. Listed so it is not re-derived. Venue: do not spend the H200 session on it. Owner: attention, if anyone.

### I9. Router → pooler fusion. ALREADY-TRIED. Drop.

The idea's own conclusion (do not build, ceiling ~0.5 µs) matches LAB12. The numbers match `NOTES.md:654`: T1s base 91.4, rt1 89.2, rt4 88.8, rt4p1 90.1; T8s 133.9 / 131.5 / 131.5; T16s rt4 169.1 vs base 166.7 (worse). Side stream 2.4–2.8 µs at T1/T8, almost all DRAM contention with the pooler.

The citation is stale. `NOTES.md:585–586` **already says DROPPED**. The "ranked next step: fuse the router" sentence is the round-8 handoff at `:688–690`, which O9-1 retired. `o9/pr_src.cu` is unbuilt. Pooler PDL loses in every mode (`:656, :713`). Corrected gain: **~0**. Owner: nobody.

### I10. PDL trigger placement. PARTLY. P3 for the attention edge only.

"Unpooler mode 1 adopted at T16/T32" was true of the plain-lsk TUNE10 result (`NOTES.md:713`, −0.3…−1.2 µs). It is not the live T=16 plan: cz replaced that unpooler with C104 **PDL mode 0** (log line 42, `T16:unpooler=C104s1p0`). T=1 and T=8 unpoolers are plain lsk **PDL mode 2** (`O8E_PLANS`, log `unp=L0:s4p2`), not "mode 0". TUNE10 swept mode 1 and mode 2 at T1/8/16/32 and adopted mode 1 only at T16/T32. Extending mode 1 to buckets 1/8 is a cell that was measured and not kept. T=128's unpooler is cuBLAS-T, so there is no lsk PDL mode to flip.

The attention→o trigger (I10b) is untried. o may pre-issue its own W loads before `griddepcontrol.wait`. o may not read `attn` before the wait. Net ~2–4 µs at v32f is their estimate; 3 µs there is 0.0085 × 3 ≈ 0.03% geo, and their +0.15% adds v16f and d32f at the same unverified size.

Corrected gain of I10b: **~+0.05%**, with an audit. Venue: H200, only inside the O3 timeline if the o kernel is visibly waiting on the merge. Owner: attention for the trigger, decode for the o wait. I10a: drop.

### I11. One kernel, two stages. VERIFIED as a no. Drop.

The only pair without a data dependency is router ∥ pooler, and I9 measured that ceiling. A fused qkv+pooler cannot exist with attention between them. A grid-wide barrier is the LAB-CT megakernel's failure mode. Gain: **0**. Owner: nobody.

### I12. Megakernel. ALREADY-TRIED. Drop.

The table matches LAB-CT exactly (`NOTES.md:741–743`): plain 91.17, PDL 88.24, PDL+32 KB 80.98, megakernel G=264 82.98, sum of iso 84.00. Chain tax 7.17, PDL saves 2.93, megakernel 2.0 µs slower than the best pre-stage. `RENTAL_2026-10-27.md` is coarser (chain ~7.5 µs, PDL saves ~1.5 µs) and is the same experiment.

The "consistent with Hazy because our MoE is already at 4.6 TB/s" sentence uses the bad rate. The measurement stands without it. Residual chain tax after PDL on that lab is ~4.2 µs, and the in-layer pre-stage that was supposed to collect it lost (+4…+9 µs on the pooler). Do not rebuild, and do not condition a rebuild on I1. Gain of another megakernel: **negative on the evidence we have**. Owner: nobody.

### I13. Graph audits. PARTLY. Drop.

G1 (single stream after the router fusion) dies with I9. An event node at 0.2–0.4 µs is not a 0.05% geo item worth a kernel. G2: `pfa_s=-1`, `pfw2=0`, `pfu=0` in the frozen plans and in the log. Keep it that way. G3 and G4 are notes, not changes. Gain: **0**. Owner: nobody.

### L1. Compress NVFP4 scales. PARTLY. P3.

Lossless compression is allowed (`TASK.md:102`). Scales are 1 B per 16 values, 11% of an NVFP4+scale stream. Halving them saves ~5.5% of MoE bytes. At d1s that is ~3.1 MB on the corrected 56.6 MB, about 0.6 µs at 4.8 TB/s if the unpack is free. The idea's "−9 MB ≈ −2 µs" and "−80 MB at v32s" use the 2× MoE sizes. Unpack per 16 values can eat a 0.3 B saving. Prepare would re-encode ~1.8 GB inside the admission budget.

Corrected gain: **≤ +0.3%** if unpack is free, which is the part that is not shown. Venue: do not spend tomorrow on it. Owner: moe, later.

### L2. `y` in BF16. RULE-RISK. Drop.

The reference sums the eight expert outputs in fp32. BF16 rounding per expert is the wrong side of the tolerance, and the tail is already ~0.1% per call at short-context B32 (`NOTES.md:178`). The idea says do not. Agree. Gain: do not price it.

### L3. Split the full-attention KV read. PARTLY. Not this list.

Two grids and a second merge is the attention track's split-KV item. The "524 MB at 2.2 TB/s" rate was not re-derived here; v32f `wv9` is 217.2 µs (`:231`) and a full B32 KV read is on the order of 32 × 80000 × 128 × 2 = 655 MB, which is ~3.0 TB/s if that row were a pure KV read. It is not a pure read. The +1–2% is the idea's guess.

Corrected gain: **unknown, attention-owned**. Venue: the attention agenda, not a decode check. Owner: attention.

### L4. Keep `s` L2-resident across four passes. PARTLY. P3.

`s` at T=256 is 8.39 MB fp32. Four passes are 33.6 MB, ~7 µs at 4.8 TB/s only if every pass misses. The pooler and the MoE stream far more than the 50 MB L2 between those passes, so a window set on one call does not survive them. Within-call is legal. Corrected gain: **~0 to +0.1%**, unmeasured. Drop from this round. Owner: decode, only if a profile shows `s` actually missing four times.

### L5. A second 0.9 GB MoE copy. RULE-RISK. Drop.

A retained second copy is a wider store than the weights given (`TASK.md:102`: repack and lossless compression are allowed; a different precision is not; two resident copies are wider). A permutation that **replaces** the NVFP4 layout is the MoE r19 pattern and is I3b's problem, not a shortcut around it. The "202 s used, 250 s hard" pair is wrong for this job (169.1 s measured; 250 is the admission deadline; the judge kill is 300). Gain: none as a separate idea.

### L6. L2 prefetch of the next stage's weights. ALREADY-TRIED. Drop.

`pfa`, `pfr2`, `pfw2`, `pfu` lost. TUNE12 `pfr2` loses at every bucket (`NOTES.md:656`). Frozen plans have `pfa_s=-1`, `pfw2=0`, `pfu=0` (log line 51). The stated mechanism, evicting the KV tiles whose reuse the attention needs, is the note's reading. Do not repeat. Owner: nobody.

### L7. Recompute the router from `s1`. VERIFIED as a null. Drop.

The router still needs `h = rmsnorm(s1)·(1+w)`, an 8192-wide read per token, which is the same traffic moved earlier. Gain **~0**, as the idea says. Owner: nobody.

## Ranked shortlist

1. **O3b, the DRAM-byte counter** (command above), on tomorrow's H200, before any kernel work. This is the decision, not a build. Owner: whoever runs the session. 15–20 min, already on the agenda.
2. **O3, the nsys chain timeline** (backlog D4), same session, all 12 shapes. Idle gaps size I4/I5/I6. 10–15 min, already on the agenda. Router→pooler is not an open question for it.
3. **I3, W2 `ks`/`dss`**, only if O3b shows W2's exclusive bytes/s still well below W13 after the K1 wait is removed. Ceiling **+0.2–0.4%** geo, not +0.6%. H200 LAB. Owner: moe. No judge check until the iso pass is ≥ 15% at bs=1 on the corrected byte rate.
4. **I3b, r19 FC into bucket 256**, only as an admission-budget experiment on the H200. Quote the MoE problem's ~−10% at bs256 (FC, 2.109 vs ~1.90), not the intermediate −4.2%. a4both already failed to transfer. Temporary module, v32 only, no check until the build admits on the slow-node factor. Owner: moe.
5. **I2, attribute the four v32s `nvjet` rows** while O3b is up. Do not re-sweep algorithms (O9-7/O9-8, `LT_FROZEN`) and do not move B2/B3 onto this row. Owner: bf16_proj.

Sum of what this shortlist can honestly promise, if I3 and I3b both hit their ceilings: on the order of **+0.5–1.5%** geo from decode-owned MoE work, plus whatever the counter unexpectedly shows. It does not reach 1.95, and it does not reach the screened 2.2446. The idea's +8.7% sum does not survive the byte correction.

## Dropped

- **The §0.4 reframing** (projections at 1.5–3.1 TB/s, MoE at 4.61, 53.9 of 82.07 µs, harness floor 4.17). Wrong bytes, wrong clock, wrong binary. See the verdict.
- **I1 as a +5% build** (D-sweep, S-sweep, TMA ring). D=3 and D=4 already lost on cz7; the winning lskc configs are already in this row; the TMA ring waits on a counter that is expected to kill it.
- **I7.** Cluster row_norm was swept in R3-2 and Triton was kept. `cbnd` index 1 is 0 on purpose.
- **I9 and I13.G1.** LAB12 measured the ceiling. `NOTES.md:585` already says dropped. The draft kernel stays unbuilt.
- **I10a.** Unpooler mode 1 at T1/T8 was in TUNE10 and was not adopted. Live T=16 unpooler is lskc mode 0; T=1/8 are mode 2.
- **I11.** No independent pair left.
- **I12.** LAB-CT: megakernel 2.0 µs slower than PDL + 32 KB pre-stage. The 4.6 TB/s premise is the bad rate.
- **L2.** BF16 `y` is below the reference's fp32 sum. Tolerance tail is already thin.
- **L5.** A retained second copy is a wider store. The prepare numbers attached to it (202 s, 250 s hard) are not this job.
- **L6.** `pfa` / `pfr2` / `pfw2` / `pfu` already lost, and the frozen plans have them off.
- **L7.** Same 8192-wide read, moved earlier. Gain ~0.

Parked, not false, not in tomorrow's plan: I4, I5, I6, I8, I10b, L1, L4. Each is a fraction of a percent after the wait is removed, and each waits on O3. L3 belongs to the attention track.
