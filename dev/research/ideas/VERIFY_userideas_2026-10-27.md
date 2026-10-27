# Verification of IDEAS_2026-10-27.md (user ideas)

Verifier: independent read of the idea file against `dev/r12/cand_r12_a.py`, judge profile
`dev/r12/profiles/cand_r12_a.9a6aabaa811e487f.txt` (1.37635×, score_us 3509.87, CI [1.356, 1.397]),
`TASK.md`, `reference.py`, `dev/r12/NOTES.md`, the r2/r7/r9/r10/r11 NOTES, `dev/h200_lab/RESULTS.md`,
and the 2026-10-27 H200 tails `dev/r12/logs/h200_0003_lab4.tail.log` and `dev/r12/logs/h200_0004_lab6.tail.log`.
No GPU, no `okc`, no ssh. Claims below are verified only where this pass checked them.

History verdicts use NEW / PARTLY TRIED / ALREADY REFUTED. Claim verdicts use VERIFIED / PARTLY / WRONG /
ALREADY-TRIED / RULE-RISK. Gains are the judge's 6-load geomean (below), starting from 1.376. A move that
lands under about 1.40 sits inside this run's CI and is one-check noise.

## Scoring (the "25-shape geomean")

`TASK.md` lines 60–62: a load's time is the sum of its five layer times, each with weight 62. The speedup
is the geometric mean of the six load ratios (decode m=1/16/32, verify m=8/128/256). Weight 62 cancels
in every ratio. There are 30 scored shapes, not 25.

Recomputed from the profile's two-decimal columns: load ratios 1.445, 1.829, 1.392, 1.274, 1.224, 1.184,
geomean **1.37635**, matching the reported 1.376347. A 30-shape geomean of the same rows is 1.398 and is
not the score.

One microsecond off a whole load moves the score by 0.411% at m=1, 0.410% at m=8, 0.312% at m=16,
0.279% at m=32, 0.240% at m=128, 0.195% at m=256. The m=1/m=8 figure is 2.11× the m=256 figure.

## Measured claims

| Claim | Verdict | What the profile and the byte model say |
|---|---|---|
| Per-load µs table | VERIFIED | Sums of the 30 scored rows. m=1 59.46 / 41.14 / 28.86, m=8 75.40 / 41.22 / 28.99, m=16 75.13 / 53.97 / 41.42, m=32 76.96 / 60.39 / 41.76, m=128 85.78 / 70.06 / 43.90, m=256 101.70 / 85.91 / 51.67. Speedups match. |
| 1 µs at m=1/m=8 counts about twice 1 µs at m=256 | VERIFIED | Factor 2.11 on the 6-load geomean. |
| Every shape at floor+2 µs → ~1.60× | VERIFIED | 1.602. Clamping only shapes that are slower than floor+2, and leaving the faster ones, is 1.623. Several shapes are already under floor+2 (pooler m=1 scored 14.86 vs floor 13.99; pooler m=16 15.52 vs 16.06; unpooler m=16 15.31 vs 16.06). |
| ~1 µs per extra graph node (0.96 µs) | VERIFIED for tiny kernels | `dev/h200_lab/RESULTS.md` line 14: chain of N tiny kernels, ~0.96 µs per extra node at grid 1; 0.63 µs/node at grid 132 with early PDL. The same note: a real partial-grid kernel with PDL overlaps almost completely (extra kernel 10.4 µs plain vs 1.2–4.5 µs with PDL). For this row, `rk_zero` is the counterexample that stayed on the clock (next section). |
| Small shapes ~1.75 TB/s, ~3.5 µs fixed | PARTLY | Sliced unpooler is 8.40 MB (`reference.py`: N=1024 when m≤8). Scored 4.83 / 4.82 µs → 1.74 / 1.76 TB/s. Router m=1/8 (FP32 W, 8.41 MB) is 1.71 / 1.76 TB/s. Router m=16/32 scored is 1.63 / 1.57 TB/s. The scored-minus-floor gap is ~3.1 µs, not 3.5. Kernel times are lower: unpooler m=1 3.8 µs (2.21 TB/s), router m=1 3.7 µs. |
| o (16.8 MB) at m≤32 is ~6.2 µs, ~2.7 TB/s, vs a 3.5 µs floor | PARTLY | W is 8192×1024×2 = 16.78 MB. Floor 3.50–3.62 µs is the 4.8 TB/s line. Scored o is 6.12 / 5.93 / 6.28 / 6.17 µs (2.7–2.8 TB/s). Kernel times are 6.2 (lsk, m=1), 4.4 (`_tma`, m=8), **3.7 and 3.9 (`_tma`, m=16/32)**. m=16/32 device time is already on the floor (4.6 and 4.5 TB/s). A new kernel cannot be credited with the scored-minus-kernel gap of ~2.3–2.6 µs on those two shapes. |
| qkv m=16/32 is 11.5 / 12.9 µs vs an ~8 µs floor, on uncompressed lsk / `_sk` | VERIFIED | Scored 11.54 / 12.93, floors 7.93 / 8.00. Profile 5 is `lsk_kernel` 9.7 µs; profile 10 is `_sk_kernel` 10.0 µs. The ~8 µs figure is the BF16 speed-of-light, not a second measured kernel. |
| m=128 cuBLAS at 2.5–3.6 TB/s, memory-bound, ~128 FLOP/byte vs ridge ~206 | PARTLY | Ridge 989/4.8 = 206.0 FLOP/byte. Unique-byte AI is 119.5 (qkv), 112 (o), 122 (pooler and unpooler), all under the ridge. Useful bandwidth on scored time: qkv 2.57, o 2.60, pooler 3.37, unpooler 3.72 TB/s. On kernel time: qkv 2.54, o 3.61, pooler 3.11, unpooler 3.60. The 2.5–3.6 band is the right range; unpooler scored is 3.72. |
| pooler 20.85 vs 14.6, qkv 15.8 vs 8.4, "split-K + separate reduce" | PARTLY | Scored pooler m=128 is 20.85 vs floor 14.64. Scored qkv is 15.76 vs 8.42. The separate reduce is qkv only: profile 20 is `nvjet` 13.2 µs + `splitKreduce` 2.8 µs. Profile 22 (pooler) is one `nvjet` kernel. The frozen algo is `LTt:66/15/k1r0` (`dev/r12/NOTES.md`, check A). Split-K was removed from pooler because it won. |
| m=256 compute-bound, qkv ~500 and o ~517 TFLOP/s vs 989, qkv has 18 tiles of 128 rows | WRONG on the tile count and on o | qkv FLOPs 9.664e9. Scored 19.59 µs → 493 TFLOP/s; kernel 19.3 µs → 501. AI 224 > 206, so qkv is compute-bound (compute floor 9.77 µs, HBM floor 8.98). o FLOPs 4.295e9. 517 TFLOP/s is the 8.3 µs kernel; scored 9.18 µs is 468. o AI is 199.8, just under the ridge, and the speed-of-light is the memory floor 4.48 µs (compute floor 4.34). The running qkv kernel is `nvjet_sm90_tst_96x64_64x10_2x4_h_bz_TNN`: a 96×64 tile is 24×4 = 96 output tiles, and a 2×4 cluster multiplies the grid further. 2304/128 = 18 is a hypothetical 128-row tile, not this launch. |

Standings, checked against `dev/research/ideas/lb_muse_*.json` (saved boards, not a live pull):

- Leaders match: bf16 1.6367 colinlikescode, attention 3.0316 pjmullin3, MoE 2.6196 Abarbir12, decode 2.3986 pjmullin3, prefill 2.0252 ericligit05. Top-20 bf16 in that file is 1.5523–1.6367.
- Our saved ranks are bf16 234 at 1.3665, attention 111 at 2.1278, MoE 221 at 1.930, decode 166 at 1.7944, prefill 196 at 1.4652. The 1.376 submit would be rank 229 on that bf16 board (five teams sit between 1.3665 and 1.376). Attention run `c33f3be0d3f74437` is 2.1836× and would be rank 97 on the saved attention board. The file's #233 / #100 / #224 / #169 / #199 are a few places off these snapshots.

Absolute gaps from those speedups and the score_us values: decode 12.61 → 9.43 ms (gap 3.18), MoE 6.97 → 5.13 (gap 1.83), bf16 3.51 → 2.95 (gap 0.56), attention 1.72 → 1.24 (gap 0.48). The millisecond figures in the file match.

## Idea 1 — router as one kernel

History: **ALREADY REFUTED** for dropping `rk_zero` while keeping the split. The 132-CTA, ~2-row, full-K kernel drawn in the second sentence was not launched. Claim: **PARTLY** (the +1.385× arithmetic is right; the mechanism lost).

`rk_zero` is on three shapes only. Profile 14/24/29: router m=32 is `_tmap` 3.5 + `rk_zero` 0.7; m=128 is 5.1 + 0.8; m=256 is 6.6 + 0.9. Router m=1/8/16 is a single `lsk` kernel (3.7 / 4.4 / 4.5 µs). Subtracting 0.7/0.8/0.9 from the scored router times moves 1.376 → **1.384 (+0.56%)**, inside the CI. That matches the file's 1.385×.

What was measured, all slower or illegal:

- L2 check `9085c5444b1a463d` (`dev/r12/NOTES.md`): deleting the zero *outside* the timed replay was 13.27% / 9.92% / 8.02% faster at router m=32/128/256. That is a measurement, and it is a **RULE-RISK** if frozen (work outside the timed call). The legal split-1 store was 2.70× / 4.84× / 4.37× slower.
- Check B `6771fc588ad440b2`: cluster SA=1 store, no `rk_zero`, precise (err ~3e-6), best ratio 1.455 at m=32 and 1.57–2.42 on the other five. Refuted.
- Local `probe_router_zero.py`: last-CTA workspace copy (ATOMIC=2) 1.06–1.08× slower; first-writer spin 1.00–1.06×; prologue zero 1.09–1.13×.
- H200 `h200_0003_lab4` (2026-10-27): first-writer at the scored split, precise, ratios **1.246 / 1.221 / 1.218** at m=32/128/256. `dev/r12/NOTES.md` closed the line: no check C, no freeze.

A flat router time of 3 / 4 / 5 µs on all six shapes would be 1.450 / 1.423 / 1.397. The file's 1.436× sits near a flat ~3.3 µs. Current kernels are already 3.7–4.5 µs at m≤16, so 3 µs is under the best kernel we have on this byte count. Moving only m=128 and m=256 to 5 µs (the shapes still above 5) is **1.394 (+1.3%)**.

132 CTAs × ~64 KB is the right split of the 8.39 MB FP32 router (256×8192×4). That grid does not fit the 5070 Ti as a resident launch (70 SMs; m=32 tmap already faults at 172 KB shared, lab4 log). FP32 atomics are inside the 1e-4 router tolerance on the current tmap path; a new order still has to pass the 1e-3 probe rows.

Priority **P3**. Venue: do not spend an `okc check`. The H200 session already refuted the in-kernel zero. A different 2-row full-K kernel would be a new H200 microbench, and the split-1 store result is a strong negative prior.

## Idea 2 — one-shot o (m≤32) and sliced unpooler (m=1/8)

History: **PARTLY TRIED**. Claim: **PARTLY** (the stated targets reproduce 1.430×; m=16/32 o has no kernel left to remove).

Applying o→4.5 µs on four shapes and unpooler→3.0 µs on m=1/8 gives **1.430 (+3.9%)**, matching the file. Holding the public-unpooler 4.2 µs instead gives 1.416. The device times say the 4.5 µs target is real only at o m=1:

- o m=1 kernel 6.2 vs floor 3.50. Scored 6.12 tracks the kernel. 4.5 µs would save ~1.6 µs.
- o m=8 kernel 4.4 vs floor 3.53. A 4.5 µs target does not beat the kernel.
- o m=16/32 kernels 3.7 / 3.9 vs floors 3.56 / 3.62. Already there.
- Unpooler m=1/8 kernels 3.8 / 4.5 vs floors 1.75 / 1.76. Headroom is real. Our kernel is already faster than the "public kernel got to 4.2 µs" caution. I did not find that 4.2 µs number, or the "stream-K GEMV lost 1.3 µs to setup" number, in the NOTES.

Crediting only kernel movement, and keeping each shape's scored-minus-kernel gap: o m=1 → 4.5, unpooler m=1 → 4.03, unpooler m=8 → 3.32. Result **1.399 (+1.6%)**. o m=1 alone is **1.386 (+0.7%)**.

Related losses, not this exact kernel: `lsk` is already the register-direct one-launch path and is what the profile runs. `lzx` (x staged once in shared memory) lost every shape by 2–8 µs on the H200, including o m=1 9.60→11.94 event-µs (`dev/r10/NOTES.md`, check `5c9c00ec`). Those event times include the empty graph; the delta is the result. wstream lost to Triton on o m=1 in `dev/tough/NOTES.md`. A full-W shared-memory one-shot (127 KB/SM for o) was not the kernel in those runs.

132 × 127 KB = 16.8 MB in flight, which is the whole o matrix. The file's "~4.8 MB in flight" is one microsecond of HBM, a different quantity. H200 opt-in shared memory on the lab6 run was 232448 bytes, so 127 KB fits there. The 5070 Ti opt-in is 101376 bytes (`dev/r12/NOTES.md`), so the o kernel cannot be timed locally. The sliced unpooler is 8.40 MB, 64 KB/SM, which does fit locally for a correctness build. `RESULTS.md` line 18: a cold one-shot read topped out at 4.46 TB/s, and 16 MB at grid 264 was 5.60 µs. An o kernel at 4.5 µs (3.7 TB/s on 16.8 MB) is inside that read ceiling and faster than the 16 MB ramp point.

Priority **P2**. Venue: H200 paired replay against current `lsk` / `_tma`, o m=1 and unpooler m=1/8 only. Local 5070 Ti for a correctness build of the 64 KB unpooler kernel. No `okc check` until the microbench clears ~1.40.

## Idea 3 — replace cuBLAS at m=128

History: **ALREADY REFUTED** as a library swap, a quack/wgmma swap, and a 12-bit BN=128 kernel. Claim: **PARTLY** (the two arithmetic scenarios match; pooler is not the split-K kernel the sentence describes).

Stated targets pooler 17.5 µs and qkv 12 µs: **1.401 (+1.8%)**, matching the file. All four m=128 layers at 4.0 TB/s (qkv 10.11, o 4.78, pooler 17.56, unpooler 17.56): **1.424 (+3.4%)**, matching 1.423×.

What already ran:

- Pooler m=128 and m=256 are the L2 winners, installed in check A `a2299f3c4d3b4a3f` and still the kernels in `9a6aabaa`: one `nvjet` each, split-K 1, no `splitKreduce`. Same-tile no-reduce clones of the *old* split-K algos lost (qkv128 `66/28/k1r0` ratio 1.734, pooler128 `66/21/k1r0` ratio 1.659). The best other qkv128 tile confirmed at 0.971, under the 3% bar.
- Quack swap-AB, the operand swap this idea describes: L1, three configs, 4.0–5.6× slower. L2 no-swap configs, best 1.066 on o m=256, the rest 1.37–3.56× (`dev/r12/NOTES.md`).
- Round-5 hand-written wgmma lost every shape by 0.7–2.5 µs (`NOTES.md` round 5). r10's mma.sync x-in-smem tile at m=128 was 2.0–3.8× slower (`dev/r10/NOTES.md`).
- 12-bit past the lzk guard: `_lzk_ok` is `m <= LZK_MAX_ROWS * nb * 8` with `LZK_MAX_ROWS = 2` (`cand_r12_a.py:3874`, `:4016`), so m≤64 at NB≤4. H200 `h200_0004_lab6`: BN=128 S=2 was precise (err 1.49e-3 / 1.48e-3, under the 1% BF16 bar) and **4.74× / 7.64×** slower than the frozen LT route at pooler m=128/256. Lossless 12-bit is legal. This variant is closed. The session note says not to start the wgmma kernel from it.

The one number that is still sitting in the profile is qkv's serial 2.8 µs `splitKreduce`. Removing it and keeping the 13.2 µs main kernel would be **1.386 (+0.7%)**. The same-tile k1 result says the split earns more than 2.8 µs, so the reduce cannot just be deleted. Fusing it was the r5 wgmma attempt, which lost.

Priority **P3**, and not as written. Venue: no further `okc check` on cuBLASLt, quack, or BN=128 lzk. A fused-reduce microbench would be a later H200 run with a negative prior. sm_120 has no wgmma; local mma.sync does not time this.

## Idea 4 — m=256 stream-K, and compressed qkv at m=16/32

History: **ALREADY REFUTED** for compressed qkv16/32 and for x-in-shared-memory. **PARTLY TRIED** for "split K so every SM works" at m=256. Claim: **WRONG** on the 18-tile premise; the +1–1.5% band matches a plausible time cut that the sweeps did not find.

Compressed qkv:

- r7: "Not compressed (lzk loses there): o all m, unp-1024 slice m1/m8, qkv16, qkv32" (`dev/r7/NOTES.md` line 9).
- r10 check `5c9c00ec`: lzk on qkv16 lost again (S4 17.70 vs plain L4 16.13 event-µs). lzx, which is the "x K-slice in shared memory once per CTA" design, lost qkv32 16.80→21.18 and qkv16 16.13→18.91, and lost o as well. Killed.
- r12 agenda B9 records the same three losses and does not rerun them. The profile still shows uncompressed `lsk` / `_sk`, which is the consequence.

Putting scored qkv m=16/32 at 9.5 / 10.0 µs (near the kernel floor plus a small gap) would be **1.397 (+1.5%)**. That is the file's ~1.391×, and it is the gain of a kernel that has already lost.

m=256 stream-K:

- qkv256 and o256 incumbents are plain `cublas` / single `nvjet`, no `splitKreduce` (profiles 25 and 26).
- L1/L2 split-K crosses (splits 1/2/4/8) did not confirm a ≥3% win on qkv256 or o256. o256's best confirm fell to ratio 1.002. Quack split-K was slower.
- The 18-tile story does not describe `96x64` with a 2×4 cluster. o is on the memory side of the ridge, so "fill 132 SMs to raise TFLOP/s toward 989" is the wrong ceiling. The kernel at 8.3 µs is 1.85× the 4.48 µs memory floor; that gap is pipeline fill on K=1024, which is a fair question and a different one from idle SMs.

If qkv256 moved from 493 TFLOP/s to pooler's ~700 (19.59→14.0 µs) and o256 from 9.18 to 6.5 µs, the score would be **1.400 (+1.7%)**. qkv alone to 14 µs is **1.392 (+1.1%)**. A milder 16 / 7.5 µs pair is **1.391 (+1.1%)**. The file's "stream-K alone ~1.396×" sits in that band. The library search already failed to find it.

Priority **P3**, gated. Venue: H200, and the first experiment is a grid/occupancy read of the existing `nvjet` launch (cupti or the algo's tile counts), not a new kernel. If the grid is already several waves of 132, stop. No `okc check` on another compressed qkv16/32.

## Stacked 1.61×

Applying every stated target at once (router 4 µs, o≤32 at 4.5, unpooler m=1/8 at 3.0, qkv128 at 12, pooler128 at 17.5, qkv256 at 14, o256 at 6.5, qkv16/32 at 9.5/10) is **1.560**, not 1.61. The 1.60× figure is the separate floor+2 hypothetical. Those targets also include shapes whose kernels are already at the floor and shapes whose replacements lost by 2–7×. The credible slice (idea 2's kernel-limited cut only) is **1.399**.

## Other problems

### Absolute gaps

**VERIFIED.** Decode 3.18 ms, MoE 1.83 ms, bf16 0.56 ms, attention 0.48 ms, from the score_us values and the leader speedups above. History: not a kernel idea. Priority n/a.

### Overall rank sums decode-step time; formula unpublished; decode_layer and MoE matter most

**PARTLY.** Prefill is off the overall board by the problem statement (`problems/prefill_layer/TASK.md` line 33). The overall board is described in every problem `TASK.md` ("how much your best runs together would speed up a decode step") and in `dev/research/CATCHUP_2026-10-26.md`. It is not an unpublished inference from a "4 problems" badge.

`NOTES.md` (~14:15 UTC): on that day's boards, 176 of the top-200 overall ranks equal the team's decode_layer rank; ours was 166 on both; attention and MoE submits left overall at 166. Standalone MoE, attention, and bf16 move overall when they land inside the decode-layer submission. Adding the 1.83 ms MoE-board gap on top of the 3.18 ms decode-layer gap double-counts the MoE that already sits inside the 12.61 ms.

Priority: the ranking fact is the one to keep. Venue: the decode-port work, not another bf16 check.

### Prefill has the largest ratio gap but may not count

**WRONG** on the ratio, **VERIFIED** on the board split. Leader/ours: attention 3.0316/2.1836 = 1.388 (1.425 at the saved 2.1278 row), prefill 2.0252/1.4652 = 1.382, MoE 1.357, decode 1.337, bf16 1.189. Attention's ratio gap is the largest. Prefill does not count toward overall, and that is published, not a "may".

### Forum claim: the judge grades decode_layer / prefill on the residual update

**VERIFIED** as the judge's check. **WRONG** as a warning about our local harnesses. Not an unverified forum claim: it is the reference.

Both `problems/decode_layer/reference.py` and `problems/prefill_layer/reference.py` (`check_implementation`, the block at lines 650–662) subtract `carried = α1·α2·input_stream` and compare `stream - carried` to the reference update. They also compare the next attention input in full, the dequantized new K and V, and the routing. `TASK.md` in each problem states the same residual-update check. A full-stream relative L2 is a looser test, because the carried input dominates the norm, so a kernel can pass a full-stream compare and fail the update compare.

Our harnesses call that function:

- `problems/decode_layer/local_check.py` lines 86 and 132: `reference.check_implementation`.
- `h200/replica_core.py` lines 439–444: `self.ref.check_implementation` on the collected output.
- `problems/decode_layer/checks.py` `compare` (lines 31–43) is the relative-L2 primitive. It compares the tensors it is given. The reference passes the update, not the full stream. Prefill's `checks.py` is the same primitive.

A local pass through `local_check.py` or the replica is the judge's update check. The failure mode in the idea applies to a harness that compares the raw stream.

## In flight

The bf16 agent's r12 track already owns ideas 1, 3, and the m=256 half of idea 4: cuBLASLt at m=128/256, no-reduce split-K, and `rk_zero`. Today's H200 run closed `rk_zero` and BN=128 S=2. The attention agent's graph-node budget is the source of the 0.96 µs figure. The MoE agent's wgmma kernel is a different problem; `dev/r12/NOTES.md` already says not to start a bf16 wgmma from the lab6 cubin.

## Ranked: promising and untried

1. **One-shot issue of W for o m=1 and the sliced unpooler m=1/8.** P2. Corrected gain **1.399 (+1.6%)** if o m=1 reaches 4.5 µs and the unpooler kernels reach 3.0 µs with today's scored-minus-kernel gap left in place. o m=1 alone is 1.386. o m=16/32 add nothing: the `_tma` kernels are 3.7 and 3.9 µs. First experiment: H200 cold-L2 CUDA-graph replay, one kernel, 132 CTAs, against current `lsk` / `_tma` on those three shapes. Local 5070 Ti can correctness-check the unpooler (64 KB/SM) and cannot hold o (127 KB/SM, opt-in 101376). No `okc check` until the paired ratio is large enough to clear ~1.40.

2. **qkv m=256, only after an occupancy read.** P3. The 18-tile rationale is wrong for the shipped `96×64` / cluster `2×4` kernel. Upside if a custom kernel then matches pooler's ~700 TFLOP/s: qkv 19.59→14 µs is **1.392 (+1.1%)**. First experiment: confirm the launched grid from the existing profile or a cupti dump on the next H200 session. Several waves of 132 means stop. The L1/L2 split cross already failed the ≥3% bar on this shape, so a new kernel needs a reason the library tile set could not express.

## Drop

- **Drop `rk_zero` removal, last-CTA reset, and cluster reduction.** Free deletion of the zero is +0.56% and inside the CI, and it is illegal if the zero moves outside the timed call. Every legal protocol that kept the split lost: L2 split-1 store 2.7–4.8×, check B clusters ≥1.45×, local ATOMIC=2 / prologue-zero / spin ≥1.0×, H200 first-writer 1.22–1.25× (`h200_0003_lab4`). Stop the line, as `dev/r12/NOTES.md` already says.
- **Drop "replace cuBLAS at m=128"** (swap-AB, 4-way split-K, cluster reduce, 12-bit lzk past m≤64). Pooler is already the tuned split-1 LT kernel at 20.85 µs. Same-tile k1 on qkv lost at 1.73×. Quack lost at 4–5.6× (swap) and ≥1.07× (no-swap). H200 BN=128 S=2 lost at 4.7× / 7.6× (`h200_0004_lab6`). r5 wgmma and r10 mma.sync already lost the custom-kernel version.
- **Drop compressed qkv at m=16/32 and "x once in shared memory".** r7 lzk loses on both shapes. r10 lzx, the x-in-smem kernel, lost by 2–8 µs on every shape including qkv32 and qkv16. The profile is uncompressed because those losses were kept out of the table.
- **Drop m=256 stream-K as specified** (18 tiles of 128 rows, both qkv and o compute-bound, stacked to 1.61×). The running tile is 96×64; o is memory-bound at AI 200 vs ridge 206; the four stated targets together are 1.56× and count kernels that lost. Reopen only through the occupancy read above.
- **Drop the overall-rank reading that adds the MoE-board gap to the decode-layer gap, and the "prefill has the largest ratio gap" sentence.** Overall tracks decode_layer rank. Prefill is off that board by its TASK.md. Attention's leader/ours ratio is larger than prefill's.
- **Keep the residual-update check as written in the two `reference.py` files.** Do not add a second, looser full-stream compare. `local_check.py` and `replica_core.py` already call `check_implementation`.
