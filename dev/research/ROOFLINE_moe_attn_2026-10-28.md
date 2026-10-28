# Roofline: where `cand_vj_hard3` MoE and attention decode lose time (2026-10-28)

Team NotPellew, Open Kernel Challenge. Measured on the H200 dev box (`okc-h200p`, judge image, clocks locked
1980/3201, cold L2 per replay) against the two files we would ship:

- `problems/moe_w4a16/rebase/cand_vj_hard3.py` (md5 `f85f44d2770cd576e65f599e93fe8400`, judge 2.2961×)
- `problems/attention_decode/rebase/cand_vj_hard3.py` (md5 `8c222e4322b21dd8276caeada0aea432`, judge 2.5948×)

Both files are read-only here; nothing was submitted (`okc` not run).

**Ceilings used, as asked:** 4.3 TB/s DRAM (judge-measured LDG/TMA), 989 TFLOP/s bf16 dense (H200 SXM), 0.66 µs
smallest timable unit. `lost µs = t − max(bytes/4.3 TB/s, flops/989 TFLOP/s, 0.66 µs)`.

---

## 1. Headline

| | MoE | attention |
|---|---:|---:|
| weighted lost time, all scored shapes (`Σ w·lost`) | **6.36 ms** | **3.27 ms** |
| biggest single loss | bs 256, 38.5 µs | b32 full q8, 25.2 µs |
| score headroom to the 4.3 TB/s roof | **+24.5 %** | **+99 %** (mostly the two batch-1 loads) |
| shapes already ≥ 85 % of the roof | bs 16, 32, 128 | full layers, `q_len` 1 |
| worst relative shape (share of its own time lost) | bs 1, 40 % | b1 sliding q8, 91 % |

The MoE kernel is a **weight-streaming kernel at every scored shape** (flops time 0.2–34.9 µs against 23–199 µs of
DRAM time), and at bs 16/32/128 it already runs at 86–91 % of the 4.3 TB/s ceiling. What is left is (a) a
**fixed ~8.6 µs per launch** that costs 38 % of bs 1 and 17 % of bs 8 (and 48–59 % of the remaining loss at
bs 16/32/128 — halving it is worth +6.7 % of the MoE score), and (b) **bs 256, which is no longer bandwidth-bound**:
691 MB but 199 µs, i.e. 3.47 TB/s, with the dequant/MMA path (tensor 24.1 %, flops time 34.9 µs) on the critical
path.

Attention's `q_len` 1 full layers are also near the roof (3.87–4.03 TB/s, 90–94 %); its `q_len` 8 full layers are
not (80–86 %, and the largest single-shape loss at 25.2 µs). Its score, however, is carried by the
**sliding-window shapes (weight 46 of 62 per load, 74 %)** whose bytes are 0.6–19.4 MB and whose floor
is 0.66–4.5 µs but which take 4.9–15.0 µs: they are **latency-bound, not bandwidth-bound** (SM busy 1.7–24.5 %,
tensor 2.5–9.9 %, all CTAs resident, no wave quantization). That is where the attention headroom is: closing the
six shapes to their floors is worth **+41 % of the attention score** (+20 % if they reach ~3.5 µs).

---

## 2. Method, and how far to trust each column

**Timing (`t`) — judge-like, not ncu.** `h200/dev_roof/roof_time.py` builds each scored shape's inputs, captures
`kernel_fn` as a CUDA graph, replays it 21× with `replica_core.Timer` (300 µs spin gate, then a 512 MB L2 read
immediately before the replay — the judge's own recipe) and reports the median minus the replay overhead measured
the same way (2.21 µs on this box, 2.11 µs on the attention run; judge 4.06 µs, subtracted on both sides).
Per-shape spread (best-to-median) was 0.6–1.1 % for MoE and 0.9–3.7 % for attention; the small attention shapes
occasionally throw a 10–19 % outlier in the worst sample, so their medians are the noisier numbers here.

**Counters — ncu fast set on each kernel node of the graph, cold L2 per kernel** (`h200/ncu.sh --set fast`,
`--cache-control all`). Only counters are used from ncu: DRAM bytes, tensor-pipe %, SM throughput, occupancy,
waves, grid, and the warp-stall breakdown. **ncu's durations are not used** — with CUDA graphs they are inflated
badly (MoE bs 1: 24.7 µs of kernel, 227 µs for the whole-replay "graph" result; attention batch 1: 5.9 µs vs
189 µs). DRAM bytes do agree between the per-kernel pass and the whole-replay pass (54.09 vs 54.1 MiB at MoE bs 1),
so the byte column is solid.

**Cross-check against the judge, same file** (dev box / judge medians, both net of replay overhead):

| MoE bs | 1 | 8 | 16 | 32 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| dev box (this report) | 22.91 | 50.50 | 107.36 | 142.11 | 197.98 | 199.10 |
| judge `56a1e76b67d94cb3` | 26.17 | 69.40 | 96.22 | 128.12 | 184.24 | 218.07 |

The dev box is 5–12 % slower on bs 16–128 and faster on bs 1/8/256; the routing seed differs per shape (this report:
2/6/13/19/27/23 touched experts, the judge averages 2.56/8.54/12.05/16.17/22.58/24.79), and DRAM bytes follow the
touched-expert count exactly (`28.3 MB × experts`, measured over-read 1.01–1.08×). **Read the byte rate and the
shares in these tables as the transferable numbers, and `t`/`lost` as ±10 % shape-specific.**

**Two column definitions worth stating up front:**

- *waves* = `launch__waves_per_multiprocessor`. **Every MoE shape is exactly 1.00 wave** (grid 132, 1 CTA/SM,
  211–227 KB smem), so there is no wave quantization and no partial last wave: the `t·(1−SM busy)` column there is
  stall time inside the single wave, not idle SMs. The same is true for every attention shape (waves 0.08–1.00,
  all CTAs resident).
- *tensor %* = `sm__pipe_tensor_cycles_active`. It counts tensor-pipe *cycles*, not useful FLOPs: at MoE bs 32 it is
  11.9 % while the arithmetic is 5.2 µs of a 142 µs shape (3.7 %). The gap is the NVFP4→bf16 dequant and operand
  staging, which do not use the tensor pipe.

---

## 3. MoE `muse_moe_w4a16` — `cand_vj_hard3.py`

### 3.1 Per shape (ranked by `lost µs × weight`)

| # | shape | w | t µs | DRAM MB | TB/s | of 4.3 | flops-us | floor µs | **lost µs** | lost×w | % of its time | tensor % | SM busy % | waves | grid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | bs 256 (verify 32) | 60 | 199.10 | 690.8 | 3.47 | 81 % | 34.9 | 160.64 | **38.46** | 2308 | 19.3 % | 24.1 | 58 | 1.00 | 132 |
| 4 | bs 128 (verify 16) | 60 | 197.98 | 773.6 | 3.91 | 91 % | 16.3 | 179.91 | **18.07** | 1084 | 9.1 % | 14.7 | 63 | 1.00 | 132 |
| 2 | bs 32 (decode 32) | 60 | 142.11 | 545.6 | 3.84 | 89 % | 5.2 | 126.88 | **15.23** | 914 | 10.7 % | 11.9 | 60 | 1.00 | 132 |
| 1 | bs 16 (decode 16) | 60 | 107.36 | 398.5 | 3.71 | 86 % | 3.1 | 92.66 | **14.70** | 882 | 13.7 % | 16.7 | 51 | 1.00 | 132 |
| 3 | bs 8 (verify 1) | 60 | 50.50 | 172.3 | 3.41 | 79 % | 1.6 | 40.05 | **10.44** | 626 | 20.7 % | 15.3 | 46 | 1.00 | 132 |
| 0 | bs 1 (decode 1) | 60 | 22.91 | 59.0 | 2.58 | 60 % | 0.2 | 13.74 | **9.17** | 550 | 40.0 % | 11.2 | 34 | 1.00 | 132 |

`t = 8.6 µs + bytes / 4.08 TB/s` fits all five shapes bs 1–128 to within 1.1 µs (marginally, bs *i* → bs *i+1*
costs 3.98–4.23 TB/s, i.e. 93–98 % of the 4.3 ceiling); bs 256 sits 14 µs *above* that line (its bytes are
11 % lower than bs 128's but its time is identical — the compute path, not the stream, sets it).

### 3.2 Over-read, stalls, and where the idle is

| # | shape | modelled min MB | measured MB | over-read | t·(1−SM busy) | top stalls (warps per issued inst) |
|---:|---|---:|---:|---:|---:|---|
| 5 | bs 256 | 651.1 | 690.8 | 1.06× | 83.6 µs | not_selected 1.26, long_scoreboard 1.08, selected 1.00, gmma 0.86, math_pipe_throttle 0.82 |
| 4 | bs 128 | 764.4 | 773.6 | 1.01× | 72.6 µs | not_selected 1.27, long_scoreboard 1.07, selected 1.00, gmma 0.84, math_pipe_throttle 0.78 |
| 2 | bs 32 | 538.0 | 545.6 | 1.01× | 57.1 µs | not_selected 1.27, long_scoreboard 1.21, selected 1.00, gmma 0.82, math_pipe_throttle 0.77 |
| 1 | bs 16 | 368.0 | 398.5 | 1.08× | 52.7 µs | selected 1.00, wait 0.66, not_selected 0.54, barrier 0.53, math_pipe_throttle 0.47 |
| 3 | bs 8 | 169.9 | 172.3 | 1.01× | 27.3 µs | selected 1.00, barrier 0.70, wait 0.63, not_selected 0.52, math_pipe_throttle 0.47 |
| 0 | bs 1 | 56.6 | 59.0 | 1.04× | 15.0 µs | barrier 1.02, selected 1.00, long_scoreboard 0.90, wait 0.72, not_selected 0.46, **no_instruction 0.42** |

`selected 1.00` is the metric's own baseline (one warp is selected per issue). Reading the rest:
`not_selected` + `wait` + `math_pipe_throttle` = issue pressure from healthy warps; `long_scoreboard` = waiting on
weight/x loads; `barrier` = CTA/role sync; `no_instruction` = instruction-cache misses on the cold per-launch path.

### 3.3 Per kernel

| # | kernel | grid×block | regs | smem KB | µs (ncu) | rd MB | wr MB | DRAM % | tensor % | SM % | occ % | L2 hit % |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | `moe_fused<1>` | 132×576 | 96 | 227 | 206.07 | 687.9 | 2.88 | 70 | 24.1 | 58 | 27.6 | 19 |
| 4 | `moe_fused<1>` | 132×576 | 96 | 227 | 204.42 | 770.3 | 3.31 | 79 | 14.7 | 63 | 28.1 | 11 |
| 2 | `moe_fused<0>` | 132×576 | 96 | 227 | 151.70 | 542.5 | 3.10 | 75 | 11.9 | 60 | 27.8 | 9 |
| 1 | `moe_fused<0>` | 132×288 | 153 | 211 | 111.95 | 396.2 | 2.17 | 74 | 16.7 | 51 | 14.1 | 2 |
| 3 | `moe_fused<0>` | 132×288 | 149 | 211 | 51.45 | 170.1 | 2.20 | 70 | 15.3 | 46 | 13.9 | 3 |
| 0 | `moe_fused<0>` | 132×288 | 149 | 211 | 24.68 | 56.7 | 2.36 | 51 | 11.2 | 34 | 14.3 | 5 |

One kernel launch per call at every scored shape (the M-loop does not split: `calls` = 1 even at bs 256). L2 hit
2–19 %: the weight stream is genuinely cold, which is why bytes ≈ `28.3 MB × touched experts` everywhere.


### 3.4 The batch curve and what routing skew does (nearby shapes, same file)

Timing only (`--cases`, no ncu). `bytes` is `28.3 MB × touched experts`; `pairs` is token-expert pairs.

| case | experts | pairs | biggest bucket | bytes MB | t µs | TB/s |
|---|---:|---:|---:|---:|---:|---:|
| bs 1, `dist skewed` | 2 | 2 | 1 | 56.6 | 23.42 | 2.42 |
| bs 2 | 3 | 4 | 2 | 84.9 | 29.63 | 2.87 |
| bs 4 | 7 | 7 | 1 | 198.2 | 56.26 | 3.52 |
| bs 12 | 11 | 17 | 3 | 311.4 | 85.89 | 3.63 |
| bs 24 | 16 | 40 | 6 | 453.0 | 122.21 | 3.71 |
| bs 64 | 18 | 123 | 38 | 509.6 | 141.54 | 3.60 |
| bs 96 | 24 | 132 | 28 | 679.5 | 179.26 | 3.79 |
| bs 128, `dist skewed` | 6 | 247 | 78 | 169.9 | 96.10 | 1.77 |
| bs 192 | 25 | 238 | 39 | 707.8 | 194.69 | 3.64 |
| bs 256, `dist skewed` | 3 | 526 | 256 | 84.9 | 135.23 | 0.63 |
| bs 300 | 28 | 354 | 46 | 792.7 | 227.14 | 3.49 |
| **bs 512** | 26 | 1165 | 512 | 736.1 | 499.62 | 1.47 |

### 3.5 What the MoE numbers say

1. **A fixed ~8.6 µs per launch.** `t = 8.6 µs + bytes / 4.08 TB/s` fits bs 1–128 to 1.1 µs, with no trend in the
   residual; the marginal rate between adjacent scored shapes is 3.98–4.23 TB/s. That constant is 38 % of bs 1 and
   17 % of bs 8, and it is **more than half of the remaining loss at bs 16/32/128** (8.6 of 14.7/15.2/18.1 µs).
2. **The marginal stream rate is 4.08 TB/s (95 % of 4.3 TB/s) and it is flat.** Once the launch constant is taken
   out, every scored shape from bs 1 to bs 128 sits on the same line, and the step from one shape to the next costs
   3.98–4.23 TB/s. The lower *average* rates at small batch (2.6–3.7 TB/s) are the fixed cost, not a slower stream.
   At most 5 % is left in the stream itself for balanced routing.
3. **bs 256 is 33 µs above its own stream model** (199 vs 166). It is the one scored shape where the compute side is
   visible: tensor 24.1 % (highest), flops time 34.9 µs, `gmma` 0.86 and `math_pipe_throttle` 0.82 in the stall mix.
4. **Above 384 tokens the M-loop splits the launch.** `MMAX = 384`, so bs 512 runs two launches over the same 26
   experts and each launch re-streams the experts it touches: 500 µs for 736 MB of distinct weights, where
   streaming those bytes once is ~180 µs. bs 512 is on the final review's nearby list; bs 300 and bs 192 (one
   launch) are 227 / 195 µs, on the model.
5. **Skewed routing collapses the rate to 0.6–1.8 TB/s.** With 3 experts and one bucket of 256 tokens the kernel
   needs 135 µs to move 85 MB, i.e. 0.26 µs per token-expert pair (23 % MFU): the fat bucket is a serial chain
   through one expert's units, and every other SM waits for it. The judge's own scored routings are the *balanced*
   kind (22.6–24.8 distinct experts at bs 128/256), so this is not a scored-shape effect — but it is the mechanism
   that also costs 33 µs at bs 256, and it is what any "stream-K in M" change would address.

---

## 4. Attention `muse_attention_decode` — `cand_vj_hard3.py`

### 4.1 Per shape (ranked by `lost µs × weight`)

Timing is the same graph-replay path as §2 (21 reps, overhead 2.11 µs). Judge medians for the same
shapes differ by −7 % to +2 % (dev box faster on the small ones); the byte counts and rates below are
this box's. `DRAM MB` is decimal (MiB × 1.048576), so `TB/s` is directly comparable with the 4.3 TB/s roof.

| # | shape | w | t µs | DRAM MB | TB/s | of 4.3 | flops-us | floor µs | **lost µs** | lost×w | % of its time | tensor % | SM busy % | grid×block | waves |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 10 | b32 sl q8 | 46 | 14.98 | 19.39 | 1.29 | 30% | 2.2 | 4.51 | **10.47** | 481 | 70% | 9.3 | 24 | 128×256 | 0.48 |
| 8 | b16 sl q8 | 46 | 11.65 | 9.68 | 0.83 | 19% | 1.1 | 2.25 | **9.40** | 432 | 81% | 7.0 | 19 | 128×256 | 0.48 |
| 11 | b32 full q8 | 16 | 181.02 | 670.15 | 3.70 | 86% | 84.4 | 155.85 | **25.18** | 403 | 14% | 27.2 | 53 | 264×384 | 1.00 |
| 9 | b16 full q8 | 16 | 98.88 | 338.98 | 3.43 | 80% | 42.6 | 78.83 | **20.05** | 321 | 20% | 24.8 | 50 | 264×384 | 1.00 |
| 6 | b1 sl q8 | 46 | 7.30 | 0.64 | 0.09 | 2% | 0.1 | 0.66 | **6.64** | 305 | 91% | 2.5 | 4 | 33×256 | 0.12 |
| 2 | b16 sl q1 | 46 | 8.42 | 8.70 | 1.03 | 24% | 0.1 | 2.02 | **6.39** | 294 | 76% | 6.5 | 16 | 256×128 | 0.65 |
| 4 | b32 sl q1 | 46 | 10.08 | 17.38 | 1.72 | 40% | 0.3 | 4.04 | **6.04** | 278 | 60% | 9.9 | 19 | 256×128 | 0.65 |
| 0 | b1 sl q1 | 46 | 4.90 | 0.58 | 0.12 | 3% | 0.0 | 0.66 | **4.24** | 195 | 87% | 3.0 | 2 | 32×128 | 0.08 |
| 5 | b32 full q1 | 16 | 164.77 | 664.31 | 4.03 | 94% | 10.5 | 154.49 | **10.28** | 164 | 6% | 21.0 | 42 | 264×256 | 1.00 |
| 7 | b1 full q8 | 16 | 14.59 | 21.15 | 1.45 | 34% | 2.7 | 4.92 | **9.67** | 155 | 66% | 11.0 | 34 | 252×256 | 0.95 |
| 3 | b16 full q1 | 16 | 85.98 | 332.79 | 3.87 | 90% | 5.3 | 77.39 | **8.59** | 137 | 10% | 20.1 | 40 | 264×256 | 1.00 |
| 1 | b1 full q1 | 16 | 11.14 | 20.88 | 1.88 | 44% | 0.3 | 4.86 | **6.28** | 100 | 56% | 10.7 | 20 | 252×128 | 0.64 |

| # | shape | L2 hit % | DRAM % of 4.8 | top stalls (warps per issued inst) |
|---:|---|---:|---:|---|
| 10 | b32 sl q8 | 31 | 26 | wait 1.47, barrier 1.30, selected 1.00, short_scoreboard 0.67, long_scoreboard 0.64 |
| 8 | b16 sl q8 | 39 | 16 | barrier 1.65, wait 1.41, selected 1.00, long_scoreboard 0.79, short_scoreboard 0.79 |
| 11 | b32 full q8 | 7 | 75 | long_scoreboard 2.84, wait 1.95, barrier 1.71, selected 1.00, not_selected 0.93 |
| 9 | b16 full q8 | 9 | 67 | long_scoreboard 2.82, barrier 1.96, wait 1.94, selected 1.00, not_selected 0.93 |
| 6 | b1 sl q8 | 75 | 2 | barrier 2.57, short_scoreboard 1.35, wait 1.16, selected 1.00, no_instruction 0.75 |
| 2 | b16 sl q1 | 30 | 20 | barrier 1.94, wait 1.59, long_scoreboard 1.05, selected 1.00, imc_miss 0.82 |
| 4 | b32 sl q1 | 19 | 32 | wait 1.62, barrier 1.43, selected 1.00, short_scoreboard 0.85, long_scoreboard 0.80 |
| 0 | b1 sl q1 | 58 | 2 | barrier 1.98, wait 1.31, long_scoreboard 1.22, no_instruction 1.17, selected 1.00 |
| 5 | b32 full q1 | 6 | 82 | long_scoreboard 4.97, wait 1.33, selected 1.00, short_scoreboard 0.44, not_selected 0.43 |
| 7 | b1 full q8 | 34 | 29 | barrier 2.67, wait 1.50, selected 1.00, short_scoreboard 0.87, not_selected 0.86 |
| 3 | b16 full q1 | 7 | 79 | long_scoreboard 4.98, wait 1.33, selected 1.00, barrier 0.43, short_scoreboard 0.43 |
| 1 | b1 full q1 | 15 | 36 | wait 1.64, barrier 1.53, selected 1.00, short_scoreboard 0.68, long_scoreboard 0.65 |

| load | Σ w·t µs | Σ w·lost µs | lost share of the load | score gain if that load's gap closed |
|---|---:|---:|---:|---:|
| decode 1 | 403 | 295 | 73.2% | 24.5% |
| decode 16 | 1763 | 431 | 24.5% | 4.8% |
| decode 32 | 3100 | 442 | 14.3% | 2.6% |
| verify 1 | 569 | 460 | 80.8% | 31.7% |
| verify 16 | 2118 | 753 | 35.6% | 7.6% |
| verify 32 | 3585 | 884 | 24.7% | 4.8% |


### 4.2 What the attention numbers say

1. **Full layers, `q_len` 1, are at the roof**: 3.87–4.03 TB/s (90–94 % of 4.3) with `dram__throughput` 79–82 % of
   the 4.8 TB/s datasheet number. Losses 8.6 / 10.3 µs are almost all the residual stream gap.
2. **Full layers, `q_len` 8, are not**: 3.43–3.70 TB/s (80–86 %), and they are the **two biggest absolute losses in
   attention** (20.1 µs at batch 16, 25.2 µs at batch 32). Against the q1 shapes they lose 8–14 points of DRAM
   utilisation while their flops time (42.6–84.4 µs) is still below their byte time (79–156 µs): the extra work is
   not being hidden, it is displacing the stream. `long_scoreboard` 2.82–2.84 and `wait` 1.94–1.95 (the highest
   `sm__throughput` in either problem, 50–53 %) say the consumers stall on operands.
3. **Sliding shapes run at 2–40 % of the roof and are latency-bound, not bandwidth-bound**: 0.58–19.4 MB in
   4.90–14.98 µs, SM busy 1.7–24.5 %, tensor 2.5–9.9 %, all CTAs resident (waves 0.08–0.65, no wave quantization).
   Over the three batch sizes they fit `t = 4.7 µs + MB / 3.2 TB/s` at `q_len` 1 and `t = 7.0 µs + MB / 2.4 TB/s`
   at `q_len` 8 (residuals ≤1.1 µs): a **~5–7 µs fixed cost plus a stream at half to three-quarters of the roof**.
   `barrier` (1.65–2.67) is the top stall on four of the six, `wait` on the others.
4. **The two batch-1 loads are 73 % and 81 % lost time.** One request of 2 048 or 80 000 keys cannot fill 132 SMs:
   the sliding shape launches **32 CTAs** (0.08 waves — 100 SMs idle for 4.9 µs), the full shape 252 CTAs of
   317 keys each (5 tiles), and its merge over 252 partials is a serial tail.
5. **Read `SM busy` the way §2 defines it** (a pipeline-utilisation counter, not "fraction of SMs working"): b1
   sliding at 1.7 % means ~4.8 of its 4.9 µs is stall, and b32 full q8 at 52.7 % means ~86 of 181 µs. All CTAs are
   resident in every case (waves 0.08–1.00), so these are stalls inside the wave, not idle SMs.

---

## 5. Diagnoses and candidate fixes

Confidence marks: **[confident]** = the counters already prove the mechanism and the fix is a known-good pattern;
**[likely]** = the mechanism is supported by the counters, the fix needs a prototype to price;
**[open]** = I can see the loss but not the mechanism from these numbers.

The index below is ranked by `lost×w`; the sections themselves stay in G-number order so §6 can refer to them.
`speedup if closed` is the attention/MoE score change from closing **that gap alone** to the 4.3 TB/s floor
(per load `T = Σ w·t`, geometric mean over the six loads, per `TASK.md`). The gaps overlap — the MoE launch
constant appears in both G3 and G6 — so these do not add up; §6 ranks what I would actually do.

| gap | where | lost×w | speedup if closed |
|---|---|---:|---:|
| G6 | MoE bs 16 / 32 / 128 | 2880 | +6.1 % |
| G2 | MoE bs 256 | 2308 | +3.6 % |
| G4 | attention sliding, six shapes | 1985 | +41 % (floors are fiction at b1) |
| G3 | MoE bs 1 / 8 | 1176 | +13.2 % |
| G5 | attention batch 1, four shapes | 755 | ceiling +64 %, realistic ~+10 % |
| G1 | attention full `q_len` 8, two shapes | 724 | +6.1 % |

### G1 — attention `q_len` 8 full layers: 20.1 + 25.2 µs, 724 lost×w, +6.1 % if both reach the roof

*Evidence.* b32 q8: 670 MB in 181.0 µs = 3.70 TB/s (86 %), against 4.03 TB/s (94 %) for the same bytes at q1.
SM busy 52.7 % and tensor 27.2 % (both the highest of any shape in either problem), `long_scoreboard` 2.84,
`wait` 1.95, `barrier` 1.71. Flops time 84.4 µs < byte time 155.8 µs, so the arithmetic alone cannot explain it.
The 8 query rows also change the kernel shape itself (block 384 vs 256 at b32), so this is not a small perturbation.

*Mechanism.* Per KV tile the consumer runs QK-wgmma → row max/scale → exp → row sum → PV-wgmma in one warpgroup,
so tile *i+1*'s MMA cannot start until tile *i*'s softmax has retired its accumulators. At q1 that softmax is ~1/8
of the work and hides behind the next TMA; at q8 it is 8 rows of `exp`/rescale per 64-key tile and it sits directly
in the dependency chain. The measured DRAM drop (94 % → 86 %) with SM busy at 53 % is exactly "compute inside the
load loop".

*Fixes.*
1. **[confident] Ping-pong the two consumer warpgroups over two accumulator sets**: WG0 does softmax(tile *i*)
   while WG1 issues wgmma(tile *i+1*), swap each tile (FA3's softmax/GEMM overlap). This removes softmax from the
   dependency chain; the expected recovery is most of the 8-point DRAM drop, i.e. 8–16 µs on b32 q8 and ~6–12 µs
   on b16 q8.
2. **[likely] Double `TILE` for q8** (64 → 128 keys): halves the number of softmax/rescale round trips per byte at
   the cost of one more stage of smem. Cheap to try on top of (1) or alone.
3. **[open] Fewer rescales**: the running-max rescale of the accumulator is the expensive part; whether the kernel
   can keep 8 rows' scales in registers across two tiles depends on the register budget (128 regs, 35 % occupancy).

### G2 — MoE bs 256: 38.5 µs, 2308 lost×w, +3.6 % if it reaches its floor

*Evidence.* 691 MB in 199.1 µs = 3.47 TB/s while bs 128 moves 774 MB at 3.91 TB/s; tensor 24.1 %; flops time
34.9 µs; stall mix `gmma` 0.86 + `math_pipe_throttle` 0.82 + `long_scoreboard` 1.08; occupancy 27.6 % with 1 CTA/SM
(227 KB smem); 23 experts for 343 pairs, biggest bucket 107 — i.e. most phase-A units (256 rows) are less than half
full.

*Mechanism.* Two things at once: (a) the dequant + wgmma stream per unit is now comparable to the DRAM stream, and
with one CTA per SM there is no second instruction stream to cover ALU latency; (b) unit granularity is 256 rows,
so a 15-token bucket (the common case at bs 256) runs a 256-row unit with 6 % occupancy of its M tile.

*Fixes.*
1. **[confident] Size the unit by the bucket, not by the constant**: build phase-A units of 32/64 rows when the
   bucket is small (the TINY/MID builds already exist for small *M*, the missing piece is choosing them per bucket
   rather than per launch). It cuts the padding and the per-unit epilogue.
2. **[likely] 2 CTAs/SM at bs ≥ 128** (halve smem to ~113 KB): two independent instruction streams cover the dequant
   ALU and the load latency; occupancy 28 % → 56 %. The risk is that the per-CTA stream depth halves.
3. **[likely] Split fat buckets in M across CTAs** (stream-K in M, not only in K): one 107-token bucket becomes
   4 × 27-row units on 4 CTAs, which also fixes the skewed-routing collapse (0.6 TB/s) measured in §3.4.
4. **[open] Cheaper dequant**: at 23 experts × 50.3 M elements the NVFP4→bf16 decode is ~1.2 G element-ops; if it
   is 1.5 ALU ops/element that is ~50 µs of pure ALU at 33 T op/s — the same order as the 33 µs gap. Only a
   compute-only probe (loads removed) can price it.

### G3 — MoE bs 1 and bs 8: 9.2 + 10.4 µs, 1176 lost×w, +13.2 % if both reach their floors

*Evidence.* 2.58 TB/s (60 %) and 3.41 TB/s (79 %); SM busy 34 %/46 %; occupancy 14 % (288-thread TINY build);
stalls `barrier` 1.02 / `barrier` 0.70, `long_scoreboard` 0.90, `no_instruction` 0.42 (icache misses on the cold
per-launch path); one wave of 132 CTAs; only 2 and 6 touched experts, i.e. at most 32 and 96 K-chunk units for 132 CTAs — at bs 1 more
than three quarters of the machine has no unit to run at all.

*Mechanism.* The launch is a fixed pipeline: read routing → publish the touched-expert mask → grid barrier → first
TMA → 16 stages per unit → joins → epilogue. With ~1 unit per CTA there is nothing to overlap the ramp with, so the
first DRAM latency, the barrier and the cold icache all land on the critical path. The 8.6 µs constant is that ramp.

*Fixes.*
1. **[confident] Speculative weight prefetch before routing completes**: issue the first stage of *every* local
   expert (32 × 36 KB = 1.1 MB, 2 % of bs 1's bytes, 0.7 % of bs 8's) as soon as `topk_ids` is in flight, and drop
   the ones routing does not confirm. bs 1 has ~1 story of latency to hide; this buys it back.
2. **[likely] Remove the grid-wide barrier when the grid is one wave and no unit crosses CTAs** (bs 1/8 with
   `nloc ≤ 8`): its only job is to publish phase-A x fragments, which the "no fat jobs" path already avoids.
3. **[likely] Cut the cold instruction path**: 149 regs, `no_instruction` 0.42 at bs 1 (the repo's own lab measured
   ~2 µs at 32 KB of SASS vs 31 µs at 128 KB). A TINY-only instantiation with the dynamic-width paths removed.

### G4 — attention sliding shapes: 4.2–10.5 µs each, 1985 lost×w, +41 % ceiling / ~+20 % at ~3.5 µs

*Evidence.* 0.58–19.4 MB in 4.90–14.98 µs (2–40 % of the roof); SM busy 1.7–24.5 %; tensor 2.5–9.9 %; all CTAs
resident (waves 0.08–0.65); `barrier` 1.65–2.67 top stall on four of six. Grids: 32 CTAs (b1 q1), 33 (b1 q8), 256
(b16/b32 q1), 128 (b16/b32 q8, i.e. 4 SMs idle).

*Mechanism.* The kernel is a latency chain per CTA, not a stream (`t = 4.7 + MB/3.2` at q1, `t = 7.0 + MB/2.4`
at q8). `TILE = 64` keys and `STAGES = 4` mean a CTA that owns *n* tiles has min(n,3) in flight. At b1 that is one
tile (16 KB): page fetch → TMA → wgmma → softmax → PV → merge, all serial, on 32 of 132 SMs. At b16/b32 q1 the grid is 2 CTAs/SM and SM busy is still only 16–19 %, so the
per-tile barrier/sync is the steady state, not the ramp.

*Fixes.*
1. **[confident] One CTA per SM with 6–8 tiles and a deeper ring** (`STAGES` 4 → 6) for the b16/b32 sliding shapes:
   grid 128–132, tiles/CTA = ceil(ntiles·reqs/132). Their own `_TUNED` sweep already found 4 splits (128 CTAs) best
   for b32 q8 and 3–5 splits 3–13 % worse, which is the same effect seen from the other side.
2. **[likely] Start the first historical KV tile before the Q prologue** (q-norm, rope, the new-row store): the
   historical tiles do not depend on it, and the kernel already patches the block's own keys in afterwards. Worth
   ~1–1.5 µs on every sliding shape if `issue_kv(0)` currently sits after the prologue.
3. **[open] Load-balance the window**: with `dist soft` the per-request lengths are not all 2048, but the plan gives
   every request the same split count, so short requests' CTAs finish early and their SMs idle. I did not measure the
   length spread; if it is wide this is free time.

### G5 — attention batch 1 (both layers): 26.8 µs of loss over four shapes, 755 lost×w, ceiling +64 %

*Evidence.* b1 sliding: **32 CTAs, 0.08 waves**, 100 SMs idle, 4.90 µs for 0.58 MB. b1 full: 252 CTAs of 317 keys
each, 1.88 TB/s (44 %), `wait` 1.64 / `barrier` 1.53. The two batch-1 *loads* are 73 % and 81 % lost time, the
highest shares in either problem.

*Mechanism.* A single request cannot fill the machine; the sliding layer has only 32 tiles of 64 keys to hand out,
and the full layer spreads 80 000 keys over 252 CTAs but then pays a 252-way merge. Params are set per (batch, q_len,
layer) so the kernel already knows this; what is left is the serial merge/finalize tail and the single DRAM latency.

*Fixes.*
1. **[likely] Trade split count against tiles per CTA by measured model**: for b1 full, 132 CTAs × 10 tiles with a
   6-deep ring instead of 252 × 5 with a 4-deep ring halves the merge width and doubles the per-CTA pipeline depth.
   Their 264-vs-252 experiment says *more* splits do not pay, which is consistent with the merge being the cost.
2. **[likely] Cluster (cs = 2–4) DSMEM reduction for the b1 merge**, so the 252-way FP32 add happens in shared
   memory of a cluster instead of through L2 atomics. They measured clusters slower at b1 — but at `cs = 16` on the
   sliding path, not at `cs = 2–4` on the full-layer merge.
3. **[open] Accept it**: a 4.9 µs kernel cannot get much below ~3 µs (launch + one DRAM round trip), so the honest
   ceiling on the b1 sliding shape is ~3–3.5 µs, not 0.66.

### G6 — MoE bs 16/32/128: 14.7/15.2/18.1 µs, 2880 lost×w, +6.1 % if all three reach their floors

*Evidence.* 3.71/3.84/3.91 TB/s = 86/89/91 % of the roof; the 8.6 µs launch constant is 59/57/48 % of each shape's
loss (14.7/15.2/18.1 µs), the rest is the 4.08-vs-4.3 stream gap.

*Diagnosis.* These are the *same* launch-ramp problem as G3, amortised over more bytes: the marginal stream is
already at 95 % of the roof, so the only large object left is the constant. **[confident]** there is nothing to win
in the stream. The fixes are G3's — speculative first-stage prefetch, drop the grid barrier when the grid is one wave, and
a TINY-only SASS image — and if they halve the constant they are worth **+6.7 % across the six MoE loads**
(+11.6 % if the constant could be removed entirely), the largest win on the MoE side. The compute-side fixes
in G2 add a further 1–3 µs at bs 32/128.

---

## 6. What I would do, ranked by expected score

Ranked by expected score (per load `T = Σ w·t`, geometric mean over the six loads, per `TASK.md`):

| # | change | problem | expected score gain (overall) | effort | confidence |
|---|---|---|---:|---|---|
| 1 | attention sliding: cut the 4.7 µs (q1) / 7.0 µs (q8) latency chain — deeper tile ring, one CTA/SM, first historical tile before the Q prologue | attention | **+20 %** if all six reach ~3.5 µs, +17 % at 4 µs (ceiling +41 %) | medium | likely — the fit proves the fixed cost, the fixes need a prototype |
| 2 | MoE: halve the per-launch constant — speculative first-stage prefetch, drop the one-wave grid barrier, TINY-only SASS | MoE | **+6.7 %** (+11.6 % if removed) | medium | confident on mechanism, size needs a prototype |
| 3 | attention `q_len` 8 full layers: ping-pong warpgroups (softmax off the MMA chain) | attention | **+6.1 %** if they reach the roof, ~+4 % realistic | large (consumer-loop rewrite) | confident on mechanism |
| 4 | MoE bs ≥ 128: per-bucket unit size, 2 CTAs/SM, stream-K in M | MoE | **+3.6 %** (bs 256), + more from the same changes at 128 | medium | likely |

The order is driven by the weights: the sliding shapes are 74 % of each attention load's time weight, so the same
latency chain costs nearly three times what the q8 full-layer gap costs even though its per-byte loss is smaller.
After those four, come the batch-1 merge tail (§G5, ceiling +64 % but mostly unreachable) and the bs 512
double-stream (a nearby cliff, not a scored shape).

Whole-gap ceilings, for calibration: closing **every** gap in this report would be **+24.5 %** on MoE and **+99 %** on
attention (the attention number is large because the two batch-1 loads are almost entirely overhead).

---

## 7. Open questions and things these numbers do not settle

- **The dev box is 0.5–7 % faster than the judge on the attention shapes (within 1 % on two of them)** (b1 sliding 4.90 vs 5.26 µs, b32 full q1
  164.8 vs 166.2, b32 full q8 181.0 vs 183.3). The loss ordering and the byte rates are unaffected, but treat the
  absolute `lost` values as ±5 %.
- **The dequant ALU share in the MoE is inferred, not measured.** A compute-only variant (loads disabled) at
  bs 256 would price it; the repo has that probe pattern from earlier rounds (`h200/notes/moe_w4a16_round5.md`).
- **Why the average rates stop at 3.9–4.0 TB/s (marginal 4.08) and not 4.3** is not settled by these counters.
  `long_scoreboard` and `dram__throughput` at 74–82 % of 4.8 say the memory pipe is not full; the per-SM
  outstanding-miss limit at ~1.5 µs loaded latency is the standing hypothesis from earlier rounds, and nothing here
  contradicts it.
- **Tail inside the wave.** All these kernels run exactly one wave, so `t·(1−SM busy)` is stall time, not idle SMs;
  I could not separate "some CTAs finish early" from "every CTA stalls equally" — that needs per-SM cycle counts
  (`sm__cycles_active.max/min` would do it, not collected here).
- **Instruction-cache cost on the MoE cold path** (`no_instruction` 0.42 at bs 1) is real but unpriced: the SASS
  sizes did not extract from the warm cache for these mangled names.
- **The sliding-shape length spread** (`dist soft`) and therefore the load-imbalance tail is unmeasured.

---

## 8. How this was produced (re-runnable)

```bash
bash h200/devbox_ensure.sh                                  # container + worker + clock lock
bash h200/remote_dev.sh sync --host okc-h200p h200/dev_roof

# graph-replay timing, judge-like (cold L2, spin gate, minus measured replay overhead)
bash h200/remote_dev.sh queue --host okc-h200p --timeout 20m --label roof-t-moe -- bash h200/dev_roof/batch_time.sh moe
bash h200/remote_dev.sh queue --host okc-h200p --timeout 20m --label roof-t-attn -- bash h200/dev_roof/batch_time.sh attn
# nearby cases (batch curve, skew)
bash h200/remote_dev.sh queue --host okc-h200p --timeout 20m --label roof-cases -- bash h200/dev_roof/batch_cases.sh
# ncu fast set per shape: bytes, tensor/SM/occupancy/waves, stalls, graph totals
bash h200/remote_dev.sh queue --host okc-h200p --timeout 20m --label roof-n-moe  -- bash h200/dev_roof/batch_ncu.sh moe
bash h200/remote_dev.sh queue --host okc-h200p --timeout 20m --label roof-n-attn -- bash h200/dev_roof/batch_ncu.sh attn

# tables
python3 h200/dev_roof/roof_table.py --which moe --time h200/results/dev_roof/time/moe_a.json  --ncu h200/results/dev_roof/ncu
python3 h200/dev_roof/roof_table.py --which attn --time h200/results/dev_roof/time/attn_a.json --ncu h200/results/dev_roof/ncu
```

Raw data: `h200/results/dev_roof/time/{moe_a,moe_b,moe_cases,attn_a}.json` (per-shape medians, kernel split, input
arithmetic) and `h200/results/dev_roof/ncu/{moe,attn}_i<N>.{fast,graph,summary}.csv`. Scripts:
`h200/dev_roof/{roof_time.py,roof_table.py,batch_time.sh,batch_ncu.sh,batch_cases.sh}`. No candidate file was
modified; no `okc` command was run.
