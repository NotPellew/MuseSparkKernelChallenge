# Judge Noise Ledger — 2026-10-27

How much do the judge's score and per-shape µs vary across judge nodes when the **same code** (or, per shape, the **same code path**) runs several times on the judge nodes?

### Summary of findings
Across 300 judge runs analyzed on H200 nodes (2026-10-23 → 2026-10-27):
- Identical code check runs differ by **0.4%–1.3% (median)** and **1.3%–4.4% (worst observed)** in the overall speedup score.
- Most of the timing variance is **node-speed common-mode noise** that affects both SGLang and your kernel equally ($r \approx 0.70\text{--}0.97$), meaning it **largely cancels in the speedup ratio**.
- However, there are two critical problem-specific exceptions:
  1. **Attention Decode full-layer shapes (`fd16`, `fd32`, `fv16`, `fv32`)**: SGLang is essentially invariant (CV ~0.3%), while our kernel moves by 4%–5% due to graph/allocation placement lotteries. This variance does **not** cancel in the ratio.
  2. **Prefill Layer & MoE tails**: Fresh input seeds redraw token-to-expert assignments every run, producing true workload differences that cause per-shape speedup swings up to 7.9% and overall score swings up to 4.4%.

---

## Method and Data Corpus

- **Corpus**: Every OKC judge run with a saved profile (`problems/*/*/**/profiles/*.txt`, `dev/*/profiles/`, `dev/r1*/profiles/`, `profiles/`), parsed per shape: `sglang` µs, `yours` µs, per-shape speedup, run overall speedup, printed CI, and `score_us`. Exactly **300 runs** parsed (all passed).
- **Grouping methodology**:
  1. **Identical-file groups**: Byte-identical submissions md5-verified from the recorded submission path on disk and cross-referenced with `okc exact-file check` / `content_hash` records (37 usable pairs; root `submission.py` 6-job set excluded because local file was modified between runs).
  2. **Route groups**: Sets of distinct candidate runs whose scored code path for specific shapes is identical according to route tables and verified SASS disassembly in `NOTES.md` (e.g. BF16 `r3f1-table` across 8 runs; attention `fd-fv` across 6 runs; decode `r4b/r4c` across 3 runs; MoE `r14/r15` and `fb/fc/19fc` across 4 and 6 runs).
- **Statistics**:
  - Max/min, spread ($(max - min) / min$), and coefficient of variation ($\text{CV} = \sigma / \mu \times 100\%$) for `yours_us`, `sglang_us`, and per-shape speedup.
  - Overall speedup pairwise relative difference: $|s_1 - s_2| / \min(s_1, s_2) \times 100\%$.
  - Pearson correlation $r(\text{yours}, \text{sglang})$ to separate common-mode node variations from ours-side placement noise.
- **Printed CI Reality**: The judge's printed `speedup_ci` has a median half-width of exactly **±1.50%** across all five problems. It reflects intra-run replay variance of a fixed graph, **not** cross-run or cross-node variance. It understates true cross-run noise in Prefill, MoE, and Attention, and overstates it in BF16.

---

## Headline Comparison — Per-Problem Thresholds

- **$X$ (Decision Threshold)**: Two single checks of different code must differ by more than **$X\%$** before we can believe the difference is real and not judge noise. Set at the ~p90 of intra-group pairwise differences (rounded).
- **$N$ (Recommended Samples)**: Number of independent judge checks required before making a final swap or submit decision when the observed difference is near or below the threshold.

| Problem | Same-Code Samples | pΔ50 (Median) | pΔ90 | Max Observed Δ | **Believe Δ > X** | Recommended N |
|---|---|---|---|---|---|---|
| **`muse_attention_decode`** | 22 (8 file pairs + 6-run route group) | 1.1% | 2.6% | 2.91% | **2.0%** (3.0% cross-day) | 2 (paired A/B lab for Δ < 2%) |
| **`muse_bf16_proj`** | 20 (6 file pairs + 8-run route group) | 0.4% | 1.0% | 1.30% | **1.0%** | 2 (3 for close calls < 0.8%) |
| **`muse_decode_layer`** | 19 (8 file pairs + 3-run route group) | 0.8% | 1.0% | 2.43% | **1.0%** (2.5% tail) | 2 (3 for Δ < 1.5%) |
| **`muse_moe_w4a16`** | 28 (9 file pairs + 2 route groups) | 0.9% | 1.8% | 3.04% | **2.0%** (3.0% tail) | 2 (3 for Δ < 2.0%) |
| **`muse_prefill_layer`** | 14 (7 file pairs) | 1.3% | 4.2% | 4.37% | **3.0%** (4.5% tail) | **3 minimum** below 4% |

---

## Rule Book for Submit and Swap Decisions

### 1. Threshold First: Never swap on sub-threshold margins
Compare the new candidate's score against the current board row. If $\Delta(\text{new}, \text{board}) \le X$, do **not** swap immediately. A single check showing $+0.4\%$ on attention or $+0.8\%$ on prefill is statistically indistinguishable from zero change.
- When $\Delta \le X$, take at least one duplicate check (`okc check <same_file>`) or run an in-process paired A/B lab before deciding to submit or withdraw.
- Historical cautionary examples in this repo: Decode `r4b` → `r4c` (swapped at $-0.5\%$, inside noise), Attention `r8a` ($+0.4\%$, inside noise), and BF16 `r3f1` ($+1\text{--}2\%$, inside noise) were later proven to be node draws.

### 2. Same-Class Comparisons Only: Beware cross-day and cross-queue drift
Back-to-back checks submitted to the same queue often share the same node or node generation, where SGLang and yours track tightly ($r \approx 0.8\text{--}1.0$). Runs separated by hours or days move 2× to 3× more due to node migration across different cluster host types:
- Attention `r11b`-era (2.12) vs `r12b`-era (2.18) on identical kernel code.
- MoE `r14` (1.69) vs `r15` (1.75) on identical upper-batch kernels.
- When evaluating candidates with margin $< 2X$, prefer a **paired A/B lab on one node** (e.g. R12-9 method: both candidates imported into a single `prepare()` harness, alternating CUDA graph replays with cache flushing) over two disjoint judge checks.

### 3. Shape-Level Claims Need the Shape-Level Band
A single shape's runtime moves $\pm 2\%\text{--}15\%$ even on identical code. Never declare a dispatch win or specialized kernel improvement based on a single shape's movement without verifying:
1. **The SGLang column**: If SGLang's runtime for that shape also moved in the same direction, the gain is common-mode node/draw noise.
2. **Ours-only movement**: If SGLang was flat while yours moved (e.g. Attention full-layer shapes or BF16 router), the delta is real-but-fragile (graph placement / memory alignment lottery) and may invert on the next node.
3. Shape-level claims require $\ge 2$ samples or a paired replay lab.

---

## Detailed Problem Analysis

### 1. `muse_attention_decode`

#### Identical-File Pairs ($n=2$, md5-verified)
| Candidate File | Job 1 | Job 2 | Speedups | Relative Δ% |
|---|---|---|---|---|
| `cand_r2a_frozen` | `8eb3f803` | `ae554c34` | 1.5622 / 1.5648 | 0.16% |
| `cand_r3_frozen_sync` | `3c5aa617` | `50efcfa6` | 1.7374 / 1.7468 | 0.55% |
| `cand_r4_frozen_d` | `1c880d5c` | `b33a05d0` | 1.8639 / 1.8518 | 0.65% |
| `cand_r10_frozen_e` | `5ac71a49` | `89cbcc51` | 2.1023 / 2.0893 | 0.63% |
| `cand_r10_frozen_fp` | `14b598ee` | `d5d57904` | 2.0681 / 2.0485 | 0.95% |
| `cand_r10_lab4` | `287858ae` | `67d1cefb` | 2.0384 / 2.0270 | 0.56% |
| `cand_r11_frozen_b` | `6a40ca41` | `fd926a5f` | 2.1278 / 2.1218 | 0.28% |
| `cand_r12_frozen_b` | `c33f3be0` | `e36e6783` | 2.1836 / 2.1505 | 1.54% |

#### Route Group `fd-fv (r11b/r12b/c12)` ($n=6$, identical code path on 4 shapes)
Runs: `6a40ca41`, `fd926a5f`, `c33f3be0`, `e36e6783`, `bd62bb2d`, `aab4f701`.  
Overall speedup range: 2.1218 – 2.1836 (spread: 2.91%). `score_us`: 1724.8 – 1775.0 µs (spread: 2.91%).

| Shape | $n$ | Yours µs (min–max) | Yours CV% | SGLang µs (min–max) | SGLang CV% | Speedup (min–max) | Speedup CV% |
|---|---|---|---|---|---|---|---|
| **`fd16`** (b16 full dec) | 6 | 90.98 – 95.29 | 1.7% | 200.05 – 202.22 | 0.4% | 2.105 – 2.223 | 2.1% |
| **`fv16`** (b16 full ver) | 6 | 105.09 – 108.85 | 1.3% | 204.56 – 206.48 | 0.3% | 1.883 – 1.965 | 1.5% |
| **`fd32`** (b32 full dec) | 6 | 178.52 – 187.24 | 1.6% | 382.88 – 386.59 | 0.3% | 2.052 – 2.166 | 1.9% |
| **`fv32`** (b32 full ver) | 6 | 192.67 – 197.93 | 0.9% | 388.32 – 392.30 | 0.3% | 1.966 – 2.036 | 1.2% |

- **Attribution**: Median Yours CV is **1.45%**, whereas SGLang CV is only **0.35%**. Pearson correlation $r(\text{yours}, \text{sglang}) = -0.74$.
- **Mechanism**: SGLang's FlashAttention-3 implementation is completely deterministic and stable across nodes. The variation in our C1/WV9 bandwidth kernels is **ours-side noise** (driver graph replay placement, L2 cache bank contention, and buffer alignment). Because SGLang does not move, the noise does **not** cancel in the ratio; the speedup moves 1:1 with our execution time.
- **Case Study (`fd16`)**: Across recent checks (`c33f`, `e36e`, `bd62`, `aab4`, and local runs), `fd16` ranged from **90.98 to 100.0 µs** despite byte-identical compiled SASS. The current board row `c33f` (2.184) was an exceptionally fast node draw (90.98 µs vs typical ~95 µs).

---

### 2. `muse_bf16_proj`

#### Identical-File Pairs ($n=2$, md5-verified)
| Candidate File | Job 1 | Job 2 | Speedups | Relative Δ% |
|---|---|---|---|---|
| `cand_r2g` | `4b919c39` | `90e57196` | 1.2697 / 1.2699 | 0.01% |
| `cand_r3f1_frozen` | `b5810d1e` | `b8f8c3c2` | 1.2771 / 1.2894 | 0.96% |
| `cand_r10_d` | `cd6e4644` | `d3d1b9aa` | 1.3588 / 1.3513 | 0.56% |
| `cand_r11_b` | `22ea3f25` | `4690c5a3` | 1.3665 / 1.3608 | 0.42% |
| `cand_r12_a` | `9a6aabaa` | `a2299f3c` | 1.3763 / 1.3942 | 1.30% |
| `cand_cz7_f3` | `346fc3eb` | `9f74265e` | 1.3355 / 1.3419 | 0.48% |

#### Route Group `r3f1-table` ($n=8$, identical code path across all 30 shapes)
Runs: `aa95f4ea`, `d3b6bc26`, `b5810d1e`, `b8f8c3c2`, `882df745`, `29b06066`, `daadb73d`, `d57f8bfd`.  
Overall speedup range: 1.2771 – 1.2905 (spread: 1.04%). `score_us`: 3743.5 – 3782.5 µs (spread: 1.04%).

| Shape | $n$ | Yours µs (min–max) | Yours CV% | SGLang µs (min–max) | SGLang CV% | Speedup (min–max) | Speedup CV% |
|---|---|---|---|---|---|---|---|
| `poo d1` | 8 | 17.59 – 18.10 | 1.0% | 21.09 – 21.66 | 0.8% | 1.176 – 1.226 | 1.3% |
| `poo d16` | 8 | 18.08 – 18.58 | 0.9% | 21.09 – 21.74 | 1.1% | 1.140 – 1.184 | 1.1% |
| `poo d32` | 8 | 19.02 – 19.22 | 0.4% | 21.71 – 22.18 | 0.7% | 1.130 – 1.166 | 1.0% |
| `poo v8` | 8 | 17.49 – 18.19 | 1.2% | 20.80 – 21.79 | 1.6% | 1.182 – 1.212 | 0.8% |
| `poo v128` | 8 | 22.54 – 23.31 | 1.1% | 24.80 – 25.82 | 1.3% | 1.081 – 1.119 | 1.2% |
| `poo v256` | 8 | 27.44 – 30.19 | 3.1% | 29.23 – 31.28 | 2.1% | 1.019 – 1.065 | 1.4% |
| `qkv d1` | 8 | 11.48 – 11.99 | 1.4% | 14.16 – 14.50 | 0.8% | 1.209 – 1.243 | 1.0% |
| `qkv d16` | 8 | 12.08 – 12.91 | 2.1% | 13.86 – 14.42 | 1.6% | 1.107 – 1.147 | 1.2% |
| `qkv d32` | 8 | 12.83 – 13.49 | 1.7% | 13.92 – 14.66 | 1.5% | 1.058 – 1.111 | 1.5% |
| `qkv v8` | 8 | 11.54 – 11.85 | 0.9% | 14.02 – 14.62 | 1.6% | 1.214 – 1.248 | 0.9% |
| `qkv v128` | 8 | 16.33 – 16.98 | 1.3% | 16.85 – 17.57 | 1.4% | 1.006 – 1.044 | 1.2% |
| `qkv v256` | 8 | 19.39 – 20.02 | 1.1% | 19.50 – 20.00 | 1.0% | 0.984 – 1.011 | 0.9% |
| `unp d16` | 8 | 17.73 – 18.59 | 1.4% | 18.16 – 18.98 | 1.4% | 1.016 – 1.037 | 0.7% |
| `unp d32` | 8 | 18.24 – 18.73 | 0.9% | 18.66 – 19.07 | 0.7% | 1.018 – 1.041 | 0.7% |
| `unp v128` | 8 | 18.92 – 19.41 | 0.8% | 19.63 – 20.21 | 0.9% | 1.035 – 1.049 | 0.5% |
| `unp v256` | 8 | 24.01 – 24.70 | 0.8% | 24.06 – 24.59 | 0.6% | 0.992 – 1.005 | 0.4% |
| `rou d1` (<8µs)| 8 | 4.84 – 5.10 | 1.8% | 10.24 – 10.56 | 0.9% | 2.050 – 2.134 | 1.5% |
| `rou v8` (<8µs)| 8 | 4.78 – 5.17 | 3.0% | 25.97 – 26.56 | 0.8% | 5.120 – 5.436 | 2.3% |
| `o d1` (<8µs) | 8 | 5.59 – 6.13 | 3.0% | 6.53 – 7.04 | 2.3% | 1.135 – 1.178 | 1.4% |

- **Attribution**: For standard GEMM shapes ($\ge 8$ µs), Yours CV (1.2%) and SGLang CV (1.2%) are virtually identical and tightly correlated ($r = +0.71\text{--}0.96$). The noise is pure **node clock / memory bus variation** that cancels in the ratio.
- For short kernels ($< 8$ µs: router, unpooler $m=1$), launch/driver jitter dominates, pushing CV to 3%–4%.

---

### 3. `muse_decode_layer`

#### Identical-File Pairs ($n=2$, md5-verified)
| Candidate File | Job 1 | Job 2 | Speedups | Relative Δ% |
|---|---|---|---|---|
| `cand_f1b_bf16nw` | `3b1b9218` | `c1efc65a` | 1.4982 / 1.5083 | 0.68% |
| `cand_final_v2` | `5e3dd5e4` | `ad39fa0a` | 1.4160 / 1.4263 | 0.73% |
| `cand_o8a_frozen` | `84932a15` | `d31ad0dd` | 1.6721 / 1.6862 | 0.84% |
| `cand_r4c_frozen` | `c853a7a6` | `ebcf905a` | 1.6183 / 1.6320 | 0.84% |
| `cand_o10f_cz` | `36c10714` | `3807b44b` | 1.7449 / 1.7278 | 0.99% |
| `cand_o10h_cz` | `d30c8524` | `f4197fef` | 1.7499 / 1.7344 | 0.90% |
| `cand_o10k_cz` | `41ad4f5f` | `50a62b8b` | 1.8380 / 1.7944 | 2.43% |
| `cand_o11a_cz` | `3ae65678` | `9112c3e6` | 1.8253 / 1.8329 | 0.42% |

#### Route Group `r4b/r4c-same-kernels` ($n=3$, all 12 shapes identical)
Runs: `e284fd06`, `c853a7a6`, `ebcf905a`.  
Overall speedup range: 1.6183 – 1.6320 (spread: 0.84%). `score_us`: 13860.5 – 13977.5 µs.

| Shape | $n$ | Yours µs (min–max) | Yours CV% | SGLang µs (min–max) | SGLang CV% | Speedup (min–max) | Speedup CV% |
|---|---|---|---|---|---|---|---|
| `d1f` | 3 | 100.51 – 101.75 | 0.7% | 181.60 – 183.68 | 0.6% | 1.797 – 1.807 | 0.3% |
| `v1f` | 3 | 151.18 – 155.92 | 1.6% | 272.61 – 277.07 | 0.9% | 1.777 – 1.803 | 0.8% |
| `d1s` | 3 | 85.94 – 87.17 | 0.7% | 171.20 – 173.01 | 0.5% | 1.985 – 1.999 | 0.4% |
| `v1s` | 3 | 133.48 – 138.06 | 1.9% | 260.10 – 269.25 | 1.9% | 1.948 – 1.950 | 0.1% |
| `d16f` | 3 | 241.71 – 261.09 | 3.9% | 424.66 – 450.32 | 2.9% | 1.725 – 1.757 | 0.9% |
| `v16f` | 3 | 483.53 – 492.05 | 0.9% | 696.30 – 704.42 | 0.6% | 1.432 – 1.440 | 0.3% |
| `d16s` | 3 | 160.90 – 174.61 | 4.1% | 258.32 – 276.69 | 3.5% | 1.585 – 1.605 | 0.7% |
| `v16s` | 3 | 341.13 – 348.05 | 1.0% | 504.96 – 527.07 | 2.1% | 1.471 – 1.516 | 1.6% |
| `d32f` | 3 | 369.21 – 375.42 | 0.9% | 609.22 – 632.46 | 1.9% | 1.650 – 1.685 | 1.1% |
| `v32f` | 3 | 757.13 – 765.86 | 0.6% | 1055.71 – 1072.82 | 0.8% | 1.378 – 1.417 | 1.4% |
| `d32s` | 3 | 196.23 – 204.46 | 2.2% | 252.42 – 268.26 | 3.3% | 1.286 – 1.312 | 1.0% |
| `v32s` | 3 | 489.88 – 505.01 | 1.7% | 699.68 – 721.12 | 1.7% | 1.426 – 1.471 | 1.6% |

- **Attribution**: Pearson correlation $r(\text{yours}, \text{sglang}) = +0.97$.
- Note how `d16s` moves by **+8.5%** on our side ($160.9 \to 174.6$ µs) and **+7.1%** on SGLang ($258.3 \to 276.7$ µs). Because both systems move in lockstep, the speedup ratio remains rock-solid ($1.585\text{--}1.605$, spread 1.2%, CV 0.7%).

---

### 4. `muse_moe_w4a16`

#### Identical-File Pairs ($n=2$, md5-verified)
| Candidate File | Job 1 | Job 2 | Speedups | Relative Δ% |
|---|---|---|---|---|
| `cand_r8_f1cpa` | `22f682fd` | `c1922c6d` | 1.6347 / 1.6363 | 0.10% |
| `cand_tune3_bf16nw` | `296cb762` | `516a7e8d` | 1.5775 / 1.5782 | 0.04% |
| `cand_r11_f3` | `1d9780b0` | `36d19a1c` | 1.6769 / 1.6772 | 0.02% |
| `cand_r14_fm` | `3c73ea28` | `bf19a46f` | 1.6942 / 1.7113 | 1.01% |
| `cand_r15_f1` | `4faa57f1` | `6d87ac45` | 1.7412 / 1.7457 | 0.26% |
| `cand_r17_fe` | `0c5cbce7` | `57871777` | 1.7958 / 1.7789 | 0.95% |
| `cand_r18_fb` | `388ba81a` | `e5a844c5` | 1.9116 / 1.8998 | 0.62% |
| `cand_r18_fc` | `72ff1b0b` | `c03d2023` | 1.8957 / 1.8975 | 0.09% |
| `cand_r19_fc` | `5b993804` | `9578a411` | 1.9280 / 1.9300 | 0.10% |

#### Route Groups
1. **`r14/r15-upper`** ($n=4$, runs `3c73ea28`, `bf19a46f`, `4faa57f1`, `6d87ac45`):
   - Overall speedup range: 1.6942 – 1.7457 (spread: 3.04%). `score_us`: 7703.6 – 7938.1 µs.
   - `bs128`: Yours 251.95–262.35 µs (CV 1.7%), SGLang 456.50–464.74 µs (CV 0.7%), speedup 1.771–1.812 (CV 1.0%).
   - `bs256`: Yours 347.12–356.05 µs (CV 1.3%), SGLang 613.42–623.90 µs (CV 0.7%), speedup 1.746–1.779 (CV 0.8%).
   - Correlation: $r = +0.90$.

2. **`fb/fc/19fc-small`** ($n=6$, runs `388ba81a`, `e5a844c5`, `72ff1b0b`, `c03d2023`, `5b993804`, `9578a411`):
   - Overall speedup range: 1.8957 – 1.9300 (spread: 1.81%). `score_us`: 6968.0 – 7094.3 µs.
   - `bs1`: Yours 32.91–35.45 µs (CV 3.3%), SGLang 76.46–80.16 µs (CV 2.2%), speedup 2.258–2.326 (CV 1.3%).
   - `bs8`: Yours 75.37–80.12 µs (CV 2.8%), SGLang 142.85–150.72 µs (CV 2.6%), speedup 1.881–1.899 (CV 0.4%).
   - `bs16`: Yours 102.96–109.66 µs (CV 2.5%), SGLang 185.17–194.78 µs (CV 1.9%), speedup 1.774–1.812 (CV 1.0%).
   - `bs32`: Yours 132.85–137.98 µs (CV 1.3%), SGLang 202.26–213.44 µs (CV 1.8%), speedup 1.516–1.547 (CV 0.9%).
   - `bs128`: Yours 217.50–227.26 µs (CV 1.6%), SGLang 458.40–475.57 µs (CV 1.6%), speedup 2.055–2.110 (CV 1.2%).
   - Correlation: $r = +0.97$.

- **Attribution**: MoE work distribution is dynamic because token-to-expert router logits are drawn randomly every run. While high correlation keeps the typical pairwise delta around 0.1%–0.9%, lucky/unlucky expert distributions create tail swings up to 3.0%.

---

### 5. `muse_prefill_layer`

#### Identical-File Pairs ($n=2$, md5-verified)
| Candidate File | Job 1 | Job 2 | Speedups | Relative Δ% |
|---|---|---|---|---|
| `cand_f1_nw` | `499dfae8` | `f389dcd4` | 1.2284 / 1.2145 | 1.14% |
| `cand_r4_f4` | `15f2918c` | `1f1d5972` | 1.2841 / 1.2781 | 0.47% |
| `cand_r6_f2` | `9f1d82a3` | `b981734b` | 1.3180 / 1.3755 | **4.37%** |
| `cand_r8_f2` | `25f81651` | `773bf78c` | 1.3933 / 1.4235 | 2.17% |
| `cand_r10_f4` | `06a520c9` | `d60fc443` | 1.4838 / 1.4652 | 1.27% |
| `cand_r10_f5` | `b3a3a19a` | `eb5ae001` | 1.4946 / 1.4986 | 0.27% |
| `cand_r10_lab2` | `57835ac5` | `da019939` | 1.4649 / 1.4074 | **4.09%** |

#### Per-Shape Pairwise Spread Across All 7 Pairs
| Shape | Pairs | Yours Δ% (median, max) | SGLang Δ% (median, max) | Speedup Δ% (median, max) |
|---|---|---|---|---|
| `b1 c0 full first turn q:16384` | 7 | 2.4%, 5.5% | 4.8%, 6.5% | 2.0%, 4.0% |
| `b1 c32768 full first turn q:16384` | 7 | 1.2%, 4.1% | 2.1%, 3.9% | 1.2%, 1.7% |
| `b1 c32768 sliding first turn q:16384`| 7 | 1.9%, 2.6% | 2.2%, 3.3% | 1.2%, 2.7% |
| `b1 c65536 full first turn q:16384` | 7 | 2.0%, 3.8% | 2.4%, 4.7% | 1.5%, 2.7% |
| `b1 c80000 full turn 1 q:753` | 7 | 3.9%, 8.5% | 3.3%, 6.1% | 2.1%, **7.9%** |
| `b1 c80000 sliding turn 1 q:753` | 7 | 2.2%, **15.4%** | 4.4%, 6.9% | 1.2%, **7.9%** |
| `b4 c80000 full turn 4 q:753` | 7 | 2.2%, 7.2% | 2.4%, 3.6% | 0.6%, 3.8% |
| `b4 c80000 sliding turn 4 q:753` | 7 | 3.4%, 9.1% | 1.5%, 6.5% | 2.7%, 5.1% |

- **Attribution & Noise Mechanics**: Prefill is by far the noisiest workload in the competition. Individual shapes swing by **15.4%** in runtime and **7.9%** in speedup. Two identical-file pairs moved by more than 4% overall (`r6_f2` at 4.37%, `r10_lab2` at 4.09%).
- Why? Prefill tests massive sequence chunks ($q = 16384$) combined with MoE layers where chunk boundary alignments, attention tile quantization, and token dispatch vary per seed.
- **Decision Rule**: Never trust a prefill gain under 3% on a single check; always require at least **3 samples**.

---

## Noteworthy Empirical Case Studies

1. **The Attention Decode `fd16` Anomaly**:
   - `fd16` runs identical C1 decode code across `r11_b`, `r12_b`, and `r12_frozen_c`.
   - On the judge, SGLang was virtually invariant: $200.05 \to 202.22$ µs ($< 1.1\%$ total spread).
   - Our kernel swung from **90.98 µs** (`c33f`) to **95.29 µs** (`bd62`), and in broader checks up to **100.0 µs**.
   - Result: The board row score of 2.184x was achieved on a lucky fast-node draw. A subsequent file with faster small-batch kernels (`F-c12`) lost by 1.2% in an exact check due purely to this `fd16` noise, but won by $+1.5\%$ when tested in a paired A/B lab on the same node.
2. **Decode Layer Common-Mode Resilience**:
   - On `d16s`, both our kernel and SGLang slowed down by ~8% on `cand_r4c` run `c853` vs `ebcf`.
   - Because the correlation $r = +0.97$, the speedup ratio was identical to within $\pm 0.6\%$. Node clock degradation cleanly divides out.
3. **The Printed CI Trap**:
   - Across all 300 runs in the repo, the judge's printed `speedup_ci` has a median half-width of **1.50%**.
   - On BF16, where real same-code runs vary by only $\pm 0.4\%$, the printed CI is unnecessarily pessimistic.
   - On Prefill, where same-code runs vary by up to $\pm 4.4\%$, the printed CI gives a false sense of security.

---

## Appendix — Full Group Inventory

| Problem | Group Name | Kind | $n$ | Speedup Values Across Runs |
|---|---|---|---|---|
| `attention_decode` | `cand_r2a_frozen` | file | 2 | 1.5622, 1.5648 |
| `attention_decode` | `cand_r3_frozen_sync` | file | 2 | 1.7374, 1.7468 |
| `attention_decode` | `cand_r4_frozen_d` | file | 2 | 1.8639, 1.8518 |
| `attention_decode` | `cand_r10_frozen_e` | file | 2 | 2.1023, 2.0893 |
| `attention_decode` | `cand_r10_frozen_fp` | file | 2 | 2.0681, 2.0485 |
| `attention_decode` | `cand_r10_lab4` | file | 2 | 2.0384, 2.0270 |
| `attention_decode` | `cand_r11_frozen_b` | file | 2 | 2.1278, 2.1218 |
| `attention_decode` | `cand_r12_frozen_b` | file | 2 | 2.1836, 2.1505 |
| `attention_decode` | `fd-fv (r11b/r12b/c12)` | route | 6 | 2.1278, 2.1218, 2.1836, 2.1505, 2.1571, 2.1796 |
| `bf16_proj` | `cand_r2g` | file | 2 | 1.2697, 1.2699 |
| `bf16_proj` | `cand_r3f1_frozen` | file | 2 | 1.2771, 1.2894 |
| `bf16_proj` | `cand_r10_d` | file | 2 | 1.3588, 1.3513 |
| `bf16_proj` | `cand_r11_b` | file | 2 | 1.3665, 1.3608 |
| `bf16_proj` | `cand_r12_a` | file | 2 | 1.3763, 1.3942 |
| `bf16_proj` | `cand_cz7_f3` | file | 2 | 1.3355, 1.3419 |
| `bf16_proj` | `r3f1-table` | route | 8 | 1.2891, 1.2905, 1.2771, 1.2894, 1.2824, 1.2875, 1.2823, 1.2842 |
| `decode_layer` | `cand_f1b_bf16nw` | file | 2 | 1.4982, 1.5083 |
| `decode_layer` | `cand_final_v2` | file | 2 | 1.4160, 1.4263 |
| `decode_layer` | `cand_o8a_frozen` | file | 2 | 1.6721, 1.6862 |
| `decode_layer` | `cand_r4c_frozen` | file | 2 | 1.6183, 1.6320 |
| `decode_layer` | `cand_o10f_cz` | file | 2 | 1.7449, 1.7278 |
| `decode_layer` | `cand_o10h_cz` | file | 2 | 1.7499, 1.7344 |
| `decode_layer` | `cand_o10k_cz` | file | 2 | 1.8380, 1.7944 |
| `decode_layer` | `cand_o11a_cz` | file | 2 | 1.8253, 1.8329 |
| `decode_layer` | `r4b/r4c-same-kernels` | route | 3 | 1.6261, 1.6183, 1.6320 |
| `moe_w4a16` | `cand_r8_f1cpa` | file | 2 | 1.6347, 1.6363 |
| `moe_w4a16` | `cand_tune3_bf16nw` | file | 2 | 1.5775, 1.5782 |
| `moe_w4a16` | `cand_r11_f3` | file | 2 | 1.6769, 1.6772 |
| `moe_w4a16` | `cand_r14_fm` | file | 2 | 1.6942, 1.7113 |
| `moe_w4a16` | `cand_r15_f1` | file | 2 | 1.7412, 1.7457 |
| `moe_w4a16` | `cand_r17_fe` | file | 2 | 1.7958, 1.7789 |
| `moe_w4a16` | `cand_r18_fb` | file | 2 | 1.9116, 1.8998 |
| `moe_w4a16` | `cand_r18_fc` | file | 2 | 1.8957, 1.8975 |
| `moe_w4a16` | `cand_r19_fc` | file | 2 | 1.9280, 1.9300 |
| `moe_w4a16` | `r14/r15-upper` | route | 4 | 1.6942, 1.7113, 1.7412, 1.7457 |
| `moe_w4a16` | `fb/fc/19fc-small` | route | 6 | 1.9116, 1.8998, 1.8957, 1.8975, 1.9280, 1.9300 |
| `prefill_layer` | `cand_f1_nw` | file | 2 | 1.2284, 1.2145 |
| `prefill_layer` | `cand_r4_f4` | file | 2 | 1.2841, 1.2781 |
| `prefill_layer` | `cand_r6_f2` | file | 2 | 1.3180, 1.3755 |
| `prefill_layer` | `cand_r8_f2` | file | 2 | 1.3933, 1.4235 |
| `prefill_layer` | `cand_r10_f4` | file | 2 | 1.4838, 1.4652 |
| `prefill_layer` | `cand_r10_f5` | file | 2 | 1.4946, 1.4986 |
| `prefill_layer` | `cand_r10_lab2` | file | 2 | 1.4649, 1.4074 |
