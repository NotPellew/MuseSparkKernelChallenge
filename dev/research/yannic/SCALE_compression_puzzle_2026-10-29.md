---
tags: [moe, nvfp4, compression, puzzle]
date: 2026-10-29
source: "[[GROKBOT_answer_2026-10-29aa_scale_code_compression]]"
---
# Scale compression puzzle: how much do 3.7 bits really buy?

All numbers below are **measured** on CPU stand-in weights: seed 5252, CPU generator, 256 experts of scales and 32 experts of codes. Script: `dev/research/tools/scale_code_compression.py`. Box numbers come from H200 probe 0091.

## The facts

One expert row block (16 rows × k256) holds:

| part | bytes | share |
|---|---|---|
| E2M1 codes (16 × 256 / 2) | 2048 | 8/9 = 88.9% |
| E4M3 scales (16 × 16) | 256 | 1/9 = 11.1% |

Scale bytes are i.i.d. draws of $\log_2 s \sim \mathcal N(7, 0.4^2)$, rounded to E4M3 (8 values per octave). The entropy of a finely rounded Gaussian is

$$
H \approx \log_2\frac{\sigma\sqrt{2\pi e}}{\Delta} = \log_2\frac{0.4\cdot 4.133}{1/8} \approx 3.72\ \text{bits}
$$

| measured | w13 | w2 |
|---|---|---|
| $H_0(\text{scale})$ | 3.7135 | 3.7135 |
| Huffman average length | 3.749 | 3.749 |
| $H(s \mid \text{left})$, $H(s \mid \text{above})$ | 3.7135 | 3.7135 |
| $H(\text{nibble})$, $H(\text{nibble} \mid \text{scale})$ | 4.0000 | 4.0000 |
| distinct scale bytes | 34 (0x5D–0x7E) | 34 |
| tile (16×16) range max−min: p50 / max | 18 / 30 | 18 / 30 |

The byte saving of a format that uses $b$ bits per scale:

$$
\text{saved} = \frac{8-b}{8}\cdot\frac{1}{9}
\qquad\Rightarrow\qquad
b=6:\ 2.78\%,\quad b=5:\ 4.17\%,\quad b=H_0=3.71:\ 5.95\%
$$

| format | bits | saved | escaped tiles |
|---|---|---|---|
| raw | 8 | 0 | n/a |
| 6-bit, implicit prefix `01` | 6.004 | 2.77% | 0 |
| 5-bit, per-tile base | 5.031 | 4.12% | 0 |
| 4-bit, per-tile base | 11.57 | −4.97% (bigger) | 94% |
| entropy bound | 3.71 | 5.95% | n/a |

Box probe 0091 (r20 kernel, full kernel time vs raw):

| shape | 6-bit bytes, free unpack | 5-bit + LUT |
|---|---|---|
| bs16 | 0.9959 | 1.0745 |
| bs32 | 0.9921 | 1.0563 |

---

## Puzzle 1: from 3.7 bits to speed

The claim was "3.7 bits → 4–6% bytes saved → ~4–6% MoE speedup". Using only the tables above, what is the *best possible* byte saving? And what speedup did the 6-bit bytes actually deliver at bs32?

> [!tip]- Answer
> The best possible saving is $\frac{8-3.71}{8}\cdot\frac19 = 5.95\%$ of bytes, and only with a variable-rate (entropy) coder. A GPU-friendly fixed-rate format gets 2.8% (6-bit) or 4.2% (5-bit).
> The speedup does not follow the bytes 1:1. At bs32 the 2.8% byte cut gave $1-0.9921 = 0.8\%$ even with a free unpack. That is about 30% conversion. Measured conversion across shapes is 15–30%, so W6 is worth about +0.3…0.7% MoE geomean (estimate), not 4–6%.

## Puzzle 2: the free prefix

Today's kernel turns an E4M3 byte $b$ into a bf16 scale with one IMAD: $t = 16b + \texttt{0x7700}$. Every scale byte (generator and real Muse Spark weights) lies in $[\texttt{0x40}, \texttt{0x7F}]$. If we store only the low 6 bits $f$, what IMAD constant reproduces $t$ exactly?

> [!tip]- Answer
> $b = \texttt{0x40} \,|\, f = 64 + f$, so $16b + \texttt{0x7700} = 16f + 1024 + \texttt{0x7700} = 16f + \texttt{0x7B00}$.
> Per bf16x2 lane pair the constant becomes `0x7B007B00`. The decode stays one IMAD, with bit-identical output. The extra cost is only unpacking the 6-bit fields (about 3 more SHF/LOP3 ops per scale pair). Any byte outside 0x40–0x7F makes `prepare()` fall back to the raw layout. The rule depends only on the input bytes, so it is legal for any input.

## Puzzle 3: why does 4-bit lose?

A 4-bit per-tile-base format stores one base byte per 16×16 tile plus a 4-bit offset per scale. It needs every tile to satisfy $\max - \min \le 15$. The measured tile range has median 18 and $P(\text{range} \le 15) = 5.7\%$. Escaped tiles cost the full 256 B plus the payload. Estimate the bits per scale.

> [!tip]- Answer
> With escape fraction $e \approx 0.94$: $b \approx 4 + \tfrac{8}{256} + 8e \approx 4.03 + 7.5 = 11.6$ bits. The measured value is 11.57, which is **larger** than raw.
> In 256 i.i.d. draws with $\sigma \approx 0.4\cdot 8 = 3.2$ codes, the range is about $5.7\sigma \approx 18$ codes. You need $\lceil\log_2 31\rceil = 5$ bits for an escape-free tile (max range 30).

## Puzzle 4: what about the codes?

Codes are 8/9 of the bytes, so a little compression there would beat a lot on the scales. Measured: $H(\text{nibble}) = 4.000$, $H(\text{nibble}\mid\text{scale}) = 4.000$, and only 7.1% of 16-value blocks use ≤8 distinct codes. Real weights reach $H = 3.967$. What is the ceiling on the stream saving, and can a fixed-rate format reach it?

> [!tip]- Answer
> Synthetic: $0$, because `randint(0, 256)` is incompressible. Real: $\frac{4-3.967}{4}\cdot\frac89 = 0.74\%$ of the stream, and only with an entropy coder.
> A fixed-rate 3-bit block dictionary would escape for 93% of blocks. **Drop codes.**

## Puzzle 5: why was 5-bit slower than 6-bit?

5-bit saves more bytes (4.2% vs 2.8%) but measured ×1.0745 at bs16. Give two reasons from the probe setup: 160 B of scales per tile, and a 32-entry smem LUT read per scale.

> [!tip]- Answer
> 1. **Sectors:** 160 B = 2.5 × 64 B sectors. With one tile per load, DRAM still moves 3 sectors (192 B), so there are no real extra byte savings over 6-bit unless two tiles are paired (4416 B = 69 × 64 B).
> 2. **Issue:** SHF + LOP3 + LDS per scale adds consumer work on a path that probe 0091 showed is a co-limit. Loads-only time fell 3.7% at bs32, but the full kernel got 5.6% slower.
>
> Lesson: in this kernel, the bytes are only worth the ops you add to save them.
