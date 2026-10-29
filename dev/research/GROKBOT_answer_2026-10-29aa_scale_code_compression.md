# GROKBOT answer 2026-10-29aa: lossless compression of the MoE NVFP4 scales and E2M1 codes

Written by Grok Bot, 2026-10-29 (Europe/Berlin), for Yannic's question on this idea: "the block scales carry about 3.7 bits; a lossless repack could save 4–6% of bytes, which is about a 4–6% MoE speedup."

How it was done: CPU only on the PC, no GPU, no box, no okc, no git. Each number is tagged **MEASURED** (this run or a named earlier run) or **ESTIMATED** (arithmetic on measured inputs).

- Script: `dev/research/tools/scale_code_compression.py` (md5 `a3a6bed048843d4c8c86dea03dea16da`)
- Raw results: `dev/research/tools/scale_code_compression_result.json` (md5 `f153c82db36e5d9c56121dcef2a4cefd`, 235 s run)

## 0. Bottom line

1. **The 3.7-bit figure is right. The "4–6% speedup" is not.**
   - Measured: order-0 scale entropy is **3.7135 bits** (w13 and w2 alike). The analytic value is 3.72.
   - Even a perfect entropy coder saves at most **5.95% of the expert byte stream** (scales are 1/9 of the bytes). A practical Huffman code saves 5.90%.
   - The best fixed-rate formats save **2.77% (6-bit)** or **4.12% (5-bit)** of bytes, not 4–6%.
   - Bytes do not turn into time 1:1 in this kernel. The H200 probe 0091 measured 6-bit bytes with a *free* unpack at only **×0.9959 (bs16)** and **×0.9921 (bs32)**. The 5-bit LUT variant was **5.6–7.5% slower**.
2. **No other structure exists in the synthetic weights.**
   - Scales are i.i.d.: neighbours, rows, row max and tiles carry ≤0.006 bits, which is plug-in bias level.
   - Codes are exactly 4.000 bits and independent of the scale. Real weights reach 3.967 bits, so the ceiling for codes is 0.74% of the stream and needs an entropy coder.
3. **Best legal fixed-rate format: W6fix64**, 6-bit with the implicit `01` prefix.
   - Encoding: store `b & 0x3F`. Decoding is exact for every byte in 0x40–0x7F.
   - The decode folds into the existing PRMT+IMAD constant: `0x77007700 → 0x7B007B00`.
   - Escapes: 0 in 256 experts × 2 matrices × 4 seeds. This is structural: the generator clamp [8, 448] maps to bytes 0x50–0x7E. Real Muse Spark scales (0x44–0x7E) also never escape.
   - Size: 6.004 bits per scale, **−2.77% of stream bytes**.
4. **Recommendation: NOT WORTH IT NOW.**
   - Estimated MoE geomean gain is **+0.3…0.7%** if the extra unpack ops are free (15–30% byte→time conversion, as measured). It is **≤0** if they cost the same issue pressure the 5-bit probe showed.
   - Keep it as the parked R-SCALE6 item. Its trigger stays: revisit when a rebased kernel is bandwidth-bound, i.e. full ≈ loads-only time.

## 1. Data and method

- **Generator:** `nvfp4.random_weights`, the same formulas and seed (5252) as `reference.generate_weights`, but on a **CPU** `torch.Generator`.
  - The judge generates on CUDA, so the exact bytes differ. The distribution is the same: scales are i.i.d. with log2 ~ N(7, 0.4) clamped to [8, 448]; codes are `randint(0, 256)`.
  - Codes: 32 experts × (w13 + w2), using the exact `random_weights` call. That is 1.07 G nibbles for w13 and 0.54 G for w2.
  - Scales: all 256 experts. Experts 0–31 come from the call above; experts 32–255 use the same formula one expert at a time (RAM limit). That is 537 M scales for w13 and 268 M for w2.
- **Held-out seeds:** 1, 2 and 424242, 8 experts each.
- **Adversarial inputs:**
  - `wide_scales`-like log-uniform 2^-6…448
  - uniform random bytes, including NaN, negative and zero
  - real-like log2 ~ N(4.7, 0.5)
  - generator data with zero, NaN and subnormal spikes
  - all-zero
  - all-0xFF
- **Tile:** 16 rows × 16 scales, which is one row block × one k256 super-step of the current kernels: 2048 B of codes plus 256 B of scales.
- **Round trip:** every format is encoded, bit-packed with `np.packbits`, unpacked, decoded and compared byte for byte.
  - Escaped tiles are stored raw in a side buffer. The side index is written into the escaped tile's own payload bits and read back on decode.
  - **Result: bit-exact on every matrix, every seed and every adversarial set** (MEASURED).

## 2. Measured entropies (bits)

### Scales (w13 = 537 M, w2 = 268 M; values within ±0.0001 across 4 seeds)

| quantity | w13 | w2 | reading |
|---|---|---|---|
| order-0 H | **3.7135** | **3.7135** | analytic log2(0.4·√(2πe)/0.125) ≈ 3.72 |
| Huffman average length | 3.749 | 3.749 | +0.036 over H |
| distinct byte values | 34 (0x5D–0x7E) | 34 | the clamp at 8 (0x50) is 10σ away and never hit; 448 has p = 5.7e-6 |
| top-16 / top-32 coverage | 98.70% / 99.99996% | same | best 32-window starts at 95; bytes 93/94 escape |
| H(s \| left neighbour) | 3.7135 | 3.7135 | no horizontal correlation |
| H(s \| row above) | 3.7135 | 3.7135 | no vertical correlation |
| H(s \| row max) | 3.7073 | 3.7073 | −0.006: row max is a function of the row; nothing usable |
| per-row plug-in H vs shuffled control | 3.6517 vs 3.6520 | 3.6509 vs 3.6520 | identical, so no per-row structure |
| tile two-part (H(min)/256 + H(s−min)) | 3.863 | 3.863 | **worse** than order-0; tile-base coding does not help entropy |
| tile range max−min: p50 / p99 / max | 18 / 23 / 30 | same | 4-bit per tile needs range ≤15, which holds for only **5.7%** of tiles |

### Codes (E2M1 nibbles)

| quantity | w13 | w2 |
|---|---|---|
| H(nibble) | 4.000000 | 4.000000 |
| H(byte)/2 | 4.000000 | 4.000000 |
| H(nibble \| its block scale) | 4.000000 | 4.000000 |
| H(nibble \| previous nibble) | 4.000000 | 4.000000 |
| P(±0 code) | 0.1250 | 0.1250 |
| P(block holds a ±6 magnitude) | 0.882 | 0.882 |
| P(block has ≤8 distinct nibbles), i.e. a 3-bit dictionary would fit | 7.1% | 7.1% |

- Codes are incompressible by construction (`randint`).
- Real weights reach H = 3.966–3.968 (MEASURED, `serving/REAL_WEIGHTS_2026-10-27.md`). That is ≤0.85% of the codes, or ≤0.74% of the stream, and only with a variable-rate coder.
- No GPU-friendly fixed-rate code format exists. **Drop codes.**

## 3. Format table (MEASURED bits, saving and escapes; ESTIMATED decode cost and gain)

The stream saving is the share of total expert bytes (codes + scales) saved. Escape % is the share of 256-scale tiles over 512 matrices at seed 5252. Seeds 1, 2 and 424242 agree within 1e-4.

| format | bits/scale | stream saved | escaped tiles | extra int ops per scale pair vs today (PRMT+IMAD = 2) | SMEM/stage | legality risk | est. MoE geomean gain |
|---|---|---|---|---|---|---|---|
| raw E4M3 (today) | 8 | 0 | n/a | 0 | 2304 B | none | 0 |
| **W6fix64**: 6-bit, implicit prefix 01 | 6.004 | **2.77%** | **0** (real weights: 0) | +3 (SHF, LOP3, SHF+LOP3 with plane-split layout; the IMAD stays) | 2240 B (35×64 B, aligned) | low: general byte rule, fallback outside 0x40–0x7F | **+0.3…0.7%** if the ops hide; ≤0 if not |
| W6mat: 6-bit, per-matrix base | 6.004 | 2.77% | 0 | +3 (the base folds into the IMAD constant per matrix) | 2240 B | low | same as W6fix64; it also covers all-zero/0xFF inputs |
| D6mat: 64-entry table per matrix | 6.004 | 2.77% | 0 | +2, plus an LDS per scale from a 256 B smem LUT | 2240 B + LUT | low | worse than W6fix64 (the LDS is what killed the 5-bit probe) |
| W5fix96: 5-bit, base 96 | 5.004 | 4.16% | 3.6e-5 (65/256 w13 matrices hit one) | +3 | 2208 B (not 64 B-aligned; needs tile pairs, 4416 = 69×64) | **medium**: base tuned to this generator; real-like data escapes 100% | +0.5…1.0% if free; the measured 160 B probe was −5.6…−7.5% |
| W5mat: 5-bit, per-matrix base | 5.004 | 4.16% | 1.1e-5 | +3 | 2208 B (pairs) | low/medium: data-chosen base; real L59 w13 escape rate 6.8e-4 | same |
| W5tile: 5-bit, per-tile base byte | 5.031 | 4.12% | 0 (range max 30 ≤ 31) | +3, plus a base byte per tile (separate 8 KB/expert array, or 1 B in the tile) | 2209 B (pairs or side array) | low | +0.5…1.0% if free |
| W4tile / W4sub16 / D4tile | 9.1–11.6 (escapes) | **−1.5…−5.0% (grows)** | 57–94% | n/a | n/a | n/a | **DROP** |
| order-0 entropy bound | 3.71 | 5.95% | n/a | variable-rate: prefix sums or LUT walk per tile | n/a | low | ideal-only +0.7…1.5% |
| Huffman (DFloat11-style) | 3.75 | 5.90% | n/a | LUT decode, gap/offset metadata, not fusable into the dequant | n/a | low | not fusable; a separate decode pass costs more than it saves |

How the gain column is computed (ESTIMATED):
- Ideal per-shape saving f = saved × (B/4.08 TB/s) / t_ours. The B and t inputs are from the 29b §1 table.
- W6 gives 1.92 / 2.40 / 2.32 / 2.48 / 2.38 / 2.14% for bs 1/8/16/32/128/256, a geomean of **2.33% ideal**.
- Times the measured 15–30% conversion (probe 0091, r20 kernel), that is **+0.34…0.69%**.
- W5tile: 3.50% ideal, so +0.51…1.03%. Entropy bound: 5.14% ideal, so +0.74…1.49%.
- **Decode-score effect:** moe_fused is 45.7% of summed decode-judge kernel time (29b §5). So roughly ×0.46 of the MoE gain, about **+0.15…0.3%** for W6. This is a rough estimate.

### W6fix64 decode details (ESTIMATED)

- Today's fast path: `x = PRMT(sw, {b_g,0,b_g8,0}); t = x*16 + 0x77007700`, which gives bf16x2 scales ×2^118.
- With `b = 0x40 | f`: `b*16 + 0x7700 = f*16 + 0x7B00`. **Only the constant changes**, and the result is bit-identical.
- Layout (from prepare()): per 16-scale group, a low-nibble plane (8 B) plus a 2-bit high plane (4 B). Positions are chosen so that the pair (g, g+8) lands at lanes 0 and 16:
  - `lo = SHF(wn, 4cp) & 0x000F000F`
  - `x = (SHF(wh, s) & 0x00300030) | lo` (one LOP3)
  - `t = x*16 + 0x7B007B00`
- Cost: about 5 ops per pair instead of 2. That is +1.5 int ops per scale, or **≈+0.09 int ops per weight**.
  - Today's dequant path is roughly 1.5 ops per weight (dequant13 + HMUL2), so this adds ~6% to consumer issue. No LDS, about +1–2 registers, SMEM per stage −64 B (−2.8%).
- **This is the risk.** Probe 0091 showed the consumer is a co-limit. The 5-bit dummy unpack (SHF + LOP3 + LDS per scale) turned −4.2% bytes into +5.6…7.5% time. W6's unpack is about half that cost with no LDS, so the sign of the net effect is **unknown** until measured.

### Escape / legality design (borderline items flagged)

- **Recommended escape:** a whole-tensor fallback decided in `prepare()`.
  - If every scale byte is in 0x40–0x7F, use the W6 layout and kernel.
  - Otherwise keep today's raw layout and kernel.
  - The rule depends only on the input bytes, not on the seed or generator, and is lossless for any input. No runtime cost.
  - The current kernel already does the same thing: the PRMT fast path assumes positive normals, with an SFGEN LUT fallback.
- **Alternative:** a per-tile escape bit plus a side buffer (implemented and round-trip tested in the script). The pointer sits in the escaped tile's payload.
  - It costs a warp-uniform branch per tile, with no host sync, and is CUDA-graph capturable.
  - Only worth it if inputs are mixed. Not needed for this generator or for the real weights.
- **Flag (borderline):**
  - A 5-bit base fixed at 96 is tuned to this generator. It escapes 100% on real-like scales. Avoid it, or pick the base per matrix from the data.
  - Any format must keep exact bytes. Re-quantizing scales to fit a window would be "a different precision" and is illegal (TASK.md:76).
- **CUDA graph:** the layout choice is host-side in `prepare()`, which runs before capture. The kernel itself has no host sync. Safe.

## 4. Known art (what others do with block scales)

| system | scale handling | fixed / entropy | decode throughput / notes |
|---|---|---|---|
| CUTLASS SM100 block-scaled GEMM | E4M3 (NVFP4) / UE8M0 (MX) scales stored raw, swizzled in 512 B 128×4 atoms; the MMA consumes them directly | raw 8-bit | no compression (https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html) |
| FlashInfer | `SWIZZLED_128x4`, `SWIZZLED_8x4`, `LINEAR` scale layouts | raw 8-bit | layout only (https://github.com/flashinfer-ai/flashinfer/blob/c31435b4/include/flashinfer/fp4_layout.cuh) |
| DeepGEMM (SM100) | UE8M0 scales packed 4 per int32, MN-major, TMA-aligned | raw 8-bit, packing only | (https://github.com/deepseek-ai/DeepGEMM) |
| Marlin / Machete (vLLM) | prepack the weights to the MMA layout; group scales stay fp16/bf16, applied in register dequant | raw | (https://github.com/vllm-project/vllm/blob/v0.19.0/csrc/quantization/machete/Readme.md) |
| DFloat11 | Huffman on BF16 exponents (~2.6 bits of information in 8); hierarchical 256-entry smem LUTs; two-phase kernel with gap/position metadata; decodes into a full BF16 buffer *before* the GEMM | entropy-coded | up to 20.97× faster than nvCOMP ANS; throughput grows with matrix size; not fused (https://arxiv.org/abs/2504.11651) |
| ZipNN | separates exponent bytes, Huffman only (LZ gives nothing on shuffled-equivalent data) | entropy-coded, CPU | storage/transfer use; GPU decode was "on the way" (https://arxiv.org/abs/2411.05239) |
| ZipServ / ZipGEMM | **fixed-length** "Tensor-Core-Aware Triple Bitmap Encoding": 3-bit codes for 7 frequent consecutive exponents plus BF16 outliers per 8×8 tile, decoded in registers inside the GEMM | fixed-rate + escape | the closest analogue to W6/W5 (https://arxiv.org/abs/2603.17435) |
| nvCOMP (ANS, Bitcomp, …) | general chunked GPU codecs; ANS has an E4M3 mode | entropy / bit-packing, standalone kernels | 50–512 GB/s class (https://docs.nvidia.com/cuda/nvcomp/algorithm_selection.html, https://github.com/NVIDIA/nvcomp/blob/main/doc/Benchmarks.md). At 4 TB/s HBM, a separate decode pass is always a loss here |

Takeaways:
- No production FP4 GEMM compresses its block scales.
- The only fused lossless scheme (ZipServ) is fixed-rate with an escape, which matches the W6/W5 design space.
- Entropy-coded schemes (DFloat11, ZipNN, nvCOMP) pay off for capacity or PCIe, not for an HBM-bound fused GEMM.

## 5. Ranked recommendation

1. **Do nothing now (recommended).** The realistic gain is +0…0.7% MoE, below the noise of most box A/Bs. Engineering cost: a new prepare layout plus a dequant change in every build (TINY, TINY2, MID, WGS).
2. If a slot opens and the kernel becomes bandwidth-bound (R-SCALE6 trigger, full ≈ loads-only): **W6fix64 with whole-tensor fallback.** It is the cheapest, aligned and structurally escape-free.
3. W5tile or W5mat only after W6 shows a real full-kernel win. It needs tile pairing for 64 B alignment, and probe 0091 says the 5-bit path lost 5.6–7.5% with a LUT.
4. Not worth it: 4-bit anything (escapes make it larger), entropy coding (not fusable), code compression (4.000 bits).

## 6. What a box probe would need (not run; for Yannic to approve)

- **Kernel:** a variant of the current board kernel (hard5 builds) with the W6 plane-split scale layout written by prepare(), the real unpack (SHF / LOP3 / IMAD with constant 0x7B007B00), and no LUT.
- **Correctness:** outputs must be **bitwise identical** to the raw kernel on generated weights at all 6 shapes (the scale values are identical).
- **Static checks:** SASS registers and spills, and the extra-op count per k256 step.
- **Measurement:** paired, interleaved A/B, ≥5 blocks, at bs 1/8/16/32/128 (256 optional). Run in both full and loads-only (wonly) modes to read the conversion.
- **Pre-registered rule:** ship only if full ≤ 0.985 at ≥2 shapes and no shape > 1.003. Otherwise close R-SCALE6.
- **Cost:** about 1 box job, plus about half a day of kernel work to touch every build's dequant.

## 7. Reproduce

```
.venv/bin/python dev/research/tools/scale_code_compression.py --experts 256 --code-experts 32
```

This takes about 4 min on 16 cores and peaks at about 6 GB RAM.
