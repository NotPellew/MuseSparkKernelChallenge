# sk2 small-M register-sourced WGMMA (Astra survey #2, MERGED B2): desk bound (Opus #1, 2026-10-29 08:20 UTC)

Board: problems/decode_layer/np2rr_v2b/cand_v2bw4.py md5 7e60888d. No build (bound below the +0.5 % decode bar).

## sk2 today (source, v2bw4 l.10423-10431)

- Swapped operands with `mma.sync m16n8k16`:
  - A = the x tile (16 tokens × 16 k), ldmatrix'd from a TMA-loaded 128B-swizzled smem tile;
  - B = 8 weight rows × 16 k, from the TMA-staged 12-bit stream in the smem ring, decoded into registers (separate COMP decode warps, `NSTAGE` 4–6).
- Each CTA owns R rows over the whole K, so there is no cross-CTA reduction.
- qkv: 24 rows per CTA → 96 CTAs; pooler / unpooler 128 CTAs; o 256 CTAs (2 per SM).

## Per projection at T ≤ 32 (µs MEASURED np2b 0235 incr; single-kernel DRAM curve MEASURED 0245: 4 / 12.6 / 28.5 / 61 MB → 2.45 / 3.37 / 3.79 / 4.10 TB/s; 4.45 TB/s ceiling)

| projection | bytes (12-bit) | µs today | 4.45 TB/s floor | single-kernel curve | over the curve |
|---|---|---|---|---|---|
| qkv (96 CTAs) | 28.5 MB | 10.0–11.4 | 6.4 | 7.5 | 2.5–3.9 |
| o (256 CTAs) | 12.6 MB | 3.8–4.8 | 2.8 | 3.7 | 0.1–1.0 |
| pooler (128) | 53–61 MB | 14.1–16.7 (v2bw4 fuses the router: +1–4) | 11.9–13.7 | 13.0–14.9 | 0.1–1.8 |
| unpooler T 1 / 8 | 6.3 MB | 3.0 | 1.4 | ~2.3 | ~0.7 |
| unpooler T 16 / 32 | 52.6 MB | 13.3–13.8 | 11.8 | ~13.0 | 0.3–0.8 |

## Where the time goes (MEASURED experiments on these exact kernels, dev/kb/decode_layer.md)

- **Not consumer issue.**
  - D-RF-QKSW (0395): 8 consumer warps, or 2–3 CTAs per SM (cluster K-split), made qkv SLOWER at every T ≤ 32 (−0.65 … −2.21 %).
  - Tensor pipe 0.4–1.0 % busy (0235 ncu).
- **Not SM count.** D-RF-QKSK (0414): 96 → 132 CTAs left qkv at ~10 µs (10.21 → 10.03, 10.14 → 10.34, 11.36 → 12.11, 10.05 → 9.89).
- **Not DRAM bytes.** D-RF-PP (0375): o with its whole stream already in L2 went 3.87 → 3.63 µs only.
- **So:** each projection is ≈ the single-kernel stream curve for its size (ramp and tail of a lone kernel) plus a fixed ~1–2.5 µs (launch, first-stage latency, epilogue). qkv's ~2.5 µs over the curve is that fixed part, not the consumer.

## Bound for an RS-wgmma consumer (ESTIMATED)

- **What it changes:**
  - It removes the per-k16 x ldmatrix and halves MMA instructions (m64nNk16 covers 64 weight rows per warpgroup).
  - The 12-bit → BF16 decode count per weight is the same (decode straight into A fragments instead of B).
  - It needs a new prepare-time fragment layout, more live registers across async MMA, and must keep the four load-bearing sk2 fences.
- **What it can recover:** at most the consumer-caused part of the over-curve column. The experiments above say that part is small.
- **Numbers:**
  - Optimistic: o ≤ 0.5, pooler ≤ 1, unpooler ≤ 0.5, qkv ≤ 0.5 µs → ≤ ~2.5 µs per T ≤ 32 shape.
  - Central: ~0.3–0.8 µs per shape.
  - T ≥ 128 shapes run cuBLASLt (gemm_largeT), not sk2: 0.
- **Decode score (8 of 12 shapes at T ≤ 32; spans 80–310 µs):** central ≈ +0.15–0.4 %, optimistic ≤ +0.8 %.
  - This is below / borderline the +0.5 % build bar, with high build risk (fragment re-pack, register liveness, sk2f router fusion, fences).
- **Astra's 0.5–2 µs per CALL (≈ 2–8 µs per shape) is CLAIMED.** It conflicts with D-RF-QKSW / QKSK / PP.

**Recommendation:** do not build. If anything, the lever left in sk2 at T ≤ 32 is the fixed ~1–2.5 µs per call: launch + first weight-stage latency + epilogue. That is a PDL / prologue problem, already worked through in D-RF-PF2 / PDLKV / PP (all lost); not a consumer rewrite.
