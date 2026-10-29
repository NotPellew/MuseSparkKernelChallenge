## Puzzle S1

FINAL S1a = 96
FINAL S1b = 0.7273
FINAL S1c = 17.45
FINAL S1d = 1.375
FINAL S1e = 9.892
FINAL S1f = 7.194
FINAL S1g = 2.698
FINAL S1h = 0.06672

Working:
- CTAs = 2304 / 24 = 96; waves = 96/132 = 0.72727.
- Perfect spread: 2304/132 = 17.4545 rows/SM. Today's busy-SM share = 24 rows, ratio 24/17.4545 = 1.375.
- Bytes/CTA today = 28.49/96 = 0.296771 MB → 296 771 B / 30e9 B/s = 9.8924 µs.
- Spread version: 28.49/132 = 215 833 B → 7.1944 µs. Predicted saving 9.8924 − 7.1944 = 2.6979 µs.
- Measured saving 10.21 − 10.03 = 0.18 µs → 0.18/2.6979 = 0.06672 (the per-SM-share model over-predicts ~15×; the real kernel is not 96 serialised 30 GB/s streams).

Uncertainty: S1e/f assume the 30 GB/s per-SM figure holds and that bytes split exactly with CTAs; the proxy measurement (S1h ≈ 0.07) shows that assumption is the weak link.

## Puzzle S2

FINAL S2a = 1.422
FINAL S2b = 1.3188
FINAL S2c = 2.203
FINAL S2d = 2.218
FINAL S2e = 0.8067
FINAL S2f = 1.222

Working:
- Asymptote: 6.33e6/4.45e12 = 1.4225 µs. Peak: 6.33e6/4.8e12 = 1.3188 µs.
- Curve nodes: t(4 MB) = 4/2.45 = 1.6327 µs; t(12.6 MB) = 12.6/3.37 = 3.7389 µs. Slope = (3.7389 − 1.6327)/8.6 = 0.24491 µs/MB.
- 6.33 MB: 1.6327 + 2.33×0.24491 = 2.2033 µs. 6.39 MB: 1.6327 + 2.39×0.24491 = 2.2180 µs.
- d1s gap: 3.01 − 2.2033 = 0.8067 µs. v1s gap: 3.44 − 2.2180 = 1.222 µs.

Uncertainty: the curve floor is a lone-kernel number; part of the residual is launch/tail and the L2 hit on the last few MB, so S2e/f are upper bounds on the true memory-side inefficiency.

## Puzzle S3

FINAL S3a = 0.0007724
FINAL S3b = 0.001081
FINAL S3c = 32.92
FINAL S3d = 1.458

Working:
- In flight = 132 × 16 KB = 132 × 16 384 = 2 162 688 B.
- 2.8 TB/s: L = 2 162 688/2.8e12 = 7.724e-10 s = 0.0007724 µs. 2.0 TB/s: 1.0813e-9 s = 0.001081 µs.
- 4.45 TB/s × 1.0 µs = 4.45 MB total; per SM = 4.45e6/132 = 33 712 B = 32.92 KB.
- Unpooler per CTA = 1024×4096×1.5/128 = 6 291 456/128 = 49 152 B → 49 152/33 712 = 1.458.

Uncertainty: "bytes in flight" is only a proxy for outstanding DRAM requests (TLB, sector granularity and occupancy all matter), so S3a/b are effective latencies, not hardware latency.

## Puzzle S4

FINAL S4a = 0.1783
FINAL S4b = 0.1493
FINAL S4c = 0.7281
FINAL S4d = 2.769

Working (gain = 100/372 × Σ w·ln(span/(span−s)), using 100/372 = 0.268817):
- s = 0.5 on all four: 46·ln(83.3/82.8)=0.27694; 16·ln(89/88.5)=0.09014; 46·ln(104.7/104.2)=0.22020; 16·ln(105.3/104.8)=0.07617. Σ = 0.66345 → 0.17835 %.
- s = 1.0 on d1s: 46·ln(83.3/82.3) = 46×0.0120775 = 0.55556 → 0.14934 %.
- Need Σ = 0.26×3.72 = 0.9672. First order Σ w/span = 1.32329; solving 1.32329s + ½s²Σw/span² = 0.9672 (Σw/span²=0.014290) gives s = 0.7281.
- Need Σ = 3.72. With third order (Σw/span³=1.561e-4) s = 2.769 (check: Σ = 3.71993 → 0.99998 %).

Uncertainty: the log formula is exact given spans and weights; the only sensitivity is that a fixed µs saving is worth more on short-span shapes (d1s dominates both sums).

## Puzzle S5

FINAL S5a = 3.264
FINAL S5b = 3.479
FINAL S5c = 6.202
FINAL S5d = 0.01900
FINAL S5e = 0.03000

Working:
- Cold: 12.63e6/3.87e-6 = 3.2636e12 B/s. L2: 12.63e6/3.63e-6 = 3.4793e12 B/s.
- Saved 3.87 − 3.63 = 0.24 µs → 0.24/3.87 = 6.202 %.
- Per MB: 0.24/12.63 = 0.01900 µs/MB for o; 0.48/16 = 0.03000 µs/MB for pr.

Uncertainty: o at 3.26 TB/s already sits near the 4 MB curve node's efficiency, so it is mostly latency-limited; the preload gain may not scale linearly past the sizes tested.

## Puzzle S6

FINAL S6a = 2.466
FINAL S6b = 2.220
FINAL S6c = 5.091
FINAL S6d = 5.855
FINAL S6e = 11.71

Working:
- n = 132: √(2 ln 132) = √9.7656 = 3.1250; (ln ln 132 + ln 4π)/(2√(2 ln 132)) = (1.5857+2.5310)/6.2500 = 0.6587 → E[max] = 2.4663 σ.
- S6b = 0.9 × 2.4663 = 2.220 µs. S6c = 11.3/2.220 = 5.091.
- Overhead(c) = 34.281/c + c → c* = √(87.9×0.39) = √34.281 = 5.855 µs; minimum = 2c* = 11.71 µs.

Uncertainty: 2.4663 is the standard asymptotic (Gumbel) value; the exact expectation for n = 132 is ≈2.60 σ (→ S6b ≈ 2.34, S6c ≈ 4.82), so the spread ratio is 4.8–5.1 either way — roughly 5× larger than Gaussian, i.e. the real tail is heavier.

## Puzzle S7

FINAL S7a = 2.80
FINAL S7b = 3.70
FINAL S7c = 34.73
FINAL S7d = 1.73
FINAL S7e = 0.2595

Working:
- d1: K8 spans 28.47 → 33.00 µs, so 4.53 − 1.73 = 2.80 µs after K7's end. v1: 4.74 − 1.04 = 3.70 µs.
- No overlap: K8 = 30.2 + 4.53 = 34.73 µs; with overlap it ends at 33.00 → saving 1.73 µs (= the start advance).
- d1s gain from 1.73 µs: (100/372)×46×ln(83.3/81.57) = 0.268817×46×0.0209875 = 0.2595 %.

Uncertainty: the saving equals the overlap only because K8's duration is taken as fixed; if overlap also slows K8 (bandwidth sharing), the realised S7d would be smaller than 1.73 µs.
