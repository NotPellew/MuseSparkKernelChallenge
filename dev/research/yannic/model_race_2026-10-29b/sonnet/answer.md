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
- CTAs = 2304 / 24 = 96, and 96 / 132 = 0.7273 waves.
- Perfect spread gives 2304 / 132 = 17.45 rows per SM, so 24 / 17.45 = 1.375.
- Today each CTA streams 28.49 MB / 96 = 296.8 KB, which takes 296.8 KB / 30 GB/s = 9.892 µs.
- Spread over 132 SMs, each streams 215.8 KB, which takes 7.194 µs.
- Predicted saving = 9.892 − 7.194 = 2.698 µs. The measured saving is 10.21 − 10.03 = 0.18 µs, and 0.18 / 2.698 = 0.0667.

Uncertainty: the 30 GB/s per SM figure is taken as given. The measured saving is only about 7 % of the prediction, so the per-SM-rate model is clearly not the binding limit.

## Puzzle S2
FINAL S2a = 1.423
FINAL S2b = 1.319
FINAL S2c = 2.203
FINAL S2d = 2.218
FINAL S2e = 0.8067
FINAL S2f = 1.222

Working:
- 6.33 / 4.45 = 1.4225 µs at the asymptote, and 6.33 / 4.8 = 1.3188 µs at peak.
- The curve neighbours are 4 MB (1.6327 µs) and 12.6 MB (3.7389 µs), a difference of 2.1062 µs.
- T=1: the fraction is (6.33 − 4) / 8.6 = 0.2709, so t = 1.6327 + 0.2709 × 2.1062 = 2.2033 µs.
- T=8: the fraction is 2.39 / 8.6 = 0.2779, so t = 1.6327 + 0.2779 × 2.1062 = 2.2180 µs.
- The chain-time residuals are 3.01 − 2.2033 = 0.8067 µs and 3.44 − 2.2180 = 1.2220 µs.

Uncertainty: linear-in-time interpolation across a wide size gap is only approximate.

## Puzzle S3
FINAL S3a = 0.7724
FINAL S3b = 1.081
FINAL S3c = 32.92
FINAL S3d = 1.458

Working:
- In flight in total: 132 × 16 KB = 2,162,688 B. Latency = 2.1627 MB / 2.8 TB/s = 0.7724 µs, or 1.081 µs at 2.0 TB/s.
- Needed in flight: 4.45 TB/s × 1 µs = 4.45 MB. Per SM that is 33,712 B = 32.92 KB.
- Per unpooler CTA: 1024 × 4096 × 1.5 / 128 = 49,152 B. Then 49,152 / 33,712 = 1.458.

Uncertainty: this treats "KB" as 1024 B, as the rules say, and the 1.0 µs latency is an assumption given in the puzzle.

## Puzzle S4
FINAL S4a = 0.1783
FINAL S4b = 0.1493
FINAL S4c = 0.7280
FINAL S4d = 2.769

Working:
- S4a, per-shape weighted logs for a 0.5 µs saving: d1s 46 × 0.0060205 = 0.27694; d1f 16 × 0.0056338 = 0.09014; v1s 46 × 0.0047869 = 0.22020; v1f 16 × 0.0047596 = 0.07615. The sum is 0.66343, and 100 × 0.66343 / 372 = 0.1783 %.
- S4b: 46 × ln(83.3 / 82.3) = 46 × 0.012078 = 0.55557, and 100 × 0.55557 / 372 = 0.1493 %.
- S4c: the series is f(s) = 1.32329 s + 0.007144 s² + 5.2e-5 s³. Setting f = 0.26 × 3.72 = 0.9672 gives s = 0.7280 µs.
- S4d: f must equal 3.72. At s = 2.75 the sum is 3.6942, the slope there is 1.3638, and Newton's step gives s = 2.769 µs.

Uncertainty: low. This is closed-form arithmetic, checked against the S4a value.

## Puzzle S5
FINAL S5a = 3.264
FINAL S5b = 3.479
FINAL S5c = 6.202
FINAL S5d = 0.01900
FINAL S5e = 0.03000

Working:
- Cold rate: 12.63 MB / 3.87 µs = 3.264 TB/s.
- Preloaded rate: 12.63 / 3.63 = 3.479 TB/s.
- Saving: 0.24 / 3.87 = 6.202 %.
- For o, 0.24 µs / 12.63 MB = 0.0190 µs/MB. For pr, 0.48 / 16 = 0.0300 µs/MB.

Uncertainty: low for the arithmetic. The L2 benefit differs per kernel, and the pr figure may include effects other than the preload.

## Puzzle S6
FINAL S6a = 2.604
FINAL S6b = 2.344
FINAL S6c = 4.822
FINAL S6d = 5.855
FINAL S6e = 11.71

Working:
- S6a: Blom's approximation gives Φ⁻¹(131.625 / 132.25) ≈ 2.595. It underestimates by about 0.01 at n = 100, where the exact value is 2.508 against Blom's 2.498. Interpolating the tabulated values in ln n between n = 100 (2.508) and n = 200 (2.746) gives about 2.603. I take 2.604.
- S6b: 0.9 × 2.604 = 2.344 µs.
- S6c: 11.3 / 2.344 = 4.82, so the measured spread is about 4.8 times what independent normal finish times would give.
- S6d: the overhead is minimised where 87.9 × 0.39 / c = c, so c = √34.281 = 5.855 µs.
- S6e: the minimum overhead is 2c = 11.71 µs.

Uncertainty: S6a is recalled or approximated rather than computed exactly. It is good to about ±0.005, so S6b and S6c carry the same error in the last digit.

## Puzzle S7
FINAL S7a = 2.80
FINAL S7b = 3.70
FINAL S7c = 34.73
FINAL S7d = 1.73
FINAL S7e = 0.2595

Working:
- K8 runs past K7's end for 4.53 − 1.73 = 2.80 µs at d1, and 4.74 − 1.04 = 3.70 µs at v1.
- Without overlap K8 starts at 30.2 and ends at 30.2 + 4.53 = 34.73 µs. With overlap it ends at 33.00 µs.
- The overlap therefore saves 1.73 µs.
- Score gain: 46 × ln(83.3 / 81.57) = 46 × 0.020987 = 0.96540, and 100 × 0.96540 / 372 = 0.2595 %.

Uncertainty: this assumes K8's duration is unchanged by the overlap. If K8 runs slower while sharing the GPU with K7, the saving is smaller.
