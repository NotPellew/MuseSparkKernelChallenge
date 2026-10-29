## Puzzle S1

FINAL S1a = 96
FINAL S1b = 0.7273
FINAL S1c = 17.45
FINAL S1d = 1.375
FINAL S1e = 9.892
FINAL S1f = 7.194
FINAL S1g = 2.698
FINAL S1h = 0.06672

2304 rows / 24 rows per CTA = 96 CTAs, one per SM, so 96 of 132 SMs are busy. Waves = 96/132 = 8/11 = 0.727272… Even spread is 2304/132 = 192/11 = 17.4545… rows per SM. Today’s busy SM holds 24 rows, and 24 / (192/11) = 1.375.

Bytes per CTA today = 28.49×10^6 / 96. At 30×10^9 B/s that is 28.49/2.88 = 9.892361 µs, which is the kernel time with one CTA resident per busy SM. Spread over 132 SMs: 28.49/3.96 = 7.194444 µs. Predicted saving = 28.49 × (1/2.88 − 1/3.96) = 28.49 × 25/264 = 2.697917 µs.

Measured saving = 10.21 − 10.03 = 0.18 µs. Ratio = 0.18 / 2.697917 = 0.066718.

Uncertainty: 30 GB/s is given as “about”, and the measured saving is only about 6.7% of this bytes/bandwidth model, so the real qkv time is mostly not this per-SM stream.

## Puzzle S2

FINAL S2a = 1.422
FINAL S2b = 1.319
FINAL S2c = 2.203
FINAL S2d = 2.218
FINAL S2e = 0.8067
FINAL S2f = 1.222

Time in µs is MB / (TB/s). T = 1 at the asymptote is 6.33 / 4.45 = 1.42247 µs. At the 4.8 TB/s peak it is 6.33 / 4.8 = 1.31875 µs.

The curve floor uses the neighboring points 4 MB at 2.45 TB/s and 12.6 MB at 3.37 TB/s. Their lone times are 4 / 2.45 = 1.632653 µs and 12.6 / 3.37 = 3.738872 µs. Linear interpolation in time:

- T = 1, fraction (6.33 − 4) / 8.6 = 2.33 / 8.6, floor = 2.20329 µs.
- T = 8, fraction (6.39 − 4) / 8.6 = 2.39 / 8.6, floor = 2.21799 µs.

Residuals use the unrounded floors: 3.01 − 2.20329 = 0.80671 µs at d1s, and 3.44 − 2.21799 = 1.22201 µs at v1s.

Uncertainty: the curve is sampled only at 4 MB and 12.6 MB, and the chain times are end-to-end gaps rather than cold single-kernel runs, so S2e and S2f mix extra work with interpolation error.

## Puzzle S3

FINAL S3a = 0.7724
FINAL S3b = 1.081
FINAL S3c = 32.92
FINAL S3d = 1.458

132 CTAs × 16 × 1024 B = 2,162,688 B in flight. Latency is that divided by bandwidth: 2,162,688 / 2.8×10^6 = 0.772389 µs at 2.8 TB/s, and 2,162,688 / 2.0×10^6 = 1.081344 µs at 2.0 TB/s.

At 4.45 TB/s and 1.0 µs the chip needs 4.45×10^6 B in flight. Per SM that is 4,450,000 / 132 = 33,712.12 B = 32.9220 KB.

Each unpooler CTA gets 1024 × 4096 × 1.5 / 128 = 49,152 B. 49,152 / 33,712.12 = 1.45799.

Uncertainty: 16 KB and the 2.0–2.8 TB/s band are coarse measurements, and 1.0 µs is an assumed latency, so S3c and S3d scale directly with that assumption.

## Puzzle S4

FINAL S4a = 0.1783
FINAL S4b = 0.1493
FINAL S4c = 0.7280
FINAL S4d = 2.769

Score gain is `100 * Σ (w_i / 372) * ln(span_i / (span_i − s_i))`. The T ≤ 8 shapes are d1s (46, 83.3), d1f (16, 89.0), v1s (46, 104.7), and v1f (16, 105.3).

For a 0.5 µs save, the four logs are 0.006020488, 0.005633817, 0.004786988, and 0.004759647. Weighted by w and by 100/372, the gain is 0.178344. For 1.0 µs on d1s only, ln(83.3/82.3) = 0.012077441, and 46 × that × 100/372 = 0.149345.

An equal save s on all four shapes reaches 0.26 when Σ w ln = 0.9672, and 1.0 when Σ w ln = 3.72. Solving with the log series and one Newton step gives s = 0.728027 and s = 2.768921.

Uncertainty: the logs are carried past the fourth digit, but the spans are given only to 0.1 µs, so the last digit of S4c and S4d can move if a span is off by a few hundredths.

## Puzzle S5

FINAL S5a = 3.264
FINAL S5b = 3.479
FINAL S5c = 6.202
FINAL S5d = 0.01900
FINAL S5e = 0.03000

Effective rate in TB/s is MB / µs. Cold: 12.63 / 3.87 = 3.26357 TB/s. With the stream in L2: 12.63 / 3.63 = 3.47934 TB/s.

Time saved is 3.87 − 3.63 = 0.24 µs, which is 100 × 0.24 / 3.87 = 6.20155% of the cold time. Per MB preloaded, o saves 0.24 / 12.63 = 0.019002 µs/MB, and pr saves 0.48 / 16 = 0.03 µs/MB.

Uncertainty: 3.87 µs and 3.63 µs are given to 0.01 µs, so the 0.24 µs gap is coarse, and these rates fold any non-transfer work into the 12.63 MB.

## Puzzle S6

FINAL S6a = 2.605
FINAL S6b = 2.345
FINAL S6c = 4.819
FINAL S6d = 5.855
FINAL S6e = 11.71

For 132 i.i.d. standard normals the lower tail of the maximum is negligible, so the expectation is \(\int_0^\infty \bigl(1-\Phi(x)^{132}\bigr)\,dx\). The integrand was evaluated from the Mills continued fraction and integrated with Simpson’s rule (step 0.2, checked at step 0.1 on the steep part). That gives 2.60522. Scaling by \(\sigma=0.9\) gives \(0.9\times 2.60522=2.34470\), and \(11.3/2.34470=4.8194\).

Overhead \(f(c)=87.9\times 0.39/c+c\) has \(f'(c)=0\) at \(c^2=34.281\), so \(c=\sqrt{34.281}=5.85500\). There \(87.9\times 0.39/c=c\), and the minimum value is \(2c=11.7100\).

Uncertainty: S6a is a numerical integral, stable to about 0.001; S6d treats the chunk size as continuous, so it need not divide 87.9 µs.

## Puzzle S7

FINAL S7a = 2.800
FINAL S7b = 3.700
FINAL S7c = 34.73
FINAL S7d = 1.730
FINAL S7e = 0.2595

At d1, K8’s 4.53 µs run starts 1.73 µs before K7 ends, so it continues 4.53 − 1.73 = 2.80 µs past that end. At v1 the same difference is 4.74 − 1.04 = 3.70 µs.

K7 ends at 30.2 µs from its own start. With no overlap, K8 would start then and end at 30.2 + 4.53 = 34.73 µs. The actual d1 end is 30.2 − 1.73 + 4.53 = 33.00 µs, so the overlap saves 1.73 µs.

On d1s only (w = 46, span = 83.3):

\[
100 \times \frac{46}{372} \times \ln\frac{83.3}{81.57} = 0.259517
\]

Uncertainty: 1.73 µs and 4.53 µs are given to 0.01 µs, while 30.2 µs is given to 0.1 µs, so the last digit of S7c is coarser than the others.

