## Puzzle S1

FINAL S1a = 96
FINAL S1b = 0.7273
FINAL S1c = 17.45
FINAL S1d = 1.375
FINAL S1e = 9.892
FINAL S1f = 7.194
FINAL S1g = 2.698
FINAL S1h = 0.06672

- CTAs: \(2304/24=96\); waves: \(96/132=0.7273\).
- Perfectly spread rows per SM: \(2304/132=17.4545\). Today’s busy-SM rows divided by this: \(24/17.4545=1.375\).
- Since \(30\ \text{GB/s}=0.03\ \text{MB/µs}\):
  \[
  t_{96}=\frac{28.49/96}{0.03}=9.89236\ \text{µs},\qquad
  t_{132}=\frac{28.49/132}{0.03}=7.19444\ \text{µs}.
  \]
- Predicted saving: \(9.89236-7.19444=2.69792\ \text{µs}\).
- Measured saving: \(10.21-10.03=0.18\ \text{µs}\); ratio: \(0.18/2.69792=0.0667181\).

Uncertainty: the 30 GB/s per-SM rate is approximate; no measurement uncertainty intervals were supplied.

## Puzzle S2

FINAL S2a = 1.422
FINAL S2b = 1.319
FINAL S2c = 2.203
FINAL S2d = 2.218
FINAL S2e = 0.8066
FINAL S2f = 1.222

- Asymptote floor: \(6.33/4.45=1.42247\ \text{µs}\); peak floor: \(6.33/4.8=1.31875\ \text{µs}\).
- The bracketing curve times are:
  \[
  t_4=\frac{4}{2.45}=1.63265\ \text{µs},\qquad
  t_{12.6}=\frac{12.6}{3.37}=3.73932\ \text{µs}.
  \]
- Linearly interpolating time:
  \[
  t(S)=t_4+\frac{S-4}{12.6-4}(t_{12.6}-t_4).
  \]
  This gives \(t(6.33)=2.20341\ \text{µs}\) and \(t(6.39)=2.21811\ \text{µs}\).
- Chain-time excesses: \(3.01-2.20341=0.806588\ \text{µs}\) and \(3.44-2.21811=1.22189\ \text{µs}\).

Uncertainty: the curve floors depend on the specified linear-in-time interpolation; no measurement uncertainty intervals were supplied.

## Puzzle S3

FINAL S3a = 0.7724
FINAL S3b = 1.081
FINAL S3c = 32.92
FINAL S3d = 1.458

- Total measured bytes in flight:
  \[
  B=132\times16\times1024=2{,}162{,}688\ \text{B}.
  \]
- Using latency \(L=B/\text{bandwidth}\):
  \[
  L_{2.8}=\frac{2{,}162{,}688}{2.8\times10^{12}}\times10^6
  =0.772389\ \text{µs},
  \]
  \[
  L_{2.0}=\frac{2{,}162{,}688}{2.0\times10^{12}}\times10^6
  =1.081344\ \text{µs}.
  \]
- Required in-flight bytes per SM at 4.45 TB/s and 1.0 µs:
  \[
  \frac{4.45\times10^{12}\times10^{-6}}{132}
  =33{,}712.12\ \text{B}
  =32.92199\ \text{KB}.
  \]
- Unpooler bytes per CTA:
  \[
  \frac{1024\times4096\times1.5}{128}=49{,}152\ \text{B}.
  \]
  Dividing by the required per-SM bytes gives \(49{,}152/33{,}712.12=1.45799\).

Uncertainty: these are inferred averages from the stated Little’s-law model; no measurement uncertainty intervals were supplied.

## Puzzle S4

FINAL S4a = 0.1783
FINAL S4b = 0.1493
FINAL S4c = 0.7280
FINAL S4d = 2.769

Define the weighted log sum
\[
F(s)=\sum_i w_i\ln\!\left(\frac{\text{span}_i}{\text{span}_i-s_i}\right),
\qquad \text{score gain}=\frac{100}{372}F.
\]

- For \(s_i=0.5\) on all four \(T\le8\) shapes, \(F=0.66343935\), giving
  \[
  \frac{100}{372}(0.66343935)=0.1783439.
  \]
- For a 1.0 µs saving on d1s only:
  \[
  \frac{100}{372}\times46\ln\!\left(\frac{83.3}{82.3}\right)
  =0.1493447.
  \]
- For an equal saving \(s\), the 0.26% target requires \(F(s)=0.26\times372/100=0.9672\). Solving the four-shape equation gives \(s\approx0.7280268\ \text{µs}\).
- The 1.0% target requires \(F(s)=3.72\), giving \(s\approx2.768921\ \text{µs}\).

Uncertainty: only rounding and root-solving precision affect these results; no input uncertainty intervals were supplied.

## Puzzle S5

FINAL S5a = 3.264
FINAL S5b = 3.479
FINAL S5c = 6.202
FINAL S5d = 0.01900
FINAL S5e = 0.03000

Since \(1\ \text{MB/µs}=1\ \text{TB/s}\):

- Cold effective rate: \(12.63/3.87=3.263566\ \text{TB/s}\).
- L2-preloaded effective rate: \(12.63/3.63=3.479339\ \text{TB/s}\).
- Time saved: \(3.87-3.63=0.24\ \text{µs}\), so
  \[
  100\times\frac{0.24}{3.87}=6.201550\%.
  \]
- Per preloaded MB:
  \[
  \text{o: }\frac{0.24}{12.63}=0.01900238\ \text{µs/MB},\qquad
  \text{pr: }\frac{0.48}{16}=0.03\ \text{µs/MB}.
  \]

Uncertainty: the per-MB comparison uses the stated preload sizes and total measured times; no measurement uncertainty intervals were supplied.

## Puzzle S6

FINAL S6a = 2.605
FINAL S6b = 2.345
FINAL S6c = 4.819
FINAL S6d = 5.855
FINAL S6e = 11.71

- Numerically evaluating the standard-normal order-statistic integral gives
  \[
  E[\max_{132}]=132\int_{-\infty}^{\infty}x\Phi(x)^{131}\phi(x)\,dx
  \approx2.60528.
  \]
- For \(\sigma=0.9\ \text{µs}\), the expected max–median gap is
  \[
  0.9\times2.60528=2.34475\ \text{µs}.
  \]
  The measured spread divided by this gap is \(11.3/2.34475=4.81928\).
- For the work-stealing model:
  \[
  O(c)=\frac{34.281}{c}+c,\qquad
  O'(c)=1-\frac{34.281}{c^2}.
  \]
  Thus \(c_*=\sqrt{34.281}=5.854998\ \text{µs}\), and
  \[
  O(c_*)=2\sqrt{34.281}=11.709996\ \text{µs}.
  \]

Uncertainty: S6a–c rely on the independent-normal model and numerical order-statistic evaluation; no input uncertainty intervals were supplied.

## Puzzle S7

FINAL S7a = 2.800
FINAL S7b = 3.700
FINAL S7c = 34.73
FINAL S7d = 1.730
FINAL S7e = 0.2595

- K8’s post-K7 execution time is its full duration minus the overlapped portion:
  \[
  \text{d1: }4.53-1.73=2.80\ \text{µs},\qquad
  \text{v1: }4.74-1.04=3.70\ \text{µs}.
  \]
- Without overlap at d1, K8 would end at \(30.2+4.53=34.73\ \text{µs}\).
- With overlap, K8 starts at \(30.2-1.73=28.47\ \text{µs}\) and ends at \(28.47+4.53=33.00\ \text{µs}\). Thus the saving is \(34.73-33.00=1.73\ \text{µs}\).
- Applying this saving to d1s only:
  \[
  \frac{100\times46}{372}\ln\!\left(\frac{83.3}{83.3-1.73}\right)
  =0.2595167.
  \]

Uncertainty: the no-overlap comparison assumes K8’s 4.53 µs duration is unchanged; no measurement uncertainty intervals were supplied.

