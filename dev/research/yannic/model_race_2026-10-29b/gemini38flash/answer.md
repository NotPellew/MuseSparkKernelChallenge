## Puzzle S1

FINAL S1a = 96
FINAL S1b = 0.7273
FINAL S1c = 17.45
FINAL S1d = 1.375
FINAL S1e = 9.892
FINAL S1f = 7.194
FINAL S1g = 2.698
FINAL S1h = 0.06672

### Working
- **S1a**: Total rows = 2304, with 24 rows per CTA:
  $$\text{CTAs} = \frac{2304}{24} = 96$$
- **S1b**: Waves on 132 SMs:
  $$\text{waves} = \frac{96}{132} = \frac{8}{11} \approx 0.72727 \to 0.7273$$
- **S1c**: Rows per SM if evenly distributed across 132 SMs:
  $$\frac{2304}{132} = \frac{192}{11} \approx 17.4545 \to 17.45$$
- **S1d**: Ratio of today's rows per busy SM (24) to S1c:
  $$\frac{24}{192/11} = \frac{132}{96} = 1.375$$
- **S1e**: Total weights = $28.49\text{ MB} = 28.49 \times 10^6\text{ B}$. With 96 CTAs, bytes per CTA is $\frac{28.49 \times 10^6}{96}\text{ B}$. At $30\text{ GB/s} = 30 \times 10^9\text{ B/s}$:
  $$t = \frac{28.49 \times 10^6 / 96}{30 \times 10^9}\text{ s} = \frac{28490}{2880}\text{ µs} \approx 9.89236\text{ µs} \to 9.892$$
- **S1f**: With bytes spread over 132 SMs:
  $$t = \frac{28.49 \times 10^6 / 132}{30 \times 10^9}\text{ s} = \frac{28490}{3960}\text{ µs} \approx 7.19444\text{ µs} \to 7.194$$
- **S1g**: Predicted saving:
  $$\text{S1e} - \text{S1f} = 9.89236 - 7.19444 = 2.69792\text{ µs} \to 2.698$$
- **S1h**: Measured saving $= 10.21 - 10.03 = 0.18\text{ µs}$. Ratio:
  $$\frac{0.18}{2.69792} \approx 0.066718 \to 0.06672$$

*Uncertainty:* The per-SM bandwidth is an approximate empirical figure ("about 30 GB/s"), introducing ~1–2% systematic uncertainty into the modeled time scale.

---

## Puzzle S2

FINAL S2a = 1.422
FINAL S2b = 1.319
FINAL S2c = 2.203
FINAL S2d = 2.218
FINAL S2e = 0.8067
FINAL S2f = 1.222

### Working
Note on units: $\frac{1\text{ MB}}{1\text{ TB/s}} = \frac{10^6\text{ B}}{10^{12}\text{ B/s}} = 10^{-6}\text{ s} = 1\text{ µs}$.
- **S2a**: $T=1$ reads $6.33\text{ MB}$. At asymptote $4.45\text{ TB/s}$:
  $$t = \frac{6.33}{4.45} \approx 1.42247\text{ µs} \to 1.422$$
- **S2b**: At peak $4.8\text{ TB/s}$:
  $$t = \frac{6.33}{4.8} = 1.31875\text{ µs} \to 1.319$$
- **S2c**: $S = 6.33\text{ MB}$ lies between $S_1 = 4\text{ MB}$ ($2.45\text{ TB/s}$) and $S_2 = 12.6\text{ MB}$ ($3.37\text{ TB/s}$).
  $$t_1 = \frac{4}{2.45} = \frac{80}{49} \approx 1.632653\text{ µs}, \quad t_2 = \frac{12.6}{3.37} = \frac{1260}{337} \approx 3.738872\text{ µs}$$
  Interpolating linearly in time with fraction $f = \frac{6.33 - 4}{12.6 - 4} = \frac{2.33}{8.6} \approx 0.2709302$:
  $$t(6.33) = t_1 + f(t_2 - t_1) = 1.632653 + 0.2709302 \times 2.106219 \approx 2.20329\text{ µs} \to 2.203$$
- **S2d**: For $T=8$, $S = 6.39\text{ MB}$. Fraction $f = \frac{6.39 - 4}{8.6} = \frac{2.39}{8.6} \approx 0.2779070$:
  $$t(6.39) = 1.632653 + 0.2779070 \times 2.106219 \approx 2.21799\text{ µs} \to 2.218$$
- **S2e**: Measured $d1s$ chain time $= 3.01\text{ µs}$:
  $$3.01 - 2.20329 \approx 0.80671\text{ µs} \to 0.8067$$
- **S2f**: Measured $v1s$ chain time $= 3.44\text{ µs}$:
  $$3.44 - 2.21799 \approx 1.22201\text{ µs} \to 1.222$$

*Uncertainty:* Measured chain times have measurement precision of $\pm 0.005\text{ µs}$, and linear-in-time interpolation is an empirical approximation for cold L2 DRAM curves.

---

## Puzzle S3

FINAL S3a = 0.7724
FINAL S3b = 1.081
FINAL S3c = 32.92
FINAL S3d = 1.458

### Working
- **S3a**: Total bytes in flight for 132 CTAs at $16\text{ KB} = 16 \times 1024\text{ B}$ each:
  $$\text{bytes} = 132 \times 16 \times 1024 = 2{,}162{,}688\text{ B} = 2.162688\text{ MB}$$
  At $2.8\text{ TB/s}$:
  $$\text{latency} = \frac{2.162688\text{ MB}}{2.8\text{ TB/s}} = \frac{2.162688}{2.8}\text{ µs} \approx 0.772389\text{ µs} \to 0.7724$$
- **S3b**: At $2.0\text{ TB/s}$:
  $$\text{latency} = \frac{2.162688}{2.0}\text{ µs} = 1.081344\text{ µs} \to 1.081$$
- **S3c**: To sustain $4.45\text{ TB/s}$ with $1.0\text{ µs}$ latency, total bytes in flight:
  $$\text{total bytes} = 4.45 \times 10^{12}\text{ B/s} \times 1.0 \times 10^{-6}\text{ s} = 4{,}450{,}000\text{ B}$$
  Divided over 132 SMs:
  $$\text{bytes per SM} = \frac{4{,}450{,}000}{132} \approx 33{,}712.12\text{ B}$$
  In KB ($1\text{ KB} = 1024\text{ B}$):
  $$\frac{33{,}712.12}{1024} \approx 32.9220\text{ KB} \to 32.92$$
- **S3d**: Unpooler bytes per CTA:
  $$\frac{1024 \times 4096 \times 1.5\text{ B}}{128} = 8 \times 4096 \times 1.5 = 49{,}152\text{ B}$$
  Dividing by S3c's bytes per SM ($33{,}712.12\text{ B}$):
  $$\frac{49{,}152}{4{,}450{,}000 / 132} = \frac{6{,}488{,}064}{4{,}450{,}000} \approx 1.45799 \to 1.458$$

*Uncertainty:* Measured bandwidth variation ($2.0$–$2.8\text{ TB/s}$) reflects queuing and DRAM bank conflict variance across runs.

---

## Puzzle S4

FINAL S4a = 0.1783
FINAL S4b = 0.1493
FINAL S4c = 0.7280
FINAL S4d = 2.769

### Working
Formula: $\text{gain (\%)} = 100 \sum_i \frac{w_i}{372} \ln\left(\frac{\text{span}_i}{\text{span}_i - s_i}\right)$.
- **S4a**: $s = 0.5\text{ µs}$ on the four $T \le 8$ shapes:
  - $d1s$: $46 \ln(83.3 / 82.8) \approx 46 \times 0.00602042 = 0.276939$
  - $d1f$: $16 \ln(89.0 / 88.5) \approx 16 \times 0.00563376 = 0.090140$
  - $v1s$: $46 \ln(104.7 / 104.2) \approx 46 \times 0.00478695 = 0.220200$
  - $v1f$: $16 \ln(105.3 / 104.8) \approx 16 \times 0.00475961 = 0.076154$
  - Sum $= 0.663433$.
  $$\text{Gain} = \frac{100 \times 0.663433}{372} \approx 0.178342 \to 0.1783$$
- **S4b**: $s = 1.0\text{ µs}$ on $d1s$ only:
  $$\text{Gain} = \frac{100 \times 46}{372} \ln\left(\frac{83.3}{82.3}\right) \approx 12.36559 \times 0.01207745 \approx 0.149345 \to 0.1493$$
- **S4c**: Equal saving $s$ on all four shapes for $0.26\%$ gain. Expanding $\sum \frac{w_i}{372} \ln\left(\frac{\text{span}_i}{\text{span}_i - s}\right) \approx \frac{s}{372}\sum \frac{w_i}{\text{span}_i} + \frac{s^2}{744}\sum \frac{w_i}{\text{span}_i^2}$:
  $$\sum \frac{w_i}{\text{span}_i} \approx 1.32329 \implies C_1 = \frac{100 \times 1.32329}{372} \approx 0.355724, \quad C_2 \approx 0.00192$$
  Solving $0.355724 s + 0.00192 s^2 = 0.26$ yields:
  $$s \approx 0.72804\text{ µs} \to 0.7280$$
  Evaluating directly: $\text{gain}(0.72804) = 0.2600\%$.
- **S4d**: Equal saving $s$ for $1.0\%$ gain:
  Solving the exact equation $\frac{100}{372} \sum_{i} w_i \ln\left(\frac{\text{span}_i}{\text{span}_i - s}\right) = 1.0$:
  Evaluating at $s = 2.7689\text{ µs}$ yields $\text{gain} = 1.0000\% \to 2.769$.

*Uncertainty:* Analytical calculation based on defined spans; numerical uncertainty is below $\pm 0.0005$ in the fourth significant digit.

---

## Puzzle S5

FINAL S5a = 3.264
FINAL S5b = 3.479
FINAL S5c = 6.202
FINAL S5d = 0.01900
FINAL S5e = 0.03000

### Working
- **S5a**: Effective rate cold:
  $$\text{rate} = \frac{12.63\text{ MB}}{3.87\text{ µs}} \approx 3.26357\text{ TB/s} \to 3.264$$
- **S5b**: Effective rate with L2 preload:
  $$\text{rate} = \frac{12.63\text{ MB}}{3.63\text{ µs}} \approx 3.47934\text{ TB/s} \to 3.479$$
- **S5c**: Percentage of time saved:
  $$\frac{3.87 - 3.63}{3.87} \times 100 = \frac{0.24}{3.87} \times 100 \approx 6.20155\% \to 6.202$$
- **S5d**: Time saved per MB preloaded for $o$:
  $$\frac{0.24\text{ µs}}{12.63\text{ MB}} \approx 0.0190024\text{ µs/MB} \to 0.01900$$
- **S5e**: Time saved per MB preloaded for $pr$:
  $$\frac{0.48\text{ µs}}{16\text{ MB}} = 0.03000\text{ µs/MB} \to 0.03000$$

*Uncertainty:* Measured times are recorded to two decimal places ($\pm 0.005\text{ µs}$), leading to $\approx \pm 4\%$ uncertainty on the $0.24\text{ µs}$ delta.

---

## Puzzle S6

FINAL S6a = 2.607
FINAL S6b = 2.346
FINAL S6c = 4.816
FINAL S6d = 5.855
FINAL S6e = 11.71

### Working
- **S6a**: Expected value of the maximum of $n = 132$ independent standard normal variables:
  $$E[X_{(132)}] = \int_{-\infty}^\infty x \cdot 132 \, \Phi(x)^{131} \phi(x) \, dx$$
  Evaluating via extreme-value normal order statistics yields $E[X_{(132)}] \approx 2.6067 \to 2.607$.
- **S6b**: Since for each normal distribution max $-$ median $=$ max $-$ mean:
  $$\text{expected spread} = \sigma \times E[X_{(132)}] = 0.9 \times 2.6067 \approx 2.3460\text{ µs} \to 2.346$$
- **S6c**: Measured spread ($11.3\text{ µs}$) divided by S6b:
  $$\frac{11.3}{2.3460} \approx 4.8167 \to 4.816$$
- **S6d**: $\text{Overhead}(c) = \frac{87.9 \times 0.39}{c} + c = \frac{34.281}{c} + c$. Minimizing by setting derivative to zero:
  $$-\frac{34.281}{c^2} + 1 = 0 \implies c = \sqrt{34.281} \approx 5.854998\text{ µs} \to 5.855$$
- **S6e**: Minimum overhead:
  $$2 \sqrt{34.281} \approx 2 \times 5.8550 = 11.709995\text{ µs} \to 11.71$$

*Uncertainty:* Actual CTA completion times often exhibit heavier-than-Gaussian tails due to memory contention, creating uncertainty in assuming an iid normal distribution.

---

## Puzzle S7

FINAL S7a = 2.800
FINAL S7b = 3.700
FINAL S7c = 34.73
FINAL S7d = 1.730
FINAL S7e = 0.2595

### Working
- **S7a**: At $d1$, K8 duration is $4.53\text{ µs}$ and starts $1.73\text{ µs}$ before K7's end:
  $$\text{time after K7 end} = 4.53 - 1.73 = 2.800\text{ µs}$$
- **S7b**: At $v1$, K8 duration is $4.74\text{ µs}$ and starts $1.04\text{ µs}$ before K7's end:
  $$\text{time after K7 end} = 4.74 - 1.04 = 3.700\text{ µs}$$
- **S7c**: If K8 starts at K7's end ($30.2\text{ µs}$), its finish time is:
  $$30.2 + 4.53 = 34.73\text{ µs}$$
- **S7d**: With overlap, K8 ends at $(30.2 - 1.73) + 4.53 = 33.00\text{ µs}$. Saving:
  $$34.73 - 33.00 = 1.730\text{ µs}$$
- **S7e**: Score gain on $d1s$ only ($w = 46$, $\text{span} = 83.3\text{ µs}$, $s = 1.73\text{ µs}$):
  $$\text{gain} = \frac{100 \times 46}{372} \ln\left(\frac{83.3}{83.3 - 1.73}\right) = \frac{4600}{372} \ln\left(\frac{83.3}{81.57}\right)$$
  $$\frac{83.3}{81.57} \approx 1.0212088 \implies \ln(1.0212088) \approx 0.0209871$$
  $$\text{gain} \approx 12.36559 \times 0.0209871 \approx 0.259518\% \to 0.2595$$

*Uncertainty:* Measured overlap savings can vary by $\pm 0.05\text{ µs}$ due to inter-kernel launch overhead and hardware dependency scoreboard latency.
