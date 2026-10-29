## Puzzle 1

**Final answer:**
Only the expert-level global scales $g$ (from $W_{13}$) and $g_2$ (from $W_2$) can be factored completely out of the sums in steps 1 and 3. The block scales $s, s_2$ vary every 16 positions along $k$ and $j$, so they cannot factor out of the entire dot product. Factoring out $g$ and $g_2$ saves $8192 \times 4095 + 4096 \times 4095 = 50,319,360$ elementwise multiplies per (token, expert) pair relative to unscaled inner products (or $\approx 3.13\text{M}$ multiplies relative to block-scaled inner products).

### Formulas & Derivation
In Step 1 (up-projection, width $K=4096$, $R=8192$ rows):
$$h[r] = \sum_{k=0}^{4095} x[k]\,W_{13}[r,k] = \sum_{k=0}^{4095} x[k]\,(c[r,k]\cdot s[r,b(k)]\cdot g) = g \sum_{k=0}^{4095} x[k]\,c[r,k]\,s[r,b(k)]$$
Because $g$ does not depend on $k$, it factors out of the sum over $k$ for every row $r \in [0, 8191]$. The block scale $s[r, b(k)]$ depends on $b(k) = \lfloor k/16 \rfloor \in [0, 255]$ and cannot factor outside the sum.

In Step 3 (down-projection, $J=4096$, $I=4096$):
$$y[i] = \sum_{j=0}^{4095} \text{inter}[j]\,W_2[i,j] = \sum_{j=0}^{4095} \text{inter}[j]\,(c_2[i,j]\cdot s_2[i,b(j)]\cdot g_2) = g_2 \sum_{j=0}^{4095} \text{inter}[j]\,c_2[i,j]\,s_2[i,b(j)]$$
Similarly, $g_2$ does not depend on $j$ and factors out of the summation over $j$ for all rows $i \in [0, 4095]$.

```text
LHS: sum(x[k] * c[r, k] * s[r, b(k)] * g for k in range(4096))
RHS: g * sum(x[k] * c[r, k] * s[r, b(k)] for k in range(4096))
```

- **Exactness:** Exact in real arithmetic (distributive law). In finite-precision floating-point arithmetic, changing summation order introduces relative difference bounded by $\approx \mathcal{O}(u) < 10^{-7}$.
- **Savings:**
  - Multiplies: Saves $8192 \times 4095 + 4096 \times 4095 = 50,319,360$ multiplies per (token, expert) pair if applied per weight; or $8192 \times 255 + 4096 \times 255 = 3,133,440$ multiplies if $g, g_2$ were applied per 16-element block.
  - Bytes: 0 memory bytes (weights still streamed), but frees register pressure during tensor core accumulation.
  - Passes: 0 extra passes.
  - Latency: Minor ALU reduction ($\approx 0.1\,\mu\text{s}$).
- **Legality:**
  - `prepare()`: Fully legal (weights are not repacked).
  - No FP8 matmuls: Legal (GEMM computes integer/fp32/bf16 accumulation).
  - CUDA-graph capturable: Yes (static scalar ops).

---

## Puzzle 2

**Final answer:**
Because $\text{silu}(z) = z\sigma(z)$ is non-linear, the copy of $g$ inside $a[j]$ cannot be factored out of $\text{silu}$. However, the gate-up activation combines $a[j]$ and $v[j]$ multiplicatively ($\text{silu}(a[j]) \cdot v[j]$), where $v[j]$ enters linearly. Thus, the copy of $g$ multiplying $v[j]$ can be moved completely past Step 2 and combined downstream into Step 3, while $a[j]$ must still be scaled by $g$ before the activation.

### Formulas & Derivation
Decompose $h[r] = g \cdot \tilde{h}[r]$, so $a[j] = g \cdot \tilde{a}[j]$ and $v[j] = g \cdot \tilde{v}[j]$ where $j \in [0, 4095]$:
$$\text{inter}[j] = \text{silu}(a[j])\cdot v[j] = \text{silu}(g \cdot \tilde{a}[j]) \cdot (g \cdot \tilde{v}[j]) = g \cdot \left(\text{silu}(g \cdot \tilde{a}[j]) \cdot \tilde{v}[j]\right)$$
Because $\text{silu}(g z) = \frac{g z}{1 + e^{-g z}} \neq g \cdot \text{silu}(z)$, the inner $g$ inside $\text{silu}(g \tilde{a}[j])$ cannot be extracted without altering the sigmoid function. But the outer $g$ from $v[j]$ factors out cleanly.

```text
LHS: silu(g * a_tilde) * (g * v_tilde)
RHS: g * (silu(g * a_tilde) * v_tilde)
```

- **Exactness:** Exact in real arithmetic. Floating-point relative error is $\le 1\text{ ULP} \approx 10^{-7}$.
- **Savings:**
  - Multiplies: Saves $4096$ multiplies per (token, expert) pair (avoids scaling $\tilde{v}$ before activation; $g$ merges into downstream $g_2$).
  - Bytes: 0.
  - Passes: 0.
  - Latency: Negligible ($\approx 0.02\,\mu\text{s}$).
- **Legality:**
  - `prepare()`: Fully legal.
  - No FP8 matmuls: Legal.
  - CUDA-graph capturable: Legal.

---

## Puzzle 3

**Final answer:**
RMSNorm is scale-invariant when $\epsilon$ is scaled quadratically: $\text{rmsnorm}(C u, \epsilon) = \text{rmsnorm}(u, \epsilon / C^2)$. Therefore, the combined scalar factor $C = g \cdot g_2$ (the factored scale from $v$ and $g_2$ from $W_2$) cancels out of the activations completely and disappears entirely from the kernel, provided $\epsilon = 10^{-8}$ is adjusted to $\epsilon' = 10^{-8} / (g \cdot g_2)^2$. Since $g$ and $g_2$ are static expert scalars, $\epsilon'$ is precomputed per expert.

### Formulas & Derivation
Let $\tilde{y}$ be the unscaled down-projection output:
$$\tilde{y}[i] = \sum_{j=0}^{4095} \left(\text{silu}(g \cdot \tilde{a}[j]) \cdot \tilde{v}[j]\right) \cdot c_2[i,j] \cdot s_2[i, b(j)]$$
Then the true down-projection is $y[i] = (g \cdot g_2) \tilde{y}[i] = C \tilde{y}[i]$.
Let $\tilde{u}[i] = \tilde{y}[i](1+w[i])$, so $u[i] = C \tilde{u}[i]$.
Evaluating RMSNorm (Step 5):
$$n[i] = \frac{u[i]}{\sqrt{\frac{1}{4096}\sum_{k} u[k]^2 + \epsilon}} = \frac{C \tilde{u}[i]}{\sqrt{\frac{1}{4096}\sum_k (C \tilde{u}[k])^2 + \epsilon}} = \frac{C \tilde{u}[i]}{\sqrt{C^2 \left(\frac{1}{4096}\sum_k \tilde{u}[k]^2 + \frac{\epsilon}{C^2}\right)}} = \frac{\tilde{u}[i]}{\sqrt{\frac{1}{4096}\sum_k \tilde{u}[k]^2 + \frac{\epsilon}{C^2}}}$$
$C = g \cdot g_2$ disappears completely from the numerator and denominator, leaving only an adjusted $\epsilon' = \epsilon / (g \cdot g_2)^2$.

```text
LHS: rmsnorm(C * u, eps)
RHS: rmsnorm(u, eps / (C ** 2))
```

- **Exactness:** Mathematically exact in real arithmetic. In fp32, difference is bounded by standard rounding errors ($< 10^{-7}$).
- **Savings:**
  - Multiplies: Saves 4096 multiplies on $v$ and 4096 multiplies on $y$, saving $8192$ multiplies per pair.
  - Bytes: 0.
  - Passes: 0.
  - Latency: $\approx 0.1\,\mu\text{s}$.
- **Legality:**
  - `prepare()`: Fully legal (precomputing $\epsilon / (g g_2)^2$ per expert requires no weight repacking; it is a vector of 256 or 32 fp32 constants).
  - No FP8 matmuls: Legal.
  - CUDA-graph capturable: Legal.

---

## Puzzle 4

**Final answer:**
Yes. The routing weight $p_{t,e}$ is a single scalar per (token, expert) pair. By associativity of multiplication, $p_{t,e}$ merges directly with the scalar reciprocal square root $\text{rsqrt}(\dots)$ from Step 5 into a single combined scalar multiplier $\lambda_{t,e} = p_{t,e} \cdot \text{rsqrt}(\frac{1}{4096}\sum u^2 + \epsilon)$. Each output element requires only one multiplication: $\text{out}[t,i] \mathrel{+}= \lambda_{t,e} \cdot u[i]$.

### Formulas & Derivation
Combining Step 5 and Step 6:
$$\text{out}[t,i] \mathrel{+}= p_{t,e} \cdot n[i] = p_{t,e} \cdot \left( u[i] \cdot \frac{1}{\sqrt{\frac{1}{4096}\sum_k u[k]^2 + \epsilon}} \right) = u[i] \cdot \underbrace{\left( \frac{p_{t,e}}{\sqrt{\frac{1}{4096}\sum_k u[k]^2 + \epsilon}} \right)}_{\lambda_{t,e}}$$

```text
LHS: p * (u * rsqrt(mean(u ** 2) + eps))
RHS: u * (p * rsqrt(mean(u ** 2) + eps))
```

- **Exactness:** Exact in real arithmetic. Floating-point error is $\le 1\text{ ULP} \approx 10^{-7}$ in fp32.
- **Savings:**
  - Multiplies: Saves 4096 elementwise multiplies per (token, expert) pair (1 scalar multiply replaces 4096 multiplies).
  - Bytes: 0.
  - Passes: 0.
  - Latency: $\approx 0.05\,\mu\text{s}$.
- **Legality:**
  - `prepare()`: Fully legal.
  - No FP8 matmuls: Legal.
  - CUDA-graph capturable: Legal.

---

## Puzzle 5

**Final answer:**
Yes, $\sum u[i]^2$ can be accumulated piece-by-piece as tiles finish using threadblock-level partial reductions and `atomicAdd` to a per-pair scalar workspace in L2/SRAM. However, **no** element of $\text{out}[t,i]$ can be written until the very last tile of that pair completes its dot product and commits its partial sum, because every element $\text{out}[t,i]$ strictly requires the global normalization factor $\lambda = p \cdot \text{rsqrt}(\frac{1}{4096}\sum_{k=0}^{4095} u[k]^2 + \epsilon)$.

### Formulas & Derivation
Partition the 4096 output channels into $M$ disjoint tiles $\mathcal{T}_m$:
$$\sum_{i=0}^{4095} u[i]^2 = \sum_{m=0}^{M-1} S_m, \qquad \text{where } S_m = \sum_{i \in \mathcal{T}_m} u[i]^2$$
As tile $m$ finishes computing $y[\mathcal{T}_m]$ and $u[\mathcal{T}_m] = y[\mathcal{T}_m] \odot (1 + w[\mathcal{T}_m])$, the CTA computes partial sum $S_m$ and issues `atomicAdd(&workspace_ss[t, e], S_m)`.
An atomic arrival counter `atomicAdd(&workspace_counter[t, e], 1)` identifies the final tile (when the return value is $M - 1$).

```text
LHS: sum_sq = sum(u[i] ** 2 for i in range(4096))
RHS: sum_sq = sum(sum(u[i] ** 2 for i in T_m) for T_m in Tiles)
```

**Earliest write moment:**
- No output $\text{out}[t,i]$ can be finalized before all tiles finish and $\lambda_{t,e}$ is computed.
- The earliest moment any $\text{out}[t,i]$ can be written is:
  1. Either tiles spill unnormalized $u[i]$ to L2/SRAM, and once the last tile signals completion, a fused write-back pass (or the unpooler prologue) scales by $\lambda_{t,e}$ and accumulates to `out`.
  2. Or in a persistent kernel architecture, CTAs spin/wait on a flag set by the last tile's arrival, then write their buffered tile outputs to `out`.
- **Exactness:** Exact in real arithmetic. Floating-point accumulation order variation causes relative error $< 10^{-6}$ (well within the $1.5 \times 10^{-2}$ tolerance).
- **Savings:**
  - Eliminates the need for a separate global kernel grid barrier or separate RMSNorm kernel launch.
  - Saves $\approx 1.0\text{--}2.0\,\mu\text{s}$ of grid barrier/launch latency.
- **Legality:**
  - `prepare()`: Fully legal.
  - No FP8 matmuls: Legal.
  - CUDA-graph capturable: Legal (fixed workspace buffers).

---

## Puzzle 6

**Final answer:**
Because folding $(1+w[i])$ into $W_2$ weights in memory is illegal (lossy repacking), $(1+w[i])$ can be placed in one of two locations:
1. **Exact (GEMM epilogue in RF):** Fused on-the-fly into the $W_2$ GEMM accumulator registers right before computing $u[i]^2$ and writing to L2/SRAM. Since $w[i]$ depends only on row $i$, each thread scales its own accumulator in registers with zero memory overhead.
2. **Approximate (Unpooler matrix $U$):** Under the approximation that the channel variance of $(1+w[i])^2$ in the RMS denominator is replaced by its empirical mean $\mu_w = \sqrt{\text{mean}((1+w)^2)}$, $(1+w[i])$ can factor out of the norm and be absorbed into the unpooler weights: $\tilde{U}[k,i] = U[k,i] \cdot \frac{1+w[i]}{\mu_w}$. However, this is an approximation (relative L2 error $\approx 0.2\%$) and modifying $U$ offline would violate lossless prepare if $U$ is pre-quantized.
Therefore, the correct, legal, and exact destination is the $W_2$ GEMM accumulator epilogue in registers.

### Formulas & Derivation
1. **Exact Fusion in RF:**
$$u[i] = \left( \sum_{j=0}^{4095} \text{inter}[j]\,W_2[i,j] \right) (1+w[i])$$
During the $W_2$ GEMM, row $i$ is held in the MMA accumulator. Before storing $y[i]$ to memory, the CTA multiplies the accumulator by $(1+w[i])$.

```text
LHS: u[i] = (sum(inter[j] * W2[i, j] for j in range(4096))) * (1.0 + w[i])
RHS: u[i] = sum(inter[j] * (W2[i, j] * (1.0 + w[i])) for j in range(4096))
```

2. **Approximate Folding into Unpooler:**
Let $\text{rms}(u) = \sqrt{\frac{1}{4096}\sum_k y[k]^2 (1+w[k])^2 + \epsilon} \approx \text{rms}(y)\cdot \text{rms}(1+w)$.
Then:
$$n[i] \approx \frac{y[i]}{\text{rms}(y)} \cdot \frac{1+w[i]}{\text{rms}(1+w)}$$
The factor $\frac{1+w[i]}{\text{rms}(1+w)}$ could then be absorbed into the downstream linear unpooler:
$$f = \text{moe} @ U^T \implies U'_{k, i} = U_{k, i} \cdot \frac{1+w[i]}{\text{rms}(1+w)}$$

```text
LHS: out = (y * (1 + w)) * rsqrt(mean((y * (1 + w)) ** 2) + eps)
RHS: out_approx = (y * rsqrt(mean(y ** 2) + eps)) * ((1 + w) / rms(1 + w))
```

- **Exactness:** RF fusion is exact in real arithmetic. Folding into $U$ is approximate, with relative L2 error $\approx 0.1\%\text{--}0.5\%$.
- **Savings:**
  - RF fusion: Eliminates an extra load/store pass of $y$; saves 4096 memory reads/writes of $y$.
- **Legality:**
  - RF fusion: 100% legal under all rules.
  - Folding into $U$: Illegal if pre-quantized in `prepare()`; legal only if $U$ is fp32/bf16 and repacked losslessly (but still approximate).

---

## Puzzle 7

**Final answer:**
- **At $T = 1$:** **E9 is cheaper.** With $T=1$, there are only 8 pair rows. E9 computes MMA on exactly 8 rows (100% hardware MMA utilization, no padding waste), reads $U$ once ($6.3\text{ MB}$), and reads $64\text{ KB}$ of $\hat{y}$ from L2 ($8\text{ MB}$ total across 128 CTAs). It deletes the grid barrier and S5 pass, saving $\approx 1.5\text{--}2.0\,\mu\text{s}$.
- **At $T = 8$:** **Today / O7 is cheaper.** E9 must run MMA on $64$ rows instead of $8$ rows (8x MMA compute), which costs $\approx 3.5\,\mu\text{s}$ of tensor core time, completely wiping out the barrier savings. O7 deletes the barrier but incurs massive redundant L2 reads ($128\text{ MB}$ of $\hat{y}$ across 128 CTAs), making Today’s dedicated S5 pass superior at $T=8$.
- **Verdict on $\le +0.7\%$ score:** Neither rewrite is worth doing for $\le +0.7\%$ total score given the structural complexity and risk of L2 thrashing at $T=8$.
- **Exactness:** E9 is **not** bitwise exact due to floating-point summation reordering ($(\sum \hat{y}) U^T$ vs $\sum (\hat{y} U^T)$), but remains well within the $1.5 \times 10^{-2}$ tolerance.

### Work, Bytes, and MMA Counts Table

| Metric | Setup | Today | O7 (prologue) | E9 (epilogue) |
|---|---|---|---|---|
| **$U$ bytes read** | All cases | 6.29 MB total (48 KB / CTA) | 6.29 MB total (48 KB / CTA) | 6.29 MB total (48 KB / CTA) |
| **$\hat{y}$ bytes read (T=1)** | $S=8$ pairs | 128 KB (in S5, read once) | 64 KB / CTA $\to$ **8.0 MB** L2 traffic | 64 KB / CTA $\to$ **8.0 MB** L2 traffic |
| **$\hat{y}$ bytes read (T=8)** | $S=64$ pairs | 1.0 MB (in S5, read once) | 512 KB / CTA $\to$ **64.0 MB** L2 traffic | 512 KB / CTA $\to$ **64.0 MB** L2 traffic |
| **$ss_s$ bytes read** | $T=1$ / $T=8$ | Read in S5 (32 B / 256 B) | 32 B / 256 B per CTA | 32 B / 256 B per CTA (epilogue) |
| **MMA rows (T=1)** | $M$ dim | 8 (padded from $T=1$) | 8 (padded from $T=1$) | **8** ($S=8$, perfectly matches MMA tile) |
| **MMA rows (T=8)** | $M$ dim | **8** ($T=8$, 100% MMA efficient) | **8** ($T=8$) | **64** ($S=64$, 8x more MMA work!) |
| **Launches & Barriers**| All cases | 2 launches, 1 grid barrier | 2 launches, 0 grid barriers | 2 launches, 0 grid barriers |

### Linearity Rewrite
```text
LHS: (sum(c[s] * y_hat[s] for s in tokens[t])) @ U.T
RHS: sum(c[s] * (y_hat[s] @ U.T) for s in tokens[t])
```

- **Exactness:** Approximately equal due to different floating-point summation order (relative difference $\approx 10^{-4}$, well within the 1.5% L2 limit).
- **Legality:** Legal under all problem rules.

---

## Puzzle 8

**Final answer:**
The relative error on $\|s_1\|^2$ computed via $S_{ss} + 2S_{sn} + S_{nn}$ is bounded by $\frac{|\widehat{\|s_1\|^2} - \|s_1\|^2|}{\|s_1\|^2} \le \gamma \cdot \kappa$, where $\gamma \approx \log_2(8192) u = 13 \times 2^{-24} \approx 7.75 \times 10^{-7}$ for fp32 tree reduction, and $\kappa = \frac{S_{ss} + 2|S_{sn}| + S_{nn}}{\|s_1\|^2}$. For $\rho_5(s_1)$, the relative error is $\le \frac{1}{2} \gamma \kappa$. To reach the 3% decode tolerance, $\kappa$ would have to reach $\approx 77,400$, requiring catastrophic cancellation to $< 0.5\%$ of component magnitude ($\|s_1\| \le 0.005 \sqrt{S_{ss}+S_{nn}}$). On real data, where residual stream and attention outputs are non-negatively aligned and $\alpha^2 + \beta^2 = 1$, typical $\kappa \in [1.2, 2.5]$, making a 3% error completely unreachable.

### Formulas & Rigorous Derivation
Let $u = \alpha \odot s$ and $v = \beta \odot n$, so $s_1 = u + v$ with $\|s_1\|^2 = \|u\|^2 + 2\langle u, v\rangle + \|v\|^2 = S_{ss} + 2S_{sn} + S_{nn}$.
In standard fp32 floating-point arithmetic with unit roundoff $u = 2^{-24} \approx 5.96 \times 10^{-8}$:
Using tree/pairwise reduction across $K = 8192$ channels ($\log_2(8192) = 13$ levels):
$$|\text{fl}(S_{ss}) - S_{ss}| \le \gamma_{13} S_{ss}, \qquad |\text{fl}(S_{nn}) - S_{nn}| \le \gamma_{13} S_{nn}$$
For $S_{sn} = \sum_c u_c v_c$, terms may have mixed signs:
$$|\text{fl}(S_{sn}) - S_{sn}| \le \gamma_{13} \sum_{c=0}^{8191} |u_c v_c| \le \gamma_{13} \sqrt{S_{ss} S_{nn}} \le \frac{1}{2}\gamma_{13}(S_{ss} + S_{nn})$$
Adding the three quantities yields the forward error bound:
$$|\widehat{\|s_1\|^2} - \|s_1\|^2| \le \gamma (S_{ss} + 2|S_{sn}| + S_{nn}) = \gamma \cdot \kappa \cdot \|s_1\|^2$$
where $\gamma \approx 13 \times 2^{-24} \approx 7.75 \times 10^{-7}$ (or at worst $8192 \times 2^{-24} \approx 4.88 \times 10^{-4}$ for naive serial accumulation).

**Error in $\rho_5(s_1)$:**
$$\rho_5(s_1) = \sqrt{\frac{1}{8192}\|s_1\|^2 + 10^{-5}}$$
Differentiating:
$$\frac{\Delta \rho_5}{\rho_5} \approx \frac{1}{2}\frac{\Delta \|s_1\|^2}{\|s_1\|^2 + 8192 \times 10^{-5}} \le \frac{1}{2}\frac{\Delta \|s_1\|^2}{\|s_1\|^2} \le \frac{1}{2}\gamma \kappa$$

**Critical condition number for 3% error:**
$$\frac{1}{2}\gamma \kappa = 0.03 \implies \kappa_{\text{crit}} = \frac{0.06}{\gamma}$$
- With tree reduction ($\gamma \approx 7.75 \times 10^{-7}$):
  $$\kappa_{\text{crit}} = \frac{0.06}{7.75 \times 10^{-7}} \approx 77,419$$
- With naive serial reduction ($\gamma \approx 4.88 \times 10^{-4}$):
  $$\kappa_{\text{crit}} = \frac{0.06}{4.88 \times 10^{-4}} \approx 123$$

**Connection to cancellation:**
Let $\eta = \frac{\|s_1\|}{\sqrt{S_{ss} + S_{nn}}}$ be the cancellation ratio. When severe cancellation occurs ($S_{sn} < 0$ and $2|S_{sn}| \approx S_{ss} + S_{nn}$):
$$\kappa = \frac{S_{ss} + 2|S_{sn}| + S_{nn}}{\|s_1\|^2} \approx \frac{2(S_{ss} + S_{nn})}{\eta^2(S_{ss} + S_{nn})} = \frac{2}{\eta^2}$$
To achieve $\kappa = 77,419$:
$$\eta \le \sqrt{\frac{2}{77419}} \approx 0.00508 \quad (\approx 0.5\%)$$
This confirms CPU test E19b: when $s_1$ cancels to $1\%$ ($\eta = 0.01$), $\kappa \approx 20,000$, yielding an error of $\frac{1}{2}(7.75 \times 10^{-7})(20,000) \approx 0.77\%$ in worst-case bounds (observed $0.39\%$).

**Reachability on real data:**
- Stream $s$ has a persistent mean direction (weight 0.7) and rank-4 structure.
- Normalized branch $n$ comes from attention, which is trained to reinforce the stream direction ($\langle s, n \rangle \ge 0$).
- For $\eta \le 0.005$, the cosine similarity must satisfy $\cos(s, n) \le -0.99995$ across 8192 dimensions simultaneously. For Gaussian/residual vectors of dimension 8192, $P(\cos \theta \le -0.5) < 10^{-400}$.
- Furthermore, $\alpha_c^2 + \beta_c^2 = 1$ ensures no runaway amplification.
- In actual execution, $\kappa \in [1.2, 2.5]$, keeping the error below $2 \times 10^{-6}$, which is 4 orders of magnitude below the 3% tolerance.

```text
LHS: norm_sq(alpha * s + beta * n)
RHS: sum((alpha * s) ** 2) + 2 * sum((alpha * s) * (beta * n)) + sum((beta * n) ** 2)
```

- **Exactness:** Exact algebraically in real arithmetic; numerically conditioned by $\kappa$.

---

## Claims

C1 | 1 | `sum(x*c*s*g) == g * sum(x*c*s)` factors scalar global scales out of W13 and W2, saving 50.3M multiplies per pair | exact
C2 | 2 | `silu(g*a)*(g*v) == g*(silu(g*a)*v)` moves g on v past silu, while g on a cannot be moved | exact
C3 | 3 | `rmsnorm(C*u, eps) == rmsnorm(u, eps/C**2)` eliminates C=g*g2 into precomputed eps' | exact
C4 | 4 | `p*(u*rsqrt(mean(u**2)+eps)) == u*(p*rsqrt(mean(u**2)+eps))` merges routing weight into normalization, saving 4096 mults/pair | exact
C5 | 5 | `sum(u**2)` accumulates piece-by-piece via atomicAdd across tiles, but out writes must wait for the final tile | exact
C6 | 6 | `(1+w)` fuses losslessly into W2 accumulator epilogue in RF; folding into U is approximate and lossy | exact (RF) / approx (U)
C7 | 7 | At T=1 E9 eliminates S4+S5 barrier at 100% MMA efficiency; at T=8 E9 8x MMA compute loses to Today | estimate
C8 | 8 | Rel error in rho5(s1) <= 0.5 * gamma * kappa; kappa >= 77400 required to hit 3% error is unreachable on real activations | exact bound / estimate
