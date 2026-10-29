# MoE Rearranging Puzzles — Round 1 Submission (Gemini 4 Argon)

---

## Puzzle 1

### 1. Mathematical Derivation & Formulas

In the reference formulation (`moe_w4a16_reference.py`), for one token $t$ and one routed expert $e$, the dequantized weights are:
$$W_{13}[r,k] = c[r,k]\cdot s[r,b(k)]\cdot g, \qquad W_2[i,j] = c_2[i,j]\cdot s_2[i,b(j)]\cdot g_2$$
where $b(k) = \lfloor k/16 \rfloor \in \{0,\dots,255\}$ and $b(j) = \lfloor j/16 \rfloor \in \{0,\dots,255\}$ index blocks of 16 consecutive elements along the reduction dimension, $r \in \{0,\dots,8191\}$, and $i, j, k \in \{0,\dots,4095\}$.

- **Step 1 (up-projection):**
  $$h[r] = \sum_{k=0}^{4095} x[k]\,\big(c[r,k]\cdot s[r,b(k)]\cdot g\big)$$
  Because $s[r,b]$ is constant over the 16 positions $k \in \{16b,\dots,16b+15\}$ of block $b$, and $g$ is constant over all $r$ and $k$ for expert $e$, distributivity of multiplication over addition allows factoring $s[r,b]$ out of each 16-element inner dot product and $g$ out of the entire 256-block sum:
  $$h[r] = g \cdot \sum_{b=0}^{255} s[r,b] \left(\sum_{m=0}^{15} x[16b+m]\,c[r, 16b+m]\right)$$
  (Alternatively, if $g$ is multiplied into the input vector $x[k]$ before the matrix multiply, $h[r] = \sum_{b=0}^{255} s[r,b] \sum_{m=0}^{15} (g\,x[16b+m])\,c[r,16b+m]$, which requires only $4096$ multiplies instead of $8192$; and as shown in Puzzles 2–3, the copy of $g$ on the up-projection half $r \ge 4096$ can be pushed even further).

- **Step 3 (down-projection):**
  $$y[i] = \sum_{j=0}^{4095} \text{inter}[j]\,\big(c_2[i,j]\cdot s_2[i,b(j)]\cdot g_2\big)$$
  Factoring $s_2[i,b]$ out of each 16-element block sum and $g_2$ out of the 256-block sum gives:
  $$y[i] = g_2 \cdot \sum_{b=0}^{255} s_2[i,b] \left(\sum_{m=0}^{15} \text{inter}[16b+m]\,c_2[i, 16b+m]\right)$$

### 2. Explicit Rewrite Identities

**Rewrite 1a (Step 1 block scale $s$ and global scale $g$ factored out of the sum):**
```text
LHS: h[r] = sum(x[k] * (c[r, k] * s[r, k // 16] * g) for k in range(4096))
RHS: h[r] = g * sum(s[r, b] * sum(x[16*b + m] * c[r, 16*b + m] for m in range(16)) for b in range(256))
```

**Rewrite 1b (Step 3 block scale $s_2$ and global scale $g_2$ factored out of the sum):**
```text
LHS: y[i] = sum(inter[j] * (c2[i, j] * s2[i, j // 16] * g2) for j in range(4096))
RHS: y[i] = g2 * sum(s2[i, b] * sum(inter[16*b + m] * c2[i, 16*b + m] for m in range(16)) for b in range(256))
```

- **Exact vs. Approximate:**
  - **Exact in real arithmetic** (by distributivity of multiplication over addition).
  - **In IEEE-754 FP32 arithmetic:** Approximately equal with relative error $\le \gamma_{16} \approx 16 \times 2^{-24} \approx 9.5 \times 10^{-7}$ (since $c \in \{\pm 0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$ has at most 3 mantissa bits and $s$ is `float8_e4m3fn`, multiplying by $s$ after the 16-element sum vs. before only affects intermediate rounding at the $10^{-7}$ level, nearly 5 orders of magnitude below `REL_L2_TOL = 1.5e-2`).

### 3. Savings & Legality per `(token, expert)` Pair

Let $N_{W13} = 8192 \times 4096 = 33,554,432$ weights ($B_{W13} = 8192 \times 256 = 2,097,152$ blocks of 16) and $N_{W2} = 4096 \times 4096 = 16,777,216$ weights ($B_{W2} = 4096 \times 256 = 1,048,576$ blocks of 16). Total weights per expert: $N_{\text{tot}} = 50,331,648$; total 16-weight blocks: $B_{\text{tot}} = 3,145,728$; total rows: $R_{\text{tot}} = 8192 + 4096 = 12,288$.

| Scale | Baseline Multiplies | Rewritten Multiplies | Multiplies Saved per Pair |
|---|---|---|---|
| $s$ in Step 1 ($W_{13}$) | $33,554,432$ (1/weight) | $2,097,152$ (1/block) | **$31,457,280$** ($\frac{15}{16}$ of $33.55\text{M}$) |
| $s_2$ in Step 3 ($W_2$) | $16,777,216$ (1/weight) | $1,048,576$ (1/block) | **$15,728,640$** ($\frac{15}{16}$ of $16.78\text{M}$) |
| **Subtotal: block scales ($s, s_2$)** | **$50,331,648$** | **$3,145,728$** | **$47,185,920$** |
| $g$ in Step 1 ($W_{13}$) | $33,554,432$ (per weight) or $2,097,152$ (per block) | $8,192$ (per row $h[r]$) or $4,096$ (on $x[k]$) | **$33,546,240$** (vs. per-weight) or **$2,088,960$** (vs. per-block) |
| $g_2$ in Step 3 ($W_2$) | $16,777,216$ (per weight) or $1,048,576$ (per block) | $4,096$ (per row $y[i]$) | **$16,773,120$** (vs. per-weight) or **$1,044,480$** (vs. per-block) |
| **Subtotal: global scales ($g, g_2$)** | **$50,331,648$** (per weight) / **$3,145,728$** (per block) | **$12,288$** (per row) | **$50,319,360$** (vs. per-weight) / **$3,133,440$** (vs. per-block) |
| **Total ($s, s_2, g, g_2$)** | **$100,663,296$** (per weight) | **$3,158,016$** | **$97,505,280$** (vs. per-weight) |

- **Bytes / Passes / $\mu\text{s}$ Saved:** Eliminates materializing dequantized BF16/FP32 weight matrices in HBM/L2 ($50,331,648 \times 2\text{ B} = 100.66\text{ MB}$ in BF16 or $201.33\text{ MB}$ in FP32 vs. $28.31\text{ MB}$ in NVFP4, saving $72.35\text{ MB}$ of HBM traffic per expert touched $\approx 15.1\,\mu\text{s}$ at $4.8\text{ TB/s}$ and removing a separate dequantize pass). On Blackwell hardware, factoring $s, s_2$ out of the 16-element block dot product maps directly onto block-scaled NVFP4 tensor-core MMA (`tcgen05.mma.kind::mxf4nvf4`).
- **Legality:** **Legal.** Does not alter weight values lossily in `prepare()`, uses NVFP4/BF16 (not FP8 matmuls), and is completely static and CUDA-graph capturable.

---

## Puzzle 2

### 1. Mathematical Derivation & Formulas

Let $\tilde{h}[r] = \sum_{b=0}^{255} s[r,b] \sum_{m=0}^{15} x[16b+m]\,c[r,16b+m]$ be the unscaled Step 1 output, so $h[r] = g\,\tilde{h}[r]$. Split $\tilde{h}$ into the gate half $\tilde{a}[j] = \tilde{h}[j]$ and the up half $\tilde{v}[j] = \tilde{h}[j+4096]$ for $j \in \{0,\dots,4095\}$, so:
$$a[j] = g\,\tilde{a}[j], \qquad v[j] = g\,\tilde{v}[j].$$
Step 2 computes:
$$\text{inter}[j] = \mathrm{silu}(a[j])\cdot v[j] = \frac{g\,\tilde{a}[j]}{1 + e^{-g\,\tilde{a}[j]}} \cdot \big(g\,\tilde{v}[j]\big) = \big(g\,\tilde{a}[j]\cdot \sigma(g\,\tilde{a}[j])\big)\cdot \big(g\,\tilde{v}[j]\big).$$

There are **three** occurrences of $g$ in this expression:
1. **The copy of $g$ in the up-projection $v[j] = g\,\tilde{v}[j]$:** Because $\text{inter}[j] = \mathrm{silu}(a[j]) \cdot v[j]$ is **linear** in $v[j]$, this copy of $g$ **can** be moved past Step 2 (and past Step 3's linear sum):
   $$\text{inter}[j] = g \cdot \big(\mathrm{silu}(g\,\tilde{a}[j]) \cdot \tilde{v}[j]\big).$$
2. **The copy of $g$ in the linear numerator of $\mathrm{silu}(g\,\tilde{a}[j]) = (g\,\tilde{a}[j])\,\sigma(g\,\tilde{a}[j])$:** Because $\mathrm{silu}(z) = z\,\sigma(z)$ is the product of a linear factor $z = g\,\tilde{a}[j]$ and a nonlinear factor $\sigma(z)$, the numerator $g$ **can also algebraically be factored out** past Step 2 to combine with the up-projection $g$ into $g^2$:
   $$\text{inter}[j] = g^2 \cdot \big(\tilde{a}[j]\,\sigma(g\,\tilde{a}[j])\,\tilde{v}[j]\big).$$
   *(Note on operation count: since $z = g\,\tilde{a}[j]$ must still be formed inside $\sigma(g\,\tilde{a}[j])$, keeping $z$ in a register and computing $z\,\sigma(z)\,\tilde{v}[j]$ requires the same number of multiplies as factoring $g^2$ out, whereas pulling the up-projection $g$ out of $v[j]$ genuinely saves $4096$ multiplies.)*
3. **The copy of $g$ inside the sigmoid / exponential $\sigma(g\,\tilde{a}[j]) = \frac{1}{1 + e^{-g\,\tilde{a}[j]}}$:** Because $\sigma(z)$ is **nonlinear** ($\sigma(g\,\tilde{a}[j]) \neq \sigma(\tilde{a}[j])$ and $\mathrm{silu}(g\,\tilde{a}[j]) \neq g\,\mathrm{silu}(\tilde{a}[j])$ for $g \neq 1$), this copy of $g$ **cannot** be moved past Step 2.

### 2. Explicit Rewrite Identities

**Rewrite 2a (Moving the up-projection $g$ past Step 2):**
```text
LHS: inter[j] = silu(g * a_tilde[j]) * (g * v_tilde[j])
RHS: inter[j] = g * (silu(g * a_tilde[j]) * v_tilde[j])
```

**Rewrite 2b (Moving both the up-projection $g$ and the linear numerator $g$ of $\mathrm{silu}$ past Step 2, leaving $g$ only inside $\sigma$):**
```text
LHS: inter[j] = silu(g * a_tilde[j]) * (g * v_tilde[j])
RHS: inter[j] = (g ** 2) * (a_tilde[j] * sigmoid(g * a_tilde[j]) * v_tilde[j])
```

- **Exact vs. Approximate:**
  - **Exact in real arithmetic** (associativity and commutativity of multiplication, plus $\mathrm{silu}(z) = z\,\sigma(z)$).
  - **In IEEE-754 FP32 arithmetic:** Approximately equal with relative error $\le 2 u = 2^{-23} \approx 1.19 \times 10^{-7}$ from re-ordering a single FP32 multiplication per element.

### 3. Savings & Legality per `(token, expert)` Pair

- **Multiplies Saved:** Moving the up-projection $g$ past Step 2 eliminates scaling $\tilde{v}[j]$ by $g$ across all $4096$ channels, saving **$4,096$ multiplies per pair** (reducing global-scale multiplies on $h$ in Step 1 from $8,192$ to $4,096$, or to $1$ scalar multiply if combined with $g_2$ or $p_{t,e}$, or $0$ if absorbed into RMSNorm in Puzzle 3).
- **Bytes / Passes / $\mu\text{s}$ Saved:** 0 bytes / 0 passes (register-level epilogue fusion inside the $W_{13}$ kernel; negligible $\mu\text{s}$ on its own as the kernel is HBM bandwidth-bound).
- **Legality:** **Legal.** No weight modifications in `prepare()`, no FP8 matmuls, CUDA-graph capturable.

---

## Puzzle 3

### 1. Mathematical Derivation & Formulas

Suppose all $4096$ elements of $y$ are multiplied by a positive scalar $\alpha > 0$ per `(token, expert)` pair:
$$y[i] = \alpha\,\tilde{y}[i].$$
Specifically:
- Under Rewrite 2a, $\tilde{y}[i] = \sum_{b=0}^{255} s_2[i,b] \sum_{m=0}^{15} \big(\mathrm{silu}(g\,\tilde{a}[16b+m])\,\tilde{v}[16b+m]\big)\,c_2[i,16b+m]$ and $\alpha = g \cdot g_2$.
- Under Rewrite 2b, $\tilde{y}[i] = \sum_{b=0}^{255} s_2[i,b] \sum_{m=0}^{15} \big(\tilde{a}[16b+m]\,\sigma(g\,\tilde{a}[16b+m])\,\tilde{v}[16b+m]\big)\,c_2[i,16b+m]$ and $\alpha = g^2 \cdot g_2$.

In Step 4, let $\tilde{u}[i] = \tilde{y}[i]\,(1 + w[i])$, so $u[i] = \alpha\,\tilde{u}[i]$. Substituting into Step 5 ($\mathrm{rmsnorm}$ with $\epsilon = 10^{-8}$):
$$n[i] = \frac{u[i]}{\sqrt{\frac{1}{4096}\sum_{i'=0}^{4095} u[i']^2 + \epsilon}} = \frac{\alpha\,\tilde{u}[i]}{\sqrt{\frac{1}{4096}\sum_{i'=0}^{4095} \alpha^2 \tilde{u}[i']^2 + \epsilon}} = \frac{\alpha}{|\alpha|} \cdot \frac{\tilde{u}[i]}{\sqrt{\frac{1}{4096}\sum_{i'=0}^{4095} \tilde{u}[i']^2 + \frac{\epsilon}{\alpha^2}}}.$$

Therefore:
1. **What happens to a constant factor $\alpha$ multiplying all of $y$?**
   Because RMSNorm is homogeneous of degree 0 up to $\epsilon$, a positive constant factor $\alpha > 0$ cancels out between numerator and denominator (if $\alpha < 0$, it leaves only $\mathrm{sign}(\alpha)$).
2. **Can $g_2$ (and anything else) disappear entirely?**
   - **Exact disappearance from vector ops:** Yes — **$g_2$ (`w2_gs[e]`), the up-projection copy of $g$ (`w13_gs[e]`), and (under Rewrite 2b) the numerator copy of $g$ from $\mathrm{silu}$** all disappear completely from the 4096-wide vector operations! They only appear in the scalar modified epsilon $\epsilon' = \epsilon / \alpha^2$ (one scalar per expert $e$, which depends only on expert weights and can even be precomputed or evaluated in 2 scalar ops).
   - **Also eliminating the $1/4096$ mean division:** Because $\sqrt{1/4096} = 1/64$ is also a constant factor, $\frac{\tilde{u}[i]}{\sqrt{\frac{1}{4096}\sum_{i'} \tilde{u}[i']^2 + \epsilon/\alpha^2}} = \frac{64\,\tilde{u}[i]}{\sqrt{\sum_{i'} \tilde{u}[i']^2 + 4096\,\epsilon/\alpha^2}}$, where the constant $64$ can be merged into $p_{t,e}$ in Step 4/6.
   - **Approximate total disappearance (even from $\epsilon$):** When $\frac{1}{4096}\sum_{i'} \tilde{u}[i']^2 \sim O(1)$ and $\alpha = g\,g_2 \sim O(1)$, since $\epsilon = 10^{-8}$, leaving $\epsilon$ unscaled instead of $\epsilon/\alpha^2$ causes a relative error of only $\approx \frac{1}{2}\frac{\epsilon\,|1 - \alpha^{-2}|}{\mathrm{mean}(\tilde{u}^2)} \sim O(10^{-8}) \ll 1.5\times 10^{-2}$. However, scaling $\epsilon \to \epsilon/\alpha^2$ costs 1 scalar operation per expert and keeps the identity **exact** even when $\tilde{u} \to 0$.
3. **What happens to $\epsilon$?**
   $\epsilon$ is divided by $\alpha^2$:
   $$\epsilon \;\longrightarrow\; \frac{\epsilon}{\alpha^2} = \frac{\epsilon}{(g\,g_2)^2} \quad \text{(or } \frac{\epsilon}{g^4\,g_2^2} \text{ under Rewrite 2b)}.$$

### 2. Explicit Rewrite Identities

**Rewrite 3a (General constant scale $\alpha > 0$ absorbed into RMSNorm $\epsilon$):**
```text
LHS: rmsnorm((alpha * y_tilde) * (1.0 + w), eps)
RHS: rmsnorm(y_tilde * (1.0 + w), eps / (alpha ** 2))
```

**Rewrite 3b (Absorbing both $g$ from $v$ and $g_2$ from $W_2$, so $\alpha = g \cdot g_2 > 0$):**
```text
LHS: rmsnorm((g * g2 * y_tilde) * (1.0 + w), 1e-8)
RHS: rmsnorm(y_tilde * (1.0 + w), 1e-8 / ((g * g2) ** 2))
```

**Rewrite 3c (Absorbing $g^2$ from Step 2 and $g_2$ from Step 3, so $\alpha = g^2 \cdot g_2 > 0$):**
```text
LHS: rmsnorm(((g ** 2) * g2 * y_tilde2) * (1.0 + w), 1e-8)
RHS: rmsnorm(y_tilde2 * (1.0 + w), 1e-8 / ((g ** 4) * (g2 ** 2)))
```

**Rewrite 3d (Approximate drop of $\alpha = g \cdot g_2 > 0$ without rescaling $\epsilon = 10^{-8}$):**
```text
LHS: rmsnorm((g * g2 * y_tilde) * (1.0 + w), 1e-8)
RHS: rmsnorm(y_tilde * (1.0 + w), 1e-8)
```

- **Exact vs. Approximate:**
  - **Rewrites 3a, 3b, 3c:** **Exact in real arithmetic** for $\alpha > 0$ (for general $\alpha \neq 0$, multiply RHS by `sign(alpha)`). In FP32, relative error is $\le 2u \approx 1.2 \times 10^{-7}$ (assuming $\alpha$ does not overflow/underflow FP32).
  - **Rewrite 3d:** **Approximate**, with relative error $\approx \frac{1}{2}\frac{\epsilon\,|1 - (g\,g_2)^{-2}|}{\mathrm{mean}(\tilde{u}^2) + \epsilon\,(g\,g_2)^{-2}} \sim O(10^{-8})$ for unit-scale activations $\mathrm{mean}(\tilde{u}^2) \sim 1$ and $g\,g_2 \sim 1$ (bounded by $\le 1.5\times 10^{-2}$ whenever $\mathrm{mean}(\tilde{u}^2) \ge 3.3\times 10^{-7}\,|1 - (g\,g_2)^{-2}|$).

### 3. Savings & Legality per `(token, expert)` Pair

- **Multiplies Saved:** Saves **$4,096$ multiplies per pair** by eliminating the $g_2$ multiply on $y[i]$ in Step 3 (and combined with Puzzle 2, saves **$8,192$ multiplies per pair** across $v[j]$ and $y[i]$, replaced by a single scalar $\epsilon_e = 10^{-8} / (g\,g_2)^2$ per expert).
- **Bytes / Passes / $\mu\text{s}$ Saved:** If $\epsilon_e = 10^{-8} / (g\,g_2)^2$ is precomputed per expert in `prepare()`, the kernel does not even need to read `w2_gs[e]` ($4\text{ B}$ per expert) at runtime.
- **Legality:** **Legal.** Precomputing scalar $\epsilon_e$ per expert (or computing it on the fly) does not lossily modify $W_{13}$ or $W_2$, uses no FP8 matmuls, and is CUDA-graph capturable.

---

## Puzzle 4

### 1. Mathematical Derivation & Formulas

In Steps 5 and 6 of the reference:
$$n[i] = u[i] \cdot \frac{1}{\sqrt{\frac{1}{4096}\sum_{i'=0}^{4095} u[i']^2 + \epsilon}}, \qquad \text{out}[t,i] \mathrel{+}= p_{t,e}\cdot n[i].$$
In the reference order, each output element $i \in \{0,\dots,4095\}$ undergoes **two** multiplies after $u[i]$ is formed: first $n[i] = u[i] \cdot r_{\text{inv}}$ ($4096$ multiplies), and second $p_{t,e} \cdot n[i]$ ($4096$ multiplies).

By associativity of multiplication, we merge the scalar routing weight $p_{t,e}$ with the scalar inverse-RMS factor (and optionally the $\sqrt{4096} = 64$ factor from $\frac{1}{4096}\sum u^2$) into a single per-pair scalar $c_{t,e}$:
$$c_{t,e} = p_{t,e} \cdot \frac{1}{\sqrt{\frac{1}{4096}\sum_{i'=0}^{4095} u[i']^2 + \epsilon}} = \frac{64\,p_{t,e}}{\sqrt{\sum_{i'=0}^{4095} u[i']^2 + 4096\,\epsilon}},$$
and then each output $i$ gets **only one multiply** (fused into the accumulation FMA):
$$\text{out}[t,i] \mathrel{+}= c_{t,e}\cdot u[i].$$

### 2. Explicit Rewrite Identities

**Rewrite 4a (Merging $p_{t,e}$ with `rsqrt`):**
```text
LHS: out[t, i] += p[t, e] * (u[i] * rsqrt(mean(u ** 2) + eps))
RHS: out[t, i] += (p[t, e] * rsqrt(mean(u ** 2) + eps)) * u[i]
```

**Rewrite 4b (Also pulling $1/4096$ out of `rsqrt` into $64 \cdot p_{t,e}$ and combining with Puzzle 3):**
```text
LHS: out[t, i] += p[t, e] * (u_tilde[i] * rsqrt(sum(u_tilde ** 2) / 4096.0 + eps / ((g * g2) ** 2)))
RHS: out[t, i] += ((64.0 * p[t, e]) * rsqrt(sum(u_tilde ** 2) + (4096.0 * eps) / ((g * g2) ** 2))) * u_tilde[i]
```

- **Exact vs. Approximate:**
  - **Exact in real arithmetic** (associativity of scalar-vector multiplication).
  - **In IEEE-754 FP32 arithmetic:** Approximately equal with relative error $\le 1.5 u \approx 8.9 \times 10^{-8}$ (1 rounding difference per element).

### 3. Savings & Legality per `(token, expert)` Pair

- **Multiplies Saved:** Replaces $4,096$ multiplies ($u[i] \cdot r_{\text{inv}}$) $+ 4,096$ multiplies ($p_{t,e} \cdot n[i]$) $= 8,192$ multiplies with $1$ scalar multiply ($c_{t,e} = p_{t,e} \cdot r_{\text{inv}}$) $+ 4,096$ multiplies ($c_{t,e} \cdot u[i]$) $= 4,097$ multiplies, saving **$4,095$ multiplies per pair** (plus 1 scalar multiply if $1/4096$ is merged into $64\,p_{t,e}$).
- **Bytes / Passes / $\mu\text{s}$ Saved:** No need to materialize normalized $n[i]$ separately from $u[i]$; saves 1 vector register/memory pass if steps 5 and 6 were unfused.
- **Legality:** **Legal.** Purely runtime scalar-vector reassociation; CUDA-graph capturable.

---

## Puzzle 5

### 1. Mathematical Derivation & Formulas

Suppose the $4096$ output channels $i \in \{0,\dots,4095\}$ of $y$ (for a given `(token, expert)` pair $s = (t,e)$) are partitioned into $M$ disjoint tiles $T_0, T_1, \dots, T_{M-1}$ of size $B_{\text{tile}} = 4096 / M$ (e.g., $B_{\text{tile}} = 128$ or $256$, so $M = 32$ or $16$ tiles computed in parallel across CTAs).

1. **Can $\sum_{i=0}^{4095} u[i]^2$ be built up piece by piece as tiles finish?**
   **Yes.** By associativity and commutativity of addition:
   $$ss = \sum_{i=0}^{4095} u[i]^2 = \sum_{m=0}^{M-1} ss_m, \qquad \text{where } ss_m = \sum_{i \in T_m} u[i]^2 = \sum_{i \in T_m} \big(y[i]\,(1+w[i])\big)^2.$$
   As soon as a CTA finishes computing tile $T_m$ of $y[i]$ in registers, it immediately multiplies by $(1+w[i])$ in registers to get $u[i]$, writes $u[i]$ to the L2 workspace buffer, reduces the tile's partial sum of squares $ss_m = \sum_{i \in T_m} u[i]^2$ in registers/shared memory, and atomically adds `atomicAdd(&ss[pair], ss_m)` into a per-pair FP32 scalar in L2.
   This eliminates the separate reduction pass over $u[i]$ in S5: the moment the last tile of pair $s$ finishes its $W_2$ MMA, $ss$ is already accumulated in L2.

2. **What is the earliest moment any $\text{out}[t,i]$ can be written?**
   Look at the functional dependency of $\text{out}[t,i]$:
   $$\text{out}[t,i] = \sum_{e \in \text{routed}(t)} \frac{p_{t,e}\,u_{t,e}[i]}{\sqrt{\frac{1}{4096}\sum_{m=0}^{M-1} \sum_{i' \in T_m} u_{t,e}[i']^2 + \epsilon}}.$$
   Because the denominator $c_{t,e} = \frac{p_{t,e}}{\sqrt{ss_{t,e}/4096 + \epsilon}}$ for pair $(t,e)$ depends on $ss_{t,e} = \sum_{m=0}^{M-1} ss_{t,e,m}$ across **all $M$ tiles ($i' \in \{0,\dots,4095\}$)**:
   - **Per-pair contribution to $\text{out}[t,i]$ (with atomic addition across experts $e$):** The earliest moment pair $(t,e)$'s scaled contribution $c_{t,e}\,u_{t,e}[i]$ can be written/added to $\text{out}[t,i]$ is **the instant the last of the $M$ output tiles of that specific pair $(t,e)$ finishes** and completes $ss_{t,e}$. Note that pair $(t,e)$ does **not** need to wait for other tokens or other experts (a per-pair atomic counter `atomicAdd(&tile_done[pair], 1) == M - 1` lets the last-finishing CTA of pair $(t,e)$ immediately compute $c_{t,e}$, scale its own tile $T_{\text{last}}$ still held in registers without re-reading it from L2, and scale the other $M-1$ tiles of that pair from L2 without a full-grid barrier!).
   - **Final combined $\text{out}[t,i]$ without cross-expert atomics (single write of $\text{out}[t,i]$):** The earliest moment **any** final $\text{out}[t,i]$ can be written is **when all $M$ tiles ($0..4095$) of all local routed experts $e \in \text{routed}(t)$ for token $t$ have finished** and accumulated their $ss_{t,e}$. Even though tile $m$ of $u_{t,e}[i]$ ($i \in T_m$) is ready early, it cannot be normalized by $c_{t,e}$ until the slowest tile $m' \neq m$ of that expert finishes contributing $ss_{t,e,m'}$.
   *(Exception in `decode_layer` — see Puzzle 7 E9: if a linear map $f = \text{out}\,U^T$ follows $\text{out}$, the unpooler can multiply $U$ by the unnormalized $\hat{y}_s = u_{t,e}$ before $ss_{t,e}$ is applied, deferring $c_{t,e}$ to the unpooler epilogue.)*

### 2. Explicit Rewrite Identity

**Rewrite 5 (Tiled piece-by-piece accumulation of $\sum_i u[i]^2$):**
```text
LHS: ss = sum(u[i] ** 2 for i in range(4096))
RHS: ss = sum(sum(u[i] ** 2 for i in tile_m) for tile_m in tiles_of(4096))
```

- **Exact vs. Approximate:**
  - **Exact in real arithmetic** (associativity and commutativity of addition).
  - **In IEEE-754 FP32 arithmetic:** Approximately equal. Because all summands $u[i]^2 \ge 0$ are non-negative, the summation condition number is $\kappa_{\text{sum}} = 1$. With tile size $B_{\text{tile}}$ (tree-reduced in $\log_2 B_{\text{tile}}$ steps) and $M = 4096/B_{\text{tile}}$ atomic adds in arbitrary completion order, the relative error of $ss$ is bounded by $\le (\log_2 B_{\text{tile}} + M)\,u \approx (8 + 16)\times 2^{-24} \approx 1.4 \times 10^{-6}$ (resulting in $\le 0.7 \times 10^{-6}$ relative error on $n[i]$).

### 3. Savings & Legality

- **Multiplies Saved:** 0 multiplies (same $4,096$ squarings $u[i]^2$ per pair, done in registers during the $W_2$ epilogue instead of in S5).
- **Bytes & Passes Saved:**
  - Eliminates reading $u[i]$ from L2 to compute $ss$ (saves $16\text{ KB}$ of L2 reads per pair, i.e., $128\text{ KB}$ at $T=1$ and $1\text{ MB}$ at $T=8$, reducing S5 from a 2-pass read of $u$ to a 1-pass read of $u$).
  - If using a per-pair completion counter instead of the global grid barrier S4, the last tile of each pair keeps its $B_{\text{tile}}$ elements in registers (saving another $1/M$ of L2 writes/reads) and eliminates global grid-barrier tail latency across uneven experts ($\approx 0.5\text{--}1.5\,\mu\text{s}$).
- **Legality:** **Legal.** `atomicAdd` into a zero-initialized workspace buffer is fully CUDA-graph capturable (as long as the buffer is zeroed inside the captured graph), uses no FP8 matmuls, and does not touch `prepare()`.

---

## Puzzle 6

### 1. Mathematical Derivation & Formulas

Look at where $(1 + w[i])$ appears in Steps 4, 5, and 6 for token $t$ and routed experts $e \in \text{routed}(t)$:
$$\text{out}[t,i] = \sum_{e \in \text{routed}(t)} p_{t,e} \frac{y_{t,e}[i]\,(1 + w[i])}{\sqrt{\frac{1}{4096}\sum_{i'=0}^{4095} y_{t,e}[i']^2\,(1 + w[i'])^2 + \epsilon}}.$$
Notice that $(1 + w[i])$ appears in **two** places:
1. **In the numerator $y_{t,e}[i]\,(1 + w[i])$:** Because $(1 + w[i])$ depends **only on the channel index $i$** (and is identical for every token $t$ and every expert $e$), it can be **factored out of the Step 6 sum over experts $e$**:
   $$\text{out}[t,i] = (1 + w[i]) \cdot \sum_{e \in \text{routed}(t)} c_{t,e}\,y_{t,e}[i], \qquad c_{t,e} = \frac{p_{t,e}}{\sqrt{\frac{1}{4096}\sum_{i'=0}^{4095} y_{t,e}[i']^2\,(1 + w[i'])^2 + \epsilon}}.$$
   - **Where $(1+w[i])$ can go (Exact options):**
     1. **After the Step 6 expert combine (once per token $t$ instead of once per pair $(t,e)$):** During the $W_2$ epilogue, each tile forms $u_{t,e}[i'] = y_{t,e}[i'](1+w[i'])$ in registers only to accumulate $ss_{t,e} = \sum_{i'} u_{t,e}[i']^2$, writes raw $y_{t,e}[i]$ (or accumulates $c_{t,e}\,y_{t,e}[i]$), and multiplies the summed token output $\sum_e c_{t,e}\,y_{t,e}[i]$ by $(1 + w[i])$ **once per token $t$**.
     2. **In `decode_layer.py`, fused into the Unpooler input (or runtime shared-memory tile of $U$):** Since `f = moe @ U.T` immediately follows `moe = _experts(...)`, and folding $(1+w[i])$ into $U$ in `prepare()` is illegal (lossy), in `decode_layer` the combined vector $\tilde{m}[t,i] = \sum_e c_{t,e}\,y_{t,e}[i]$ can be multiplied by $(1+w[i])$ in registers right as it is converted to BF16 for the Unpooler MMA (or applied to each shared-memory tile of $U[:, i]$ at runtime once per CTA).
     3. **Precomputing $v_{\text{norm}}[i] = 1.0 + w[i]$ (and $v_{\text{norm}}[i]^2$) in `prepare()`:** While folding $(1+w[i])$ into $W_2$ is lossy and illegal, `post_norm_w` is stored in BF16 and converted via `1.0 + w.float()` on every call. Storing $v_{\text{norm}}[i] = 1.0 + \text{ float}(w[i])$ (or its square) in `prepare()` is 100% lossless and eliminates the $+1.0$ addition at runtime.

2. **What about pulling $(1 + w[i])$ out of the RMSNorm denominator too (Approximate option)?**
   In `moe_w4a16_reference.py`, $w[i] \sim \mathcal{N}(0, 0.1^2)$ (`0.1 * torch.randn(4096)`). Define the constant scalar mean-square weight:
   $$\bar{\omega}^2 = \frac{1}{4096}\sum_{i'=0}^{4095} (1 + w[i'])^2 \approx 1 + \sigma_w^2 = 1.01.$$
   If we approximate $\frac{1}{4096}\sum_{i'} y_{t,e}[i']^2 (1+w[i'])^2 \approx \bar{\omega}^2 \cdot \frac{1}{4096}\sum_{i'} y_{t,e}[i']^2$, then $\bar{\omega}$ cancels with a constant factor in the numerator (just like $\alpha$ in Puzzle 3!), so $(1+w[i])$ **never touches the per-expert loop at all** and is applied **only once per token** at the very end:
   $$\text{out}[t,i] \approx \frac{1 + w[i]}{\bar{\omega}} \sum_{e \in \text{routed}(t)} p_{t,e}\,\mathrm{rmsnorm}\!\left(y_{t,e}, \frac{\epsilon}{\bar{\omega}^2}\right)[i].$$
   Let's estimate the approximation error of this denominator simplification:
   Let $\eta_{i'} = (1 + w[i'])^2 - \bar{\omega}^2$, which has mean $0$ and standard deviation $\mathrm{Std}(\eta) \approx 2\sigma_w = 0.2$. For $N = 4096$ channels with Gaussian-like $y$ ($\mathbb{E}[y^4]/(\mathbb{E}[y^2])^2 \approx 3$), by the Central Limit Theorem the relative error in the mean square is:
   $$\mathrm{Std}\!\left(\frac{\sum_{i'} y[i']^2 \eta_{i'}}{\bar{\omega}^2 \sum_{i'} y[i']^2}\right) \approx \frac{\mathrm{Std}(\eta)}{\bar{\omega}^2\sqrt{4096}}\sqrt{3} \approx \frac{0.2}{1.01 \times 64}\times 1.732 \approx 5.36 \times 10^{-3}.$$
   Since $\mathrm{rsqrt}$ halves small relative perturbations, the resulting relative L2 error on $\text{out}$ is:
   $$\frac{\|\Delta \text{out}\|_2}{\|\text{out}\|_2} \approx \frac{1}{2} \times 5.36 \times 10^{-3} \approx \mathbf{2.7 \times 10^{-3}} \text{ (0.27\%)},$$
   which is $5.5\times$ below `REL_L2_TOL = 1.5e-2` (1.5%) on normal inputs (though on `dist="skewed"` with heavy single-channel outliers, if a few channels dominate $\sum y[i']^2$, the error can reach $\sim \sigma_w = 10\%$, violating the $7.5\%$ per-row tolerance — so the **exact** numerator factoring in Rewrite 6a is much safer!).

### 2. Explicit Rewrite Identities

**Rewrite 6a (Exact: Factor $(1 + w[i])$ out of the numerator's sum over routed experts $e$, keeping $(1+w[i'])^2$ in the scalar $ss_{t,e}$ reduction):**
```text
LHS: out[t, i] = sum(p[t, e] * (y[t, e, i] * (1.0 + w[i])) * rsqrt(mean((y[t, e] * (1.0 + w)) ** 2) + eps) for e in routed[t])
RHS: out[t, i] = (1.0 + w[i]) * sum((p[t, e] * rsqrt(mean(y[t, e] ** 2 * (1.0 + w) ** 2) + eps)) * y[t, e, i] for e in routed[t])
```

**Rewrite 6b (Approximate: Replace $(1+w[i'])^2$ in the RMSNorm denominator with its mean $\bar{\omega}^2 = \mathrm{mean}((1+w)^2)$, moving $(1+w[i])$ completely after the expert sum):**
```text
LHS: out[t, i] = sum(p[t, e] * rmsnorm(y[t, e] * (1.0 + w), eps)[i] for e in routed[t])
RHS: out[t, i] = ((1.0 + w[i]) / sqrt(mean((1.0 + w) ** 2))) * sum(p[t, e] * rmsnorm(y[t, e], eps / mean((1.0 + w) ** 2))[i] for e in routed[t])
```

- **Exact vs. Approximate:**
  - **Rewrite 6a:** **Exact in real arithmetic** (distributivity of $(1+w[i])$ over $\sum_{e \in \text{routed}(t)}$). In FP32, relative error is $\le 8u \approx 4.8 \times 10^{-7}$.
  - **Rewrite 6b:** **Approximate**, with typical relative L2 error $\approx 2.7 \times 10^{-3}$ ($0.27\% \le 1.5\times 10^{-2}$) when $y$ energy is spread across all 4096 channels, but up to $\sim 0.10$ ($10\%$) if a single outlier channel dominates $\sum_i y[i]^2$.

### 3. Savings & Legality

- **Multiplies Saved:**
  - **Rewrite 6a:** If $y_{t,e}[i]$ is combined across $K$ routed experts for token $t$ in S5 (where $K = 8$ on `full`, or $K_{\text{local}}$ on `ep8`), applying $(1+w[i])$ after the expert sum instead of during S5 saves $(K - 1) \times 4096$ multiplies per token (up to $7 \times 4096 = 28,672$ multiplies per token) and avoids reading `w[i]` in S5 if $ss_{t,e}$ was already accumulated in the $W_2$ epilogue.
  - **Rewrite 6b:** Saves $4,096$ multiplies per `(token, expert)` pair inside the $W_2$ epilogue, minus $4,096$ multiplies once per token at the end — net saving of $(8T - T) \times 4096 = 28,672\,T$ multiplies (plus eliminating reading `w[i]` in the MoE kernel altogether).
- **Legality:** **Legal.** Neither 6a nor 6b folds $(1+w[i])$ into $W_2$ or $U$ in `prepare()` (losslessly precomputing $1.0 + \text{float}(w[i])$ or $(1.0 + \text{float}(w[i]))^2$ is also legal if `prepare()` only repacks/precomputes without losing weight information, or $(1+w[i])$ can be computed on the fly in registers); no FP8 matmuls; CUDA-graph capturable.

---

## Puzzle 7

### 1. Mathematical Derivation & Formulas

In `decode_layer`, for $T \in \{1, 8\}$ tokens and up to $P = 8T$ routed `(token, expert)` pair rows ($P = 8$ at $T=1$; $P = 64$ at $T=8$), each pair $s \in \{0,\dots,P-1\}$ produces $\hat{y}_s = y_s \odot (1 + w_{\text{post}}) \in \mathbb{R}^{4096}$ and sum of squares $ss_s = \sum_{i=0}^{4095} \hat{y}_s[i]^2$. With scalar weight:
$$c_s = \frac{wts_s}{\sqrt{ss_s / 4096 + 10^{-8}}},$$
the combined MoE output for token $t$ is $m[t] = \sum_{s \in t} c_s\,\hat{y}_s \in \mathbb{R}^{4096}$, and the sliced unpooler ($T \le 8$) computes:
$$f[t, 0..1023] = m[t]\,U^T, \qquad U \in \mathbb{R}^{1024 \times 4096}.$$

- **O7 (Prologue combine in Unpooler):** Delete S4 (grid barrier) and S5 (final combine pass in MoE). Each of the 128 Unpooler CTAs (each owning $1024 / 128 = 8$ rows of $U$) reads $\hat{y}_s$ and $ss_s$ from L2, forms $m[t] = \sum_{s \in t} c_s\,\hat{y}_s$ (rounded to BF16), and multiplies by its 8 rows of $U^T$.
- **E9 (Epilogue combine in Unpooler):** By linearity of matrix multiplication:
  $$f[t] = \left(\sum_{s \in t} c_s\,\hat{y}_s\right) U^T = \sum_{s \in t} c_s\,\big(\hat{y}_s\,U^T\big).$$
  Each of the 128 Unpooler CTAs runs its tensor-core MMA directly on all $P = 8T$ pair rows $\hat{y}_s$ (in BF16) against its 8 rows of $U^T$, producing a $[8T, 8]$ FP32 accumulator tile, and only in the epilogue reads $ss_s$, computes $c_s$, and sums the 8 pairs per token across its 8 output columns.

### 2. Explicit Rewrite Identities

**Rewrite 7a (O7 — Moving S5 combine into the Unpooler prologue):**
```text
LHS: m = moe_s5_combine(y_hat, ss, wts); f = unpooler_gemm(bf16(m), U)
RHS: f = unpooler_with_prologue_combine(y_hat, ss, wts, U)
```

**Rewrite 7b (E9 — Moving the MoE combine past the Unpooler GEMM into the Unpooler epilogue by linearity):**
```text
LHS: f[t] = bf16(sum(c[s] * y_hat[s] for s in pairs[t])) @ U.T
RHS: f[t] = sum(c[s] * (bf16(y_hat[s]) @ U.T) for s in pairs[t])
```

- **Exact vs. Approximate (Is E9 in the same rounding class?):**
  - **In real arithmetic:** Both O7 and E9 are **exact** ($U(\sum_s c_s \hat{y}_s) = \sum_s c_s (U\hat{y}_s)$ by linearity).
  - **With BF16 MMA inputs:**
    - **O7** is **bit-identical** to Today (both compute $m[t] = \sum_{s \in t} c_s \hat{y}_s$ in FP32, round $m[t]$ once to BF16, and run the $T$-row MMA).
    - **E9** is **not bit-identical** to Today/O7 because rounding to BF16 is nonlinear: $\mathrm{bf16}(\sum_{s \in t} c_s \hat{y}_s) \neq \sum_{s \in t} c_s\,\mathrm{bf16}(\hat{y}_s)$.
    - **However, E9 IS in the exact same BF16 rounding class!** Specifically, because $\hat{y}_s$ is in FP32 range and BF16 has the **same 8-bit exponent range as FP32** (so rounding $\hat{y}_s$ to BF16 before multiplying by $c_s$ causes no underflow or overflow), $\mathrm{bf16}(\hat{y}_s) = \hat{y}_s \odot (1 + \delta_s)$ with $|\delta_{s,i}| \le u_{\text{bf16}} = 2^{-8} \approx 3.91 \times 10^{-3}$. Thus both O7 and E9 have relative L2 error governed by a single BF16 quantization of the MMA input:
      $$\frac{\|f_{\text{E9}} - f_{\text{O7}}\|_2}{\|f_{\text{O7}}\|_2} \sim \sqrt{\frac{2}{3}}\,u_{\text{bf16}} \approx 3.2 \times 10^{-3} \text{ (0.32\%)},$$
      which is nearly $10\times$ below the decode layer's $3\%$ (`FP8_QUERY_FLOOR = 0.03`) relative L2 tolerance.

### 3. Quantitative Comparison Table ($T = 1$ and $T = 8$)

Conventions from the prompt:
- $U$ is $[1024, 4096]$ at $1.5\text{ B/value}$ (12-bit): total $U = 1024 \times 4096 \times 1.5\text{ B} = 6,291,456\text{ B} = 6.0\text{ MiB} \approx 6.29\text{ MB}$. Across 128 CTAs (8 rows of $U$ per CTA), each CTA reads $8 \times 4096 \times 1.5\text{ B} = 49,152\text{ B} = 48\text{ KiB} \approx 49.15\text{ KB}$.
- Up to $P = 8T$ pair rows ($P = 8$ at $T=1$; $P = 64$ at $T=8$). Each FP32 $\hat{y}_s$ row ($4096 \times 4\text{ B}$) is $16,384\text{ B} = 16\text{ KB}$ (using $1\text{ KB} = 1024\text{ B}$ as in the prompt's "pairs $\times$ 16 KB"). *(Note: in E9, if the MoE kernel stores $\hat{y}_s$ directly as BF16 after accumulating $ss_s$ in FP32 registers, $\hat{y}_s$ is $8\text{ KB/row}$, halving all $\hat{y}_s$ bytes shown in parentheses below.)*
- $ss_s$ is 1 FP32 scalar ($4\text{ B}$) per pair ($32T\text{ B}$ total; or $64T\text{ B}$ including $wts_s$).
- Tensor-core MMA pads activation rows to multiples of 8 ($\lceil R / 8 \rceil \times 8$).

| Metric | Today ($T=1$) | O7 Prologue ($T=1$) | E9 Epilogue ($T=1$) | Today ($T=8$) | O7 Prologue ($T=8$) | E9 Epilogue ($T=8$) |
|---|---|---|---|---|---|---|
| **Active pair rows ($8T$)** | $8$ | $8$ | $8$ | $64$ | $64$ | $64$ |
| **$U$ bytes / CTA (HBM)** | $49.15\text{ KB}$ ($48\text{ KiB}$) | $49.15\text{ KB}$ ($48\text{ KiB}$) | $49.15\text{ KB}$ ($48\text{ KiB}$) | $49.15\text{ KB}$ ($48\text{ KiB}$) | $49.15\text{ KB}$ ($48\text{ KiB}$) | $49.15\text{ KB}$ ($48\text{ KiB}$) |
| **$U$ bytes total (128 CTAs)** | $6.29\text{ MB}$ ($6.0\text{ MiB}$) | $6.29\text{ MB}$ ($6.0\text{ MiB}$) | $6.29\text{ MB}$ ($6.0\text{ MiB}$) | $6.29\text{ MB}$ ($6.0\text{ MiB}$) | $6.29\text{ MB}$ ($6.0\text{ MiB}$) | $6.29\text{ MB}$ ($6.0\text{ MiB}$) |
| **$\hat{y}$ bytes read in S5 (total L2)** | $128\text{ KB}$ ($256\text{ KB}$ if 2-pass) | $0$ (S5 deleted) | $0$ (S5 deleted) | $1,024\text{ KB}$ ($2\text{ MB}$ if 2-pass) | $0$ (S5 deleted) | $0$ (S5 deleted) |
| **$\hat{y}$ (or $m$) bytes / Unpooler CTA (L2)** | $8\text{ KB}$ ($m[0]$ in BF16) | $128\text{ KB}$ ($8 \times 16\text{ KB}$) | $128\text{ KB}$ FP32 ($64\text{ KB}$ if BF16) | $64\text{ KB}$ ($m[0..7]$ in BF16) | $1,024\text{ KB}$ ($64 \times 16\text{ KB}$) | $1,024\text{ KB}$ FP32 ($512\text{ KB}$ if BF16) |
| **$\hat{y}$ (or $m$) bytes total in Unpooler (128 CTAs, L2)** | $1.0\text{ MiB}$ ($m[0]$) | $16.0\text{ MiB}$ ($\hat{y}_{0..7}$) | $16.0\text{ MiB}$ ($8.0\text{ MiB}$ if BF16) | $8.0\text{ MiB}$ ($m[0..7]$) | $128.0\text{ MiB}$ ($\hat{y}_{0..63}$) | $128.0\text{ MiB}$ ($64.0\text{ MiB}$ if BF16) |
| **$ss_s$ bytes / Unpooler CTA (L2)** | $0$ ($32\text{ B}$ total in S5) | $32\text{ B}$ ($+32\text{ B}$ $wts$) | $32\text{ B}$ ($+32\text{ B}$ $wts$) | $0$ ($256\text{ B}$ total in S5) | $256\text{ B}$ ($+256\text{ B}$ $wts$) | $256\text{ B}$ ($+256\text{ B}$ $wts$) |
| **$ss_s$ bytes total in Unpooler (128 CTAs)** | $0$ | $4\text{ KB}$ ($32\text{ B}$ unique) | $4\text{ KB}$ ($32\text{ B}$ unique) | $0$ | $32\text{ KB}$ ($256\text{ B}$ unique) | $32\text{ KB}$ ($256\text{ B}$ unique) |
| **Combine FP32 FMAs / Unpooler CTA** | $0$ ($32\text{K}$ total in S5) | $32,768$ ($8 \times 4096$) | $64$ ($8\text{ pairs} \times 8\text{ cols}$) | $0$ ($262\text{K}$ total in S5) | $262,144$ ($64 \times 4096$) | $512$ ($64\text{ pairs} \times 8\text{ cols}$) |
| **MMA rows per CTA (padded to mult of 8)** | **$8$** ($1$ padded to $8$) | **$8$** ($1$ padded to $8$) | **$8$** ($8$ active rows) | **$8$** ($8$ active rows) | **$8$** ($8$ active rows) | **$64$** ($64$ active rows, $8\times$) |
| **Launches / Grid Barriers** | $2\text{ launches} + 1\text{ grid barrier (S4)}$ | $2\text{ launches}, 0\text{ grid barriers}$ | $2\text{ launches}, 0\text{ grid barriers}$ | $2\text{ launches} + 1\text{ grid barrier (S4)}$ | $2\text{ launches}, 0\text{ grid barriers}$ | $2\text{ launches}, 0\text{ grid barriers}$ |

### 4. Which is Cheaper at $T = 1$ and at $T = 8$, and Is Either Worth Doing?

- **At $T = 1$ ($8T = 8$ pairs): E9 is the cheapest (followed by O7, then Today).**
  - Because MMA pads $M=1$ to $8$ rows anyway, **E9 does the exact same number of MMA operations (8 MMA rows) as O7 and Today** — it simply puts the 8 pair rows into the 7 MMA lanes that Today and O7 pad with zeros!
  - Better yet, E9 reduces per-CTA combine ALU work from $32,768$ FP32 FMAs (in O7) to just **$64$ FP32 FMAs** in the epilogue ($512\times$ less combine ALU per CTA), allows the Unpooler GEMM to start streaming $U$ immediately before the last atomic `ss_s` even settles in L2, and allows the MoE kernel to write $\hat{y}_s$ in BF16 ($64\text{ KB}$ total instead of $128\text{ KB}$ FP32, halving L2 traffic).
- **At $T = 8$ ($8T = 64$ pairs): O7 is cheaper than E9, and Today is competitive with (or cheaper than) O7.**
  - At $T = 8$, **E9 executes 64 MMA rows vs. 8 MMA rows in O7/Today ($8\times$ more tensor-core MMA operations)** and requires $8\times$ more shared-memory/register buffer space for activations across the $K=4096$ loop.
  - Comparing **O7 vs. Today at $T = 8$**: O7 saves the S4 grid barrier + S5 pass ($\le 1\text{--}2\,\mu\text{s}$), **but** because all 128 Unpooler CTAs redundantly read all 64 FP32 $\hat{y}_s$ rows ($1\text{ MiB}$ per CTA $\implies 128\text{ MiB}$ total L2 reads vs. $1\text{ MiB} + 8\text{ MiB} = 9\text{ MiB}$ in Today) and redundantly execute $262,144$ FP32 FMAs per CTA ($33.55\text{M}$ FP32 FMAs across 128 CTAs), at H200's L2 bandwidth ($\sim 12\text{ TB/s}$) reading $128\text{ MiB}$ from L2 takes $\sim 10\,\mu\text{s}$, which will **regress** the $4.6\,\mu\text{s}$ Unpooler kernel at $T=8$!
- **Is either worth doing for $\le +0.7\%$?**
  - **Only if specialized to $T = 1$ (specifically E9 at $T = 1$), and likely not worth the complexity overall.** At $T = 8$, both O7 (due to $128\text{ MiB}$ redundant L2 broadcast + redundant FP32 combine in all 128 CTAs) and E9 (due to $8\times$ MMA rows + $64\text{--}128\text{ MiB}$ L2 reads) add more work to the Unpooler than S4+S5 cost in the MoE kernel. At $T = 1$, E9 is clean and genuinely free in MMA rows, yielding a small gain ($\sim 0.5\text{--}1.5\,\mu\text{s}$, worth $\le +0.7\%$ of total score).
- **Legality:** **Legal.** Both O7 and E9 require no lossy changes in `prepare()`, use BF16 MMAs (no FP8 matmuls), and are CUDA-graph capturable.

---

## Puzzle 8

### 1. Mathematical Derivation & Error Bound in Terms of $\kappa$

Let $N = 8192$, $u = 2^{-24} \approx 5.9605 \times 10^{-8}$ be the IEEE-754 FP32 unit roundoff, and $s_{1,c} = \alpha_c s_c + \beta_c n_c$ for $c \in \{0,\dots,N-1\}$.
O1 computes $\|s_1\|^2$ via three FP32 sums:
$$\|s_1\|^2 = S_{ss} + 2 S_{sn} + S_{nn}, \qquad S_{ss} = \sum_{c=0}^{N-1} \alpha_c^2 s_c^2, \quad S_{sn} = \sum_{c=0}^{N-1} \alpha_c\beta_c s_c n_c, \quad S_{nn} = \sum_{c=0}^{N-1} \beta_c^2 n_c^2,$$
and then evaluates $\rho_5(s_1) = \sqrt{\|s_1\|^2 / 8192 + 10^{-5}}$.

#### Step A: Floating-Point Error of $\widehat{\|s_1\|^2} = \mathrm{fl}(\hat{S}_{ss} + 2\hat{S}_{sn} + \hat{S}_{nn})$
Let $M_{\text{acc}}$ be the maximum number of FP32 additions any summand participates in during the accumulation of $S_{ss}, S_{sn}, S_{nn}$:
- For **worst-case sequential summation** of $N = 8192$ terms: $M_{\text{acc}} = N - 1 = 8191$.
- For **split-$K$ + warp-tree reduction** (e.g., $K_{\text{split}}$ tiles across warps of $W = 32$ lanes, where each lane accumulates $B = N / (W\,K_{\text{split}})$ terms sequentially, followed by $\log_2 W = 5$ warp-shuffle adds and $K_{\text{split}}-1$ split-$K$ adds):
  $$M_{\text{acc}} = \frac{8192}{32\,K_{\text{split}}} - 1 + 5 + (K_{\text{split}} - 1) \ll 8192$$
  (for instance, at $K_{\text{split}} = 8$, $M_{\text{acc}} = 31 + 5 + 7 = 43$; if each split-$K$ block sums $1024$ elements sequentially before an 8-way combine, $M_{\text{acc}} = 1023 + 7 = 1030$).

In addition to the $M_{\text{acc}}$ summation additions:
- Forming each product $\alpha_c^2 s_c^2$, $\alpha_c\beta_c s_c n_c$, $\beta_c^2 n_c^2$ incurs at most $3$ multiplications (or $2$ if $\alpha_c^2, \alpha_c\beta_c, \beta_c^2$ are precomputed).
- Multiplying $\hat{S}_{sn}$ by $2$ is **exact** in binary floating-point (it only increments the exponent by 1, introducing $0$ roundoff error).
- Combining $\mathrm{fl}(\mathrm{fl}(\hat{S}_{ss} + 2\hat{S}_{sn}) + \hat{S}_{nn})$ incurs $2$ final additions.

Thus every term $c$ experiences at most $m = M_{\text{acc}} + 5$ rounding errors, each bounded by $(1 + \delta_j)$ with $|\delta_j| \le u$. By Higham's standard summation lemma, with $\gamma_m = \frac{m\,u}{1 - m\,u}$:
$$\left|\widehat{\|s_1\|^2} - \|s_1\|^2\right| \le \gamma_{M_{\text{acc}}+5}\left(\sum_{c=0}^{N-1} \alpha_c^2 s_c^2 + 2\sum_{c=0}^{N-1} |\alpha_c\beta_c s_c n_c| + \sum_{c=0}^{N-1} \beta_c^2 n_c^2\right) = \gamma_{M_{\text{acc}}+5}\left(S_{ss} + 2\sum_{c=0}^{N-1} |\alpha_c\beta_c s_c n_c| + S_{nn}\right).$$

#### Step B: Connecting $\sum_c |\alpha_c\beta_c s_c n_c|$ Directly to $\kappa = (S_{ss} + 2|S_{sn}| + S_{nn}) / \|s_1\|^2$
One might worry that $\sum_c |\alpha_c\beta_c s_c n_c|$ could be much larger than $|S_{sn}| = \left|\sum_c \alpha_c\beta_c s_c n_c\right|$ if $S_{sn}$ suffers internal sign cancellation. **However, by the Cauchy–Schwarz and AM–GM inequalities:**
$$2\sum_{c=0}^{N-1} |\alpha_c\beta_c s_c n_c| = 2\sum_{c=0}^{N-1} |\alpha_c s_c|\,|\beta_c n_c| \le 2\sqrt{S_{ss}\,S_{nn}} \le S_{ss} + S_{nn} \le S_{ss} + 2|S_{sn}| + S_{nn}!$$
Therefore:
$$S_{ss} + 2\sum_{c=0}^{N-1} |\alpha_c\beta_c s_c n_c| + S_{nn} \le 2(S_{ss} + S_{nn}) \le 2\big(S_{ss} + 2|S_{sn}| + S_{nn}\big),$$
and whenever all dominant terms of $S_{sn}$ have the same sign (which is the **only** way $S_{sn} \approx -\sqrt{S_{ss}S_{nn}}$ can cancel $S_{ss} + S_{nn}$ to make $\kappa \gg 1$), $\sum_c |\alpha_c\beta_c s_c n_c| \approx |S_{sn}|$ with factor $1$!

Dividing by $\|s_1\|^2$ yields the **rigorous relative error bound** in terms of $\kappa = \frac{S_{ss} + 2|S_{sn}| + S_{nn}}{\|s_1\|^2}$:
$$\boxed{\frac{\left|\widehat{\|s_1\|^2} - \|s_1\|^2\right|}{\|s_1\|^2} \le \gamma_{M_{\text{acc}}+5}\,\tilde{\kappa} \le 2\,\gamma_{M_{\text{acc}}+5}\,\kappa, \qquad \gamma_m = \frac{m\,u}{1 - m\,u}, \quad u = 2^{-24}}$$
where $\tilde{\kappa} = \frac{S_{ss} + 2\sum_c |\alpha_c\beta_c s_c n_c| + S_{nn}}{\|s_1\|^2} \in [\kappa,\, 2\kappa]$, and in the large-cancellation regime ($\kappa \gg 1$, where $2|S_{sn}| \approx S_{ss} + S_{nn}$), $\tilde{\kappa} \to \kappa$, so:
$$\frac{\left|\widehat{\|s_1\|^2} - \|s_1\|^2\right|}{\|s_1\|^2} \le \gamma_{M_{\text{acc}}+5}\,\kappa \,(1 + O(\kappa^{-1})).$$

And for $\rho_5(s_1) = \sqrt{\|s_1\|^2 / 8192 + 10^{-5}}$, using $|\sqrt{1+\eta} - 1| \le \frac{1}{2}|\eta| / (1 - |\eta|/2)$:
$$\boxed{\frac{\left|\hat{\rho}_5(s_1) - \rho_5(s_1)\right|}{\rho_5(s_1)} \le \frac{1}{2}\,\frac{\left|\widehat{\|s_1\|^2} - \|s_1\|^2\right|}{\|s_1\|^2 + 8192\times 10^{-5}} + u \le \gamma_{M_{\text{acc}}+5}\,\kappa + u \quad \left(\approx \frac{1}{2}\gamma_{M_{\text{acc}}+5}\,\kappa \text{ for } \kappa \gg 1\right).}$$

Numerical values of the prefactor $\gamma_{M_{\text{acc}}+5}$ ($u = 2^{-24} \approx 5.9605 \times 10^{-8}$):
1. **Worst-case sequential ($M_{\text{acc}} = 8191$):** $\gamma_{8196} \approx 4.886 \times 10^{-4}$ (bound on $\|s_1\|^2$: $\le 4.89 \times 10^{-4}\,\tilde{\kappa} \le 9.77 \times 10^{-4}\,\kappa$; bound on $\rho_5$: $\le 2.44 \times 10^{-4}\,\kappa$ for $\kappa \gg 1$).
2. **Worst-case split-$K$ ($K_{\text{split}}=8$, warp-32 tree, $M_{\text{acc}} = 43$):** $\gamma_{48} \approx 2.861 \times 10^{-6}$ (bound on $\|s_1\|^2$: $\le 2.86 \times 10^{-6}\,\tilde{\kappa}$; bound on $\rho_5$: $\le 1.43 \times 10^{-6}\,\kappa$).
3. **Stochastic / RMS roundoff ($\sqrt{M_{\text{acc}}}\,u$ for sequential $N=8192$):** $\sqrt{8192}\,u \approx 5.395 \times 10^{-6}$ (or for pairwise/SIMD CPU reduction in stress test E19b: when $\|s_1\|$ cancels to $1\%$ of its parts, $\|s_1\|^2 \approx 10^{-4}(S_{ss}+S_{nn})$ and $2|S_{sn}| \approx S_{ss}+S_{nn}$, so $\kappa \approx 2\times 10^4$, and the observed $0.39\%$ error in $\rho(s_1)$ corresponds to $\frac{1}{2} c_{\text{eff}}\,\kappa = 3.9\times 10^{-3} \implies c_{\text{eff}} \approx 3.9 \times 10^{-7} \approx 6.5\,u$).

---

### 2. Bounding $\kappa$ (and Its Typical Size) from the Reference Distribution Facts

Write $u_c = \alpha_c s_c$ and $v_c = \beta_c n_c$, and define the energy ratio $r = \sqrt{S_{ss} / S_{nn}} > 0$ and the weighted cosine similarity $\rho_{\text{corr}} = \frac{S_{sn}}{\sqrt{S_{ss}\,S_{nn}}} \in [-1, 1]$. Then:
$$\kappa = \frac{S_{ss} + 2|S_{sn}| + S_{nn}}{S_{ss} + 2 S_{sn} + S_{nn}} = \frac{r^2 + 1 + 2|\rho_{\text{corr}}|\,r}{r^2 + 1 + 2\rho_{\text{corr}}\,r} = \frac{r + r^{-1} + 2|\rho_{\text{corr}}|}{r + r^{-1} + 2\rho_{\text{corr}}}.$$

From the given facts:
1. **Per-channel gate energy split ($\alpha_c^2 + \beta_c^2 = 1$):**
   With $w_c = g_c / 0.3 \sim \mathcal{N}(0, 1)$, $\beta_c = \sigma(w_c) \in [0.015, 0.984]$, and $\alpha_c^2 = 1 - \beta_c^2$, taking the expectation over $w_c \sim \mathcal{N}(0, 1)$ gives:
   $$\mathbb{E}[\beta_c^2] = \mathbb{E}[\sigma(w)^2] \approx 0.293, \qquad \mathbb{E}[\alpha_c^2] = 1 - \mathbb{E}[\beta_c^2] \approx 0.707.$$
2. **Stream and branch energies ($S_{ss}$ and $S_{nn}$):**
   - Since $n$ has unit RMS ($\frac{1}{8192}\sum_c n_c^2 = 1$) and $w_c$ is independent of $n_c$:
     $$\frac{1}{8192} S_{nn} \approx \mathbb{E}[\beta_c^2] \times 1 \approx 0.293 \implies S_{nn} \approx 2400.$$
   - For the stream $s$ (`STREAM_MEAN = 0.7`, `STREAM_SHARED = 0.9`, noise variance $1 - 0.9 = 0.1$):
     - In `dist="normal"`: $\mathbb{E}[s_c^2] = 0.7^2 + 0.9 + 0.1 = 1.49 \implies \frac{1}{8192} S_{ss} \approx 0.707 \times 1.49 \approx 1.053 \implies S_{ss} \approx 8630$, so $r = \sqrt{S_{ss}/S_{nn}} \approx \sqrt{1.053 / 0.293} \approx \mathbf{1.90}$.
     - In `dist="outliers"` ($1\%$ of channels multiplied by $10$, multiplying their square by $100$): $\mathbb{E}[s_c^2] \approx 1.49 \times (0.99 + 0.01 \times 100) = 2.965 \implies \frac{1}{8192} S_{ss} \approx 2.10$, so $r = \sqrt{S_{ss}/S_{nn}} \approx \mathbf{2.68}$.
3. **Energy-mismatch upper bound on $\kappa$ (even under adversarial anti-alignment $\rho_{\text{corr}} = -1$):**
   Because $r + r^{-1} > 2$ whenever $r \neq 1$:
   $$\kappa \le \frac{r + r^{-1} + 2}{r + r^{-1} - 2} = \left(\frac{r + 1}{r - 1}\right)^2.$$
   At the typical energy ratio $r \approx 1.90$ (normal) or $r \approx 2.68$ (outliers), **even if $\alpha\odot s$ and $\beta\odot n$ were perfectly anti-parallel ($\rho_{\text{corr}} = -1$)**, $\kappa$ is deterministically bounded by:
   $$\kappa \le \left(\frac{1.90 + 1}{1.90 - 1}\right)^2 \approx \mathbf{10.4} \quad (\text{normal}), \qquad \kappa \le \left(\frac{2.68 + 1}{2.68 - 1}\right)^2 \approx \mathbf{4.8} \quad (\text{outliers})!$$
4. **Typical size of $\kappa$ on real data:**
   Because the attention output projection $W_O$ (`dense(8192, 1024)`) is drawn independently of the stream $s$ and the gate $w$, the vectors $u_c = \alpha_c s_c$ and $v_c = \beta_c n_c$ are nearly orthogonal in $\mathbb{R}^{8192}$:
   $$\mathbb{E}[\rho_{\text{corr}}] = 0, \qquad \mathrm{Std}(\rho_{\text{corr}}) \approx \frac{1}{\sqrt{8192}} \approx 0.01105.$$
   Therefore, $|\rho_{\text{corr}}| \lesssim 0.011$ typically (and $\le 0.055$ at $5\sigma$), which gives:
   $$\boxed{\kappa_{\text{typical}} = \frac{r + r^{-1} + 2|\rho_{\text{corr}}|}{r + r^{-1} + 2\rho_{\text{corr}}} \approx 1 + \frac{2(|\rho_{\text{corr}}| - \rho_{\text{corr}})}{r + r^{-1}} \in [\mathbf{1.00,\; 1.02}] \quad (\text{and } \le \mathbf{1.05} \text{ at } 5\sigma, \text{ with } \tilde{\kappa}_{\text{typical}} \approx \mathbf{1.53}).}$$
   At $\kappa \approx 1.02$ (and $\tilde{\kappa} \approx 1.53$), the relative error in $\rho_5(s_1)$ is at most $\sim 3.7 \times 10^{-4}$ ($0.037\%$) under worst-case sequential summation and $\sim 2 \times 10^{-6}$ ($0.0002\%$) under split-$K$ / tree summation.

---

### 3. What Would $\kappa$ Have to Be for $\rho(s_1)$ Error to Reach $3\%$, and Is That Reachable?

For the relative error in $\rho_5(s_1) = \sqrt{\|s_1\|^2 / 8192 + 10^{-5}}$ to reach $3\%$ ($\varepsilon_{\rho} = 0.03$), the relative error in $\|s_1\|^2$ must reach $\varepsilon_{\|s_1\|^2} \approx 2\,\varepsilon_{\rho} = 0.06$ ($6\%$):
1. **Under the worst-case sequential bound ($\frac{1}{2}\gamma_{8196}\,\kappa = 0.03$):**
   $$\kappa_{\min,\text{seq-worst}} = \frac{0.06}{\gamma_{8196}} \approx \frac{0.06}{4.886 \times 10^{-4}} \approx \mathbf{123} \quad (\text{or } \ge \mathbf{61.4} \text{ using the looser } 2\gamma_{8196}\kappa \text{ bound}).$$
2. **Under the worst-case split-$K$ / warp-tree bound ($M_{\text{acc}} = 43$, $\gamma_{48} \approx 2.861 \times 10^{-6}$):**
   $$\kappa_{\min,\text{splitK-worst}} = \frac{0.06}{2.861 \times 10^{-6}} \approx \mathbf{2.10 \times 10^4}.$$
3. **Under empirical FP32 summation (scaling from CPU stress test E19b, where $1\%$ remaining norm $\implies \kappa \approx 2 \times 10^4$ gave $0.39\%$ error in $\rho(s_1)$):**
   $$\kappa_{\text{empirical}} \approx 2 \times 10^4 \times \frac{3.0\%}{0.39\%} \approx \mathbf{1.54 \times 10^5} \quad (\text{i.e., } \|s_1\| \text{ cancelling to } \sim \mathbf{0.36\%} \text{ of its parts}).$$

- **Is that reachable?**
  - **No — completely unreachable on the reference distribution (and on any realistic non-adversarial inputs):**
    1. Even to reach the adversarial-sign sequential threshold $\kappa = 123$, one simultaneously needs $r = \sqrt{S_{ss}/S_{nn}} \in [0.83, 1.20]$ (whereas the reference distribution has $r \approx 1.90$ normal and $r \approx 2.68$ outliers, capping $\kappa \le 10.4$) **and** a weighted cosine correlation $\rho_{\text{corr}} \le -0.984$ across $8192$ channels (an $> 88\sigma$ event when $\mathrm{Std}(\rho_{\text{corr}}) \approx 0.011$, probability $< 10^{-1700}$).
    2. Even for an unconstrained adversary who hand-crafts $s_c = -(\beta_c / \alpha_c)\,n_c$ channel-by-channel (using $\alpha_c / \beta_c \in [0.18, 67]$), the additive $\epsilon = 10^{-5}$ in $\rho_5(s_1) = \sqrt{\|s_1\|^2 / 8192 + 10^{-5}}$ bounds the effective error amplification factor at $\kappa_{\text{eff}} \le \frac{(S_{ss} + 2|S_{sn}| + S_{nn})/8192}{10^{-5}} \approx 2.7 \times 10^5$.

### 4. Explicit Rewrite Identity (O1)

**Rewrite 8 (O1 three-sum expansion of $\|s_1\|^2$):**
```text
LHS: norm_sq = sum((alpha[c] * s[c] + beta[c] * n[c]) ** 2 for c in range(8192))
RHS: norm_sq = sum((alpha[c] ** 2) * (s[c] ** 2) for c in range(8192)) + 2.0 * sum(alpha[c] * beta[c] * s[c] * n[c] for c in range(8192)) + sum((beta[c] ** 2) * (n[c] ** 2) for c in range(8192))
```

- **Exact vs. Approximate:**
  - **Exact in real arithmetic** (binomial expansion $(a+b)^2 = a^2 + 2ab + b^2$ and linearity of summation).
  - **In IEEE-754 FP32 arithmetic:** Approximately equal with relative error on $\rho_5(s_1)$ bounded by $\le \frac{1}{2}\gamma_{M_{\text{acc}}+5}\,\tilde{\kappa} \le \gamma_{M_{\text{acc}}+5}\,\kappa$, which is $\sim 10^{-6}\text{--}10^{-4}$ on real inputs ($\kappa \approx 1.00\text{--}1.02$).
- **Savings & Legality:** Allows accumulating $S_{ss}, S_{sn}, S_{nn}$ on the fly while $a = o\,W_O^T$ is computed across split-$K$ chunks, eliminating a separate barrier and full-hidden-width ($8192 \times 4\text{ B} = 32\text{ KB/token}$) read-back pass before launching the pooler/router ($\approx 1\text{--}2\,\mu\text{s}$ saved). **Legal** (no lossy `prepare()` weight modifications, no FP8 matmuls, CUDA-graph capturable).

---

## Claims

C1 | Puzzle 1 | `h[r] = g * sum(s[r, b] * sum(x[16*b + m] * c[r, 16*b + m] for m in range(16)) for b in range(256))` | exact (real) / approx (fp32 rel err <= 9.5e-7)
C2 | Puzzle 1 | `y[i] = g2 * sum(s2[i, b] * sum(inter[16*b + m] * c2[i, 16*b + m] for m in range(16)) for b in range(256))` | exact (real) / approx (fp32 rel err <= 9.5e-7)
C3 | Puzzle 1 | Pulling block scales (s, s2) out of 16-element sums saves 47,185,920 multiplies per (token, expert) pair (31,457,280 in W13 + 15,728,640 in W2) | exact
C4 | Puzzle 1 | Pulling global scales (g, g2) out of row sums saves 50,319,360 multiplies per pair vs per-weight scaling (or 3,133,440 vs per-block scaling) | exact
C5 | Puzzle 2 | `inter[j] = g * (silu(g * a_tilde[j]) * v_tilde[j])` (up-projection g moves past Step 2, saving 4,096 multiplies per pair; gate g inside sigmoid cannot move) | exact (real) / approx (fp32 rel err <= 1.2e-7)
C6 | Puzzle 2 | `inter[j] = (g ** 2) * (a_tilde[j] * sigmoid(g * a_tilde[j]) * v_tilde[j])` (linear numerator g of silu also factors out alongside up-projection g) | exact (real) / approx (fp32 rel err <= 1.2e-7)
C7 | Puzzle 3 | `rmsnorm((alpha * y_tilde) * (1.0 + w), eps) == rmsnorm(y_tilde * (1.0 + w), eps / (alpha ** 2))` for alpha = g * g2 > 0 (or g**2 * g2), saving 4,096 to 8,192 multiplies per pair | exact (real) / approx (fp32 rel err <= 1.2e-7)
C8 | Puzzle 3 | `rmsnorm((g * g2 * y_tilde) * (1.0 + w), 1e-8) ~= rmsnorm(y_tilde * (1.0 + w), 1e-8)` (dropping alpha from eps=1e-8 changes output by O(1e-8) for unit-scale y) | approx (rel err ~ 1e-8 for unit-scale y)
C9 | Puzzle 4 | `out[t, i] += (p[t, e] * rsqrt(mean(u ** 2) + eps)) * u[i]` (merging p[t, e] with rsqrt gives 1 multiply per output i, saving 4,095 multiplies per pair) | exact (real) / approx (fp32 rel err <= 8.9e-8)
C10 | Puzzle 5 | `ss = sum(sum(u[i] ** 2 for i in tile_m) for tile_m in tiles_of(4096))` (accumulating tile partial sums ss_m as W2 tiles finish eliminates 1 L2 read pass of u, saving 16 KB/pair; earliest any out[t, i] can be finalized is after all 4096 outputs of that pair finish) | exact (real) / approx (fp32 rel err <= 1.4e-6)
C11 | Puzzle 6 | `out[t, i] = (1.0 + w[i]) * sum((p[t, e] * rsqrt(mean(y[t, e] ** 2 * (1.0 + w) ** 2) + eps)) * y[t, e, i] for e in routed[t])` (moving numerator (1 + w[i]) after the expert sum saves up to 28,672 multiplies per token) | exact (real) / approx (fp32 rel err <= 4.8e-7)
C12 | Puzzle 6 | `out[t, i] ~= ((1.0 + w[i]) / sqrt(mean((1.0 + w) ** 2))) * sum(p[t, e] * rmsnorm(y[t, e], eps / mean((1.0 + w) ** 2))[i] for e in routed[t])` (pulling (1 + w) out of RMSNorm denominator too) | approx (CLT rel L2 err ~ 2.7e-3 on normal inputs, up to ~0.10 on single-channel outliers)
C13 | Puzzle 7 | At T=1, E9 (`f[t] = sum(c[s] * (bf16(y_hat[s]) @ U.T) for s in pairs[t])`) uses 8 MMA rows (same as O7/Today due to 8-row MMA padding) and 64 vs 32,768 combine FMAs/CTA, making E9 cheapest at T=1; at T=8, E9 uses 64 vs 8 MMA rows (8x) and both O7/E9 read 64-128 MiB of y_hat from L2 across 128 CTAs vs 9 MiB in Today | estimate
C14 | Puzzle 7 | E9 with bf16(y_hat) fed to MMA is not bit-identical to O7/Today (`bf16(sum c_s y_hat_s) != sum c_s bf16(y_hat_s)`), but is in the same BF16 rounding class | approx (rel L2 diff ~ 3.2e-3 << 3e-2 tol)
C15 | Puzzle 8 | Relative error of `S_ss + 2*S_sn + S_nn` in FP32 satisfies `|fl(\|\|s1\|\|^2) - \|\|s1\|\|^2| / \|\|s1\|\|^2 <= gamma_{M_acc+5} * kappa_tilde <= 2 * gamma_{M_acc+5} * kappa` (since `2 * sum\|alpha_c beta_c s_c n_c\| <= S_ss + S_nn` by Cauchy-Schwarz/AM-GM), giving rel error on rho(s1) `<= 0.5 * gamma_{M_acc+5} * kappa` for large kappa | exact (bound)
C16 | Puzzle 8 | On the reference distribution, `r = sqrt(S_ss / S_nn) ~= 1.90` (normal) or `2.68` (outliers) and `\|rho_corr\| ~ 1/sqrt(8192) ~= 0.011`, so typical `kappa in [1.00, 1.02]` (and `kappa <= ((r+1)/(r-1))**2 ~= 10.4` even if `rho_corr = -1`) | estimate
C17 | Puzzle 8 | Reaching 3% error in rho(s1) requires `kappa >= 123` (worst-case sequential adversarial rounding), `kappa ~= 2.1e4` (worst-case split-K/warp tree), or `kappa ~= 1.54e5` (empirical FP32 summation scaled from E19b), which is unreachable on the reference distribution (>88 sigma event plus energy mismatch cap `kappa <= 10.4`) | estimate
