# Pen-and-paper answer: MoE rearranging puzzles

All identities below are derived by hand. No measurements are claimed; every number is either counted from the shapes in §1 or is an explicit estimate flagged as such.

Notation: $b(k)=\lfloor k/16\rfloor$, $\mathrm{rmsnorm}(u,\epsilon)=u/\sqrt{\tfrac1n\sum u^2+\epsilon}$, $\gamma_n=\frac{nu}{1-nu}$ with $u=2^{-24}$.

---

## Puzzle 1 — pulling scales out of the sums

**Global scales come out; block scales do not (but they come out of *block* partial sums).**

$s[r,b(k)]$ depends on $k$ through $b(k)$, so it is not constant on the sum. $g$ is constant on $k$ for the whole row.

```
LHS: h[r] = sum_{k=0}^{4095} x[k] * c[r,k] * s[r,b(k)] * g13
RHS: h[r] = g13 * sum_{b=0}^{255} s[r,b] * ( sum_{k in block b} x[k] * c[r,k] )
LHS: y[i] = sum_{j=0}^{4095} inter[j] * c2[i,j] * s2[i,b(j)] * g2
RHS: y[i] = g2 * sum_{b=0}^{255} s2[i,b] * ( sum_{j in block b} inter[j] * c2[i,j] )
```

**Exact in real arithmetic** (finite-sum regrouping is an identity). In fp32 it is a reassociation, so it changes the rounding class by ~$\gamma_{13}\approx8\times10^{-7}$ relative — far inside the 1.5e-2 budget.

Better still, hoist $g_{13}$ all the way out of step 1 into the *token* vector:

```
LHS: h[r] = sum_k x[k] * c[r,k] * s[r,b(k)] * g13
RHS: h[r] = sum_k (g13 * x[k]) * c[r,k] * s[r,b(k)]
```

**Exact in real arithmetic**; one rounding of $x$ in fp32 ($\le u$ relative), and it keeps both the gate and up halves correctly scaled (see Puzzle 2, where this turns out to be the *only* clean option).

**Multiply count per pair.** Naive 3-factor dequant does 2 multiplies per weight element:

| | elements | $g$-multiplies today | after hoisting |
|---|---|---|---|
| W13 | 8192×4096 = 33,554,432 | 33,554,432 | 8,192 (per row) or 4,096 (into $x$) |
| W2 | 4096×4096 = 16,777,216 | 16,777,216 | 4,096 |
| **total** | 50,331,648 | **50,331,648** | **12,288** (or 4,096) |

Saving: **50,319,360 multiplies per pair** (99.98%).

**Bytes saved: zero.** The weights still have to be read; 28.3 MB per expert is untouched. This is the important honesty check: at T=1/ep8 we are at ~6.9 µs of HBM floor (28.3 MB ÷ 4.08 TB/s), and removing multiplies only helps if the dequant multiply is *exposed* on CUDA cores. 50.33 M multiplies ÷ ~6.7×10¹³ fp32 mul/s ≈ **0.75 µs per pair** of ALU if fully exposed; **~0 µs** if it is fused into a block-scaled tensor-core path or hidden under HBM latency. I cannot tell which without `profiles/`; treat this as the open question for this puzzle.

**Legality.** Pure algebra, no weight modification → legal; `prepare()`-free. CUDA-graph capturable (elementwise + scalar ops only). No FP8 matmul.

**On the block scale:** on Blackwell-class NVFP4 the per-16 scale is native to the MMA, so $s$ costs nothing where it is. If the kernel instead dequantizes by hand, $s$ *cannot* be hoisted into a pre-scaled $x$ (it depends on $r$, not just $k$), so the only win there is $256$ block-multiplies per row instead of 4096 per-element ones — which requires a block-scaled MMA to be worthwhile.

---

## Puzzle 2 — what survives `silu`

`silu` is not homogeneous: $\mathrm{silu}(\lambda z)=\lambda z/(1+e^{-\lambda z})\neq\lambda\,\mathrm{silu}(z)$.

With $h\to g\,h$: gate half $a\to g a$, up half $v\to g v$. Exactly one power of $g$ escapes, through the linear $v$:

```
LHS: inter[j] = silu(g13*a[j]) * (g13*v[j])
RHS: inter[j] = g13 * silu(g13*a[j]) * v[j]
```

**Exact in real arithmetic.**

The other power is trapped:

```
LHS: inter[j] = silu(g13*a[j]) * (g13*v[j])
RHS: inter[j] = g13**2 * silu(a[j]) * v[j]
```

**Not exact — unbounded relative error, up to 100%.** Exact ratio:
$$\frac{\mathrm{silu}(ga)}{\mathrm{silu}(a)}=g\cdot\frac{1+e^{-a}}{1+e^{-ga}}.$$
At $a\to+\infty$ it $\to g$; at $a\to-\infty$ it $\to g\,e^{(g-1)a}\to0$ for $g>1$. So the two agree only in the mass limit.

**Which copies can move:**
- $g_{13}$ on the **up** half ($v$): moves past step 2 linearly. ✅
- $g_{13}$ on the **gate** half ($a$): cannot move; it must be present *inside* the sigmoid's argument. ❌
- $g_2$: never has to cross step 2 — it lives entirely after step 3, and it dies at step 5 (Puzzle 3). N/A.

**Consequence.** The clean solution is not to move $g_{13}$ at all: scale $x$ once, $x'=g_{13}\odot x$ (4096 multiplies per token-expert, or 8192 per pair if done on $h$). Then both halves are already correct, `silu` sees the right argument, and no $g_{13}$ multiplies remain in either GEMM. That is Puzzle 1's second identity, and Puzzle 2 is the reason it is the *right* one.

**Savings:** all 33.55 M $g_{13}$-multiplies per pair for W13 (→ 8192 or 4096). Bytes: 0. Legal (runtime, not `prepare()`), graph-capturable.

---

## Puzzle 3 — RMSNorm kills a constant factor

For $\lambda\neq0$, using $\mathrm{mean}((\lambda u)^2)=\lambda^2\mathrm{mean}(u^2)$:

```
LHS: rmsnorm(lam*u, eps) = lam*u / sqrt(mean((lam*u)**2) + eps)
RHS: rmsnorm(u, eps/lam**2) = u / sqrt(mean(u**2) + eps/lam**2)
```

**Exact in real arithmetic for $\lambda>0$**; for $\lambda<0$ carry the sign: $\mathrm{rmsnorm}(\lambda u,\epsilon_{?})=\mathrm{sign}(\lambda)\,\mathrm{rmsnorm}(u,\epsilon/\lambda^2)$. Note the whole *vector* $n$ is identical, not merely its denominator.

Applied to step 3–5, with $u=g_2\tilde u$ where $\tilde u=\tilde y\odot(1+w)$:

```
LHS: n = rmsnorm(g2 * y_tilde * (1+w), 1e-8)
RHS: n = rmsnorm(y_tilde * (1+w), 1e-8 / g2**2)
```

**Exact in real arithmetic.** So **$g_2$ disappears entirely** — it never touches an output.

If you additionally refuse to rescale $\epsilon$ (dropping $g_2$ *and* keeping $\epsilon=10^{-8}$), it is only approximate. Exact relative perturbation:
$$\frac{n_{\text{drop}}}{n_{\text{true}}}-1=\sqrt{1+\frac{(g_2^2-1)\epsilon}{M+\epsilon}}-1,\qquad M=\mathrm{mean}(u^2).$$
With $\epsilon=10^{-8}$ and $M\sim O(1)$ that is $\lesssim10^{-8}$ — utterly negligible versus 1.5e-2. **But** it degrades badly for very small $g_2$: $g_2=10^{-4}$ gives $\epsilon'=1$ against $M\sim1$, a ~50% error. So: **rescale $\epsilon$ per expert (one divide per expert, free) rather than drop it.** Same for a `clamp` — none here, so no interaction.

**What happens to $\epsilon$:** it becomes $\epsilon/\lambda^2$, i.e. *relatively* larger. Since every scale removed makes the effective eps bigger, the safe rule is $\epsilon/g_2^2\ll M$, i.e. $g_2\gtrsim10^{-2}$; below that, keep the exact rescale (which is free anyway, and the eps is not on the critical path).

**Savings:** 4096 multiplies per pair (the $g_2$ per-element multiply) → 1. Bytes: 0. **The real win is not the multiply, it is that $g_2$ leaves the pipeline entirely**, so step 5's input needs no per-element global scale and `dropping` it makes the $\hat y$ tensor expert-scale-free. Legal (algebra on a runtime scalar), graph-capturable.

---

## Puzzle 4 — merging $p$ into the rsqrt

Today (`post_expert_norm(y,w) * p` then `index_add_`) there are **3 multiplies per output element**: by $(1+w)$, by $\mathrm{rsqrt}(\cdot)$, by $p$ — plus one for the $ss$ accumulation.

```
LHS: out[t,i] += p[t,e] * ( u[i] * rsqrt(mean(u**2) + 1e-8) )
RHS: c = p[t,e] * rsqrt(mean(u**2) + 1e-8);  out[t,i] += c * u[i]
```

**Exact in real arithmetic** (scalar multiplication is associative/commutative and $p$, $c$ are per-pair scalars). In fp it is one rounding of the scalar instead of one rounding per element — strictly *fewer* roundings, so not worse.

**Saving: 4096 multiplies per pair → 1 scalar op per pair.** Per token at 8 experts: 32,768 → 8. Bytes: 0. Legal, graph-capturable.

**Can you reach one multiply per output?** Yes, if the $(1+w)$ multiply is fused into the W2 GEMM epilogue (Puzzle 6), so the epilogue emits $u$ directly; then `out += c*u` is a single FMA. Full chain per pair: **3×4096 = 12,288 mul → 4096 FMA + 1 scalar**. Per token: 98,304 → 32,768 FMA.

---

## Puzzle 5 — can $\sum u^2$ be built up tile by tile?

**Yes, the reduction is fully incremental** — it is a nonnegative sum, so it is a plain per-tile partial:
$$\sum_{i=0}^{4095}u_i^2=\sum_{k}\sigma_k,\qquad \sigma_k=\sum_{i\in\text{tile}_k}u_i^2 .$$
Two ways to combine: `atomicAdd` into a per-pair fp32 slot (order nondeterministic → bitwise nondeterministic, still fp32-accurate), or one slot per tile + a 32-element tree reduce (**deterministic — prefer this**, since final positions come from medians of reruns, and nondeterminism costs you variance for nothing). Cost: 1 atomic per tile per pair (~32 per pair), 1 FMA per element (already counted).

**But the reduction is not the hole; the *join* is.** No output element can be *finished* until the total is known, and $u$ lives in registers spread over the tiles.

**Earliest moment `out[t,i]` can be written, per variant:**

1. **Grid barrier (today).** Every tile keeps $u$ in registers, S4 barrier, then all tiles scale-and-write. Earliest write = after the last tile of the *whole grid* drains. The barrier is grid-wide (132 CTAs) even though the true dependency is only per-token.
2. **Per-pair rendezvous.** Replace S4 with a per-pair arrival counter; the last-arriving tile of that pair computes $c_s$ and the group scales out. This shrinks the rendezvous from 132 CTAs to the ~32 tiles of one pair, and from "all pairs" to "one pair". Strictly better than (1), same results, still one launch.
3. **Defer the scale (E9/Puzzle 7).** Never materialize $c_s\hat y_s$ at all: the only consumer of $\hat y$ is a *linear* map, so $U(\sum_s c_s\hat y_s)=\sum_s c_s(U\hat y_s)$. Then $c_s$ is applied in the unpooler's epilogue and **no barrier is needed at all** — `ss` is still landing while the GEMM streams $U$. Earliest final write is at the end of the GEMM, but the *critical path* has no synchronization point in it.

Note the ordering subtleties:
- The join is per **token**, width 8 pairs (a token's 8 pairs may sit on different CTAs), not grid-wide. That is the natural granularity.
- If you can put the ss-join *behind* the U streaming (U's 6.29 MB ≈ 1.31 µs HBM floor), the join latency is hidden rather than paid.
- At T=1 the whole $\hat y$ set is 128 KB, so option 2 costs nothing in traffic and gets the same effect as (3) without changing the rounding.

**Estimate:** S4+S5 is guessed at ≤ 2 µs of the 8.6 µs fixed part (per the brief). Option 2 recovers most of the barrier part for ~0 risk; option 3 recovers all of it but changes rounding (Puzzle 7).

---

## Puzzle 6 — the other home for $(1+w)$

$(1+w)$ is a **diagonal in the output index $i$ of $y$**, constant across $(t,e)$. Three facts pin it down:

**It can go (legal, and already is):**
- **Into the W2 GEMM epilogue**, as a per-row output scale. This is *not* a weight repack — nothing is stored — so it is legal under "prepare() may only repack losslessly", and the multiply is free under the GEMM's existing write.
- **Into the cast to bf16**, producing $\hat y_s=\mathrm{bf16}((1+w)\odot y_s)$ in one fused multiply+cast. That is the natural single home for the $\hat y$ tensor the MMA consumes.
- **Its square into a precomputed 4096-vector** $q=(1+w)^2$ for the reduction: $\sum_i u_i^2=\sum_i q_i y_i^2$. Today costs 4096 (form $u$) + 4096 (square) = 8192 multiplies per pair; with $q$ it is 8192 too ($y_i^2$ then FMA with $q_i$) — **no multiply saving**, but it avoids materializing $\hat y$ before the reduction when you need $ss$ early. Exact in real arithmetic; in fp32 $q$ costs one extra rounding (relative $\le u$).

**It cannot go:**
- **Past the norm.** $\mathrm{rmsnorm}(\cdot)$ is nonlinear, so $(1+w)$ cannot be commuted to the far side — no matter how tempting "fold it into $U$" looks. Concretely $U\,\mathrm{diag}(1+w)$ would be wrong *and* would require a lossy 12-bit repack of $U$.
- **Into $p$ or the rsqrt scalar**, because those are scalars and $(1+w)$ is a 4096-vector.
- **Into $W_2$'s output rows** — forbidden by the rules, and pointless anyway: $W_2$'s bytes are unchanged, and this kernel is bandwidth-bound.

**The real distinction worth stating:** *scalars* commute with the unpooler GEMM ($U(c_s\hat y_s)=c_s U\hat y_s$, Puzzle 7/E9), *diagonals* do not. So $p$ and $\mathrm{rsqrt}$ move freely downstream; $(1+w)$ must be settled before the norm, i.e. in the GEMM epilogue.

**Savings:** 0 bytes, ~0 multiplies (fusing, not removing). Legality: epilogue folding is fine and prepare()-free; any fold into stored $W_2$ is illegal and should be rejected. Graph-capturable.

---

## Puzzle 7 — where should the MoE combine go?

Let $S=8T$ pair rows, $\hat y$ fp32 4096-wide = **16 KB/row**; $U$ slab = 1024 rows × 4096 × 1.5 B = **6.29 MB**, and with 128 CTAs each owning 8 rows, **48 KB of $U$ per CTA** (no duplication). $m$ is $T$ rows = $16T$ KB.

One structural fact dominates everything: **a row-parallel GEMM needs the *whole* B operand in every CTA.** Today B is $m$ ($16T$ KB/CTA). In O7 and E9 B becomes $\hat y$ ($16S=128T$ KB/CTA) — so both pay **128× duplication of $\hat y$** into L2.

| | today T=1 | O7 T=1 | E9 T=1 | today T=8 | O7 T=8 | E9 T=8 |
|---|---|---|---|---|---|---|
| $U$ / CTA | 48 KB | 48 KB | 48 KB | 48 KB | 48 KB | 48 KB |
| $\hat y$ / CTA | — | 128 KB | 128 KB | — | 1 MB | 1 MB |
| $m$ / CTA | 16 KB | — | — | 128 KB | — | — |
| **total / CTA** | **64 KB** | **176 KB** | **176 KB** | **176 KB** | **1.05 MB** | **1.05 MB** |
| ss / CTA | — | 8 f | 8 f | — | 64 f | 64 f |
| **total, 128 CTAs** | **8.0 MB** | **22 MB** | **22 MB** | **22.3 MB** | **134 MB** | **134 MB** |
| S4+S5 in MoE | yes, 0.13 MB | deleted | deleted | yes, 1 MB | deleted | deleted |
| MMA M (rows) | 1024 | 1024 | 1024 | 1024 | 1024 | 1024 |
| MMA N (pad 8) | 8 | 8 | **8** | 8 | 8 | **64** |
| MMA MFLOP | 67 | 67 | **67** | 67 | 67 | **537** |
| launches | 2 | 2 | 2 (1 if fused) | 2 | 2 | 2 (1 if fused) |
| grid barriers | **1** | 0 | 0 | **1** | 0 | 0 |

(All MMA numbers are exact counts, $2\cdot1024\cdot4096\cdot N$; the ~0.1–0.3 µs and ~1.5–2 µs conversions are estimates.)

**Reading the table:**

- **T = 1.** E9's N is exactly the MMA pad, so its GEMM is *free* — identical work to today. Both O7 and E9 pay +13.7 MB of L2 re-reads (≈1.4 µs at ~10 TB/s) to delete a barrier worth ≤2 µs and an S5 worth 0.13 MB. Net: **≈ break-even, 0 to +0.5 µs (≤ +0.3%)**, and O7 ≈ E9 because at T=1 the redundant $m$-build is 8×4096 = 32 K madds per CTA, i.e. nothing.
- **T = 8.** Both are **clearly worse**: +112 MB of L2 traffic ≈ +11 µs against today's 22.3 MB. O7 at least keeps the MMA at N=8; E9 additionally pays 8× the MMA (537 vs 67 MFLOP ≈ +1.5 µs). **E9 without a better decomposition loses at T=8.**
- **The fix that makes E9 viable.** Split K (the 4096 columns) across CTAs instead of rows. Then no CTA needs all of $\hat y$: it is read **once**, 1 MB at T=8, and the price is a split-K reduction of a $[1024,T]$ fp32 accumulator (64 KB — trivial). With split-K, E9 at T=8 becomes: 1 launch, 0 barriers, 1 MB $\hat y$, 6.29 MB $U$, 537 MFLOP MMA — plausibly better than today's 4.6 µs measured. **E9+split-K is the only version with a real shot.**

**Is E9 exact?** In real arithmetic, **yes** — it is pure linearity, $U\!\left(\sum_s c_s\hat y_s\right)=\sum_s c_s(U\hat y_s)$, and $c_s$ in the fp32 epilogue is exact per scalar. In floating point it is **not the same rounding class**: today one bf16 quantization is applied to the already-summed $m$, giving $\sim2^{-9}$ relative on $m$; E9 quantizes each $c_s\hat y_s$ separately, so the errors add in quadrature,
$$\frac{\|\delta m\|}{\|m\|}\approx2^{-9}\cdot\frac{\sqrt{\sum_sc_s^2\|\hat y_s\|^2}}{\|m\|}\approx 2^{-9}\sqrt{S}\approx2.8\times2^{-9}\approx5.5\times10^{-3}$$
for $S=8$ roughly independent directions — **~2.8× worse than today, same class, one bf16 quantization either way**, comfortably inside the 3% decode / 1.5% MoE budgets but consuming a real fraction of them.

**Verdict.** At T=1, O7 and E9 are **not worth the risk**: expected gain ≤ +0.3%, i.e. below the run-to-run variance the final medians are taken over. At T=8, O7 and plain E9 **lose**. E9 + split-K is the only variant I'd attempt, and only after measuring that S4+S5 really is ≥1.5 µs of the 8.6 µs fixed part. My estimate for the whole idea (≤ +0.7%) is consistent with it being marginal, not free.

---

## Puzzle 8 — error bound for the O1 cancellation

Let
$$S_{ss}=\sum_c\alpha_c^2s_c^2,\quad S_{sn}=\sum_c\alpha_c\beta_cs_cn_c,\quad S_{nn}=\sum_c\beta_c^2n_c^2,\quad \Sigma_{sn}=\sum_c|\alpha_c\beta_cs_cn_c|,$$
$$\sigma^2:=\|s_1\|^2=S_{ss}+2S_{sn}+S_{nn},\qquad \boxed{\ \kappa:=\frac{S_{ss}+2\Sigma_{sn}+S_{nn}}{\sigma^2}\ }$$

**Step 1 — term generation.** Each term needs $\alpha_c^2$, $\beta_c^2$, $s_c^2$ (or $n_c^2$), plus $n_c=a_c/\rho_8$ whose $\rho_8$ carries $\sim u$. Each term has relative error $\le C_tu$ with $C_t\lesssim4$; weighted by $|a_c|$ this contributes $\le C_tu\sum|a_c|=C_tu\,\kappa\sigma^2$.

**Step 2 — summation.** For a tree / split-K reduction over $n=8192$ terms in $L$ partials, $\le(\gamma_{13}+\gamma_L)\kappa\sigma^2\approx13u\,\kappa\sigma^2$. For naive sequential accumulation the factor is $nu\approx8192u=4.9\times10^{-4}$ for the same $\kappa$.

**Combined bound:**
$$\frac{|\hat\sigma^2-\sigma^2|}{\sigma^2}\le\big(C_t+\gamma_{13}+\gamma_L\big)\kappa\;\approx\;16u\,\kappa,\qquad u=2^{-24}.$$

**Step 3 — propagate to $\rho_5$.** With $\rho_5=\sqrt{\sigma^2/8192+\epsilon}$,
$$\frac{|\hat\rho_5-\rho_5|}{\rho_5}=\frac12\cdot\frac{\sigma^2/8192}{\sigma^2/8192+\epsilon}\cdot\frac{|\delta\sigma^2|}{\sigma^2}\le \frac12\cdot16u\,\kappa=\boxed{8u\kappa=4.77\times10^{-7}\kappa}$$
(the factor $\tfrac12$ from the square root; $\epsilon$ only ever *shrinks* the error, so the worst case is $M:=\sigma^2/8192\gg\epsilon$).

**Step 4 — bound $\kappa$.** Since $\alpha,\beta>0$ and $\Sigma_{sn}\ge S_{sn}$,
$$\kappa \;=\;1+\frac{2(\Sigma_{sn}-S_{sn})}{\sigma^2}\;=\;1+\frac{4\sum_{c:\,s_cn_c<0}\alpha_c\beta_c|s_cn_c|}{\sigma^2}.$$
So **$\kappa$ is exactly the anti-aligned cross-energy, normalized.** Consequences:

- **$\kappa=1$ for perfectly aligned $s,n$.** If $n_c=s_c/\mathrm{rms}(s)$, then $\sigma^2=\sum(\alpha+\beta)^2s_c^2=S_{ss}+2\Sigma_{sn}+S_{nn}$ and $\kappa=1$. $\kappa\ge1$ always.
- **Cauchy–Schwarz:** $\Sigma_{sn}\le\sqrt{S_{ss}S_{nn}}$, hence
$$\kappa\le1+\frac{2\sqrt{S_{ss}S_{nn}}}{\sigma^2}.$$

Numerically, with $\alpha^2+\beta^2=1$, $w\sim N(0,1)$: $E[\beta^2]\approx0.286$, $E[\alpha^2]\approx0.714$; $\sum n_c^2=8192$ exactly; $\sum s_c^2\approx8192\kappa_s$, $\kappa_s\in[1,2]$:
$$S_{ss}\approx5850\kappa_s,\quad S_{nn}\approx2343,\quad \sqrt{S_{ss}S_{nn}}\approx3700\sqrt{\kappa_s}.$$
- **Aligned (real data, since $s$ has a dominant mean direction of weight 0.7 and $n$ inherits it):** $\sigma^2\ge S_{ss}+S_{nn}$, so $\kappa\lesssim1+\frac{7400}{8193}\cdot\sqrt{\kappa_s}\approx\mathbf{1.8\text{–}1.9}$. Then the $\rho_5$ error is $\le 9\times10^{-7}\approx10^{-4}\%$.
- **Maximally anti-aligned within C–S ($\Sigma_{sn}=3730$):** $\sigma^2\approx5800-7460+2343=683$, $\kappa\approx15600/683\approx\mathbf{23}$ → error $1.1\times10^{-5}$.
- **E19b's synthetic 1% cancellation:** $\sigma^2=10^{-4}\times$parts $\approx1.56$, so $\kappa\approx\mathbf{10^4}$ under the plain bound → predicted error $4.8\times10^{-3}$ vs the **measured 0.39%**. (Caveat: at $\kappa=100$ the plain bound predicts only 0.005%, so the effective constant in that regime is ~80× larger than $C_t+13$; most likely per-channel cancellation is deeper than sum-level cancellation. Calibrate pessimistically to $C_{\rm eff}\approx1280u$.)

**What $\kappa$ does 3% need?**

| summation scheme | bound scale | $\kappa$ needed for 3% in $\rho_5$ |
|---|---|---|
| fp32 split-K / tree (as built) | $8u\kappa$ | $\approx6.3\times10^4$ |
| pessimistic calibration | $640u\kappa$ | $\approx8\times10^2$ |
| naive sequential fp32 | $\tfrac12nu\kappa$ | $\approx1.2\times10^2$ |

**Is it reachable?** **No, not for the first two.** The first requires $s_1$ to cancel to $\sim1.6$ parts in $10^5$ of its constituent magnitudes on *essentially every one of 8192 channels simultaneously*; the second to ~0.1%. $\alpha,\beta$ come from an iid Gaussian gate and $n$ is a normalized attention output, so alignment is the generic case: the data give $\kappa\lesssim2$, i.e. **a 400×–30,000× margin**, and even E19b's adversarial 1% construction lands at 0.39% — still 8× inside the 3% budget.

**Two engineering conclusions, which are the point of the exercise:**
1. **The split-K/tree reduction is load-bearing.** Under naive sequential fp32 accumulation the 3% threshold drops to $\kappa\approx120$ — and E19b's $\kappa\sim10^4$ would then give a ~250% error. Do not "optimize" the partial sums into one long fp32 accumulator, and do not move $S_{ss},S_{sn},S_{nn}$ to bf16/tf32-style precision. (A bf16 accumulate would have $u=2^{-8}$ and would be catastrophic here.)
2. **The $\epsilon$ floor is a genuine safety net, not a nuisance.** When cancellation pushes $\mathrm{RMS}(s_1)\lesssim\sqrt{\epsilon}=3\times10^{-3}$, the error in $\rho_5$ *saturates* (the $\epsilon$ term dominates the denominator), so deep cancellation self-limits. Removing the $\epsilon$ term to "simplify" would remove that net for no measurable gain.

---

## Claims

```
C1  | 1 | h[r] = g13 * sum_b s[r,b] * sum_{k in b} x[k]c[r,k] instead of sum_k x[k]c[r,k]s[r,b(k)]g13 | exact in real arithmetic (fp reassoc ~8e-7 rel)
C2  | 1 | y[i] = g2 * sum_b s2[i,b] * sum_{j in b} inter[j]c2[i,j] | exact in real arithmetic
C3  | 1 | hoisting g13 into x (x' = g13*x) is equivalent and is the only clean form because of Puzzle 2 | exact in real arithmetic (one rounding of x, <= u)
C4  | 1 | g-hoisting saves 50,319,360 of 50,331,648 multiplies per pair (50,331,648 -> 12,288) | exact count
C5  | 1 | bytes saved by g-hoisting = 0; 28.3 MB/expert still read | exact count
C6  | 1 | exposed-ALU saving from g-hoisting is 0..0.75 us per pair (50.33 M mul at ~6.7e13 fp32 mul/s), unknown without profiles | estimate, uncertain
C7  | 1 | block scale s cannot be hoisted out of a row sum (depends on r); it is native to a block-scaled MMA | statement (exact)
C8  | 2 | inter = silu(a)*v; inter_target = silu(g13*a)*(g13*v) = g13 * silu(g13*a) * v | exact in real arithmetic
C9  | 2 | inter = g13**2 * silu(a)*v is FALSE; ratio = g*(1+e^-a)/(1+e^-ga), error 0..100% | not exact, unbounded relative error
C10 | 2 | of the two g13 copies around step 2, the up-half copy passes linearly, the gate-half copy is trapped inside silu; g2 never crosses step 2 | statement (exact)
C11 | 3 | rmsnorm(lam*u, eps) == rmsnorm(u, eps/lam**2) as vectors | exact in real arithmetic for lam>0 (sign(lam) for lam<0)
C12 | 3 | g2 disappears entirely: rmsnorm(g2*u_tilde, 1e-8) == rmsnorm(u_tilde, 1e-8/g2**2) | exact in real arithmetic
C13 | 3 | dropping g2 while keeping eps=1e-8: rel error = sqrt(1+(g2^2-1)*eps/(M+eps))-1 ~ 1e-8 for M~1 | approximate, <= ~1e-8 relative
C14 | 3 | dropping g2 is unsafe for g2 <~ 1e-2 (eps/g2^2 comparable to M); rescale eps per expert instead (free) | estimate/threshold
C15 | 3 | eps must not be deleted: it is the safety net for deep cancellation (see C34) | statement
C16 | 4 | out += p * (u * rsqrt(mean(u**2)+1e-8))  ==  (p * rsqrt(mean(u**2)+1e-8)) * u | exact in real arithmetic
C17 | 4 | merging p into the rsqrt scalar saves 4096 multiplies per pair (32768 -> 8 per token at 8 experts) | exact count
C18 | 4 | with (1+w) fused into the GEMM epilogue the chain is 12288 mul -> 4096 FMA + 1 scalar per pair | exact count
C19 | 5 | sum u^2 is decomposable into per-tile partials; combine with per-tile slots + tree reduce (deterministic), not atomicAdd (nondeterministic) | statement (exact)
C20 | 5 | no out[t,i] can be finished until that token's full sum lands; the join is per-token (8 pairs), not grid-wide | statement (exact)
C21 | 5 | grid barrier can be replaced by a per-pair arrival counter with identical results and no L2 round-trip | statement, same rounding class
C22 | 5 | deferring c_s via linearity removes the barrier from the critical path entirely; E9 form is exact in real arithmetic | exact in real arithmetic (bf16 class differs, see C31)
C23 | 6 | (1+w) legal homes: W2 GEMM epilogue output scale, and a fused bf16 cast of y_hat; also precompute q=(1+w)^2 for the ss reduction | exact (q costs one extra rounding, <= u)
C24 | 6 | (1+w) cannot pass the rmsnorm (nonlinear); folds into stored W2 or U are illegal (lossy repack) and save 0 bytes | statement (exact)
C25 | 6 | scalars (p, rsqrt) commute with the unpooler GEMM; the diagonal (1+w) does not | statement (exact)
C26 | 6 | net multiply saving from puzzle 6 alone = 0 (fusion, not removal); precomputed q is a wash at 8192 mul/pair | exact count
C27 | 7 | per-CTA B-operand bytes: today 16T KB; O7 and E9 both 128T KB (8x more) due to whole-B duplication in 128 CTAs | exact count
C28 | 7 | totals (128 CTAs): today 8.0 MB (T=1) / 22.3 MB (T=8); O7 and E9 22 MB (T=1) / 134 MB (T=8) | exact count
C29 | 7 | MMA N (pad 8): T=1 today 8, O7 8, E9 8 (free); T=8 today 8, O7 8, E9 64 (537 vs 67 MFLOP) | exact count
C30 | 7 | T=1: O7 and E9 are break-even at best (+13.7 MB L2 ~ 1.4 us vs <=2 us barrier removed), i.e. <= +0.3%, not worth the risk | estimate
C31 | 7 | T=8: O7 and plain E9 lose by ~+11 us of L2; E9 is exact in real arithmetic but has a different rounding class, ~2.8x worse in the bf16 term (~5.5e-3 vs ~2e-3 rel on m) | estimate for the us; the 2.8x factor is exact count
C32 | 7 | only E9 + split-K over the 4096 columns avoids the y_hat duplication (1 MB at T=8) and is worth attempting | statement + estimate
C33 | 8 | rel error of ||s1||^2 via S_ss+2S_sn+S_nn <= 16u*kappa with tree/split-K summation, u=2^-24 | bound (approximate, constant estimated)
C34 | 8 | rel error of rho_5 <= 8u*kappa = 4.77e-7 * kappa | bound (derived from C33)
C35 | 8 | kappa = 1 + 4*sum_{s_c n_c<0} alpha_c beta_c |s_c n_c| / sigma^2  (exactly the anti-aligned cross-energy) | exact identity
C36 | 8 | kappa <= 1 + 2*sqrt(S_ss*S_nn)/sigma^2; for aligned data kappa <~ 1.9; maximal anti-alignment gives ~23 | bound + typical estimate
C37 | 8 | 3% error in rho_5 needs kappa ~ 6.3e4 (tree), ~8e2 (pessimistic calibration), ~1.2e2 (naive sequential) | estimate (from C33/C34)
C38 | 8 | real data give kappa <~ 2, a 400x-30000x margin; E19b's 1% cancellation gives 0.39% measured vs 4.8e-3 predicted at kappa=1e4 | estimate, consistent
C39 | 8 | the fp32 split-K/tree reduction is load-bearing: naive sequential accumulation would make kappa~1e4 fail catastrophically | statement (from C37)
```

**Open uncertainties I am not claiming:** whether the current kernel's dequant multiply is exposed on CUDA cores (decides whether Puzzle 1's 0.75 µs/pair is real); the actual measured size of S4+S5 inside the 8.6 µs fixed part; whether the scored shapes weight T=1 or T=8 more; and the ~80× looseness of the Puzzle-8 constant in the E19b regime.
