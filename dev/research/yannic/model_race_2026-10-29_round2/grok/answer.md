**Final answer:** \(g\) and \(g_2\) factor out of the full sums in steps 1 and 3. The block scales \(s\) and \(s_2\) factor out of each 16-wide partial sum only. The codes \(c\) and \(c_2\) stay inside every product. That drops **97,505,280** scale multiplies per (token, expert) pair. Weight bytes, passes, and expected wait time stay the same. The identity is exact in real arithmetic and legal as a runtime rewrite.

## Puzzle 1

Step 1 reduces over \(k\). Step 3 reduces over \(j\). A scale leaves a sum exactly when it does not depend on that index.

\(g\) is one fp32 per expert, constant across every \(k\) and every W13 row. \(g_2\) is one fp32 per expert, constant across every \(j\) and every \(W_2\) row. \(s[r, b]\) and \(s_2[i, b]\) are constant on a block of 16 reduction positions and change from block to block, so they leave the inner block sum and stay inside the sum over the 256 blocks. \(c[r,k]\) and \(c_2[i,j]\) change on every weight, so they stay in the inner product. The activation (\(x\) or \(\mathrm{inter}\)) stays there too.

```
LHS: h[r] = sum(x[k] * c[r,k] * s[r, k // 16] * g for k in 0..4095)
RHS: h[r] = g * sum(s[r,b] * sum(x[k] * c[r,k] for k in 16*b .. 16*b+15) for b in 0..255)
```

Exact in real arithmetic. Claim **C1**.

```
LHS: y[i] = sum(inter[j] * c2[i,j] * s2[i, j // 16] * g2 for j in 0..4095)
RHS: y[i] = g2 * sum(s2[i,b] * sum(inter[j] * c2[i,j] for j in 16*b .. 16*b+15) for b in 0..255)
```

Exact in real arithmetic. Claim **C2**.

Block scales alone, same exactness. Claim **C3**.

```
LHS: sum(x[k] * c[r,k] * s[r, k // 16] for k in 0..4095)
RHS: sum(s[r,b] * sum(x[k] * c[r,k] for k in 16*b .. 16*b+15) for b in 0..255)
```

```
LHS: sum(inter[j] * c2[i,j] * s2[i, j // 16] for j in 0..4095)
RHS: sum(s2[i,b] * sum(inter[j] * c2[i,j] for j in 16*b .. 16*b+15) for b in 0..255)
```

\(c\) and \(c_2\) have no such identity. Claim **C4**.

**Multiply count (exact integer from the shapes, baseline = one multiply by the block scale and one by the global scale on every summand).** Per pair:

| scale | inside the sum | after factoring | saved |
|---|---:|---:|---:|
| \(g\) | \(8192 \times 4096 = 33{,}554{,}432\) | \(8192\) | \(33{,}546{,}240\) |
| \(s\) | \(33{,}554{,}432\) | \(8192 \times 256 = 2{,}097{,}152\) | \(31{,}457{,}280\) |
| \(g_2\) | \(4096 \times 4096 = 16{,}777{,}216\) | \(4096\) | \(16{,}773{,}120\) |
| \(s_2\) | \(16{,}777{,}216\) | \(4096 \times 256 = 1{,}048{,}576\) | \(15{,}728{,}640\) |
| **total** | **100,663,296** | **3,158,016** | **97,505,280** |

The \(50{,}331{,}648\) code–activation multiply-adds stay. The cheapest exact schedule is: scale each block partial by \(s\) (or \(s_2\)), then scale the finished row by \(g\) (or \(g_2\)). Forming \(s \cdot g\) on every block and then scaling by that product uses more multiplies (\(2 \times 2{,}097{,}152\) on W13) than \(s\) per block plus \(g\) per row. Claim **C5**.

**Bytes, passes, time.** Packed traffic is unchanged: codes plus block scales are still \(28{,}311{,}552\) bytes, plus 8 bytes for \(g\) and \(g_2\). Factoring changes where the multiply sits, so it removes no load and no kernel launch. The brief already puts one expert at about \(6\,\mu s\) of weight traffic and treats the MACs as the cheap part. These scale multiplies are the same kind of work. I have no device FLOP/s figure, so I do not convert \(97{,}505{,}280\) into microseconds. Expected wall-time change from the count alone: none. Not measured. Claim **C6**.

**Finite precision.** The two sides match in real arithmetic. In floating point, scaling a sum differs from scaling each addend, by an accumulation-order gap on the order of a 16-term or 4096-term sum. I have not measured it. It is a rounding difference of the same class as the original dot product, far under the judge’s \(1.5 \times 10^{-2}\) relative L2 cap if the partial sums are the ordinary ones. I do not claim a tighter bound.

**Legal.** Runtime factoring does not rewrite stored weights. It is not an FP8 matmul. Shapes are static, so it is CUDA-graph capturable. Multiplying the fp8 block scales by \(g\) inside `prepare()` is a different move: fp8 cannot hold \(s \cdot g\) in general, so that repack is lossy and the prepare rule forbids it. Claim **C7**.

I have not checked this against `reference.py` or the current kernel. The kernel may already apply block scales on partial sums.

**Final answer:** The up-half \(g\) passes straight through the product. The gate-half \(g\) stays inside \(\mathrm{silu}\). Splitting \(\mathrm{silu}(z)=z\cdot\sigma(z)\) peels that gate factor into a second linear \(g\), so exactly
\[\mathrm{inter}[j]=g^{2}\,\hat a[j]\,\sigma(g\,\hat a[j])\,\hat v[j].\]
The \(g\) inside \(\sigma\) stays. This deletes no multiplies, bytes, passes, or time; it only leaves a uniform \(g^{2}\) on \(\mathrm{inter}\). Replacing \(\mathrm{silu}(g\hat a)\) by \(g\cdot\mathrm{silu}(\hat a)\) is false (17% on the hand point \(g=2,\hat a=1\); unbounded for large negative gates).

## Puzzle 2

Puzzle 1 leaves one shared expert scale on both halves of \(h\):

\[
a[j]=g\,\hat a[j],\qquad v[j]=g\,\hat v[j],\qquad
\hat a[j]=\hat h[j],\qquad \hat v[j]=\hat h[j+4096].
\]

\(\mathrm{silu}(z)=z/(1+e^{-z})=z\,\sigma(z)\) with \(\sigma(z)=1/(1+e^{-z})\). The up half only multiplies, so that copy of \(g\) comes out of step 2 intact.

```
LHS: inter[j] = silu(g * a_hat[j]) * (g * v_hat[j])
RHS: inter[j] = g * silu(g * a_hat[j]) * v_hat[j]
```

Exact in real arithmetic, for every real \(g\). Claim **C8**.

The same identity with the product form of \(\mathrm{silu}\) moves both linear factors out and leaves one \(g\) as the sigmoid argument:

```
LHS: inter[j] = silu(g * a_hat[j]) * (g * v_hat[j])
RHS: inter[j] = (g * g) * a_hat[j] * sigmoid(g * a_hat[j]) * v_hat[j]
```

Exact in real arithmetic. \(g \cdot g\) is one scalar per expert. It multiplies every \(j\), so it is a uniform scale on the whole \(\mathrm{inter}\) vector. Claim **C9**.

The copy inside the exponential has no exact exit. This rewrite is rejected:

```
LHS: silu(g * a_hat[j])
RHS: g * silu(a_hat[j])
```

```
LHS: silu(g * a_hat[j]) * (g * v_hat[j])
RHS: (g * g) * silu(a_hat[j]) * v_hat[j]
```

Claim **C10**: both are false in real arithmetic whenever \(g\neq 1\) and \(\hat a[j]\neq 0\). The pointwise ratio (true ÷ rejected) is

\[
\frac{1+e^{-\hat a[j]}}{1+e^{-g\,\hat a[j]}}.
\]

Hand check, not a model measurement: \(g=2\), \(\hat a=1\), \(\hat v=1\). True value \(4\,\sigma(2)=4/(1+e^{-2})\approx 3.523\). Rejected value \(4\,\mathrm{silu}(1)=4/(1+e^{-1})\approx 2.924\). Relative gap \(\approx 0.170\).

For \(\hat a\to -\infty\) and \(g\neq 1\) the ratio behaves as \(e^{(g-1)\hat a}\) and goes to \(0\) or \(+\infty\). A single global scale is not near \(1\) in general, so this is outside the judge’s \(1.5\times 10^{-2}\) band on some inputs. No distribution of \(g\) or of gate activations was measured here.

**What remains in front of the nonlinearity.** Forming the sigmoid argument still multiplies all \(4096\) gate lanes by \(g\). That multiply is required for exactness. Block scales \(s[r,b]\) are already inside \(\hat a[j]\) and \(\hat v[j]\); they are not uniform in \(j\), and the gate ones sit under \(\mathrm{silu}\) the same way \(g\) does.

**Saving.** Counting scale multiplies per pair:

| schedule | multiplies by \(g\) |
|---|---:|
| scale both halves, then \(\mathrm{silu}(a)\cdot v\) | \(8192\) |
| C8 or C9, and apply the outer \(g\) or \(g^{2}\) to \(\mathrm{inter}\) immediately | \(4096\) gate \(+\) \(4096\) on \(\mathrm{inter}\) \(= 8192\) |
| C9, and keep \(g^{2}\) as a scalar tag for a later stage | \(4096\) now, \(4096\) relocated, none deleted |

Bytes: \(0\). The kernel still reads the same packed \(W_{13}\). Passes: \(0\). A deferred \(g^{2}\) is one fp32 per expert (\(4\) bytes of bookkeeping). Wall time: \(0\,\mu s\) expected beside the \(\sim 6\,\mu s\) weight load. Not measured. Claim **C11**.

**Legal.** Runtime association only. Stored NVFP4 codes and fp8 block scales stay as they are. No FP8 matmul. Static per-lane elementwise math, so it is CUDA-graph capturable. Multiplying \(g\) into the fp8 block scales in `prepare()` is lossy, so the prepare rule forbids that shortcut. Claim **C12**.

In fp32, C8 and C9 match the reference argument of \(\mathrm{silu}\) (the scaled gate \(g\hat a\)). They differ from the written formula only by multiply association, a few ulps, not by a change of the sigmoid input. Overflow behavior of \(\exp\) is the same as \(\mathrm{silu}(g\hat a)\) in the reference. Not measured on device.

**Final answer:** A constant \(\alpha\neq 0\) on every lane of \(y\) cancels in the post-expert RMSNorm up to \(\mathrm{sign}(\alpha)\), and \(\varepsilon\) becomes \(\varepsilon/\alpha^{2}\). The linear scales are that constant: \(\alpha=g^{2} g_{2}\). For \(g\neq 0\) and \(g_{2}>0\),

`rmsnorm(g**2 * g2 * y_hat * (1+w), 1e-8) == rmsnorm(y_hat * (1+w), 1e-8/(g**4 * g2**2))`.

The outer \(g^{2}\) and \(g_{2}\) survive only inside \(\varepsilon\). The \(g\) inside \(\sigma\), the block scales, and \((1+w)\) stay. Exact in real arithmetic, legal, 8192 fewer multiplies per pair, 0 bytes, 0 passes. Time not measured. Keeping the original \(\varepsilon\) is a different function.

## Puzzle 3

Reference shape, with \(\mathrm{mean}\) over the 4096 output lanes and \(\varepsilon=10^{-8}\):

\[
u[i]=y[i]\,(1+w[i]),\qquad
n[i]=u[i]\cdot\mathrm{rsqrt}\big(\mathrm{mean}(u^{2})+\varepsilon\big).
\]

Let \(y=\alpha y_{0}\) on every lane, \(\alpha\neq 0\), and write \(u_{0}[i]=y_{0}[i]\,(1+w[i])\). Then \(u=\alpha u_{0}\) and

\[
\mathrm{mean}(u^{2})+\varepsilon=\alpha^{2}\,\mathrm{mean}(u_{0}^{2})+\varepsilon
= \alpha^{2}\Big(\mathrm{mean}(u_{0}^{2})+\frac{\varepsilon}{\alpha^{2}}\Big),
\]

so

\[
n[i]=\frac{\alpha\,u_{0}[i]}{|\alpha|\,\sqrt{\mathrm{mean}(u_{0}^{2})+\varepsilon/\alpha^{2}}}
=\mathrm{sign}(\alpha)\,u_{0}[i]\cdot\mathrm{rsqrt}\big(\mathrm{mean}(u_{0}^{2})+\varepsilon/\alpha^{2}\big).
\]

```
LHS: (alpha * y0 * (1+w)) * rsqrt(mean((alpha * y0 * (1+w))**2) + eps)
RHS: sign(alpha) * (y0 * (1+w)) * rsqrt(mean((y0 * (1+w))**2) + eps/(alpha*alpha))
```

Exact in real arithmetic for every \(\alpha\neq 0\). The lane weights \((1+w)\) stay on both sides, inside the square mean. Claim **C13**.

From puzzles 1–2 the uniform piece of the expert is exactly such an \(\alpha\). With

\[
\mathrm{inter\_hat}[j]=\hat a[j]\,\sigma(g\,\hat a[j])\,\hat v[j],
\]
\[
y_{\mathrm{hat}}[i]=\sum_{b} s_{2}[i,b]\sum_{j\in b}\mathrm{inter\_hat}[j]\,c_{2}[i,j],
\]

linearity of the down-projection gives \(y=(g\cdot g\cdot g_{2})\,y_{\mathrm{hat}}\) in real arithmetic. Here \(g\cdot g\geq 0\), so \(\mathrm{sign}(\alpha)=\mathrm{sign}(g_{2})\) when \(g\neq 0\).

```
LHS: p * post_expert_norm((g*g)*g2 * y_hat, w)    # eps = 1e-8
RHS: (p * sign(g2)) * (y_hat * (1+w)) * rsqrt(mean((y_hat*(1+w))**2) + 1e-8/((g*g)*g2)**2)
```

Exact for \(g\neq 0\), \(g_{2}\neq 0\). For the usual positive scales, \(\mathrm{sign}(g_{2})=+1\) and \(p\) is unchanged:

```
LHS: rmsnorm((g**2) * g2 * y_hat * (1+w), 1e-8)
RHS: rmsnorm(y_hat * (1+w), 1e-8/(g**4 * g2**2))
```

Exact in real arithmetic. Claim **C14**.

So \(g_{2}\) and the outer \(g^{2}\) disappear from every lane. They remain only as the scalar

\[
\varepsilon_{\mathrm{eff}}=10^{-8}/(g^{4} g_{2}^{2})=10^{-8}/(g^{2} g_{2})^{2}.
\]

What stays in the value that is normalized:

- \(g\) inside \(\sigma(g\hat a)\). That copy never became a uniform multiplier of \(y\).
- Block scales \(s\) and \(s_{2}\), and the codes. \(s_{2}\) depends on the output lane and the block, so it is inside \(y_{\mathrm{hat}}\), not a single \(\alpha\).
- \((1+w[i])\), lane by lane, on both sides of C13.
- \(p\), after the norm. A negative \(g_{2}\) contributes only \(\mathrm{sign}(g_{2})\) on the scalar \(p\).

If \(g=0\) or \(g_{2}=0\), then \(y=0\) and \(n=0\). That case is exact and does not evaluate \(\varepsilon/\alpha^{2}\). Claim **C15**.

Rejected, because \(\varepsilon\) does not factor out of the square root:

```
LHS: rmsnorm(alpha * u0, eps)
RHS: rmsnorm(u0, eps)          # eps left unchanged; also drops sign(alpha)
```

The two sides differ by the positive scale \(\sqrt{(m+\varepsilon/\alpha^{2})/(m+\varepsilon)}\), where \(m=\mathrm{mean}(u_{0}^{2})\). That factor is 1 for every \(m\) only when \(|\alpha|=1\). Hand values, not a checkpoint measurement: \(m=\varepsilon=10^{-8}\), \(\alpha=2\) gives \(\sqrt{0.625}\approx 0.791\), about 21% relative, past the \(1.5\times 10^{-2}\) judge line. The same \(\alpha\) with \(m=1\) gives a relative gap near \(4\times 10^{-9}\). The error is data-dependent. I do not claim the unadjusted map is inside tolerance. Claim **C16**.

**Saving.** Against the factored schedule that still multiplies the 4096 up/inter lanes by \(g^{2}\) and the 4096 down lanes by \(g_{2}\), both vector scales go away. The 4096 gate multiplies that build \(\sigma(g\hat a)\) stay. Incremental cost per pair: **8192** fewer multiplies, plus a few scalar ops for \(\varepsilon_{\mathrm{eff}}\) and \(\mathrm{sign}(g_{2})\). Weight bytes: **0** (same packed expert; \(g\) and \(g_{2}\) were already 8 bytes). Passes / launches: **0**. The norm reduction was already required. Wall time: not measured. 8192 arithmetic ops sit next to a 28.3 MB weight read (\(\sim 6\,\mu\mathrm{s}\) at the brief’s 4.8 TB/s), so I do not claim a microsecond win. Claim **C17**.

**Legal.** Runtime algebra on the values the kernel already computes. Stored codes and fp8 block scales are untouched, so this is not a lossy `prepare()` fold, and folding \(\alpha\) into \(W_{2}\) is unnecessary as well as illegal. No FP8 matmul. \(\varepsilon_{\mathrm{eff}}\) is a per-expert scalar from constants known when the graph is captured, and the norm shape does not depend on data, so the rewrite is CUDA-graph capturable. Claim **C18**.

**Uncertainty.** Exact in real arithmetic, bit-identical fp32 not claimed: the unscaled GEMM rounds differently from \(\alpha\) times a scaled GEMM, and \(\varepsilon/\alpha^{2}\) can under/overflow fp32 if \(|\alpha|\) is extreme. I have not measured \(g\), \(g_{2}\), or that gap. I have not confirmed from a checkpoint that every stored global scale is positive; C14 keeps \(\mathrm{sign}(g_{2})\) so the identity does not depend on that.

**Final answer:** Yes. \(p\) and the RMS scale are both one number per pair, so they fuse into one coefficient and each lane is one multiply-add:

`p * (u * rsqrt(mean(u**2) + eps)) == (p * rsqrt(mean(u**2) + eps)) * u`

Exact in real arithmetic. Net saving **4095** multiplies per pair. At most one avoided 16 KB temporary (\(\approx 0.007\,\mu\mathrm{s}\) at 4.8 TB/s); **0** bytes if both scales already share the epilogue. Legal. Putting \(p\) inside the norm is a different function: it replaces the factor \(p\) by \(\mathrm{sign}(p)\).

## Puzzle 4

Step 5’s \(\mathrm{rsqrt}(\mathrm{mean}(u^{2})+\varepsilon)\) is one scalar per (token, expert) pair. Step 6’s \(p_{t,e}\) is one scalar per pair. Their product is one scalar,

\[
c_{t,e}=p_{t,e}\cdot\mathrm{rsqrt}\big(\mathrm{mean}_i(u[i]^{2})+\varepsilon\big),
\]

and the pair’s contribution is \(c_{t,e}\,u[i]\). The add into \(\mathrm{out}[t,i]\) stays, because other experts accumulate into the same row.

```
LHS: p * (u * rsqrt(mean(u**2) + eps))
RHS: (p * rsqrt(mean(u**2) + eps)) * u
```

Exact in real arithmetic for every finite \(p\), including \(p=0\) (both sides are the zero row). The square-root is at least \(\sqrt{\varepsilon}>0\), so the \(\mathrm{rsqrt}\) is finite. Claim **C19**.

Composed with the positive-scale form of C14, writing \(u=y_{\mathrm{hat}}\odot(1+w)\) and \(\alpha=g^{2} g_{2}\):

```
LHS: p * post_expert_norm((g*g)*g2 * y_hat, w)     # eps = 1e-8
RHS: ((p * sign(g2)) * rsqrt(mean(u**2) + 1e-8/(alpha*alpha))) * u
```

Exact for \(g\neq 0\), \(g_{2}\neq 0\), with the same zero-expert cases as C15. The parenthesized coefficient is still one scalar per pair. Claim **C20**.

That is one multiply per output lane at the combine (\(\mathrm{out}\mathrel{+}=c\cdot u\)), in place of a multiply by the RMS scale and a second multiply by \(p\). The step-4 multiply by \((1+w[i])\) is still there: \(u[i]=y[i]\,(1+w[i])\) is per lane, so it is not part of this scalar. Forming \(c\cdot(1+w[i])\) and then multiplying by \(y[i]\) is the same two lane-multiplies, not one.

Per pair, width 4096:

| schedule | multiplies on the 4096-lane combine |
|---|---:|
| reference: \(\times\mathrm{rsqrt}\), then \(\times p\) | 8192 |
| fused: one scalar \(p\cdot\mathrm{rsqrt}\), then \(\times c\) | 4097 |
| **saved** | **4095** |

The \(\mathrm{rsqrt}\) itself is one scalar either way. The reduction that builds \(\mathrm{mean}(u^{2})\) is unchanged, and \(c\) exists only after that sum is done. Claim **C21**.

Rejected: \(p\) is a mixer weight applied after the norm. Pushing it through C13 cancels its magnitude.

```
LHS: p * (u * rsqrt(mean(u**2) + eps))
RHS: sign(p) * (u * rsqrt(mean(u**2) + eps/(p*p)))
```

False whenever \(|p|\neq 1\). With \(\varepsilon=0\) the two sides differ by the factor \(|p|\). Hand check, not a checkpoint measurement: \(\mathrm{mean}(u^{2})=1\), \(\varepsilon=0\), \(p=0.25\) gives LHS \(=0.25\,u\) and RHS \(=u\), relative gap \(0.75\), past \(1.5\times 10^{-2}\). Claim **C22**.

**Saving.** Multiplies: **4095** per pair, as above. Bytes: **0** when \(u\), the \(\mathrm{rsqrt}\), and \(p\) already live in one epilogue. If the reference’s two vector-scalar multiplies store the normalized row in between, the temporary is \(4096\times 4=16384\) bytes; skipping a write and a reread is \(32768\) bytes per pair. At the brief’s \(4.8\,\mathrm{TB/s}\) that is \(32768/4.8\times 10^{12}\approx 6.8\times 10^{-9}\,\mathrm{s}\approx 0.007\,\mu\mathrm{s}\) per pair. One pair on the busy GPU is invisible next to the \(\sim 6\,\mu\mathrm{s}\) weight load. Passes: **0** launches removed; two scale passes over the row become one. Time not measured. Claim **C23**.

**Legal.** \(p\) is a runtime routing weight. The fuse does not repack \(W\), does not use an FP8 matmul, and is a static per-row scale plus accumulate, so it is CUDA-graph capturable. Claim **C24**.

**Uncertainty.** Exact in reals. In fp32 the fused side rounds \(p\cdot\mathrm{rsqrt}\) once, then multiplies; the split side rounds each lane of \(n\) and again at \(\times p\). That is an association gap on the order of \(2^{-23}\approx 1.2\times 10^{-7}\) relative if both stay fp32 — an a-priori unit-roundoff bound, not a measurement — far under the judge line. I have not timed it, and I have not checked whether \(p\) is stored non-negative. C19 does not need \(p\geq 0\).

**Final answer:** Yes. For any split of the 4096 lanes into output tiles,

`sum(u[i]**2 for i in 0..4095) == sum(S_tile for S_tile in tiles)`

with `S_tile = sum((y[i]*(1+w[i]))**2 for i in tile)`, exact in real arithmetic. Each tile can publish `S_tile` as soon as its own \(y\) lanes are done. No correct `out[t,i]` exists before every tile has published: for \(p\neq 0\) the scale depends on every square. The earliest write is the last tile’s own lanes, once its `S_tile` is folded into the sum the earlier tiles already reduced and \(c=p\cdot\mathrm{rsqrt}(S/4096+\varepsilon)\) is formed. The wait for that last tile stays. Multiply count unchanged. Bandwidth of an avoided 16 KB reread is \(\approx 0.003\,\mu\mathrm{s}\) at 4.8 TB/s. Legal.

## Puzzle 5

\(u[i]=y[i]\,(1+w[i])\) and, from C19,

\[
c=p\cdot\mathrm{rsqrt}\big(\mathrm{mean}(u^{2})+\varepsilon\big),\qquad
\mathrm{out}[t,i]\mathrel{+}=c\,u[i].
\]

\((1+w[i])\) and \(y[i]\) are both known inside the tile that owns lane \(i\). A tile of a few hundred finished outputs can square and add them locally. Summation over a partition is exact in reals:

```
LHS: sum(u[i]**2 for i in 0..4095)
RHS: sum(sum(u[i]**2 for i in tile) for tile in tiles)
```

Exact in real arithmetic, for every partition of the 4096 lanes, including the empty partials of a zero tile. Claim **C25**.

The squares have to be of the weighted lanes. A global factor cannot stand in for \((1+w)\):

```
LHS: sum((y[i]*(1+w[i]))**2 for i in 0..4095)
RHS: sum(y[i]**2 for i in 0..4095)
```

False in general, because \(1+w[i]\) varies with \(i\). Each tile applies its own slice of \(w\) before squaring. With C14 the same split applies to \(u=y_{\mathrm{hat}}\odot(1+w)\) and \(\varepsilon_{\mathrm{eff}}\); \(g^{2}\) and \(g_{2}\) add no cross-tile term.

The tiles the brief describes own outputs, so each \(y[i]\) is a finished dot product. Squares of split-K pieces are a different reduction and do not add up to \(u[i]^{2}\):

```
LHS: (sum(partial_k[i] for k in splits))**2
RHS: sum(partial_k[i]**2 for k in splits)
```

False whenever two partials for the same \(i\) are both nonzero. Piece-wise \(S_{\mathrm{tile}}\) starts after the lane’s full sum over \(j\), not during it. Claim **C26**.

**Earliest correct store.** \(c\) is one scalar per pair. For \(p\neq 0\),

\[
\frac{\partial c}{\partial(u[j]^{2})}
= p\cdot\Big(-\frac12\Big)\cdot\big(\mathrm{mean}(u^{2})+\varepsilon\big)^{-3/2}\cdot\frac{1}{4096}
\neq 0.
\]

Every lane’s square moves \(c\), so every finished `out[t,i]` waits on every tile of that same pair. Other experts and other tokens have their own sums and can write as soon as their own sums are done; they do not unblock this pair.

Earlier tiles may reduce their partials to one scalar \(S_{\mathrm{early}}\) before the slowest tile finishes. When the last tile finishes its \(y\) lanes it already holds its \(u[i]\). It computes \(S_{\mathrm{last}}\), then

```
LHS: out[t,i] += p * u[i] * rsqrt(mean_all(u**2) + eps)    # i in the last tile
RHS: out[t,i] += (p * rsqrt((S_early + S_last)/4096 + eps)) * u[i]
```

Exact in real arithmetic, and this is the first moment the right-hand side is defined. That tile can store those lanes immediately. Every other lane waits until this same \(c\) is published back to a tile that still holds that lane’s \(u[i]\) (smem across a grid barrier, or a saved row). Claim **C27**.

If \(p=0\), the contribution is the zero row and the sum is unnecessary. \(p\) is known before the down-projection. For every pair that is actually mixed in, \(p\neq 0\) and C27 is the limit.

A store of \(u[i]\) or of a guessed scale is not a finished `out[t,i]`. The mixer is a sum over experts of differently scaled rows, so a later global rescale cannot repair a speculative add. The finished value still appears only after the true \(c\) is applied.

**fp32.** Squares are nonnegative, so the sum is well-conditioned. Any summation tree of the 4096 squares has relative error at most \(\gamma_{4095}\approx 4095\cdot 2^{-24}\approx 2.4\times 10^{-4}\) (Higham), and dividing by 4096 is exact in fp32. Passing that through \(\mathrm{rsqrt}(m+\varepsilon)\) multiplies the relative scale error by at most about \(1/2\), so \(\lesssim 1.2\times 10^{-4}\) on the whole row when the only error is summation rounding. That is under \(1.5\times 10^{-2}\) and under the per-row \(7.5\times 10^{-2}\). It is an a-priori bound, not a measurement of atomics or of this kernel. Overflow of \(u^{2}\) is the same risk as the reference fp32 square, not a new one. Claim **C28**.

**Saving, against “all tiles finish, then a separate pass rereads \(y\) to reduce.”**

| item | incremental sum |
|---|---|
| multiplies | **0** saved. The 4096 squares and the \((1+w)\) multiplies still happen, in the tile epilogue. |
| bytes | the reduction no longer rereads \(4096\times 4=16384\) bytes of \(y\). Partial sums are one fp32 per tile, on the order of ten to thirty scalars. |
| passes | the reduction pass over \(y\) is fused into the epilogue. The scaled store remains. Launch count is unchanged if this stays inside the GEMM kernel. |
| barrier | still there. No correct store issues before the slowest tile’s \(S_{\mathrm{last}}\) lands. |

At the brief’s \(4.8\,\mathrm{TB/s}\), \(16384/4.8\times 10^{12}\approx 3.4\times 10^{-9}\,\mathrm{s}\approx 0.003\,\mu\mathrm{s}\) per pair. That is only the bandwidth of the avoided reread. The wait for the slowest tile is a latency, and this rewrite does not remove it. I have no measurement of that wait, and I do not assign it a microsecond number. Claim **C29**.

**Legal.** Device-side partials (a fixed grid, an atomic counter or a grid barrier, \(c\) broadcast on device) do not repack weights, do not use an FP8 matmul, and do not need a host sync, so the schedule is CUDA-graph capturable. The counter has to be cleared by a capturable memset or an in-graph reset. Claim **C30**.

**Uncertainty.** The identity and the dependency are exact in real arithmetic. I have not confirmed the kernel’s tile width, whether \(u\) stays in smem across the wait, or the barrier latency. The \(\gamma_{4095}\) figure bounds rounding of the sum; it is not a profiled L2 error.

**Final answer:** Leave the stored \(W_2\) alone. The exact cheap place is the fp32 epilogue, once per pair, reused for both jobs: \(u=y\odot(1+w)\) feeds the sum of squares and \(c\cdot u\). The mix factor also factors across experts,

`sum_e c_e * (y_e * (1+w)) == (1+w) * sum_e (c_e * y_e)`,

but each \(c_e\) still contains \((1+w)\), so a once-per-token scale does not delete the per-pair multiply. `rmsnorm(y)*(1+w)` is a different function. Savings versus the reference epilogue: **0** multiplies, **0** bytes, **0** passes, no measured time. Legal.

## Puzzle 6

\((1+w[i])\) depends on the output lane and is shared by every token and every expert. It is already outside the NVFP4 matrix. Baking it into codes or fp8 block scales is the forbidden lossy fold. The row is a linear factor on \(y[i]\) and a per-lane weight inside that pair’s own RMSNorm, and those two roles have different homes.

**Epilogue, once per pair.** With \(y_{\mathrm{hat}}\) the down-projection that excludes the outer \(g^{2}\) and \(g_2\) (C14), and \(\varepsilon_{\mathrm{eff}}=10^{-8}/(g^{4} g_2^{2})\):

```
LHS: p * post_expert_norm((g*g)*g2 * y_hat, w)          # eps = 1e-8
RHS: c * (y_hat * (1+w))
     c = (p * sign(g2)) * rsqrt(mean((y_hat*(1+w))**2) + 1e-8/((g*g)*g2)**2)
```

Exact for \(g\neq 0\), \(g_2\neq 0\), in real arithmetic (zero-scale cases stay the zero row, as in C15). The product \(u=y_{\mathrm{hat}}\odot(1+w)\) is the same vector puzzle 5 squares inside the tile and puzzle 4 multiplies by the scalar \(c\). One global vector, formed by precomputing \(1+w\) once, is enough for every pair. Claim **C31**.

**Numerator only, once per token.** Because \(1+w\) does not depend on the expert,

```
LHS: sum_e c_e * (y_e * (1+w))
RHS: (1+w) * sum_e (c_e * y_e)
```

Exact in real arithmetic, with the same per-expert \(c_e\) as C31 (each \(c_e\) still sees \((1+w)\) inside its own mean of squares). Claim **C32**.

That identity does **not** remove the per-pair scale. \(\mathrm{mean}((y_e\odot(1+w))^{2})\) still touches every lane of every pair. Forming \(u\) once and using it for both the square and the add into the mix is 4096 multiplies per pair. Doing the squares as \(y^{2}\odot(1+w)^{2}\) and applying \(1+w\) only to the summed token adds those same 4096 per pair plus 4096 per token, and the final scale waits until every expert of that token has arrived. Claim **C33**.

Rejected: moving the affine outside the norm, which is what a fold into a later per-lane scale would be if the sum of squares ignored \(w\).

```
LHS: (y * (1+w)) * rsqrt(mean((y*(1+w))**2) + eps)
RHS: (1+w) * (y * rsqrt(mean(y**2) + eps))
```

False as soon as \(1+w[i]\) is not constant across \(i\). The two sides differ by the positive factor \(\sqrt{(\mathrm{mean}(y^{2})+\varepsilon)/(\mathrm{mean}((y\odot(1+w))^{2})+\varepsilon)}\). Hand check, width 2 standing in for the mean, \(\varepsilon=0\), \(y=(1,0)\), \(1+w=(2,4)\): left side is \((\sqrt{2},\,0)\), right side is \((2\sqrt{2},\,0)\). Relative gap 1 on the live lane, past \(1.5\times 10^{-2}\). Not a model measurement. Claim **C34**.

Also rejected as a home for the factor: the activation `inter` (wrong index; \(W_2\) has not run), the scalar \(p\) (C22), \(g_2\) and \(\varepsilon\) (a lane-wise vector is not the uniform \(\alpha\) of C13).

**The widened-scale trade.** Promoting each \(W_2\) block scale to fp32 and storing \(s_2[i,b]\cdot(1+w[i])\) would make the block-scale multiply that puzzle 1 already does carry \(1+w\), saving the explicit 4096 multiplies per pair. It replaces the fp8 table, which is the fold the rule forbids, and it adds bytes even beside a “lossless” extra table: \(4096\times 256\times 4-4096\times 256=3{,}145{,}728\) bytes per expert. At the brief’s \(4.8\,\mathrm{TB/s}\) that is \(3.15\times 10^{6}/4.8\times 10^{12}\approx 0.66\,\mu\mathrm{s}\) of extra weight traffic per expert read, against a multiply saving that the bandwidth-bound pair will not feel. Not taken. Claim **C35**.

**Saving of the recommended place (C31) versus the reference, which already multiplies by \(1+w\) outside \(W_2\).** Multiplies: **0**. Adds: **4096 per pair** if `1+w` is precomputed once instead of added on every pair. Bytes: **0** on the 28.3 MB expert. `w` is one global 4096-vector (8 KB in bf16 or 16 KB in fp32), reused by every pair. Passes: **0**. It sits in the epilogue puzzle 5 already has. Wall time: not measured; the 4096 multiplies and one cached vector do not move the \(\sim 6\,\mu\mathrm{s}\) weight load. Claim **C36**.

**Legal.** Runtime fp32 scale by a global vector, or a one-time lossless store of the derived vector `1+w`. Codes, fp8 block scales, and \(g_2\) stay as packed. No FP8 matmul. The epilogue scale is inside the same fixed-shape kernel as C30, so it is CUDA-graph capturable. Claim **C37**.

**Uncertainty.** C31–C32 are exact in reals. I have not measured \(w\), and I have not checked whether any lane has \(1+w[i]=0\) (those lanes contribute 0, which the identity already covers). fp32 rounding of one extra multiply is ordinary ulp noise, not a measured L2 gap.

**Final answer:** Today is cheaper at both \(T=1\) and \(T=8\). O7 and E9 each keep 2 launches and trade the grid barrier for the kernel edge, and both make every unpooler CTA reread every pair row (about \(7.5\times\) today’s activation traffic). E9’s MMA M-rows are 8 at \(T=1\) (same as today’s pad) and 64 at \(T=8\) (\(8\times\)).

` (sum_s c_s * yhat_s) @ U.T == sum_s c_s * (yhat_s @ U.T) ` is exact in reals. Feeding bf16(\(\hat y_s\)) into the MMA and scaling afterward is not the same rounding class as bf16 of the mixed row. S5’s own read is only \(\approx 0.03\)–\(0.22\,\mu\mathrm{s}\) at \(4.8\,\mathrm{TB/s}\), so neither rewrite is worth a \(\le +0.7\%\) bet on these numbers.

## Puzzle 7

Worst case, as asked: \(8T\) local pair rows. Unpooler: 128 CTAs, 8 rows each, of \(U[1024, 4096]\). One \(\hat y\) row is \(4096\times 4=16384\) bytes. One `ss` is 4 bytes. \(U\) is \(1024\times 4096\times 1.5=6{,}291{,}456\) bytes, so **49,152 bytes per CTA**, read once. Padded MMA M-rows use the brief’s rule that 1..8 rows cost 8. \(c_s=\mathrm{wts}_s\cdot\mathrm{rsqrt}(\mathrm{ss}_s/4096+10^{-8})\).

```
LHS: (sum_s c_s * yhat_s) @ U.T
RHS: sum_s c_s * (yhat_s @ U.T)
```

Exact in real arithmetic, per token, with the sum limited to the pairs of that token. Claim **C38**.

```
LHS: bf16(sum_s c_s * yhat_s) @ U          # today and O7, mix in fp32 then cast
RHS: sum_s c_s * (bf16(yhat_s) @ U)        # E9, cast each pair then scale
```

Not an identity. Same 12-bit \(U\), different bf16 association. bf16 unit roundoff is \(2^{-8}\approx 3.9\times 10^{-3}\). That is under \(1.5\times 10^{-2}\) for one well-conditioned cast, and it is not a measured L2 of this mix, so it is not a proof the judge line holds. E9 is not the same rounding class as O7. Claim **C39**.

**Bytes.** “Per CTA” is one unpooler CTA. “Sum” is the 128 CTAs added, i.e. L2/SM traffic if each CTA loads its own copy. Unique \(U\) is always \(6{,}291{,}456\). Today’s S5 is a separate single read of \(\hat y\) inside the MoE kernel (132 CTAs); the brief does not say how it is striped, so S5 is given as a total.

| | per unpooler CTA | sum over 128 CTAs | unique |
|---|---:|---:|---:|
| **U, all schedules, both T** | 49,152 | 6,291,456 | 6,291,456 |
| **Today \(T=1\), S5 \(\hat y\)** | 0 in the unpooler | — | 131,072 |
| **Today \(T=1\), \(m\) fp32** | 16,384 | 2,097,152 | 16,384 |
| **Today \(T=1\), ss** | 0 | 0 | 0 (folded into S5) |
| **Today \(T=8\), S5 \(\hat y\)** | 0 | — | 1,048,576 |
| **Today \(T=8\), \(m\) fp32** | 131,072 | 16,777,216 | 131,072 |
| **O7 and E9 \(T=1\), \(\hat y\) fp32** | 131,072 | 16,777,216 | 131,072 |
| **O7 and E9 \(T=1\), ss** | 32 | 4,096 | 32 |
| **O7 and E9 \(T=8\), \(\hat y\) fp32** | 1,048,576 | 134,217,728 | 1,048,576 |
| **O7 and E9 \(T=8\), ss** | 256 | 32,768 | 256 |

O7 then keeps the reduced \(m\) in registers and does not reread it. E9 never forms \(m\). A bf16 store of \(\hat y\) would halve the O7/E9 \(\hat y\) lines; the brief stores fp32 and only says the MMA operand is bf16, so the table is the L2 footprint. Activation traffic, S5 plus the unpooler broadcast:

- \(T=1\): today \(131{,}072+2{,}097{,}152=2.23\times 10^{6}\) bytes; O7/E9 \(1.68\times 10^{7}\) bytes (\(\approx 7.5\times\)).
- \(T=8\): today \(1{,}048{,}576+16{,}777{,}216=1.78\times 10^{7}\) bytes; O7/E9 \(1.34\times 10^{8}\) bytes (\(\approx 7.5\times\)).

**MMA M-rows and sync.**

| | \(T=1\) logical → padded | \(T=8\) logical → padded | launches | barriers |
|---|---|---|---|---|
| **Today** | 1 → 8 | 8 → 8 | 2 (MoE, unpooler) | S4 grid barrier + kernel edge |
| **O7** | 1 → 8 | 8 → 8 | 2 | kernel edge only (it replaces S4) |
| **E9** | 8 → 8 | 64 → 64 | 2 | kernel edge only |

Padded flops \(2MN K\) with \(N=1024\), \(K=4096\): **67,108,864** at M=8, **536,870,912** at M=64. Per CTA (\(N=8\)): 524,288 vs 4,194,304. E9’s “ss can still finish while \(U\) streams” needs the MMA to start before `ss` is visible. Across two launches, `ss` is already done before the unpooler starts, so that overlap is empty. Fusing to one launch reintroduces a device wait: an unpooler CTA reads \(\hat y\) rows it did not write. Claim **C40**.

**Which is cheaper.** Today, at both sizes. O7 has today’s MMA and adds the \(7.5\times\) activation reread plus a prologue reduce. E9 matches today’s padded MMA only at \(T=1\), and at \(T=8\) issues \(8\times\) the M-loop. Unique DRAM is almost the same in all three (one \(U\), one copy of \(\hat y\)). The gap is repeated L2 traffic and, for E9 at \(T=8\), MMA count. Claim **C41**.

**Worth a \(\le +0.7\%\).** No. The brief’s upside is a guess that barrier+S5 is \(\le 2\,\mu\mathrm{s}\), and \(0.5\,\mu\mathrm{s}\) is \(6\%\) of the bf16 dense score. S5’s read itself, at the given \(4.8\,\mathrm{TB/s}\), is \(131{,}072/4.8\times 10^{12}\approx 0.027\,\mu\mathrm{s}\) at \(T=1\) and \(1{,}048{,}576/4.8\times 10^{12}\approx 0.22\,\mu\mathrm{s}\) at \(T=8\). The rest of that \(2\,\mu\mathrm{s}\) is the sync, and both rewrites replace it with the kernel edge they already pay for a second launch. DRAM-equivalent of the extra summed activation (an upper bound, not a measurement, and high if the reread hits L2): about \(3.0\,\mu\mathrm{s}\) at \(T=1\) and \(24\,\mu\mathrm{s}\) at \(T=8\). That upper bound already covers the whole prize. I was not given L2 bandwidth or a FLOP/s, so I do not convert the \(8\times\) MMA or the L2 hits into a tighter µs. On ep8 batch 1 the brief’s “about 1 route” shrinks \(\hat y\) by up to \(8\times\) and makes E9’s pad match today; the question asked for the \(8T\) case, and that is the case that makes the rewrites look worse. Claim **C42**.

**Legal.** No change to packed weights, no FP8 matmul (same 12-bit \(U\), bf16 MMA operand), static launches and device atomics, so CUDA-graph capturable. Claim **C43**.

**Uncertainty.** CTA count \(\sim 128\) and “8 rows each” are the brief’s assumptions; totals for \(U\) do not depend on them, per-CTA shares do. I have not measured S4, L2 hit rate, or the bf16 L2 gap. The \(4.6\,\mu\mathrm{s}\) unpooler figure is the brief’s measurement of today’s kernel, not of O7 or E9.

**Final answer:** The three-sum form is exact in reals. In fp32, with a recursive sum of 8192 terms,

\[
\frac{|\hat N-N|}{N}\le\gamma\,\kappa_{\mathrm{abs}},\qquad
\gamma=\frac{8191}{2^{24}-8191}<4.885\times 10^{-4},
\]

where \(N=\|s_1\|^2\) and \(\kappa_{\mathrm{abs}}=\sum_c(|\alpha_c s_c|+|\beta_c n_c|)^2/N\). The problem’s \(\kappa\) equals \(\kappa_{\mathrm{abs}}\) when the cross-terms share a sign. \(\rho_5\) moves by 3% only if \(\kappa_{\mathrm{abs}}\gtrsim 123\) and the mean square is well above \(10^{-5}\). Typical \(\kappa\) is about 1–2; an adversarial unit-RMS \(n\) against these gates reaches only about 10. That caps the naive \(\rho\) error near 0.25%. The 1% stress test is \(\kappa\sim 10^{4}\), outside this distribution, and it moved \(\rho\) by 0.39%.

## Puzzle 8

\[
N=\|s_1\|^2=\sum_{c=0}^{8191}(\alpha_c s_c+\beta_c n_c)^2
=S_{ss}+2 S_{sn}+S_{nn}.
\]

```
LHS: sum_c (alpha[c]*s[c] + beta[c]*n[c])**2
RHS: S_ss + 2*S_sn + S_nn
```

Exact in real arithmetic. The gate identity \(\alpha_c^2+\beta_c^2=1\) (to \(2\times 10^{-7}\)) is not required for this expansion. Claim **C44**.

The quantity that multiplies the unit roundoff is the sum of absolute summands, not \(|S_{sn}|\):

\[
\kappa_{\mathrm{abs}}
=\frac{\sum_c(|\alpha_c s_c|+|\beta_c n_c|)^2}{N}
=\frac{S_{ss}+2\sum_c|\alpha_c\beta_c s_c n_c|+S_{nn}}{N}.
\]

The given \(\kappa=(S_{ss}+2|S_{sn}|+S_{nn})/N\) satisfies \(1\le\kappa\le\kappa_{\mathrm{abs}}\). Equality holds when \(\alpha_c\beta_c s_c n_c\) does not change sign. Coherent cancellation is exactly that case: \(\alpha s\) and \(\beta n\) are opposite, the products are all \(\le 0\), and \(\kappa=\kappa_{\mathrm{abs}}\). Claim **C45**.

**fp32 bound.** \(u=2^{-24}\), \(n=8192\). For a recursive sum, Higham’s \(\gamma_m=mu/(1-mu)\) gives

\[
\gamma_{8191}=\frac{8191\cdot 2^{-24}}{1-8191\cdot 2^{-24}}=\frac{8191}{16769025}<4.885\times 10^{-4}.
\]

Products that form each summand (\(\alpha^2 s^2\), \(\alpha\beta s n\), \(\beta^2 n^2\)) add only a few extra factors of \(u\) inside \(\gamma\), and the final add of three scalars adds \(\gamma_2<1.2\times 10^{-7}\). Both are swallowed by rounding the constant up to \(4.89\times 10^{-4}\). Split-K partial sums are a shorter tree: the same proof with length \(L\) and \(p\) partials replaces \(\gamma_{8191}\) by \(\gamma_L+\gamma_{p-1}+\gamma_L\gamma_{p-1}\), which is smaller. The recursive constant is the upper envelope.

```
LHS: abs(N_hat - N) / N
RHS: <= gamma_8191 * kappa_abs          # gamma_8191 < 4.885e-4
```

This is a worst-case bound, not an equality. It is not a measured error. Claim **C46**.

**From \(N\) to \(\rho_5\).** \(m=N/8192\), \(\varepsilon=10^{-5}\), \(\rho=\sqrt{m+\varepsilon}\). A relative error \(\delta\) on \(N\) scales the inside by \(\eta=\delta\, m/(m+\varepsilon)\), and

\[
\frac{\hat\rho}{\rho}=\sqrt{1+\eta},\qquad
\left|\sqrt{1+\eta}-1\right|=\frac{|\eta|}{\sqrt{1+\eta}+1}.
\]

In the sensitive regime \(m\gg\varepsilon\) (RMS of order 1; \(\varepsilon\) is then a \(10^{-5}\) perturbation), \(|\Delta\rho/\rho|\) hits 3% when \(\hat\rho/\rho\) is 1.03 or 0.97, i.e. \(\eta\in\{-0.0591,+0.0609\}\). With \(|\delta|\le\gamma\kappa_{\mathrm{abs}}\),

\[
\kappa_{\mathrm{abs}}\;\ge\;\frac{0.0591}{\gamma_{8191}}\;\approx\;121
\quad\text{(downward)},\qquad
\frac{0.0609}{\gamma_{8191}}\;\approx\;125
\quad\text{(upward)}.
\]

The linear shortcut \(\tfrac12\gamma\kappa=0.03\) gives \(\kappa=0.06/\gamma_{8191}=122.8\). So the threshold asked for is

\[
\kappa_{\mathrm{abs}}\;\approx\;123.
\]

Below that, the naive bound guarantees \(|\Delta\rho/\rho|\le 0.03\). Above it, the bound no longer guarantees it; it does not by itself say the error is attained. If \(m\) is not large beside \(\varepsilon\), \(\rho\) is even less sensitive to \(\delta\), and the required \(\kappa\) is higher. Claim **C47**.

**Size of \(\kappa\).** Two regimes.

Uncorrelated \(s\) and \(n\), both scale \(\sim 1\), and \(\alpha^2+\beta^2=1\): the signed cross sum is a random walk, \(2|S_{sn}|\) is \(O(n^{-1/2})\) next to \(S_{ss}+S_{nn}\), so the problem’s \(\kappa=1+O(n^{-1/2})\). The absolute version picks up \(2|\alpha\beta|\,E|s|E|n|\). For Gaussian scale-1 variables and \(|\alpha\beta|\le\tfrac12\), that adds at most \(2/\pi\), so \(\kappa_{\mathrm{abs}}\approx 1\) to about \(1.6\). The fixed mean direction of weight 0.7 and the rank-4 part do not force anti-alignment.

Adversarial \(n\) on the RMS sphere \(\sum n_c^2=8192\), with \(s_c^2=1\) and \(w\sim N(0,1)\) so that \(\beta=\sigma(w)\) matches the given range. The Lagrange multiplier for the minimum of \(\|s_1\|\) sits near \(\lambda\approx 0.14\). A 5-point Gauss–Hermite quadrature then gives \(\kappa_{\mathrm{abs}}\approx 8\)–\(10\) (hand arithmetic, not a re-run of the three seeds; a factor-of-three slip still leaves \(\kappa\) in the tens). The \(\times 10\) outlier channels are expensive to cancel: one of them costs \(n^2\sim s^2/\beta^2\sim 100/\beta^2\) of a budget of 8192, so they do not open a path to \(\kappa\sim 10^2\). The \(10^{-3}\) gate clamp never binds (\(|w|\le 4.2<7.6\)), so it does not create an extra residual.

At \(\kappa_{\mathrm{abs}}=10\), the naive bound is \(|\delta|\le 4.9\times 10^{-3}\) and \(|\Delta\rho/\rho|\le 2.4\times 10^{-3}\). That is under 3% by about an order of magnitude. Reaching 3% needs \(\kappa_{\mathrm{abs}}\approx 123\), which this geometry does not attain. Claim **C48**.

**E19b.** “Cancels to 1% of its parts” means \(\|s_1\|/\|\text{parts}\|=0.01\), hence \(\kappa_{\mathrm{abs}}=10^{4}\). A depth-\(\log_2 8192=13\) tree has \(\gamma_{13}\approx 13u\approx 7.75\times 10^{-7}\), and

\[
\tfrac12\cdot 13\cdot 2^{-24}\cdot 10^{4}\approx 0.00387,
\]

which matches the reported 0.39% on \(\rho\). So that stress test is the accurate-sum regime, not the \(\gamma_{8191}\) worst case. It is also outside the data: real tokens do not cancel to 1%, and 0.39% is already under the 3% decode tolerance. Under pairwise summation the \(\kappa\) that would push \(\rho\) by 3% rises to about \(7.7\times 10^{4}\). Split-K only moves the threshold up. Claim **C49**.

**Legal / what this does not say.** This is an error bound on an accumulation the kernel already does. It does not repack weights, does not add an FP8 matmul, and does not change launch structure, so it stays CUDA-graph capturable. It is not a measured L2 of the decode layer. Claim **C50**.

**Uncertainty.** The \(\gamma_{8191}\) figure is a proof bound for recursive summation; E19b shows a real fp32 run can land near \(13u\) instead. The adversarial \(\kappa\approx 10\) is a hand quadrature under \(s_c^2=1\), \(w\sim N(0,1)\), not a sample from the three seeds. The conclusion that matters does not sit on that integer: both the typical value \(O(1)\) and a several-times-larger adversary stay well below \(\kappa\approx 123\), and the published 1% stress test, which is the one that would be dangerous, moved \(\rho\) by 0.39%.


