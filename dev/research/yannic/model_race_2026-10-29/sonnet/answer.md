# Answers to puzzles 1-8

Pen and paper only. Nothing here was run or CPU-checked. Counts are my arithmetic, and timings are labelled as estimates.

Notation: $\tilde h = h/g_1$, $\tilde y = y/G$. The inter-step $\tilde{\text{inter}}$ is defined in Puzzle 2.

---

## Puzzle 1

The global scale $g$ is constant over the sum, so it leaves. The block scale $s[r,b]$ is constant over the 16 positions of a block, so it can leave the inner 16-sum but not the sum over $b$.

```
LHS: h[r] = sum_k x[k]*c[r,k]*s[r,k//16]*g
RHS: h[r] = g * sum_b s[r,b] * ( sum_{k in block b} x[k]*c[r,k] )
```
The same applies to $y[i]$ with $c_2, s_2, g_2$. Both are exact in real arithmetic. In fp32 only the summation order changes, so the difference is about 1e-7 relative.

**Count per pair.** The naive form needs $c\cdot s\cdot g$, which is 2 dequant multiplies per weight, so 2 × 50.3 M = 100.7 M multiplies. The rewrite needs one block-scale multiply per (row, block): 8192·256 + 4096·256 = 3.15 M. The $g$ terms add about 12 k, or none after Puzzles 2 and 3. That saves about 97 M scalar multiplies per pair, roughly 97%.

**Product is exact in bf16.** $c$ has at most a 2-bit significand and the e4m3 scale $s$ has 4 bits. So $c\cdot s$ has at most 6 significand bits and is exact in bf16.

```
LHS: bf16(c*s)
RHS: c*s          # exact, no rounding; g must NOT be folded in (arbitrary fp32, would round)
```
This allows a dequant to bf16 with one packed multiply per weight pair and then plain MMA. The alternative is block-wise K=16 MMA with the scale applied on the accumulator. With row padding to 8, the accumulator scaling costs about 8× the 2.1 M FMAs for W13.

**Why it matters at bs=1.** At about 6 µs there are roughly 132 SMs × 4 schedulers × ~1.7 GHz × 6 µs ≈ 5.4 M warp-instruction slots, or about 170 M lane-ops. That is about 3.4 lane-ops per weight for 50 M weights. So instruction count per weight is close to binding, not only bytes. The clock is an assumption.

Legality: it is only a computation reorder, so it is legal. Nothing in `prepare()` changes.

---

## Puzzle 2

Write $a = g_1\tilde a$ and $v = g_1\tilde v$, where $g_1$ is the one W13 global scale.

```
LHS: silu(g1*a~) * (g1*v~)
RHS: g1**2 * a~ * v~ * sigmoid(g1*a~)
```
This is exact, since $\text{silu}(z) = z\,\sigma(z)$.

**Can move out:** the $g_1$ in the silu numerator and the $g_1$ on $v$. Together they form $g_1^2$, which passes through the linear step 3 and joins the norm factor.

**Cannot move:** the $g_1$ inside $\sigma$, because $\sigma(g\,z) \ne g\,\sigma(z)$. But it costs nothing extra:

```
sigmoid(g1*a~) == 1/(1 + exp2(-(g1*LOG2E)*a~))     # kappa1 = g1*LOG2E is one scalar per expert
```

Define $\tilde{\text{inter}}[j] = \tilde a\,\tilde v\,\sigma(\kappa_1\tilde a)$. Then $y = g_1^2 g_2\,\tilde y$ with $\tilde y = W_2^{\text{codes}}\,\tilde{\text{inter}}$ (block scales applied as in Puzzle 1). Saving: about 8 k elementwise multiplies per pair, which is negligible. The main gain is that no $g$ is applied elementwise. Legal.

---

## Puzzle 3

```
LHS: rmsnorm(G*u, eps)                   # G != 0 scalar
RHS: sign(G) * rmsnorm(u, eps/G**2)
```
This is exact. Here $G = g_1^2 g_2$ and $u = (1+w)\tilde y$. So $G$ disappears from $y$ entirely, and only $\epsilon$ becomes $\epsilon' = \epsilon/G^2$, one scalar per expert.

- The $\epsilon$ cannot be dropped unless $\text{mean}(\tilde u^2) \gg \epsilon'$. I don't know the magnitude of $g$, so I can't claim that. If $G$ is small, $\epsilon'$ could be non-negligible.
- If $g_2$ can be negative, the factor $\text{sign}(G)$ goes into $c_s$.
- Watch fp32 range if $G$ were extreme (below about 1e-19). That is unrealistic, but I haven't seen the actual $g$ values.

Saving: no elementwise $g$ multiplies, plus $g_2$ is not needed in the epilogue. Legal.

---

## Puzzle 4

```
LHS: out[t,i] += p_s * u~[i] * rsqrt(mean(u~**2) + eps')      # n then p*n, 2+ multiplies/elt
RHS: out[t,i] += c_s * u~[i]
     with c_s = p_s * sign(G) * rsqrt(ss~/4096 + eps')   (= 64*p_s*sign(G)*rsqrt(ss~ + 4096*eps'))
```
This is exact. $c_s$ is one scalar per pair, so each element needs one FMA into `out`. The $u$ formation is itself one FMA: `u = fma(w, y, y)`. That saves about 1 multiply per element, so about 4 k per pair. Legal.

---

## Puzzle 5

$\sum_i u^2$ is a sum of independent per-tile partial sums, so it can be built incrementally.

```
LHS: ss_s = sum_i u~_s[i]**2
RHS: ss_s = sum_{tiles T} ( sum_{i in T} u~_s[i]**2 )    # each tile does atomicAdd(&ss[s], partial)
```
This is exact in real arithmetic. In fp32 all terms are non-negative, so there is no cancellation. The relative error is at most about $(\text{tile length} + \text{number of tiles})\,u$, and the atomic order only adds nondeterminism around 1e-7.

**Earliest moment.** $\text{out}[t,i]$ depends on $r_s$ for every pair $s$ of token $t$, and $r_s$ depends on all 4096 $\tilde y_s$ entries. So no output can be finished before the last tile of each pair $s \in t$ has added its partial. This is a true data dependency and cannot be removed. It can only be hidden:

1. **Pair-major order.** Each pair's $c_s$ is final as soon as its own last tile lands, so only the last pair's wait is on the critical path.
2. **Split arrive/wait.** Do the atomic add and counter increment right after the tile finishes. Spin-wait later, and do independent work in between, such as an L2 prefetch of the unpooler weights $U$ (6.3 MB fits in L2) or PDL.
3. **Keep $\tilde u$ in registers** if a CTA owns an $i$-slice across all pairs. This is about 31 outputs per CTA at bs=1. Then S5 no longer re-reads $\hat y$ from L2. After the wait it is just $c_s\cdot\tilde u$ and a write, with a single writer per $i$ and no atomics on `out`.

I haven't confirmed the current kernel's decomposition, so (3) is conditional on it. The gain is at most the S5 L2 re-read plus part of the barrier, and I won't give a number without measurement. Legal and CUDA-graph capturable.

---

## Puzzle 6

$(1+w[i])$ is indexed by the output row $i$ of $W_2$. It cannot go to the input side ($j$), and folding it into $W_2$ or $s_2$ is illegal. Valid places:

```
(a) epilogue per pair:   u~ = fma(w, y~, y~)                     # current, 1 FMA/elt/pair
(b) after the pair sum:  sum_s c_s*(1+w)*y~_s == (1+w) * sum_s c_s*y~_s    # exact
```
(b) saves multiplies on the combine. But $ss_s = \sum_i d_i\tilde y_i^2$ with $d = (1+w)^2$ still needs a per-element $(1+w)$-weighted term. Net count is the same: 2 ops per element. In the unpooler, $(1+w)$ sits on the contraction axis, so it can only be applied to $\hat y$ before the MMA, not to $U$. Conclusion: leave it in the epilogue as the one FMA.

---

## Puzzle 7: O7 vs E9

**Assumptions:** row-split, 128 CTAs × 8 output rows, $P = 8T$ pairs. $\hat y$ is stored as bf16 (8 KiB per row) for O7 and E9; today's S5 reads fp32 (16 KiB) as stated. Bytes below are L2 reads unless noted.

| | Today T=1 / T=8 | O7 T=1 / T=8 | E9 T=1 / T=8 |
|---|---|---|---|
| U per CTA (HBM) | 48 KiB / 48 KiB | same | same |
| U total | 6.29 MB | same | same |
| $\hat y$ read | S5: 128 KiB / 1 MiB total | per CTA 64 KiB / 512 KiB; total 8.4 MB / 67 MB | same as O7 |
| m read | 8 KiB / 64 KiB per CTA (1 MB / 8.4 MB total) | none (built locally) | none |
| ss | consumed in S5 | $P$ floats per CTA (32 B / 256 B) | same, only at epilogue |
| extra CUDA-core work | S5 | build m: 32 k / 262 k fp32 FMA per CTA | epilogue: $c_s$ FMAs, trivial |
| MMA row tiles | 1 / 1 | 1 / 1 | **1 / 8** |
| launches / grid barriers | 2 / 1 (S4) | 2 / 0 | 2 / 0 (1 with PDL) |

**Verdict, row-split.**
- **T=1:** O7 and E9 have equal bytes and equal MMA. E9 is slightly better because it skips the m-build and U streaming can start before ss is ready. Both add about 57 KiB per CTA of L2 reads. At an assumed 50-100 GB/s per SM (unmeasured), that is about 0.6-1.1 µs, partly overlappable with the U stream. The expected gain over today is roughly zero to about 1 µs.
- **T=8:** both lose. Every CTA reads 512 KiB (67 MB total) just to rebuild what S5 does once for 1 MiB. At ~7 TB/s aggregate L2, that is on the order of 10 µs. E9 additionally pays 8× MMA tiles, about 8 MFLOP padded per CTA, so on the order of 1-2 µs. O7 pays about 1.2 µs of fp32 FMA. Do not do either at T=8 in this layout.

**K-split alternative (estimate, not worked out in full).** Each CTA owns 32 of the K columns of $U$. $U$ bytes per CTA stay 48 KiB. $\hat y$ per CTA drops to $P\cdot 32\cdot 2$ B = 512 B / 4 KiB. The cost is reducing 1024×T partial outputs per CTA, i.e. about 131 k / 1.05 M `red.add.f32` operations in total. I don't know the atomic throughput. Vector `red.v4` or a cluster/DSMEM pre-reduction would cut it. Atomics also make results nondeterministic around 1e-7. This is the only variant with a plausible positive sign at T=8.

**Is E9 exact?** In real arithmetic, yes, by linearity:

```
LHS: U @ (sum_s c_s * yhat_s)
RHS: sum_s c_s * (U @ yhat_s)      # exact; c_s applied in fp32 after the MMA
```
In floating point it is not bitwise equal but is in the same rounding class. E9 rounds each $\hat y_s$ to bf16 once. O7 rounds $m$ to bf16, and twice if it reads bf16 $\hat y$ and sums. Each is a relative 2^-9 error per element, which averages down over K=4096 to about 1e-3 relative, against tolerances of 1.5e-2 and 3%.

**Worth it for ≤ +0.7%?** First measure the real S4+S5 cost with a timing-only ablation under CUDA graphs. If it is under about 1 µs, skip. At T=8 skip regardless. Only a T=1 or K-split variant has a case.

---

## Puzzle 8: error bound for O1

Let $A = S_{ss}$, $B = S_{sn}$, $C = S_{nn}$, and $N = A + 2B + C$.

**Rigorous bound.** Let $d$ be the longest chain of additions from any term to the result. Each term has relative error at most $\gamma_3$ (product rounding). Summation error is at most $\gamma_d\sum|t|$. The final combine adds 2 more roundings.

```
|N_hat - N| / N  <=  gamma_{d+5} * kappa_abs
gamma_k = k*u/(1-k*u), u = 2**-24
kappa_abs = (A + 2*sum_c|alpha*beta*s*n| + C) / N   >= kappa
kappa_abs <= (sqrt(A)+sqrt(C))**2 / N <= 2*(A+C)/N     # Cauchy-Schwarz, AM-GM
```
Exact in real arithmetic; this is a deterministic worst case. The rigorous bound needs $\kappa_{abs}$ rather than $\kappa$, because it uses the absolute values of the cross terms. They coincide when all cross terms have the same sign.

| scheme | $d+5$ | $\gamma$ |
|---|---|---|
| sequential, 8192 terms | 8196 | 4.9e-4 |
| split-K, 128 chunks of 64 + sequential combine ($d = 64+128-2$) | 195 | 1.2e-5 |
| tree / warp-shuffle (depth 13) | 18 | 1.1e-6 |

**Effect on $\rho_5$.** With $\delta = (\hat N - N)/N$:

```
rho_hat/rho = sqrt(1 + theta*delta),  theta = N/(N + 8192*1e-5) ≈ 1,  so  rel.err(rho) ≈ delta/2
```
For a 3% error in $\rho$ we need $\delta \approx +6.1\%$ or $-5.9\%$, i.e. $\gamma\,\kappa_{abs} \approx 0.059$.

| scheme | critical $\kappa_{abs}$ (worst case) |
|---|---|
| sequential | ≈ 120 |
| split-K | ≈ 5 × 10³ |
| tree | ≈ 5 × 10⁴ |

Under a random-rounding model ($\sqrt d\,u$) the thresholds rise by about 5-10×.

**Typical $\kappa$ (estimate, assuming $s$ and $n$ are roughly independent with unit-scale entries).** With $w \sim N(0,1)$, $E[\beta^2] \approx 0.305$ and $E[\alpha^2] \approx 0.695$. So $A + C \approx 8200$, which gives $\rho_5^2 \approx 1$, consistent with the norm-preserving design.

- $|B|$ is about $\sqrt{8192 \cdot E[\alpha^2\beta^2]} \approx 35$, so $2|B|/N \approx 1\%$. Hence $\kappa \approx 1.00$-$1.02$, and $\kappa = 1$ exactly if $S_{sn} \ge 0$. For a correlation $r$ between $\alpha s$ and $\beta n$ with $B < 0$, $\kappa \approx (1+r)/(1-r)$ in the balanced case.
- $\sum|\alpha\beta s n| \approx 2200$, which gives $\kappa_{abs} \approx 1.5$.
- Even with the 10× outlier channels I expect $\kappa_{abs} \lesssim 2$.

The error is then at most about $1.5\gamma$. For sequential that is about 7e-4 in $\delta$, or 0.04% in $\rho$. For split-K it is about 2e-5 in $\delta$, or 0.001% in $\rho$. That is a 100× to 5000× margin on 3%.

**Reachability.** Reaching 3% in $\rho$ needs $\kappa_{abs} \gtrsim 120$ even for the naive sequential sum. That means $r \gtrsim 0.987$ (anti-correlation between $\alpha s$ and $\beta n$). For split-K it needs $r \gtrsim 0.9997$, and for tree sums about $1-2\times10^{-5}$. The reference data has $|r| \sim 1/\sqrt{8192} \approx 0.011$. So it is not reachable on the reference distribution. It is reachable only with adversarial inputs such as $s \approx -(\beta/\alpha)\,n$ per channel to within about 1-2%. The facts alone cannot rule that out, since $\beta/\alpha \in [0.015, 5.6]$ is within the scale of $s$, so the argument rests on independence.

**Consistency with E19b.** If "1% of parts" means $\|s_1\|$ is 1% of the parts norm, then $\kappa_{abs} \approx 10^4$. The tree bound gives $\delta \lesssim 1.1\%$, i.e. $\rho$ error $\lesssim 0.5\%$, against the measured 0.39%. This is consistent but I don't know E19b's exact definition.

**Caveats.**
- The sums must use bitwise (or ≤1e-6 relative) the same $\hat\alpha, \hat\beta, \hat n$ that are used to materialize $s_1$. Any mismatch is amplified by $\kappa$.
- An optional device-side guard: if $N < 10^{-3}(A+C)$, fall back to the direct $\|s_1\|^2$ reduction.

---

## Claims

C1 | 1 | h[r] = g·Σ_b s[r,b]·Σ_{k∈b} x[k]c[r,k] (same for y) | exact
C2 | 1 | scalar scale-multiplies per pair 100.7 M → ≈3.2 M (≈97% fewer) | estimate (arithmetic)
C3 | 1 | c·s is exactly representable in bf16 (≤6 significand bits) | exact
C4 | 1 | at bs=1 instruction issue (~3.4 lane-ops/weight at 1.7 GHz) is near binding, not only bytes | estimate (clock assumed)
C5 | 2 | inter = g1²·ã·ṽ·σ(g1·ã); σ arg uses κ1 = g1·log2e at no extra multiply | exact
C6 | 3 | rmsnorm(G·u, ε) = sign(G)·rmsnorm(u, ε/G²), G = g1²·g2 | exact
C7 | 3 | ε cannot be dropped without knowing mean(ũ²) ≫ ε/G² | estimate (g unknown)
C8 | 4 | out[t,i] += c_s·ũ_s[i], c_s = p_s·sign(G)·rsqrt(ss̃/4096 + ε/G²); saves ≈4 k mult/pair | exact
C9 | 5 | ss = Σ_tiles partial sums via atomics; nonneg terms, rel err ≲ (tile+ntiles)·u | exact/approx (1e-7)
C10 | 5 | no out[t,i] can be written before every pair of t has all tiles' ss contributions (true dependency) | statement
C11 | 5 | register-resident ũ + split arrive/wait + L2 prefetch of U hides part of barrier+S5 re-read | estimate (≤ S5 cost; unmeasured)
C12 | 6 | (1+w) stays in the epilogue as one FMA; moving it after the pair sum gives no net saving | exact/estimate
C13 | 7 | row-split byte/MMA table (U 6.29 MB; ŷ reads 8.4 MB / 67 MB for O7 and E9 at T=1/8; MMA tiles 1/1 vs 1/8) | exact (arithmetic)
C14 | 7 | E9: U·Σc_s ŷ_s = Σ c_s·(U·ŷ_s); same bf16 rounding class, not bitwise | exact/approx (~1e-3 rel)
C15 | 7 | T=1: O7≈E9, net gain 0 to ~1 µs; T=8: both lose (~5-10 µs extra L2) | estimate (L2 rates assumed)
C16 | 7 | K-split cuts ŷ reads to 512 B / 4 KiB per CTA but needs ~131 k / 1.05 M atomic adds | estimate (atomic throughput unknown)
C17 | 8 | \|N̂−N\|/N ≤ γ_{d+5}·κ_abs, κ_abs ≤ 2(A+C)/N | exact (rigorous bound)
C18 | 8 | typical κ ≈ 1.00-1.02, κ_abs ≈ 1.5 under independence | estimate
C19 | 8 | 3% in ρ needs γ·κ_abs ≈ 0.059: κ_abs ≈ 120 (sequential), 5×10³ (split-K), 5×10⁴ (tree) | exact (arithmetic)
C20 | 8 | not reachable on the reference distribution (needs r ≳ 0.987 / 0.9997 vs \|r\| ~ 0.011) | estimate
