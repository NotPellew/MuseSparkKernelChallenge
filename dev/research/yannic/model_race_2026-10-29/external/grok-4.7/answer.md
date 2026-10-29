# Round 1 — MoE rearranging puzzles

Pen-and-paper only. No kernel was run, no tolerance was measured, and no peak-FLOP rate outside the brief was used. Time figures below are hand divisions of the brief's own byte counts by 4.8 TB/s, labeled as floors, not measurements. Arithmetic is exact power-of-two counting unless a hand division is marked.

## Assumptions used throughout

- $D = 4096$. One expert, one token, unless a puzzle says otherwise. $\varepsilon = 10^{-8}$ inside the expert norm; the decode-layer stream norm uses $10^{-5}$.
- $W_{13}$ has one global scale $g$ for all 8192 rows (reference: `w13_gs[e]` is a scalar, gate and up together). $W_2$ has one $g_2$. Codes carry the E2M1 sign. Block scales are fp8 and can be negative. The sign of the fp32 global scale is not in this pack (`nvfp4.py` is absent). Decode-layer code multiplies those scales by `exp(randn)`, which is positive and does not flip a sign.
- $\mathrm{silu}(z) = z/(1+e^{-z})$. $\mathrm{rmsnorm}(v,\varepsilon) = v / \sqrt{\mathrm{mean}(v^2)+\varepsilon}$.
- Puzzle 7 uses the brief's worst case: $P = 8T$ pair rows, even on ep8. Unpooler CTAs: 8 output rows $\times$ 128 CTAs $= 1024$ (the brief's "~"). $U$ is $[1024, 4096]$, 1.5 B/value. $\hat y$ fp32 row $= 16384$ B; bf16 row $= 8192$ B. `ss` is counted as one fp32 (4 B) per pair. That choice does not move any ranking.
- "Legal" means: `prepare()` may only repack weights losslessly; folding $(1+w)$ into stored $W$ is illegal; no FP8 matmul; CUDA-graph capturable (fixed launch shapes, no data-dependent launch).

## Puzzle 1

### Which scales leave the sums

Step 1, one row $r$, with $b(k) = \lfloor k/16 \rfloor$:

$$
h[r] = \sum_{k=0}^{4095} x[k]\, c[r,k]\, s[r,b(k)]\, g.
$$

$g$ does not depend on $k$ or $r$. $s[r,b]$ does not depend on $k$ inside a block of 16. $c$ depends on every $k$.

```
LHS: h[r] = sum_k x[k] * c[r,k] * s[r,b(k)] * g
RHS: h[r] = g * sum_b s[r,b] * sum_{k in block b} x[k] * c[r,k]
```

Exact in real arithmetic. Same for every row, so the whole $h$ is $g$ times a scale-free matmul plus a per-block scale.

Step 3 is the same pattern. $g_2$ does not depend on $j$ or $i$. $s_2$ depends on the row and the block. $c_2$ does not factor.

```
LHS: y[i] = sum_j inter[j] * c2[i,j] * s2[i,b(j)] * g2
RHS: y[i] = g2 * sum_b s2[i,b] * sum_{j in block b} inter[j] * c2[i,j]
```

Exact in real arithmetic.

What does **not** come out of the full sum:

```
LHS: sum_k x[k] * c[r,k] * s[r,b(k)]
RHS: s_row * sum_k x[k] * c[r,k]
```

Not exact, unless every block scale on that row is equal. One differing block is a counterexample. Same rejection for $s_2$.

### Multiply count per pair

The GEMM multiply-adds stay. What changes is the scale multiplies.

Global scales, versus multiplying $g$ or $g_2$ into every term:

| scale | inside the sum | after the sum | saved |
|---|---:|---:|---:|
| $g$ | $8192 \times 4096 = 33554432$ | $8192$ | $33546240$ |
| $g_2$ | $4096 \times 4096 = 16777216$ | $4096$ | $16773120$ |
| both | | | $50319360$ |

Block scales, versus multiplying $s$ into each of 16 codes (a naive baseline, not a block-scaled kernel):

- $W_{13}$: $8192 \times 256 = 2097152$ blocks, save 15 each, save $31457280$.
- $W_2$: $4096 \times 256 = 1048576$ blocks, save $15728640$.
- Both: $47185920$.

A kernel that already does a 16-wide dot and then one scale multiply does not get that second saving. Against that kernel the incremental saving is the global-scale line only: $50319360$ multiplies per pair, replaced by $8192 + 4096$ multiplies.

### Bytes, passes, microseconds

Weight bytes do not change: codes plus block scales are still $28311552$ B $\approx 28.3$ MB per expert. $g$ and $g_2$ are 4 B each. At the brief's 4.8 TB/s the weight floor is still about 6 µs. Widening each fp8 block scale to fp32 so that $s \cdot g$ can be stored losslessly would add bytes (3 extra bytes $\times$ $3145728$ scales $\approx 9.4$ MB) and make the floor worse. Do not do that.

No pass is removed. The scale multiplies fuse into the epilogue. I do not convert the $50.3$ M multiplies into microseconds: the brief's point is that this pair is bandwidth-bound, and the weight floor is unchanged. Expected saving on the pair is $\approx 0$ µs. That is an estimate, not a measurement.

### Legality

Legal. Scales are applied at runtime, or $g$ is carried as the original fp32 scalar. Stored NVFP4 is not rewritten. No FP8 matmul. No data-dependent launch.

## Puzzle 2

Same $g$ hits both halves: $a = g\, a_0$, $v = g\, v_0$, where $a_0, v_0$ are the scale-free gate and up rows.

Up copy factors through the product. Gate copy does not factor through unmodified $\mathrm{silu}$.

```
LHS: silu(g*a0) * (g*v0)
RHS: g * silu(g*a0) * v0
```

Exact in real arithmetic, including $g = 0$ and $g < 0$. This is the up-side copy only. The gate copy is still inside $\mathrm{silu}$.

```
LHS: silu(g*a0) * (g*v0)
RHS: g**2 * silu(a0) * v0
```

Not exact. $\mathrm{silu}(gz) = gz/(1+e^{-gz})$ and $g\,\mathrm{silu}(z) = gz/(1+e^{-z})$. The ratio is $(1+e^{-z})/(1+e^{-gz})$, which is 1 only for $g = 1$ or $z = 0$.

Hand check at $z = 1$, $g = 2$, using $e^{-1} \approx 0.367879$ and $e^{-2} \approx 0.135335$:

- $\mathrm{silu}(1) = 1/1.367879 \approx 0.731059$, so $g\,\mathrm{silu}(1) \approx 1.46212$.
- $\mathrm{silu}(2) = 2/1.135335 \approx 1.76159$.
- Relative gap $\approx 0.29948/1.76159 \approx 0.170$.

About 17%, above both $1.5\times 10^{-2}$ and the per-row $7.5\times 10^{-2}$. Reject as an approximation. I did not sweep $g$; one point outside tolerance is enough to refuse the identity.

Both copies can still leave the product if the activation is allowed to depend on $g$:

```
LHS: silu(g*a0) * (g*v0)
RHS: g**2 * (a0 / (1 + exp(-g*a0))) * v0
```

Exact in real arithmetic for every real $g$, including 0 (both sides are 0). The gate $g$ has not disappeared: it is inside the exponential. Only the uniform factor $g^2$ has moved past step 2. Cost of $\varphi_g(z) = z/(1+e^{-gz})$ is the same as $\mathrm{silu}$ (one exponential). No GEMM multiply is saved by this form beyond the factoring in Puzzle 1.

### Savings and legality

Per pair, the exact up-copy form avoids applying $g$ to the 4096 up rows before the product. That is 4096 multiplies, not $33.6$ M. Bytes unchanged. Passes unchanged. Microseconds: negligible next to the 6 µs weight floor (estimate).

Legal if $g$ is a kernel scalar and $\mathrm{silu}$ either keeps $g$ in its argument or uses $\varphi_g$. Illegal only if someone stores the false $g^2 \mathrm{silu}(a_0)$ form and hopes the tolerance covers it. It does not, on the point above. Graph-capturable: $g$ is a weight, not a launch decision.

## Puzzle 3

A constant on all of $y$ meets an RMSNorm. Let $u[i] = y[i]\,(1+w[i])$ and let $\alpha$ be a scalar, the same for every $i$.

```
LHS: rmsnorm(alpha * u, eps)[i]
RHS: sign(alpha) * rmsnorm(u, eps/alpha**2)[i]
```

Exact in real arithmetic for $\alpha \neq 0$. Derivation: $\sqrt{\alpha^2} = |\alpha|$, so

$$
\frac{\alpha u_i}{\sqrt{\alpha^2 \,\mathrm{mean}(u^2)+\varepsilon}}
= \mathrm{sign}(\alpha)\,
\frac{u_i}{\sqrt{\mathrm{mean}(u^2)+\varepsilon/\alpha^2}}.
$$

For $\alpha > 0$ the sign is $+1$ and can be omitted. At $\alpha = 0$ both sides are the zero vector if the RHS is read as the limit (the norm of 0 is $0/\sqrt{\varepsilon} = 0$).

$(1+w[i])$ is already inside $u$. It is not a constant across $i$, so it does **not** cancel. Block scales do not cancel: they differ by row and by block, so they are not a uniform $\alpha$ on $y$.

### What $\alpha$ is, and what can disappear

From Puzzles 1–2, with the up-copy identity and $g_2$ pulled out of step 3:

$$
y = (g \cdot g_2)\, y_0,
$$

where $y_0$ is the down-projection of $\mathrm{silu}(g a_0)\, v_0$ against codes and block scales only. So $\alpha = g g_2$.

With the $\varphi_g$ form, $\mathrm{inter} = g^2 \varphi_g(a_0) v_0$, and $\alpha = g^2 g_2$. The gate $g$ remains inside $\varphi_g$.

```
LHS: rmsnorm((g*g2) * y0 * (1+w), 1e-8)
RHS: sign(g*g2) * rmsnorm(y0 * (1+w), 1e-8/(g*g2)**2)
```

Exact for $g g_2 \neq 0$. Therefore $g_2$, and the up-side $g$ that already factored out of $\mathrm{silu}$, can disappear from the vector path. They survive only as:

- a per-expert $\varepsilon' = 10^{-8}/(g g_2)^2$, computed in `prepare()` from the stored fp32 scales;
- a per-expert sign, one scalar multiply on the pair coefficient if the product is negative.

They do not remain as a multiply on the 4096 outputs. That is the sense in which they disappear entirely. The gate $g$ inside $\mathrm{silu}$ or $\varphi_g$ does not disappear.

What happens to $\varepsilon$: it is divided by $\alpha^2$, and it becomes per expert, because $g$ and $g_2$ are per expert. It stays a scalar. It does not stay $10^{-8}$ unless $|\alpha| = 1$.

### Leaving $\varepsilon$ alone is not safe

```
LHS: rmsnorm(alpha * u, 1e-8)
RHS: rmsnorm(u, 1e-8)
```

Not exact. The output ratio is

$$
\frac{\sqrt{\alpha^2 \mu + 10^{-8}}}{|\alpha|\,\sqrt{\mu + 10^{-8}}},
\quad \mu = \mathrm{mean}(u^2).
$$

If the expert output is tiny ($\alpha^2 \mu \ll 10^{-8}$ and $\mu \ll 10^{-8}$), the ratio tends to $1/|\alpha|$. Nothing in the brief bounds $|g g_2|$ near 1, and `nvfp4.py` is not in the pack, so I will not claim this approximation sits inside $1.5\times 10^{-2}$. Use the exact $\varepsilon'$ form.

fp32 caveat, not a measurement: if $|\alpha|$ is so small that $10^{-8}/\alpha^2$ overflows fp32 ($\sim 3\times 10^{38}$), the expert weights are numerically zero and the true norm is $\varepsilon$-dominated anyway. I have no measured range for $g$.

### Savings and legality

Removing $g$ and $g_2$ from the output is $8192 + 4096$ multiplies already counted in Puzzle 1, plus the decision not to put them back after the norm. Bytes: still 28.3 MB. One extra fp32 $\varepsilon'$ per expert (4 B), lossless relative to a real division, graph-capturable as a weight. No new pass. No FP8 matmul. Microseconds: still the 6 µs weight floor (estimate).

Legal, including the sign bit, as long as stored codes and fp8 scales are not rewritten. Baking $g$ into fp8 block scales is not lossless, so it is not allowed under `prepare()`.

## Puzzle 4

$p$ is one number per pair. The RMSNorm denominator is one number per pair. They fuse.

```
LHS: p * u[i] / sqrt(mean(u**2) + eps)
RHS: (p * rsqrt(mean(u**2) + eps)) * u[i]
```

Exact in real arithmetic. With Puzzle 3's $\varepsilon'$ and $\alpha > 0$, the same fusion is

```
LHS: p * u0[i] / sqrt(mean(u0**2) + eps/alpha**2)
RHS: (p * rsqrt(mean(u0**2) + eps/alpha**2)) * u0[i]
```

Exact. Each output then takes one multiply, the multiply by that pair scalar. $(1+w[i])$ is not part of this fusion: it is per channel. If $u$ is not yet formed, $y[i]\cdot(1+w[i])\cdot c$ is two multiplies. Puzzle 6 moves the channel multiply; it does not cancel it.

### Savings and legality

Saves 4096 multiplies per pair (the separate multiply by $p$). If the unfused form wrote the normalized row and reread it to apply $p$, that is $2 \times 16384 = 32768$ B of extra traffic. Floor at 4.8 TB/s: $32768/4.8\times 10^{12} \approx 6.8$ ns. Not a bandwidth win. The win is a shorter epilogue, one pass instead of two.

fp32: one rounding instead of two. Relative difference is a small multiple of $2^{-24}$, far under $1.5\times 10^{-2}$. I call the identity exact in reals, and the fp32 fusion well inside tolerance (estimate of the rounding gap, not a measurement).

Legal. $p$ is an activation scalar, not a weight rewrite. No FP8 matmul. Graph-capturable: the rsqrt is data-dependent arithmetic, not a data-dependent launch.

## Puzzle 5

The denominator needs $\sum_{i=0}^{4095} u[i]^2$ before any normalized output of that pair is defined. The sum itself does not need to be formed in one shot.

```
LHS: sum_{i=0}^{4095} u[i]**2
RHS: sum_{tiles tau} sum_{i in tau} u[i]**2
```

Exact in real arithmetic. In fp32 the two sides differ by summation order. Squares are nonnegative, so this sum is well-conditioned. Sequential sum of 4096 positive terms: relative error at most $\gamma_{4095}$ with $\gamma_n = nu/(1-nu)$, $u = 2^{-24}$. $4096 \cdot 2^{-24} = 2^{-12} = 1/4096$, so $\gamma_{4095} < 2.5\times 10^{-4}$. Half of that reaches the rsqrt, so the output scale moves by $\lesssim 1.3\times 10^{-4}$ relative in that worst-case bound. The per-row judge line is $7.5\times 10^{-2}$. Tile reduction is inside tolerance (analytic bound, not a measurement). Split reductions are tighter than the sequential bound, not looser, as long as the partials are themselves sums of the same squares.

### Earliest store

$c = p \cdot \mathrm{rsqrt}(\mathrm{mean}(u^2)+\varepsilon)$ depends on every tile of this pair and on no other pair. So:

- Partial squares can be added as each tile finishes (register, smem, or an atomic into a per-pair scalar).
- No $\mathrm{out}[t,i]$ for this pair can be finalized before the slowest tile of this pair has added its partial, the partials have been reduced, and the rsqrt has run.
- That instant is the same for every $i$ of the pair. Early tiles wait on the scalar; they do not get an earlier correct store.
- Other experts and other tokens do not gate this store. A grid barrier over all pairs is not required for correctness. A per-pair flag is enough.
- The unnormalized $y$ tile may be stored earlier. That is not $\mathrm{out}[t,i]$.

There is no cheaper closed form that avoids the output tiles. $\sum_i (1+w_i)^2 y_i^2 = \| \mathrm{diag}(1+w)\, W_2 \,\mathrm{inter} \|^2$ is a quadratic form of the same width as the matmul. Not a shortcut.

### Savings and legality

Does not cut the 28.3 MB. Removes the need for a second full pass over $y$ just to learn the norm, if each tile keeps its $y$ until $c$ is known (registers or one L2 write already required to hold $y$). The remaining hole is the tail of the slowest tile plus a scalar reduction plus one rsqrt, then the epilogue stores. I will not quote that tail in microseconds; the brief does not measure it.

Legal. Atomics or a CTA-local accumulator are capturable. No weight rewrite. No FP8 matmul. Do not launch a second kernel whose grid depends on the sum; that would break the graph. Fixed persistent CTAs with a per-pair flag stay capturable.

## Puzzle 6

Folding $(1+w[i])$ into stored $W_2$ is the row-scale identity

```
LHS: ((1+w) * y)[i] = (1+w[i]) * sum_j inter[j] * W2[i,j]
RHS: sum_j inter[j] * ((1+w[i]) * W2[i,j])
```

Exact in reals, and illegal: it rewrites NVFP4 codes or scales, and $(1+w)$ is not a dyadic rational that fp8/E2M1 can absorb losslessly. The same rejection applies to baking it into the bf16 or 12-bit unpooler. `prepare()` may build a side table. It may not edit $W$.

The legal place is the fp32 epilogue, which is what the reference already does. A second legal place, which the reference does not use, is after the sum over experts.

Each expert is normalized separately, so $(1+w)$ stays inside that expert's sum of squares. It does factor out of the output combine, because it does not depend on the expert:

```
LHS: sum_e p_e * rmsnorm(y_e * (1+w), eps)[i]
RHS: (1+w[i]) * sum_e (p_e * rsqrt(mean((y_e*(1+w))**2) + eps)) * y_e[i]
```

Exact in real arithmetic. Equivalent epilogue:

- per expert, still: $ss_e = \sum_i (y_e[i]\,(1+w[i]))^2$, then $c_e = p_e \cdot \mathrm{rsqrt}(ss_e/4096+\varepsilon)$;
- per expert, accumulate $c_e\, y_e[i]$ without $(1+w)$;
- once per token, multiply the accumulator by $(1+w[i])$.

In the decode layer that last multiply is a runtime scale on the MoE output before the unpooler, or a runtime column scale of $U$ applied in the MMA setup. Either is the same identity. Writing the scaled $U$ back into the stored unpooler is the illegal variant.

$(1+w)$ cannot move onto $p$ ($p$ is scalar), onto $x$ (it would have to cross $\mathrm{silu}$ and both matmuls), or onto the RMSNorm as a post-multiply. Post-multiply is a different function: the denominator depends on $(1+w)$.

### Savings and legality

Output-side multiplies by $(1+w)$ drop from once per local expert to once per token: save $(E_{\mathrm{local}}-1)\times 4096$ multiplies per token. At 8 local experts that is 28672 multiplies. At the brief's batch-1 ep8 case (about one local route) the saving is 0, because the multiply still happens once. The square path still touches $(1+w)$ once per expert per output. No weight-byte change. $w$ itself is $4096 \times 2 = 8192$ B, reused across tokens and experts, not part of the 28.3 MB.

fp32: $(y\cdot(1+w))^2$ versus $y^2\cdot(1+w)^2$ differ by a few ulps. To track the reference, square after the multiply, as `post_expert_norm` does. The deferred output multiply $(c\, y)\cdot(1+w)$ versus $(y\cdot(1+w))\cdot c$ is also an $O(2^{-23})$ relative difference, inside $1.5\times 10^{-2}$ (estimate, not a measurement).

Legal if the side table $\omega_i = 1+w_i$ is fp32 and $W$ is untouched. `prepare()` can build $\omega$ once; that matches the reference's `1.0 + w.float()` up to when the add is rounded, which is once either way. Graph-capturable. No FP8 matmul.

### Puzzles 1–6 as one epilogue

For $\alpha = g g_2 > 0$, scale-free $a_0, v_0, y_0$:

```
LHS: out[i] += p * rmsnorm(g2 * (silu(g*a0)*(g*v0)) @ W2_codes_and_block_scales * (1+w), 1e-8)[i]
RHS: out[i] += (1+w[i]) * (p * rsqrt(mean((y0*(1+w))**2) + 1e-8/alpha**2)) * y0[i]
```

where $y_0$ is the down-projection of $\mathrm{silu}(g a_0)\, v_0$ with $g_2$ omitted, and the $(1+w)$ on the RHS is applied after the sum over experts, while each expert's `rsqrt` still uses $(1+w)$. Exact in reals for $\alpha > 0$. If $\alpha < 0$, multiply the pair scalar by $\mathrm{sign}(\alpha)$.

This is the rewrite I would ship. It does not reduce the 28.3 MB or the ~6 µs weight floor. It removes the global-scale multiplies from both GEMMs, fuses $p$ into the norm scalar, and shortens the tail to "last tile of this pair, then rsqrt, then store".

## Puzzle 7

Three schedules. $P = 8T$. $U$ bytes $= 1024 \times 4096 \times 1.5 = 6291456$. Per CTA, $U$ slice $= 8 \times 4096 \times 1.5 = 49152$. MMA row counts use the brief's rule that tensor-core MMA pads M to a multiple of 8, so 1..8 logical rows cost the same.

$\hat y$ is fp32 in the MoE kernel ($16384$ B/row). Both alternatives feed bf16 to the MMA, as the brief says. Today's unpooler is also counted as bf16 $m$ into that MMA. If today's $m$ were fp32, today's $m$ bytes would double and the ranking would not change.

### Today

MoE kernel, then S4 grid barrier, then S5, then a second kernel for $f = m U^\top$.

S5 reads each $\hat y$ once, in fp32, and forms $ss_s$ on the way. I do not divide that read across the 132 MoE CTAs; the brief gives it as a total ("pairs $\times$ 16 KB"). $ss$ is produced, not reread.

| | T = 1 ($P = 8$) | T = 8 ($P = 64$) |
|---|---:|---:|
| $\hat y$ bytes, total (S5, fp32) | $8 \times 16384 = 131072$ | $64 \times 16384 = 1048576$ |
| $ss$ bytes read | 0 | 0 |
| $U$ bytes, total | 6291456 | 6291456 |
| $U$ bytes, per unpooler CTA | 49152 | 49152 |
| $m$ bytes, per unpooler CTA (bf16) | $1 \times 8192 = 8192$ | $8 \times 8192 = 65536$ |
| $m$ bytes, total ($128\times$) | 1048576 | 8388608 |
| $\hat y$ bytes, per unpooler CTA | 0 | 0 |
| total bytes read | 7471104 | 15728640 |
| logical MMA rows | 1 | 8 |
| padded MMA rows | 8 | 8 |
| launches | 2 | 2 |
| barriers | 1 grid (S4) + 1 kernel boundary | same |

Per unpooler CTA today: $49152 + T \times 8192$ bytes, no $\hat y$, no $ss$.

### O7

S4 and S5 deleted. MoE still writes fp32 $\hat y$ and atomic $ss$. Each of the 128 unpooler CTAs builds $m[t]$ itself from all $\hat y$ rows and all $ss$, then runs the GEMM on $T$ rows. The kernel boundary is the only sync. This is the brief's O7, not a cooperative "one CTA builds $m$" variant.

| | T = 1 | T = 8 |
|---|---:|---:|
| $\hat y$ bytes, per CTA (fp32) | 131072 | 1048576 |
| $\hat y$ bytes, total ($128\times$) | 16777216 | 134217728 |
| $ss$ bytes, per CTA | $8 \times 4 = 32$ | $64 \times 4 = 256$ |
| $ss$ bytes, total | 4096 | 32768 |
| $U$ bytes, per CTA | 49152 | 49152 |
| $U$ bytes, total | 6291456 | 6291456 |
| $m$ bytes read | 0 (local) | 0 |
| per-CTA total | 180256 | 1097984 |
| total bytes read | 23072768 | 140541952 |
| logical / padded MMA rows | 1 / 8 | 8 / 8 |
| launches | 2 | 2 |
| barriers | 0 grid + 1 kernel boundary | same |

A cooperative O7 that builds $m$ once would cut $\hat y$ reads back to today's S5 total, and would put a barrier back. That is today's traffic plus a launch boundary. It does not win either.

### E9

Linearity in reals, then a bf16 MMA on the pair rows, with $c_s$ and the token sum in the epilogue. Each CTA owns 8 output rows and all $P$ pairs, so it can sum locally. $U$ is read once per CTA and reused across pairs.

```
LHS: U @ sum_s c_s * yhat_s
RHS: sum_s c_s * (U @ yhat_s)
```

Exact in real arithmetic. Not the schedule's rounding; see below.

The brief says $ss$ can still be finishing while U streams. That overlap is false across a kernel boundary. I count the fused reading (1 launch, no grid barrier, per-pair flag) as the intended E9, and note that two ordinary launches cannot overlap $ss$ with U.

| | T = 1 | T = 8 |
|---|---:|---:|
| $\hat y$ bytes, per CTA (bf16) | $8 \times 8192 = 65536$ | $64 \times 8192 = 524288$ |
| $\hat y$ bytes, total ($128\times$) | 8388608 | 67108864 |
| $ss$ bytes, per CTA | 32 | 256 |
| $ss$ bytes, total | 4096 | 32768 |
| $U$ bytes, per CTA / total | 49152 / 6291456 | 49152 / 6291456 |
| $m$ bytes read | 0 | 0 |
| per-CTA total | 114720 | 573696 |
| total bytes read | 14684160 | 73433088 |
| logical / padded MMA rows | 8 / 8 | 64 / 64 |
| launches | 1 if fused, else 2 | same |
| barriers | 0 grid; per-pair flag if fused | same |

### Which is cheaper

Logical bytes, both widths:

| | T = 1 | T = 8 | padded MMA, T = 1 | padded MMA, T = 8 |
|---|---:|---:|---:|---:|
| today | 7471104 | 15728640 | 8 | 8 |
| E9 | 14684160 | 73433088 | 8 | 64 |
| O7 | 23072768 | 140541952 | 8 | 8 |

Today is cheaper at T = 1 and at T = 8. At T = 1, E9 ties MMA (the padding fact) but reads 8 pair rows per CTA instead of 1 combined row. At T = 8, E9 also does 8$\times$ the MMA rows. O7 is the most bytes at both sizes, because 128 CTAs each reread fp32 $\hat y$.

HBM-miss floors at 4.8 TB/s, extra bytes versus today, not measurements:

- O7, T = 1: $+15601664$ B $\approx 3.25$ µs floor.
- E9, T = 1: $+7213056$ B $\approx 1.50$ µs floor.
- O7, T = 8: $+124813312$ B $\approx 26.0$ µs floor.
- E9, T = 8: $+57704448$ B $\approx 12.0$ µs floor.

These floors are upper bounds on the gap only if the extra reads miss L2 and move at HBM speed. The $\hat y$ working set is 128 KiB (T = 1, fp32) to 1 MiB (T = 8, fp32), or half of that in bf16. I was not given an L2 bandwidth, so I will not convert an L2 hit into microseconds. The logical-read ordering does not depend on that unknown: every N-tile still has to receive $\hat y$.

The hoped-for saving is the barrier plus S5. S5's own bytes are 128 KiB at T = 1, a $0.027$ µs HBM floor. The rest is latency. The brief guesses that whole fixed piece at $\le 2$ µs and does not measure the split. O7's extra-byte floor already exceeds that guess. E9 at T = 1 is inside the guess only on the HBM-miss floor ($1.50$ vs $\le 2$), and only if the barrier really is $\sim 2$ µs and the extra $\hat y$ is free. I do not have either measurement. The published unpooler point (6.3 MB, floor 1.31 µs, measured 4.6 µs) says this GEMM is not running at the 4.8 TB/s floor, so extra bytes are more likely to hurt than the floor suggests. That is an inference from the brief's two numbers, not a new measurement.

### Is either worth $\le +0.7\%$?

No. The brief already caps the whole idea at $\le +0.7\%$ of total score, and says $0.5$ µs of fixed cost is about 6% of the bf16 dense score. Both rewrites add activation traffic; E9 at T = 8 also adds MMA; O7 replaces an in-kernel barrier with a kernel launch, which is usually slower, not faster. A cooperative O7 is today's bytes plus a barrier under another name. I would not do either for an unmeasured $\le 2$ µs whose published upside is already $\le +0.7\%$.

### Is E9 the same rounding class?

No.

Today and a faithful O7: reduce $c_s \hat y_s$ in fp32, then one bf16 cast of $m$, then one MMA.

E9: cast each fp32 $\hat y_s$ to bf16, MMA each pair, then scale by $c_s$ and sum.

bf16 round-to-nearest relative error is at most $2^{-8} = 1/256 \approx 0.39\%$ per cast. E9 takes that hit on every pair, before the weights $c_s$, and then sums 8 (T = 1) or 64 (T = 8) MMA results. Today takes one cast after the fp32 weighted sum. Those are different roundings. Cancellation across experts makes E9 worse, because the bits are discarded before the subtract. The decode floor is 3% in practice; a no-cancellation envelope of a few tenths of a percent might land inside it, and a cancelling combine might not. I do not claim E9 meets 3%, and I do not claim it meets the MoE kernel's $1.5\times 10^{-2}$. Exact in reals. Approximate in bf16. Not the same rounding class. No measurement of the gap.

O7, if it builds $m$ in fp32 and casts once, matches today's rounding up to atomic order on $ss$, which is the same class as any split sum of squares.

## Puzzle 8

$N = 8192$, $u = 2^{-24}$, $\varepsilon_5 = 10^{-5}$,

$$
Q = \|s_1\|^2 = S_{ss} + 2 S_{sn} + S_{nn},
\quad
\rho = \sqrt{Q/N + \varepsilon_5}.
$$

The brief's condition number is

$$
\kappa = (S_{ss} + 2|S_{sn}| + S_{nn}) / Q.
$$

The summation algorithm is conditioned on a larger number, because $S_{sn}$ can cancel internally:

$$
\kappa_{\mathrm{abs}} = \Big(S_{ss} + 2\sum_c |\alpha_c \beta_c s_c n_c| + S_{nn}\Big) / Q \ge \kappa,
$$

with equality when $\alpha_c \beta_c s_c n_c$ does not change sign. The cancellation regime (every cross term the same sign, and negative) is exactly the case $\kappa_{\mathrm{abs}} = \kappa$. The bound below is therefore a bound in the brief's $\kappa$ in the regime the question is about, and a bound in $\kappa_{\mathrm{abs}}$ in general.

### Rounding model

No FMA assumed. $\mathrm{fl}(a \circ b) = (a \circ b)(1+\delta)$, $|\delta| \le u$. $\gamma_n = nu/(1-nu)$ for $nu < 1$.

Each $S_{ss}$ term is three multiplies ($\alpha\cdot\alpha$, $s\cdot s$, product). Each cross term is three multiplies ($\alpha\cdot\beta\cdot s\cdot n$). The final $\times 2$ is exact. A computed term equals the true term times $(1+\theta)$ with $|\theta| \le \gamma_3$.

Recursive sum of $N$ already-rounded terms: extra factor with $|\delta| \le \gamma_{N-1}$ on the sum of absolute values (Higham). So

$$
|\hat S_{ss} - S_{ss}| \le \big(\gamma_3 + \gamma_{N-1}(1+\gamma_3)\big)\, S_{ss},
$$

and the same with $\sum |\alpha\beta sn|$ in place of $S_{sn}$, and with $S_{nn}$. Adding the three computed scalars costs another $\gamma_2$ on their absolute sum.

Numbers: $\gamma_3 = 3u/(1-3u) < 1.79\times 10^{-7}$. $\gamma_{8191} < 4.885\times 10^{-4}$ because $8192 u = 2^{-11}$ and $\gamma_{8191} = 8191 u/(1-8191 u)$. $\gamma_2 < 1.20\times 10^{-7}$. The compound coefficient is $< 4.89\times 10^{-4}$.

```
LHS: Q = S_ss + 2*S_sn + S_nn
RHS: fl(S_ss) + 2*fl(S_sn) + fl(S_nn)
```

Not exact. Bound, sequential fp32:

```
LHS: abs(Qhat - Q) / Q
RHS: 4.89e-4 * kappa_abs
```

The RHS is an upper bound, not an equality. Exact statement: $|\hat Q - Q|/Q < 4.89\times 10^{-4}\, \kappa_{\mathrm{abs}}$, provided the bound is $< 1$ so that no overflow interpretation is required. For larger $\kappa_{\mathrm{abs}}$ the same derivation only says the absolute error is $< 4.89\times 10^{-4}\, \kappa_{\mathrm{abs}}\, Q$, which can exceed $Q$; the relative bound then saturates at "not useful" rather than at a number past 1.

Split-K into $P$ partials of length $L = N/P$ replaces $\gamma_{N-1}$ by about $\gamma_{L-1} + \gamma_{P-1}$, compounded in the same way. For $P = 128$, $L = 64$, that constant is on the order of $10^{-5}$, about 40$\times$ tighter. Split-K does not change the $\kappa_{\mathrm{abs}}$ factor. The sequential sum is the worst schedule in this model. Atomically added partials are covered by the same absolute-sum bound; they are not a new source of $\kappa$.

The $2\times 10^{-7}$ defect in $\alpha_c^2 + \beta_c^2 = 1$ is an identity error, not a rounding error of this sum. Amplified by $\kappa$ it is still $\sim 2400\times$ smaller than the $\gamma_N$ term. It does not change the bound at the digits above. The $10^{-3}$ clamp never binds on the stated data ($|w| \le 4.2 < 7.6$).

### From $Q$ to $\rho$

Let $r = Q/N$, $\mu = r + \varepsilon_5$, $\delta = (\hat Q - Q)/Q$, so the radicand's relative error is $\varepsilon_\mu = \delta \cdot r/\mu$ and $|\varepsilon_\mu| \le |\delta|$.

$$
\Big|\frac{\hat\rho}{\rho} - 1\Big|
= \frac{|\varepsilon_\mu|}{\sqrt{1+\varepsilon_\mu}+1}
\le \frac{|\delta|}{\sqrt{1-|\delta|}+1}
\quad (|\delta| < 1),
$$

and the factor $r/\mu \le 1$ only makes this smaller. When $r \gg \varepsilon_5$, $|\delta| \ll 1$, this is $|\delta|/2$ to first order. So a 3% error in $\rho$ needs about a 6% error in $Q$, slightly less on the undershoot side:

- $\sqrt{1+\varepsilon} = 0.97$ gives $\varepsilon = -0.0591$.
- $\sqrt{1+\varepsilon} = 1.03$ gives $\varepsilon = +0.0609$.

Smallest $|\delta|$ that reaches 3% is $0.0591$, and only when $r \gg 10^{-5}$. Then

$$
\kappa_{\mathrm{abs}} \ge 0.0591 / 4.89\times 10^{-4} \approx 121.
$$

Check: $4.89\times 10^{-4} \times 121 = 0.05917$. So $\kappa_{\mathrm{abs}} \approx 121$ is the threshold where this worst-case bound first permits a 3% error in $\rho$. If $\varepsilon_5$ is not negligible next to $r$, the required $\kappa$ is higher. If the implementation uses split-K, the required $\kappa$ is higher by the ratio of the $\gamma$'s.

### How big is $\kappa$?

Algebra, from $Q = S_{ss} + S_{nn} + 2 S_{sn}$:

$$
\kappa = 1 + 4 \max(-S_{sn}, 0) / Q.
$$

$\kappa = 1$ whenever the cross term is nonnegative. $\kappa > 1$ only when $\alpha \odot s$ and $\beta \odot n$ are negatively correlated in that weighted dot product.

Cauchy–Schwarz gives $|S_{sn}| \le \sqrt{S_{ss} S_{nn}}$, and $\kappa$ can be arbitrarily large if $\alpha \odot s \approx -\beta \odot n$. The facts do not imply a finite uniform upper bound. I will not invent one.

They do imply that $\kappa \approx 121$ is an extreme alignment, not a typical draw:

- $\kappa = (P + 2\lambda)/(P - 2\lambda)$ with $P = S_{ss}+S_{nn}$ and $\lambda = |S_{sn}|$ in the negative case. $\kappa \ge 121$ needs $\lambda/P \ge 120/244 = 30/61 \approx 0.4918$. The Cauchy maximum of $\lambda/P$ is $1/2$, and only when $S_{ss} = S_{nn}$. So $\kappa \ge 121$ requires at least 98.4% of perfect anti-alignment ($60/61$), plus matched energies.
- $\alpha/\beta \in [0.18, 67]$ on the stated data, so the per-channel gain $\beta/\alpha$ spans about $0.0149$ to $5.56$, a factor of about 370. A single shared direction cannot cancel every channel. Rank-4 shared structure cannot realize a 370$\times$ per-channel gain pattern across 8192 channels.
- The stream is a fixed mean direction (weight 0.7) plus rank-4 shared structure (weight 0.9 in the generator) plus noise of relative variance $0.1$ when the scale is 1. That shared part is the same for every token. $n$ is a different tensor (unit-RMS attention branch) and changes with the token. A shared $s$ cannot anti-align with every token's $n$ at correlation $-0.984$.
- Random-sign estimate, not a measurement: $|\alpha\beta| \le 1/2$, $s$ and $n$ of scale $\sim 1$, so $\mathrm{std}(S_{sn}) \lesssim \tfrac12 \sqrt{N} \approx 45$, while $P$ is on the order of $N = 8192$. A few-sigma cross term moves $\kappa$ by a few percent ($\kappa \approx 1.02$ at one sigma, about $1.2$ at ten sigma). Outlier channels (1% of $s$ at $10\times$) change $\sum s^2$ by about $2\times$, not by $100\times$ in $\kappa$, unless those channels are also the anti-aligned ones.

Typical $\kappa$ on this distribution is $1 + O(10^{-2})$, i.e. a small constant, not hundreds. That is an argument from the facts, not a theorem and not a measurement.

### Is 3% reachable?

Two different readings.

Worst-case rounding, this bound: yes, the bound allows 3% once $\kappa_{\mathrm{abs}} \gtrsim 121$, if $Q/N \gg 10^{-5}$ and every rounding error aligns. $\kappa = 121$ is 98.4% anti-alignment, which the facts make unlikely and do not forbid for a single adversarial token. I cannot prove no generator draw reaches it.

Actual fp32, from the brief's E19b stress test: cancellation to 1% of the parts moved $\rho$ by 0.39%, against a 3% tolerance, and the real data do not cancel like that.

Translating "1% of its parts" as anti-parallel residual fraction $f = 0.01$, with $\kappa = ((2-f)/f)^2 = 199^2 = 39601$. The worst-case bound at that $\kappa$ is $4.89\times 10^{-4} \times 39601 \approx 19$, which is useless (it exceeds 1). The measured error was 0.39%. So the $\gamma_N$ bound is sufficient and very pessimistic; aligned rounding of 8192 terms is not what this sum does in practice.

If that one stress point scaled linearly in $\kappa$ up to 3%, the empirical $\kappa$ for 3% would be $39601 \times (0.03/0.0039) \approx 3.0\times 10^{5}$, i.e. residual fraction about $0.36\%$, worse than the constructed stress case. Linear extrapolation from one point is an estimate, not a proof. It is enough to say the following, which I will stand on:

- Under the worst-case model, $\kappa_{\mathrm{abs}} \approx 121$ is the 3% threshold.
- Under the only fp32 observation given, even $\kappa \sim 4\times 10^{4}$ produced 0.39%, not 3%.
- Real data do not cancel to 1%, and a 370$\times$ spread in $\beta/\alpha$ plus a shared low-rank stream makes $\kappa \sim 10^{2}$ or $10^{5}$ implausible.
- Therefore 3% in $\rho$ from this rewrite is not reached on the stated distribution. It is reachable only as constructed cancellation plus rounding far worse than E19b showed. I do not have a proof that the generator's support excludes $\kappa = 121$.

Directly forming $s_{1,c}$ and squaring would have condition 1 (sum of nonnegative terms) and error $\sim \gamma_N$, under $0.1\%$ on $\rho$. O1 pays $\kappa$ because $s$ and $n$ stream separately. That is the design trade, not a bug in the bound.

## Claims ledger

## Claims

C1 | 1 | g factors out of every W13 row sum: h = g * sum_b s[r,b] * sum_{k in b} x*c | exact
C2 | 1 | g2 factors out of every W2 row sum, same block pattern | exact
C3 | 1 | s and s2 factor out of each 16-wide inner sum only, not out of the full sum | exact
C4 | 1 | pulling g and g2 out saves 50319360 scale-multiplies per pair and 0 of the 28.3 MB | estimate
C5 | 1 | pulling s,s2 out of the 16-sum saves 47185920 multiplies versus a per-element baseline; a block-scaled kernel already has this | estimate
C6 | 2 | silu(g*a0)*(g*v0) == g*silu(g*a0)*v0 | exact
C7 | 2 | silu(g*a0)*(g*v0) == g**2*silu(a0)*v0 | approx, rejected; about 17% at z=1, g=2, outside 1.5e-2
C8 | 2 | silu(g*a0)*(g*v0) == g**2 * a0/(1+exp(-g*a0)) * v0 | exact
C9 | 3 | rmsnorm(alpha*u, eps) == sign(alpha)*rmsnorm(u, eps/alpha**2) for alpha != 0 | exact
C10 | 3 | g2 and the factored up-side g disappear into per-expert eps' = 1e-8/(g*g2)**2 plus a sign; gate g inside silu does not | exact
C11 | 3 | dropping alpha and leaving eps = 1e-8 is not within 1.5e-2 in general | estimate
C12 | 4 | p*u/sqrt(mean(u**2)+eps) == (p*rsqrt(mean(u**2)+eps))*u, one multiply per output | exact
C13 | 5 | sum of squares equals the sum of tile partials | exact
C14 | 5 | no finalized out[t,i] of a pair before that pair's last tile partial is reduced and rsqrt runs; other pairs do not gate it | exact
C15 | 5 | fp32 tile reduction of nonnegative squares moves the output scale by at most about 1.3e-4 relative | estimate
C16 | 6 | sum_e p_e*rmsnorm(y_e*(1+w), eps)[i] == (1+w[i])*sum_e c_e*y_e[i], with c_e from ss of y*(1+w) | exact
C17 | 6 | folding (1+w) into stored NVFP4 W2 or stored unpooler is illegal; fp32 epilogue or post-combine scale is legal | exact
C18 | 7 | byte, MMA, launch, and barrier counts for today, O7, and E9 are the tables in Puzzle 7 | estimate
C19 | 7 | today is cheaper at T=1 and at T=8; neither O7 nor E9 is worth doing for <= +0.7% | estimate
C20 | 7 | U @ sum c_s yhat_s == sum c_s (U @ yhat_s) in reals; E9 bf16 MMA is not the same rounding class as fp32-reduce-then-cast | exact
C21 | 8 | abs(Qhat-Q)/Q < 4.89e-4 * kappa_abs for sequential fp32, and kappa_abs = kappa when cross terms share a sign | exact
C22 | 8 | the worst-case bound first allows 3% error in rho at kappa_abs about 121, and only if Q/N >> 1e-5 | estimate
C23 | 8 | typical kappa is about 1; 3% is not reached on the stated distribution; E19b's 0.39% at 1% cancellation is the only fp32 observation | estimate
C24 | 1-6 | the fused epilogue is legal: lossless prepare, no FP8 matmul, fixed-shape CUDA graph | exact
