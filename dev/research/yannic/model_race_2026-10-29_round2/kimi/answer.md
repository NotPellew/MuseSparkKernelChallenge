## Puzzle 1

**Final answer:** Both global scales factor completely out of their dot products; each block scale factors only out of its own 16-term partial sum. Relative to the displayed formulas, this eliminates 50,331,648 per-weight global-scale multiplies, with a net saving of **50,319,360** after row scaling. Including block-scale factoring, the total net saving is **97,505,280 scale multiplies per pair**. The identities are exact in real arithmetic; they save no weight bytes.

**C1 — Up-projection.** Since \(g\) is constant for the expert and \(s[r,b]\) is constant over each 16-weight block:

```text
LHS: h[r] = sum(k=0..4095, x[k] * c[r,k] * s[r,floor(k/16)] * g)
RHS: h[r] = g * sum(b=0..255,
                    s[r,b] * sum(q=0..15,
                                 x[16*b+q] * c[r,16*b+q]))
```

**C2 — Down-projection.** Likewise:

```text
LHS: y[i] = sum(j=0..4095, inter[j] * c2[i,j] * s2[i,floor(j/16)] * g2)
RHS: y[i] = g2 * sum(b=0..255,
                     s2[i,b] * sum(q=0..15,
                                   inter[16*b+q] * c2[i,16*b+q]))
```

Neither block scale can be taken outside the full 4096-term sum because it generally varies with \(b\).

**C3 — Multiplication count.** Counting the displayed dequantization literally as one `c*s` multiply and one `*g` multiply per weight:

| Scale factoring | Original multiplies | Remaining multiplies | Net saved |
|---|---:|---:|---:|
| W13 global \(g\) | 33,554,432 | 8,192 row scalings | 33,546,240 |
| W2 global \(g_2\) | 16,777,216 | 4,096 row scalings | 16,773,120 |
| W13 block scales | 33,554,432 | \(8192\times256=2,097,152\) | 31,457,280 |
| W2 block scales | 16,777,216 | \(4096\times256=1,048,576\) | 15,728,640 |

Thus:

- Global-scale factoring alone: **50,319,360 multiplies saved per pair**.
- Block-scale factoring alone: **47,185,920 saved**.
- Together: scale overhead falls from \(2\times50,331,648=100,663,296\) to \(3,158,016\), saving **97,505,280 multiplies per pair**.

The 50,331,648 dot-product multiply-adds are unchanged. These are algebraic counts relative to the formulas, not claims about what the current kernel already avoids.

**Cost and legality:** The rewrite requires no weight modification or lossy scale folding, no FP8 matmul, and only fixed-shape arithmetic inside the timed kernel, so it is legal in principle and CUDA-graph capturable. It saves **0 weight bytes** and leaves the roughly 6 µs weight-streaming floor unchanged. It needs **no additional pass** when fused into the dot-product/epilogue; actual microsecond savings are unmeasured and cannot be inferred from the multiply count.

Both identities are **exact in real arithmetic**. Floating-point evaluation reassociates multiplications and, in the block formulation, accumulation, so bitwise equality is not claimed; the numerical error has not been measured or bounded here.

## Puzzle 2

**Final answer:** With \(a=gA\) and \(v=gV\), the exact identity is \(\mathrm{silu}(gA)(gV)=g^2AV\sigma(gA)\). Thus an overall \(g^2\) can be carried past step 2, but the \(g\) inside \(\sigma(gA)\) cannot be removed. Replacing \(\sigma(gA)\) by \(\sigma(A)\) is not exact. Carrying \(g^2\) downstream can defer 4,096 element multiplies per pair; reapplying it immediately gives no net saving.

**C4 — Exact gated-activation rewrite.** Let \(\sigma(z)=1/(1+e^{-z})\). For each expert position \(j\):

```text
LHS: silu(g*A[j]) * (g*V[j])
RHS: g**2 * A[j] * sigmoid(g*A[j]) * V[j]
```

This is **exact in real arithmetic**. One factor of \(g\) comes from the up-path value \(V\); the other comes from the explicit \(z\) in \(\mathrm{silu}(z)=z\sigma(z)\).

**C5 — The gate-internal scale remains.** In general,

\[
\mathrm{silu}(gA)\neq g\,\mathrm{silu}(A),
\qquad
\sigma(gA)\neq\sigma(A).
\]

Consequently, the tempting rewrite

```text
LHS: silu(g*A[j]) * (g*V[j])
RHS: g**2 * silu(A[j]) * V[j]
```

is **not an identity** and is not claimed as an approximation: it incorrectly evaluates the sigmoid at \(A\) rather than \(gA\), with no general small-error bound.

The exact C4 identity also changes floating-point association, so bitwise equality to the reference is not claimed; its finite-precision error is unmeasured here.

**C6 — Saving and legality.** Starting from Puzzle 1’s factored form, applying \(g\) to all 8,192 values of \(h\) costs 8,192 multiplies. C4 instead requires:

- 4,096 multiplies to form \(gA\) for the sigmoid;
- no scaling of \(V\);
- a carried scalar \(g^2\), if the downstream computation absorbs it.

That defers **4,096 element multiplies per pair**. If the RHS explicitly multiplies every `inter[j]` by \(g^2\), it adds those 4,096 multiplies back, so the net saving at that point is **zero**. No further end-to-end saving is counted here.

The rewrite changes **0 weight bytes**, needs **no additional pass** when the scalar is carried through the existing dataflow, and has **unmeasured microsecond impact**. It requires no weight folding or FP8 matmul and is CUDA-graph capturable, so it is legal in principle.

## Puzzle 3

**Final answer:** For any nonzero common scalar \(\lambda\), `post_norm(λ*y, w, eps) = sign(λ)*post_norm(y, w, eps/λ**2)`. Thus positive \(g_2\), or the combined scalar \(g^2g_2\) from C4, can be removed from \(y\), but exactly only by adjusting epsilon. With \(\epsilon=10^{-8}\), simply dropping the scale without changing epsilon is not exact. This saves 4,096 \(y\)-scaling multiplies per pair.

**C7 — Exact scale/epsilon identity.** Here `post_expert_norm` includes the elementwise multiplication by `(1+w)`:

```text
LHS: post_expert_norm(lambda*y, w, eps)
RHS: sign(lambda) * post_expert_norm(y, w, eps/lambda**2)
```

For real \(\lambda\neq0\), this is **exact in real arithmetic**. Writing \(u=y\odot(1+w)\) and \(m=\operatorname{mean}(u^2)\),

\[
\frac{\lambda u}{\sqrt{\lambda^2m+\epsilon}}
=
\operatorname{sign}(\lambda)\,
\frac{u}{\sqrt{m+\epsilon/\lambda^2}}.
\]

Quantization scales are normally positive, so the sign is ordinarily \(+1\). The zero-scale case must be handled separately: the LHS then produces zero, while the epsilon transform is undefined.

For the combined scalar from C4, assuming \(g\neq0\) and \(g_2>0\):

```text
LHS: post_expert_norm(g**2 * g2 * y_raw, w, 1e-8)
RHS: post_expert_norm(y_raw, w, 1e-8/(g**4 * g2**2))
```

This is also **exact in real arithmetic**. Floating-point evaluation is not claimed to be bitwise identical; rounding and possible underflow/overflow in the transformed epsilon have not been tested.

**C8 — What cannot simply disappear.** With \(\epsilon=0\), any nonzero positive common scale cancels without leaving an epsilon correction. With the actual \(\epsilon=10^{-8}\), dropping the scale while retaining the same epsilon is only an approximation, not an identity.

For positive \(\lambda\), the exact scaled result and the scale-dropped approximation differ by the factor

\[
\frac{n_{\lambda}}{n_{\mathrm{dropped}}}
=
\sqrt{\frac{m+\epsilon}{m+\epsilon/\lambda^2}}.
\]

Its error therefore depends on \(m\); when \(m\) is comparable to or smaller than the relevant epsilon term, it need not be small. No judge-tolerance guarantee follows without data.

The elementwise factor \(1+w[i]\) cannot cancel this way because it is not constant across output channels. The routing weight \(p\), applied after normalization, also cannot disappear from the final output.

**C9 — Saving and legality.** Removing \(g_2\)’s explicit scaling of 4,096 \(y\) values saves **4,096 element multiplies per pair**, plus only \(O(1)\) scalar work to form the adjusted epsilon. Combined with C4’s deferred \(g^2\), the 12,288 row-scaling multiplies from Puzzle 1 reduce to the 4,096 gate-scaling multiplies, a cumulative saving of **8,192 element multiplies per pair**.

The remaining norm work—including `(1+w)`, the sum of squares, and normalization—is unchanged. The rewrite saves **0 weight bytes**, adds **no pass**, and has **unmeasured microsecond impact**. It requires no weight folding or FP8 matmul and is CUDA-graph capturable, so it is legal in principle.

## Puzzle 4

**Final answer:** Define \(r=\operatorname{rsqrt}(\operatorname{mean}(u^2)+\epsilon)\) and \(q=pr\). Then `out += p*(u*r)` becomes `out += q*u`, reducing two output multiplies to one after \(u\) has been formed. This is exact in real arithmetic and saves **4,096 element multiplies per pair**, at the cost of one scalar multiply. It does not remove the norm dependency or eliminate \(p\)’s effect on the output.

**C10 — Exact combine rewrite.** Let \(u=y\odot(1+w)\). For each output channel:

```text
LHS: out[t,i] += p * (u[i] * rsqrt(mean(u**2) + eps))
RHS: out[t,i] += (p * rsqrt(mean(u**2) + eps)) * u[i]
```

Equivalently, compute the scalar \(q=p\,r\) once per \((t,e)\) pair and then apply \(q\,u[i]\). The identity is **exact in real arithmetic** by associativity and commutativity of multiplication. It works for positive, negative, or zero \(p\).

In floating point, `(u*r)*p` and `u*(p*r)` can round differently, so bitwise equality is not claimed; the numerical difference has not been measured.

**C11 — Scope of the saving.** This does not move \(p\) through RMSNorm or cancel it: \(q\) still contains \(p\), as required by the final output. The scalar \(q\) can be formed only after the sum of squares is available, so the normalization barrier and tail remain unchanged.

This is also the \(c_s\) formulation shown later in the brief’s S5 description. Therefore, the multiplication count below is relative to the literal reference ordering, not a claim that the current kernel still performs both vector multiplies.

**C12 — Cost and legality.** For each pair:

- Reference ordering: \(u*r\) costs 4,096 multiplies, and multiplication by \(p\) costs another 4,096.
- Rewrite: one scalar \(p*r\), then 4,096 multiplies \(q*u\).
- **Net saving: 4,096 element multiplies per pair**, plus \(O(1)\) scalar work.

The `(1+w)` multiplication and output accumulation are unchanged. The identity itself saves **0 input or weight bytes** and does not inherently remove a pass. A fused implementation could avoid materializing the 16 KiB FP32 normalized temporary, but that implementation-dependent traffic saving is not counted here. Microsecond impact is unmeasured.

No weight repacking or FP8 matmul is needed, and all arithmetic is fixed-shape and CUDA-graph capturable, so the rewrite is legal in principle.

## Puzzle 5

**Final answer:** Yes. Each tile can accumulate its own sum of squares into \(ss\) as soon as it finishes; this is exact in real arithmetic. However, no final normalized contribution can be written until **all 4096 channels of that pair have contributed to \(ss\)** and the result is visible across CTAs. This can eliminate a separate reduction pass, but not the completion dependency. A token’s final `out` additionally requires all its expert contributions.

**C13 — Exact tiled reduction.** For any disjoint tiling of the 4096 output channels:

```text
LHS: ss = sum(i=0..4095, u[i]**2)
RHS: ss = sum(tile in tiles, sum(i in tile, u[i]**2))
```

This is **exact in real arithmetic**. A tile can compute its inner sum while \(u\) is still in registers, store \(u\) for the later output stage, and atomically add the partial sum to the pair’s \(ss\).

FP32 atomic accumulation changes addition order and can be nondeterministic, so bitwise equality with the reference reduction is not claimed. Its numerical error has not been measured or bounded here.

**C14 — Earliest legal output write.** The schedule is:

1. Each tile computes \(u[i]=y[i](1+w[i])\), its partial sum, and an atomic contribution to \(ss\).
2. A completion counter, grid barrier, or equivalent release/acquire synchronization establishes that every tile has contributed and that \(ss\) and stored \(u\) are visible.
3. Only then can the kernel form `rsqrt(ss/4096 + eps)` and write normalized contributions.

Thus the earliest pair contribution can be written is **immediately after the last tile’s contribution becomes visible**, plus the scalar normalization setup. Using a partial \(ss\) would produce the wrong normalization.

A grid-wide barrier is not mathematically necessary: per-pair completion tracking could allow one pair to proceed while unrelated pairs remain unfinished. CTAs must nevertheless wait, or a later epilogue/kernel must perform their output work. The final `out[t,i]` is complete only after every routed expert contributing to token \(t\) has been accumulated, including any required cross-GPU reduction.

**C15 — Cost and legality.** Assuming tiles already store \(u=\hat y\):

- **Multiplies:** 0 saved; all 4096 squares are still computed. The rewrite adds one atomic accumulation and completion bookkeeping per tile.
- **Bytes:** 0 weight bytes saved. If the old implementation had a separate full-vector reduction read, it can eliminate one FP32 \(u\) re-read of \(4096\times4=16{,}384\) bytes per pair. If that read was already fused with the output pass, the saving is 0.
- **Passes:** one separate sum-of-squares pass can be removed; the normalized output pass remains.
- **Time:** waiting can overlap with unfinished tiles, but the microsecond saving is unmeasured and cannot be inferred without tile timing and synchronization costs.

No weight changes or FP8 matmuls are involved. Atomics and counters are CUDA-graph capturable provided their state is initialized/reset within the captured execution and no host synchronization is introduced, so the approach is legal in principle.

## Puzzle 6

**Final answer:** Yes: \((1+w)\) can be applied to the **combined token vector** before the unpooler, rather than to each normalized expert contribution. This is exact only if every expert’s sum of squares is still computed using \((1+w)y_s\). It moves the combine-stage application from once per pair to once per token, but does **not** provide a net end-to-end multiply saving by itself, because the norm denominators still need the per-pair weighting.

**C16 — Exact post-combine rewrite.** Let \(d[i]=1+w[i]\), and retain the original coefficient

\[
c_s=p_s\,\operatorname{rsqrt}\!\left(\operatorname{mean}((d\odot y_s)^2)+\epsilon\right).
\]

Then, for the expert pairs \(s\) belonging to token \(t\):

```text
LHS: m[t,i] = sum(s in token(t), c_s * (d[i] * y_s[i]))
RHS: m[t,i] = d[i] * sum(s in token(t), c_s * y_s[i])
```

This is **exact in real arithmetic**. Thus the raw weighted contributions can first be combined into a temporary token vector, with \(d\) applied once afterward to produce \(m\).

Crucially, \(c_s\) is unchanged. Recomputing it from `mean(y_s**2)` without \(d\) would be a different, generally incorrect normalization.

**C17 — There is no free multiply saving.** Moving \(d\) after the combine saves \(4096(P-T)\) applications **in that stage**, where \(P\) is the total number of pair rows and \(T\) the number of tokens. However, each pair’s sum of squares still requires

\[
ss_s=\sum_i d[i]^2y_s[i]^2.
\]

Even granting a reusable `d**2` vector for free, the straightforward operation counts are:

- Reference: \(PD\) to form \(d\,y_s\), \(PD\) to square it, and \(PD\) for \(c_s(d\,y_s)\): **\(3PD\)** multiplies.
- Moved form: \(PD\) for \(y_s^2\), \(PD\) to multiply by \(d^2\), \(PD\) for \(c_sy_s\), and \(TD\) for the final token scaling: **\(3PD+TD\)** multiplies, where \(D=4096\).

So the rewrite alone saves **0 net multiplies** and, under this literal count, adds \(TD\). Computing `d**2` also entails a small one-time cost. It may only become useful as part of a broader fusion or if some norm-weighted work already exists for another reason.

**C18 — Bytes, precision, and legality.** Storing raw \(y_s\) instead of \(\hat y_s=d\odot y_s\) has the same 16 KiB FP32 row size, so there is **0 inherent byte saving** and no guaranteed pass saving. The final token scaling can be fused into the combine epilogue or unpooler prologue; otherwise it adds a pass. Microsecond impact is unmeasured.

The identity is legal and CUDA-graph capturable without modifying \(W_2\) or using FP8 matmuls. Floating-point evaluation reassociates the weighting and can round differently, so bitwise equality and judge-tolerance compliance remain unverified.

## Puzzle 7

**Final answer:** At \(T=1\), E9 has the lower work of the two rewrites: assuming the MoE emits BF16 \(\hat y\), it reads 64 KiB per CTA versus O7’s 128 KiB, with the same 8 padded MMA rows. At \(T=8\), E9 halves O7’s \(\hat y\) traffic but needs 64 MMA rows instead of 8; today reads only 1 MiB of \(\hat y\) in total, so neither rewrite is a demonstrated improvement. E9 is exact in real arithmetic, but not bitwise equivalent to today’s BF16 rounding sequence.

**C19 — O7 changes placement, not the formula.** O7 recomputes the same combine independently in every unpooler CTA:

```text
LHS: m[t] = sum(s in token(t), c_s * yhat_s)    # once in MoE S5
RHS: m[t] = sum(s in token(t), c_s * yhat_s)    # independently per unpooler CTA
```

This is **exact in real arithmetic** and can produce the same FP32 value if each CTA uses the same operation order. Its cost is redundant reading and arithmetic.

**C20 — Byte, MMA, and synchronization counts.** Let \(P=8T\) be the number of pair rows. For each of 128 unpooler CTAs:

- \(U\): \(8\times4096\times1.5=49{,}152\) bytes = **48 KiB per CTA**, or **6 MiB total**, in every variant.
- Today: S5 reads \(P\) FP32 \(\hat y\) rows once in total; there is no separate \(ss\) read.
- O7: every CTA reads \(P\) FP32 rows and \(P\) FP32 sums: \(16P\) KiB plus \(4P\) bytes.
- E9: every CTA reads \(P\) BF16 rows and \(P\) FP32 sums: \(8P\) KiB plus \(4P\) bytes.

Thus the requested per-CTA reads are:

| Variant | \(T=1\), \(P=8\) | \(T=8\), \(P=64\) |
|---|---:|---:|
| Today, unpooler CTA | 48 KiB \(U\) | 48 KiB \(U\) |
| O7 | 48 KiB \(U\) + 128 KiB \(\hat y\) + 32 B \(ss\) | 48 KiB \(U\) + 1 MiB \(\hat y\) + 256 B \(ss\) |
| E9 | 48 KiB \(U\) + 64 KiB \(\hat y\) + 32 B \(ss\) | 48 KiB \(U\) + 512 KiB \(\hat y\) + 256 B \(ss\) |

Including all 128 CTAs and today’s MoE S5:

| Variant | \(T=1\): total \(U+\hat y+ss\) | \(T=8\): total \(U+\hat y+ss\) |
|---|---:|---:|
| Today | 6 MiB + 0.125 MiB + 0 | 6 MiB + 1 MiB + 0 |
| O7 | 6 MiB + 16 MiB + 4 KiB | 6 MiB + 128 MiB + 32 KiB |
| E9 | 6 MiB + 8 MiB + 4 KiB | 6 MiB + 70 MiB + 32 KiB |

These counts exclude routing weights, \(m\), outputs, and writes. If E9 loads FP32 \(\hat y\) and converts it on the fly rather than having the existing MoE epilogue emit BF16, its \(\hat y\) bytes double; the BF16-store count assumes \(ss\) is accumulated before that rounding and requires no extra pass.

The unpooler MMA-row counts are:

| Variant | \(T=1\) | \(T=8\) |
|---|---:|---:|
| Today / O7 | 8 after padding | 8 |
| E9 | 8 | 64 |

Synchronization differs:

- **Today:** 2 launches, one MoE grid barrier, then the kernel boundary.
- **O7:** 2 launches, no internal grid barrier; the kernel boundary supplies the global dependency.
- **E9:** 1 launch if fused as the stated epilogue, with no grid barrier but per-pair readiness waits. If retained as a second kernel, it also needs 2 launches and its boundary, and \(ss\) cannot still be finishing while that kernel streams \(U\).

**C21 — E9 linearity and rounding.** The algebraic rewrite is:

```text
LHS: f[t,o] = sum(i=0..4095,
                  U[o,i] * sum(s in token(t), c_s*yhat_s[i]))
RHS: f[t,o] = sum(s in token(t),
                  c_s * sum(i=0..4095, U[o,i]*yhat_s[i]))
```

This is **exact in real arithmetic**.

It is **not bitwise exact in finite precision**. Today combines FP32 \(\hat y\), converts the resulting \(m\) to BF16, and performs BF16-input/FP32-accumulate MMA. E9 rounds each pair’s \(\hat y\) to BF16 before its MMA, then applies \(c_s\) and combines pair outputs. Both use the same **MMA precision class**, and no FP8 is introduced, but rounding occurs at different points and the addition order changes. Output error is data- and cancellation-dependent; no numerical error bound or judge-tolerance validation is available here.

**C22 — Verdict and legality.** At \(T=1\), E9 is cheaper than O7 on the counted streams and MMA rows, but whether either beats today depends on unmeasured L2 bandwidth and synchronization savings. At \(T=8\), E9 trades half of O7’s \(\hat y\) traffic for eight times the MMA rows; today has dramatically less traffic and only 8 rows, making it the sensible default absent measurements.

For an estimated total-score ceiling of only \(+0.7\%\), neither is justified as a blanket change. A \(T=1\)-only E9/O7 experiment is defensible if profiling attributes meaningful time to S4+S5; the \(T=8\) variants look unattractive. No microsecond improvement is claimed. Both approaches can avoid weight modification and FP8 matmuls and can be CUDA-graph capturable with correctly reset atomics/readiness state.


