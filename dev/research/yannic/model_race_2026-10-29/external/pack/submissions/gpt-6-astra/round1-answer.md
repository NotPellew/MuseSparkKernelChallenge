# Round 1 submission - GPT-6 Astra

This is an independent pen-and-paper answer to all eight puzzles. I read the complete prompt and both supplied reference files. I did not execute code, use calculation tools, inspect another contestant's work, or measure a kernel.

**Conventions.** Use column vectors, $D=4096$, $d_i=1+w_i$, and
$$
R_\epsilon(z)=\frac{z}{\sqrt{D^{-1}\sum_i z_i^2+\epsilon}}.
$$
An **exact** identity below is exact in real arithmetic on the supplied numerical values, not a promise of identical floating-point bits. Reassociated reductions, moving a multiplication across a dot product, and moving BF16 conversions can change numerical results. Without bounds on cancellation, there is no uniform relative-output-error guarantee merely because an identity is exact over the reals.

All proposed implementations are runtime rearrangements: `prepare()` retains only lossless repacking, FP8 scale storage is not an FP8 matmul, and any matmuls discussed use permitted arithmetic such as BF16 with FP32 accumulation. Graph capture also requires preallocated buffers and graph-safe initialization/dependencies; it does not make an unsynchronized producer-consumer algorithm correct. No new timing below is a measurement.

## Puzzle 1

### Global scales and block scales

Both expert-global scales can leave their entire respective dot products. A block scale can leave its 16-element inner sum, but not the outer sum over blocks:

```text
LHS: h[r] = sum_k x[k] * (c[r,k] * s[r,b(k)] * g)
RHS: h[r] = g * sum_b (s[r,b] * sum_{k in block b} x[k] * c[r,k])
```

```text
LHS: y[i] = sum_j inter[j] * (c2[i,j] * s2[i,b(j)] * g2)
RHS: y[i] = g2 * sum_b (s2[i,b] * sum_{j in block b} inter[j] * c2[i,j])
```

Both identities are **exact in real arithmetic**. In particular, a scale that changes with output row cannot be absorbed into one shared input vector, and a scale that changes with block cannot leave the complete dot product.

The following counts compare against multiplying each decoded code by its block scale and global scale separately for each pair. They count scalar scale multiplications, not saved tensor-core MACs.

| Projection | Weight count | Global-scale multiplies removed | Block-scale multiplies removed |
|---|---:|---:|---:|
| W13 | 33,554,432 | 33,554,432 - 8,192 = **33,546,240** | 33,554,432 - 2,097,152 = **31,457,280** |
| W2 | 16,777,216 | 16,777,216 - 4,096 = **16,773,120** | 16,777,216 - 1,048,576 = **15,728,640** |
| Total | 50,331,648 | **50,319,360** | **47,185,920** |

Together, the identities reduce these scale multiplications from 100,663,296 to 3,158,016: 3,145,728 block multiplications plus 12,288 global multiplications. The nominal saving is **97,505,280 scalar multiplies per pair** against that particular naive implementation.

There are important qualifications:

- The 50,331,648 main projection MACs remain. A per-16-element partial-dot implementation is not automatically faster than a tensor-core-friendly dequantization pipeline.
- The Python reference dequantizes an expert for all its selected token rows together. With reuse across multiple tokens, weight-decode work is amortized; the naive per-pair saving is not a measured saving against that batched reference.
- If the current kernel already shares block scales or hoists global scales, those savings have already been taken.

**Bytes and legality.** The compressed weight stream remains 28,311,552 bytes per touched expert. Its nominal 4.8 TB/s streaming floor remains about **5.90 us**. Hoisting alone removes neither a weight byte nor a required activation reduction. Both identities are legal as runtime arithmetic, with unchanged stored weights and graph-capturable fixed-shape work. Their finite-precision error depends on the reduction and dequantization orders; I do not claim bitwise equivalence or a measured speedup.

## Puzzle 2

Let the scale-free decoded matrices be
$$
A_{13}[r,k]=c[r,k]s[r,b(k)],\qquad A_2[i,j]=c_2[i,j]s_2[i,b(j)],
$$
and split $A_{13}x$ into $a_0,v_0$. Thus the reference gate and up values are $g a_0,g v_0$.

The up-branch copy of $g$ is an ordinary scalar multiplier and can leave the activation product:

```text
LHS: silu(g*a0) * (g*v0)
RHS: g * (silu(g*a0) * v0)
```

Expanding SiLU exposes another multiplicative copy, but leaves the essential scale inside the sigmoid:

```text
LHS: silu(g*a0) * (g*v0)
RHS: (g*g) * (a0 * v0 * sigmoid(g*a0))
```

Here and below vector products are elementwise. Both identities are **exact in real arithmetic**, including negative $g$.

The resulting full down-projection identity is:

```text
LHS: y = g2 * (A2 @ (silu(g*a0) * (g*v0)))
RHS: y = (g*g2) * (A2 @ (silu(g*a0) * v0))
       = (g*g*g2) * (A2 @ (a0 * v0 * sigmoid(g*a0)))
```

The parentheses specify that the scalar on each side multiplies the matrix-vector result. Equivalently, one may carry only the up-branch factor and use the outer scalar $g g_2$ with intermediate `silu(g*a0)*v0`.

**What cannot move:** replacing `sigmoid(g*a0)` by `sigmoid(a0)`, or treating `silu(g*a0)` as `g*silu(a0)`, is not generally valid. There is no input-independent small relative-error guarantee for that substitution. In particular, exposing $g^2$ does not make the gate independent of $g$.

**Saving.** Relative to Puzzle 1's ordinary scaled gate/up implementation, carrying the up factor to the existing W2 output scale avoids **4,096 up-vector multiplies**, at a cost of one or two pair-scalar products. It does not remove the 4,096 multiplications needed to form the sigmoid argument `g*a0`. Exposing the second factor through the SiLU formula does not save another 4,096 gate-argument multiplications.

No weight bytes or projection MACs disappear. This is legal runtime algebra, without modifying weights; it can be fused into a capturable activation/down-projection pipeline. It changes rounding order and possibly intermediate dynamic range, so the real identity alone is not a finite-precision accuracy certificate.

## Puzzle 3

### Exact cancellation requires changing epsilon

For a scalar $A\ne0$ and an arbitrary vector $q$:

```text
LHS: rmsnorm(A*q, eps)
RHS: sign(A) * rmsnorm(q, eps/(A*A))
```

This is **exact in real arithmetic**, because
$$
\sqrt{A^2\,\operatorname{mean}(q^2)+\epsilon}
=|A|\sqrt{\operatorname{mean}(q^2)+\epsilon/A^2}.
$$

Apply this to Puzzle 2:
$$
z=A_2(a_0\odot v_0\odot \sigma(g a_0)),\qquad q=d\odot z,\qquad A=g^2g_2.
$$

```text
LHS: n = rmsnorm((g*g*g2) * (d*z), eps)
RHS: n = sign(g2) * rmsnorm(d*z, eps/(g**4 * g2**2))
       # g != 0 and g2 != 0
```

This is exact over the reals. For positive scales the sign is simply positive. The explicit output amplitude $g^2g_2$ disappears, but:

- $g_2$ still matters through the effective epsilon, and through its sign if negative.
- $g$ still matters inside the sigmoid, as well as through epsilon.
- If $g=0$ or $g_2=0$, the original expert output is zero for finite inputs. Return that zero contribution rather than divide epsilon by zero.

Thus saying that these scales "disappear entirely" is only correct for their explicit amplitude multiplications, not for all dependence on them.

### When is dropping epsilon an acceptable approximation?

For $M=\operatorname{mean}(q^2)>0$:

```text
LHS: rmsnorm(A*q, eps)
RHS: sign(A) * q / sqrt(mean(q*q))
```

This second rewrite is **approximate** when $\epsilon>0$. Its exact relative vector error, measured against the LHS, is
$$
\sqrt{1+\delta}-1\ \le\ \frac{\delta}{2},
\qquad
\delta=\frac{\epsilon}{A^2M}.
$$

For example, a 1.5% bound on this isolated vector requires
$$
\delta\le (1.015)^2-1=0.030225.
$$
The analogous 7.5% isolated-vector threshold is $\delta\le0.155625$. Neither is an overall-output certificate: contributions from different experts can cancel, amplifying their individual errors relative to the combined output. At $M=0$ the epsilon-free expression is undefined, whereas the reference returns zero. No supplied fact provides a uniform lower bound on $A^2M$.

Simply removing $A$ while leaving epsilon unchanged is also not the exact identity. It compares denominators $M+\epsilon$ and $M+\epsilon/A^2$.

**Saving and legality.** The exact epsilon-adjusted identity removes another **4,096 output-amplitude multiplies** after Puzzle 2, in exchange for $O(1)$ scalar scale/epsilon arithmetic per pair. Puzzles 2 and 3 together remove about **8,192 vector-scale multiplies** relative to Puzzle 1's conventional placement; these are not two independent removals of the same operations. Weight bytes and the norm reduction are unchanged.

The exact version is legal runtime arithmetic. An epsilon-dropping version is structurally legal but its tolerance compliance is unproved. Extreme scale values also require care: forming $A^2$ or $\epsilon/A^2$ naively can overflow or underflow even when the real identity is valid.

## Puzzle 4

Compute one pair coefficient and use it for all coordinates:

```text
LHS: contribution[i] = p * (u[i] * rsqrt(mean(u*u) + eps))
RHS: c = p * rsqrt(mean(u*u) + eps)
     contribution[i] = u[i] * c
```

This is **exact in real arithmetic**. It changes two vector multiplies into one vector multiply and one scalar multiply: **8,192 becomes 4,097**, saving **4,095 multiplies per pair**. The final multiply can be part of an FMA into the output accumulator.

With Puzzle 3, put the retained sign and adjusted epsilon into the same pair coefficient. This does not absorb the routing probability into RMSNorm itself: doing that would generally normalize away a magnitude that the output must retain.

"One multiply per output" here means one multiply for **normalization plus routing**, after the vector supplied to that multiply is available. Forming `u=d*y` and computing the squared norm are separate work.

For fixed, already-computed FP32 $u,p,r=\operatorname{rsqrt}(\cdots)$, each two-multiply parenthesization has at most $\gamma_2$ relative product error under the normal finite-arithmetic model. Their absolute difference is bounded by $2\gamma_2|upr|$, approximately $4u_{32}|upr|$. This is a local rounding statement, not a bound after a cancelling multi-expert accumulation.

**Bytes and legality.** If normalization and routing were separate vector passes, fusion can remove the intervening pass. An already-fused epilogue saves arithmetic, not necessarily any bytes or launch. The rewrite is legal and graph-capturable with no stored-weight changes and no FP8 matmul.

## Puzzle 5

### Stream the energy reduction, not the final normalization

For a disjoint partition of the output coordinates into tiles $I_\ell$:

```text
LHS: S = sum_{i=0..4095} u[i]**2
RHS: S = sum_tiles partial[tile]
     partial[tile] = sum_{i in I_tile} u[i]**2
```

This is **exact over the reals**. Each producer can compute its partial as soon as it has the final values of that output tile. Partial sums can be reduced by a known tree, by a final reducer, or by atomics.

There is an important restriction: if different CTAs produce split-K contributions to the *same* output coordinates, those are not disjoint output tiles. Squaring those contributions independently loses cross terms:

```text
LHS: sum_i (sum_kpart u_kpart[i])**2
RHS: sum_kpart sum_i u_kpart[i]**2
     + 2*sum_{a<b} sum_i u_a[i]*u_b[i]
```

The displayed identity is exact; dropping its second line is not. Finish each coordinate's projection reduction before using its square, unless the cross terms are explicitly included.

### Earliest final write

For a nonzero routing weight, a general final normalized coordinate cannot be determined until **all coordinates of that pair's row have contributed to a published, complete norm**. An unfinished tile can change the denominator of every output coordinate, even coordinates whose numerators finished long ago.

What can happen earlier:

- Write unnormalized output tiles and partial energies to scratch.
- Finish a pair independently of unrelated pairs once its own norm is complete.
- Add that pair's final contributions to a token accumulator once they are ready.

But `out[t,i]` is final only after every required local pair for token $t$ has contributed. Another token's unfinished rows need not hold it up. A zero routing weight or a separately proved zero contribution is a trivial exception, not a general solution to the barrier.

For device-side readiness, publish the output data and completed reductions with appropriate ordering before publishing completion, and consume them with matching synchronization. Reset sums/counters on every graph replay. A spinning consumer that prevents its producer from being scheduled can deadlock; a noncooperative "grid barrier" is not made safe by CUDA graph capture.

**Saving.** There are still 4,096 squares and a row-wide reduction. Accumulating while the producer has the values can avoid a dedicated **16 KiB FP32 norm reread per pair**, if such a separate reread existed. It also adds tile partials or atomic updates. If S5 already reads each row once and reuses the loaded values for both its norm and combine, moving the reduction earlier does **not** automatically save that read; the combine still needs the vector.

The potential win is overlapping reduction work with production and replacing an unnecessarily global readiness condition with per-row readiness. It does not remove the last-tile dependency. No microsecond saving is established by the supplied data. These schemes are legal with lossless weight storage and correct graph-safe synchronization; atomic reduction order need not be bitwise deterministic.

## Puzzle 6

The common diagonal factor can leave the **expert combine**, while staying inside every expert's normalization metric:

```text
LHS: m[i] = sum_s p[s] * (d[i]*y[s,i])
             / sqrt(mean_j((d[j]*y[s,j])**2) + eps)
RHS: c[s] = p[s] / sqrt(mean_j(d[j]**2 * y[s,j]**2) + eps)
     m[i] = d[i] * sum_s c[s]*y[s,i]
```

This is **exact over the reals**, even for zero or negative entries of $d$. It permits applying $d$ to the combined vector, for example in the output/combine epilogue or when supplying the next operator's activation. No expert matrix is modified.

It does **not** permit replacing the denominator by unweighted `mean(y*y)`. Coordinate-dependent $d$ is not the scalar from Puzzle 3.

### Do not double-count the saving

With $R$ pairs for one token, the common numerator factor has $R D$ appearances on the LHS and only $D$ on the RHS. At $R=8$, that is **28,672 candidate numerator multiplications removed**.

However, the best ordinary implementation has already formed `u=d*y` for the energy and can reuse that same `u` for the numerator. A straightforward operation count, after Puzzle 4, is:

| Implementation | Per-pair vector multiplications | Extra per-token work |
|---|---:|---:|
| Form `u=d*y`; square `u`; accumulate `c*u` | $3D$ | None |
| Square `y`; weight energy by `d*d`; accumulate `c*y` | $3D$ | $D$ to apply `d` after combine |

The second implementation also needs the calculation of `d*d`, ideally amortized over the call. Therefore this rearrangement does **not** guarantee a net multiply saving against a well-fused implementation. It is attractive if the energy calculation already uses the weighted metric, or if the new placement enables useful fusion/buffering; it is not a license to count the numerator saving while forgetting denominator work.

**Bytes and legality.** Projection weight bytes are unchanged. Potential pass/buffer savings depend on the surrounding kernel, and no timing can be assigned from the prompt. Compute derived factors at runtime under the strict `prepare()` rule; do not silently cache a transformed W2, transformed unpooler, or derived weight arithmetic in `prepare()`. A runtime vector epilogue is legal, requires no FP8 matmul, and is graph-capturable.

## Puzzle 7

### Identities and accounting assumptions

For $c_s=wts_s/\sqrt{ss_s/D+10^{-8}}$, O7 keeps the same mathematical combine but reproduces it in every unpooler output tile:

```text
LHS: f[t] = U @ (sum_{s in t} c[s]*yhat[s])
RHS: for each disjoint output tile J:
         f[t,J] = U[J,:] @ (sum_{s in t} c[s]*yhat[s])
```

E9 distributes the linear map:

```text
LHS: f[t] = U @ (sum_{s in t} c[s]*yhat[s])
RHS: f[t] = sum_{s in t} c[s] * (U @ yhat[s])
```

Both are **exact real-arithmetic identities**, using the same pair coefficients. Finite-precision equivalence is addressed separately below.

For the tables, assume:

- Worst-case $P=8T$ local pairs, $D=4096$, 1,024 unpooler outputs.
- 128 output tiles/CTAs, each owning eight unpooler outputs.
- The supplied packed U costs 1.5 bytes/value: **6,291,456 bytes = 6 MiB total**, **49,152 bytes = 48 KiB per output tile**.
- `yhat` stays FP32 in memory: **16,384 bytes = 16 KiB per pair row**. Conversion to BF16 for MMA does not by itself halve its memory-load bytes.
- I also take today's materialized `m` to be FP32, consistent with the reference's FP32 combine. If an optimized baseline stores `m` as BF16, halve only the `m` columns below.
- Each CTA scans its required activation rows once. The initial E9 table is favorable to E9: a CTA reuses each loaded U tile across all its pair-row groups. The consequences of ordinary eight-row GEMM tiling are listed separately.

These are **logical CTA load bytes**, not repeated HBM fetches. Cached activation rows can be read by 128 CTAs while being produced or fetched into L2 only once. No effective L2 bandwidth or cache multicast behavior is supplied.

### T = 1: eight pair rows

Each table cell gives **per unpooler CTA / aggregate over those CTAs**.

| Path | U reads | `yhat` reads | `ss` reads | Materialized `m` reads |
|---|---:|---:|---:|---:|
| Today, 128 CTAs | 48 KiB / 6 MiB | 0 / 0 | 0 / 0 | 16 KiB / 2 MiB |
| O7, 128 CTAs | 48 KiB / 6 MiB | 128 KiB / 16 MiB | 32 B / 4 KiB | 0 / 0 |
| E9, 128 CTAs | 48 KiB / 6 MiB | 128 KiB / 16 MiB | 32 B / 4 KiB | 0 / 0 |

Today additionally reads about **128 KiB of `yhat` in S5**, in total, as specified in the prompt, and writes 16 KiB of `m`. Today's S5 derives `ss` from that read rather than needing a separate precomputed-`ss` input. Its exact per-CTA division among the 132 persistent CTAs is not specified.

Consequently, including the supplied S5 read but not writes or route metadata:

- Today: **8.125 MiB** read.
- O7 or the favorable E9 layout: **22 MiB + 4 KiB** read.

### T = 8: sixty-four pair rows

| Path | U reads | `yhat` reads | `ss` reads | Materialized `m` reads |
|---|---:|---:|---:|---:|
| Today, 128 CTAs | 48 KiB / 6 MiB | 0 / 0 | 0 / 0 | 128 KiB / 16 MiB |
| O7, 128 CTAs | 48 KiB / 6 MiB | 1 MiB / 128 MiB | 256 B / 32 KiB | 0 / 0 |
| E9, 128 CTAs with U reuse | 48 KiB / 6 MiB | 1 MiB / 128 MiB | 256 B / 32 KiB | 0 / 0 |

Today's S5 additionally reads about **1 MiB of `yhat`** and writes 128 KiB of `m`.

Total logical reads, with the same exclusions:

- Today: **23 MiB**.
- O7 or E9 with U reuse: **134 MiB + 32 KiB**.

The alternatives therefore add approximately **13.875 MiB** of logical vector reads at T=1, or **111 MiB** at T=8, relative to this FP32-`m` baseline, plus their small `ss` reads.

**Scalar and producer traffic.** The tables count `ss` as requested, not the separate routing weights or pair-to-token metadata. Loading routing weights once per CTA adds another $4P$ bytes per CTA; metadata depends on layout. O7/E9 must also initialize and produce the sums. With $L$ completed output tiles per pair, direct atomic accumulation entails $PL$ atomic updates, not merely one cheap scalar store per pair. Their transaction/coherence costs cannot be inferred from the scalar byte size.

If a separately stored BF16 `yhat` buffer is used, its consumer loads are half as large, but that is a different storage/rounding choice, with conversion/store costs and corresponding numerical consequences. The statement that MMA uses BF16 does not establish that such a buffer exists.

### MMA rows and possible repeated U loads

The given row-padding rule yields:

| T | Path | Logical rows | Padded MMA rows per output tile | Issued projection MACs over all output tiles |
|---:|---|---:|---:|---:|
| 1 | Today / O7 | 1 | 8 | 33,554,432 |
| 1 | E9 | 8 | 8 | 33,554,432 |
| 8 | Today / O7 | 8 | 8 | 33,554,432 |
| 8 | E9 | 64 | 64 | 268,435,456 |

Thus E9 uses otherwise padded rows at T=1, but has **eight times the issued MMA work at T=8**.

U being read once in the T=8 E9 table is a reuse assumption, not a consequence of linearity. If E9 instead uses conventional eight-row M tiles, it has eight CTA groups per output tile:

| T=8 E9, eight-row M tiles | Per CTA | Aggregate, 1,024 CTAs |
|---|---:|---:|
| U | 48 KiB | **48 MiB** |
| `yhat` | 128 KiB | **128 MiB** |
| `ss` | 32 B | **32 KiB** |

That totals **176 MiB + 32 KiB** of logical reads. The unique U is still only 6 MiB; the repeated U loads might hit cache, so multiplying the *HBM* U traffic by eight would need evidence. Avoiding the repeated CTA loads requires retaining/reusing U across row groups and usually more activation/accumulator state, with an occupancy tradeoff.

### Replicated scalar combine is not free

O7 performs $PD$ combine FMAs **in every output CTA**:

| T | O7 combine FMAs per CTA | O7 combine FMAs total | E9 epilogue combine FMAs total |
|---:|---:|---:|---:|
| 1 | 32,768 | **4,194,304** | **8,192** |
| 8 | 262,144 | **33,554,432** | **65,536** |

For E9 the total is $P\cdot1024$, since the combine occurs in the smaller unpooled output space. Today's nonreplicated S5 combine is only $PD$: 32,768 or 262,144 FMAs in total. These counts exclude the norm-energy reductions and pair-coefficient calculations.

### Launches, barriers, and the supposed overlap

| Path | Compute kernels in the described two-stage pipeline | End of MoE | Unpooler requirement |
|---|---:|---|---|
| Today | 2 | S4 grid barrier, then S5 | Wait for materialized `m` |
| O7 | 2 | Produce `yhat` and complete atomic sums; no S4/S5 | Kernel dependency, then replicated combine |
| E9 | 2 | Produce `yhat` and complete sums; no S4/S5 | Kernel dependency, pair-row GEMM, then combine |

Earlier internal MoE synchronization is unchanged. Scratch resets can require graph memset nodes or safe integrated initialization; those are not magically zero-cost. O7/E9 remove an internal barrier and pass, not the existing MoE-to-unpooler kernel dependency or all global completion latency.

**An ordered kernel boundary does not allow the previous kernel's `ss` atomics to finish concurrently with the next GEMM.** They are complete before the consumer starts. E9 postpones its *logical* need for `ss`, but actual overlap needs a different execution schedule: concurrent work with correct readiness signaling, an independent norm-finalization stage, or a suitable fused/cooperative design. Those choices have synchronization, launch, and occupancy costs. I do not count their speculative benefit in the two-kernel tables.

### Which is cheaper?

**At T=1, E9 is the stronger candidate than naive O7:** the padded MMA count and the assumed vector bytes are the same, while E9 avoids almost all the replicated scalar prologue combine. It still is not proven faster than today, because its replicated pair-row loads are much larger than today's loads.

**At T=8, there is no architecture-independent winner between O7 and E9 from the supplied data.** O7 retains the eight-row GEMM and one U scan; E9 has 64 MMA rows and may load U eight times. But declaring O7 faster just from that would ignore O7's 33.55 million scalar combine FMAs.

For example, with ideal U reuse and equal common activation-load cost, E9 trades an extra **234,881,024 tensor-core MACs** for about **33,488,896 fewer scalar combine FMAs** than O7. Its arithmetic can still be cheaper if its effective tensor MAC throughput exceeds the scalar combine throughput by roughly **7 times**, before accounting for conversion, occupancy, and pipeline effects. Those effective rates are not supplied. Thus T=8 loses the compelling "free padded rows" argument; it does not gain a proof that E9 must lose.

The U HBM floor, about 1.31 us, and measured 4.6 us unpooler time are **prompt-provided numbers**. They do not measure the alternatives' L2 service cost. Similarly, the fitted 8.6 us MoE constant does not identify how much S4/S5 actually costs.

For an estimated whole-score opportunity of at most +0.7%, I would prioritize only a small, isolated **T=1 E9 experiment**, not a complicated overlapping-kernel redesign. I would keep the existing T=8 path unless profiling and accuracy evidence justify the extra work. This is a prioritization recommendation, not a claimed speedup.

### Is E9 exact in the BF16 implementation?

It is exact as real linear algebra. It is **not generally the same rounded computation**, even though both algorithms use BF16 MMA inputs and FP32 accumulation.

Let $Q_b$ be BF16 rounding and let $V$ be the same decoded MMA weight matrix in both paths. Ignoring FP32 accumulation errors temporarily:
$$
f_{\rm O7}=VQ_b\!\left(\sum_s c_s\hat y_s\right),\qquad
f_{\rm E9}=V\sum_s c_sQ_b(\hat y_s).
$$
Rounding does not commute with a weighted sum. Even if both paths first round every pair row, O7 generally introduces a further rounding of the combined MMA input that E9 does not reproduce. "Same operand precision" is not an identity between these expressions.

For normal finite values, BF16 round-to-nearest has unit roundoff $u_b=2^{-8}$. With $m=\sum_s c_s\hat y_s$, the above two expressions satisfy the useful absolute bound
$$
\|f_{\rm E9}-f_{\rm O7}\|_2
\le u_b\|V\|_2
\left(\sum_s |c_s|\,\|\hat y_s\|_2+\|m\|_2\right).
$$
FP32 dot and combine errors must be added to this bound. Relative to $\|Vm\|_2$, define
$$
\kappa_{\rm mix}=\frac{\sum_s |c_s|\|\hat y_s\|_2}{\|m\|_2},
\qquad
\kappa_U=\frac{\|V\|_2\|m\|_2}{\|Vm\|_2}.
$$
The BF16 part is bounded by $u_b\kappa_U(1+\kappa_{\rm mix})$ when the denominators are nonzero. Neither conditioning factor is bounded tightly by the prompt. E9 is therefore in the same broad precision family, but its accuracy at the judge's tolerance remains an **unverified approximation**, not an exact/same-rounding guarantee.

Both placements are structurally legal with unchanged weights and BF16 matmuls. Their graph-capture legality depends on the synchronization described above; their numerical acceptance requires evidence that is unavailable in this pen-and-paper round.

## Puzzle 8

Here the channel count is $N=8192$, not 4096. Define
$$
a_c=\alpha_c s_c,\quad b_c=\beta_c n_c,\quad
A=\sum_c a_c^2,\quad B=\sum_c a_cb_c,\quad C=\sum_c b_c^2,\quad
Q=\sum_c(a_c+b_c)^2.
$$

### Exact identity and intended saving

```text
LHS: Q = sum_c (alpha[c]*s[c] + beta[c]*n[c])**2
RHS: Q = sum_c alpha[c]**2*s[c]**2
       + 2*sum_c alpha[c]*beta[c]*s[c]*n[c]
       + sum_c beta[c]**2*n[c]**2
```

This is **exact in real arithmetic**.

The streaming rationale becomes explicit if the normalized branch is not ready yet. Write its raw vector as `a_raw` and its eventual RMS divisor as `rho8`:

```text
LHS: Q = sum_c (alpha[c]*s[c] + beta[c]*a_raw[c]/rho8)**2
RHS: Q = A + 2*B_raw/rho8 + C_raw/(rho8*rho8)
     A     = sum_c alpha[c]**2*s[c]**2
     B_raw = sum_c alpha[c]*beta[c]*s[c]*a_raw[c]
     C_raw = sum_c beta[c]**2*a_raw[c]**2
```

This is also exact over the reals for nonzero `rho8`. The three raw moments can be accumulated before the common normalization scalar is known.

The benefit is potentially avoiding a later **32 KiB FP32 residual-row norm reread per token** and exposing an earlier scalar result for pooler/router scaling. It is not a multiply-saving identity. If $a_c,b_c$ are already available and the residual itself is still required, computing their three quadratic terms instead of the one residual square adds roughly **16,384 products and 16,384 additions per token**, with details depending on FMA/reduction organization. If the direct residual norm could already be fused into the same producer, a separate-pass saving need not exist. Actual latency saved is not provided.

### A rigorous FP32 bound must include absolute cross terms

Use the standard model with no overflow, significant underflow, or nonstandard intermediate precision:
$$
u=2^{-24},\qquad \gamma_k=\frac{ku}{1-ku},\qquad ku<1.
$$

The target here uses the supplied coefficients and vector inputs as exact values. Upstream errors in producing those inputs are separate. For the raw-moment form, errors in `rho8` and its additional scalar operations must also be propagated.

Let
$$
H=\sum_c |a_cb_c|.
$$
A floating-point signed dot product is controlled by $H$, **not** generally by $|B|$. In particular, it is not rigorous to assume
$$
|\widehat B-B|\le\gamma_N|B|
$$
when its terms may have mixed signs.

Suppose $L$ is the maximum addition depth for a term within one of the three channel sums. A conservative implementation model uses at most three product-rounding factors per quadratic term, and two more additions to combine the three sums. Multiplication of $B$ by two is exact when it remains in the normal finite range. Put
$$
\eta=\gamma_{L+5}.
$$
Expanding the floating-point result into its per-term perturbations gives
$$
|\widehat Q-Q|\le \eta(A+2H+C).
$$
This is a standard worst-case forward-error bound for that operation model, not a typical-error estimate.

Now use Cauchy-Schwarz:
$$
H\le\sqrt{AC}\le\frac{A+C}{2}.
$$
For the question's condition number
$$
\kappa=\frac{A+2|B|+C}{Q},\qquad Q>0,
$$
we obtain
$$
\boxed{
\frac{|\widehat Q-Q|}{Q}
\le\eta\,\frac{A+2H+C}{Q}
\le\eta(\kappa+1)
\le2\eta\kappa .
}
$$

To see the sharper middle inequality: if $B<0$, $\kappa+1=2(A+C)/Q$; if $B\ge0$, $\kappa=1$ and $(A+2H+C)/Q\le2$. If all cross products have the same negative sign, $H=|B|$ and the first bound is directly $\eta\kappa$.

**Reduction topology matters:**

| Reduction model | Addition depth $L$ | Conservative $\eta$ |
|---|---:|---:|
| Serial sum of 8,192 terms | 8,191 | $\gamma_{8196}$, about $4.9\times10^{-4}$ |
| Balanced tree over 8,192 terms | 13 | $\gamma_{18}$, about $1.073\times10^{-6}$ |
| J serial partials, each of at most $m=\lceil N/J\rceil$ terms, then serial/atomic merge | At most $(m-1)+(J-1)$ | At most $\gamma_{m+J+3}$ |

A balanced merge of partial sums gives a different, smaller depth than a serial atomic merge. The order of atomics may change the result, but the appropriate maximum-depth bound still applies. "FP32 split-K" alone does not specify a numerical bound. FP32 reductions over inputs produced by lower-precision operations also need those input errors accounted for.

### What do the distribution facts say about kappa?

Set
$$
\chi=\frac{B}{\sqrt{AC}},\qquad
\lambda=\frac{2\sqrt{AC}}{A+C}\le1
$$
when $A,C>0$. Then
$$
\kappa=\frac{1+\lambda|\chi|}{1+\lambda\chi}.
$$

If $B\ge0$, $\kappa=1$. A large $\kappa$ requires a strongly negative weighted correlation and approximately balanced energies. More specifically, $\kappa\ge K>1$ requires
$$
-\lambda\chi\ge\frac{K-1}{K+1}.
$$
For $K$ around 120, the required value is about **0.9835**. This is very strong anticorrelation, not ordinary fluctuation of a high-dimensional dot product.

Energy imbalance alone supplies a useful conditional bound:
$$
\kappa\le
\left(\frac{\sqrt A+\sqrt C}{|\sqrt A-\sqrt C|}\right)^2
\quad\text{if }A\ne C.
$$
But the supplied coefficient ranges and "scale about one" do not prove a sufficient separation of $A$ and $C$.

The coefficient identity $\alpha_c^2+\beta_c^2=1$ is consistent with variance preservation for appropriately uncorrelated inputs; it does **not** prevent deterministic cancellation. Because every supplied $\alpha_c$ is nonzero, choosing
$$
s_c=-\frac{\beta_c}{\alpha_c}n_c
$$
makes $Q=0$, and arbitrarily nearby choices make $\kappa$ arbitrarily large. The reported range of $\alpha/\beta$ permits these ratios; it is not a lower bound on the residual norm.

For independent, reasonably spread, zero-mean branch directions, a weighted correlation has a typical scale of order $1/\sqrt{N_{\rm eff}}$. If $N_{\rm eff}$ is near 8192, that is about 0.011 and $\kappa$ is near one, not 120. The varying gates and unrelated projection directions make this a plausible account of the actual random benchmark. However, the stream's low-rank structure, outliers, and its connection to attention mean that independence must not be asserted as a theorem from the listed facts. Three observed seeds are not a distribution-wide guarantee.

There is a minor exactness distinction in the problem's facts: in real arithmetic the reference's positive-epsilon normalization has
$$
\operatorname{mean}(n^2)=
\frac{\operatorname{mean}(a_{\rm raw}^2)}
{\operatorname{mean}(a_{\rm raw}^2)+10^{-8}},
$$
not exactly one. The bound above uses the actual $n$ and does not need exact unit RMS, nor exact floating-point equality of $\alpha^2+\beta^2$.

### From squared norm error to a 3% RMS-divisor error

Let $\epsilon_5=10^{-5}$, write $\widehat Q=Q(1+\delta)$, and define
$$
\tau=\frac{Q}{Q+N\epsilon_5}.
$$
Ignoring the final few scalar rounding errors for this transfer calculation:

```text
LHS: sqrt(Q*(1+delta)/N + eps5) / sqrt(Q/N + eps5)
RHS: sqrt(1 + tau*delta)
     tau = Q/(Q + N*eps5)
```

This transfer identity is **exact over the reals**. Consequently, when $E=\eta(\kappa+1)$ and $\tau E<1$,
$$
\frac{|\widehat\rho-\rho|}{\rho}
\le 1-\sqrt{1-\tau E}
=\frac{\tau E}{1+\sqrt{1-\tau E}}
\simeq \frac{\tau E}{2}.
$$
The final FP32 addition/square root, and any approximate reciprocal-square-root implementation, need their own small error allowance. An unspecified hardware approximation is not automatically correctly rounded.

The actual signed squared-norm errors required to move $\rho$ by 3% are:
$$
\tau\delta=1.03^2-1=0.0609
\quad\text{or}\quad
\tau\delta=0.97^2-1=-0.0591.
$$

Thus, under the conservative serial-sum model and $\tau\simeq1$, the bound stops excluding a 3% error at **kappa of order 120**. Under the ideal balanced-tree model it takes **kappa of order 55,000** for that same worst-case bound to stop excluding it. These are **safety-bound thresholds**, not predictions that errors attain their bound. They must be increased as appropriate when $\tau<1$; epsilon can matter substantially in the very severe cancellation needed for the tree threshold.

For perspective, when $B<0$:
$$
\frac{Q}{A+C}=\frac{2}{\kappa+1}.
$$
At $\kappa\approx120$, the residual norm is roughly 13% of $\sqrt{A+C}$. A residual that is only 1% of the size of its parts can have a condition number of order $10^4$ or larger, depending on the precise definition of "parts." The serial worst-case bound can then be uninformative even though a real implementation performs much better.

The supplied **0.39% CPU stress result** is compatible with all of this: it is an observed error for one severe-cancellation construction, not a worst-case bound for all accumulation orders or inputs.

**Reachability and legality.** A very large condition number is mathematically reachable despite the gate constraints. The supplied information makes it implausible for ordinary benchmark draws, but does not rigorously exclude a 3% RMS error. Large kappa is not sufficient to force such an error, either: the actual rounding errors may be small or correlated. The decode judge also checks downstream outputs and routing, so a bound on this one divisor is not by itself a full decode-tolerance certificate.

O1's runtime moment calculation is structurally legal and can be graph-captured with valid reduction dependencies. It introduces a cancellation-sensitive evaluation of a nonnegative quantity; the real-arithmetic identity and three CPU seeds do not establish a universal numerical guarantee.

## Claims

Here **exact** means a real identity, an arithmetic count under stated assumptions, or a rigorously qualified statement/bound. **Approx** identifies a finite-precision or epsilon approximation with the limitations given above. **Estimate** identifies performance accounting, typical-case reasoning, or unmeasured thresholds.

## Claims ledger

```text
C1 | Puzzle 1 | Expert-global g and g2 can leave their complete projection sums | exact
C2 | Puzzle 1 | A block scale can leave its 16-term sum, not the outer block sum | exact
C3 | Puzzle 1 | Naive per-pair scale-multiply saving is 50,319,360 global plus 47,185,920 block | estimate
C4 | Puzzle 1 | Hoisting leaves 28,311,552 compressed weight bytes per touched expert unchanged | exact
C5 | Puzzle 2 | silu(g*a0)*(g*v0) = g*(silu(g*a0)*v0) | exact
C6 | Puzzle 2 | silu(g*a0)*(g*v0) = g^2*a0*v0*sigmoid(g*a0) | exact
C7 | Puzzle 2 | The sigmoid argument retains g; SiLU is not generally homogeneous | exact
C8 | Puzzle 2 | Carrying the up factor into the existing output scalar saves about 4,096 vector multiplies | estimate
C9 | Puzzle 3 | R_eps(A*q) = sign(A)*R_(eps/A^2)(q), for nonzero A | exact
C10 | Puzzle 3 | With the full factorization, effective epsilon is eps/(g^4*g2^2), and the retained sign is sign(g2) | exact
C11 | Puzzle 3 | Zero global scale gives a zero expert contribution, not a valid eps/0 calculation | exact
C12 | Puzzle 3 | Dropping epsilon has isolated-vector relative error sqrt(1+eps/(A^2*M))-1 | approx
C13 | Puzzle 3 | Cancelling the remaining output amplitude saves about 4,096 more vector multiplies | estimate
C14 | Puzzle 4 | p*(u*r) = u*(p*r), with one shared pair coefficient | exact
C15 | Puzzle 4 | Merging routing and normalization saves 4,095 multiplies per 4,096-wide pair | estimate
C16 | Puzzle 5 | Full-row energy is the sum of disjoint completed-output-tile energies | exact
C17 | Puzzle 5 | Squared split-K contributions require cross terms unless coordinates are already reduced | exact
C18 | Puzzle 5 | A general final normalized coordinate depends on its pair's complete norm | exact
C19 | Puzzle 5 | Producer reduction can avoid a dedicated 16 KiB norm reread, but not a necessary combine read | estimate
C20 | Puzzle 6 | d_i can factor outside the pair combine while d_j^2 remains inside each pair's norm metric | exact
C21 | Puzzle 6 | The apparent 28,672 numerator-multiply saving at eight routes is not a guaranteed net arithmetic saving | estimate
C22 | Puzzle 7 | O7 reproduces the same combined input for each disjoint unpooler output tile | exact
C23 | Puzzle 7 | U*(sum_s c_s*yhat_s) = sum_s c_s*(U*yhat_s) over the reals | exact
C24 | Puzzle 7 | Under the FP32-buffer/reuse assumptions, alternative CTA yhat reads total 16 MiB at T=1 and 128 MiB at T=8 | estimate
C25 | Puzzle 7 | E9 uses 8 padded MMA rows at T=1 and 64 at T=8, versus 8 for today/O7 | exact
C26 | Puzzle 7 | Conventional T=8 E9 M-tiling can load 48 MiB of U across CTAs despite only 6 MiB of unique U | estimate
C27 | Puzzle 7 | O7 duplicates wide scalar combines; T=8 cost ordering needs effective scalar/tensor/cache rates | estimate
C28 | Puzzle 7 | Ordered two-kernel execution does not overlap unfinished producer ss atomics with the consumer GEMM | exact
C29 | Puzzle 7 | BF16 rounding does not commute with weighted combination; E9 tolerance compliance is unverified | approx
C30 | Puzzle 7 | The BF16-path difference is bounded by ub*norm(V)*(sum_s abs(c_s)*norm(yhat_s)+norm(m)), before FP32 errors | exact
C31 | Puzzle 7 | T=1 E9 merits a small experiment; <=0.7% projected score does not justify an unmeasured complex redesign | estimate
C32 | Puzzle 8 | Q = A + 2*B + C, including the raw-moment version with rho8 factors | exact
C33 | Puzzle 8 | Signed-cross-sum roundoff requires H=sum(abs(a*b)), not merely abs(B) | exact
C34 | Puzzle 8 | Under the stated operation model, abs(Qhat-Q)/Q <= eta*(kappa+1) <= 2*eta*kappa | exact
C35 | Puzzle 8 | Serial, tree, and split-partial reductions have different gamma bounds determined by operation depth | exact
C36 | Puzzle 8 | rhohat/rho = sqrt(1+tau*delta), with tau=Q/(Q+N*eps5) | exact
C37 | Puzzle 8 | A 3% rho change needs tau*delta=+0.0609 or -0.0591 | exact
C38 | Puzzle 8 | Worst-case safety thresholds are about kappa 120 serial or 55,000 balanced-tree when tau is near one | estimate
C39 | Puzzle 8 | Gate ranges and alpha^2+beta^2=1 do not impose a finite uniform upper bound on kappa | exact
C40 | Puzzle 8 | Typical kappa near one is plausible, but independence and three-seed observations do not prove universal safety | estimate
C41 | All | Runtime-only rearrangements can satisfy lossless prepare, no-FP8-matmul, and CUDA-graph rules; numerical acceptance remains separate | exact
```
