# Round 1 - GPT-6.1 Sol

Independent pen-and-paper submission for all eight puzzles. No execution, calculator, symbolic/numerical tool, external research, or other contestant's work was used.

## Conventions

Let $D=4096$, let $d_i=1+w_i$, and let $B_b$ be input block $b$ of length 16. Define the weights without their global scales by

$$
A_{13}[r,k]=c[r,k]s[r,b(k)],\qquad A_2[i,j]=c_2[i,j]s_2[i,b(j)].
$$

"Exact" below means an identity in real arithmetic, with the stated nonzero/finite-value conditions. It does **not** mean bitwise agreement with the reference's floating-point evaluation. Moving a scale across a dot product, changing its reduction tree, or changing the point at which a value becomes BF16 can change rounding.

For roundoff statements, write $\gamma_m=mu/(1-mu)$, with $mu<1$. Standard relative-error models assume no overflow, destructive underflow, or nonfinite inputs. For two FP32 implementations of an exact dot product, a useful absolute bound has the form

$$
|\widehat z_1-\widehat z_2|
\le (\gamma_{m_1}+\gamma_{m_2})\sum_k |x_kW_k|.
$$

A relative bound additionally needs a condition number; it can be arbitrarily bad near cancellation. BF16 operand conversions require their own error terms. I do not claim that every real-arithmetic rewrite is automatically certified against the judge's tolerances.

All implementation suggestions are **runtime** suggestions. `prepare()` remains lossless repacking only: no changed W2, no changed unpooler, and no precomputed rounded products disguised as repacking. FP8-stored block scales can be decoded; none of the suggestions requires FP8 matmuls. Static workspaces, device-side routing/masks, and replay-safe initialization of counters make the described schedules CUDA-graph compatible.

## Puzzle 1

### Global scales leave the complete reduction; block scales leave only their own block

For every W13 output row:

```text
LHS: sum_k x[k] * (c[r,k] * s[r,b(k)] * g)
RHS: g * sum_b (s[r,b] * sum_(k in B[b]) x[k] * c[r,k])
```

For every W2 output row:

```text
LHS: sum_j inter[j] * (c2[i,j] * s2[i,b(j)] * g2)
RHS: g2 * sum_b (s2[i,b] * sum_(j in B[b]) inter[j] * c2[i,j])
```

Both are **exact in real arithmetic**. A block scale cannot leave the sum over blocks, because it changes with the block and the output row. In particular, there is no one scaled input vector that absorbs all the row-dependent block scales. The individual codes also remain inside their corresponding reductions.

Here is the arithmetic accounting against a single-pair baseline that explicitly applies each scale to every weight:

| Projection | Weight entries | Block scales | Output rows | Global-scale multiplies saved | Block-scale multiplies saved |
|---|---:|---:|---:|---:|---:|
| W13 | 33,554,432 | 2,097,152 | 8,192 | 33,546,240 | 31,457,280 |
| W2 | 16,777,216 | 1,048,576 | 4,096 | 16,773,120 | 15,728,640 |
| Total | 50,331,648 | 3,145,728 | 12,288 | 50,319,360 | 47,185,920 |

Thus the two kinds of scale multiplication fall from 100,663,296 to 3,158,016: **97,505,280 fewer scale multiplies per single-pair evaluation** under that baseline. This does not remove the 50,331,648 code/input multiply-adds.

These are algebraic operation counts, not measured instruction savings. In a batched expert GEMM, weight dequantization may already be shared across several routes; in a good packed kernel some scaling may already be amortized or fused. The table must not be charged as a fresh saving against such an implementation. Applying row/block scales to MMA partial results may itself have a scheduling cost.

**Bytes/time:** the expert still contains and needs the same 28,311,552 bytes of codes and block scales. The roughly $28.3\text{ MB}/4.8\text{ TB/s}\simeq5.9\ \mu s$ streaming floor does not shrink. Avoiding a separately materialized dequantized-weight array is a possible implementation benefit, but is not an additional mathematical consequence or a new saving against an already fused dequantization kernel.

**Accuracy and legality:** no real-arithmetic error; FP32 reassociation is not bit-exact. For example, generous FP32-only path bounds for a length-4096 sequential dot and the displayed 16-by-256 grouped reduction are $\gamma_{4100}$ and $\gamma_{280}$, respectively, times the sum of absolute contributions. This is not a bound for an implementation that additionally rounds dequantized operands to BF16. Runtime grouping is legal, graph capturable, and needs no altered stored weights or FP8 MMA.

## Puzzle 2

Let $a_0=A_{\rm gate}x$ and $v_0=A_{\rm up}x$. The actual gate and up values are $ga_0$ and $gv_0$.

### The up-branch copy of g is an ordinary common factor

```text
LHS: silu(g*a0) * (g*v0)
RHS: g * (silu(g*a0) * v0)
```

This is **exact**, including for signed $g$. If $z_1=\operatorname{silu}(ga_0)\odot v_0$, the down projection can therefore be written:

```text
LHS: g2 * A2 @ (silu(g*a0) * (g*v0))
RHS: (g*g2) * (A2 @ z1)
```

Here and below matrix multiplication binds before the displayed outer scalar scaling.

### The gate's numerator scale can also be exposed, but not its sigmoid-argument scale

Using $\operatorname{silu}(z)=z\sigma(z)$:

```text
LHS: silu(g*a0) * (g*v0)
RHS: (g*g) * (a0 * v0 * sigmoid(g*a0))
```

Consequently, for $z=a_0\odot v_0\odot\sigma(ga_0)$:

```text
LHS: g2 * A2 @ (silu(g*a0) * (g*v0))
RHS: (g*g*g2) * (A2 @ z)
```

These are also **exact real identities**. The crucial remaining dependency is $\sigma(ga_0)$, not $\sigma(a_0)$. In general $\operatorname{silu}(ga_0)\ne g\operatorname{silu}(a_0)$; for positive $a_0$ and $g>1$, the two sigmoid arguments already give a counterexample.

Thus two *algebraic* copies of $g$ can sit outside the gated product, but $g$ cannot disappear from the gate computation. The two outside copies do **not** imply two vectors' worth of saved multiplies: computing $ga_0$ for the sigmoid still costs 4096 multiplies.

**Savings:** relative to Puzzle 1's row-scaled W13 result, stop scaling the 4096 up entries. Carry the extracted factor into the down projection's scalar instead. This saves **4096 vector multiplies per pair**, less one or two scalar multiplies to form the combined global factor. The $g^2$ form has no additional full-vector saving over the one-$g$ form. Neither form changes the weight bytes or the required sigmoid evaluations.

**Accuracy and legality:** zero real-arithmetic error; different finite-precision multiplication order and intermediate ranges. Extremely large/small scales require care to avoid introducing overflow/underflow by naively forming $g^2g_2$. Forming the few scalars at runtime is legal; folding them into stored weights during `prepare()` is not. FP32/BF16 runtime execution is graph capturable.

## Puzzle 3

### RMSNorm cancels magnitude only if epsilon is transformed too

Write the pre-normalization vector as $Cq$, where $C$ is constant over its 4096 coordinates. Let $M=\operatorname{mean}(q^2)$. For $C\ne0$:

```text
LHS: rmsnorm(C*q, eps)
RHS: sign(C) * rmsnorm(q, eps/(C*C))
```

Equivalently:

```text
LHS: (C*q) / sqrt(C*C*mean(q*q) + eps)
RHS: sign(C) * q / sqrt(mean(q*q) + eps/(C*C))
```

Both are **exact real identities**. A negative scale leaves a sign; it does not cancel completely.

For just the down-projection global scale, take $C=g_2$ and $q=d\odot(A_2\,\text{inter})$. With Puzzle 2's second form, take

$$
C=g^2g_2,\qquad q=d\odot(A_2z),\qquad
z=a_0\odot v_0\odot\sigma(ga_0).
$$

Then:

```text
LHS: rmsnorm(d * ((g*g*g2) * (A2 @ z)), eps)
RHS: sign(g2) * rmsnorm(d * (A2 @ z), eps/(g**4 * g2**2))
```

This last identity assumes $g\ne0$ and $g_2\ne0$. For usual positive global scales, the sign is $+1$. The gate's dependence on $g$ remains inside $z$.

**What can disappear:** the 4096 output multiplications by $g_2$, or by the combined scalar $C$, can disappear from the vector path. At positive epsilon, the scale still survives in the **one scalar effective epsilon**. It does not disappear from the exact computation altogether. At epsilon zero, positive $C$ cancels completely when $M>0$.

**Degenerate cases:** if $C=0$, the original normalized vector is zero for positive epsilon; do not evaluate `eps/(C*C)`. If $q=0$, the positive-epsilon answer is zero as well. A zero-epsilon approximation must not turn this into `0/0`.

### Dropping epsilon is an approximation, not the same identity

For $M>0$ and $C\ne0$:

```text
LHS: rmsnorm(C*q, eps)
RHS: sign(C) * q / sqrt(mean(q*q))
```

This is **approximate** when $\epsilon>0$. Put $r=\epsilon/(C^2M)$. The RHS is the LHS multiplied by $\sqrt{1+r}$, so its relative L2 error against the LHS is exactly

$$
\sqrt{1+r}-1\le r/2.
$$

For example, a 1.5% *single-pair* error bound follows if $r\le0.030225$. With epsilon $10^{-8}$ this requires $C^2M$ at least about $3.31\times10^{-7}$. No supplied lower bound establishes that for every pair. Also, bounding each pair does not by itself bound their sum's relative error: different expert outputs can cancel.

**Savings:** after Puzzle 2, exact cancellation saves another **4096 vector multiplies per pair**, replaced by a few scalar operations for effective epsilon and sign. Together, Puzzles 2-3 reduce Puzzle 1's 12,288 global-scale vector multiplies to the 4096 needed for the gate argument. They do not remove the RMS reduction, change the expert weight bytes, or guarantee a separate pass saving.

**Legality:** runtime scalar adjustment and epilogue changes are legal and graph capturable. No weight folding or FP8 matmul is needed. Retaining fixed epsilon while removing $C$ is not an exact legal-equivalence claim; it needs the quantified approximation condition above.

## Puzzle 4

Let $r=\operatorname{rsqrt}(\operatorname{mean}(u^2)+\epsilon)$, calculated once per pair.

```text
LHS: p * (u[i] * r)
RHS: u[i] * (p*r)
```

This is **exact in real arithmetic**. Compute one coefficient $c=pr$ and use one multiplication per output element.

**Savings:** two output multiplies per coordinate become one, plus one scalar multiplication: $8192-(4096+1)=\mathbf{4095}$ fewer multiplies per pair. If normalization and routing were separate materialized passes, fusing them can additionally avoid one 16-KiB FP32 temporary write and one 16-KiB read. That pass saving does not apply to a kernel that already has a fused epilogue.

"One multiply per output" is from an already available $u_i=d_iy_i$ to its weighted contribution. It does not also eliminate the multiplication by $d_i$, and it does not include the reduction/addition into the token's output.

For fixed $p,u_i,r$ and ordinary FP32 products, each association differs from the exact product by at most $\gamma_2|pu_ir|$, so their difference is at most $2\gamma_2|pu_ir|$. Accumulation cancellation can amplify the relative difference in the final token output.

**Legality:** entirely runtime, no changed weights, no FP8 MMA, and straightforward CUDA-graph capture. With Puzzle 3, the sign and adjusted-epsilon reciprocal norm belong in the same coefficient.

## Puzzle 5

### Final-output tiles can contribute their squared norms immediately

Let the disjoint output-index sets $I_\ell$ partition the 4096 output coordinates, and let each tile's $y_i$ be fully reduced over the down projection's input dimension.

```text
LHS: sum_(i=0..4095) (d[i]*y[i])**2
RHS: sum_tiles ell (sum_(i in I[ell]) (d[i]*y[i])**2)
```

This is **exact in real arithmetic**. Each tile can form $u_i$, compute its partial $q_\ell$, and publish the result as soon as its final $y_i$ values exist.

There are at least two ordinary implementations:

- Store one FP32 partial per tile and reduce the partials in a fixed order/tree.
- Atomically add each tile's nonnegative partial to a per-pair FP32 accumulator, with a correctly ordered completion protocol.

Atomic order changes rounding; it is not bitwise deterministic. Initialize accumulators/counters on every graph replay. Publishing a completed row needs proper release/acquire ordering or an appropriate device fence, not just a counter whose value happens to look complete.

### Do not square split-K partial outputs independently

If several producers own pieces of the *same* output value, cross terms are required:

```text
LHS: sum_i (d[i] * sum_k y_part[k,i])**2
RHS: sum_k sum_i (d[i]*y_part[k,i])**2
     + 2*sum_(k<l) sum_i d[i]**2*y_part[k,i]*y_part[l,i]
```

This is exact. Keeping only the first term on the RHS is generally wrong. The simple tile accumulation works for disjoint **final output coordinates**, not disjoint K slices before their outputs are combined.

### Earliest possible output

For a nondegenerate pair, no final normalized contribution can be written until:

1. The last of its 4096 output coordinates has contributed to the complete squared norm.
2. The reduction and reciprocal norm coefficient have completed and become visible.
3. The consumer has that coefficient and the particular output coordinate.

Tiles may write unnormalized scratch earlier. A token's output accumulator may receive a completed pair's contribution before other pairs finish, but a **final** token output requires all of that token's local contributions. No normalization dependency requires waiting for unrelated token/pair rows; a whole-grid barrier can be stronger than the actual per-row mathematical dependency.

An online scheme can write provisional values and rescale them later, but those are not final outputs and the rescaling adds work. It does not invalidate the dependency.

**Savings:** square multiplications and the final reduction still exist; most can overlap the output production. If a separate statistics pass otherwise rereads all $u$, fusing statistics into producers can save a **16,384-byte statistics read per pair**. For 16 tiles, storing and rereading their partials costs just $2\times16\times4=128$ logical bytes, plus synchronization. If S5 already reads the row once for both statistics and combination, moving statistics alone does **not** eliminate the combination's row read. There is no justified microsecond claim without the actual tail schedule.

**Legality:** runtime FP32 reductions/atomics and fixed scratch storage are legal and graph capturable. A separate dependent kernel provides a safe global ordering point. An arbitrary oversubscribed grid spin-barrier is not safe; a persistent-grid barrier needs its real residency/progress guarantees.

## Puzzle 6

### Move the shared diagonal to after the expert combine, but keep it in every denominator

For the local pairs of one token:

```text
LHS: sum_e p[e] * (d*y[e]) / sqrt(mean((d*y[e])**2) + eps)
RHS: d * sum_e (
         (p[e] / sqrt(mean(d**2 * y[e]**2) + eps)) * y[e]
       )
```

This is **exact in real arithmetic**, coordinatewise in the outer multiplication by $d$. It does not require $d$ to be positive.

The denominator is a diagonal-weighted quadratic form:

```text
LHS: sum_i (d[i]*y[i])**2
RHS: sum_i d[i]**2 * y[i]**2
```

This is also exact in reals. Therefore raw $y_e$ can be combined with coefficients computed from that weighted norm, and $d$ can be applied once to the combined vector, potentially in the consumer's input-loading path.

The diagonal cannot simply be moved **outside RMSNorm** while the denominator becomes an ordinary unweighted norm. Nor can it become part of the one routing scalar $p_e$: it varies with coordinate.

For completeness, the earlier global-scale cancellation and this placement compose as follows. Define

$$
v_e=A_{2,e}\big(a_{0,e}\odot v_{0,e}\odot\sigma(g_ea_{0,e})\big),
\quad C_e=g_e^2g_{2,e}.
$$

For nonzero $C_e$:

```text
LHS: sum_e p[e] * rmsnorm(d * (C[e]*v[e]), eps)
RHS: d * sum_e (
         p[e]*sign(C[e])*v[e]
         / sqrt(mean(d**2*v[e]**2) + eps/(C[e]*C[e]))
       )
```

This is an exact real identity; zero-$C_e$ pairs contribute zero and need separate handling.

### Important arithmetic-accounting trap

It is tempting to claim $(R-1)D$ saved multiplies for $R$ local pairs by moving $d$ after the sum. That counts only numerator occurrences and can double-count work already needed by the norm.

An efficient original schedule can do, per pair and coordinate:

```text
u = d*y                 # one product
ss += u*u               # one product
m += coefficient*u      # one product
```

It reuses the already weighted $u$. Its product count is $3RD$.

A raw-$y$ schedule that computes `tmp=d*y` only for statistics, combines `coefficient*y`, then applies `d` at the end costs $3RD+D$, not less. Computing statistics as `d_squared*y_squared` still takes two products per pair/coordinate, plus runtime formation of `d_squared` if used. At $R=8$, the first raw-$y$ schedule adds 4096 products to a 98,304-product baseline for these particular elementwise operations.

**Savings:** this is a valid placement/fusion option, but **not a guaranteed net multiply or byte saving** against the efficient reference order. It may be useful when a downstream consumer already wants raw pair rows or when it changes where a shared diagonal is loaded. It leaves all expert-weight bytes and every pair's weighted-norm dependency intact. A separate multiply-only pass can be fused if one exists, but need not exist.

**Accuracy and legality:** exact in reals, but changing from `(d*y)**2` to `d**2*y**2` changes FP32 rounding; reassociating the expert sum also changes rounding. No uniform relative bound follows for a cancelling combine. Runtime calculation of $d$ or $d^2$ is legal; precomputing derived rounded weights during repack-only `prepare()` is not. In particular, folding $d$ into either W2 or unpooler weights is not the proposed solution. Runtime fusion uses no FP8 MMA and is graph capturable.

## Puzzle 7

### Counting model

Use the requested worst case $P=8T$ pair rows and 128 unpooler CTAs, each owning 8 of the 1024 output rows. Each CTA is assumed to consume all relevant token/pair rows and reuse its U slice across them.

The fixed sizes are:

$$
\begin{aligned}
|U| &=1024\cdot4096\cdot1.5=6,291,456\text{ B}=6\text{ MiB},\\
|U_{\rm CTA}|&=49,152\text{ B}=48\text{ KiB},\\
|\hat y_{\rm row}|&=4096\cdot4=16,384\text{ B},\\
|ss_{\rm row}|&=4\text{ B}.
\end{aligned}
$$

I count logical source-array **load bytes**, not measured HBM transactions. The pair rows are given as FP32 scratch. They are cast to BF16 for the MMA where applicable. A BF16 operand's size inside the MMA does not halve the preceding load from an FP32 source.

For today's materialized $m$, the tables assume FP32 storage and a BF16 conversion on load. If it is instead stored as BF16, halve only today's `m` load column; the conclusion about replicated pair-row loads becomes stronger. Weight/routing metadata other than the requested `ss` is excluded. Loading FP32 routing weights would add another $4P$ per consumer CTA; cache-line traffic can exceed these payload counts.

### The two real-arithmetic rewrites

O7 is the same combination reconstructed separately by every unpooler CTA:

```text
LHS: m = sum_(s in token) c[s]*yhat[s]; f = U @ m
RHS: for_each_output_CTA:
       m_local = sum_(s in token) c[s]*yhat[s]
       f[CTA_rows] = U[CTA_rows] @ m_local
```

This is **exact in real arithmetic**. If the statistics and combination orders are identical, replication need not itself change the rounded $m$. Atomic production of `ss`, rather than the old reduction, is a separate potential rounding change.

E9 moves the pair combine through the linear unpooler:

```text
LHS: U @ (sum_(s in token) c[s]*yhat[s])
RHS: sum_(s in token) c[s]*(U @ yhat[s])
```

This is also **exact in real arithmetic**, provided the *same* coefficient $c_s$ is used. It is not a claim that normalization itself commutes with the combine.

### Per-unpooler-CTA reads and padded MMA rows

All byte counts in this table are per CTA.

| T | Variant | U bytes | yhat bytes | Materialized m bytes | ss bytes | Padded MMA rows |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Today | 49,152 | 0 | 16,384 | 0 | 8 |
| 1 | O7 | 49,152 | 131,072 | 0 | 32 | 8 |
| 1 | E9 | 49,152 | 131,072 | 0 | 32 | 8 |
| 8 | Today | 49,152 | 0 | 131,072 | 0 | 8 |
| 8 | O7 | 49,152 | 1,048,576 | 0 | 256 | 8 |
| 8 | E9 | 49,152 | 1,048,576 | 0 | 256 | 64 |

Today S5 computes its squared norms itself, so there is no required global `ss` load by the unpooler. O7/E9 read the producer's per-pair FP32 statistics.

Today's and O7's padded row count is $8\lceil T/8\rceil=8$ in both cases. E9 has $8\lceil P/8\rceil=P$: 8 rows at $T=1$, 64 at $T=8$.

### Aggregate reads across 128 consumer CTAs

The extra S5 column counts today's MoE-side read of every pair row once, separate from the unpooler. It assumes the stated single final pass, not an additional unmentioned norm-only pass.

| T | Variant | U total | Consumer yhat total | Consumer m total | Consumer ss total | Extra MoE S5 yhat read | Sum of shown reads |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Today | 6,291,456 | 0 | 2,097,152 | 0 | 131,072 | 8,519,680 |
| 1 | O7 | 6,291,456 | 16,777,216 | 0 | 4,096 | 0 | 23,072,768 |
| 1 | E9 | 6,291,456 | 16,777,216 | 0 | 4,096 | 0 | 23,072,768 |
| 8 | Today | 6,291,456 | 0 | 16,777,216 | 0 | 1,048,576 | 24,117,248 |
| 8 | O7 | 6,291,456 | 134,217,728 | 0 | 32,768 | 0 | 140,541,952 |
| 8 | E9 | 6,291,456 | 134,217,728 | 0 | 32,768 | 0 | 140,541,952 |

The unique pair-row footprint is only 128 KiB at $T=1$ and 1 MiB at $T=8$; the much larger consumer totals are repeated reads of those rows. The unique `ss` payloads are 32 and 256 bytes. Do **not** divide the replicated L2/SM traffic by HBM bandwidth and call that a measured time.

Both alternatives also remove today's $16,384T$-byte materialized-$m$ write. They still write the pair rows, and they add production/reset costs for atomic/partial `ss` that cannot be fully counted without the producer tiling. Those atomics are not free merely because their final arrays are small.

For example, with $L$ finalized output tiles per pair and one FP32 `ss` atomic add per tile, the producer issues $LP$ read-modify-writes. Their nominal payload includes $4LP$ read bytes and $4LP$ write bytes, in addition to the consumer table: $32L$ read bytes at $T=1$, $256L$ at $T=8$. Actual atomic/cache transactions and any completion-counter traffic are separate. A zeroing stage also has to initialize the accumulators.

If E9 instead gets a producer-written BF16 pair buffer, its pair-source read counts can halve. That is a different storage schedule with different producer stores/rounding; it is not a consequence of merely casting the stated FP32 scratch at the consumer.

**U-reuse qualification:** at $T=8$, an E9 implementation that creates eight separate M-tile CTA groups rather than reusing U across all 64 pair rows can request U eight times: 50,331,648 U bytes instead of 6,291,456. Such loads might hit cache, but are still extra requests. The table gives E9 the more favorable 128-CTA/all-pair-row reuse model requested in the question.

### Arithmetic and scheduling

The padded dense MAC counts across the unpooler are:

| T | Today/O7 MMA MACs | E9 MMA MACs | O7 repeated input-combine MACs | E9 output-combine scale/add pairs |
|---:|---:|---:|---:|---:|
| 1 | 33,554,432 | 33,554,432 | 4,194,304 | 8,192 |
| 8 | 33,554,432 | 268,435,456 | 33,554,432 | 65,536 |

O7's combine count is $128PD$. E9's epilogue combine is $P\cdot1024$, not $128PD$. Today's nonreplicated S5 combine has just $PD$ scale/add pairs. Coefficient formation can also be repeated per consumer CTA unless explicitly shared.

For the affected tail, assuming ordinary dependent kernels:

| Variant | Launches | Relevant internal grid barrier | Ordering before unpooler |
|---|---:|---|---|
| Today | 2 | S4, then S5 inside MoE | MoE kernel completion |
| O7 | 2 | S4/S5 removed | MoE kernel completion |
| E9 | 2 | S4/S5 removed | MoE kernel completion |

Neither proposal automatically removes a launch. Earlier MoE phases/barriers are outside this comparison.

The two-launch table assumes the statistic initialization is fused into an existing initialization stage. A separate reset adds a graph node, and a separate statistics-finalization kernel would add a launch; neither is implicitly free.

There is an important limitation to the proposed overlap: **with a normal same-stream kernel boundary, all producer statistics are complete before the unpooler begins**. E9 delays its *use* of `ss`, but does not thereby overlap it with a producer that has already completed. Actually letting `ss` finish while U is streaming requires a genuinely concurrent/fused producer-consumer schedule, correct publication of `yhat`, and progress-safe synchronization. That is extra design work, not an automatic benefit of the displayed linearity identity. It must not be replaced by an unsafe consumer spin-wait.

### E9 does not preserve the floating-point rounding map

Let $Q$ be conversion to BF16 and let $\widetilde U$ be the same decoded/BF16 U in both implementations. Ignoring FP32 accumulation roundoff just to isolate the issue:

$$
f_{\rm today}\simeq \widetilde U\,Q\!\left(\sum_s c_s\hat y_s\right),
\qquad
f_{\rm E9}\simeq \sum_s c_s\,\widetilde U\,Q(\hat y_s).
$$

BF16 conversion is not linear. For example, with round-to-nearest, $Q(1+2^{-9})=1$ and $Q(-1)=-1$, while $Q((1+2^{-9})-1)=2^{-9}$. Quantize-then-sum can therefore give zero where sum-then-quantize does not.

Even if a variant first stores BF16 pair rows in *both* schedules, today's combined MMA operand still normally needs another BF16 conversion after the weighted sum; reassociation and matrix-accumulation rounding remain different.

For normal finite values, let $u_b=2^{-8}$ be BF16 unit roundoff and $m=\sum_s c_s\hat y_s$. A useful absolute bound for this input-quantization difference is

$$
\|f_{\rm E9}-f_{\rm today}\|_2
\le
u_b\|\widetilde U\|_2
\left(\sum_s |c_s|\|\hat y_s\|_2+\|m\|_2\right),
$$

plus the FP32 MMA/coefficient/combine roundoff terms. A standard FP32 dot-product term is bounded using $\gamma_{4096}$ times its absolute product sum. Neither bound provides a uniform relative error when $m$ or $\widetilde U m$ cancels.

Thus both may use the BF16-operand/FP32-accumulator hardware **class**, but E9 is not bit-exact, does not have the same rounding map, and is not certified within 3% merely because both use BF16 MMA.

### Which is cheaper, and is it worth it?

- **At T=1:** E9 is the stronger of the two relocation candidates on paper. It has the same padded MMA row count and modeled source traffic as O7, without O7's roughly 4.2 million replicated input-combine MACs. It still has much more consumer activation traffic than today. Whether removing S4/S5 pays for that traffic and the producer-statistic changes is not established by the supplied timings.
- **At T=8, worst-case P=64:** today has by far the lowest shown read traffic. O7 retains eight MMA rows but duplicates about 33.6 million scalar combine MACs. E9 removes those combines but adds 234,881,024 dense MMA MACs, with possible U-reuse/resource costs. Consequently O7 wins the MMA-row count, E9 wins the non-TC combine count, and a categorical wall-clock O7-versus-E9 winner cannot be deduced without effective L2, scalar, tensor-core, and occupancy costs. In a simplified arithmetic-only comparison, E9's extra dense MACs are about seven times O7's repeated-combine MACs; a sufficiently higher effective TC rate can still favor E9. Counting MACs of those two types as equally expensive would be wrong.

My conservative choice is **keep today**, particularly for the $T=8$ worst case. If spending a small experimental budget, E9 at $T=1$ is the first candidate, not an assumed production win. On actual ep8 inputs, replace $P=8T$ by the actual local pair count: for $P\le8$, E9 has only eight MMA rows even when $T=8$, which can materially change the comparison.

The supplied 8.6-us fixed intercept is not the measured cost of S4/S5; even the suggested 2-us removable portion is a guess. The 6-MiB U bandwidth floor is still about 1.31 us, versus the supplied 4.6-us measurement for the current unpooler. Neither supplies the missing incremental L2/compute costs. At an estimated **at most +0.7% total score**, I would not take synchronization and accuracy risk without isolated evidence. No new measurement is asserted here.

**Legality:** both real-arithmetic relocations are runtime transformations compatible with lossless-only preparation, BF16 MMA, and CUDA-graph capture. E9's changed rounding remains a correctness/tolerance obligation, not a legality waiver.

## Puzzle 8

### A rigorous bound must account for cancellation inside the cross sum too

Use $N=8192$ and FP32 unit roundoff $u=2^{-24}$ here, and set

$$
a_c=\alpha_cs_c,\quad b_c=\beta_cn_c,\quad
A=\sum_c a_c^2,\quad B=\sum_c a_cb_c,\quad C=\sum_c b_c^2,\quad
Q=\|a+b\|_2^2.
$$

The O1 rewrite is:

```text
LHS: sum_c (alpha[c]*s[c] + beta[c]*n[c])**2
RHS: sum_c alpha[c]**2*s[c]**2
     + 2*sum_c alpha[c]*beta[c]*s[c]*n[c]
     + sum_c beta[c]**2*n[c]**2
```

This is **exact in real arithmetic**. The floating-point algorithm is not equivalent to directly squaring the already rounded residual stream.

Let

$$
J=\sum_c |a_cb_c|,\qquad
V=A+2J+C,\qquad
\kappa=\frac{A+2|B|+C}{Q},\quad Q>0.
$$

In general, the cross-sum error is bounded by an absolute-product sum:

$$
|\widehat B-B|\le\gamma_m J,
$$

not by $\gamma_m|B|$. The latter would assume away cancellation *inside* $B$.

### Reduction-depth model, including split-K

Treat the supplied FP32 $\alpha,s,\beta,n$ as fixed inputs to this norm calculation. Suppose a product term has at most three rounding-error factors before accumulation, and each term passes through at most $L$ rounded additions in its own reduction. Three is a conservative count for forming $\alpha^2s^2$, $\alpha\beta sn$, or $\beta^2n^2$ with ordinary FP32 products.

The final combination of the three sums adds at most two rounded additions; multiplication by 2 is exact in binary arithmetic when range is safe. With

$$
M=3+L+2,\qquad \Gamma=\gamma_M,
$$

the standard absolute forward-error bound is

$$
|\widehat Q-Q|\le \Gamma V.
$$

For a flat sequential reduction of 8192 terms, $L\le8191$, so $M\le8196$ and

$$
\Gamma\lesssim 4.89\times10^{-4}.
$$

For split-K with $K$ partial sums, a conservative serial-local/serial-merge path is

$$
L\le(\lceil N/K\rceil-1)+(K-1).
$$

Use that actual path bound, not a presumed 8192-term sequential depth. If the entire 8192-term sum is a balanced binary tree, $L=13$, $M=18$, and $\Gamma$ is about $1.07\times10^{-6}$. FMA or compensated accumulation may improve these bounds. Atomic arrival order is nondeterministic, but a bound using the worst allowed path still applies.

If an implementation instead accumulates terms in unnormalized attention output $a_{\rm raw}$ and rescales the last two sums afterward, include those scalar roundings and the error of the attention reciprocal norm. Likewise this analysis does not silently cover earlier matmul/BF16 errors in $s$ or $n$, or approximate-rsqrt error. Those are additional inputs to an end-to-end error budget.

### Relating the rigorous numerator to the requested kappa

Cauchy-Schwarz gives

$$
J\le\sqrt{AC}\le(A+C)/2,
\qquad V\le2(A+C).
$$

If $B<0$, then $(\kappa+1)Q=2(A+C)$. If $B\ge0$, then $\kappa=1$ and $Q\ge A+C$. Therefore in both cases:

$$
\boxed{\frac{|\widehat Q-Q|}{Q}
\le \Gamma(\kappa+1)
\le 2\Gamma\kappa.}
$$

The $\kappa+1$ version is the tighter useful statement. The coarser $2\Gamma\kappa$ form is also rigorous; writing $\Gamma\kappa$ without an additional condition on the cross sum is not generally justified.

This is a worst-case forward-error bound, not a prediction that all errors align to attain it.

### From squared norm error to rho error

Let $\epsilon_5=10^{-5}$ and

$$
\rho=\sqrt{Q/N+\epsilon_5},\qquad
h=\frac{Q}{Q+N\epsilon_5},\qquad
\delta=\frac{\widehat Q-Q}{Q}.
$$

Ignoring only the final scalar rounding for the moment:

```text
LHS: sqrt((Q*(1+delta))/N + eps5) / sqrt(Q/N + eps5)
RHS: sqrt(1 + h*delta)
```

This is an **exact real identity**. Epsilon attenuates the sensitivity by $h\le1$.

For $b=\Gamma(\kappa+1)$ and $hb<1$,

$$
\frac{|\widehat\rho-\rho|}{\rho}
\le 1-\sqrt{1-hb}
=\frac{hb}{1+\sqrt{1-hb}}.
$$

Here $\widehat\rho$ in the bound is the exact scalar square root of the perturbed squared norm. For actual correctly rounded FP32 addition and square root, with the stored epsilon fixed and division by $N=8192$ an exact in-range power-of-two scaling, an additional bound is $\gamma_2\sqrt{1+hb}$. An approximate reciprocal-square-root instruction needs its own specified error bound instead.

At small errors the sensitivity is approximately $h\delta/2$, but the square-root expression above is the rigorous bound. If $Q=0$, relative error in $Q$ and $\kappa$ are undefined; use the absolute $\Gamma V$ bound against $N\epsilon_5$ instead.

### What kappa would allow a 3% rho error?

A $+3\%$ change requires $h\delta=1.03^2-1=0.0609$; a $-3\%$ change requires $h\delta=0.97^2-1=-0.0591$.

Thus, disregarding the tiny final scalar-rounding term, an actual 3% error cannot occur under the bound unless

$$
\Gamma(\kappa+1)\ge 0.0591/h.
$$

With the conservative sequential $\Gamma\simeq4.89\times10^{-4}$ and $h\simeq1$, this means **kappa roughly 120 or larger** for the negative-error side, roughly 124 for the positive-error side. These are thresholds where the bound stops excluding 3%, not assertions that error reaches 3% at that kappa.

Using only the looser $2\Gamma\kappa$ bound would give a weaker threshold around 60; it should not be confused with the sharper result. With the balanced-tree $\Gamma\simeq1.07\times10^{-6}$, the sharper threshold is instead roughly **55,000**. The actual reduction schedule therefore matters greatly.

### What do the supplied facts say about kappa?

If $B\ge0$, $\kappa=1$ exactly. If $B<0$, put

$$
z=\frac{2|B|}{A+C}.
$$

Then

$$
\kappa=\frac{1+z}{1-z},\qquad 0\le z<1.
$$

At $\kappa\simeq120$, $z\simeq119/121\simeq0.9835$. Reaching this requires both:

- A very strong negative correlation: $B/\sqrt{AC}\le-0.9835$.
- Closely matched weighted norms: $\sqrt A/\sqrt C$ must lie approximately between 0.83 and 1.20, even allowing perfect antiparallel alignment.

More generally, when $A\ne C$:

$$
\kappa\le
\left(\frac{\sqrt A+\sqrt C}{|\sqrt A-\sqrt C|}\right)^2.
$$

That bound is useful if the actual weighted energies are known. The qualitative statement "per-channel scale about 1" does not provide the needed numerical separation.

The identity $\alpha_c^2+\beta_c^2=1$ when the clamp is inactive is **not** a deterministic norm-preservation theorem for arbitrary correlated $s,n$. It places no lower bound on $Q$: with nonzero $\alpha_c$, choosing $s_c=-(\beta_c/\alpha_c)n_c$ gives cancellation, and a small perturbation gives arbitrarily large finite kappa. The stated positive ranges of $\alpha,\beta$ do not forbid this. Their wide varying ratio makes such alignment less plausible for unrelated vectors, but does not make it impossible.

The fixed mean direction, rank-4 structure, outliers, and unit-RMS fact do not specify the joint directional law of $s,n$ and the gates. They therefore do not yield a rigorous probabilistic tail bound or a deterministic exclusion of $\kappa\ge120$. In particular, channelwise Gaussian noise has no hard exclusion of rare adverse alignments. The bound also does not depend on treating the finite-epsilon normalized $n$ as exactly unit RMS.

**Typical-size argument, explicitly conditional:** if the weighted branch and weighted stream have no coherent negative alignment, $|B|\ll A+C$ and kappa is near 1; under an independent high-effective-dimensional model, the cross term concentrates around zero. But a rank-4 shared structure and outliers can reduce effective dimension, and independence was not supplied. I would expect order-one kappa on ordinary samples, not certify it from the stated facts.

At kappa near 1, even the pessimistic sequential bound gives squared-norm error below about $9.8\times10^{-4}$ and rho error about **0.049%**, far below 3%. Severe 1%-amplitude cancellation can correspond to kappa of order $10^4$ to $4\times10^4$, depending on which norm of "the parts" is used; the sequential bound is then uninformative. The reported E19b value of 0.39% is compatible with a much smaller actual error than a worst-case bound. It is not a universal proof of safety.

**Reachability conclusion:** bad conditioning is mathematically reachable and not rigorously ruled out by the supplied distribution facts. It appears atypical for the described data, and the reported stress result is reassuring evidence, but declaring 3% rho error impossible would overstate that evidence. Also, a 3% rho error is not itself the decode judge's end-to-end guarantee: router decisions and the residual-update error check have additional sensitivities.

**Savings and legality:** this analysis changes no kernel. The existing O1 identity can avoid a separate norm-read pass over an FP32 8192-wide `stream1`, potentially saving **32,768 bytes per token** and a dependency/pass. It is not intrinsically fewer multiplies: if $\alpha s$ and $\beta n$ are already available, the expanded form uses three products per coordinate for the three statistics versus one square per coordinate for the direct norm, about 16,384 extra products, plus extra reductions. Its benefit is streaming/fusion and critical-path placement. The exact pass count depends on the existing schedule; no microsecond saving is invented. FP32 sums, a fixed reduction tree or replay-safe split-K workspace, and runtime coefficients are legal under the preparation/FP8/graph constraints.

## Claims ledger

```text
C1 | 1 | Global g and g2 leave their complete dot products; row/block scales leave only their 16-element block sums | exact
C2 | 1 | Single-pair per-weight-scaling baseline saves 50,319,360 global-scale and 47,185,920 block-scale multiplies | estimate
C3 | 1 | Packed expert weight bytes remain 28,311,552; the approximately 5.9-us nominal stream floor is unchanged | estimate
C4 | 1 | FP32 scale/reduction reassociation is not a bitwise-reference guarantee | approx
C5 | 2 | silu(g*a0)*(g*v0) = g*(silu(g*a0)*v0) | exact
C6 | 2 | silu(g*a0)*(g*v0) = g**2*(a0*v0*sigmoid(g*a0)); g stays in the sigmoid argument | exact
C7 | 2 | Extracting the up scale removes 4096 vector multiplies per pair, minus O(1) scalar work; the g**2 form saves no second gate vector | estimate
C8 | 3 | rmsnorm(C*q,eps) = sign(C)*rmsnorm(q,eps/C**2) for nonzero C | exact
C9 | 3 | C can be g2, g*g2, or g**2*g2 according to the chosen gate form; finite epsilon retains scalar scale dependence | exact
C10 | 3 | Zero C contributes zero at positive epsilon and must not enter eps/C**2 | exact
C11 | 3 | Omitting epsilon gives relative pair error sqrt(1+eps/(C**2*M))-1; no unconditional combined-output tolerance follows | approx
C12 | 3 | Exact RMS scale cancellation removes another 4096 output vector multiplies per pair, not the norm reduction or weight bytes | estimate
C13 | 4 | p*(u[i]*r) = u[i]*(p*r) | exact
C14 | 4 | Scalar norm/routing fusion saves 4095 multiplies per pair; a 32-KiB temporary round trip is only a conditional pass saving | estimate
C15 | 5 | The squared norm is the sum of squared-norm partials over disjoint final-output tiles | exact
C16 | 5 | Squared split-K partial outputs need cross terms; summing their squares alone is wrong | exact
C17 | 5 | A final normalized pair contribution waits for that pair's complete norm; final token output waits for all its local pair contributions | exact
C18 | 5 | Streaming tile statistics can remove a separate 16-KiB statistics read per pair, but does not remove a still-needed combine read | estimate
C19 | 6 | d can leave the expert numerator sum only while remaining as d**2 in every pair's quadratic-form denominator | exact
C20 | 6 | Moving d after the combine has no guaranteed net multiply saving when the original d*y is reused by both norm and numerator | estimate
C21 | 6 | The combined global-cancellation/diagonal-placement identity requires nonzero C per pair or an explicit zero-pair case | exact
C22 | 7 | Rebuilding the same m in each output CTA is real-arithmetic equivalent to materializing it once | exact
C23 | 7 | U@sum(c_s*yhat_s) = sum(c_s*(U@yhat_s)) before floating-point quantization | exact
C24 | 7 | Under the 128-CTA FP32-source model, relocated consumer yhat reads total 16,777,216 B at T=1 and 134,217,728 B at T=8 | estimate
C25 | 7 | U is 6,291,456 B total with all-row reuse; splitting E9 into eight M-CTA groups can multiply U requests by eight at T=8 | estimate
C26 | 7 | Today/O7 use eight padded MMA rows at both T values; E9 uses eight and 64 respectively in the worst case | estimate
C27 | 7 | Ordinary two-kernel O7/E9 remove S4/S5, not a launch, and do not overlap producer ss with the dependent consumer | exact
C28 | 7 | E9 changes the BF16 rounding map; an absolute quantization bound includes u_b*norm(U)*(sum(abs(c_s)*norm(yhat_s))+norm(m)) | approx
C29 | 7 | E9 is the stronger T=1 relocation candidate; neither a T=8 wall-clock winner nor the projected <=0.7% total gain is measured here | estimate
C30 | 8 | norm(alpha*s+beta*n)**2 = Sss+2*Ssn+Snn in real arithmetic | exact
C31 | 8 | Cross-sum roundoff requires J=sum(abs(alpha*beta*s*n)), not only abs(Ssn) | approx
C32 | 8 | Under the stated FP32 model, abs(Qhat-Q)/Q <= gamma_M*(kappa+1) <= 2*gamma_M*kappa | approx
C33 | 8 | Sequential 8192-term paths permit M<=8196; a balanced binary reduction with the assumed products permits M=18 | estimate
C34 | 8 | rho(Q*(1+delta))/rho(Q) = sqrt(1+h*delta), h=Q/(Q+8192*eps5) | exact
C35 | 8 | With the sequential bound and h near one, a 3% rho error requires kappa roughly 120 or more before the bound allows it | estimate
C36 | 8 | alpha**2+beta**2=1 does not exclude arbitrary residual cancellation; the supplied facts do not furnish a rigorous upper bound on kappa | exact
C37 | 8 | Order-one typical kappa needs a no-coherent-negative-alignment assumption; the E19b observation is not a universal safety theorem | estimate
C38 | 8 | O1 can save a 32-KiB stream1 norm-read pass per token but can use more arithmetic than directly squaring the residual | estimate
C39 | all | Proposed transformations are runtime-only; no lossy preparation, FP8 matmul, or unsafe/uninitialized graph synchronization is required | exact
```
