## Puzzle 1

**Final answer:** `g` comes out of the whole sum, and `s` comes out of each 16-wide block. Both are exact in real arithmetic. Per pair this saves about 97 M multiplies out of about 151 M (65%).

```
LHS: h[r] == sum_k x[k] * (c[r,k] * s[r,k//16] * g1)
RHS: h[r] == g1 * sum_b s[r,b] * ( sum_{k in block b} x[k] * c[r,k] )
LHS: y[i] == sum_j inter[j] * (c2[i,j] * s2[i,j//16] * g2)
RHS: y[i] == g2 * sum_b s2[i,b] * ( sum_{j in block b} inter[j] * c2[i,j] )
```

Exact in real arithmetic. Only the order of summation changes.

**Multiply count per pair**
- Naive dequantize-then-matmul does 3 multiplies per weight: `c*s`, `*g`, `*x`. That is 3 × 50.33 M = 151 M.
- The rewrite does 1 multiply per weight, plus 1 per block (50.33 M/16 = 3.15 M), plus 1 per row for `g` (12,288). That is about 53.5 M.
- Saved: about 97.5 M multiplies per pair. This is an ALU saving, not a byte saving, and the bytes are unchanged.

**Why it matters on H200**
- H200 has no FP4 tensor cores, so codes are expanded to bf16 and fed to a bf16 MMA.
- `c*s` is exact in bf16. `c` has at most 2 significand bits and e4m3 `s` has 4, so the product has at most 6 bits, and bf16 holds 8.
- `c*s*g` is not exact in bf16, because `g` is an arbitrary fp32. Keeping `g` outside therefore also avoids a rounding of the weight. This is my derivation, not something I measured.
- Estimate, not measured: if the dequant ALU work is about 0.5–0.75 instructions per weight, it costs roughly 1–2 µs per SM-share. That is not negligible next to the roughly 6 µs bandwidth floor, so every per-weight multiply removed matters.

**Legality:** Nothing is folded into stored weights. `g` and `s` stay in `prepare()` as they are. It is CUDA-graph safe.

## Puzzle 2

**Final answer:** The up-half copy of `g1` can move past silu and the product. The gate-half copy of `g1` cannot move past silu, so it must be applied to the gate pre-activation before silu. Both are exact in real arithmetic.

```
Let a' = x @ C13[:4096].T (with block scales only), v' = x @ C13[4096:].T, h = g1*h'.
LHS: inter[j] == silu(g1*a'[j]) * (g1*v'[j])
RHS: inter[j] == g1 * ( silu(g1*a'[j]) * v'[j] )
```

Exact in real arithmetic.

- Why not the gate copy: `silu(g1*a') != g1*silu(a')`. Silu is not homogeneous.
- Option B: scale `x` by `g1` once, which gives the exact reference `h` for both halves:
  ```
  LHS: h == x @ W13.T
  RHS: h == (g1*x) @ W13p.T      # W13p = codes*block-scales only
  ```
  This costs 4096 multiplies per pair. Option A (scale only the gate pre-activation, absorb the up copy into the norm) costs the same 4096. I prefer A, because `x` stays unscaled and its bf16 conversion is shared across all experts of the token.
- The leftover `g1` on the up path and `g2` combine into `G = g1*g2`. Puzzle 3 shows `G` is absorbed by the RMSNorm.
- Saving: the 4096 multiplies for the `g1` up copy per pair. That is negligible (under 0.01% of 50 M).

## Puzzle 3

**Final answer:** `rmsnorm(a*y, eps) == rmsnorm(y, eps/a**2)` for a scalar `a`. So `g2`, and the up copy of `g1`, vanish from the per-element path, and only a per-pair scalar `eps' = eps/G**2` remains. This is exact if you keep `eps'`. If you drop it, the output has a small relative error (see below).

```
Let G = g1*g2 and y'' = sum_j silu(g1*a'[j]) * v'[j] * C2s[i,j] (block scales only), so y = G*y''.
LHS: rmsnorm(y*(1+w), 1e-8)
RHS: rmsnorm(y''*(1+w), 1e-8/G**2)
```

Exact in real arithmetic. It follows from `u/sqrt(mean(u²)+eps)` with `u = G*u''`, which gives `u''/sqrt(mean(u''²)+eps/G²)`.

**What can and cannot disappear**
- `g2` and the up copy of `g1` disappear completely. `(1+w)` is per element, so it stays inside the norm.
- The gate copy of `g1` stays, because it sits inside silu.
- `p` cannot disappear, because it multiplies after the norm.
- Only a constant factor on all of `y` cancels.

**About `eps`**
- With `eps' = eps/G²`, it is exact, and costs one scalar divide per pair.
- Dropping it (using plain `1e-8`) gives relative error about `eps'/(2*mean(u''²))`. If `|G|` is small, `eps'` can be large, for example 1e-8/1e-8 = 1 at `G = 1e-4`. Then dropping it is not safe, and I did not confirm the actual `g` magnitudes. So keep `eps'`.
- Free extra: the `1/4096` can also fold in. `rsqrt(ss/4096+eps') == 64*rsqrt(ss+4096*eps')`.
- A second free freedom: `inter` may be scaled by any positive `λ` (a power of two keeps it exact in bf16) if you also use `eps/λ²`. This could help range, but bf16 has fp32 range, so it is probably not needed.

**Saving:** about 8192 multiplies per pair (`g1` up copy plus `g2`), well under 0.02% of 50 M. The benefit is mostly simpler epilogues and registers. It is legal and capturable.

## Puzzle 4

**Final answer:** Fold `p` into the scalar. `c = p*rsqrt(ss/4096+eps')`, then each output element is one fma, `out[t,i] = fma(c, u[i], out[t,i])`. Exact up to reassociation of scalars (1 ulp).

```
LHS: out[t,i] += p * ( u[i] * rsqrt(mean(u*u) + eps) )
RHS: c = p * rsqrt(mean(u*u) + eps);  out[t,i] = fma(c, u[i], out[t,i])
```

- Exact in real arithmetic. Floating-point differs by reassociation (about 1 ulp).
- Saving: 4096 multiplies per pair, because the second per-element multiply disappears.
- Ops per element per pair: 1 multiply to form `u = y*(1+w)`, 1 fma for `ss`, and 1 fma for the final accumulate. That is 3 operations, down from 4.
- `p` is positive (normalized scores). `p*rsqrt(z) == rsqrt(z/p²)` gives no further saving.
- The saving is below noise. The structural benefit is that `c_s` is a per-pair scalar, which is what E9 in Puzzle 7 needs.

## Puzzle 5

**Final answer:** Yes. `ss = sum over tiles of ss_tile` exactly, and tile partials can be combined as tiles finish. The earliest any `out[t,i]` can be written is when the last tile of that pair has contributed to `ss_s`. It is a per-pair dependency, not a grid-wide one.

```
LHS: ss_s == sum_i u_s[i]**2
RHS: ss_s == sum_tile ( sum_{i in tile} u_s[i]**2 )
```

Exact in real arithmetic. In fp32, the order of accumulation changes the result by about 1e-7 relative.

**How to combine**
- (a) `atomicAdd` fp32 into a per-pair accumulator. It is non-deterministic in order.
- (b) A deterministic version: write tile partials to an array and let the last arriving CTA sum them.
- Use a per-pair ticket counter (`threadfence` plus atomic count). The CTA that finishes the last tile of pair `s` does that pair's final pass: read `u_s` (16 KB from L2), scale by `c_s`, and accumulate into `out`. No grid barrier is needed. Early pairs finish early, so only the last pair's final pass is a tail.
- Estimate, not measured: one CTA reading 16 KB from L2 costs a few hundred ns plus latency.
- Accumulating `out` in fp32 across pairs of the same token needs an atomic or a final pass for the bf16 cast.

**What cannot be done**
- `out[i]` needs all 4096 `y` values of that pair. `ss` is nonlinear, so the norm cannot be done on partial `y`.
- Computing `ss = inter^T (W2^T diag((1+w)²) W2) inter` via a Gram matrix is not cheaper (4096² per pair) and needs a precomputed non-lossless matrix, so it is illegal.

## Puzzle 6

**Final answer:** `(1+w[i])` can be factored out of the combine sum. `m[t,i] = (1+w[i]) * sum_s c_s*y_s[i]`, where `c_s = p_s*rsqrt(sum_i (1+w[i])²*y_s[i]² / 4096 + eps')`. This is exact in real arithmetic. It cannot go into the MMA operand of E9, because there the contraction index is `i`.

```
LHS: m[t,i] == sum_s c_s * (y_s[i]*(1+w[i]))
RHS: m[t,i] == (1+w[i]) * sum_s c_s * y_s[i]
and ss_s == sum_i omega[i]*y_s[i]**2   with omega = (1+w)**2
```

- Exact in real arithmetic. It is distributivity.
- The `(1+w)` multiply happens once per token (4096·T) instead of once per pair (4096·P). `omega` and `(1+w)` are 4096-element vectors computed once per call. That is not folding into `W2`.
- Honest assessment: the op-count saving is tiny, because the `omega*y` multiply moves into the `ss` accumulation (2 ops). There is no net gain unless `u` is never materialized. It does not help E9, where `ŷ` includes `(1+w)` before the GEMM.
- Folding `(1+w)` into rows of `W2` stays illegal (it changes the stored scales or codes lossily).

## Puzzle 7

**Final answer:** E9 is cheaper than O7 at both T=1 and T=8 (about half the bytes, equal MMA tiles while there are at most 8 pair rows). Neither is good in the worst case at T=8. The most either can save is roughly the cost of S4+S5 (guessed at 2 µs or less). That is at best about the 0.7% ceiling, so it is low priority. Measure first (see end).

**Assumptions**
- 128 CTAs each own 8 of the 1024 `U` rows.
- `ŷ` is fp32, 16,384 B per pair row, or bf16, 8,192 B.
- `m` is bf16 for the MMA, 8,192 B per token.
- `P = 8T` is the worst-case pair-row count. The expected number of local pairs on ep8 is about `T`.
- Today's S5 is spread over CTAs, and `ss` is already atomically accumulated.

**U bytes (same everywhere):** 8 × 4096 × 1.5 B = 49,152 B per CTA, 6,291,456 B total. Read once from HBM.

| | variant | extra bytes read per CTA (L2) | total extra L2 reads | MMA n8-tiles | launches / grid barriers |
|---|---|---|---|---|---|
| T=1 (P≤8) | today | `m` 8 KB (S5 itself reads P×16 KB = 128 KB total) | 1.05 MB (+128 KB in S5) | 1 | 2 / 1 (S4) |
| | O7 | all `ŷ` rows 8×16 KB = 128 KB | 16.8 MB | 1 | 2 / 0 |
| | E9 | `ŷ` bf16 8×8 KB = 64 KB | 8.4 MB | 1 (8 pair rows) | 2 / 0 |
| T=8 (P≤64) | today | `m` 8 tokens × 8 KB = 64 KB (S5 reads 1 MB total) | 8.4 MB (+1 MB in S5) | 1 | 2 / 1 |
| | O7 | all `ŷ` rows 64×16 KB = 1 MB | 134 MB | 1 | 2 / 0 |
| | E9 | `ŷ` bf16 64×8 KB = 512 KB | 67 MB | 8 (64 pair rows) | 2 / 0 |

`ss` is `P` floats in all variants. It needs zeroing, via a graph memset or by the previous kernel.

**At the expected load (about `T` local pairs)**
- T=1 with about 1 local pair: O7 reads 16 KB per CTA, E9 reads 8 KB. Both are negligible, and the gain is just S4+S5.
- T=8 with about 8 local pairs: E9 is one tile and 64 KB per CTA, the same as today's `m`. O7 reads 128 KB.
- At T=8, today's unpooler is already L2-read-heavy: 64 KB of `m` against 48 KB of `U` per CTA.

**Estimates, not measured**
- Per-SM L2 bandwidth is probably 40–110 GB/s. So 128 KB per CTA costs 1.2–3 µs and 512 KB costs about 5–12 µs. That is more than the whole S4+S5 budget.
- O7 also rebuilds the full `m` redundantly in all 128 CTAs.
- At worst-case T=8, E9's 8× MMAs are about 2048 MMAs per CTA, roughly 2 µs if the issue rate is as I estimated. That exceeds the 1.31 µs `U` stream floor.

**E9 correctness**
- `U(sum_s c_s ŷ_s) == sum_s c_s (U ŷ_s)` is exact in real arithmetic.
- It is not bitwise the same. Today rounds `m` to bf16 once. E9 rounds each `ŷ_s` to bf16 before the GEMM.
- The error ratio is about `sqrt(sum c_s²‖ŷ_s‖²)/‖m‖`. It is about 1 for roughly orthogonal expert outputs, so it is the same rounding class (about 2^-9 relative per element). It is worse only if the pair outputs cancel strongly.
- That error is about 0.2%, far below the decode tolerance of 3%. O7 builds `m` in fp32 and rounds once, so it matches today.

**Dependency caveat**
- The claim that `ss` "can still be finishing while the GEMM streams `U`" holds only for the `U` stream.
- The GEMM also needs all `ŷ_s` rows complete, and `ss_s` completes with the last tile of `ŷ_s`. So the kernel boundary is still required.
- What can overlap with the MoE tail is `U` prefetch via programmatic dependent launch (PDL), `griddepcontrol`. This needs co-residency (spare smem and registers), which I have not checked. It works for today's pipeline too.

**Recommendation**
- Do a knock-out experiment: time the MoE kernel with S4+S5 removed (wrong output, timing only). That measures the real fixed cost.
- If it is at most 1 µs, skip both.
- If it is larger, try E9 with a device-side guard: use E9 only when local pair rows ≤ 8, otherwise today's path.

## Puzzle 8

**Final answer:** Define `M = Σ_c (|α_c s_c| + |β_c n_c|)²` and `κ_abs = M/Q`, where `Q = ‖s1‖²`. Then the relative error satisfies `|Q̂−Q|/Q ≤ (d+5)·u·κ_abs` to first order, where `d` is the summation depth. For 3% in `ρ` you need `δQ/Q ≈ 6%`. That needs `κ ≳ 120` in the worst case with fully sequential summation, `κ ≳ 2×10⁴` with realistic blocked sums, and about `10⁵` for typical random rounding. From the facts, `κ_abs ≤ ~23` even in the adversarial case, and `κ ≈ 1.6` typically. So it is not reachable.

**Bound**
- Standard summation bounds apply. For any order with depth `d`, `|Ŝ−S| ≤ γ_d Σ|x_c|`, with `γ_d ≈ d·u`.
- Sequential: `d = 8191`. Per-thread chunks followed by a tree: `d ≈ chunk + log2(#chunks)`, about 40–45 for 32 per thread plus 8 levels. Split-K with atomic combine: `d ≈ chunk + #partials`.
- Forming each term costs another ≤ 3u (or is merged into the fma).
- Applying this to the three sums plus the final add:

```
|Q_hat - Q| <= (d + 5) * u * M
M = Sss + 2*sum|alpha*beta*s*n| + Snn
```

- So the relative error is `≤ (d+5)·u·κ_abs`, with `u = 5.96e-8`.
- Numbers: `d = 8191` gives `4.9e-4·κ`. `d ≈ 45` gives `3e-6·κ`. A probabilistic estimate with random rounding is about `√d·u·κ ≈ 4e-7·κ`.

**Relation to the `κ` in the question**
- The question's `κ` uses `|S_sn|`, a sum of signed terms.
- The rigorous bound needs `Σ|αβsn|` (the sum of absolute values), which is larger. For independent signs it is up to about √N (~90) times bigger. Hence `κ_abs ≥ κ`.
- With `κ` as defined in the question, only a probabilistic bound holds.

**Cancellation is quadratic here**
- The direct method sums positive terms. Forming `s1_c` loses at most `u(|αs|+|βn|)` per channel. That gives a relative error of about `2u·sqrt(κ_abs)`.
- The decomposition loses a factor `κ`, not `√κ`. This is why it is more exposed to cancellation.

**Effect on `ρ`**
- `ρ² = Q/8192 + 1e-5`, and `Q/8192 ≈ 1 ≫ 1e-5`.
- So `δρ/ρ = ½·(Q/8192)/(Q/8192+1e-5)·δQ/Q ≈ ½ δQ/Q`.
- A 3% error in `ρ` therefore needs `δQ/Q ≈ 6%` (+6.1% / −5.9%).
- The required `κ*` is `0.06/((d+5)u)`: about 120 for sequential, about 2.2×10⁴ for blocked, about 1.5×10⁵ for the probabilistic estimate.

**Bounding κ from the facts**
- Let `p = αs` and `q = βn`, with `a = ‖p‖` (so `a² = Sss`), `b = ‖q‖` (so `b² = Snn`), and `ρ_c = cos∠(p,q)`.
- Then `Q = a² + b² + 2abρ_c`, and `M ≤ (a+b)²` by Cauchy–Schwarz. So `κ_abs ≤ (a+b)²/(a²+b²+2abρ_c)`.
- Worst case is `ρ_c = −1`, which gives `κ ≤ ((a+b)/(a−b))²`.
- From the facts, `E[β²] ≈ 0.3` for `w ~ N(0,1)`. Then `b² ≈ 0.3×8192` and `a² ≈ 0.7·Σs²`.
- With unit-scale `s`, `a/b ≈ 1.5`, so `t = b/a ≈ 0.65` and the worst-case bound is `((1+t)/(1−t))² ≈ 23`.
- With the 1% outlier channels ×10, `Σs² ≈ 2×8192`, so `a/b ≈ 2.15` and the bound is about 7.5.
- For roughly independent entries, `Σ|pq| ≈ (2/π)ab`. That gives `κ_abs ≈ 1 + (4/π)·ab/(a²+b²) ≈ 1.6`.
- Perfect anti-alignment (`α_c s_c = −β_c n_c` for all `c`) is not plausible. `s` has a fixed mean direction and `n` comes from a different tensor.

**Caveat:** `κ` is only controlled while `a` and `b` stay apart. If `n` concentrates on high-β channels, then `b² ≈ 7900` and `a/b ≈ 0.85`, and adversarial anti-alignment could drive `κ` large. I did not check how likely that is for real attention outputs.

**Is 3% reachable?**
- With `κ_abs = 23` and fully sequential summation, `δQ/Q ≤ 1.1%`, so `δρ/ρ ≤ 0.56%`. That is still under 3%.
- Typical case: `κ = 1.6`, `d = 45`, so `δQ/Q ≤ 4×10⁻⁶`. The margin is more than 10⁴.
- E19b: "cancels to 1%" would mean `κ ≈ 10⁴` if I read it as `‖s1‖ = 0.01·‖parts‖`. The probabilistic estimate is `√45·u·10⁴ ≈ 0.4%` in `Q`, so about 0.2% in `ρ`. The measured 0.39% is within about 2× of that. I don't know exactly how E19b was built.
- A runtime guard is free. `κ̂ = (Sss+2|Ssn|+Snn)/Q̂` is computable from the three sums already available. If `κ̂ > ~10³`, fall back to a direct pass or a compensated sum.

## Claims

C1 | 1 | `h[r] == g1 * sum_b s[r,b] * sum_{k in b} x[k]*c[r,k]` (same for W2 with `g2`, `s2`) | exact
C2 | 1 | Hoisting `g` and `s` saves about 97.5 M of about 151 M multiplies per pair (3/weight → about 1.06/weight) | estimate
C3 | 1 | `c*s` is exact in bf16 (≤ 6 significand bits), `c*s*g` is not | exact (derivation)
C4 | 1 | Dequant ALU cost about 0.5–0.75 instructions per weight, about 1–2 µs per SM-share on H200 | estimate
C5 | 2 | `inter == g1 * (silu(g1*a') * v')`, so the gate copy of `g1` cannot pass silu and the up copy can | exact
C6 | 2 | `h == (g1*x) @ W13p.T` is an equivalent option (4096 multiplies per pair) | exact
C7 | 3 | `rmsnorm(a*y, eps) == rmsnorm(y, eps/a**2)` for scalar `a` | exact
C8 | 3 | `g2` and the `g1` up copy vanish from the per-element path, leaving `eps' = eps/(g1*g2)**2` per pair | exact
C9 | 3 | Dropping `eps'` costs relative error about `eps'/(2*mean(u''²))`, which is unsafe if `|G|` is small | approx
C10 | 3 | Saving is about 8192 multiplies per pair (under 0.02%) | estimate
C11 | 4 | `c = p*rsqrt(mean(u²)+eps)`, `out[t,i] = fma(c, u[i], out[t,i])` | exact (reassociation, ~1 ulp)
C12 | 4 | Saves 4096 multiplies per pair, 4 → 3 ops per element | estimate
C13 | 5 | `ss = sum over tiles of ss_tile`, combined by atomics or a last-arriving CTA | exact (fp32 order differs ~1e-7)
C14 | 5 | Earliest write of `out[t,i]` is after the last tile of that pair, a per-pair dependency with no grid barrier | exact (dependency argument)
C15 | 5 | A Gram-matrix norm shortcut is more expensive and not a lossless repack, so illegal | estimate
C16 | 6 | `m[t,i] == (1+w[i]) * sum_s c_s*y_s[i]`, with `ss_s = sum_i (1+w[i])²*y_s[i]²` | exact
C17 | 6 | The `(1+w)` multiply moves from per pair to per token, with a negligible net op saving; it cannot be moved into the E9 MMA operand | estimate
C18 | 7 | `U` bytes are 49,152 B per CTA, 6.29 MB total, identical in all variants | exact
C19 | 7 | E9 reads at most about half the `ŷ` bytes of O7 and uses the same MMA tiles while pair rows ≤ 8 | estimate
C20 | 7 | At T=8 worst case, E9 is 8 tiles and 512 KB per CTA, O7 is 1 MB per CTA; neither is good | estimate
C21 | 7 | At expected load (about `T` local pairs), E9 matches today's traffic and removes S4+S5 | estimate
C22 | 7 | E9 is the same rounding class as today; the ratio is `sqrt(Σc²‖ŷ‖²)/‖m‖` | approx
C23 | 7 | PDL `U` prefetch can hide the `U` stream behind the MoE tail, if co-residency allows | estimate
C24 | 8 | `|Q̂−Q|/Q ≤ (d+5)·u·κ_abs` with `κ_abs = M/Q` | exact bound (first order)
C25 | 8 | `δρ/ρ ≈ ½δQ/Q`, so 3% in `ρ` needs about 6% in `Q` | approx
C26 | 8 | `κ*` for 3% is about 120 (sequential), 2×10⁴ (blocked), 10⁵ (probabilistic) | estimate
C27 | 8 | `κ_abs ≤ ((a+b)/(a−b))² ≈ 23` (about 7.5 with outliers) from `E[β²]≈0.3`; typical `κ ≈ 1.6` | estimate
C28 | 8 | At `κ = 23` and sequential summation, `δρ/ρ ≤ 0.56%`, so 3% is not reachable; a runtime guard `κ̂` is free | estimate
