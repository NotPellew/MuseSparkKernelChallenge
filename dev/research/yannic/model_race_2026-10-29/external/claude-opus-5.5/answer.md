# Round 1 answer: MoE rearranging puzzles (contestant: Claude Opus 5.5)

This is a pen-and-paper answer. I used no code, calculators or measurements.

- Every count is exact arithmetic under the stated cost model.
- Every µs figure is an estimate from the nominal numbers below.
- Nothing was measured.

### Assumptions and notation (used throughout)

- **H200 nominal figures:**
  - HBM 4.8 TB/s, 132 SMs, ~1.98 GHz.
  - fp32 CUDA cores ~67 TFLOPS ≈ 33.5e12 FMA/s.
  - bf16 dense tensor cores ~989 TFLOPS.
  - Aggregate L2 read bandwidth is **assumed** to be 5–10 TB/s (not measured).
- **Unit roundoff:**
  - fp32: u = 2**-24 ≈ 5.96e-8.
  - bf16: u_b = 2**-8 ≈ 3.9e-3. The RMS relative rounding error is ≈ u_b/sqrt(3) ≈ 0.23%.
  - gamma_n = n*u/(1 - n*u).
- **"Multiply"** counts one mul or one FMA. Adds and format conversions are not counted.
- **Global scales:** g, g2 > 0 (otherwise every λ below picks up sign(λ)).
- **Scale-free quantities** (Puzzle 1 takes g and g2 out of the sums):
  - `hs[r] = sum_b s[r,b] * sum_{k in b} x[k]*c[r,k]`, so `h = g*hs`.
  - `at = hs[:4096]` and `vt = hs[4096:]`.
  - `it[j] = at[j]*vt[j]*sigmoid(g*at[j])`, so `inter = g**2 * it` (Puzzle 2).
  - `yt[i] = sum_b s2[i,b] * sum_{j in b} it[j]*c2[i,j]`, so `y = lam*yt` with `lam = g**2 * g2`.
  - `ut = yt*(1+w)`, so `u = lam*ut`.
  - `rmsnorm(v, eps) = v/sqrt(mean(v**2) + eps)`.
- **P** is the number of local (token, expert) pair rows. The worst case is 8T.

## Puzzle 1

### Which scales come out

**Step 1:** the summation index is k.

- g does not depend on k, so it leaves the whole sum: 1 multiply per row r.
- s[r,b] is constant inside each 16-wide block, so it leaves each block sum: 1 multiply per (r, b).

**Step 3:** the same holds with g2 (per output row i) and s2[i,b(j)] (per block of j).

The codes c and c2, the input x and inter all change with the summation index, so they cannot leave.

```text
LHS: h[r] == sum_k x[k]*(c[r,k]*s[r,b(k)]*g)
RHS: h[r] == g * sum_b s[r,b] * sum_{k in b} x[k]*c[r,k]

LHS: y[i] == sum_j inter[j]*(c2[i,j]*s2[i,b(j)]*g2)
RHS: y[i] == g2 * sum_b s2[i,b] * sum_{j in b} inter[j]*c2[i,j]
```

Both are exact in real arithmetic (distributivity).

In floating point only the rounding order changes, and the inner terms are themselves exact:

- c·s has at most 2+4 = 6 significant bits (codes have ≤ 2 bits, e4m3 has ≤ 4), so it fits bf16 exactly.
- For bf16 x, the product x·c·s has at most 14 bits, so it is exact in fp32.
- The only roundings are therefore the fp32 accumulations: about 1e-7 to 1e-6 relative, negligible against 1.5e-2.
- c·s·g is **not** exact in bf16. Keep g (and g2) as fp32 epilogue scalars, never inside a bf16 operand.

### Count per pair

Cost model: reference-order dequantization forms c·s·g per weight (2 multiplies), then does 1 FMA with x.

| version | per weight | per (row, block) | per row | total per pair |
|---|---|---|---|---|
| naive | 3 × 50,331,648 | – | – | 150,994,944 |
| factored | 1 × 50,331,648 | 3,145,728 | 12,288 | 53,489,664 |
| saving | | | | **97,505,280 (−64.6%)** |

- **Component counts:**
  - (row, block) pairs: 8192·256 + 4096·256 = 3,145,728.
  - Rows: 8192 + 4096 = 12,288.
- **Split of the saving:**
  - Taking g out saves 50,331,648 − 12,288 = 50,319,360.
  - Taking s out saves 50,331,648 − 3,145,728 = 47,185,920.
- **Smarter baseline:** if the baseline already forms s·g once per block (c·(s·g), 2 multiplies per weight including the FMA), the saving is ≈ 50.3 M per pair (the g part).

### When T_e tokens share an expert

- Per-weight dequantization forms c·s once, shared by all tokens: 50,331,648 multiplies.
- Taking s out instead costs T_e × 3,145,728.
- Break-even is T_e = 16: take s out only for T_e < 16. That always holds at decode, where T_e ≤ 8.
- Taking g out always wins (break-even T_e = 4096).

On a bf16 tensor-core path the natural form is:

- Operand = c·s: exact in bf16, 1 multiply per weight, shared by all tokens.
- fp32 accumulation.
- g and g2 applied in the epilogue.

A bf16 MMA k-step of 16 is exactly one scale block, so "apply s per block-partial" is also expressible on tensor cores.

### Time, bytes and passes

- CUDA-core multiply time per pair:
  - Naive: ≈ 151 M / 33.5e12 ≈ 4.5 µs.
  - Factored: 53.5 M ≈ 1.6 µs.
- Both sit below the 5.9 µs weight-stream floor. So the time saving is:
  - ≈ 0 µs if the kernel is at the memory roofline.
  - Up to ≈ 3 µs only if it is issue-bound (unpacking, multiplies and address math competing for issue slots).
  - Not measured.
- Bytes and passes are unchanged.

### Legality

Legal.

- No stored weight changes (prepare() is untouched).
- The fp8 block scales are only decoded to bf16/fp32, so there is no FP8 matmul.
- Any MMA is bf16 × bf16 on exact c·s values.
- Graph-capturable: there is no host dependence.

Side note: feeding inter to a W2 MMA as bf16 adds ≈ 0.2% RMS relative error, well inside 1.5e-2.

## Puzzle 2

h = g·hs puts three copies of g into step 2:

- inside the linear factor of silu(z) = z·sigmoid(z);
- inside sigmoid;
- on the up half v.

```text
LHS: inter[j] == silu(g*at[j]) * (g*vt[j])
RHS: inter[j] == g**2 * (at[j]*vt[j]*sigmoid(g*at[j]))
```

This is exact in real arithmetic: expand silu(z) = z·sigmoid(z), then commute the scalars.

**Two copies move past step 2:** the up-half g and the linear-factor g, together g². They go into W2's per-row epilogue scalar λ = g²·g2 and then vanish in the norm (Puzzle 3).

**The g inside sigmoid cannot move**, because sigmoid is not homogeneous.

- Counterexample with g = 2, z = 1: silu(2) = 2·0.8808 = 1.7616, but 2·silu(1) = 2·0.7311 = 1.4622.
- It also cannot be pushed into the W13 gate rows. That would be a lossy weight change.

It can, however, be absorbed for free into the constant that exp already multiplies by:

```text
LHS: sigmoid(g*at[j]) == 1/(1 + exp(-(g*at[j])))
RHS: sigmoid(g*at[j]) == 1/(1 + exp2(at[j]*kg)),   kg = -g*log2(e)   (one scalar per expert)
```

This is exact in real arithmetic. In fp32 it differs from the reference by one rounding of the argument plus the ex2.approx error, about 1e-7 to 1e-6 relative. Negligible.

**Saving:**

- The 8,192 per-row multiplies h = g·hs disappear: 8,192 multiplies per pair.
  - The gate half pays 0 thanks to kg.
  - The up half pays 0 because g² moves into λ.
- ≈ 0 µs. No change in bytes or passes.

**Legal.**

- No weight changes.
- kg is computed in-kernel from the stored fp32 g, one multiply per expert.
- Graph-capturable.

**Numerics:** inter is now in scale-free units, so magnitudes are larger. bf16 and fp32 share the same exponent range, so this is harmless (see the range note in Puzzle 3).

## Puzzle 3

A constant factor λ on all of y passes straight through (1+w) and the square-sum, since mean((λu)²) = λ²·mean(u²). Therefore:

```text
LHS: rmsnorm(lam*v, eps) == lam*v/sqrt(mean((lam*v)**2) + eps)
RHS: rmsnorm(lam*v, eps) == sign(lam) * rmsnorm(v, eps/lam**2)
```

This is exact in real arithmetic for λ ≠ 0. Applied to step 4 + step 5 with y = λ·yt and λ = g²·g2 > 0:

```text
LHS: rmsnorm(y*(1+w), 1e-8)
RHS: rmsnorm(yt*(1+w), 1e-8/(g**4 * g2**2))
```

Also exact. An equivalent division-free form, also exact, is `ut * (lam/sqrt(lam**2*mean(ut**2) + 1e-8))`.

### What disappears

- g2 leaves all per-element work and W2's epilogue completely.
- So does the g² carried over from Puzzle 2.
- Both survive only inside one per-pair scalar ε' = 1e-8/λ² (one multiply and one division per pair).

### What does not disappear

- **s2:** it varies with the block of j, so it is not a common factor of y.
- **c2.**
- **(1+w[i]):** it varies with i, and RMSNorm is **not** invariant to per-channel scaling.
- **p:** it sits outside the norm. Puzzle 4 merges it instead.
- **The g inside sigmoid** (Puzzle 2).

### What happens to ε

ε becomes ε/λ².

**Keeping the unscaled 1e-8 in scale-free units** equals evaluating the reference with ε·λ² instead of ε. The relative error is ≈ |1−λ²|·ε/(2·mean(u²)) to first order, with u in reference units.

**Dropping ε entirely:**

- The relative error is ≤ ε/(2·mean(u²)).
- But an all-zero row (for example a padded MMA row) gives 0/0 = NaN, and NaN·0 still poisons the combine.

**Recommendation:** use the exact ε'. It costs one scalar per pair, which is free. Reasons:

- The decode reference multiplies per-expert global scales by exp(randn), so λ varies a lot between experts.
- I don't know the magnitude of mean(u²) from nvfp4.random_weights.

### Range note

Scale-free values are 1/λ larger than reference values.

- fp32 is safe while max|yt|² × 4096 < 3.4e38, i.e. max|yt| ≲ 2.9e17.
- That holds by many orders of magnitude for typical NVFP4 scales (c·s ≤ 2688).
- An implementation should still assert it or keep one rescale.

### Decode bonus (same identity, exact)

In decode_layer, any per-token scalar μ_t on m[t] vanishes in `_rms(f, 1e-8)`, with ε → 1e-8/μ_t².

- Example: the routing normalization 1/(Σpicked + ROUTE_EPS)·ROUTE_SCALE.
- This works because f = (m·Uᵀ)·(1+w_post) is linear in m.
- The saving is negligible.

### Saving and legality

- **Saving:**
  - 4,096 multiplies per pair (the g2·(...) or λ·yt per output).
  - Removes the epilogue's dependency on g and g2.
  - ≈ 0 µs. No change in bytes or passes.
- **Legal:** no weights are touched, only scalars change, and it is graph-capturable.

## Puzzle 4

Yes. Let r = 1/sqrt(mean(u²) + ε), one number per pair. The two per-output multiplies (·r, then ·p) collapse into one per-pair scalar C = p·r:

```text
LHS: out[t,i] += p * (u[i] * rsqrt(mean(u**2) + eps))
RHS: out[t,i] += (p * rsqrt(mean(u**2) + eps)) * u[i]       # C = p*r, then one FMA per output
```

This is exact in real arithmetic (associativity and commutativity). In fp32 both sides round the product twice and accumulate the same way, so they differ by ≤ ~2 ulp per output (≈ 1e-7 relative).

Fully merged with Puzzles 1–3 (scale-free units, λ > 0):

```text
LHS: out[t,i] += p * rmsnorm(y*(1+w), 1e-8)[i]
RHS: C = p / sqrt(mean(ut**2) + 1e-8/lam**2);   out[t,i] += C * ut[i]
```

Also exact in real arithmetic.

- Each output gets exactly one FMA. The add into out is needed anyway.
- Per pair, only a handful of scalar operations remain: λ², ε', rsqrt and ·p.

**Saving:**

- 4,096 multiplies per pair, plus the 4,096 from Puzzle 3.
- The real value is structural: normalize and combine become one pass over u.
  - u is read once.
  - The reference's separate materialized rmsnorm output and its index_add pass disappear, i.e. P × 16 KiB of fp32 write + read if n was stored.
- ≈ 0 µs at decode.

**Legal.**

## Puzzle 5

### Piece by piece

**Yes**, exact in real arithmetic, as long as each piece is output-complete. Let tile τ own a set of outputs I_τ of one pair and finish them fully, with all 4096 j summed:

```text
LHS: Q == sum_{i=0..4095} ut[i]**2
RHS: Q == sum_tau S_tau,   S_tau = sum_{i in I_tau} ut[i]**2      # each tile: atomicAdd(&Q[pair], S_tau)
```

This is exact in real arithmetic.

- **fp32 error:** only the summation order changes and all terms are positive, so the relative error is ≤ gamma_d, about 1e-6, where d is the depth.
- **Determinism:** atomics make the result bitwise nondeterministic, but about 4 orders of magnitude inside tolerance.
- **Deterministic alternative:** write S_τ to a [pair, tile] buffer and let the last arriver sum it in a fixed order. This also needs no zeroing.

**Caveat (not an identity):** square-sums are **not** additive over split-K partials of y. If a tile holds y = y1 + y2 from two K-halves:

```text
LHS: sum((y1+y2)**2)
RHS: sum(y1**2) + 2*sum(y1*y2) + sum(y2**2)      # NOT sum(y1**2) + sum(y2**2)
```

This is exact, but it needs the cross sums (O1's three-sum trick, K(K+1)/2 sums for K splits). Otherwise the split-K reduction must finish first.

### Earliest exact write of out[t,i]

**Only after the last y-tile of that (t, e) pair has added its S_τ**: the end of that pair's W2 stream plus one fence and atomic round trip. Nothing earlier is possible exactly.

- out[t,i] needs C, and C needs Q over all 4096 outputs.
- Every y[i] needs all 4096 inter[j].
- Every inter[j] needs two fully reduced rows of h.
- So all of the pair's W13 and W2 work precedes C.
- An unnormalized value cannot be pre-written into out either, because out[t] sums several pairs with different C_e.

### Narrowing the hole (graph-capturable)

1. **Per-pair arrival counter.**
   - Each tile does atomicAdd(Q), then __threadfence, then atomicAdd(cnt[pair], 1).
   - The CTA that sees n_tiles−1 is the last arriver. It computes C and applies it to the pair's stored ŷ, or to tiles still held in registers via a per-pair flag.
   - It then resets cnt and Q to 0. The state is self-resetting, so the kernel is replay-safe in a CUDA graph.
   - Spin-wait variants need all CTAs to be co-resident (persistent grid ≤ number of SMs).
2. **Pairs finish independently.** Early pairs' fix-ups overlap later pairs' weight streaming, which closes the hole at large P.
3. **T = 1 on ep8:** one pair's W2 is spread over all CTAs, so "wait for my pair" is effectively a grid barrier.
   - The hole narrows: most CTAs exit, and one short tail reads 16 KiB.
   - It does not close.
   - It closes only by deferring the scalar to a linear consumer: E9, decode only (Puzzle 7).
4. **Not recommended: estimating Q from the first half of the tiles.**
   - The sampling error of mean(u²) from n outputs is ≈ sqrt(2/n): about 3% for n = 2048, i.e. about 1.5% in C.
   - That error is systematic per row and comparable to the whole 1.5e-2 budget.

### Saving and legality

- **Saving:**
  - Replaces a grid-wide barrier with per-pair completion.
  - ≤ ~1 µs at decode (a guess, not measured). More when many pairs overlap.
  - Bytes unchanged, apart from 4 B per pair of counters.
- **Legal:** graph-capturable with self-resetting counters.

## Puzzle 6

Yes. There are two lossless places, and neither touches W2.

### (a) The W2 epilogue's per-output-row slot (recommended)

After Puzzle 1, each output row i is finalized by one per-row scalar multiply (g2·acc). Puzzle 3 deletes g2, so that slot is free and (1+w[i]) takes it:

```text
LHS: u[i] == (g2 * sum_b s2[i,b]*sum_{j in b} inter[j]*c2[i,j]) * (1+w[i])
RHS: ut[i] == (1+w[i]) * sum_b s2[i,b]*sum_{j in b} it[j]*c2[i,j]       # u == lam*ut
```

This is exact in real arithmetic.

- It costs zero extra multiplies versus the factored kernel.
- ut then feeds both S_τ (FMA ut·ut) and the final FMA C·ut.
- Versus reference order, it removes the separate elementwise y·(1+w) pass.

### (b) After the combine, once per token

This uses the linearity of the combine. The norm statistic still needs (1+w)², because RMSNorm is not invariant to per-channel scaling:

```text
LHS: out[t,i] == sum_e p_e * rmsnorm(yt_e*(1+w), eps_e)[i]
RHS: out[t,i] == (1+w[i]) * sum_e C_e * yt_e[i],   C_e = p_e/sqrt(mean((1+w)**2 * yt_e**2) + eps_e)
```

This is exact in real arithmetic, with eps_e = 1e-8/λ_e².

- **No multiply saving.**
  - The weighted square-sum still needs (1+w)·yt or (1+w)²·yt² per element.
  - The final per-token multiply adds T·4096.
- **Its value is placement only.** In decode, (1+w_post) can ride on the unpooler's per-token conversion of m to the bf16 MMA operand.
- **Not usable with E9 (Puzzle 7).** There, (1+w) is a column scaling of U, so it must stay on each pair row.

### Tables

- An fp32 (1+w) table built in prepare() is bit-identical to the reference's `1.0 + w.float()`. It is a lossless derived buffer of 16 KiB.
- A (1+w)² table adds one fp32 rounding (2^-24 relative). That is harmless, but whether it counts as a "lossless repack" is a judgement call.
- Computing either in-kernel avoids the question.

### Not possible or illegal

- **Folding into s2:**
  - e4m3 cannot represent s2·(1+w), so this is lossy, the same as folding into W2.
  - An fp32 copy s2' would avoid the e4m3 loss but costs +3,145,728 B per expert (+11.1% bytes) on a bandwidth-bound kernel.
- **Folding into the decode unpooler U:** that is a weight change, and U is stored at 12 bits.
- **Into x/W13, p or ε:** impossible, because (1+w) indexes the outputs i and sits behind silu and the norm.

### Saving and legality

- **Saving:**
  - (a): 0 extra versus the factored kernel; removes one elementwise pass versus the reference.
  - (b): none.
- **Legality:**
  - (a) and (b): legal.
  - Folding variants: illegal.

## Puzzle 7

### Setup and assumptions

- **P** = local pair rows. Worst case is 8T: P = 8 at T = 1 and P = 64 at T = 8.
- **Unpooler grid:** 128 CTAs × 8 output rows.
- **U slice:** 1024 × 4096 × 1.5 B = 6,291,456 B = 6 MiB in total, 48 KiB per CTA. This is identical in all variants.
- **ŷ row size:** fp32 is 16 KiB, bf16 is 8 KiB.
- **Assumed:** today's m is stored as bf16, since it is the MMA operand. If it is fp32, double today's m column below.

### Identities

```text
# O7 (prologue): the same combine as today's S5, recomputed by every unpooler CTA
LHS: m[t] = sum_{s in t} c_s*yh_s   (once, in S5);              f[t] = U @ m[t]
RHS: m[t] = sum_{s in t} c_s*yh_s   (in each CTA's prologue);   f[t] = U @ m[t]

# E9 (epilogue): linearity of U
LHS: U @ (sum_{s in t} c_s*yh_s)
RHS: sum_{s in t} c_s*(U @ yh_s),   c_s = wts_s/sqrt(ss_s/4096 + 1e-8)
```

- **O7** is exact. It can even be bitwise equal to today if every CTA sums in today's order.
- **E9** is exact in real arithmetic. Rounding is discussed below.

### Bytes read per unpooler CTA and in total (worst case P = 8T)

| variant | U per CTA | activation per CTA (T=1 / T=8) | ss + wts per CTA | total activation (T=1 / T=8) | other |
|---|---|---|---|---|---|
| today | 48 KiB | m bf16, T × 8 KiB: 8 KiB / 64 KiB | 0 (done in S5) | 1 MiB / 8 MiB | S5 in the MoE kernel reads P × 16 KiB once: 128 KiB / 1 MiB |
| O7 | 48 KiB | ŷ fp32, P × 16 KiB: 128 KiB / 1 MiB | 8P B: 64 B / 512 B | 16 MiB / 128 MiB | no S5; P×4096 combine FMAs per CTA |
| E9 | 48 KiB | ŷ bf16, P × 8 KiB: 64 KiB / 512 KiB | 8P B: 64 B / 512 B | 8 MiB / 64 MiB | no S5; the MoE kernel writes ŷ as bf16, halving its store |

- U totals 6 MiB in every row.
- ss and wts totals are 8 KiB at T=1 and 64 KiB at T=8.
- O7 with bf16 ŷ would match E9's activation bytes, but it rounds twice: ŷ → bf16, then m → bf16.

### MMA rows, launches and barriers

| | today | O7 | E9 |
|---|---|---|---|
| MMA rows (T=1 / T=8) | 8 / 8 | 8 / 8 | 8 / 64 (8·ceil(P/8)) |
| extra CUDA-core work per CTA (T=1 / T=8) | – | 32 K / 256 K combine FMAs | 8P epilogue FMAs (c_s and the per-token sum) |
| launches | 2 | 2 | 2 |
| grid barriers | 1 (S4) + kernel boundary | 0 + kernel boundary | 0 + kernel boundary |

E9 at T=8 does 64 × 8 × 4096 = 2.1 M MACs per CTA. At small-N efficiency that is ≈ 0.5–1 µs of tensor time (estimate).

### Time estimates

Inputs: L2 bandwidth at the assumed 5–10 TB/s, and S4+S5 ≤ ~2 µs (the brief's unmeasured guess).

**T = 1, worst case P = 8:**

- E9 adds 7 MiB of L2 fan-out reads versus today: ≈ 0.7–1.5 µs.
- O7 adds 15 MiB (≈ 1.5–3 µs) plus ≈ 0.1 µs of combine FMAs.
- Both delete S4+S5 (≤ ~2 µs).
- So E9 < O7. E9 versus today is roughly break-even and hinges on the unmeasured S4+S5.

**T = 1, realistic P ≈ 1–2** (the brief says the busiest ep8 GPU gets about 1 route at batch 1):

- E9 reads 8–16 KiB per CTA, about the same as today.
- So E9 (and nearly O7) wins by about the S4+S5 time.

**T = 8, worst case P = 64:**

- Today: 8 MiB, plus 1 MiB in S5 ≈ 1–2 µs.
- E9: 64 MiB ≈ 6.7–13 µs, plus 0.5–1 µs of MMA.
- O7: 128 MiB ≈ 13–27 µs, plus ≈ 1 µs of FMAs.
- **Today is cheapest.**

**T = 8, realistic P ≈ 8–16 on ep8:**

- E9 reads 64–128 KiB per CTA: 0–8 MiB more in total than today, ≲ 1.7 µs, roughly break-even.
- O7 still loses: twice E9's bytes plus redundant FMAs.

### Verdict

- **T = 1:** E9. It is cheapest at small P and never worse than O7.
- **T = 8:** today.

**Is either worth doing for ≤ +0.7%?** Only if both conditions hold:

1. S4+S5 is first measured at ≥ ~1 µs, e.g. with %globaltimer stamps around S4 and S5 in the MoE kernel.
2. E9 is gated on device by the actual local P: E9 for P ≤ ~8–16, today's path otherwise. A data-dependent branch inside the kernels is graph-capturable.

Otherwise the expected gain is within noise and the extra complexity is not justified.

**Try first: PDL (programmatic dependent launch).**

- The unpooler starts early and prefetches its 48 KiB of U while the MoE tail runs.
- It executes griddepcontrol.wait before touching m or ŷ.
- That can hide most of the 1.31 µs U floor under S4+S5, for every variant.
- Requirements:
  - SM room for co-residency next to 132 persistent CTAs. This may only exist after MoE CTAs exit.
  - Graph capture of programmatic edges: CUDA ≥ 12.3 (to verify).

**My alternative, "O7-lite" (estimate):** keep the combine in the MoE kernel, but replace S4 with Puzzle 5's per-pair last arriver.

- The last arriver computes c_s and does red.global.add.f32 of c_s·ŷ_s into an fp32 m[t].
- No grid barrier and no fan-out; bytes ≈ today.
- m must be zeroed per replay: ping-pong buffers zeroed by an earlier kernel, or a memset node.
- The order of the ≤ 8 adds per token is nondeterministic, ≈ 1 ulp.

### Is E9 exact? Same rounding class?

**Exact in real arithmetic** (linearity), but **not bitwise equal** to today.

- **Today:** m = Σ c_s ŷ_s is rounded to bf16 once.
- **E9:** each ŷ_s is rounded to bf16 once, U·ŷ_s is accumulated in fp32, and c_s is applied in fp32.
- **Same rounding class.** Both have one bf16 operand rounding (≈ 2^-8/√3 ≈ 0.23% RMS relative, ≤ 0.39% max per element) plus fp32 accumulation.
- **Size of E9's error relative to ‖f‖:** ≈ 0.23% × sqrt(Σ c_s²‖Uŷ_s‖²) / ‖Σ c_s Uŷ_s‖.
  - The second factor is the combine-cancellation factor. It is ≈ 1 here, because c_s > 0 and different experts' outputs are nearly orthogonal.
  - So ≈ 0.2–0.3%, against the 3% decode tolerance.

Two further caveats:

- E9 needs pair rows grouped by token, or a pair→token index, for the epilogue's segmented sum.
- E9's advertised advantage, that ss_s can still be finishing while U streams, is real only with fusion, tile flags or PDL. Across a normal kernel boundary everything has already finished.

### Legality (all three variants)

- No stored weight changes.
- U is dequantized from 12-bit to bf16, so there is no FP8 matmul.
- 2 launches.
- Graph-capturable if ss is produced as per-tile partials or self-resetting atomics, not by a host memset between replays.

## Puzzle 8

### Notation

- A_c = α_c s_c and B_c = β_c n_c.
- R = ‖s1‖² = Σ(A_c+B_c)².
- S_ss = ΣA², S_sn = ΣA·B, S_nn = ΣB².
- A_sn = Σ|A_c B_c| (the absolute cross sum).

Two condition numbers:

- κ = (S_ss + 2|S_sn| + S_nn)/R (the brief's definition).
- κ_A = (S_ss + 2A_sn + S_nn)/R = Σ(|A_c|+|B_c|)²/R.

### Identities

The O1 identity itself is exact in real arithmetic:

```text
LHS: sum_c (alpha[c]*s[c] + beta[c]*n[c])**2
RHS: sum_c alpha[c]**2*s[c]**2 + 2*sum_c alpha[c]*beta[c]*s[c]*n[c] + sum_c beta[c]**2*n[c]**2
```

So is the facts' energy identity, whenever the 1e-3 clamp does not bind:

```text
LHS: alpha**2 == sigmoid(-w)*(1 + sigmoid(w))
RHS: alpha**2 == 1 - beta**2          # (1-beta)*(1+beta)
```

Consequently S_ss = Σ(1−β²)s², if that is useful.

### Rigorous bound

**Model:**

- The inputs α, β, s, n are the given fp32 numbers.
- Each term gets ≤ 3 roundings: A = fl(α s), B = fl(β n), and one product. An FMA only removes roundings.
- Each of the three sums is evaluated in any order or tree with depth ≤ d, where d is the maximum number of additions on any term's path. This covers split-K partials, warp shuffles and atomics.
- Two final additions follow. The ×2 is exact.

By the standard (1+θ_k) lemmas (Higham, Lemmas 3.1/3.3), every term carries a factor (1+θ) with |θ| ≤ γ_{d+5}, where γ_m = m·u/(1−m·u). Hence:

```text
|fl(S_ss + 2*S_sn + S_nn) - R|  <=  gamma_{d+5} * sum_c (|A_c| + |B_c|)**2  ==  gamma_{d+5} * kappa_A * R
relative error  e  <=  gamma_{d+5} * kappa_A  <=  2 * gamma_{d+5} * kappa
```

**Why κ ≤ κ_A ≤ 2κ:**

- |S_sn| ≤ A_sn ≤ sqrt(S_ss·S_nn) ≤ (S_ss+S_nn)/2, by Cauchy–Schwarz.
- So S_ss + 2A_sn + S_nn ≤ 2(S_ss+S_nn) ≤ 2κR.
- The factor 2 is only needed when S_sn itself cancels internally.

**Depths:**

| summation | d+5 | γ_{d+5} |
|---|---|---|
| sequential over 8192 (d = 8191) | 8196 | ≈ 4.89e-4 |
| split-K example: 64 per thread + 8 tree levels + up to 128 CTA partials added by atomics (d ≈ 200) | ≈ 205 | ≈ 1.22e-5 |
| pure pairwise tree | ≈ 18–30 | ≈ 1.1e-6 to 1.8e-6 |

**Deferring ρ₈(a):** the kernel uses S_sn = S_sa/ρ₈ and S_nn = S_aa/ρ₈², because ρ₈ is unknown while K streams.

- This adds 1–2 roundings: d+5 → d+7.
- The relative error δ of ρ₈ itself comes from a well-conditioned sum of squares. It acts as the perturbation n → n(1+δ) and adds a further term ≤ ~2|δ|·κ_A, of the same form.

**Comparison with the direct reference computation** (form s1_c, then square-sum):

- Its error is e ≤ ~4u·sqrt(κ_A) + γ_{d+1} (first order).
- Its cancellation error grows only like √κ, and its summation error is not amplified.
- O1 multiplies the summation error by κ. That is the price of streaming.

### Sensitivity of ρ

ρ = sqrt(R/8192 + 1e-5).

- A relative error e in R gives |ρ̂/ρ − 1| ≤ |sqrt(1+e) − 1|. The 1e-5 only damps it.
- So 3% in ρ needs e = +0.0609 or e = −0.0591, i.e. **|e| ≈ 6%**.

### Bounding κ from the facts

**1. Energy split.** From α²+β² = 1 per channel and β = σ(w) with w ~ N(0,1):

- The probit approximation gives E[β²] ≈ 1/4 + arcsin(ρ')/(2π), with ρ' = (π/8)/(1+π/8).
- Hence E[β²] ≈ 0.2955, E[α²] ≈ 0.7045 and E[α²β²] ≈ 0.17.
- n has RMS exactly 1 and is independent of the gates, so S_nn ≈ 0.295·8192 ≈ 2,420.
- With V the per-channel mean square of s, S_ss ≈ 0.705·V·8192.
- My reading of the generator (mean direction 0.7, shared rank-4 at 0.9, unit noise; 1% of channels ×10 in the outlier case) gives V ≈ 1.2–1.5, and V ≈ 3.0 with outliers. These values are approximate.

**2. Alignment-free rigorous bound.** This needs only the two energies. From the triangle inequalities ‖|A|+|B|‖ ≤ ‖A‖+‖B‖ and ‖A+B‖ ≥ |‖A‖−‖B‖|:

```text
kappa  <=  kappa_A  <=  ((1+q)/(1-q))**2,     q = sqrt(S_nn/S_ss)   (q < 1)
```

| case | V | q | max κ_A |
|---|---|---|---|
| stream RMS exactly 1 | 1.0 | 0.65 | ≈ 22 |
| draft-like | 1.18 | 0.60 | ≈ 15.6 |
| normal | 1.49 | 0.53 | ≈ 10.6 |
| outliers | 2.97 | 0.38 | ≈ 4.8 |

This holds for **any** alignment of s and n, even an adversarial one.

**3. Typical size.** Assume n is statistically independent of s.

- S_sn is then a random-sign sum with SD ≈ sqrt(8192·0.17·V) ≈ 45 (at V = 1.49).
- Compare R ≈ 8,600 + 2,420 ≈ 11,000. So |S_sn|/R ≈ 0.4%, and the cosine between A and B is ≈ 0.01.
- That gives **κ ≈ 1.01–1.02**.
- κ_A ≈ 1.5, using A_sn ≈ 8192·E[αβ]·E|s|·E|n| ≈ 2,500.

**4. E19b calibration.**

- **First reading:** "s1 cancels to 1% of its parts" means ‖s1‖ ≈ 1% of ‖A‖ ≈ ‖B‖.
  - Then κ ≈ 4/1e-4 = 4e4.
  - The measured 0.39% error in ρ means e ≈ 0.78%, i.e. ≈ 1.95e-7 ≈ 3.3u per unit of κ.
  - That is the realistic error constant, far below the worst-case (d+5)u.
- **Second reading:** "1% of the energy".
  - Then κ ≈ 200, and the constant would be ≈ 650u.
  - That is implausibly large for fp32, so I take the first reading.
- This is an interpretation, not a fact.

### What κ would be needed for 3% in ρ (|e| ≥ 0.0591)

| error model | γ or constant | κ_A needed | κ needed (κ ≥ κ_A/2) |
|---|---|---|---|
| worst case, sequential (d+5 = 8196) | 4.89e-4 | ≈ 121–125 | ≥ ≈ 61 |
| worst case, split-K (d+5 ≈ 205) | 1.22e-5 | ≈ 4,800–5,000 | ≥ ≈ 2,450 |
| worst case, pairwise tree (d+5 ≈ 18–30) | 1.1e-6 to 1.8e-6 | ≈ 3.3e4–5.5e4 | ≥ ≈ 1.7e4–2.8e4 |
| probabilistic, u·sqrt(d)·κ_A (sequential) | ≈ 5.4e-6 | ≈ 1.1e4 | ≈ 5.5e3 |
| E19b-calibrated, ≈ 3.3u·κ | 1.95e-7 per unit κ | – | ≈ 3e5 (‖s1‖ ≈ 0.37% of the parts) |

### Reachable?

**No, not under the stated facts.**

- **Worst rigorous case.** The alignment-free bound caps κ_A at ≈ 22, even for an adversarially anti-aligned stream with RMS 1.
  - With sequential summation and κ_A = 22: e ≤ 22 × 4.89e-4 ≈ 1.1% in R, so ≤ 0.54% in ρ. That is a 5.6× margin to 3%.
  - With split-K: e ≤ 2.7e-4.
- **Typical case:** κ ≈ 1 and e ~ 1e-7.
- **What it would take to reach even the loosest threshold (κ_A ≈ 121):**
  - q ≥ 0.833, i.e. S_nn/S_ss ≥ 0.69. That means a stream per-channel mean square ≤ ≈ 0.6 instead of ~1.
  - **And** near-perfect channel-wise anti-alignment, s ≈ −(β/α)·n. Since κ_A ≤ (1+q)²/(1+q²+2q·cos(A,B)), κ_A ≥ 121 needs cos(A,B) ≤ −0.983 even in the most favourable case q = 1.
- **Without the distributional facts, κ is unbounded:** s = −(β/α)·n gives R = 0. So the conclusion is only as good as the energy facts.

### Optional cheap guard

- In the epilogue, compute κ̂ = (S_ss + 2|S_sn| + S_nn)/R̂.
- Optionally accumulate a 4th sum A_sn = Σ|αβsn| (+1 FMA per channel) to get the rigorous κ_A.
- Fall back to a direct recomputation of ‖s1‖² when κ̂ > ~1e3. That path is never taken on real data.
- Cost ≈ 0 µs. Legal and graph-capturable.

### Savings and legality

- O1 is already in the kernel and needs no weight changes. It is legal and graph-capturable.
- This puzzle adds no rewrite beyond the optional guard.

## Uncertainties (summary)

- **Puzzle 7 inputs.** L2 bandwidth (5–10 TB/s) is assumed, and the S4+S5 time (≤ ~2 µs) is the brief's own unmeasured guess. The T=1/P=8 and realistic-T=8 verdicts hinge on both.
- **Today's m format.** I assumed bf16.
- **Local P.** The realistic P on the busiest GPU is uncertain.
- **Weight magnitudes.** The magnitudes from nvfp4.random_weights are unknown. They affect how much ε matters and the fp32 range margin in scale-free units.
- **Puzzle 1 µs saving.** It is real only if the kernel is issue-bound.
- **Puzzle 8 inputs.** The E19b reading is an interpretation, and the generator stream variances (V) are my reading of the code.
- **PDL.** Graph-capture support and co-residency need to be verified.
- **(1+w)² table.** Whether it counts as a "lossless repack" is a judgement call.

## Claims

```text
C1 | 1 | h[r] == g*sum_b s[r,b]*sum_{k in b} x[k]*c[r,k] (g leaves per row, s per row-block) | exact
C2 | 1 | y[i] == g2*sum_b s2[i,b]*sum_{j in b} inter[j]*c2[i,j] | exact
C3 | 1 | c, c2, x and inter cannot leave the sums (they vary with the summation index) | exact
C4 | 1 | Per pair, counted under the stated cost model: naive (c*s*g per weight + FMA) = 150,994,944 multiplies; factored = 53,489,664; saving 97,505,280 (g: 50,319,360; s: 47,185,920) | exact
C5 | 1 | Against a c*(s*g) baseline the saving is 50,319,360 (~50.3 M) multiplies per pair (the g part) | exact
C6 | 1 | c*s is exact in bf16; x*c*s is exact in fp32 for bf16 x; c*s*g is not exact in bf16, so g stays an fp32 epilogue scalar | exact
C7 | 1 | Taking s out beats per-weight dequant only for T_e < 16 tokens per expert; taking g out always wins (T_e < 4096) | exact
C8 | 1 | Time saving ~0 us at the memory roofline, up to ~3 us if issue-bound (4.5 vs 1.6 us of CUDA-core multiplies per pair) | estimate
C9 | 2 | silu(g*at)*(g*vt) == g**2*at*vt*sigmoid(g*at): the up-half g and the linear-factor g (g**2) move past step 2 | exact
C10 | 2 | The g inside sigmoid cannot move: silu(2) = 1.7616 != 2*silu(1) = 1.4622 | exact
C11 | 2 | sigmoid(g*at) == 1/(1+exp2(at*(-g*log2(e)))): g folds into the exp constant, 0 per-element multiplies; saves 8,192 multiplies per pair | exact
C12 | 3 | rmsnorm(lam*v, eps) == sign(lam)*rmsnorm(v, eps/lam**2) | exact
C13 | 3 | rmsnorm(y*(1+w), 1e-8) == rmsnorm(yt*(1+w), 1e-8/(g**4*g2**2)): g2 and g**2 vanish from per-element work and survive only in eps' | exact
C14 | 3 | s2, c2, (1+w), p and the g inside sigmoid cannot disappear | exact
C15 | 3 | Unscaled eps: relative error ~ abs(1-lam**2)*eps/(2*mean(u**2)); dropping eps: <= eps/(2*mean(u**2)) but NaN on all-zero rows; use eps' = 1e-8/lam**2 | approx
C16 | 3 | Saving 4,096 multiplies per pair (the g2*(...) or lam*yt per output); bytes and passes unchanged | exact
C17 | 3 | Decode: a per-token scalar mu_t on m[t] vanishes in _rms(f, 1e-8) with eps -> 1e-8/mu_t**2 | exact
C18 | 4 | out += p*(u*r) == out += (p*r)*u with r = rsqrt(mean(u**2)+eps): one FMA per output; fp32 difference <= ~2 ulp | exact
C19 | 4 | out += p*rmsnorm(y*(1+w), 1e-8) == (C = p/sqrt(mean(ut**2) + 1e-8/lam**2); out += C*ut): saves 4,096 multiplies per pair and fuses norm + combine into one pass | exact
C20 | 5 | sum(ut**2) == sum over output-complete tiles of S_tau, accumulated by atomics or per-tile partials (exact in real arithmetic; fp32 reordering error <= ~1e-6 relative) | exact
C21 | 5 | Square-sums are not additive over split-K partials of y: sum((y1+y2)**2) == sum(y1**2) + 2*sum(y1*y2) + sum(y2**2) | exact
C22 | 5 | No exact out[t,i] can be written before the last y-tile of its pair has added S_tau (end of that pair's W2 stream + one fence/atomic round trip) | exact
C23 | 5 | Per-pair last-arriver scheme (atomicAdd Q; __threadfence; atomicAdd cnt; last arriver computes C, applies it, resets cnt and Q) is correct and replay-safe in a CUDA graph; spin-wait variants also need all CTAs co-resident | exact
C24 | 5 | At T = 1 on ep8 the per-pair wait is effectively a grid barrier: the hole narrows but closes only by deferring the scalar to a linear consumer (E9, decode only) | exact
C25 | 5 | Per-pair completion instead of a grid barrier saves <= ~1 us at decode; bytes unchanged apart from 4 B of counters per pair | estimate
C26 | 5 | Estimating Q from half the tiles gives ~sqrt(2/2048) ≈ 3% error in mean(u**2), ~1.5% in C, systematic per row: not recommended | approx
C27 | 6 | ut[i] == (1+w[i])*sum_b s2[i,b]*sum_{j in b} it[j]*c2[i,j]: (1+w) takes the per-row epilogue slot freed by g2, 0 extra multiplies, removes the reference's separate y*(1+w) pass | exact
C28 | 6 | out[t,i] == (1+w[i])*sum_e C_e*yt_e[i], C_e = p_e/sqrt(mean((1+w)**2*yt_e**2) + eps_e): exact but saves no multiplies (adds T*4096) and is incompatible with E9 | exact
C29 | 6 | Folding (1+w) into s2 (e4m3), W2 or U is lossy and illegal; an fp32 s2' copy costs +3,145,728 B per expert (+11.1%); (1+w) cannot go into x, W13, p or eps | exact
C30 | 6 | An fp32 (1+w) table built in prepare() is bit-identical to the reference's 1.0 + w.float(); a (1+w)**2 table adds one 2**-24 relative rounding | exact
C31 | 7 | E9: U @ (sum_{s in t} c_s*yh_s) == sum_{s in t} c_s*(U @ yh_s); O7 recomputes today's combine in each CTA prologue (bitwise equal to today if summed in today's order) | exact
C32 | 7 | U slice = 1024*4096*1.5 B = 6 MiB in total, 48 KiB per unpooler CTA, the same in all variants | exact
C33 | 7 | Activation bytes at P = 8T, assuming bf16 m (T=1 / T=8): today 1 MiB / 8 MiB (+ S5 reads 128 KiB / 1 MiB); O7 16 MiB / 128 MiB (fp32 yh); E9 8 MiB / 64 MiB (bf16 yh); ss + wts 8 KiB / 64 KiB | exact
C34 | 7 | MMA rows (T=1 / T=8): today 8/8, O7 8/8, E9 8/64; 2 launches in all variants; O7 and E9 remove the S4 grid barrier; O7 adds P*4096 combine FMAs per CTA | exact
C35 | 7 | T = 8, P = 64: today is cheapest (activation reads ~1-2 us vs E9 ~7-14 us and O7 ~14-28 us); at realistic P ≈ 8-16, E9 is about break-even and O7 still loses | estimate
C36 | 7 | T = 1: E9 is cheapest; about break-even with today at P = 8 (+0.7-1.5 us of L2 reads vs the <= ~2 us S4+S5 it deletes), ahead by about the S4+S5 time at realistic P ≈ 1-2; O7 never beats E9 | estimate
C37 | 7 | Neither variant is worth it for <= +0.7% unless S4+S5 is measured at >= ~1 us and E9 is gated on device by local P; try PDL (prefetch U before griddepcontrol.wait) or O7-lite (last-arriver red.global.add into an fp32 m) first | estimate
C38 | 7 | E9 is not bitwise equal to today but is in the same rounding class (one bf16 operand rounding + fp32 accumulation): ≈ 0.2-0.3% relative error vs the 3% tolerance | approx
C39 | 7 | O7, E9 and O7-lite are legal: no weight changes, U dequantized to bf16 (no FP8 matmul), 2 launches, graph-capturable with per-tile partials or self-resetting atomics | exact
C40 | 8 | sum_c (alpha*s+beta*n)**2 == S_ss + 2*S_sn + S_nn; alpha**2 == 1 - beta**2 wherever the clamp does not bind | exact
C41 | 8 | fp32 O1 relative error e <= gamma_{d+5}*kappa_A <= 2*gamma_{d+5}*kappa for any summation tree of depth d (d+7 with deferred rho8), with kappa <= kappa_A <= 2*kappa | exact
C42 | 8 | Alignment-free bound: kappa <= kappa_A <= ((1+q)/(1-q))**2 with q = sqrt(S_nn/S_ss) < 1 | exact
C43 | 8 | Under the facts: kappa_A <= ~22 (stream RMS 1), ~10.6 (normal), ~4.8 (outliers); typical kappa ≈ 1.01-1.02 and kappa_A ≈ 1.5 | estimate
C44 | 8 | 3% in rho needs |e| ≈ 6% in R: kappa_A ≈ 121-125 (sequential worst case), ≈ 4,800-5,000 (split-K), ≈ 3.3e4-5.5e4 (pairwise tree); E19b-calibrated kappa ≈ 3e5 | approx
C45 | 8 | Not reachable under the facts: worst rigorous rho error <= 0.54% (5.6x margin), typical e ~ 1e-7; reaching 3% needs stream mean square <= ~0.6 AND cos(alpha*s, beta*n) <= -0.983; without the facts kappa is unbounded | estimate
C46 | 8 | The direct reference computation errs by <= ~4u*sqrt(kappa_A) + gamma_{d+1} (first order); O1 instead multiplies the summation error by kappa | approx
C47 | 8 | Optional guard: compute kappa_hat (optionally a 4th sum A_sn) in the epilogue and fall back to direct recomputation when kappa_hat > ~1e3; ~0 us, legal, graph-capturable | estimate
C48 | 2,3,4 | The time saving of Puzzles 2, 3 and 4 is ~0 us each at decode, because the kernel is weight-stream bound | estimate
```
