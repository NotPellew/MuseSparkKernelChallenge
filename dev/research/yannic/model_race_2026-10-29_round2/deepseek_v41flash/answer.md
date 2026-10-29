# Model race, round 2 — MoE rearranging puzzles (muse_moe_w4a16)

Derivations only, nothing measured. Where I give µs I say what it is based on; where I don't know a magnitude (the actual `g`, `g2`) I say so.

Standing notation: `H[r] = Σ_k x[k] c[r,k] s[r,b(k)]` is the *code-only* sum (codes × block scales, no global scale), `ah = H[0:4096]`, `vh = H[4096:8192]` are the two halves *without* `g`, and `Y[i] = Σ_j inter[j] c2[i,j] s2[i,b(j)]` is the down-projection without `g2`. So `h = g·H`, `y = g2·Y`.

---

## Puzzle 1

**Final answer:** `g` and `g2` come out of the sums completely — they become one multiply per *output row*, not one per weight. The block scale `s` comes out to the per-16-block level: 256 scalars per row instead of 4096. Codes `c` never come out (they are the weights). Per pair this takes the scalar dequant multiplies from ≈100.7 M (2 per weight) to ≈3.16 M, a 97 % cut; the tensor-core MACs and the bytes are unchanged.

```
LHS: h[r] == sum_{k=0}^{4095} x[k] * c[r,k] * s[r, k//16] * g
RHS: h[r] == g * sum_{b=0}^{255} s[r,b] * ( sum_{k=16*b}^{16*b+15} x[k] * c[r,k] )
```
```
LHS: y[i] == sum_{j=0}^{4095} inter[j] * c2[i,j] * s2[i, j//16] * g2
RHS: y[i] == g2 * sum_{b=0}^{255} s2[i,b] * ( sum_{j=16*b}^{16*b+15} inter[j] * c2[i,j] )
```

Both are **exact in real arithmetic** (only the summation order changes; in fp32 the reassociation costs ~1e-7 relative, and even that only if the compiler does not already do it).

Counts per (token, expert) pair:

| quantity | per-element (naive) | hoisted | saved |
|---|---|---|---|
| `s` multiplies, W13 | 8192×4096 = 33.55 M | 8192×256 = 2.10 M | 31.46 M |
| `s` multiplies, W2 | 4096×4096 = 16.78 M | 4096×256 = 1.05 M | 15.73 M |
| `g`,`g2` multiplies | 50.33 M | 12 288 (one per output) | 50.32 M |
| **total scalar mults** | **100.66 M** | **3.16 M** | **97.5 M (−97 %)** |
| tensor-core MACs | 50.33 M | 50.33 M | 0 |
| bytes | 28.3 MB | 28.3 MB | 0 |

Savings in µs: this is the one puzzle where the estimate could be large. If the current kernel really does `c*s*g` per weight in fp32, 100 M fp32 multiplies at a realistic 15–25 G-mult/s per SM-set for this mixed instruction stream is ~4–7 µs — comparable to the whole 6 µs weight stream. If (as any tuned W4A16 kernel does) it already applies `s` per block in the accumulator and folds `g` into the epilogue, the saving is already banked and the remaining win is 0 µs. **I have not confirmed which.** This is the cheapest thing to check first: look at whether the inner loop has a per-element scale index or a per-16 index.

Legality: hoisting a scale out of a sum, and choosing where to apply it, does not touch the stored weights at all — `prepare()` is untouched, so the "lossless repack only" rule is satisfied trivially. No FP8 matmul: the codes still go through the same 4-bit tensor-core path with the block scale applied to the fp32/fp16 accumulator. Fully CUDA-graph capturable (pure arithmetic).

---

## Puzzle 2

**Final answer:** `silu(g·a) ≠ g·silu(a)`, so no copy of `g` can leave step 2 on the gate side. But the *up*-branch copy factors out linearly: `inter = g·[v·silu(g·a)]`, and that outer `g` then merges with `g2` and dies in the norm (Puzzle 3). Net: `g` must be applied to the 4096 gate outputs (or folded into `x` before the MMA, same cost), and costs nothing anywhere else. `g2` is entirely free.

```
LHS: inter[j] == silu( sum_k x[k] W13[j,k] ) * sum_k x[k] W13[j+4096,k]
RHS: inter[j] == g * vh[j] * silu( g * ah[j] )
```
**Exact** in real arithmetic (it is just factoring `g` out of the two linear forms; the surviving `g` sits exactly where it was).

```
LHS: silu(g*a) == g * silu(a)
RHS: silu(g*a) == g * a / (1 + exp(-g*a))    # and g*silu(a) = g*a/(1+exp(-a))
```
**False, and not approximately true.** The relative error is `(1+e^{-a})/(1+e^{-ga}) - 1`, which is O(1) for `|g|` far from 1 and `|a|` ~ 1. Concretely it is not a rounding-level error, it changes the gate's saturation point; this is the one rewrite in the whole set that would be caught by the tolerance. So: `g` may be moved *to the input* of `silu` (that is where it already is), never past it.

```
LHS: out[t,i] += p * rmsnorm( (g*g2) * Y * (1+w), 1e-8 )
RHS: out[t,i] += p * rmsnorm( Y * (1+w), 1e-8/(g*g2)**2 )
```
**Exact** in real arithmetic (see Puzzle 3); fp32 differs by ~1e-7 relative.

Savings per pair: `g` currently must scale 8192 `h` values if applied after the MMA; the rewrite needs only the 4096 gate values, so **4096 multiplies saved per pair** (or all 8192 if `g` is folded into the already-scaled activation `x_g = g·x`, 4096 multiplies per pair that the MMA then does for free). `g2`: 4096 multiplies saved (it is no longer applied to `y` at all). Bytes: 0. Passes: 0. µs: < 0.1 — this is ALU work under a 6 µs memory shadow, so its real value is that it *removes* `g` and `g2` from the critical epilogue, which matters only combined with P3/P4.

Legality: pure algebraic reassociation of the kernel's epilogue; `prepare()` untouched; no FP8 matmul; graph-capturable. Caveat: folding `g` into `x` changes the fp32 rounding of the MMA input — still exact in real arithmetic, but do not then also claim bit-identity with the reference.

---

## Puzzle 3

**Final answer:** RMSNorm is scale-invariant: a factor `λ` on all of `y` cancels exactly, provided `ε` is rescaled to `ε/λ²`. So `g2` — and the `g` that escaped step 2 — disappear **entirely**, and `ε` is not invariant: it must be *substituted*, not dropped. With `λ = g·g2` per expert, `ε` becomes per-expert `10⁻⁸/(g_e g2_e)²`, which can be far from `10⁻⁸`, so dropping it is not safe a priori.

```
LHS: rmsnorm(lam*y, eps) == (lam*y) * rsqrt( mean((lam*y)**2) + eps )
RHS: rmsnorm(y, eps/lam**2) == y * rsqrt( mean(y**2) + eps/(lam**2) )
```
**Exact** for `λ > 0` in real arithmetic (both equal `y/ sqrt(mean(y²)+ε/λ²)`). fp32: relative difference ~1e-7 per element, because only the rsqrt argument's last bits move.

Derivation: `mean((λu)²) = λ² mean(u²)`, so `λu/sqrt(λ²m+ε) = u/sqrt(m + ε/λ²)`. The `λ` cancels because it is in the numerator and inside the sqrt's leading term; it survives *only* in the additive `ε`.

What this buys, per pair:
* `y` never gets multiplied by `g·g2` → 4096 multiplies saved (P2's `g2` and the outer `g`).
* The `1/sqrt(·)` still costs one rsqrt per pair; unchanged.
* Bytes: 0. Passes: 0. µs: ~0, but it removes an entire elementwise pass over the 16 KB row if that pass existed separately.

The honest caveat about `ε`: `ε` matters only when `mean(u²) ≲ ε`. If `g_e g2_e ~ 1e-3`, then `ε/λ² = 1e-8/1e-6 = 1e-2`, which is *not* negligible against a unit-mean-square row — the norm becomes visibly smoothed and dropping `ε` would be a real (and silent) error of order `ε/λ²`. Conversely if `λ ≳ 1`, `ε/λ² → 0` and `ε` can be dropped. **I do not know the magnitude of `g`, `g2`; this must be read off the checkpoint.** The exact substitution is always safe and costs one division per expert (256 total), which is free.

Legality: substitution of a scalar in the epilogue, no weight change, no FP8, graph-capturable. The per-expert `ε_e` is not a weight repack, so keep it out of `prepare()`; pass it as a 256-entry fp32 table or compute it in-kernel.

---

## Puzzle 4

**Final answer:** yes. `p` and `1/sqrt(·)` are both per-pair scalars, so they collapse into one `c_s`, and each output element then costs exactly one multiply. This saves 4096 multiplies per pair and one rounding.

```
LHS: out[t,i] += p * ( u[i] * rsqrt( mean(u**2) + eps ) )
RHS: c == p * rsqrt( mean(u**2) + eps );  out[t,i] += c * u[i]
```
**Exact** in real arithmetic (associativity of scalar multiplication). In fp32 it is *not* bit-identical: the reference rounds `u*rsqrt` and then `p*(·)` (2 roundings), the rewrite rounds `c` once per pair and then `c*u` (1 rounding per element plus 1 per pair) — so the rewrite is very slightly *more* accurate. Difference ~1e-7 relative.

Per-element multiply count in the tail, per pair:

| step | today | after P3+P4 | after P3+P4+P6 |
|---|---|---|---|
| `y·(1+w)` | 1 | 1 | 0 (fused into the W2 epilogue) |
| `·rsqrt` | 1 | 0 (folded into `c`) | 0 |
| `·p` | 1 | 1 | 1 |
| **per element** | **3** | **2** | **1** |
| per pair (4096 wide) | 12 288 | 8192 | 4096 |

Across a token's 8 experts you cannot merge further: `out[t,i] = Σ_s c_s u_s[i]` genuinely needs 8 distinct scalars, so 8 multiplies per output element per token is the floor unless two routing weights coincide. Bytes/passes: 0 saved directly, but see P5 — this is what lets the whole `Σu²` → `c_s` → `c_s u_s` chain live in registers instead of needing a second pass over `y`.

Legality: trivial, no weight interaction, graph-capturable. Note `c_s` depends on the *final* `Σu²`, so this rewrite is what makes the per-pair barrier of P5 affordable (you only need to hold `u_s` tiles in registers until `c_s` arrives, you never need to re-read and re-scale them).

---

## Puzzle 5

**Final answer:** yes, `Σu²` is a plain sum of per-tile partial sums and can be accumulated monotonically as tiles retire, so no tile ever waits for the whole grid. The earliest `out[t,i]` can be *finalized* is when the last W2 tile of the last of token `t`'s eight experts has contributed — but each pair's contribution can be *issued* much earlier, as soon as that pair's own `c_s` is known. The strong version: give each pair its own CTA, compute `ss_s` in registers, and the barrier and the whole S5 pass disappear.

```
LHS: ss_s == sum_{i=0}^{4095} u_s[i]**2
RHS: ss_s == sum_{tile=0}^{n-1} part[tile],   part[tile] == sum_{i in tile} u_s[i]**2
```
**Exact** in real arithmetic; fp32 accumulation order changes the result by ~`u·sqrt(n)` ≈ 1e-6 relative (and it is a *positive* sum, so no cancellation — this one is benign).

Three levels of "as early as possible":

1. **Grid barrier (today).** Nothing is written until *all* pairs are done. Tail = max over 8T pairs.
2. **Per-pair flag.** Each tile atomically adds `part[tile]` to `ss_s` and increments a counter on retirement. The tile that drives the counter to `n` (`n` = 4096/tile_width, e.g. 8–32) reads the final `ss_s`, computes `c_s = p·rsqrt(ss_s/4096+ε)`, and publishes it. The other tiles of that pair are still resident (persistent kernel) and spin on the flag — a few hundred ns in L2 — then multiply their register-resident `u` tile by `c_s` and `atomicAdd` into `out[t,:]`. Tail = max over pairs of (that pair's last tile + one flag round trip). Strictly better than (1) and it overlaps: pairs that finish early drain while late pairs still stream weights.
3. **Pair-per-CTA (best).** A pair's `y` row is only 4096 fp32 = 16 KB, and at T ≤ 8 there are ≤ 64 pairs for 132 CTAs, so each pair can own a CTA. `ss_s` is then a register sum — no atomics, no flag, no barrier, and the CTA writes `ŷ_s` (already scaled by `1+w`, P6) once, in one pass. This is the version that actually closes the hole.

Earliest write, precisely: for the pair-local accumulator `u_s`, all 4096 entries must exist, so `c_s` cannot exist before the pair's last tile. For the final `out[t,i]`, all eight `c_s` of token `t` must exist, so the earliest finalize is `max_{s∈t}(pair s complete)` — but that is a *per-token* dependency, not a per-grid one, and mechanism (3) makes even that cost nothing beyond the last expert's own MMA, because the eight contributions were already added unscaled-then-scaled in place. Warning: mechanism (2)/(3) with `atomicAdd` into `out` gives a *non-deterministic* summation order across experts (fp32 addition is not associative) — legal under the tolerance, but it means the kernel is no longer run-to-run reproducible, which is worth knowing before you debug it.

Savings: the S4 barrier + S5 pass. Bytes saved: the S5 re-read of `8T × 16 KB` = 128 KB (T=1) / 1 MB (T=8) of L2, plus the ŷ write if the combine is fused. Passes: 1 → 0. µs: the fixed 8.6 µs component is "barrier + S5, not measured, guess ≤ 2 µs", so the ceiling is ~1.5–2 µs and the realistic win is a good deal less.

Legality: atomics, spin flags and `mbarrier`/named barriers are all device-side and CUDA-graph capturable (no host sync, no dynamic parallelism). Nothing touches `prepare()`, no FP8. The one thing to avoid is a *host-side* wait on the counter.

---

## Puzzle 6

**Final answer:** no, `(1+w)` cannot go into `W2`: `W2` is contracted over `j` (the expert position) while `w` lives on `i` (the output position), so folding it in means scaling row `i` of `W2` — and `W2` is stored as 4-bit codes × block scales × global scale, which cannot absorb an arbitrary per-row fp32 factor without loss. The legal home is the **down-projection epilogue**: apply `(1+w)` where `y` leaves the accumulator, so `ŷ` is written once already weighted, and use `(1+w)²` in the `Σu²` accumulation. That does not reduce multiplies (still 4096/pair) but it removes a pass over the row and one 16 KB read per pair.

```
LHS: u[i] == ( sum_j inter[j] * W2[i,j] ) * (1 + w[i])
RHS: u[i] == fma( acc_y[i], v[i], acc_y[i] )   with v[i] == 1 + w[i]   # same value, same epilogue
```
**Exact** (it is the same expression, just placed in the accumulator's epilogue rather than a separate pass over `y`).

```
LHS: ss == sum_i ( y[i] * (1+w[i]) )**2
RHS: ss == sum_i v2[i] * y[i]**2,     v2[i] == (1+w[i])**2
```
**Exact** in real arithmetic; one multiply saved per element in the `ss` pass only if you also keep `y` unscaled — pick one of the two forms, not both.

Why every other home is barred:
* **Into `W2`** — wrong index (contraction is over `j`) *and* lossy in NVFP4. Illegal on both counts; the brief's rule is explicit.
* **Into the unpooler `U`** — `U` contracts over `i`, which looks tempting, but the RMSNorm sits *between* `u` and `U` and is not invariant to a diagonal (only to a global scalar). `rmsnorm(D u) ≠ D rmsnorm(u)`. Also `U` is stored 12-bit → lossy → illegal.
* **Into `p`** — `p` is a scalar per pair, `(1+w)` is a vector over `i`. No.
* **Into `x`/`inter`** — would require transposing the contraction. No.

What you *should* do with it: `v = 1+w` and `v² = (1+w)²` are 4096 fp32 values each (16 KB) that are identical for every token and every expert, so compute them once (host or a tiny prologue, 4096 ops total, not per pair) and keep them in shared memory / constant cache. Today they are plausibly re-fetched per pair from L2: 16 KB × 8T reads. Fusing into the epilogue means `ŷ` leaves the GEMM already weighted, so S5 never needs the separate `y⊙(1+w)` pass — that is the actual saving: **1 pass and 16 KB read per pair**, 0 multiplies.

Legality: applying a per-row vector in the GEMM epilogue is a kernel change only; `prepare()` still stores `W2` bit-identically. No FP8. Graph-capturable. (If you are willing to keep an *extra* fp32 copy of `diag(1+w)·W2` outside the 4-bit weights you could fold it — but that is a new tensor and a new 67 MB read per expert, which is absurd here.)

---

## Puzzle 7

Assumptions I am making explicit (change any of them and the numbers move): 128 unpooler CTAs, each owning 8 of the 1024 output positions → `U` slice = 8 × 4096 × 1.5 B = 48 KB, total `U` = 6.29 MB read once; `ŷ` is 4096 fp32 = 16 KB per pair; the MMA's `A` operand is bf16 = 8 KB per pair; every CTA reads the *whole* `K` extent of `A` (that is what makes `A` traffic scale with CTA count); L2 ≈ 10 TB/s, HBM 4.8 TB/s. `f` = `m @ U^T` where `m` is per-token, `U` is `[1024, 4096]`, so MMA rows = number of `A` rows = `T` (today/O7) or `8T` (E9), padded up to a multiple of 8.

**T = 1** (8 pairs):

| | U / CTA | A or ŷ / CTA | total bytes | MMA rows | launches | sync before GEMM |
|---|---|---|---|---|---|---|
| today | 48 KB | 8 KB (`m`, bf16) | 6.29 + 1.02 + 0.13 = **7.4 MB** | 8 (1 useful) | 2 | grid barrier S4 + kernel boundary |
| O7 (naive) | 48 + 128 KB ŷ | — | 6.29 + 16.0 + 0.13 = **22.5 MB** | 8 | 1 | per-token spin |
| O7-splitK | 48 KB `U[k-slice]` | 1 KB ŷ | 6.29 + 0.13 = **6.4 MB** | 8 | 1 | final atomic reduce |
| E9 | 48 KB | 64 KB (8 pairs × 8 KB) | 6.29 + 8.2 = **14.3 MB** | 8 | 1 | none (ss in epilogue) |

**T = 8** (64 pairs):

| | U / CTA | A or ŷ / CTA | total bytes | MMA rows | launches | sync |
|---|---|---|---|---|---|---|
| today | 48 KB | 64 KB (`m`, bf16) | 6.29 + 8.4 + 1.05 = **15.8 MB** | 8 (all useful) | 2 | grid barrier + boundary |
| O7 (naive) | 48 + 1024 KB ŷ | — | 6.29 + 128 + 1.05 = **135 MB** | 8 | 1 | per-token spin |
| O7-splitK | 49 KB | 8 KB ŷ | 6.29 + 1.05 = **7.4 MB** | 8 | 1 | final atomic reduce |
| E9 | 48 KB | 512 KB (64 × 8 KB) | 6.29 + 64 + 1.05 = **71 MB** | **64** | 1 | none |

Where the bytes come from: today's `m` is `T` rows re-read by all 128 CTAs (`128·T·8 KB`), which is why it is 1 MB at T=1 and 8.4 MB at T=8 — already the second-largest term in the baseline. O7-naive is `128 · 8T · 16 KB` because every CTA rebuilds the same `m` from the same `ŷ` rows: 16 MB / 128 MB. E9 is `128 · 8T · 8 KB` because every CTA re-reads the whole `A` operand: 8 MB / 64 MB, exactly 8× today's `A` traffic, plus at T=8 it does 8× the MMA rows.

Which is cheaper:

* **T = 1: E9 ≈ today in MMA work** (the M dimension is padded to 8 either way, so E9's 8 pair rows are *free* FLOPs — it uses the tile the hardware was already paying for), and it costs +7 MB of L2 (~0.7 µs at 10 TB/s) to delete the barrier and a launch. Marginal but plausibly positive. O7-naive is clearly the worst (22.5 MB for nothing). O7-splitK is the floor.
* **T = 8: today wins over both named variants** (15.8 vs 71 vs 135 MB). E9's 64 MB of `A` traffic ≈ 6.4 µs of L2 bandwidth — more than the entire 8.6 µs fixed cost — so at T=8 E9 is a clear loss. O7-naive at 135 MB is not a candidate at all.
* **The real winner at both T is O7-splitK**, i.e. split `K` instead of `N`: each CTA owns a `K`-slice of `m`, builds it locally from the `ŷ` slice it needs (1 KB / 8 KB), reads only `U[:, k-slice]` (48–49 KB), runs the MMA with `T` rows (8 padded), and `atomicAdd`s its partial `f` slice. Total traffic = 6.4 / 7.4 MB, i.e. essentially just the 6.3 MB of `U`, with 8 MMA rows and one launch. Cost: a final fp32 reduction of `T × 1024` (4–32 KB), and non-deterministic summation order across the 128 partials.

Is either worth ≤ +0.7 %? Given the measured 4.6 µs against a 1.31 µs floor, the unpooler is latency-bound, not bandwidth-bound, so *byte* differences of 1–8 MB (0.2–1.6 µs of HBM, less of L2) will mostly not show up. The only currency that converts is exposed latency: today has a grid barrier plus a full kernel drain (~≤2 µs by the brief's own guess); O7-splitK removes both and adds no traffic; E9 removes both but adds `A` traffic. So the honest ranking is **O7-splitK > E9 (T=1 only) > today > O7-naive (T=8)**. Expected gain: ≤1.5–2 µs on a fixed 8.6 µs, i.e. ≤ ~0.7 % of the dense bf16 part — exactly at the ceiling the brief quotes, which means it is at or below leaderboard noise. **Verdict: not worth doing unless the S4+S5 measurement comes back near 2 µs; measure the barrier first.** A cheap partial win with no risk is to store `m` as bf16 (halves 8.4 → 4.2 MB at T=8) and, at T=8, to use TMA multicast (Hopper thread-block clusters) so the `A` tile is fetched from L2 once per cluster instead of once per CTA — that divides E9's 64 MB by the cluster size (up to 16) and would make E9 competitive at T=8 too.

**Is E9 exact?** In real arithmetic, yes — `U(Σ_s c_s ŷ_s) = Σ_s c_s (U ŷ_s)` is linearity, no approximation. In floating point it is *not* bit-identical to today, but it is in the same rounding class: both feed bf16 into the MMA and accumulate in fp32. The difference is where the bf16 rounding happens. Today rounds the *already summed* `m` once (`u_bf16 = 2^-9 ≈ 2e-3` per element, but the errors are independent across `K = 4096`, so `f`'s relative error is ~`2e-3/√4096 ≈ 3e-5`). E9 rounds each `ŷ_s` before summing, so its error is ~`√(8T)` times larger (≈ 1e-4 at T=8) — still 300× inside the 3 % decode tolerance. One real caveat, which is the Puzzle 8 issue in disguise: E9's error scales with `Σ_s |c_s| ‖ŷ_s‖` rather than `‖m‖`, so if the routing weights ever cancel (`m` ≪ its parts) E9 degrades by that cancellation factor while today's does not. `ŷ` is post-norm (unit RMS) so `‖ŷ_s‖` is well-scaled and the routing weights are positive; not a practical concern, but it is the reason "same rounding class" is not the same as "identical answers".

---

## Puzzle 8

**Final answer:** with unit roundoff `u = 2⁻²⁴ = 5.96e-8` and `n = 8192` terms, `|Δ‖s₁‖²|/‖s₁‖² ≤ γₙ·κ` with `γₙ = nu/(1−nu) = 4.88e-4` (= 1.08e-5 for a √n split-K, 7.7e-7 for pairwise). `δρ/ρ ≤ ½ γₙ κ`, so 3 % in `ρ` needs `κ ≥ 0.06/γₙ` = **123** (naive sum), **5.6e3** (split-K), **7.8e4** (pairwise). `κ = (1+t)/(1−t)` with `t = 2|S_sn|·1{S_sn<0}/(S_ss+S_nn)`; `κ ≥ 1` always, `κ = 1` exactly whenever `S_sn ≥ 0`. Typical data give `κ ≈ 1.02` (3σ: 1.06), the 1 %-cancellation stress case gives `κ ≈ 200`. **3 % is not reachable** — it needs `t = 0.984`, i.e. a −0.984 correlation between `α⊙s` and `β⊙n`, which the data (positive mean direction in `s`, `α,β > 0`) do not produce.

Error bound. Each of the three sums is an `n`-term fp32 sum, so the standard model gives `|fl(Σx) − Σx| ≤ γₙ Σ|x|`, `γₙ = nu/(1−nu)`:

```
LHS: ss1_hat == S_ss + 2*S_sn + S_nn          # computed in fp32
RHS: |ss1_hat - ||s1||**2| <= gamma_n * (S_ss + 2*S_sn_abs + S_nn),  S_sn_abs == sum|alpha*beta*s*n|
```
**Exact bound** (worst case over rounding), with `S_sn_abs ≥ |S_sn|`. Since `S_sn_abs = Σ|αβsn| ≤ √(S_ss S_nn) ≤ (S_ss+S_nn)/2`, the tighter and more useful form is `|Δ| ≤ γₙ(√S_ss+√S_nn)² ≤ 2γₙ(S_ss+S_nn)`.

Then `ρ = sqrt(‖s₁‖²/8192 + ε)`:

```
LHS: drho/rho == 0.5 * (d||s1||**2 / ||s1||**2) * ( ||s1||**2/8192 ) / ( ||s1||**2/8192 + eps )
RHS: drho/rho <= 0.5 * gamma_n * kappa
```
**Exact** (first-order; the second-order term is `O((γκ)²)`, irrelevant). The `ε` in the denominator helps: with `‖s₁‖²/8192 ≈ 1` and `ε = 1e-5`, the damping factor is `1 − 1e-5`. If the norm ever collapsed to `‖s₁‖²/8192 ≪ ε`, `ρ` would be dominated by `ε` and the whole error would be suppressed — so the *dangerous* regime is the ordinary one, not the cancelled one.

`κ` bound from the facts:

```
LHS: kappa == (S_ss + 2*|S_sn| + S_nn) / (S_ss + 2*S_sn + S_nn)
RHS: kappa == (1 + t) / (1 - t),   t == 2*|S_sn| / (S_ss + S_nn)   when S_sn < 0
RHS: kappa == 1                                                    when S_sn >= 0
RHS: 1 <= kappa < infinity                                         always
```
**Exact** algebra (given `|S_sn| ≤ √(S_ss S_nn) ≤ (S_ss+S_nn)/2`, so `t ≤ 1`). Note `κ ≥ 1` and `κ = 1` is the *generic* case: the definition uses `|S_sn|`, so as soon as `S_sn ≥ 0` numerator and denominator are the same number. Cancellation is *only* possible through a negative `S_sn`, i.e. only when the stream and the normalized attention output are anti-aligned.

`κ` from the facts (estimates, error bars ~±20 %):
* `α²+β² = 1` per channel ⟹ `Σα² + Σβ² = 8192`. With `w ~ N(0,1)`, `E[β²] ≈ 0.29`, so `S_nn = Σβ²n² ≈ 8192 × 0.29 = 2380` (using `n`'s unit RMS) and `S_ss = Σα²s² ≈ 8192 × 0.71 = 5820` (a bit more, ~6400, in the outlier channels case, since `s` has `E[s²] ~ 1` with 1 % of channels ×10).
* `S_sn = Σα_cβ_c s_c n_c` is a signed sum with std `≈ √(Σα²β²) ≈ √(8192 × 0.17) ≈ 37` (times `σ_s ≈ 1`).
* So `t ≈ 2×37/8200 = 0.009` → `κ ≈ 1.02`. At 3σ, `t = 0.027` → `κ ≈ 1.06`.

For `κ = 123` you need `t = 0.984`, i.e. `|S_sn| = 0.492(S_ss+S_nn)` — with `S_ss ≈ S_nn` that is a **−0.98 correlation** between `α⊙s` and `β⊙n`, sustained across all 8192 channels to three digits. Given that `s` has a fixed mean direction of weight 0.7 (so `S_sn > 0`, if anything) and `n` is a normalized attention output, this is not something the data do; and the required equality `S_ss = S_nn` is itself a codimension-one coincidence. The provided stress test (1 % cancellation, `t = 0.99`, `κ ≈ 200`) sits right at the edge of the *worst-case* bound: `½ · 4.88e-4 · 200 = 4.9 %`, versus a measured 0.39 % — i.e. the measured value is 1/12 of the worst case and ~8× the iid statistical estimate (`½ · u√n · κ ≈ 0.05 %`), which is the usual signature of partially-correlated rounding. That calibration is reassuring: the bound is real but 12× pessimistic at `κ ≈ 200`, so the practical threshold for 3 % is `κ` in the thousands, not 123.

Verdict: **not reachable**, with a large margin. Cheap insurance if you ever want it: (a) accumulate the three sums pairwise or split-K (moves `γ` from 4.9e-4 to ~1e-5, a 45× margin gain), (b) do the final 3-term combination `S_ss + 2S_sn + S_nn` in fp64 — it is 3 doubles per token, truly free, and removes the last-mile cancellation entirely, (c) clamp `ρ ≥ √ε` so a pathological token cannot produce `0/0`.

---

## Claims

```
C1  | 1 | g and g2 factor out of the step-1/step-3 sums to one multiply per output row | exact
C2  | 1 | block scale s factors out to the per-16 level: 256 scalars per row, not 4096 | exact
C3  | 1 | per-pair scalar dequant mults 100.66M -> 3.16M (s 3.15M, g 12.3k) | estimate
C4  | 1 | tensor-core MACs and bytes unchanged; 0 us if already block-wise, ~4-7 us if per-element | estimate
C5  | 2 | inter[j] = g*vh[j]*silu(g*ah[j]): one g leaves step 2, one stays inside the sigmoid | exact
C6  | 2 | silu(g*a) == g*silu(a) is FALSE, with O(1) relative error, not a rounding error | false
C7  | 2 | g may be moved to the input of silu (fold into x: 4096 mults/pair) but never past it | exact
C8  | 2 | only the 4096 gate outputs need g; g2 and the up-branch g cost 0 extra multiplies | exact
C9  | 3 | rmsnorm(lam*y, eps) == rmsnorm(y, eps/lam**2) for lam > 0 | exact (real), ~1e-7 fp32
C10 | 3 | g*g2 disappears entirely; eps must be substituted to eps/(g*g2)**2, not dropped | exact
C11 | 3 | the substitution makes eps per-expert (256 values); magnitude of g,g2 unknown, must be read off | exact
C12 | 4 | out += (p*rsqrt(mean(u**2)+eps))*u: one multiply per output, 4096/pair saved | exact
C13 | 4 | tail cost per element 3 -> 2 -> 1 multiply (with (1+w) fused into the W2 epilogue) | estimate
C14 | 5 | ss_s == sum of per-tile partial sums; a monotone counter tells the owner it is final | exact
C15 | 5 | earliest final out[t,i] == last W2 tile of the last of token t's 8 experts | exact
C16 | 5 | one CTA per pair (16 KB row) makes ss_s a register sum: no barrier, no atomics, no S5 | exact
C17 | 5 | saves 8T*16 KB of L2 (128 KB / 1 MB) and <=2 us; atomics make the sum order non-deterministic | estimate
C18 | 6 | (1+w) cannot fold into W2: contraction is over j, w lives on i, and 4-bit cannot absorb it | exact
C19 | 6 | (1+w) fuses free into the W2 epilogue; ss uses (1+w)**2; saves 1 pass + 16 KB read per pair | exact
C20 | 6 | no other legal home: the RMSNorm sits between u and the unpooler's contraction over i | exact
C21 | 7 | T=1 totals: today 7.4 MB, E9 14.3 MB, O7-naive 22.5 MB, O7-splitK 6.4 MB | estimate
C22 | 7 | T=8 totals: today 15.8 MB, E9 71 MB, O7-naive 135 MB, O7-splitK 7.4 MB | estimate
C23 | 7 | MMA rows: today/O7 = 8 (T=1, 1 useful) and 8 (T=8); E9 = 8 (T=1) and 64 (T=8) | exact
C24 | 7 | today beats both named variants in bytes at T=1 and T=8; only O7-splitK is cheaper | estimate
C25 | 7 | E9 is exact in real arithmetic and in the same bf16-in/fp32-accumulate class (~1e-4 rel) | exact/estimate
C26 | 7 | E9's error scales with the P8 cancellation ratio, unlike today's single rounding of m | estimate
C27 | 7 | gain <= ~2 us of a fixed 8.6 us, i.e. <= +0.7%; measure the barrier before building it | estimate
C28 | 8 | |d||s1||**2|/||s1||**2 <= gamma_n*kappa; gamma_8192 = 4.88e-4, split-K 1.1e-5, pairwise 7.7e-7 | exact
C29 | 8 | drho/rho <= 0.5*gamma_n*kappa; 3% needs kappa = 0.06/gamma_n = 123 / 5.6e3 / 7.8e4 | exact
C30 | 8 | kappa == (1+t)/(1-t), t == 2|S_sn|/(S_ss+S_nn); kappa >= 1, kappa == 1 whenever S_sn >= 0 | exact
C31 | 8 | typical kappa ~ 1.02 (S_ss 5820, S_nn 2380, |S_sn| ~ 37); 3-sigma ~ 1.06 | estimate
C32 | 8 | 3% needs t = 0.984 i.e. -0.98 correlation of alpha*s with beta*n: not reachable | estimate
C33 | 8 | the 1%-cancellation stress case is kappa ~ 200, and the measured 0.39% is 1/12 of the worst-case bound | estimate
C34 | 8 | insurance: pairwise/split-K sums + fp64 for the 3-term combine (3 doubles/token, free) | exact
```

Uncertainty, stated plainly: (i) I have not seen the current kernel, so C3's "4–7 µs if naive" is a range, not a measurement; (ii) I do not know `g`, `g2`, which decides whether `ε` in C10/C11 is negligible or must be carried per-expert — that single number flips a rewrite from free to mandatory-fuss; (iii) all byte counts in Puzzle 7 rest on the 128-CTA / 8-rows-per-CTA partition and on every CTA re-reading the full `K` of `A`, which is what makes E9 expensive; (iv) the 8.6 µs fixed cost is quoted, not decomposed, so C17 and C27 are ceilings.
