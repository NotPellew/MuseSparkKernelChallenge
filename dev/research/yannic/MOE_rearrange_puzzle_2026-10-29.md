# MoE rearranging puzzle (muse_moe_w4a16)

Source: `problems/moe_w4a16/reference.py`. Goal: rearrange the math so the GPU does fewer multiplies or less waiting, with **exactly** the same answer (or within the judge's tolerance: relative L2 error ≤ 1.5e-2 overall, ≤ 7.5e-2 per row).

Status: derivations only. Nothing below has been CPU-checked yet, and I haven't yet confirmed what the current kernel already does.

---

## 1. The shapes and numbers

| thing | value |
|---|---|
| hidden width (input and output) | 4096 |
| expert width | 4096 |
| experts | 256 total; "ep8" GPU holds 32, "full" holds 256 |
| experts per token | 8 |
| weight format | NVFP4: 4-bit code × block scale (1 per 16 weights, fp8) × global scale (1 per expert, fp32) |
| 4-bit code values | ±{0, 0.5, 1, 1.5, 2, 3, 4, 6} |

Bytes per expert:

| piece | size | bytes |
|---|---|---|
| W13 codes | 8192 × 4096 × ½ byte | 16,777,216 |
| W13 block scales | 8192 × 256 × 1 byte | 2,097,152 |
| W2 codes | 4096 × 4096 × ½ byte | 8,388,608 |
| W2 block scales | 4096 × 256 × 1 byte | 1,048,576 |
| **total** | | **28,311,552 (≈ 28.3 MB)** |

Work per (token, expert) pair:

| | multiply-adds |
|---|---|
| W13 | 8192 × 4096 = 33,554,432 |
| W2 | 4096 × 4096 = 16,777,216 |
| total | 50,331,648 |

At batch 1 on ep8 the busiest GPU gets about 1 route, so it reads about 1 expert (28.3 MB). At H200's nominal ~4.8 TB/s that's roughly 6 µs just to stream the weights. That's why we're limited by bandwidth: the math is cheap, and the bytes and the waiting are what cost time.

---

## 2. The formulas

For one token $t$ and one expert $e$. Indices: $k$ = input position (0..4095), $b$ = block of 16 positions (0..255), $r$ = W13 row (0..8191), $j$ = expert position (0..4095), $i$ = output position (0..4095).

Weights:
$$W_{13}[r,k] = c[r,k]\cdot s[r,b(k)]\cdot g \qquad W_2[i,j] = c_2[i,j]\cdot s_2[i,b(j)]\cdot g_2$$

Step 1, up-projection:
$$h[r] = \sum_{k=0}^{4095} x[k]\,W_{13}[r,k]$$

Step 2, gated activation (first half is "gate" $a$, second half is "up" $u$):
$$a[j]=h[j],\quad v[j]=h[j+4096],\qquad \text{inter}[j] = \mathrm{silu}(a[j])\cdot v[j], \qquad \mathrm{silu}(z)=\frac{z}{1+e^{-z}}$$

Step 3, down-projection:
$$y[i] = \sum_{j=0}^{4095} \text{inter}[j]\,W_2[i,j]$$

Step 4, norm weight:
$$u[i] = y[i]\,(1+w[i])$$

Step 5, RMSNorm with $\epsilon = 10^{-8}$:
$$n[i] = \frac{u[i]}{\sqrt{\frac{1}{4096}\sum_{i'} u[i']^2 + \epsilon}}$$

Step 6, weighted combine:
$$\text{out}[t,i] \mathrel{+}= p_{t,e}\cdot n[i]$$

---

## 3. What each value changes with

| value | meaning | changes with | how many |
|---|---|---|---|
| $c, c_2$ | 4-bit code | every weight | 50.3 M per expert |
| $s, s_2$ | block scale | every 16 weights in a row | 3.1 M per expert |
| $g, g_2$ | global scale | expert only | 2 per expert |
| $x$ | input | token, $k$ | 4096 per token |
| $w$ | norm weight | $i$ only (same for all tokens and experts) | 4096 |
| $p$ | routing weight | (token, expert) | 1 per pair |
| $\epsilon$ | eps | never | 1 |

---

## 4. Your puzzles

1. Which scales can come out of the sums in steps 1 and 3? How many multiplies does that save per pair?
2. $\mathrm{silu}$ is not linear. Which copies of $g$ can still be moved past step 2, and which can't?
3. Step 5 is an RMSNorm. What happens to a constant factor that multiplies all of $y$? Can $g_2$ (and anything else) disappear entirely? What happens to $\epsilon$?
4. $p$ is one number per pair. Can you merge it with the $\frac{1}{\sqrt{\dots}}$ of step 5 so that each output gets only one multiply?
5. Step 5 needs $\sum_i u[i]^2$ over all 4096 outputs before any output can be finished. The GPU computes $y$ in tiles of a few hundred outputs, in parallel, so this is the "tail + barrier" hole we're trying to close. Can $\sum u^2$ be built up piece by piece as tiles finish? What is the earliest moment any $\text{out}[t,i]$ can be written?
6. Bonus: $(1+w[i])$ is the same for every token and expert. Folding it into $W_2$ is not allowed (it would change the stored weights lossily). Is there another place it could go?

---

## 5. Answers (folded)

> [!tip]- Answer 1: scales out of the sums
> $g$ is constant over the whole sum: $h[r] = g\sum_b s[r,b]\sum_{k\in b} c[r,k]\,x[k]$.
> So the multiplies drop from one per weight (50.3 M) to one per block (3.1 M), plus one $g$ per output (12,288). That's 16× fewer scale multiplies.
> Caveat: tensor cores want the weights already scaled, so on the GPU this is a trade-off rather than a free win. I still need to check what our kernel does.

> [!tip]- Answer 2: silu
> $\text{inter}[j] = \mathrm{silu}(g\,a'[j])\cdot g\,v'[j] = g\cdot \mathrm{silu}(g\,a'[j])\cdot v'[j]$.
> The $g$ on the "up" half is linear and moves out. The gate-half $g$ partly escapes too (found by Sonnet in the model race): since $\mathrm{silu}(z)=z\,\sigma(z)$,
> $\mathrm{silu}(g\,a')\cdot g\,v' = g^2\cdot a'\,v'\,\sigma(g\,a')$, so $g$ is only stuck as the scale inside $\sigma$.
> Combined with puzzle 3, the whole factor $G=g^2 g_2$ moves into the norm as $\epsilon/G^2$. Exact, but it saves no bytes.

> [!tip]- Answer 3: the norm eats constant factors
> For any constant $\lambda > 0$: $\mathrm{RMSNorm}(\lambda u, \epsilon) = \mathrm{RMSNorm}(u, \epsilon/\lambda^2)$, which is the eps trick.
> $y = g\cdot g_2\cdot y'$, so both the up-side $g$ and $g_2$ disappear, as long as $\epsilon$ becomes $\epsilon/(g\,g_2)^2$. With $\epsilon = 10^{-8}$ this is almost never visible, but the adjusted version is exact.

> [!tip]- Answer 4: one multiply per output
> $\text{out}[i] \mathrel{+}= \underbrace{\frac{p}{\sqrt{\text{mean}(u^2)+\epsilon}}}_{\text{one scalar per pair}}\cdot u[i]$.
> Compute the scalar once, then do 4096 multiplies.

> [!tip]- Answer 5: the barrier
> $\sum u^2$ is a plain sum, so each tile can add its partial sum as it finishes, in any order. But no $\text{out}[i]$ can be final until the last tile has added its part.
> The way around waiting: let the tiles that finish early start the next work (the next expert's W2, or the combine of the previous pair), so the GPU never sits idle at the barrier. That's what "overlap tail + combine with W2" means.

> [!tip]- Answer 6: (1+w)
> It has to multiply $y$ before the sum of squares, so it stays per output. It can be fused into the same pass that does step 6: $\text{out}[i] \mathrel{+}= \text{scalar}\cdot y[i]\cdot(1+w[i])$, plus $\sum (y(1+w))^2$ for the norm. There's no saving in bytes, only in passes.

---

## 6. Tools

- CPU check of a rewrite (from the repo root):
  `.venv/bin/python dev/research/tools/rewrite_check.py --lhs "rmsnorm(alpha**2 * x, eps) * w" --rhs "rmsnorm(x, eps / alpha**4) * w" --var x=8x4096 --var w=4096 --var alpha=scalar:0.25:4 --var eps=const:1e-6`
- SymPy for symbolic checks; Desmos for plotting silu.
