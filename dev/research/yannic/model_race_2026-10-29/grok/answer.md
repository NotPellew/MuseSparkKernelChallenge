The rearrangements below are exact in real arithmetic. Nothing here was executed, so every floating-point gap is unmeasured and the only timings are arithmetic on the bandwidth figures in the brief.

## Puzzle 1

Global scale factors out of the whole sum. Block scale factors out of its group of 16 only. The 4-bit codes stay inside the inner product.

```
LHS: h[r] = sum_k x[k] * c[r,k] * s[r,b(k)] * g
RHS: h[r] = g * sum_b s[r,b] * sum_{k in b} x[k] * c[r,k]
```

```
LHS: y[i] = sum_j inter[j] * c2[i,j] * s2[i,b(j)] * g2
RHS: y[i] = g2 * sum_b s2[i,b] * sum_{j in b} inter[j] * c2[i,j]
```

Exact in real arithmetic. In fp32 this is a reassociation (scale applied after the sum, or after each block of 16). The size of that rounding gap is unmeasured. It is not a truncation of the formula.

`g` is shared by every row, so the single factor is 4096 multiplies on `x`, or 8192 on `h`. The smaller one is scaling `x`. Same choice for `g2` on `inter` or on `y` (4096 either way). `s` and `s2` remain one multiply per row per block.

Dequant multiplies per pair, counting `*s` and `*g` on every weight as the baseline:

| | multiplies |
|---|---|
| Baseline `c*s*g` on every weight | 2 × (33,554,432 + 16,777,216) = 100,663,296 |
| Factored | 8192×256 + 4096 + 4096×256 + 4096 = 3,153,920 |
| Saved | 97,509,376 |

The 50,331,648 code×activation multiply-adds stay. Bytes stay 28.3 MB per expert: every code and every block scale is still read. No pass is removed. At the brief's 4.8 TB/s the expert load is about 6 µs; I have no measurement of how many of those microseconds the dequant multiplies occupy. If the kernel already does block-scaled FP4 MMA, the `s` part of this saving is already spent and only `g` and `g2` are new (about 50.3×10^6 multiplies replaced by 8192).

Legal: runtime factoring of scales already stored per expert and per block. No change to packed weights, no FP8 matmul, fixed shape, so CUDA-