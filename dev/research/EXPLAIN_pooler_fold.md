# Why we can't fold the pooler into the expert weights

*Written 2026-10-27 for Yannic. Everything here comes from `problems/decode_layer/reference.py` and `problems/decode_layer/TASK.md`. Line numbers refer to those files.*

## 1. What the layer does after attention

Per token, with `HIDDEN = 8192`, `D_EXPERT = 4096` and 32 local experts:

```
h     = rms(stream1) * (1 + pre_ffn_norm)          # [T, 8192]   (reference.py:452)
p     = h @ pooler^T                                # [T, 4096]   pooler: BF16 [4096 x 8192] = 67 MB   (:464)
p     = rms(p) * (1 + pre_expert_norm)              # per-token RMS norm in the 4096-wide space   (:465)
for each of the token's selected local experts e:   # top-8 of 256 experts, usually 1-3 are on this GPU
    g = p @ dequant(W13_e)^T                        # W13_e: NVFP4 [8192 x 4096] = 18.9 MB   (:440)
    inter = silu(g[:4096]) * g[4096:]
    y = inter @ dequant(W2_e)^T                     # W2_e:  NVFP4 [4096 x 4096] =  9.4 MB   (:442)
    out += post_expert_norm(y) * routing_weight
f     = out @ unpooler^T                            # back to 8192   (sliced to 1/8 for T <= 8)   (:468-472)
```

`rms(x) = x * rsqrt(mean(x^2) + eps)` (:189).

Every token goes through two matrix products in a row: the pooler, then W13 of each of its experts. "Folding" would mean precomputing one combined matrix per expert, so the decode step does a single product:

```
W13'_e = W13_e @ pooler        # [8192 x 4096] @ [4096 x 8192]  ->  [8192 x 8192]
g      = h @ W13'_e^T          # one product instead of two
```

This would skip reading the 67 MB pooler on every call. Four things stop it.

## 2. Obstacle 1: the normalisation between them (a correction to what I wrote)

The RMS norm sits between the pooler and W13, and on its face it is nonlinear. In chat I gave it as the main reason. I need to correct that: on its own it does **not** block folding.

`rms(p) * (1 + pre_expert_norm)` is one per-token scalar `s = 1/sqrt(mean(p^2) + eps)` times a fixed per-column diagonal `D = diag(1 + pre_expert_norm)`. A scalar commutes with matrix products, so mathematically

```
p @ W13_e^T  =  s * (h @ (W13_e · D · pooler)^T)
```

The real catch is that **computing `s` needs the length of p.** You would have to compute `p = h @ pooler^T` anyway, which reads the 67 MB pooler and gives nothing back. Alternatively, you would need `p·p = h^T (pooler^T pooler) h` with an 8192 x 8192 Gram matrix, which is 134 MB in BF16. That is twice the size of the pooler. Either way, the pooler-sized read stays.

## 3. Obstacle 2: the folded matrices are far bigger than what they replace

| | per call at T = 1, about 3 local experts touched |
|---|---|
| **today** | pooler once (50.3 MB = 48 MiB in our lossless 12-bit format) + 3 × W13 (3 × 18.9 MB) ≈ **105 MB** |
| **folded** | 3 × W13'_e. Each one is 8192 × 8192 and can't stay 4-bit (see §4), so it is BF16: 3 × 134 MB ≈ **402 MB** |

Decode is limited by memory bandwidth, so reading about 4× more bytes makes it about 4× slower. The bank would also be 32 experts × 134 MB ≈ **4.3 GB**, against the 0.6 GB of 4-bit W13 we hold today.

Even at large T, where many experts are touched, the folded matrix per expert is 7× the bytes of the 4-bit W13. That is far more than the one shared pooler read it would remove.

## 4. Obstacle 3: the product can't be stored exactly in the allowed formats

- W13 is **NVFP4**: 4-bit E2M1 codes, an E4M3 scale per 16 values, and a global scale. The product of an NVFP4 matrix and a BF16 matrix is a generic real-valued matrix. Rounding it back to NVFP4 would change the numbers, so it is lossy.
- Keeping the product exact would need FP32, or at least BF16 with rounding error.

**TASK.md:102** says: *"Repack them in prepare(), and compress them losslessly if you like, but don't store them at a different precision: NVFP4 weights stay NVFP4 and BF16 weights stay BF16, or smaller, losslessly."* A BF16 or FP32 folded bank is a different, wider precision than the given 4-bit experts, so it is not allowed. A 4-bit folded bank would be lossy and would change the model's math, so it is not allowed either.

The same rule rules out the small version: folding just the diagonal `(1 + pre_expert_norm)` into W13's columns. Scaling the columns breaks NVFP4's shared per-16 block scale, so the result is not exactly representable. That multiply is nearly free at run time anyway, and it is already fused into our norm kernel.

## 5. Obstacle 4: spirit of the challenge

Even if one of these passed the tolerance check, the organisers say they read the top entries and rerun them on held-out data. Anything that changes the stored precision of the weights is on their explicit list of things to remove ("compute at lower precision than the rules allow"). Folding is not an upstreamable kernel speedup. It rewrites the model.

## 6. What we do exploit from the same structure

| idea | status |
|---|---|
| Unpooler: at T ≤ 8, compute only this GPU's 1/8 of the output columns (the reference itself does this, :468) | in our row |
| Pooler and other BF16 weights: losslessly re-encoded at 12 bits per value, so 25% fewer bytes; this is allowed ("or smaller, losslessly"). Next: ≈10.7–11 bits (prefix code or fixed 11-bit + outliers; being built) | in our row (pooler, qkv) |
| `o` projection and the batch-32 bucket also on the 12-bit format | being built (`o11b`) |
| Router: FP32 weights run as BF16 hi + lo with FP32 accumulation (explicitly allowed by TASK.md:102) | in our row |
| Router and pooler both read `h`: fuse them into one kernel | measured: at most about 0.5 µs, dropped |
| Experts: read only the 1–3 experts a token actually uses on this GPU; hot and cold experts take different paths | in our row |

## 7. One-line summary

Folding would save one 67 MB read, but it would cost about 4× more bytes per call. It needs a full-precision bank of about 4.3 GB, which the rules forbid. And it still has to compute the pooler output to get the normalisation scalar.

## 8. Follow-up (2026-10-27, from Yannic's pooler_folding_analysis_and_mathematical_workarounds.md)
- **Units:** the 12-bit pooler is 48 MiB = 50.3 MB (decimal); the comparison in §3 is unchanged (≈105 MB vs ≈400 MB).
- **Folding D backward into the pooler** is also impossible: `rms(p)` sits between the pooler and D, so scaling the pooler's rows changes mean(p²).
- **"Early exit when a token has no local expert" never fires on the judge's inputs:** the judge sets `local_start` to the 32-expert range that the routing sends the MOST pairs to (`case_fields`, reference.py: `local_start = LOCAL_EXPERTS * argmax(pairs)`). At T = 1 a token's 8 experts fall into at most 8 ranges, so the busiest range always holds ≥ 1 of them (pigeonhole). The uniform-routing 33.8% skip rate applies to real serving across 8 GPUs, not to this benchmark. Public forum notes agree: the MoE "nothing to check" path never fires under rank = busiest.
- **Sub-12-bit lossless (≈ 10.6–11 bits)** matches our own offline study (dev/research/ideas/OFFLINE_bf16_B5_B7_2026-10-27.md: code-plane entropy → ≈10.7 bits). It is being built now: an A/B of 12-bit vs a length-limited prefix code vs the fixed 11-bit + outlier format from this note, on the pooler at m = 1/8 first.
