# Model race brief: MoE rearranging puzzles (2026-10-29)

You are taking part in a math exercise. Work with pen and paper only (no tools needed). Answer **every** puzzle (1-8).
Rules for your answer:
1. Answer each puzzle under a heading `## Puzzle N`, with formulas.
2. State **every** proposed rewrite as an explicit identity, in a fenced block, as `LHS:` (reference order) and `RHS:` (your rewrite), in plain math/Python-like notation (e.g. `rmsnorm(g*y, 1e-8) == rmsnorm(y, 1e-8/g**2)`), and say whether you claim it is exact in real arithmetic or only approximately equal (and how big the error is).
3. Estimate the saving of each (multiplies, bytes, passes, µs) and say whether it is legal under: prepare() may only repack weights losslessly (folding (1+w) into W is illegal); no FP8 matmuls; CUDA-graph capturable.
4. End with a section `## Claims` listing each claim as one line: `C<n> | puzzle | identity or statement | exact/approx/estimate`.
5. Be honest about uncertainty. Don't invent measurements.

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

## 6. Tools (you cannot run them; this is only for context)

- CPU check of a rewrite (from the repo root):
  `.venv/bin/python dev/research/tools/rewrite_check.py --lhs "rmsnorm(alpha**2 * x, eps) * w" --rhs "rmsnorm(x, eps / alpha**4) * w" --var x=8x4096 --var w=4096 --var alpha=scalar:0.25:4 --var eps=const:1e-6`
- SymPy for symbolic checks; Desmos for plotting silu.

---

## 7. Real reference code (excerpts)

`problems/moe_w4a16/reference.py`:
```python
REL_L2_TOL = 1.5e-2   # whole output; per row 5x that
POST_NORM_EPS = 1e-8
def post_expert_norm(y, w):
    y = y.float() * (1.0 + w.float())
    return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)


def ref_kernel(data, weights):
    cfg = data["config"]
    x = data["hidden_states"].float()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    ids = data["topk_ids"].long()
    lo, hi = cfg["local_start"], cfg["local_start"] + cfg["local_count"]
    for e in torch.unique(ids).tolist():
        if not lo <= e < hi:
            continue
        tok, slot = (ids == e).nonzero(as_tuple=True)
        h = x[tok] @ dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).T
        inter = torch.nn.functional.silu(h[:, :D_EXPERT]) * h[:, D_EXPERT:]
        y = inter @ dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).T
        out.index_add_(0, tok, post_expert_norm(y, weights["post_norm_w"]) * data["topk_weights"][tok, slot].unsqueeze(1))
    return out.to(torch.bfloat16)


```

`problems/decode_layer/reference.py` (the decode layer that contains this MoE; tolerance there is 3%..15% rel L2, in practice 3%):
```python
RMS_EPS = 1e-5; POST_NORM_EPS = 1e-8; RESIDUAL_TEMPERATURE = 0.3; RESIDUAL_GATE_EPS = 1e-3
# gates: attn_residual_gate, ffn_residual_gate = 0.3 * randn(8192) in bf16
# _rms(v, eps=RMS_EPS) = v * rsqrt(mean(v^2) + eps)
def residual_coefficients(gate):
    """MuseSpark1xNormPreservingResidualConnection: new = alpha * stream + beta * branch."""
    w = gate.float() / RESIDUAL_TEMPERATURE
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=RESIDUAL_GATE_EPS))
    return alpha, beta


def ref_front(data, weights, query_dtype=torch.bfloat16):
    """Everything up to the router: the attention, its residual boundary and the router's
    scores (the routing itself is checked against these)."""
    o, k_new, v_new = _attention(data, data["attn_input"].float(), weights, query_dtype)
    a = o @ weights["o"].float().T  # the all-reduce: identity
    alpha1, beta1 = residual_coefficients(weights["attn_residual_gate"])
    stream1 = alpha1 * data["stream"].float() + beta1 * _rms(a, POST_NORM_EPS)
    h = _rms(stream1) * (1.0 + weights["pre_ffn_norm"].float())
    scores, biased = route(h, weights)
    return {"stream1": stream1, "h": h, "scores": scores, "biased": biased, "k_new": k_new, "v_new": v_new,
            "local_start": int(data["local_start"])}


def ref_back(front, weights, ids):
    """The MoE block and the FFN boundary, with the given experts per token."""
    picked = front["scores"].gather(1, ids.long())
    topk_weights = picked / (picked.sum(-1, keepdim=True) + ROUTE_EPS) * ROUTE_SCALE
    p = front["h"] @ weights["pooler"].float().T
    p = _rms(p) * (1.0 + weights["pre_expert_norm"].float())
    local = (ids.long() - front["local_start"]) % N_EXPERTS  # this GPU's experts are 0-31 here
    moe = _experts(p, local, topk_weights, weights)  # the all-reduce: identity
    if len(moe) <= SLICED_MAX_TOKENS:
        f = torch.zeros_like(front["stream1"])
        f[:, :UNPOOL_SLICE] = moe @ weights["unpooler"][:UNPOOL_SLICE].float().T  # the all-gather: identity
    else:
        f = moe @ weights["unpooler"].float().T
    f = f * (1.0 + weights["post_ffn_norm"].float())
    alpha2, beta2 = residual_coefficients(weights["ffn_residual_gate"])
    stream2 = alpha2 * front["stream1"] + beta2 * _rms(f, POST_NORM_EPS)
    hidden = _rms(stream2) * (1.0 + weights["next_pre_attn_norm"].float())
    return hidden.to(torch.bfloat16), stream2


```

---

## 8. Two open problems (from the rewrite catalog, 2026-10-29)

### Puzzle 7: where should the MoE combine go? (O7 prologue vs E9 epilogue)

Decode layer, T tokens (T = 1 and T = 8 matter), 8 routed (token, expert) pairs per token, so up to $8T$ pair rows (fewer are local to this GPU on ep8; assume up to $8T$ for the worst case).
Today the MoE kernel (132 persistent CTAs, one launch) ends with: S4 = grid barrier (all $\hat y$ rows done), then S5 = final pass
$$ss_s=\sum_i \hat y_s[i]^2,\qquad m[t]=\sum_{s\in t} \underbrace{\frac{wts_s}{\sqrt{ss_s/4096+10^{-8}}}}_{c_s}\,\hat y_s,\qquad \hat y_s = y_s\odot(1+w_{post})$$
reading about pairs × 16 KB ($\hat y$ is fp32, 4096 wide) from L2. Then a separate unpooler kernel computes $f = m\,U^T$ with $U$ = rows 0..1023 of the unpooler at $T\le 8$ ([1024, 4096], stored 12-bit = 1.5 B/value, 6.3 MB, floor 1.31 µs at 4.8 TB/s, measured 4.6 µs). The MoE kernel fits $t \approx 8.6\,\mu s + \text{bytes}/4.08\,\text{TB/s}$; the 8.6 µs fixed part includes the barrier + S5, but how much is not measured (guess ≤ 2 µs). Every 0.5 µs of fixed cost ≈ 6% of the bf16 dense part's score; the whole O7 idea is estimated at ≤ +0.7% of total score. Tensor-core MMA pads rows to multiples of 8 (so 1..8 rows cost the same).

* **O7 (prologue):** delete S4+S5. Each unpooler CTA (assume ~128 CTAs, each owns ~8 output rows of the 1024) first builds $m[t]$ itself from the $\hat y_s$ rows (L2) and $ss_s$ (accumulated with atomics in the MoE kernel), then runs its GEMM on T rows. The kernel boundary replaces the grid barrier.
* **E9 (epilogue):** use linearity $U(\sum_s c_s \hat y_s) = \sum_s c_s (U\hat y_s)$. The unpooler runs its GEMM on all $8T$ pair rows $\hat y_s$ directly and applies $c_s$ and the per-token sum only in its epilogue, so $ss_s$ is needed only at the very end (it can still be finishing while the GEMM streams U).

Question: count, for T = 1 and T = 8, the bytes read per CTA and in total (U bytes, $\hat y$ bytes, ss), the MMA rows, and the launches/barriers for: today, O7, E9. Which is cheaper at T = 1 and at T = 8? Is either worth doing for ≤ +0.7%? Is E9 exact (same rounding class) — note $\hat y$ would be fed as bf16 to the MMA in both variants.

### Puzzle 8: an error bound for the O1 cancellation

O1 (already in the kernel) computes $\|s_1\|^2$ for $s_1 = \alpha\odot s + \beta\odot n$ (with $n = a/\rho_8(a)$, unit RMS) not directly but from three per-token sums accumulated in fp32 while K streams:
$$\|s_1\|^2 = \underbrace{\sum_c \alpha_c^2 s_c^2}_{S_{ss}} + 2\underbrace{\sum_c \alpha_c\beta_c s_c n_c}_{S_{sn}} + \underbrace{\sum_c \beta_c^2 n_c^2}_{S_{nn}}\qquad (c = 0..8191)$$
Then $\rho_5(s_1)=\sqrt{\|s_1\|^2/8192 + 10^{-5}}$ scales the pooler/router outputs.
Facts (CPU-measured from the reference's distribution, three seeds):
* $w = g/0.3 \sim N(0,1)$ over 8192 channels, observed $|w|\le 4.2$.
* $\beta=\sigma(w)\in[0.015, 0.984]$, $\alpha=\sqrt{\sigma(-w)(1+\beta)}\in[0.18, 0.9999]$, ratio $\alpha/\beta\in[0.18, 67]$.
* $\alpha_c^2+\beta_c^2 = 1$ for every channel (to 2e-7; the 1e-3 clamp never binds, it would need $w > 7.6$).
* $s$ (fp32 stream) has a fixed mean direction of weight 0.7 plus rank-4 shared structure plus noise, per-channel scale ~1 (1% of channels ×10 in the "outliers" case); $n$ has RMS exactly 1.
* CPU stress test E19b: if $s_1$ cancels to 1% of its parts, $\rho(s_1)$ is off by 0.39% in fp32 vs the 3% decode tolerance. The real data don't cancel like that.

Question: give a rigorous bound on the relative error of $\|s_1\|^2$ computed via $S_{ss}+2S_{sn}+S_{nn}$ in fp32 (unit roundoff $u = 2^{-24}$, sums of 8192 terms, possibly split-K partial sums) in terms of a condition number $\kappa = (S_{ss}+2|S_{sn}|+S_{nn})/\|s_1\|^2$, and then bound $\kappa$ (or argue its typical size) from the facts above. What would $\kappa$ have to be for the error in $\rho(s_1)$ to reach 3%? Is that reachable?

---

## Round-2 output rules (in addition to rules 1-5 above)
- Answer strictly in order, Puzzle 1, 2, ..., 8, then `## Claims`.
- For each puzzle, start with a short **Final answer:** (2-6 lines: the identity / number / verdict), then elaborate.
- Work puzzle by puzzle: do not do one long planning pass over all eight puzzles before writing. If you run out of time, earlier puzzles must already be complete.
- You have about 30 minutes in total. Do not use any tools; just write the answer.
