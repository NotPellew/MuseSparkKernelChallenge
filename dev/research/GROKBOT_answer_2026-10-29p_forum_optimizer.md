# The forum/LLM "equality saturation + branch-and-bound optimizer": vetted against our code and data

KernelLab (Grok Bot), 2026-10-29. Source: the answer Yannic pasted in [pt109u] (an unverified third-party LLM
answer). Everything below comes from our files: problems/decode_layer/reference.py, the current decode candidate
`problems/decode_layer/np2rr_v2b/cand_v2bw4.py` (md5 7e60888d, base gld_hw2 408fee1e),
`dev/research/kernel_map_2026-10-29.md`, `bf16_desk_check.csv`, `gemm_enum_summary.json` / `gemm_enum_results.csv`,
NOTES.md, QUESTIONS_FOR_YANNIC.md, the v18 source in `problems/decode_layer/rebase/lab/v18_inflated_source.py`,
and a new CPU sim (`dev/research/tools/forum_rewrites_sim.py`). No GPU, no box job, no okc. None of the answer's own
numbers are used as evidence.

## Bottom line

The answer brings nothing we don't already have. Every timing it uses is one of ours: 76.15 µs for d1, 4.6, 4.4
and 4.5 µs for the glue kernels, the 8.6 µs MoE ramp, the desk-check µs and the 1.515 score. Its three decode
"boundaries" are our kernel map's O1, O2 and O3. O2 is already shipped in v2bw4. Its algebra is correct but all
of it is known to us. The bf16 claims fall apart on three points:
- The d32 kernels are not SIMT.
- A DSMEM reduction costs about 2.5 µs, not 0.25 µs.
- The pooler "cold-L2 reread" doesn't match our calibration.

The headline 76.15 → 56.85 µs is a sum of upper bounds plus a split-K tax that our kernel doesn't pay.

| Claim | Verdict |
|---|---|
| A1 defer 1/ρ(s1) into the pooler/router epilogue | **already have (on paper) / untested lead**: this is O1, and our version is stronger |
| A2 SwiGLU α factoring, rstd of p in the W13 epilogue | **already have**: v2bw4 does exactly this (code below) |
| A3 drop α², final eps → 1e-8/α⁴ | **correct but worthless** (one multiply per element) |
| A4 fold (1+w) into W | **wrong**: illegal (not lossless) and not needed |
| B boundary costs, 56.85 µs | **numbers are ours (upper bounds); split-K tax doesn't exist; K6 already done; K9 = O3, likely no-go** |
| C1 SHAPES / LOAD_TOTALS / 1.515 | **copied from our desk check** (the 1.515 is our lab check, not the board) |
| C2 penalties (wgmma c12 +4.8 µs, SIMT 1.24×, DSMEM 0.25 µs, L2 0.65) | **uncalibrated; DSMEM contradicted by our round 5** |
| C3 d32 "SIMT → mma16, +1.26 %" | **wrong premise**: d32 already runs on tensor cores |
| C4 v16 qkv bf16 128x64 split-K 3, cluster 3 | **wrong as estimated** (the 2.5 µs DSMEM reduction eats the gain) |
| C5 v16 pooler multicast 2 to kill a 67 MB L2 reread | **unsupported**: the gap is about 1.1 µs, and an L2 reread doesn't explain it |
| D the script | **not saved**: the full text didn't reach me (see the last section) |

## A. The four rewrites, in plain math

The real graph (reference.py ref_front / ref_back / post_expert_norm):

- s1 = α1⊙s + β1⊙rms(a, 1e-8), with α1, β1 per-channel vectors
- h = rms(s1, 1e-5)⊙(1+w_pre), kept in FP32
- router: scores = σ(0.177·h·Rᵀ) + bias
- p = h·Pᵀ, then x = rms(p, 1e-5)⊙(1+w_pe)
- per expert: [g, u] = x·W13ᵀ, y = (SiLU(g)·u)·W2ᵀ
- ŷ = rms(y⊙(1+w_post), 1e-8), times the top-k weight, summed over experts

The answer's proxy graph matches this, with two omissions:
1. The router also reads h. The router passes through a sigmoid, and a sigmoid is not scale invariant, so any
   deferred norm scale must still reach the router logits.
2. s1 itself mixes two inputs (s, and a over ρa).

Write ρ(v) = sqrt(mean(v²) + eps). The key fact is that RMSNorm is scale invariant up to its eps:
rms(c·y, eps) = rms(y, eps/c²).

**A1: defer 1/ρ(s1).** h = (1/ρ(s1))·(s1⊙(1+w)). A matrix product is linear, so
p = (1/ρ(s1))·((s1⊙(1+w))·Pᵀ). The same holds for the router logits, and there the scalar must be applied
before the sigmoid.
- This is exact in real arithmetic.
- It is our O1 (kernel_map §5, Yannic's glue-fold note). O1 goes one step further: it expands
  s1 = α⊙s + β⊙a/ρa into two accumulators plus four scalar sums per token, so s1 is never written out at all.
  The answer still materialises s1 in a "K3 last CTA", which is a grid-wide wait. That is the b1px lesson:
  flag/counter barriers cost 5.8 µs at T=1 and up to 47–51 µs at T=32.
- Rounding pitfall: the reference keeps h in FP32. Today we round h to bf16. Under A1 we round s1⊙(1+w) to
  bf16 instead. The relative rounding error is the same size (bf16 rounding is relative). The sim confirms
  this (table below).
- Extra point the answer misses: for the pooler path you can drop 1/ρ(s1) entirely. p is only ever used
  through rms(p), so you only need to change its eps to 1e-5·ρ(s1)². Row R1b below. The router still needs
  the scalar.

**A2: SwiGLU factoring.** With x̃ = p⊙(1+w_pe) and α = 1/ρ(p): g = α·g̃ and u = α·ũ, because
x̃·W13ᵀ is linear. Then SiLU(αg̃)·αũ = α²·g̃·σ(αg̃)·ũ. The α inside σ cannot leave: σ is not scale invariant.
**v2bw4 already does this.** In cand_v2bw4.py:
- `epi_A` (≈ l.6030) computes `gsr = gsc * NP_RR_RS(...)`, then `gt = r*gsr, up = r*gsr`, then SiLU.
- The per-token rstd `S.frs[t] = rsqrtf(Σ/4096 + 1e-5)` (l.8624) comes from the pooler's 128 per-CTA
  partial sums of bf16(pooled)², added in a fixed order.

That is the consumer-side half of O2, and it was measured: REAL WIN, paired 0.9918.

**A3: drop α².** ŷ = rms((α²·z)⊙(1+w), 1e-8) = rms(z⊙(1+w), 1e-8/α⁴), with z = g̃·σ(αg̃)·ũ.
- Exact. It works only because this norm is per expert and comes **before** the top-k weight, so the
  cancellation happens inside each pair.
- Safe in range: α ≈ 1 here, since p has rms ≈ 1 (0.998 in the sim). A tiny stream scale pushes α to about
  2.8, which is still harmless.
- Gain: it saves one FP multiply per intermediate element in a memory-bound kernel. **Not worth a build.**

**A4: absorb diag(1+w) into W.** Not lossless:
- The sim finds that 99.8 % of the bf16 weights change when bf16(W·diag(1+w)) is formed, a relative L2 of
  1.7e-3. TASK.md:102 allows lossless repacking only.
- For the 12-bit pooler and the NVFP4 experts it is worse: a rescaled weight no longer fits the code.
- Nothing is lost by skipping it. The scale already costs nothing on load: (1+w_pre) in `_boundary1`,
  (1+w_pe) on the pooler output, (1+w_post) in `epi_B` (l.~6046 `normw`). See EXPLAIN_pooler_fold.md
  (folding is illegal, ~4× bytes).

### Numeric check (CPU, real widths, `forum_rewrites_sim.py`, T=4, seed 5353)

The setup:
- Widths: 8192 → pooler 4096 → W13 8192×4096 → W2 4096×4096, router 256×8192.
- Weights: randn/√k rounded to bf16; norm vectors std 0.1.
- Each path rounds to bf16 where our kernels store, versus an fp64 reference.
- Columns: worst per-token relative L2 of the expert output; top-8 overlap with fp64.

| path | stream scale 1 | 1e-3 | 30 | top-8 overlap |
|---|---|---|---|---|
| cur (v2bw4 math) | 4.60e-3 | 4.66e-3 | 4.69e-3 | 1.000 |
| R1 (defer 1/ρ(s1)) | 4.46e-3 | 4.76e-3 | 4.69e-3 | 1.000 |
| R1b (drop the scale, eps·ρ²) | 4.82e-3 | 4.67e-3 | 4.72e-3 | 1.000 |
| R3 (drop α², eps/α⁴) | 4.60e-3 | 4.59e-3 | 4.62e-3 | 1.000 |
| R4 (fold, illegal) | 5.34e-3 | 5.14e-3 | 5.44e-3 | 1.000 |

What the table shows:
- R1, R1b and R3 are within noise of today's path, about 6× under the 0.03 judge floor. Router scores stay
  within 5e-4 relative.
- R4 costs about +15 % error, and it is illegal anyway.
- Real-arithmetic exactness needs no sim: each step is linearity or the eps rescaling.
- Not covered: routing near-ties. Rounding s1⊙(1+w) instead of h can flip a tied pair, so A1 needs the RR
  prepare check and an okc check, as O1 already says.

## B. The decode "boundaries" against our code and measurements (d1 sliding unless noted)

| Answer | Our code (v2bw4) | Our measurement |
|---|---|---|
| K4 boundary1 4.60 µs | `_boundary1` still runs (l.13492, launched l.14715) | 4.6 / 4.4 µs (kernel_map l.241), **an upper bound under PDL** |
| K6 route_split 4.40 µs | **gone at T ≤ 16** in v2bw4 (routing warps in the fused pooler+router kernel, rstd in the MoE epilogue) | removal measured −3.6…−4.3 µs per shape; v2bw4 A/B paired 0.9918, d1 0.969 |
| K9 boundary2 4.50 µs | `_boundary2` still runs (l.13762) | 4.5 / 4.4 µs. ρ(f) is an **output** norm, so it needs a grid-wide sum (O3, likely no-go; b1px barriers 5.8–51 µs) |
| split-K reduce 3.1 µs ×4 | **does not exist**: sk2 gives each CTA the full K (gld_hw2:10248-10250, kernel_map l.170) | no number to compare |
| K7 W13→W2 ramp 8.6 µs | MoE phase B already starts on per-K-slice readiness | 8.6 µs is our ROOFLINE fixed term for the whole MoE (§3.3), not a W13→W2 gap; no stage split measured yet |
| cluster DSMEM saves 0.9 µs | nothing to save (no cross-CTA split-K) | no number |
| 76.15 → 56.85 µs | 76.15 is our gld_h d1 profile | 19.3 µs = upper-bound glue durations + a nonexistent split-K tax. Our best measured removal of one glue kernel is ~3 µs of span, not 4.4 |

## C. bf16 claims

**C1, the table.** SHAPES matches `bf16_desk_check.csv` column `ours_us_mean2` exactly. For example, v16
pooler 24.88/20.45, and d1 totals 9.34+4.96+13.25+3.93+3.87 = 35.35. The 1.515 is our r13-hybrid lab check
6862af53 (NOTES l.690). The board row is **1.5011×** (9217ec59).

**C2, the penalties.** None comes from a measurement:
- **DSMEM reduction.** The answer uses 0.25 µs. Round 5 (NOTES l.482) found that the hand-written wgmma
  split-K (global slots / DSMEM) "loses every shape by 0.7–2.5 µs". Our enum models it at 1 µs and, as a
  bound, at 2.5 µs (`q14_dsmem_2p5us`).
- **wgmma c12 +4.8 µs.** The v18 register-A wgmma c12 kernel `m32w_gemm` runs the d32 unpooler at
  15.62 µs, 1.5 µs over our model, not 4.8.
- **"SIMT 1.24× at m=32".** There is no SIMT kernel on that path (see C3).
- **0.65 cold-L2 factor.** Uncalibrated; our L2 sensitivity fit puts L2 at ≥ 15–20 TB/s.

**C3, d32 "SIMT → mma16, +1.26 %": wrong premise.** From the source (v18_inflated_source.py):
- d32 qkv `m32x_q_gemv` and d32 pooler `r3_pool32_…_m32x_gemv` call
  `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (l.9896 / 18073). That is swap-AB: 16 weight rows ×
  8 tokens per MMA, on 12-bit decoded weights.
- d32 unpooler `m32w_gemm` uses register-A `wgmma m64nN k16` (l.7076).
- No git commit or note mentions a SIMT d32 kernel.

Our own enum explains the gap better. From m16 to m32 the bytes stay the same but the time goes up about 2 µs:
- qkv: 9.93 → 11.95 µs
- pooler: 13.77 → 16.19 µs
- unpooler: 13.63 → 15.62 µs

With 8 tokens per MMA, 32 tokens means 4 MMAs per decoded weight fragment, so issue and decode work grow with m
while the bytes don't. The enum's ceilings are qkv +0.94 %, pooler +0.65 %, unpooler +0.46 % (modeled, comp/hbm
bound). The answer's +1.26 % has no basis.

**C4, v16 qkv bf16 128x64 split-K 3, cluster 3.** Our enum's best for v16 qkv is 64x96 split-K 2 over DSMEM:
12.98 µs modeled versus 13.86 measured, a 0.9 µs gain, **with the reduction priced at 1 µs**. At the measured
~2.5 µs the gain is gone. A 128x64 tile gives only 36 tiles, so split-K 3 = 108 CTAs and still under one wave.
Round 5 already lost with this kind of kernel. **Wrong as estimated.**

**C5, v16 pooler multicast 2.** Today's kernel is nvjet 64x64, already cluster 2 (`cl2N`), measured 20.45 µs
against an HBM-bound model of 19.35 µs. The q14 runs model the multicast and non-multicast cases identically at
20 TB/s L2. To blame L2 for the 1.1 µs you need L2 ≈ 11 TB/s, and that breaks the v32 qkv calibration
(28.7 modeled vs 17.31 measured). The leftover is at most ~1.1 µs, and its cause is unknown. **Unsupported.**

## Leads worth a box test (ranked; at most these)

1. **O1 with no barrier: delete `_boundary1` by deferring both norms into the fused pooler+router kernel.**
   This is the one rewrite not yet in our code. Use the two-accumulator form from kernel_map O1, plus the R1b
   eps trick for the pooler path; the router keeps the scalar.
   - Expected: ceiling +2.1 % score (b1px removed-ideal). Realistic **+0.5…+1.3 %**: v2bw4's routing warps
     already made sk2f +1.5 µs slower at T1, and O1 adds 2T virtual rows plus four sums per token there.
   - Confirm in this order:
     1. Exactness: `forum_rewrites_sim.py` style, done for the math. The real build must match within
        bf16 rounding.
     2. Box: gate_vj with the RR prepare line (routing ties).
     3. Spans vs v2bw4 at d1/v1/d16/d32, sliding and full.
     4. A 6-block A/B plus A/A; promote only with no REAL LOSS shape.
     5. An okc check against a same-day v2bw4 baseline.
2. **bf16 d32: try the existing register-A wgmma `m32w_gemm` (c12) for the d32 qkv and pooler shapes.** It
   already runs the d32 unpooler, at 15.62 µs for the same 50 MB the pooler reads in 16.19 µs.
   - This is a dispatch-table change in the hybrid, not a new kernel.
   - Expected: 0…0.6 µs per shape, at most the enum ceilings (+0.65 % pooler, +0.94 % qkv); realistic
     **+0.1…+0.4 % bf16 score**.
   - Confirm: a prepare-only lab A/B per shape (paired ratio ≤ 0.97 rule from r13), bit-exact probe rows,
     then one okc check of the frozen file.
3. Nothing else from the answer qualifies. A3 is too small to measure, and C4 and C5 are contradicted by
   round 5 and q14. (The MoE ramp, O6/O7, is our own older lead and is unrelated to this answer.)

## D. The answer's script

The answer's `optimize_muse.py` text didn't reach me in full; only the parent's summary of it did. So I didn't
save it as `dev/research/tools/forum_optimize_muse.py`. If Yannic still wants it on file, paste it again and it
can go in with the "UNVERIFIED third-party LLM answer" header. Its `verify_rewrites` checks the same identities
as A1–A3, and `forum_rewrites_sim.py` covers those at real widths in fp64 and with bf16 storage rounding.
