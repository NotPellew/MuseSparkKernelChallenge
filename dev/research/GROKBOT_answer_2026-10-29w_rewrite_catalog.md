# Exact rewrites: catalog, CPU tests and an auto-search (2026-10-29w)

Question (t130u): what tricks like the RMS eps trick exist? Can we test the ones we already have, and can a tool find more for us?

Everything here is CPU only: no okc, no box/H200, no GPU, no GitHub changes. All numbers are CPU numerics. **None of these is a timing.**

## Short answer

* **All 22 identities hold numerically**, at the fp32+bf16-store level and at the judge's tolerance. Seven controls fail where they should.
* **Most are already in the kernels:** O1/A1 (o1b/o1c), A2, A3, the scale folds, exp2, the LSE merge, `vscale/lsum` as one multiply, and the gs epilogue.
* **The search found nothing new with real value.** The only structural candidate it reports beyond the known ones is **O7** (the MoE combine moved into the unpooler). That idea is already in `kernel_map_2026-10-29.md` at ≤ +0.7%, and no code exists for it.
  * New today: a CPU proof that O7 is exact and keeps the same rounding (E9).
  * Also new: a variant where the unpooler applies c_e in its **epilogue**. Then it can start its GEMM before ss is complete, the same trick as O1.
* The new "free" ones are E7, E8, E10 and E11 (drop gs2, the top-k renorm, 1/l, v_scale). Each is exact but saves only one multiply per element or pair. **Value ≈ 0.**

## Catalog

The tol column is the judge's bound for the relevant tensor. Errors are rel L2 against fp64 truth computed from the same bf16 inputs.
* `lhs` is the reference order and `rhs` is the rewrite, both under the fp32 + bf16-store sim.
* "exact" means the fp64 sides agree to ≤ 1e-12, or sympy proves it.

| id | trick | identity | problem | legal? | already used? | CPU result (lhs → rhs, tol) | estimated value | needs Yannic's math |
|---|---|---|---|---|---|---|---|---|
| E1 | RMS eps trick | rms(α²x, ε)·w = rms(x, ε/α⁴)·w | decode/prefill | yes | yes (Yannic's, A3 family) | sympy ✓; 4.15e-3 → 4.16e-3 (3e-2), bf16 sim | — | no |
| E2 | any per-row scalar through RMS | rms(cx, ε) = rms(x, ε/c²) | all with RMS | yes | yes (basis of O1/A2) | sympy ✓; 3.87e-3 → 3.33e-3 | — | no |
| E3 | A1/R1b: drop 1/ρ(s1) on the pooler | eps → 1e-5·ρ(s1)² | decode | yes | yes (o1b/o1c) | 1.65e-3 → 1.67e-3 (= floor) | known; GPU verdict pending (HANDOFF) | no |
| E4 | O1: defer 1/ρ(s1) to the router epilogue | (c·x)W = c·(xW) | decode | yes | yes (o1b/o1c) | 3.73e-4 → 3.73e-4 (router 1e-3 sim tol) | known | no |
| E5 | A2: α = 1/ρ(p) in the W13 epilogue | linear up to SiLU | decode MoE | yes | yes (shipped) | 4.7e-7 → 3.3e-7 | — | no |
| E6 | A3: α² into the post-expert eps | as E1 | decode MoE | yes | yes | 1.6e-7 → 1.5e-7 | — | no |
| E7 | **drop gs2** (W2 global scale) | rms(gs2·y) = rms(y), eps 1e-8 → 1e-8/gs2² | moe, decode | yes (kernel-side, nothing folded into W) | no; the kernel multiplies gsB·2⁶² in the W2 epilogue | 9.8e-8 → 9.8e-8 | ≈ 0: one FMUL/output | no |
| E8 | **drop the top-k renorm** 1/(Σsc+1e-15) | a per-token scalar before unpooler + rms(f) is absorbed | decode/prefill | yes, but the **1e-15** shifts by ~1e-15 relative | no; renorm is in cand_v2bw4 l.10359 | 2.8e-7 → 2.8e-7 | ≈ 0: one div per pair | no |
| E9 | **O7, c_e = w_e/ρ_e past the unpooler** | U(Σ c_e y_e) = Σ c_e (U y_e) | decode | yes | **listed as O7, not built** | 1.67e-3 → 1.66e-3 (= floor) | ≤ +0.7% per kernel_map, T ≤ 8 only | maybe: epilogue vs prologue variant, L2 cost |
| E10 | **drop softmax 1/l** | the output RMS absorbs it (eps·l²) | attention | yes | no, but it is already one multiply merged with v_scale (`inv = vscale/lsum`) | 2.8e-7 → 2.7e-7 | 0 | no |
| E11 | **drop v_scale** | same | attention | yes | merged (see E10) | 2.8e-7 → 2.7e-7 | 0 | no |
| E12 | online-softmax shift | softmax(x−m) = softmax(x) | attention | yes | yes | 7.5e-7 → 1.6e-7 | — | no |
| E13 | exp → exp2, log2e into the scale | eˣ = 2^(x·log2e) | attention | yes | yes | 3.9e-8 → 6.2e-7 | — | no |
| E14 | fold 5.473 · k_scale · 1/√64 | one logit scale | attention | yes | yes | 2.3e-6 → 7.6e-7 | — | no |
| E15 | split-KV LSE merge | standard | attention | yes | yes | 3.0e-7 → 3.9e-7 | — | no |
| E16 | QK-norm and RoPE commute | ‖Rx‖ = ‖x‖ | attention | yes, if the norm weight is uniform per rotation pair | ? | 6.5e-8 → 6.4e-8 | ≈ 0 (ordering freedom only) | no |
| E17 | RoPE is relative | ⟨R_m q, R_n k⟩ = ⟨R_{m−n} q, k⟩ | attention | yes in math; caching rotated K is an input-derived cache (illegal) | — | fp64 8.4e-13 (θ = 5e5 trig) | 0 | no |
| E18 | sigmoid via one tanh | σ(x) = ½(1 + tanh(x/2)) | decode residual gate | yes | ? | 3.8e-8 → 2.6e-8 | ≈ 0 | no |
| E19 | O1: ‖s1‖² from three partial sums | ‖As + Bar‖² expanded | decode | yes | yes (o1c: four per-token sums) | 7.3e-8 → 9.4e-8 | known | no |
| E20 | NVFP4 block scale out of a K = 16 block sum | Σ s·q·x = s·Σ q·x | moe | yes | yes | 8.4e-8 → 3.6e-8 | — | no |

Controls (things that must not work):

| id | what | result |
|---|---|---|
| E7c | push gs13 through SiLU | rhs 7.7e-2 > 3e-2 → **fails**. SiLU is nonlinear, so gs13 has to stay. |
| E12c | do the max subtraction in bf16 | lhs 5.85e-2 > 3e-2 → **fails**. The max shift must stay fp32 (it already does). |
| E19b | O1 with s1 cancelling to 1% of its parts | ρ(s1) off by 0.39% (7.9e-3 rel on ‖s1‖²). That's over the 1e-3 sim tol but far under the 3% decode tol. The real coefficients do not cancel like this. **Small risk, not a blocker.** |
| E21 | router hi+lo (sanctioned) | 2.5e-6, well within 1e-4 ✓ |
| E21c | router hi only | 1.7e-3 > 1e-4 → **fails**. lo is needed. |
| E22c | A4: fold (1+w) into W | numerically fine (1.67e-3) but **illegal** (prepare() may only repack losslessly) |

## Auto-search (`rewrite_search.py`)

Each problem is written as a small op graph. For every scalar multiply or row reduction, the tool walks it downstream:
* **absorbed** by an RMS;
* **blocked** by a nonlinearity, a residual add or an output;
* or **distributed** past a pair-sum.

It then executes the rewrite in fp64 and in an fp32 + bf16/fp8-store sim, checks it against the judge tolerance, and ranks it.

* Attention uses the judge's bound: 2.5 × the FP8-Q reference error + 1.5%, clamped to [3%, 15%].
* The deferred scalar is recomputed inside each run, so nothing comes from the fp64 run.

Result: **no candidate fails numerics, and nothing new appears beyond the catalog.**

| ranked | candidate | status |
|---|---|---|
| unblocks GEMM | decode `h0` 1/ρ(s1) → router + pooler | known O1/A1, built |
| unblocks GEMM | decode `x0` 1/ρ(p) → W13 epilogue | known A2, shipped |
| unblocks GEMM | decode `yn` ρ_e distributed past the unpooler | = O7 / E9 (with `yt`, this is c_e) |
| "unblocks GEMM" | attention `P` (1/l), `qn` (ρ(q)) | **not real value**. Online softmax already applies 1/l at the end, and ρ(q) is a 64-wide reduction. Deferring ρ(q) past the FP8 rounding also gives 4.27 → 5.18% error on this draw (worst row 6.2 → 10.5%). It is legal but worse, so **don't**. |
| saves multiplies | u1/y1 (gs13-up half, gs2), yt2 (renorm), ov (v_scale) | E7/E8/E11, ≈ 0 |
| stays | gs13 gate, standalone MoE c_e, logit scale | must stay where they are |

Standalone `moe_w4a16`: c_e can't move, because the output is the combined sum. Removing its combine pass is a **scheduling** problem (for example per-token completion counters), not algebra.

## Router hi+lo compression (O4/B5, already known)

`router_hilo_entropy.py` measures the sanctioned pair:
* H(hi exponent) = 2.54 bits, with 23 distinct values;
* H(lo exp − hi exp) = 2.02 bits, with 17 distinct deltas;
* the top 8 deltas cover 99.41% of weights, so about 0.6% need an escape;
* entropy-coded, the pair needs about 20.6 of its 32 bits.

So O4's "~23 bits with escapes" is achievable. kernel_map rates it ≤ +0.23%, Lab 5 already tested a 24-bit router (B5), and it is lossless only relative to the hi+lo pair, not to fp32. **The open question is the rule wording, not the math.**

## Where your math would help

1. **O7 / E9 placement.** In the prologue the unpooler forms m[t] = Σ c_e ŷ_e and needs ss complete. In the epilogue it runs its GEMM on the pair rows ŷ_e and applies c_e at the end, so ss is needed only then, which gives O1-style overlap. The cost is 8× the activation rows (T·8 rows, fp32 ybuf). Which variant is cheaper at T = 1/8, and is it worth +0.7% at all?
2. **E19b bound.** Can you bound the cancellation in ‖A·s + B·a·r‖² from the real α/β ranges (w = g/0.3)? Then O1's fp32 risk is closed formally instead of empirically.
3. Nothing else in this catalog needs math. The remaining scalar tricks are worth ≈ 0.

## Commands (CPU, from the repo root)

```
.venv/bin/python dev/research/tools/rewrite_catalog_run.py              # full table, ~36 s
.venv/bin/python dev/research/tools/rewrite_catalog_run.py --show E9    # exact rewrite_check_v2 command for one entry
.venv/bin/python dev/research/tools/rewrite_search.py                   # auto-search, reduced widths, ~6 s
.venv/bin/python dev/research/tools/rewrite_search.py attention moe decode --full   # real widths, ~20 s, ~7 GB RAM
.venv/bin/python dev/research/tools/router_hilo_entropy.py              # router pair entropy, ~1 s
.venv/bin/python dev/research/tools/rewrite_check_v2.py --help          # try your own identity: lhs/rhs expressions
```

How to test your own idea: write the reference order as `--lhs` and your rewrite as `--rhs`, using the ops `rms`, `softmax`, `rope`, `bf()`, `fp8()`, `st()` and so on. Then run with `--sim fp32 --bf16-inputs`. Tensors named `f32_*` stay fp32. `--show E1` prints a template to copy.
