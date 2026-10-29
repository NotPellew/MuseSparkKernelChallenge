---
tags: [kernel-challenge, model-race, moe, puzzles]
date: 2026-10-29
source: moe_puzzles_pack_complete_2026-10-29.zip (unzipped to model_race_2026-10-29/external/)
ground_truth: MOE_rearrange_puzzle_2026-10-29.md (md5 77e1602d)
---
# Model race, external pack: MoE rearrangement puzzles (2026-10-29)

These are five answers to the same 8 puzzles. The model names are Yannic's pseudonyms, and I kept them as given: **GPT-6 Astra**, **Claude Opus 5.5**, **Gemini 4 Argon**, **Grok-4.7** (external), and **GPT-6.1 Sol** (marked *withdrawn* in the pack, so it gets a grade but no rank).

All checks ran CPU-only on the box. Scripts and logs are in `model_race_2026-10-29/external/verify/`: `run_checks.sh` with `run_checks.log` (rewrite_check_v2, `--sim fp32 --bf16-inputs --tol 0.015`), and `numeric_checks.py` with `numeric_checks.log` (numpy/torch-cpu).

> [!warning] Comparability
> - The pack's own harness (`validation/check_rewrites.py`) was never executed.
> - Reasoning effort was raised to max at 11:22 CET, after launch, so the run is not controlled.
> - The prompt is `EXTERNAL_MODEL_PROMPT`, not the round 2 brief.
>
> Compare answers, not compute.

> [!important] Correction to round 2: bf16 unit roundoff is $2^{-8}$, not $2^{-9}$
> - bf16 has $p = 8$ significant bits (7 stored plus the implicit 1). Its spacing at 1 is $2^{-7}$, so round-to-nearest gives $u = 2^{-7}/2 = 2^{-8} \approx 3.906\times10^{-3}$, by the same rule that gives fp32 $u = 2^{-24}$.
> - Measured over 4M random fp32 values in $[1,2)$: the max relative RNE error is $3.891\times10^{-3}$. That matches $2^{-8}$, and it is twice $2^{-9}$. `torch.finfo(bfloat16).eps / 2 = 0.00390625` (B1).
> - Consequences:
>   - Round 2 docked Grok 4.7 a "minor $2^{-8}$ vs $2^{-9}$" error. Grok 4.7 was right, so that note should be withdrawn.
>   - The ground-truth file's "bf16 unit roundoff $2^{-9}$" line is wrong.
>   - `rewrite_check_v2.py` prints "unit roundoff 2^-9 = 1.95e-03" in its floor line. The label is wrong; the floor number it measures is fine. I did not edit the tool.
> - Claude, Argon, Grok-4.7 and Sol all use $2^{-8}$ here, which is correct.

## Scoreboard

Symbols as in round 2: ✓ correct, ✓+ correct with something extra, ◐ partial, ✗ wrong, — missing.

| puzzle | GPT-6 Astra | Claude Opus 5.5 | Gemini 4 Argon | Grok-4.7 (ext) | GPT-6.1 Sol (withdrawn) |
|---|---|---|---|---|---|
| 1 scales out of the sums | ✓ (97,505,280) | ✓ (+ break-even $T_e<16$ for taking $s$ out; $c\cdot s$ exact in bf16) | ✓ (97,505,280), but the side notes are wrong: "72 MB dequant materialization ≈ 15 µs" doesn't apply to our kernel, and tcgen05 NVFP4 MMA is Blackwell-only, so it doesn't exist on H200 | ✓ (+ widening scales to fp32 would cost 9.4 MB) | ✓ |
| 2 which $g$ passes silu | ✓+ ($g^2$ form) | **✓+** ($g^2$ form, plus the exp2 fold of the gate $g$, verified) | ✓+ ($g^2$ form) | ✓+ ($\varphi_g$, $g^2$; rejects the false variant at 17%) | ✓+ ($g^2$) |
| 3 norm absorbs scales | ✓+ (sign, $\epsilon'$, zero case, eps-drop error $\sqrt{1+\delta}-1$, verified) | **✓+** (+ decode: per-token $\mu_t$ vanishes in `_rms(f)`, verified) | ✓+ ($\epsilon/\alpha^2$, the 64 fold, $g^4g_2^2$, sign; "drop eps scaling ~1e-8" is right for the reference scales) | ✓ (sign, $\epsilon'$; caution on dropping eps; no 64 fold; $\epsilon'$ precomputed in prepare() is a gray area) | ✓+ (zero-C, eps-drop $\sqrt{1+r}-1$, flags $g^2g_2$ range) |
| 4 merge $p$ with rsqrt | ✓ (4,095) | ✓ | ✓ (4,095) | ◐ (says 4096) | ✓ (4,095) |
| 5 tail + barrier | ✓ | ✓+ (last-arriver counter; half-tile $Q$ estimate rejected, error slightly overstated) | ✓ (per-pair counter, last CTA rescales from L2) | ✓ (per-pair flag; no split-K cross-term note) | **✓+** (split-K cross terms, release/acquire, spin-barrier caution) |
| 6 where $(1+w)$ goes | ✓+ (no net saving) | ✓+ (no net saving; flags a (1+w)² prepare table as a judgement call) | ◐ (6a double-counts $(K-1)\cdot4096$; 6b approximate; (1+w) and $\epsilon_e$ precomputed in prepare()) | ◐ ($(E_{local}-1)\cdot4096$ double-count; legality right) | **✓+** (3RD → 3RD+D accounting trap) |
| 7 O7 vs E9 | ✓ (E9 is the T=1 candidate; ×8 MMA at T=8; no ss overlap across kernels) | ✓ (E9 at T=1, today at T=8; PDL prefetch, O7-lite; same class at 0.2–0.3%) | ✓/◐ (verdict right, same class; wrong that U can stream before the last ss atomic across a kernel boundary) | ◐ ("today cheaper at both" is defensible but misses E9 at T=1; "not same rounding class" is wrong on the data but right under cancellation; "O7 replaces a barrier with a launch" is wrong) | ✓ (E9 at T=1; U×8 at T=8; no overlap) |
| 8 O1 error bound | ✓ ($\eta(\kappa+1)$, 120 / 55,000, no uniform cap) | **✓+** (energy bound on $\kappa_A$; typical κ ≈ 1; thresholds; rigor gap on adversarial $S_{nn}$) | ◐ (2γκ and $((r+1)/(r-1))^2$ are sound; "unreachable, 88σ, p<1e-1700" overclaims) | ✓ ($4.89\times10^{-4}\kappa_{abs}$, 121, no uniform cap; heuristic typical κ) | **✓+** (Γ(κ+1), $((\sqrt A+\sqrt C)/\lvert\sqrt A-\sqrt C\rvert)^2$, the $s=-(\beta/\alpha)n$ counterexample) |
| **wrong claims (checked)** | **0** | **0** (2 minor: half-tile error 3%→2.3%; $E[\beta^2]$ 0.2955 vs 0.2934) | **4** (+2 minor) | **3** (+1 minor) | **0** |
| ✓+ count | 3 | 5 | 2 | 1 | 5 |

None of the five found the round 2 Grok 4.7 result: a worst-case κ of about 9 for any unit-RMS $n$. Sol and Astra give the unbounded construction instead. Claude and Argon give an energy bound that the true worst case sits under (B9).

**Ranking (external):**
1. **Claude Opus 5.5.** It has the most ✓+ and the most usable new identities (exp2 fold, $\mu_t$), all verified exact, with no material errors.
2. **GPT-6 Astra.** Zero wrong claims and careful legality on every puzzle, but fewer extras.
3. **Gemini 4 Argon.** Strong algebra on P2 and P3 and the right P7 verdict. It has the most wrong claims: hardware, double-counting, the overlap claim, and an overclaimed 88σ.
4. **Grok-4.7 (external).** Good P2 and P8 thresholds. Weakest on P4, P6 and P7.

*Unranked:* **GPT-6.1 Sol (withdrawn).** It ties Claude for top: 0 wrong claims, and the best P5, P6 and P8 reasoning, including the $g^2g_2$ fp32 range warning, which B5 confirms.

## Verification table

| # | claim (who) | check | result | verdict |
|---|---|---|---|---|
| X1 | $\mathrm{silu}(ga)\,(gv) = g^2 a\,\sigma(ga)\,v$ (all) | rewrite_check | fp64 3.4e-16; fp32 lhs vs rhs 9.8e-8 | exact |
| X2 | $g^2\,\mathrm{silu}(a)\,v$ (the false push-through) | rewrite_check, $g\in[0.25,4]$ | 1.26e-1 (fp64), 0.245 rel L2 | wrong, as everyone says (Grok's 17% hand check is consistent) |
| X3 | $\mathrm{rmsnorm}(-\alpha u,\epsilon) = -\mathrm{rmsnorm}(u,\epsilon/\alpha^2)$ (sign, all) | rewrite_check | 3.4e-16 | exact |
| X4 | $p\cdot\mathrm{rmsnorm} = 64p\,\mathrm{rsqrt}(\Sigma u^2 + 4096\epsilon)\,u$ (Argon, Astra) | rewrite_check | 1.8e-16; fp32 5.4e-8 | exact |
| X5 | Claude: decode $\mu_t$ vanishes, $\mathrm{rms}(\mu f,\epsilon) = \mathrm{rms}(f,\epsilon/\mu^2)$ | rewrite_check, $\mu\in[0.5,8]$ | 3.8e-16; fp32 1.1e-7 | **exact** |
| X6 | Argon 6b: $(1+w)$ out of the denominator via its mean | rewrite_check, $w\sim1\pm0.1$ | 4.6e-3 worst draw (round 2 R3: 4.6e-3) | approximate. Argon's "~2.7e-3" is the right order (B6: 1.8e-3 RMS). It burns about 30% of the 1.5e-2 budget for ~0 µs |
| X7 | P6a: $(1+w)$ applied after the combine | rewrite_check | 2.8e-16 | exact (and no net multiply saving: Astra, Claude, Sol) |
| B1 | bf16 $u$ | 4M RNE casts | max 3.891e-3 = $2^{-8}$ | **$2^{-8}$; round 2's $2^{-9}$ is wrong** |
| B2 | $c\cdot s$ exact in bf16 (Claude) | all 4,064 E2M1×E4M3 products | 0 inexact (bf16 and fp16) | exact (already known in round 1) |
| B3 | Claude: $\sigma(ga) = 1/(1+\mathrm{exp2}(a\,k_g))$, $k_g=-g\log_2 e$ | fp32 vs fp64, $g$ 0.005–17 | 3.6e-8–9.7e-8, the same as today's 4.4e-8–1.1e-7 | **exact class** |
| B4 | Astra/Sol eps-drop error $\sqrt{1+r}-1$ | numpy, $r$ = 1e-12…0.1 | measured = formula to 4 digits | exact |
| B5 | eps-drop and range with real NVFP4 scales (`nvfp4.random_weights`: $g=g_2\approx3.86\times10^{-5}$, times $e^{z}$) | arithmetic | eps-drop error ~5e-9 (Argon right for the reference data; Grok's caution is the general case). $g^2g_2$ scale-free $\Sigma\tilde u^2$ ≈ 1.2e30 at $z=0$, 3.7e35 at $z=-2.1$, **8.2e37 at $z=-3$**, against a fp32 max of 3.4e38 | safe on the reference data, but only ~4× headroom at 3σ. Sol's range warning is justified. Use $g\,g_2$ or a power-of-two prescale |
| B6 | Argon 6b on outliers ("up to ~0.10") | numpy | 1%×10 channels: 1.2e-2; one channel ×300: 0.29 | understated; close to or over the tolerance |
| B7 | Claude: half-tile $Q$ error ≈ $\sqrt{2/n}$ ≈ 3% (1.5% in C) | 2,000 trials | 2.31% in $Q$, 1.16% after the rsqrt (finite-population correction) | direction right, ~1.35× high |
| B8 | E9 vs today rounding class (Grok: "not same class") | torch bf16, 8 experts | independent experts: E9/today = **1.04×** (1.68e-3 vs 1.62e-3). 99% pairwise cancellation: **128×** | same class on realistic data (R12 holds). Grok's cancellation caveat is real, but only for constructed cancelling experts |
| B9 | P8 κ on the actual decode_layer stream ($E[s^2]=1.49$), $w\sim N(0,1)$ | KKT worst $n$, 3 draws each | random $n$: κ 1.000–1.045. **Worst $n$: κ 5.9–9.7** (normal), **3.1–3.7** (1% outliers). The energy bound $((r+1)/(r-1))^2$ with typical $r$ (1.44–1.90 / 2.70–3.02) = 10.3–30 / 4.0–4.7 held in all 6 draws. Constructed $s=-(\beta/\alpha)n$: κ = 4e8 | refines round 1/2 (8.4–9.0, 3.7–5.2). Claude's and Argon's bounds hold here, though they assume $S_{nn}$ fixed. There is no uniform cap (Astra, Sol, Grok right). Argon's "unreachable" is an overclaim |
| B9b | $E[\sigma(w)^2]$ (Argon 0.293, Claude 0.2955) | quadrature | **0.2934** | Argon exact, Claude slightly off |
| B10 | 3% thresholds | arithmetic | $\gamma_{8196}=4.888\times10^{-4}$, $\gamma_{18}=1.073\times10^{-6}$, δ ∈ [−0.0591, +0.0609], serial κ 119.9, tree ≈ 55,084 | Astra and Sol's 120 / 55,000 ✓; Grok's 121 (0.0591/γ) ✓ within 1 |

## Legality flags

- **FP8 matmul, sparse attention, lossy repack, or $(1+w)$ folded into stored weights:** none of the five proposes these. All explicitly reject folding $(1+w)$ into W2, U or s2.
- **Not applicable to H200 (Argon):** `tcgen05.mma.kind::mxf4nvf4`. That is Blackwell. It's also an FP4 tensor-core path, which this challenge wouldn't allow anyway.
- **Gray area, derived data in `prepare()`:**
  - Argon: $\epsilon_e$ per expert, plus $(1+w)$ and $(1+w)^2$ tables.
  - Grok-4.7: $\epsilon'$ per expert.
  - Claude: a (1+w)² table, which Claude itself calls a judgement call.
  - Computing these at runtime costs ~nothing, so don't take the risk.

## New ideas that hold up

| idea (who) | status | gain |
|---|---|---|
| Fold the gate $g$ into the exp2 constant, $k_g=-g\log_2 e$ (Claude) | exact in fp32 (B3); legal | ≈ 0 µs. It removes one FMUL per gate element (`__expf` already multiplies by $\log_2 e$, so this just merges the constant). Take it only if you're touching that epilogue anyway |
| Decode: the per-token routing normalization $1/(\Sigma\text{picked}+\epsilon)\cdot$ROUTE_SCALE cancels inside `_rms(f)` with $\epsilon\to\epsilon/\mu_t^2$ (Claude) | exact (X5); legal in decode_layer, where only the post-`_rms` result is checked | ≈ 0 µs (8 scalars per token). Not usable in `moe_w4a16`, where `topk_weights` are inputs and the MoE output is checked directly |
| $g^2g_2$ fp32 range warning (Sol; quantified in B5) | real: 4× headroom at 3σ global scales | a safety fix, not a speed gain. Keep $g\,g_2$ (or a $2^k$ prescale) in any scale-free accumulator |
| Energy bound $\kappa \le ((r+1)/(r-1))^2$ (Claude, Argon) | held in all draws (B9) | none in µs. It gives a cheap a-priori O1 safety argument: worst measured κ ≈ 9.7, so error ≈ 0.24% in ρ against 3% |
| O7-lite: last-arriver `red.global.add` into fp32 $m$ (Claude) | plausible, unmeasured | ≤ the S4+S5 time, ~0.5–1.5 µs class at T=1 |
| PDL prefetch of U (Claude) | not new: `griddepcontrol` is already used in `problems/decode_layer/cand_*` and `dev/r5`, `dev/r11` | whatever is left at the MoE→unpool boundary, if it isn't already there |

Nothing here beats the round 1/2 menu. The only measurable-µs items are still E9 at T=1 and O7-lite.

## Notable mistakes

- **Argon:**
  - The "72 MB dequant materialization ≈ 15 µs" saving doesn't exist; our kernel never materializes the dequantized weights.
  - It cites tcgen05 on H200.
  - P6 double-counts $(K-1)\cdot4096$.
  - It claims U can stream before the last ss atomic across a kernel boundary.
  - It calls P8 "unreachable, 88σ, p<1e-1700". The adversarial κ ≈ 9.7 and the constructed κ = 4e8 contradict "unreachable" as a statement about the inputs. Its *numbers* for the reference distribution are fine.
- **Grok-4.7 (ext):**
  - P4 counts 4096 instead of 4095.
  - P6 double-counts.
  - "E9 not the same rounding class": 1.04× on independent experts. It's only true under constructed cancellation (128×).
  - It misses E9 as the T=1 candidate.
  - "O7 replaces an in-kernel barrier with a launch" is wrong.
- **Claude** (minor): the half-tile error is 3% vs a measured 2.3%. $E[\beta^2]$ is 0.2955 vs 0.2934. The "κ_A ≤ 22 even adversarially" claim fixes $S_{nn}$; it holds numerically but isn't proven for every $n$.
- **Astra and Sol:** no material mistakes. Astra calls E9 accuracy "unverified" (it is verified: R12 and B8).

## Comparison with round 2

| | round 2 (rank) | external (rank) |
|---|---|---|
| 1 | Grok 4.7: ✓+ on 5, 1 wrong (**the $2^{-8}$ "error" was not an error**, so 1 wrong: the E9 class) | Claude Opus 5.5: ✓+ on 5, 0 wrong |
| 2 | Kimi k3.1-pro: 0 wrong, no P8 | GPT-6 Astra: ✓+ on 3, 0 wrong |
| 3 | Sonnet: lost $g^2$, 1 wrong | Gemini 4 Argon: ✓+ on 2, 4 wrong |
| 4 | DeepSeek v4.1-flash: 4 wrong | Grok-4.7 (ext): ✓+ on 1, 3 wrong |
| 5 | Gemini 3.8 Flash: 4 wrong, thinnest | (Sol withdrawn: ✓+ on 5, 0 wrong) |

**Merged view (rough, different prompts and compute):** Claude ≈ Sol (unranked) ≈ round 2 Grok 4.7 > Astra ≈ Kimi > Argon ≈ Sonnet > Grok-4.7 (ext) > DeepSeek v4.1-flash > Gemini 3.8 Flash.

- **The external field is stronger on P6 and P7.**
  - Three externals (Astra, Claude, Sol) spot that P6 has no net saving, which only Kimi's op count matched in round 2.
  - Four of five get E9 as the T=1 candidate.
- **Round 2 keeps the single best P8 result.** Grok 4.7's κ ≈ 9 adversary is confirmed again here at 5.9–9.7 on the true stream statistics.
- **The external "Grok-4.7" answer repeats round 2 Grok 4.7's two weak spots:** "E9 not the same rounding class" and "today cheaper at both T". It also scores lower on P5, P6 and P8.
