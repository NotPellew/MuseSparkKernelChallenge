# Model race: MoE rearranging puzzles (2026-10-29)

Four models got the same puzzles you're working on in `MOE_rearrange_puzzle_2026-10-29.md` (puzzles 1–6, with your folded answers in section 5 removed), plus two open problems from the catalog: **P7** (O7 vs E9) and **P8** (the O1 error bound). The brief is `model_race_2026-10-29/BRIEF.md`. Each model ran headless with no tools, a 15-minute cap, and its own scratch directory. I then CPU-checked every checkable claim with `rewrite_check_v2.py --sim fp32 --bf16-inputs` (tolerance 1.5e-2) and two small scripts. Nothing ran on okc, the H200 or a GPU.

Raw answers are in `model_race_2026-10-29/{sonnet,deepseek,grok,kimi}/answer.md`. The checks are in `model_race_2026-10-29/verify/`: `run_checks.sh` + `checks.log`, `e9_8pairs.log`, `bf16_cs_exact.py`, and `o1_kappa.py` + `o1_kappa.log`.

## Who ran

| model | how | result |
|---|---|---|
| **Sonnet** | `claude -p --model sonnet` (subscription, no API key) | finished in ~5 min, 15 KB, 20 claims |
| **DeepSeek v4.1-flash** | `opencode run -m opencode-go/deepseek-v4.1-flash` | finished in ~5 min, 27 KB, 39 claims |
| **Grok 4.7** | `grok -m grok-4.7 --tools ""` | **timed out at 15 min**. It had written only Puzzle 1 (1.9 KB, cut off mid-sentence) |
| **Kimi k3.1-pro** | `kimi -m kimi-code/k3.1-pro -p` | **timed out at 15 min** with no answer. It was still reasoning (76 KB of reasoning trace in `err.log`) |

Not available: DeepSeek **v4-pro** ("Model access is disabled") and **v4-flash** ("unavailable") on OpenCode Go, so v4.1-flash stood in. Gemini, crush and aider aren't installed. Codex is installed but wasn't part of the race. Argon was skipped as you asked.

## Scoreboard

✓ = correct and complete · ✓+ = beyond your folded answer · ◐ = right but incomplete, or one wrong sub-claim · — = no answer

| puzzle | Sonnet | DeepSeek v4.1-flash | Grok 4.7 | Kimi k3.1-pro |
|---|---|---|---|---|
| 1 scales out of the sums | ✓ (100.7 M → 3.2 M scale multiplies) | ✓+ (also: hoist $g$ into $x$) | ✓ (same count as Sonnet) | — |
| 2 which $g$ passes silu | **✓+** (both copies leave; see below) | ◐ (only the up-half $g$) | — | — (trace found the $g^2$ form, then dropped it) |
| 3 norm absorbs scales | **✓+** ($G=g_1^2 g_2$, with sign) | ✓ ($g_2$ only, plus a safe-drop threshold) | — | — |
| 4 merge $p$ with rsqrt | ✓ | ✓ | — | — |
| 5 tail + barrier | ✓ (split arrive/wait, ũ in registers, U prefetch) | ✓ (per-token join, deterministic tree) | — | — |
| 6 where $(1+w)$ goes | ✓ | ✓ | — | — |
| 7 O7 vs E9 | ✓ (bf16 ŷ, split-K idea) | ◐ (split-K idea, but the rounding claim is wrong) | — | — |
| 8 O1 error bound | ✓ (rigorous, loose; typical κ right) | ✓ (exact κ identity; same looseness) | — | — |
| **checked claims wrong** | 0 (one constant slightly off) | 1 real error + 1 constant slightly off | 0 | n/a |

**Winner: Sonnet.** It's the only model that beat your folded answers on puzzles 2 and 3, and none of its claims failed a check. DeepSeek came a close second: it was more thorough on bookkeeping and gave the cleanest κ identity, but it made one wrong numerical claim (E9 rounding). Grok and Kimi didn't finish inside 15 minutes.

## Verification table

| # | claim (who) | check | result | verdict |
|---|---|---|---|---|
| V1 | $\mathrm{silu}(g a)\cdot g v = g^2\, a\, v\, \sigma(g a)$ (Sonnet C5) | rewrite_check | sympy PROVED; fp64 2e-16; fp32 sim 1.5e-7 | **proven exact** |
| V2 | $\mathrm{silu}(g a)\cdot g v = g\,\mathrm{silu}(g a)\, v$ (DeepSeek C8, Grok) | rewrite_check | PROVED; 5e-8 | **proven exact** |
| V3 | control: $g^2$ out of silu, $=g^2\mathrm{silu}(a)v$ (DeepSeek C9 says it's false) | rewrite_check | fp64 rel err 0.90; FAIL | **fails as predicted** (matches catalog E7c) |
| V4 | $\mathrm{rmsnorm}(G y w,\epsilon) = \mathrm{rmsnorm}(y w, \epsilon/G^2)$, $G\in[10^{-7},10^{-4}]$ (both) | rewrite_check | PROVED; 8e-8 | **proven exact** |
| V5 | negative $G$: $\mathrm{rmsnorm}(-G y w,\epsilon) = -\mathrm{rmsnorm}(y w,\epsilon/G^2)$ (Sonnet C6) | rewrite_check | PROVED; 8e-8 | **proven exact** |
| V6 | drop $G$ but keep $\epsilon=10^{-8}$ (DeepSeek C14: unsafe for small $g_2$) | rewrite_check | rel err 26 at $G\le10^{-4}$ | **fails, as DeepSeek warned** |
| V7 | $p\cdot\mathrm{rmsnorm}(u) = (p\cdot\mathrm{rsqrt}(\overline{u^2}+\epsilon))\cdot u$ (both, P4) | rewrite_check | PROVED; 5e-8 | **proven exact** |
| V8 | hoist $g$ into $x$: $x(gQ) = (gx)Q$ (DeepSeek C3) | rewrite_check, e2m1 $Q$ | PROVED; 1.7e-7 | **proven exact** |
| V9 | $g$ out of the sum: $x(gQ) = g(xQ)$ (all) | rewrite_check | PROVED; 2.6e-7 | **proven exact** |
| V10 | $(1+w)$ moved after the pair sum *naively* (both say it's not a valid move) | rewrite_check | fp64 7.7e-3, sympy not proved | **not exact** (within 1.5e-2 only because $w\approx1\pm0.1$ in the test; not a legal rewrite) |
| V11 | $(1+w)$ after the pair sum, with each $c_s$ computed from $\|\hat y_s\|$ (Sonnet C12: "no net saving") | rewrite_check | PROVED; 6.7e-8 | **proven exact**, and as both said it saves nothing |
| V12 | E9 with bf16 ŷ, 2 pairs (catalog template) | rewrite_check | lhs 1.673e-3, rhs 1.662e-3, floor 1.665e-3 | **within tolerance, same rounding class** |
| V13 | **E9 rounding "√8 ≈ 2.8× worse" (DeepSeek C31)**, 8 equal pairs | rewrite_check | lhs 1.681e-3, rhs 1.696e-3 → **1.01×** | **refuted**. Sonnet C14 ("same class, ~1e-3") is right |
| V14 | **$c\cdot s$ exact in bf16 (Sonnet C3)** | exhaustive: 16 codes × 254 finite e4m3 | 4064 products, **0 inexact** in bf16 and in fp16; range $2^{-10}$…2688 | **proven exact** |
| V15 | P8: typical κ ≈ 1.00–1.02, κ_abs ≈ 1.5 (Sonnet C18); κ ≲ 2 (DeepSeek C38) | `o1_kappa.py`, reference-like $s$ | κ = 1.00–1.02, κ_abs = 1.31–1.50; anti-aligned $n=-s+$noise gives κ = 6.6 | **confirmed** |
| V16 | P8: 3% in ρ needs κ ≈ 120 sequential, ~5e4–6e4 tree (both) | `o1_kappa.py`, built-in exact cancellation | see table below: real thresholds are much higher | **bounds valid, but 100–1000× loose** |
| V17 | $E[\beta^2]$: Sonnet 0.305, DeepSeek 0.286 | Monte Carlo, 1e7 draws | **0.2933** | both a little off; DeepSeek closer |

### P8, measured (fp32 vs fp64, 8192 channels, $\rho_5=\sqrt{\|s_1\|^2/8192+10^{-5}}$)

| case | κ | rel err $\|s_1\|^2$, sequential | same, pairwise tree | rel err ρ₅, sequential | ρ₅, tree |
|---|---|---|---|---|---|
| reference-like (3 seeds) | 1.00–1.01 | 0.6–4.9e-7 | 3–7e-8 | ≤ 2.5e-7 | ≤ 3.5e-8 |
| 1% outliers ×10 | 1.00–1.02 | ≤ 1.0e-6 | ≤ 4e-8 | ≤ 5e-7 | ≤ 2e-8 |
| $s_1$ = 10% of parts | 1.2e2 | 1e-4 | 1–4e-6 | 5e-5 | ≤ 1.8e-6 |
| 1% (≈ E19b) | 1.2e4 | 0.8–1.1e-3 | 1.8e-4 | **3.5–5.0e-4** | 8e-5 |
| 0.1% | 1.2e6 | 0.37–0.80 | 0.04–0.05 | **1.7–3.5%** | 0.17–0.23% |
| 0.01% | 1.2e8 | 16–52 | 4–5 | 0.8–2.6% | 0.20–0.25% |

What this shows:
- Both models' bounds (Sonnet $|\hat N-N|/N\le\gamma_{d+5}\,\kappa_{abs}$, DeepSeek $16u\kappa$) hold, but they're loose. At κ ≈ 1.2e4 sequential summation is off by 1e-3, while the bound allows ~6. So their "3% at κ ≈ 120 (sequential)" is about 10⁴× too pessimistic. In practice sequential summation needs κ ≈ 1e6 before ρ reaches 3%, and a tree or split-K sum never gets there.
- **New (my finding, neither model gave it): the $+10^{-5}$ in ρ₅ caps the damage.** Once $\|s_1\|^2/8192 \ll 10^{-5}$ (cancellation below ~0.3% here), ρ₅ is pinned near $\sqrt{10^{-5}}$, however wrong $\|s_1\|^2$ is. The ρ error stops growing (rows 0.1% and 0.01% above). The worst case is a sequential sum at κ ≈ 1e6, which lands right around 3%. The kernel's split-K/tree sums stay below 0.25% everywhere.
- On reference-like data κ ≈ 1.01, so the margin is more than 10⁵. Both models' answer of "not reachable" is correct.
- (My E19b-like row gives 3.5–5e-4 in ρ; the catalog's E19b says 0.39%. That stress test builds the cancellation differently, so the two numbers aren't directly comparable.)

## Notable correct insights

1. **Both copies of $g$ can leave the gated product (Sonnet C5, proven exact, V1).** Your folded answer #2 says the gate-half $g$ is "stuck in silu". It's only stuck inside $\sigma$:
$$\mathrm{silu}(g\tilde a)\cdot g\tilde v = g^2\,\tilde a\,\tilde v\,\sigma(g\tilde a)$$
   With $\tilde a,\tilde v$ = raw sums (no $g$), the whole factor $G = g_1^2 g_2$ moves to the norm (V4/V5):
$$\mathrm{rmsnorm}(G\tilde u,\epsilon) = \mathrm{sign}(G)\,\mathrm{rmsnorm}(\tilde u,\epsilon/G^2)$$
   The only $g$ left is the argument scale of the sigmoid. Sonnet folds it into the exp2 constant, $\kappa_1 = g_1\log_2 e$, so it costs nothing. Kimi's reasoning trace found the same $g^2$ form and then decided not to propose it, because "no multiplies saved". That's true per element: you avoid scaling $h$ (8192/pair) but pay $\tilde a\cdot\tilde v\cdot\sigma$. The real value is structural: **no $g$ anywhere on the W13 output or W2 output path**, with exactly one per-expert scalar ($\epsilon/G^2$) instead.
2. **$c\cdot s$ is exactly representable in bf16 and in fp16 (Sonnet C3, V14).** I checked every product exhaustively: e2m1 needs ≤ 2 significand bits and e4m3 ≤ 4, so the product needs ≤ 6, against 8 in bf16 and 11 in fp16. The range is $2^{-10}$…2688, inside both. Dequant-then-MMA in bf16/fp16 therefore loses nothing until the $g$ multiply, so keep $g$ out (point 1). The kernel probably relies on this already; we just hadn't had it proven.
3. **The κ identity (DeepSeek C35, exact algebra):**
$$\kappa = 1 + \frac{4\sum_{c:\,s_c n_c<0}\alpha_c\beta_c|s_c n_c|}{\|s_1\|^2}$$
   κ − 1 is exactly the anti-aligned cross energy. With Cauchy–Schwarz, $\kappa \le 1 + 2\sqrt{S_{ss}S_{nn}}/\|s_1\|^2$.
4. **Hoisting $g$ into $x$ (DeepSeek C3, V8).** Scaling once per token (4096 multiplies) instead of per output of h is the cheapest place for $g$ if you keep it. Point 1 removes it entirely, though.
5. **Safe-drop rule for $g_2$ (DeepSeek C14, V6).** Dropping $g_2$ while keeping $\epsilon=10^{-8}$ goes badly wrong when $g_2$ is small (rel err 26 at $G\le10^{-4}$). Always rescale ε. It's free.
6. **P5:** both say the join is **per token** (all 8 pairs' $ss$), not grid-wide. Sonnet: split the barrier into arrive/wait, keep ũ in registers so S5 doesn't re-read L2, and prefetch U into L2 during the wait. DeepSeek: a per-pair arrival counter with a deterministic tree (no float atomics). Both overlap the T3 holes work, so I can't call either new.
7. **P7 E9 rounding:** Sonnet says E9 is in the same rounding class. Verified: 1.01× at 8 pairs (V13).

## Mistakes

| who | claim | what's wrong |
|---|---|---|
| DeepSeek | C31: E9's bf16 term is $\sqrt8\approx2.8\times$ worse | Refuted: 1.01× (V13). Each $\hat y_s$ is rounded relative to *its own* norm, and $\sum_s c_s^2\|\hat y_s\|^2 \approx \|m\|^2$ for independent rows, so the √S factor cancels. |
| DeepSeek | C10: the gate-half $g$ is trapped | Incomplete: see insight 1 (V1). |
| DeepSeek | C27/C28: ŷ bytes as fp32 (128T KB per CTA) | The brief said ŷ goes to the MMA as bf16, so it should be half (Sonnet's 64 KB / 8.4 MB at T=1). The conclusion doesn't change. |
| both | P8 thresholds (κ ≈ 120 sequential, ~5e4 tree) | Bounds are valid but 10²–10⁴ loose (V16), and both missed the ε floor in ρ₅. "Not reachable" is still correct. |
| Sonnet / DeepSeek | $E[\beta^2]$ = 0.305 / 0.286 | MC gives 0.2933 (V17). Minor. |
| Grok, Kimi | — | Didn't finish in 15 min. Grok's Puzzle 1 count (100,663,296 → 3,153,920 scale multiplies) matches Sonnet's. |

## Is anything new vs the catalog (E1–E22, O1–O7)?

1. **$G=g_1^2 g_2$, all absorbed via $z\sigma(z)$ (Sonnet).** New. The catalog has E7 (drop one global scale through the norm) and E7c (moving $g^2$ out of silu fails). This one is exact, keeps $g$ only as the sigmoid's argument scale, and passed V1 + V4 + V5. Kernel value is small (no bytes, about 8 k multiplies/pair), but it closes puzzle 2 fully. **Worth adding as E7d.**
2. **E9 + split-K over the 4096 columns (Sonnet C16, DeepSeek C32).** New compared with the catalog's O7/E9 analysis, which counted only the row split (ŷ duplicated in every CTA, so it loses at T=8). Split-K cuts ŷ per CTA to 512 B / 4 KiB. The cost is a cross-CTA reduction of $f$ (Sonnet: ~131 k / 1.05 M atomic adds). **My unverified add-on:** write per-split partials and let the existing boundary kernel (K9, which already sums partial slabs) do the sum and apply $c_s$. Then $ss_s$ isn't needed until K9, so no atomics. I haven't sized the partial buffer (splits × 8T × 1024 × 4 B) against K9's read cost. GPU-only question, not done.
3. **$c\cdot s$ exact in bf16/fp16.** Newly proven (V14), probably already used implicitly.
4. **ε floor caps the O1 error (verifier finding, not from a model).** New for the O1 analysis: in a tree sum the ρ₅ error stays ≤ 0.25% even under extreme cancellation.
5. The per-pair counter, ũ in registers, and arrive/wait split (P5) are already covered by the holes plan, so they're not new.

## Bottom line

- Sonnet (subscription CLI) was the best participant: correct everywhere checkable, and it found the one real puzzle insight, $g^2$ out via $z\sigma(z)$.
- DeepSeek v4.1-flash was more exhaustive, with the exact κ identity, but got E9's rounding wrong.
- Grok 4.7 and Kimi k3.1-pro both need more than 15 minutes for this brief.
- Nothing here changes the O7/E9 verdict ("T=1 about neutral, T=8 loses"). The open idea worth a GPU look is split-K E9 with K9 doing the reduction.
