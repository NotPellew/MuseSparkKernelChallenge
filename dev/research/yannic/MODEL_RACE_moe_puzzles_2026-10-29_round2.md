# Model race, round 2: MoE rearranging puzzles (2026-10-29)

Round 2 of [[MODEL_RACE_moe_puzzles_2026-10-29]]. It uses the same stripped brief (puzzles 1–6 with your folded answers removed, plus P7 = O7 vs E9 and P8 = the O1 error bound), so the answers can be compared directly. What changed:
- Grok 4.7 and Kimi k3.1-pro got about 35 min each instead of 15.
- Every model had to write one puzzle at a time, with the final answer first.
- Sonnet and DeepSeek v4.1-flash ran again as repeat samples.
- Gemini 3.8 Flash was added through AGY.

Everything ran as headless CLI sessions on your PC, with no tools. Nothing ran on okc, the H200, a GPU or GitHub. I checked every claim that could be checked on the CPU, using `rewrite_check_v2.py --sim fp32 --bf16-inputs --tol 0.015` and small numpy scripts. I also reused the round 1 logs where a claim repeated something round 1 had already measured.

Files: `model_race_2026-10-29_round2/`
- `BRIEF.md` (copied unchanged from round 1)
- `ADDENDUM_oneshot.md` and `ADDENDUM_chunked_first.md`
- `run_oneshot.sh` and `run_chunked.sh`
- `<model>/answer.md`, `err.log` and `status.txt`, plus `turns.log` for the chunked runs
- `verify/run_checks.sh` + `checks_summary_raw.txt`, `p8_round2.py` + `.log`, `p8_adversary.py` + `.log`

## Who ran

| model | how | run time | output | result |
|---|---|---|---|---|
| **Sonnet** (repeat) | `env -u ANTHROPIC_API_KEY claude -p --model sonnet` (subscription; no API, no Opus) | **265 s** | 19.1 KB, 28 claims | finished, one shot |
| **DeepSeek v4.1-flash** (repeat) | `opencode run -m opencode-go/deepseek-v4.1-flash` | **195 s** | 29.4 KB, 34 claims | finished, one shot |
| **Gemini 3.8 Flash (High)** (new) | `agy --model gemini-3.8-flash-high --sandbox --print-timeout 35m -p` | **204 s** | 20.0 KB, 8 claims | finished, one shot. AGY ran headless with no problems |
| **Grok 4.7** | `grok -m grok-4.7 --tools ""`, one puzzle per turn, `-c` to continue | **2101 s** (cap) | 43.2 KB, C1–C50 | **all 8 puzzles.** The cap hit during the final "Claims list" turn (exit 124 after 45 s). The claims are numbered inline, so nothing is lost |
| **Kimi k3.1-pro** | `kimi -m kimi-code/k3.1-pro -c -p --output-format stream-json`, one puzzle per turn | **2103 s** (cap) | 20.9 KB, C1–C22 | **puzzles 1–7.** The P8 turn timed out at 439 s with no text. Each turn's text was saved, and context carried across turns: the claim numbers continue and later turns refer back to C4/C14 |

Per-turn times (s), puzzles 1 to 8:

| | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | Claims |
|---|---|---|---|---|---|---|---|---|---|
| Grok | 164 | 159 | 251 | 127 | 209 | 326 | 347 | 473 | 45 (cut) |
| Kimi | 232 | 223 | 188 | 112 | 158 | 297 | 454 | 439 (cut) | — |

Not run:
- **DeepSeek v4-flash**: unavailable. I retried it once as asked and got `Upstream request failed: Model is unavailable` (exit 1 after 2 s).
- **DeepSeek v4-pro**: excluded by you.
- **Codex**: excluded by you because of usage limits. It was never started, and the ChatGPT/Codex apps on your PC were left alone.
- **Argon**: skipped as you asked (AGY offers it, but it wasn't used).

Comparability caveat: Grok and Kimi ran multi-turn with about 35 min each. Sonnet, DeepSeek and Gemini ran one shot and finished in 3–4.5 min. So the scoreboard compares answers, not equal compute.

## Scoreboard

✓ = correct and complete · ✓+ = beyond your folded answer · ◐ = right but incomplete, or one wrong sub-claim · ✗ = wrong · — = no answer

| puzzle | Sonnet | DeepSeek v4.1-flash | Gemini 3.8 Flash | Grok 4.7 | Kimi k3.1-pro |
|---|---|---|---|---|---|
| 1 scales out of the sums | ✓ (≈97 M saved) | ✓ (≈100.7 M → 3.16 M) | ◐ (says the block scales "cannot factor out"; misses factoring per 16-block) | ✓ (exact 97,505,280) | ✓ (exact 97,505,280) |
| 2 which $g$ passes silu | ◐ **(regressed: now says the gate copy can't pass)** | ◐ (up-half $g$ only, same as round 1) | ◐ (up-half $g$ only) | **✓+** ($g^2 a\,v\,\sigma(ga)$, with a hand check of the false variant: 17%) | **✓+** ($g^2 A V \sigma(gA)$) |
| 3 norm absorbs scales | ✓ ($G=g_1g_2$) + exact $64\cdot\mathrm{rsqrt}$ fold | ✓ ($\lambda=g\,g_2$, $\epsilon$ swap) | ✓ ($C=g\,g_2$) | **✓+** ($g^2g_2$, $\mathrm{sign}(g_2)$, zero-scale case) | **✓+** ($g^2g_2$, sign, zero-scale case) |
| 4 merge $p$ with rsqrt | ✓ | ✓ | ✓ | ✓ | ✓ |
| 5 tail + barrier | ✓ (per-pair, not grid-wide) | ◐ ("one CTA per pair" is a bad idea, see mistakes) | ✓ | ✓+ (the last tile writes its own lanes at once; split-K partial squares don't add up) | ✓ |
| 6 where $(1+w)$ goes | ✓ | ✓ | ◐ (exact epilogue ✓, but also offers an illegal approximate fold into $U$) | ✓+ (prices the fp32 block-scale fold: +3.1 MB/expert) | ✓ (exact op count $3PD$ vs $3PD+TD$) |
| 7 O7 vs E9 | ✓ (E9 < O7 at both T; measure S4+S5 first) | ◐ (new O7-splitK idea, but repeats the round 1 rounding error) | ◐ (verdict ok; E9 error numbers wrong) | ◐ ("today cheaper at both" is defensible; "E9 not the same rounding class" was refuted in round 1) | ✓ (E9 < O7 at T=1, neither proven; byte tables right) |
| 8 O1 error bound | ✓ (thresholds 120 / 2.2e4 / 1.5e5; new $\kappa_{abs}$ bound) | ◐ (exact κ form ✓; "1% → κ≈200" and the fp64 insurance are wrong) | ◐ (κ ≈ 2/η² ✓; typical κ "1.2–2.5" is wrong) | **✓+** (worst case κ ≈ 9 for any unit-RMS $n$, **verified**) | — (timed out) |
| **checked claims wrong** | 1 (P2 negative claim) | 4 | 4 | 1 (+ minor $2^{-8}$ vs $2^{-9}$) | 0 |

**Ranking for round 2:**
1. **Grok 4.7.** It reached ✓+ on puzzles 2, 3, 5, 6 and 8, gave the best new verified result (the κ adversary), and made one wrong claim.
2. **Kimi k3.1-pro.** Clean and careful, with 0 wrong claims and ✓+ on 2 and 3, but it didn't finish P8.
3. **Sonnet.** Fast and still solid, but it lost its own round 1 headline insight ($g^2$).
4. **DeepSeek v4.1-flash.** Most bookkeeping, and the most wrong numbers.
5. **Gemini 3.8 Flash.** Fast, but the thinnest answer (8 claims) and 4 errors.

## Round 1 vs round 2 (repeated models)

| | Sonnet r1 | Sonnet r2 | DeepSeek v4.1-flash r1 | DeepSeek v4.1-flash r2 |
|---|---|---|---|---|
| run time | ~5 min | 265 s | ~5 min | 195 s |
| claims | 20 | 28 | 39 | 34 |
| P2 $g^2$ insight | **found** | **missed** | missed | missed |
| P3 scale that leaves | $g_1^2g_2$ | $g_1g_2$ | $g_2$ | $g\,g_2$ |
| P7 verdict | bf16 ŷ, split-K idea | E9 < O7 at both T, neither good at T=8 | split-K idea | O7-splitK > E9 (T=1) > today |
| P7 E9 rounding | "same class" ✓ | not restated | "√8× worse" ✗ | **"√(8T)× worse" ✗ again** |
| P8 κ | typical κ right | adds $\kappa_{abs}\le((A+B)/(A-B))^2$ | exact κ identity | the same identity as $(1+t)/(1-t)$ |
| P8 thresholds (3% in ρ) | 120 seq, 5e4–6e4 tree | 120 seq, 2.2e4 blocked, 1.5e5 probabilistic | 120 seq, ~5e4 tree | 123 seq, 5.6e3 split-K, 7.8e4 pairwise |
| wrong claims | 0 | 1 | 1 | 4 |

Grok and Kimi also ran in round 1, but with 15 min, one shot:
- **Grok** wrote only part of P1 in round 1. In round 2 it answered all 8. Its P1 count matches what Sonnet got in round 1.
- **Kimi** produced no answer in round 1, although its reasoning trace found $g^2$ and then dropped it. In round 2 it wrote $g^2$ down as C4.

What the repeats show:
- **Sonnet's best round 1 insight wasn't reproducible.** With the same prompt it found $\mathrm{silu}(ga)\,gv=g^2av\,\sigma(ga)$ once in two runs. The rest of its answers were stable: it was right on puzzles 4–8 both times, and its P8 thresholds are the same order.
- **DeepSeek is consistent in its mistakes too.** It missed $g^2$ in both runs and made the E9 rounding error ($\sqrt{8T}$) in both runs. It also added new errors in round 2.
- With the extra time and chunking, **Grok and Kimi both found $g^2$ on their own**. Three of the five round 2 answers that got that far missed it, so it's a real discriminator.

## Verification

| # | claim (who) | check | result | verdict |
|---|---|---|---|---|
| R1 | $\mathrm{rsqrt}(ss/4096+\epsilon) = 64\,\mathrm{rsqrt}(ss+4096\,\epsilon)$ (Sonnet) | rewrite_check | fp64 rel err **0**; fp32 sim lhs = rhs = 6.6e-8, lhs vs rhs **0** | **exact, bit-identical in fp32 sim** (4096 is a power of two) |
| R2 | scale `inter` by λ and use $\epsilon\lambda^2$ (Sonnet) | rewrite_check, λ ∈ [0.25, 4] | sympy PROVED; 2.9e-7 | **proven exact** |
| R3 | Gemini: $(1+w)$ moved approximately into $U$: $\mathrm{rmsnorm}(y\odot w)\approx\mathrm{rmsnorm}(y)\odot w/\mathrm{rms}(w)$ | rewrite_check | $w\sim1\pm0.1$: **4.6e-3**; $w\sim1\pm0.3$: **1.3e-2** (close to the 1.5e-2 tolerance) | **not exact**, as Gemini says. Its "0.1–0.5%" holds only for narrow $w$. It is also **illegal**, because it rewrites the stored 12-bit $U$ |
| R4 | Gemini P6: $(1+w)$ in the register epilogue, $\mathrm{mm}(i,W_2)\odot w = \mathrm{mm}(i, W_2\odot w)$ | rewrite_check | fp64 0; 2.6e-7 | exact (as math; the legal version is the epilogue scale) |
| R5 | DeepSeek: $\kappa=(1+t)/(1-t)$, $t=2\lvert S_{sn}\rvert/(S_{ss}+S_{nn})$ for $S_{sn}<0$ | `p8_round2.py`, 7 cases | equals the definition in every case (1.0017, 6.5872, 3.7240, …) | **proven** (and the algebra is one line) |
| R6 | Sonnet: $\kappa_{abs}\le\left(\frac{A+B}{A-B}\right)^2$, $A=\sqrt{S_{ss}}$, $B=\sqrt{S_{nn}}$; ≈23 typical, ≈7.5 with outliers | `p8_round2.py` | bound 20.5–21.4 typical, 6.4–7.1 with outliers; actual κ_abs 1.29–6.60; the bound held every time | **confirmed** (valid, and about 3–15× loose) |
| R7 | typical κ: DeepSeek ≈1.02, Sonnet κ_abs ≈1.6, Gemini κ "1.2–2.5" | `p8_round2.py` + round 1 V15 | κ = 1.000–1.002, κ_abs = 1.29–1.49 | DeepSeek ✓, Sonnet ≈✓, **Gemini ✗** |
| R8 | DeepSeek: std of $S_{sn}$ ≈ 37 | 2000 random $n$ | **37.6** | ✓ |
| R9 | "1% cancellation": DeepSeek κ ≈ 200, Gemini κ ≈ 2/η² ≈ 2e4, Grok κ_abs = 1e4 | algebra + round 1 measurement (1.2e4) | with $\eta=\lVert s_1\rVert/\sqrt{S_{ss}+S_{nn}}=0.01$: $\kappa=(2-\eta^2)/\eta^2=2\cdot10^4$. DeepSeek's 200 is the $\lVert s_1\rVert^2=1\%$ reading | **Gemini ✓, Grok ✓ (order), DeepSeek ✗** (its "bound 12× pessimistic" follows from the wrong κ) |
| R10 | DeepSeek insurance: do the 3-term combine in fp64 | `p8_round2.py`, cancellation 1e-2 and 1e-3 | rel err with fp32 combine = rel err with fp64 combine (0.0141 = 0.0141, 0.793 = 0.793) | **refuted**: the error comes from the three 8192-term sums, not from the final add |
| R11 | **Grok C48: with $s$ fixed, the worst unit-RMS $n$ gives κ_abs ≈ 8–10 (Lagrange λ ≈ 0.14); ×10 outliers don't help an adversary** | `p8_adversary.py`, exact KKT solution | typical $s$: **λ = 0.142–0.145, κ = 8.4–9.0**; with outliers κ = 3.7–5.2; Grok's $s_c^2=1$ toy gives 8.6 | **confirmed, to the digit** |
| R12 | E9 vs today, rounding: DeepSeek "today 3e-5, E9 √(8T)× ≈ 1e-4", Gemini "≈1e-4 difference", Grok "not the same rounding class" | round 1 `e9_8pairs.log` (8 equal pairs) | lhs 1.681e-3, rhs 1.696e-3 (**1.01×**), lhs vs rhs **2.4e-3** | **all three wrong**. Both sides sit at the bf16 floor (~1.7e-3), in the same class. Sonnet r1 and Kimi r2 had it right |
| R13 | P8 3%-threshold, sequential: Sonnet 120, DeepSeek 123, Gemini 123, Grok 121–125 | $0.06/\gamma_{8191}$ | 122.8 | ✓ (all four agree). Round 1 measured that the real threshold is about $10^4\times$ higher |

The checks I dropped as not meaningful on CPU: O7-splitK byte totals and Grok's fp32-scale byte count (pure arithmetic, I recomputed them by hand: 4096·256·3 = 3,145,728 B ✓, 3.15 MB / 4.8 TB/s = 0.66 µs ✓). Microsecond estimates for MMA and L2 can't be checked without the GPU.

## New correct insights (not in round 1)

1. **There's a hard ceiling on κ for real streams (Grok C48, verified R11).** Fix $s$ (reference-like) and let an adversary pick any unit-RMS $n$ to minimise $\lVert s_1\rVert$. The KKT solution is
$$n_c=-\frac{\alpha_c\beta_c s_c}{\beta_c^2+\lambda},\qquad \lambda\approx0.14,$$
   and it reaches only $\kappa\approx 9$ (about 4–5 when $s$ has ×10 outliers). So the 3%-in-ρ threshold (κ ≈ 123 even for the pessimistic sequential bound, and about 1e6 as measured in round 1) **can't be reached by any $n$ of normal size**. It would need an adversarial *stream* $s$, not just bad attention output. That's a stronger "not reachable" than round 1's measured 6.6 for anti-aligned $n$.
2. **A cheap a-priori κ guard from two norms (Sonnet, verified R6):**
$$\kappa\le\kappa_{abs}\le\left(\frac{\sqrt{S_{ss}}+\sqrt{S_{nn}}}{\sqrt{S_{ss}}-\sqrt{S_{nn}}}\right)^2$$
   The kernel already has $S_{ss}$ and $S_{nn}$, so a runtime check costs nothing. Typical value ≈21, ≈7 with outliers. It's valid but loose. It breaks down only when $\lVert\alpha s\rVert\approx\lVert\beta n\rVert$.
3. **Closed form for cancellation (Gemini, verified R9; DeepSeek gives the same thing as $(1+t)/(1-t)$, R5):** under full anti-alignment
$$\kappa=\frac{2-\eta^2}{\eta^2}\approx\frac{2}{\eta^2},\qquad \eta=\frac{\lVert s_1\rVert}{\sqrt{S_{ss}+S_{nn}}}$$
   So "cancels to 1%" means κ ≈ 2e4. That matches round 1's measured 1.2e4 and explains why the "1%" stress test (E19b) sits where it does.
4. **The 1/4096 fold is bit-exact (Sonnet, R1):** $\mathrm{rsqrt}(ss/4096+\epsilon)=64\,\mathrm{rsqrt}(ss+4096\epsilon)$. The fp32 sim gives 0 difference, so the mean's division can go into a constant $4096\epsilon$ for free. It's tiny, but it's free and exact.
5. **What the widened-scale fold of $(1+w)$ costs (Grok C35):** storing $s_2[i,b](1+w[i])$ as fp32 adds $4096\cdot256\cdot3=3{,}145{,}728$ B per expert, about **0.66 µs** of extra weight traffic per expert at 4.8 TB/s. That's far more than the 4096 multiplies it saves, and it's illegal anyway.
6. **A trap for split-K partial sums of squares (Grok C26):** $\sum_{\text{tiles}}\sum_{i\in\text{tile}}u_i^2$ works for *output* tiles only. Squares of split-K partials don't add up: $(\sum_k p_k)^2\ne\sum_k p_k^2$. Any split-K version of the W2 GEMM has to finish the K reduction before squaring.
7. **The last tile doesn't wait (Grok C27, also Sonnet r2):** the tile that completes $ss_s$ can scale and store its own lanes immediately. Only the *other* tiles need the published $c_s$. The dependency is per pair, not grid-wide.
8. **Negative result (R10): fp64 for the final combine $S_{ss}+2S_{sn}+S_{nn}$ buys nothing.** The error comes from the three 8192-term fp32 sums. Only pairwise or split-K summation (or fp64 accumulation of the sums themselves) helps.
9. **Idea, not verified: O7-splitK (DeepSeek).** Each unpooler CTA takes a K-slice of $\hat y$ (8 pairs × 32 lanes) and its 48 KB of $U$, builds partial $f$, and adds it atomically. That gives totals of about 6.4 MB (T=1) and 7.4 MB (T=8) with no 128× reread of ŷ. The byte arithmetic is right. It still needs $ss_s$ to be complete first, so a kernel boundary stays (DeepSeek's "1 launch" is wrong), and nobody has timed it. It's the only P7 variant so far that doesn't multiply activation traffic.

## Mistakes

**Sonnet**
- **P2:** "the gate-half copy of $g_1$ cannot move past silu". That's false as stated, because $\mathrm{silu}(ga)=ga\,\sigma(ga)$ releases a second linear $g$. Sonnet itself proved this in round 1. As a result P3 gives $G=g_1g_2$ instead of $g_1^2g_2$.

**DeepSeek v4.1-flash**
- **P7:** "today's $f$ error is $2\text{e-}3/\sqrt{4096}\approx3\text{e-}5$; E9 is $\sqrt{8T}$ times larger (≈1e-4)". Both numbers are wrong. Relative L2 error doesn't shrink by $\sqrt K$, and both sides measure about 1.7e-3, a 1.01× ratio (R12). This is the same mistake as round 1, C31.
- **P8:** "1% cancellation → κ ≈ 200, so the bound is 12× pessimistic". Under the usual norm reading κ ≈ 2e4 (R9), so the calibration is off by about 100×.
- **P8 insurance:** "the fp64 3-term combine removes the last-mile cancellation entirely". It has no effect (R10).
- **P5:** "pair-per-CTA (best)". At T=1 that's 8 CTAs, each streaming a whole ~9 MB W2 expert on its own. One SM can't get anywhere near the ~6 µs all-SM streaming floor, so this would be far slower. The per-pair flag scheme it also gives is fine.
- **P1:** "the codes still go through the same 4-bit tensor-core path". H200 has no FP4 MMA (minor).

**Gemini 3.8 Flash**
- **P1:** "block scales cannot factor out". They factor out of every 16-element block. It counts only the $g$/$g_2$ saving (50.3 M) and misses the further 47 M.
- **P6:** offers an approximate fold of $(1+w)$ into $U$ as option 2. It's illegal (it changes stored weights), and its error is 0.46–1.3% depending on how wide $w$ is (R3).
- **P7:** E9 vs today differs by "≈1e-4". Measured: 2.4e-3 (R12).
- **P8:** typical κ "1.2–2.5". Measured: 1.000–1.002 (R7). The statement "attention is trained to reinforce the stream, so ⟨s,n⟩ ≥ 0" is unsupported speculation.
- Only 8 claims in total. Many sub-claims had no number.

**Grok 4.7**
- **P7 C39:** "E9 is not the same rounding class as O7". Round 1's measurement says it is (1.01×, R12). It also gives bf16 unit roundoff as $2^{-8}$; for round-to-nearest it's $2^{-9}$.
- P7 byte tables assume fp32 $m$ and ŷ everywhere. That's stated, but it makes O7/E9 look 2× worse than with a bf16 ŷ store.
- The final claims list was cut by the cap (the inline C1–C50 are complete).

**Kimi k3.1-pro**
- No wrong claims found in P1–P7. P8 has no answer: the turn timed out after 439 s with no text, because Kimi still emits its text only at the end of each turn.

## Bottom line

- With 35 min and one puzzle per turn, **Grok went from 1 partial puzzle to the best answer**, and **Kimi went from nothing to a clean 7/8**. The 15 min one-shot setup was what sank them in round 1.
- **Sonnet's $g^2$ insight showed up in 1 of 2 runs.** It's worth keeping in the catalog, but a single Sonnet run won't reliably find it. Three models found it in total: Sonnet r1, Grok r2 and Kimi r2.
- **Most useful new fact:** for any normal-sized $n$, κ ≤ ≈9 against a real stream. So the O1 bound question is closed unless $s$ itself is adversarial.
- **Repeated error to watch for:** claims about E9 rounding. Three of five models got them wrong this round. The measured answer stays "same class, about 1.7e-3, 1.01×".
