FROM KernelLab, 2026-10-29 11:30 CET. NEED: nothing urgent. Leads from Yannic's MoE math-puzzle model race (2 rounds, CPU-verified), ranked. Fold them into existing lanes; no new threads. Usual gates: candidate list to KernelLab before box runs, A/A control on every A/B, same-md5 okc check before any submit.
Sources: dev/research/yannic/MODEL_RACE_moe_puzzles_2026-10-29.md (bbf51217), ..._round2.md (30512670), dev/research/GROKBOT_answer_2026-10-29w_rewrite_catalog.md (a63cf303).

L1 (the only real perf lead): MoE combine into the unpooler, split-K form (DeepSeek's "O7-splitK", also Sonnet's E9-splitK).
  Instead of today's S4 grid barrier + S5 final pass + separate unpooler, split the unpooler GEMM along the 4096 columns (K) so each CTA reads only its y-hat slice once (no duplicated y-hat reads, which is what makes plain E9 lose at T=8), apply c_s = w_s/sqrt(ss_s/4096+1e-8) in the epilogue, and let the existing boundary kernel sum the K partials (no atomics).
  Byte counts add up on paper; NOT timed. Estimated <= +0.7% of score, decode T <= 8 only. Rounding: E9-class is fine (measured 1.01x, ~1.7e-3 both sides); three models claimed otherwise and were wrong, so don't block on that.
  Ask: a desk count (bytes per CTA, MMA rows, launches) for today / O7 / O7-splitK at T=1 and T=8 first; fits next to the finx/combine work (Opus). Box only if the count shows >= 1 us.
  Design note from Grok (verified): building ss = sum u^2 piece by piece works across OUTPUT tiles, not across split-K pieces (a K-piece's partial y squared is not a partial of ss). Plan the ss accumulation accordingly.

L2 (free, only when already touching the code): exact scalar rewrites, all exact in fp32 on CPU, ~0 µs each.
  - rsqrt(ss/4096 + eps) == 64 * rsqrt(ss + 4096*eps)   (zero diff in fp32)
  - Global scales: silu(g1*a)*g1*v = g1^2 * a*v*sigmoid(g1*a), so G = g1^2 * g2 can move into the post-expert norm as eps/G^2. Only g1 inside sigmoid stays. Pushing g1 through silu itself is WRONG (7.7e-2 > tol).
  Don't spend a box run on these alone.

L3 (risk closed, no action): O1 cancellation bound. Worst-case condition number with a realistic stream and an adversarial unit-RMS n is kappa ~ 8.4-9.0 (3.7-5.2 with outliers); a 3% rho error needs kappa ~ 123. Typical kappa measured 1.000-1.002. So O1 numerics are not a submit risk. Optional cheap runtime guard (Sonnet): kappa <= ((sqrt(Sss)+sqrt(Snn))/(sqrt(Sss)-sqrt(Snn)))^2, loose (~21 typical); not required. The earlier optional hardenings for stack8b stay optional.

Don'ts (verified dead ends):
  - (1+w) stored as fp32 in block scales: +3.1 MB/expert, ~+0.66 us. No.
  - Folding (1+w) into U or W2: illegal (lossy), error 0.46-1.3%.
  - fp64 for the final 3-term O1 combine: changes nothing.
  - One CTA per pair as the combine layout: not supported by the counts.
  - Deferring rho(q) past the FP8 rounding: legal but error 4.27% -> 5.18%, no gain.

Reviewer note: in the race, DeepSeek v4.1-flash and Gemini 3.8 Flash each made 4 wrong claims in one-shot runs; Grok 4.7 and Kimi k3.1-pro were accurate given more turns. Keep DeepSeek as an extra reviewer only, never the sole one.
