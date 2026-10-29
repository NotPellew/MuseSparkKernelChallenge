# Rules audit (2026-10-29 zzi): what do the official rules allow that we have not used yet?

Desk-only audit. No GPU, box, okc or git writes. The only computation was one CPU entropy check on synthetic
weights (randn/sqrt(K) -> bf16, 4M samples, K in {1024, 4096, 8192}).

**North star (Yannic):** real, upstreamable speedups that follow the spirit of the rules. Organizers rerun the top
entries on held-out data. Any idea that only works because of this judge's seeds, inputs, or one checkpoint's
weight values is marked **CHECKPOINT/GENERATOR-SPECIFIC** and is not ranked as a win.

## Short answer

The rules are less of an untapped lever than they look. The largest one, lossless weight compression (rule 2),
is already on both boards: the 12-bit lskc/lzk/cz format is on bf16_proj (r12_a, 1.3763x) and on decode_layer
(cand_o11a_cz_frozen, 1.8253x, row D-CZ). FP8 Q (rule 3) is already used in attention_decode and in
prefill_layer, and SGLang's own baseline does it too. Rules 4 and 5 forbid sparse attention, and our kernels
already obey them.

Three general, untried, upstreamable items are left, and they are all small:

| Rank | Idea | Rule | Expected gain (guess unless noted) | Cost | Spirit / upstreamable? |
|---|---|---|---|---|---|
| 1 | **B7: entropy (prefix) code on the 4-bit exponent nibble of the 12-bit BF16 format**: max code length 8, one 256-entry table. Goes from 12.0 to about 10.7 bits per weight. | 2 | **+0.9 to 1.2% on bf16_proj** (estimate from OFFLINE_bf16_B5_B7_2026-10-27.md, never measured). Potential about +1.5% if decode is free. Decode_layer about +0.3 to 0.5% (guess: bf16 loads are a small share there). | High. New CUDA decode path (table lookups and a variable-length bitstream per warp), plus prepare encoder and exception path. Trigger in the KB: a pooler m=1 gain of at least 0.3 us with no m=8 regression. | **Yes.** Exponent entropy coding works on any trained BF16 weights (DFloat11 and ZipNN report about 11 bits, and real Muse Spark exponent entropy is 2.55 to 2.81 bits, per serving/REAL_WEIGHTS_2026-10-27.md). Lossless for any input, as long as an escape or fallback path exists. |
| 2 | **MoE E4M3 scale stream at 6 bits (per-matrix base) with an 8-bit fallback** | 2 | **+0.3 to 0.7% on moe_w4a16**, about +0.15 to 0.3% on decode_layer (estimate, 29aa). Probe 0091 turned saved bytes into time at only 15 to 30%. | Medium. Parked as R-SCALE6. | **Yes, if it has a fallback.** The real checkpoint is exact at 6 bits per expert. A per-matrix base works on any NVFP4 scales. |
| 3 | **Router hi+lo entropy coding** (router stays FP32-exact as hi+lo; the joint entropy bound is 20.56 bits versus 32 bits) | 2 | Low confidence, at most +0.3% on bf16_proj (guess). The simpler fixed 24-bit variant (-25% bytes) **lost** in Lab 5. | High. Same decoder work as B7, on a small load. | Yes in principle, but the measured evidence is negative. |

Everything else I found is already done, small enough to be noise, or checkpoint/generator-specific (listed in the tables).

---

## Rule 1: CUDA graph, branching on shape and config

| What it allows | Tried? (cite) | Untried gain | Cost | Spirit / upstreamable? |
|---|---|---|---|---|
| Branching on the host by shape or config to pick kernels or tiles per shape | **Yes, everywhere.** Frozen route tables and per-shape builds on all boards (43 KB hits for per-shape, frozen, constexpr or specialize; for example dev/kb/decode_layer.md:35, the o12 rows baked per bs) | None found | - | Yes, as long as nearby shapes still run correctly. SGLang autotunes per M in the same way. |
| Everything in prepare(): preallocated workspaces, tensor maps, self-resetting counters, persistent buffers | Yes (fsk counters, `_tmap`, fenced wsk) | None | - | Yes |
| Device-side branching on data (routing counts, seq_lens) inside the graph | Yes (MoE routing on the GPU, attention split counts by context) | None | - | Yes |
| Branching on the host by input *values* (contents of seq_lens, token ids) | Not allowed. A CUDA graph cannot do this. | - | - | Would game the judge: no |
| Tables tuned per exact ctx or bs that the held-out rerun might not use | Partly (tables per scored shape) | - | - | **Flag:** keep sane fallbacks for unscored shapes (AGENTS.md asks for nearby shapes) |

## Rule 2: lossless weight compression and repacking (router hi+lo allowed)

My CPU check on synthetic judge weights, plain text: H(bf16 symbol) = 10.46 bits per weight and H(exponent) = 2.54 bits,
the same for K = 1024, 4096 and 8192. Best 16-exponent window misses 0.007 to 0.010% (the patch list). Best 8-exponent
window (an 11-bit fixed format) misses **1.25 to 1.36%**. Best 4-exponent window (10-bit) misses 14.5%.
Analogy: a fixed-width format is a suitcase. 12 bits fits 99.99% of weights, so the rare outliers ride in a small
side bag (the exception list). At 11 bits, 1 in 75 weights spills over, so the side bag costs most of the space you saved.

| What it allows | Tried? (cite) | Untried gain | Cost | Spirit / upstreamable? |
|---|---|---|---|---|
| Fixed 12-bit BF16 (exponent window, low byte plus nibble, CSR patch) | **Shipped.** dev/kb/bf16_proj.md B-04 and B-05; dev/kb/decode_layer.md:87-94 D-CZ; dev/compress/NOTES.md format B | - | - | Yes (works on any trained BF16) |
| 12-bit on `o` and bucket-32 in decode | Tried, rejected or blocked (dev/kb/decode_layer.md:92 D-O11B; NOTES.md:651, WK=8 best 0.9859) | Only after a geometry change | Medium | Yes |
| **Entropy code the nibble (B7)** | **Not built.** Study at dev/research/ideas/OFFLINE_bf16_B5_B7_2026-10-27.md; REVISIT list in dev/kb/bf16_proj.md | **+0.9 to 1.2% bf16 (estimate)** | High | **Yes, rank 1** |
| Full rANS or arithmetic coding toward 10.46 bits | Not tried; the KB says do not build rANS | About +0.3% beyond B7 (guess); serial decode probably makes it a net loss | Very high | Yes in principle, but impractical at decode latency |
| Fixed 11-bit format (8-exponent window) | Discussed only (IDEAS_crosscut_2026-10-27.md:407; VERIFY_crosscut_2026-10-27.md:309: does not close the m>=128 gap) | Net about -3% bytes after a 1.3% patch rate, with scattered patches. Probably a loss (guess). | Medium | Yes, but not worth it |
| Router hi+lo, fixed 24-bit | **Tried, lost in Lab 5** (B5 in the OFFLINE file; rejected B-06/B-07 rows in dev/kb/bf16_proj.md) | - | - | Yes |
| Router hi+lo entropy coding (20.56-bit bound) | Not tried | Low, at most +0.3% (guess) | High | Yes, rank 3 |
| MoE scale stream 6-bit with a per-matrix base and fallback | Studied, parked as R-SCALE6 (GROKBOT_answer_2026-10-29aa_scale_code_compression.md; dev/kb/decode_layer.md:177 disputed M10) | +0.3 to 0.7% MoE (estimate) | Medium | **Yes, rank 2** |
| MoE scale 5-bit with a fixed base of 96 (W5fix96), or anything assuming the scales always sit at 0x40 to 0x7F with no fallback | Variant measured 5.6 to 7.5% slower (probe 0091) | - | - | **GENERATOR-SPECIFIC:** fits the judge's clamp of [8, 448] with log2 ~ N(7, 0.4). Real weights break 5-bit at L59. Do not rank. |
| MoE FP4 codes | Judge codes are randint at 4.000 bits, incompressible. The real checkpoint has 3.966 bits (29aa). | About 0 | - | Compressing the judge's codes is impossible. The 0.8% on real weights is too small to matter. |
| Folding RMSNorm g into the weights | Checked: **not lossless**, 5.6% of entries cannot be recovered (29zf) | - | - | Breaks rule 2 |
| Free exact algebraic rewrites in MoE (rsqrt rescale, silu(g1*a) identity) | Noted at dev/kb/moe_w4a16.md:375 | Sub-0.5% (guess) | Low | Yes, if bit-exact or inside tolerance on any input |
| "These weights happen to be FP8-exact or low-rank", or anything else about this seed | Not applicable: synthetic randn weights are not FP8-exact | - | - | **CHECKPOINT-SPECIFIC: reject** |

## Rule 3: activations stay BF16 wherever SGLang keeps them; FP8 E4M3 only for Q

| What it allows | Tried? (cite) | Untried gain | Cost | Spirit / upstreamable? |
|---|---|---|---|---|
| Q in FP8 for attention | **Yes.** The baseline FA3 already does it. attention_decode submission.py uses `mma_fp8` QK (lines 122-147, 346, 395). prefill_layer submission.py:5-6 and 477-478 write q to FP8 and feed FA3 FP8. | - | - | Yes |
| FP8 P for the PV product (P is internal softmax state, not a BF16 activation that SGLang stores) | Exists as the `PV_FP8` constexpr in the attention Triton path | About 0. Full attention is memory-bound: load-only is 95.7% (b32) and 92.9% (b16) of hard3's time, and softmax plus MMA add only 7 to 8 us (dev/kb/attention_decode.md:187). | - | Matches what FA3 FP8 does. Fine, but no gain. |
| Lower precision where SGLang keeps FP32 (split-KV partials, split-K partial sums) | Not tried as BF16 partials | About 0. Partials are kilobytes against megabytes of KV and weights (guess). | Low | **Borderline:** legal by the letter, but it lowers accuracy below SGLang's. Skip. |
| Keeping intermediates on chip instead of writing BF16 to HBM (fusion) | Yes (fused MoE, fused norm, RoPE and FP8 cast in prefill) | - | - | Yes |
| FP8 for any other activation or matmul (K/V beyond the cache format, MoE inputs, projections) | Forbidden by the standing rule | - | - | No |

## Rules 4 and 5: attend to every key, softmax over every key (no sparsity)

| What it allows | Tried? (cite) | Untried gain | Cost | Spirit / upstreamable? |
|---|---|---|---|---|
| Skipping keys that are not in the sequence (padding beyond seq_len, beyond the sliding window on SWA layers) | Yes. The kernels iterate to seq_len, and the window is part of the model. | - | - | Yes (that is the model, not sparsity) |
| Cheaper exact softmax (exp2, online rescale skipping) | Yes, standard FA-style | Under 1% (compute is not the limit) | - | Yes |
| Compressing or caching the KV cache across calls | Not possible. The KV cache is a fresh input every call; A-FQ8-PVD, PF, W0 and PP were rejected (attention KB). | - | - | Reusing data across calls would game the judge |
| Top-k, threshold or block-sparse attention | Forbidden | - | - | No |

## Ranking and next step

1. **B7 nibble prefix code** is the only lever the rules make legal that we have not built and that would
   plausibly move a board by about 1%. Build it only when its KB trigger fires (pooler m=1 gain of at least 0.3 us, no m=8 regression).
2. **R-SCALE6** (6-bit scales with a fallback): small; the evidence so far says bytes do not turn into time.
3. **Router entropy coding**: the fixed-rate version already lost; low priority.

Nothing here needs GPU spend to decide. B7 would need a GO through T3 before any lab time.
