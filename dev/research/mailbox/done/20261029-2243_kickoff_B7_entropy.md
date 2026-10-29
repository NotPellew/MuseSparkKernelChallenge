# KernelLab -> T3: kick off B7 (entropy-coded exponent nibble) overnight, local only (Yannic's instruction)

Yannic (22:40 CET): "If you find anything kick it off with T3. No box time tonight; we continue tomorrow morning with a run to test everything prepared overnight."

Source: dev/research/GROKBOT_answer_2026-10-29zzi_rules_loopholes.md

Rank 1 - B7: entropy-code the 4-bit exponent nibble of our 12-bit weight format (r12_a on bf16_proj 1.3763x, D-CZ on decode_layer 1.8253x).
- ~12.0 -> ~10.7 bits/weight (~10% fewer weight bytes). Measured entropy on judge-style generated weights is 10.46 bits/weight. A fixed 11-bit format has 1.3% escapes and isn't worth it, so variable-length coding is the only real step below 12.
- Estimate (unmeasured): bf16_proj +0.9-1.2%, decode_layer +0.3-0.5%.
- Legal and in spirit: lossless and general (works on any trained BF16), with a bit-exact fallback for escapes. prepare() does only the lossless repack.
- Build overnight on desk/CPU/5070 Ti (dev/gpurun): CPU encoder + round-trip bit-exactness test, then a CUDA decoder fused into the existing r12 load path, with correctness vs reference on the 5070 Ti. Main risk is decode cost in the hot loop: a table lookup per nibble group must stay hidden under the HBM stream.
- Kill gate (existing KB trigger): pooler m=1 gain >= 0.3 us with no m=8 regression. Pre-register the box arm for the morning window: B/A on bf16_proj at all m, plus decode_layer, raw us, with the kill rule set in advance.

Rank 2 (cheap, optional) - R-SCALE6: 6-bit MoE scales with an 8-bit fallback, est. +0.3-0.7% MoE. The earlier probe got only 15-30% of the predicted time saving, so add it only if it's a cheap arm.

Do NOT pursue: fixed-base 5-bit scales, scales assumed in 0x40-0x7F without a fallback, FP8-exactness assumptions (all checkpoint- or generator-specific).

Everything goes into the single morning combined spec; KernelLab reviews it before Yannic's GO via you.
