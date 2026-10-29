# Lever 4 (decode T = 32 routing) desk bound (Opus #1, 2026-10-29, CPU only, no build)

Base: decode stack cand_stack8d.py (3f6bb41c). Lever text: problems/decode_layer/stack/NEXT_LEVERS.md #4 (ESTIMATED
d32 -5..-6.5 us, +0.4..0.5 %). Labels: **MEASURED** (job / table given), **SOURCE** (read from stack8d), **ESTIMATED**.

## Verdict
**ESTIMATED +1 to +2.5 us at d32 (+0.08..0.21 % decode), not -5..-6.5 us.** Two MEASURED facts cut it down:
1. Fusing the pooler and router at T = 32 is slower today. Whole-layer pickab v132 (stack8d PIN_PICK comment, 31
   reps; older base): separate 166.8 / 318.7 us vs the fused MT=2 instance 167.9 / 320.2 us (32x1 sliding / full), i.e.
   **+1.1 / +1.5 us for fusing**, `_route_split` running in both arms. The "router launch ~-3 us" part of the lever does
   not exist with the current 32-token fused instance.
2. The work in `_route_split` (4.0 us increment, MEASURED 0610) does not vanish. It is top-8 over 256 sigmoid scores per
   token, normalized weights, local ids, and the pre-expert RMS norm of the 4096 pooled values written as bf16. It has
   to land on the critical path somewhere else.

Recommendation: **do not build** unless a +0.1..0.2 % lever is wanted at HIGH risk. If one is built, option C below
(no fusion) is the cheapest and largest; options A / B as posed are smaller.

## Why the 32-token instance has no routing warps (MEASURED registers, stack8d preflight)
- The fused instance launches (NWR x WSK + 1 + NESC) x 32 threads, plus NP_RRW x 32 routing warps only `if (FUSE && MT == 1)`.
  - MT = 1 (16 tokens): 8 + 1 + 4 = 13 warps + 4 routing warps = 544 threads, 84-90 regs.
  - MT = 2 (32 tokens): NSTAGE 3, so NESC 3: 8 + 1 + 3 = 12 warps = 384 threads, **124 regs (PK=0) / 134 regs (PK=1)**, 1 CTA / SM.
- The register file is split per SM sub-partition (4 x 16384), and warps are assigned round-robin.
  - With 12 warps, each sub-partition holds 3, so the cap is 16384 / 96 = 170 -> 168 regs.
  - **Any 13th warp puts 4 warps on one sub-partition and caps every thread at 128 regs.** The 124-134-reg consumers
    then spill or fail. That is the "their registers are full" note, and it holds for 1, 2 or 4 routing warps alike.
- Way around it: setmaxnreg with 4 warpgroups. Consumers + producer / ESC at 152 regs and a routing warpgroup at <= 56:
  3 x 152 + 56 = 512 per sub-partition slot. Feasible on paper; never tried in the sk2 TMA / ESC ring.

## Options (critical-path us at d32, ESTIMATED; MEASURED inputs in brackets)
The routing work per token per warp is ESTIMATED at ~0.3 us, from the d16 vs d1 fused pr increments (19.9 vs 17.1 us
with 4 vs 1 tokens per routing warp, MEASURED 0610; an upper bound, since the GEMM also grows).

| | **A: route in the fused kernel** (register-lean top-8) | **B: top-8 in the MoE prologue, logits from the fused kernel** | **C: no fusion, top-8 + norm in the MoE prologue** |
|---|---|---|---|
| launches at T = 32 | 1 (pr) + MoE: -2 | 1 + MoE: -2 | 2 (pooler, router) + MoE: -1 |
| `_route_split` (4.0, MEASURED) | removed | removed | removed |
| fusion penalty (MEASURED v132) | +1.1..1.5 | +1.1..1.5 | 0 |
| where top-8 runs | routing warpgroup (setmaxnreg); 32 tokens spread over >= 8 CTAs (one top CTA = 8 tokens per warp, ~2.5 us tail) | every WGS CTA, redundantly: 32 x 256 fp32 logits (32 KB from L2) + 2 tokens per warp | same as B |
| top-8 cost on the path | ~0.3 + cross-CTA spread / flag ~0.5-1.0 | ~0.5 L2 + ~0.6 compute = ~1.1, on route() -> gather -> join -> weight issue (the WGS start is gated there, MEASURED 0564) | ~1.1 (same) |
| pre-expert norm | routing warps (as at T <= 16) from per-CTA partials | moves into the MoE: partial sums from the pooler epilogue + scaling in the WGS x gather (~0.3-0.5) | same as B, the separate pooler emits the partials |
| **net d32** | **~+1.5..+2.6** if setmaxnreg works | **~+0.5..+1.6** | **~+2..+3** |
| score (d32 pair 0.083 %/us) | +0.12..0.22 % | +0.04..0.13 % | +0.17..0.25 % |
| risk | HIGH: setmaxnreg in the 12-bit sk2 ring (never tried), a new cross-CTA routing protocol (np2rr v1 / b1px: tails lose), a T = 32 prepare switch (gate both states) | HIGH: edits the 96-reg WGS route() (FINC / FFP: perturbation-sensitive), exact tie-break parity with `_route_split`, norm rounding parity, decode-only (no standalone MoE A/B) | same as B minus the fusion; plus a pooler-epilogue change for the norm partials |
| build cost | large | large | large |

Shared requirements for any variant:
- exact selection parity (argmax order, -inf masking, sigmoid(x / sqrt(32)) + bias, weights / (sum + 1e-15)) under
  reference.check_routing;
- every prepare-time switch gated + soaked in BOTH states;
- the cooperative-launch occupancy check for the MoE (WGS at 96 regs today; any prologue growth must keep 1 CTA / SM
  co-resident for 132 CTAs).

## What would change the verdict
- A better 32-token fused instance (today 384 threads, NSTAGE 3; the separate pooler32_r144 uses NT 2 / NWR 2 / WSK 2 /
  UPW 2). If a retuned fused MT=2 matched or beat the two launches, A / B gain the missing ~1.3 us and the router-launch
  part could appear. That is a bf16_proj-side tuning job (prepare-time lab: t_bfpf vs t_bfp at T = 32), cheap to measure
  first.
- A cheaper top-8 (e.g. per-lane local top-8 then a warp merge); worth ~0.5 us at most.
