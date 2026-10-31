# Exact scaled FP4 -> BF16 decode (astra.md idea 3: bases s and 1.5 s) - milestone 1, CPU (Sonnet 5.5 sub-agent, 2026-10-31 11:45 UTC)

Everything is in `dev/research/exact_scaled_decode_2026-10-31/` (README.md = full report, receipts/, `run_all.sh` reproduces). CPU only; no H200, no candidate import, no fixture. Status: **proof done, direction not competitive on the measured instruction ledger, NOT closed.**

## TRIED (labels: MEASURED = receipt in that dir; CLAIMED/DERIVED = not measured)
| id | what | result | label |
|---|---|---|---|
| ESD-1 | exactness of the CURRENT WGS conversion (rnx2w ae0e81fb dq4-DQ7 + PRMT/IMAD inflated scale 0x5C005C00 + HMUL2 + TWO62), base per-step loop and KPERM3 loop, through the candidate's own packer | bit-exact `bf16(e2m1*e4m3*2^-62)` incl. signed zero, 0 mismatches / 0 non-finite on all accepted scale bytes 0x08..0x7E x 16 codes x all lane roles; 19 mutation/layout controls rejected; out-of-domain bytes (0x00-0x07, 0x7F+, negative) are WRONG, so `_ma_scales_prmt_exact` is load-bearing | MEASURED (CPU emulation; hardware denormal/-0 behaviour CLAIMED from SASS `HMUL2.BF16_V2` + KPERM3 sm_120 fixture) |
| ESD-2 | Sequence B: exact direct reconstruction (per-scale PRMT register tables of the 8 magnitudes from bases `s`, `1.5 s`, exponent adds; sign by OR; prepare re-encodes nibbles in-word, same bytes, K order/gather untouched) | bit-identical to the current path (all 256 scale bytes), 12 mutations rejected | MEASURED (CPU) |
| ESD-3 | stage ledger B vs current (static SASS, judge nvcc 13.0, sm_90a, per 256-K stage per thread) | decode ops **391 vs 223 (KPERM3) / 247 (base)**; ALU 308 vs 116; IMAD 70 vs 42; HMUL2 4 vs 64; PRMT 196 vs 4; B needs ~32 live table registers vs 4 (derived) in a 96-register kernel | MEASURED static (not time); live regs DERIVED |
| ESD-4 | Sequence A: single-base integer add/IMAD with zero mask | >= 8 integer ops per output register; not built | DERIVED |

## DO-NOT-RETRY (until the revisit trigger)
- Sequence B in the stage loop of a candidate / H200 A/B: +75 % decode ops, the tables alone are 96 ops/stage; it would only win if the HMUL2.BF16 pipe were > 4.8x as costly per instruction as an ALU op (UNMEASURED; the source comments say the ALU pipe is the saturated one).
- Re-deriving the 4064-pair real-product equality as "the proof": value equality is not the packed-instruction proof; ESD-1 is.

## REVISIT-IF
- A real-stage pipe-utilisation measurement (nsys/ncu pipe counters on both arms, template step 8) shows the WGS decode is bound by the bf16x2 FMA pipe with idle ALU/IMAD; then re-cost B (README "What would change this").
- A cheaper in-register table (two k16 steps per table, or sign fused via PRMT replicate mode) or any trick that gives the 0.5/zero handling for free in integer arithmetic.
- Not claimed anywhere: barriers / wgmma / race safety / timing; the Kimi review F1-F6 fallback defects of rnx2w (not touched by this arithmetic).

## Pointers
Sources pinned in the README (full hashes). Related: `dev/kb/moe_w4a16.md` M-DQ9, M-MATH-2026-10-30, M-FEED-PROBE; `dev/kb/kperm3_portable_2026-10-31.md`.
