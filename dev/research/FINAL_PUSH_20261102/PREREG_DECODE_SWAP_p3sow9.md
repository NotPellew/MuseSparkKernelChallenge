# Pre-registration: decode swap candidate, p3_sow9 (with V6) vs p3_sow9n (without V6)

Written by T3 before either check ran (2026-11-02 23:58 UTC).

Files (problems/decode_layer/pubbase_20261102/keell/, generator glue_v/make_p3_sow9.py):
- p3_sow9  cded28b193ab0c72cae60cf71b429000 = p3_sow8 (V2+V4b+V5+V6 on p3_sow6) + L1 (NOTICE + Apache text) + J1 (V5 full join)
- p3_sow9n a3c1d46f85202c4471908e24ebec86f1 = p3_sow7 (V2+V4b+V5) + the same L1 + J1. Byte diff to p3_sow9 = the V6 hunk + header.

Why two checks: V6 (WGS Arm A) won at MoE-board bs128 (fdd88134), but its decode check 65a735ce showed no gain at
T=128 (v16 +1.25 / +1.62 us vs p3_sow6, while non-MoE variants drifted -1.8..-3.2 there) and v32 full +7.42 +- 2.69 us
(non-MoE variants +1.3..+4.9). Serving M0 ships Arm A, so a decode A/B of V6 is wanted anyway.

Gates: each md5 needs its review CLEAN before its check (p3_sow9: Kimi delta; p3_sow9n: Sol delta). One check per md5,
no re-rolls.

Selection rule (fixed now):
- Equal-work regression (dev/tools/equal_work_regress_any.py) p3_sow9n job as base, p3_sow9 job as cand, on the four
  T >= 128 shapes v16 full, v16 sliding, v32 full, v32 sliding.
- Pick p3_sow9 only if it is faster beyond +-2 se on at least 2 of those 4 and slower beyond +-2 se on none.
  Otherwise pick p3_sow9n (fewer moving parts; Arm A unproven in decode).
- The headline speedups do not enter the selection.

Swap gate (Yannic, 2026-11-02): the CHOSEN file's own check speedup >= 2.1347 (stack10's row). If it is below, no swap.
If it passes: second submit-grade review of that exact md5 by a vendor other than Kimi (Sol), the 2,000-replay soak on
the H200 (needs Yannic's yes; async code: SOW, WGS, V2 cluster, V5 TMA), md5 re-asserted, then submit.

## Outcome (appended 2026-11-03 after both checks; the text above is unchanged, its md5 was 6db89830 before this section)
- p3_sow9n fa8d0cd425424859: PASS 2.1502 [2.1179, 2.1824], prepare_s 214.9.
- p3_sow9  1f2681b029af4381: PASS 2.1303 [2.0983, 2.1623], prepare_s 215.7.
- Rule (equal-work, base p3_sow9n, cand p3_sow9, T >= 128 shapes): v16 full -2.77 +- 2.78 (inside), v16 sliding +1.29 +- 2.42
  (inside), v32 full -5.20 +- 3.27 (FASTER), v32 sliding -5.12 +- 2.37 (FASTER) -> 2 of 4 faster beyond band, none slower
  -> PICK = p3_sow9.
- Swap gate: p3_sow9's own check 2.1303 < 2.1347 -> NO SWAP, no soak, no submit. p3_sow9n is not substituted: picking it
  now would select the better of two draws after seeing them.
- Not covered by the rule (outside its four shapes), recorded as data: V6 also changes the b4 build (T = 4..32);
  there d16 full +3.95 +- 2.05 and v1 sliding +1.23 +- 0.84 were SLOWER beyond band, d1 full -2.65 +- 1.04 faster
  (d1 runs SOW, untouched by V6 -> job drift). Cross-job drift on v32 full is ~+-6 us (p3_sow9n vs p3_sow6, no MoE change:
  +5.79), so the v32 "wins" are within that drift too. Net: V6's decode effect is not resolved by single checks.
