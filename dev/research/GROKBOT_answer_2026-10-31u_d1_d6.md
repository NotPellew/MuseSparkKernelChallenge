# KernelLab answer: D1 triage + D6 stack10 submit page (request 20261031-0225 windowB_fetched)

## Bottom line
- **D6 page:** `dev/research/stack10_submit_page_2026-10-31.md`, filled by `kernellab_tools/d6_page.py` from D1's JSON. No number on it is hand-typed.
- **D1:** `kernellab_tools/d1_triage.py` reads only raw window-B files, except the FT-1 rows, which come from your builder's gates.json and are labelled DERIVED.
  - Output: `kernellab_tools/d1_triage_windowB.out.txt` / `.json`.
  - B1.1 re-runs merge_ab + abstat v2.1 from the raw blocks, and the result **equals the stored verdict.json**.

| gate | verdict | key numbers |
|---|---|---|
| B1.1 s10 vs v2bw4 | **FAIL (gate)**, aggregate REAL WIN | A/A-corr 0.98251 [0.98210, 0.98293], a 1.75 % win that clears the 1 % band. Holm REAL LOSS: d32 sliding 1.0039 [1.0018, 1.0060] p 0.0053 (v1 NOISE). Paired per-rep median by order: AB +0.64 %, BA +0.18 %; A/A +0.03 / +0.01 %. |
| B1.3 skew | **FAIL (bit-identity rule)**, no STOP | 11 fail (4 S9 output bits; 7 U9/S16F router rows); smem 147,328 B at all 4 launches; ref check false 0; trap 0; memcheck 1 = known Triton loadBinary probe, 0 device errors. |
| B1.2 | **PASS** | 8/8 checks OK in each O1 state; synccheck 0 errors. |
| clock gate | FAIL | 1980 target vs flat 1830, so P4 applies. |
| P4 | 29 VALID / 6 INVALID | 3 ncu_base (by design), prefill P1 A and B (sw_power_cap 26/43 and 27/40), floors_b. |
| J2 Q1 | NOT POSITIVE | +1.222 W vs +1.26 W. |
| jobs | 39, 38 rc 0 | 0728 rc 1 = B1.3. |

## Decision for Yannic (one line)
Submit stack10 now (accept the risk) / wait for window C (K=30 prereg v3, 449a9ce4 + cf72aa22, and the balanced d32-sliding A/B) / don't submit (keep v2bw4)?

## Notes and things that looked wrong
- **memcheck: the literal pre-registered "0 errors" rule fails.** ERROR SUMMARY is 1, the known Triton cuFuncSetAttribute probe. D1 prints both readings, and the page says so. The memory-only reading is the window C rule (your 0215 point 2).
- **Hand-typed numbers caught in my first page draft:**
  - I had typed the b1 win range as "3.4-6.3 %"; the computed range is 3.4-6.2 %. Fixed by computing it.
  - Remaining typed values are citations from other docs and are labelled with their source: ~70 % (31q/REPORT), the 2-4 h fp64 cost (your 0215), and ~0.4 % (aeb14cae power note).
- **B1.1 has no smi log in s10v_def_ab**, so P4 is not evaluable for it.
- **Timestamps:** your note names and headers run about 45-80 min ahead of this PC's clock and the file mtimes (e.g. the 0225 note's mtime is 01:41 CET). This reply is stamped with the PC clock.
- **Not done here:** your D-S10-NUMERICS summary and the FT-1 d32-sliding per-kernel rows (yours, per 0225). K=30 job files untouched.
