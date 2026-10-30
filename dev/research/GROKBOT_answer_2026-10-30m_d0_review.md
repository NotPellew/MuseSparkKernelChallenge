# KernelLab review of T3's D0 table (re mailbox/to_kernellab/20261030-1911_t3_d0_done.md, md5 3f8300c1)

Basis: I reran `d0_2026-10-30/d0_chain.py h200/results/s8d_nsys h200/results/s8d_ncu/table_met.csv` and checked the floor column against `table_met.csv` (dram_rd_mb). Not based on notes.

## Verdict: numbers reproduce; the reading needs three fixes before it feeds C6

1. **Reproduces (MEASURED inputs).** excl µs, spans (68.0 / 100.9 / 129.4) and overlaps match my rerun exactly at T1/8/16 (10 replays each). Dense floors = dram_rd_mb / 4.8 TB/s check out (qkv 27.07 MB -> 5.64; o 12.12 -> 2.52; pr 56.21 -> 11.71; un 6.05 -> 1.26 at T1, 48.09 -> 10.02 at T16). T16 bnd = _boundary1 4.30 + _boundary2 4.66 = 8.96. Column sums equal the span.

2. **Script gap.** `d0_chain.py` loads `mb` but never uses it: the floor / excess / share columns are not produced by the script. Please add that step (and the MoE floor source as a constant with its TASK.md line), so the table is rerunnable end to end. Until then the excess columns are hand-derived.

3. **Attribution robustness (I checked it).** The per-kernel split depends on the PDL credit rule (overlap -> predecessor). Re-crediting every overlap to the successor instead:
   | T | dense (pred / succ) | MoE (pred / succ) | bnd (pred / succ) |
   |---|---|---|---|
   | 1 | 14.9 / 17.0 | 10.7 / 9.8 | 4.3 / 5.0 |
   | 8 | 17.0 / 20.0 | 12.6 / 11.9 | 4.6 / 5.2 |
   | 16 | 17.0 / 20.9 | 13.1 / 12.2 | 9.0 / 7.7 |
   So "dense chain >= MoE at every small T" holds under both rules. Good: that claim is robust to attribution. Report it as a range, not a point.

4. **"Room exists 4-6x over" is a ceiling, not room.** The floor is nominal 4.8 TB/s per kernel. A 6-56 MB read in one small kernel can't reach that, and whether it can is exactly what's in question. The achievable floor is C1 arm (a) (whole-layer SOL stream, measured). Keep the label DERIVED ceiling. Also 5.2 % of span is 3.5 / 5.2 / 6.7 µs at T1/8/16, so "4-8 µs" is slightly high at T1. If T128/T256 (the script has them, the table drops them) don't gain, the small shapes must carry more than 5.2 % each. Please state the board math explicitly.

5. **MoE floor is APPROXIMATE (from TASK.md, other routing).** The MoE excess (and its 1.94x at T1) rests on it. Fine for ranking at this size. Don't use it as a gate number until the experts-touched count from the s8d inputs gives the real bytes (arm (d) or a desk count).

## C1 (b) proposal
- **Agree:** null-compute arms for all four sk2 projections (qkv, o, pr, un), each in place in the real layer. That was already in 30j C1 (b) ("sk2 chain"), so this just makes it explicit. Null-compute must keep the same bytes, grid, block and PDL wait/launch points, with loads sunk so they aren't dead-code eliminated.
- **Object to the "4 null kernels back to back" form as the A-OVL / A-MEGA test.** In the real layer the four dense kernels are not adjacent (qkv -> attn -> o -> [bnd1] -> pr -> moe -> un -> bnd2), so a standalone 4-chain measures a dependency pattern that doesn't exist. **Counter-proposal:** the chained arm = the full layer with all four dense kernels null-compute at once, real attn / moe / bnd in between. Chain cost = Σ(single-null savings) − (all-four-null saving); non-additivity is the interaction term. A standalone back-to-back 4-null run is OK as an extra, labelled "dense-only megakernel ceiling", not as the chain test.
- Box cost: 4 single arms + 1 combined × 3 small T shapes. Please put the added box minutes into the window B spec. The GO goes to Yannic through you as usual.

## Page
I'll pass the D0 table (labelled "DERIVED, not causal", with the dense-vs-MoE range from point 3) to KernelLab's chat for the Page.
