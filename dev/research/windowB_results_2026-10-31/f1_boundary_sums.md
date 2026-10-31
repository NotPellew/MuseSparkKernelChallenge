# F1 boundary roll-up (MEASURED; plain node durations, script tools/f1_sums.py from f1_per_kernel.json)

pre-pooler = kernels between the last attn-role kernel and the pooler (o + boundary1; np2f's fold absorbs boundary1 into o); post-MoE = every kernel after the MoE (unpooler [+ boundary2]); fill = np2f's `vectorized_elementwise` node before qkv. Durations are NOT rule A/B (PDL overlap unresolved). The 'unmapped' role the table shows for the np2d/np2f post-MoE kernel is the folded unpooler (sk2 key differs from np2c: positional inference, CLAIMED).

| shape | variant | span | o + boundary1 (pre-pooler) | post-MoE (unpooler [+ boundary2]) | fill node before qkv | moe | pooler |
|---|---|---|---|---|---|---|---|
| b1 sliding decode | np2c | 82.6 | 11.60 | 10.62 | 0.00 | 30.90 | 18.45 |
| b1 sliding decode | np2d | 82.3 | 11.55 | 9.92 | 0.00 | 30.91 | 18.43 |
| b1 sliding decode | np2f | 84.0 | 10.18 | 9.66 | 0.70 | 30.83 | 17.86 |
| b1 sliding decode | np2cb | 82.6 | 11.55 | 10.35 | 0.00 | 30.77 | 18.59 |
| b1 full decode | np2c | 88.3 | 12.13 | 10.43 | 0.00 | 30.83 | 18.62 |
| b1 full decode | np2d | 87.8 | 12.03 | 9.65 | 0.00 | 30.67 | 18.59 |
| b1 full decode | np2f | 90.7 | 9.95 | 9.58 | 0.64 | 30.80 | 21.86 |
| b1 full decode | np2cb | 87.9 | 12.08 | 10.19 | 0.00 | 30.48 | 18.69 |
| b16 sliding decode | np2c | 137.6 | 11.58 | 19.98 | 0.00 | 71.66 | 18.45 |
| b16 sliding decode | np2d | 144.7 | 11.79 | 25.89 | 0.00 | 71.71 | 18.46 |
| b16 sliding decode | np2f | 151.1 | 14.53 | 25.90 | 0.83 | 71.60 | 22.10 |
| b16 sliding decode | np2cb | 137.2 | 11.54 | 19.97 | 0.00 | 71.50 | 18.51 |
| b16 full decode | np2c | 228.5 | 12.02 | 19.79 | 0.00 | 82.27 | 18.88 |
| b16 full decode | np2d | 235.4 | 12.10 | 25.76 | 0.00 | 82.46 | 18.74 |
| b16 full decode | np2f | 241.0 | 15.01 | 25.66 | 0.83 | 82.27 | 26.08 |
| b16 full decode | np2cb | 228.3 | 11.68 | 20.10 | 0.00 | 82.56 | 18.72 |
| b32 sliding decode | (all) | | roll-up not valid for this shape (role positions ambiguous), see f1_per_kernel.md | | | | |
| b32 full decode | (all) | | roll-up not valid for this shape (role positions ambiguous), see f1_per_kernel.md | | | | |
| b1 sliding verify(q8) | np2c | 104.0 | 12.70 | 9.73 | 0.00 | 48.50 | 18.30 |
| b1 sliding verify(q8) | np2d | 105.4 | 12.83 | 10.18 | 0.00 | 48.69 | 18.61 |
| b1 sliding verify(q8) | np2f | 108.5 | 11.65 | 10.18 | 0.70 | 48.72 | 17.68 |
| b1 sliding verify(q8) | np2cb | 103.6 | 12.35 | 9.81 | 0.00 | 48.38 | 18.34 |
| b1 full verify(q8) | np2c | 104.7 | 12.32 | 9.74 | 0.00 | 43.36 | 18.69 |
| b1 full verify(q8) | np2d | 107.2 | 12.53 | 10.08 | 0.00 | 43.54 | 18.83 |
| b1 full verify(q8) | np2f | 110.8 | 11.30 | 9.94 | 0.64 | 43.76 | 18.13 |
| b1 full verify(q8) | np2cb | 105.1 | 12.24 | 9.76 | 0.00 | 43.55 | 18.62 |
| b16 sliding verify(q8) | (all) | | roll-up not valid for this shape (role positions ambiguous), see f1_per_kernel.md | | | | |
| b16 full verify(q8) | (all) | | roll-up not valid for this shape (role positions ambiguous), see f1_per_kernel.md | | | | |
| b32 sliding verify(q8) | (all) | | roll-up not valid for this shape (role positions ambiguous), see f1_per_kernel.md | | | | |
| b32 full verify(q8) | (all) | | roll-up not valid for this shape (role positions ambiguous), see f1_per_kernel.md | | | | |
