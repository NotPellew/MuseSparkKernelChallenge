# D0: critical-path excess over byte floor, stack8d sliding, desk only (2026-10-30)

Sources (MEASURED): exclusive critical-path µs from `h200/results/s8d_nsys` (job 0646, 10 graph replays, box at 1830 MHz, read flush), via `d0_chain.py` (excl_i = end_i − max(end_{i-1}, start_i), so the column sums to the replay span and PDL overlap is credited to the predecessor).
Dense DRAM MB: `s8d_ncu/table_met.csv` (ncu node replay, cache-control none). MoE floor: moe_w4a16 TASK.md floor at the same bs (4.8 TB/s), **APPROXIMATE**: in-layer routing is the decode-layer one, not the MoE board's. Floors use 4.8 TB/s = the reference SOL's basis. attn floor not split out (KV bytes not in the table); boundary kernels have ≈0 bytes, so their whole time counts as excess.

## T1 (span 68.0 µs, reference SOL of the shape 40.0 µs, span−SOL 28.0)

| kernel | excl µs | floor µs | excess µs | share of counted excess |
|---|---|---|---|---|
| qkv | 9.76 | 5.64 | 4.12 | 14 % |
| attn | 5.15 | — | — | — |
| o | 5.22 | 2.52 | 2.69 | 9 % |
| pr | 17.30 | 11.71 | 5.59 | 19 % |
| moe | 22.11 | 11.40 | 10.71 | 36 % |
| un | 3.78 | 1.26 | 2.52 | 8 % |
| bnd | 4.35 | 0.00 | 4.35 | 15 % |

Counted excess 30.0 µs (attn excluded): dense projections 14.9, MoE 10.7, boundary kernels 4.3.

## T8 (span 100.9 µs, reference SOL of the shape 62.3 µs, span−SOL 38.6)

| kernel | excl µs | floor µs | excess µs | share of counted excess |
|---|---|---|---|---|
| qkv | 9.92 | 5.66 | 4.26 | 12 % |
| attn | 8.08 | — | — | — |
| o | 5.34 | 2.57 | 2.77 | 8 % |
| pr | 19.33 | 11.81 | 7.52 | 22 % |
| moe | 49.90 | 37.30 | 12.60 | 37 % |
| un | 3.74 | 1.27 | 2.47 | 7 % |
| bnd | 4.56 | 0.00 | 4.56 | 13 % |

Counted excess 34.2 µs (attn excluded): dense projections 17.0, MoE 12.6, boundary kernels 4.6.

## T16 (span 129.4 µs, reference SOL of the shape 76.7 µs, span−SOL 52.7)

| kernel | excl µs | floor µs | excess µs | share of counted excess |
|---|---|---|---|---|
| qkv | 10.24 | 5.69 | 4.55 | 12 % |
| attn | 7.98 | — | — | — |
| o | 4.03 | 2.52 | 1.51 | 4 % |
| pr | 19.01 | 11.73 | 7.28 | 19 % |
| moe | 65.63 | 52.50 | 13.13 | 34 % |
| un | 13.65 | 10.02 | 3.63 | 9 % |
| bnd | 8.96 | 0.00 | 8.96 | 23 % |

Counted excess 39.1 µs (attn excluded): dense projections 17.0, MoE 13.1, boundary kernels 9.0.

## Reading (DERIVED; NOT causal yet)
- The excess over the byte floor is 28-50 µs per small-T shape. +5.2 % on the board needs about 4-8 µs off each of these shapes, so the hardware room exists 4-6× over. **Whether it can be recovered is exactly what the C1 counterfactual arms test** (Yannic's point: a TB/s gap does not prove that streaming is the fix).
- **The dense projection chain (qkv / o / pr / un) is the biggest excess at T1 (about 14 µs) and about as large as the MoE at T8 / T16.** In their exclusive windows they run at 1.0-2.9 TB/s (ncu dram_tbps, the ratio is usable). 4-5 small streaming kernels in series, each paying its own ramp and tail, is the A-OVL / A-MEGA hypothesis. C1 (b) null-compute arms of these 4 kernels decide it.
- **MoE excess is about 11-13 µs at every T ≤ 16** (1.25-1.94× its floor). At T1 it is 1.94×.
- **The boundary kernels are 4.3-9 µs of almost pure overhead** (≈0 bytes). That is the D-RF-ABL pot on the current base: the T1 stack8d already has no _boundary1; T16 has both.
- Caveats: ncu node replay = cold L2, no predecessor state (so dense MB can be overstated if a kernel reads the previous one's output from L2; it's small here). The box runs at 1830 MHz, so absolute µs are not judge µs; the ratios hold.
