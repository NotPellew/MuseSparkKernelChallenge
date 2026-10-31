# Yannic's questions on the 10-30 timing breakdown (KernelLab, 2026-10-30 22:05 CET)
Desk only (no box, no git). Tags: MEASURED = read from a result file; INFERRED = my arithmetic or reasoning on those numbers.

## 1. Sliding attention d1 / v1: 5-7 µs over SOL
- MEASURED (breakdown.md): d1 judge 5.18 vs profile 4.50 µs, SOL 0.11; v1 6.77 vs 6.20, SOL 0.12. In-layer 4.9 / 7.0 µs = 0.82 / 0.79 % of the score.
- Where it goes (MEASURED, HANDOFF phase job 0276, last CTA, b1q1 / b1q8): request wait 0.90 / 1.60, finalize 0.58 / 0.80, Q norm 0.22 / 0.61, probe 0.19 / 0.26, start skew 0.13 / 0.16, first-KV wait 0.13 / 0.03; plus entry→segment 0.29-0.51, page/raw issue 0.26-0.74, initial KV issue 0.16-1.06, first tile compute 0.51-0.99, partial-reduction issue 0.22-0.93, unattributed launch residual 0.54-0.96. About 0.6-0.7 µs is outside the kernel (judge − profile).
- INFERRED: it is a serial dependency chain (≈45 % chain, 15 % compute, 30 % merge at sd1, from 29g), not bandwidth. Every structural rework lost (page-table hoist ×1.077, ring4/6 1.067/1.090, ready flags 1.134, last-CTA 1.047, cluster merge-free, cluster epilogue +1.35 µs, in-layer PDLKV +0.7…+1.8 µs).
- Left: (a) the single-tile compute chain (0.51-0.99 µs measured; estimate 0.3-0.5 µs gain per shape), (b) the 8-thread final merge chain (~1.3 µs; ≤ 0.4 µs). Value ≈ 2.0 % (sd1) / 1.4 % (sv1) of the attention score per µs ⇒ ≤ ~0.01 % decode each. Small.
- Box numbers needed: per-step stamps inside one tile + finalize at sd1 / sv1 (arm A1).

## 2. MoE math
- MEASURED math cost (no-math arm, V1 − V2): bs1 / 8 / 16 = 0.8 / 1.2 / 0 µs (write flush, 0637); bs32 / 128 / 256 = 9.9 / 10.4 / 14.3-16.4 µs (read flush, 0653). bs256 split (0527): base − stream 11.9 µs = ALU (dequant) 10.0 + MMA 5.5, overlap 0.66. ⇒ dequant ALU ≈ 2× MMA at bs256.
- MEASURED: small builds (bs ≤ 16 = T1/T8/T16) are consumer-bound but NOT math-bound: weight-wait 7 %, math ≈ 0-1.2 µs; helper-lite −2.7 µs at bs16. The time there is smem reads / issue / handoff.
- MEASURED dequant floor: L13 = 9 int ops / 32-bit word (8 weights); SASS 9 dequant + 2 scale + 4 HMUL2 + ~5 overhead. Exhaustive layout search: 0 hits under 8 ops. 4-op fake dequant (upper bound, on the older 11-op one): −4.3 to −5.6 % at bs16/32.
- Legal limits (INFERRED): no FP4 MMA on Hopper (sm_100+), FP8 MMA would need FP8 activations (illegal). Marlin's LOP3 magic-number trick is the int4→fp16 version of what L13 already does; the 9-op floor says it gives nothing more.
- Ranked ideas (all INFERRED):
  1. **Fragment-native repack in prepare()** (Marlin-style interleave): lay out the nibbles so each consumer's LDS.128 is exactly its MMA fragment, and drop the ~5 overhead ops/word (shifts / address / shuffles). Ceiling ~5/20 of the dequant ALU ⇒ ≤ ~2.5 µs at bs256, ~2 µs at bs32/128. Lossless. Needs the WGS SASS mix first (arm M1).
  2. **Fewer dequants per token on hot experts (larger N)**: one 128-token job instead of 2×64 for split experts at T128/T256. Each extra job re-streams (7.41 ± 0.90 µs per extra read, MEASURED; mean 1.44 extra reads at bs256) and re-dequantizes. Risk: registers (C2 / PIPE4 show none spare), so it needs dequant-once into smem shared by 2 warpgroups. Ceiling ~5-10 µs at bs256 only.
  3. **Scale path**: per-16 group, the 2 scale ops + 4 HMUL2 per word could become 1 table build per group (8 bf16 values s·{0,…,6}) + PRMT lookups. Desk SASS count first; only worth it if it beats 15 ops/word.
  - Not at T ≤ 16: math there is ≈ 0-1.2 µs.
- Box numbers needed: an ncu instruction mix + stall breakdown of the c1b WGS loop at bs32 / bs256 (M1), plus the in-layer moe compute-only arm (already window B item 4c).

## 4. U01 pool: the median CTA exits 0.5-0.8 µs later
- MEASURED (0704): Q0s − Ps exit_median −0.768 (bs16), exit_mean −1.079 (bs16) / −0.568 (bs8); claim round trip 0.51-1.02 µs; 528 pooled units.
- Why (INFERRED): the pool moves the work, it doesn't save it. Fast CTAs pick up extra units (83-97 units vs 87-89), so the median exits later. On top: ≈ 0.27 µs (bs16) / 0.14 µs (bs8) of overhead per pooled unit, plus one failing claim (a full round trip) at the end of each phase.
- Static order (MEASURED, my rerun matches M-U01-STATIC): Spearman bs8 0.26, bs16 0.06-0.11 ⇒ INCONCLUSIVE; the replay jitter (sd 1.1 / 2.3 µs) dominates. But the per-CTA mean is reproducible (split-half r 0.94-0.98); the same slow CTAs show up in both processes (static excess ~1 µs bs8, ~2 µs bs16).
- Static first chunk + atomics only for the tail + prefetching the next ticket (INFERRED): it removes the per-unit overhead and the failing claim (≈ 0.5-1 µs ceiling), but the bs16 tail is dynamic. Ceiling ≤ ~0.1 % decode. Park unless smid stamps show the slow CTAs sit on fixed SMs (then: less static work for those SMs).
- Box numbers needed: smid on V3s (arm U1, optional).

## 5. V1z gain at T8 vanishes in-layer
- MEASURED: harness bs8 V1n − V1z +0.40 / +0.82 µs; forcing the old carveout (V1zc) erases it ⇒ it is an L1/carveout effect (threshold 28-60 KB L1). In-layer s10/s9: v1 full 0.9988, v1 sliding 1.0007 (NOISE, A/A ±0.10 %); d16 sliding 0.9937 (REAL WIN).
- INFERRED: 0.4-0.8 µs on a ~105-115 µs layer is 0.35-0.75 %, so it should have shown. Most likely it went into the pr→moe boundary: the smaller smem request changes the carveout, the SM must drain before reconfiguring, and the PDL overlap is lost (bounded ~0.42 µs at T8 by D0). In the harness MoE runs alone, with no preceding kernel to overlap. At T16 the MoE is longer, so the L1 gain outweighs one switch. The switch cost itself is NOT measured.
- Box numbers needed: none new. Window B item 5 (a) s9 vs s10 spans at T8/T16, (b') same-SM gap, c1/c3 answers it. Ask: include v1 full + sliding and report moe span, the pr→moe gap and the moe→un gap separately.

## 6. Boundary fold lost 2.2-10.8 %
- MEASURED per kernel (existing nsys traces, f2_np2c vs f2_np2d, lab/results/fusion, = job 0316, F2 v1), separate unpooler + _boundary2 → folded:
  - T1: 5.44 + 5.02 = 10.46 → 13.06 µs (span +2.77)
  - T8: 4.61 + 5.25 = 9.86 → 16.24 µs (span +7.70)
  - T16: 14.83 + 5.12 = 19.95 → 56.46 µs (span +37.7)
  - T32: 18.50 + 5.15 = 23.65 → 96.13 µs (span +77.0)
  - Everything before the unpooler is unchanged (±0.8 µs). T ≥ 128 is unfolded (±1 µs).
  - v1 cause: smem float atomicAdd, 16-64 lanes on one slot, growing with T.
- MEASURED totals only for v2 / F1 (0335, no per-kernel traces on the desk): np2d (F2 v2) T1 ±0.3, T8 −1.8, T16 −6.2…−7.0, T32 −15.5 µs (−2.23 %); np2f (F1+F2) −2.0…−2.4 / −5.6 / −12.7…−13.9 / −26 µs (−4.77 %).
- Why (INFERRED, ROOFLINE_np2b §F2): the boundary is a chain of dependent L2 round trips (row load → 2 full-row reductions → store). Folded, it is the same number of round trips (read back → cross-warp reduce → global atomic → grid barrier → read sums → apply), but on the GEMM's 4 consumer warps instead of 16, after the GEMM tail, and with more elements per thread as T grows. The removable launch part is ~1 µs, about what the grid barrier costs. Folding only pays when the chain hides under weight streaming (the route → MoE prologue case).
- Box numbers needed: the per-kernel split for v2 and F1 (arm F1 = rerun the existing np2d_jobs.sh spans with np2f added; ~6 min). If that shows the fused kernel ≈ GEMM + boundary chain, the "why" is confirmed and the lane stays closed.

## Box summary
See dev/research/mailbox/to_t3/20261030-2205_yannic_windowB_questions.md. Core ≈ 20 min (A1, M1, F1). Optional ≈ 20 min (A2, U1, F1s).
