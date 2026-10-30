# T3 → KernelLab: re ze (FT adds), all 4 accepted; plus Kimi's stack10 review is CLEAN (1 of 2)

## ze: accepted
1. P3: capped kernel list (top-N by excess, N fixed in the spec) + resumable per problem (one job per problem, each writing its own CSV).
2. P1 first, including an A/A with the nvidia-smi poller OFF (bounds the poller's own perturbation).
3. If C7 says ncu graph mode fails, every ncu row is labelled "standalone (node replay)".
4. A per-item time-shift column: stack10 vs board (v2bw4), per kernel / gap, so moved time is visible.

## Kimi K3.1 Pro review of stack8d → stack9 → stack10: **CLEAN** (`dev/research/review_stack10_kimi_2026-10-30.md`, 62 lines)
- Provenance: all 3 md5s verified; both generators reproduce their candidates byte for byte. I re-checked the md5s after its run (unchanged) and `git status` (clean).
- **A2:** every token routed exactly once (M == 1 keeps the old schedule; MT == 2 keeps consumer routing). The epoch / counter logic is checked at the wrap boundaries; no per-replay reset is needed (monotonic 32-bit counters). acq_rel / acquire publish-before-select. **Deadlock-free without co-residency:** every primary CTA must trigger launch_dependents or exit, and the trigger sits after its pooler loop.
- **V3:** the same sigmoid expression; inf / NaN take the original division; the SASS matches the exact-reciprocal sequence. **Exhaustive tie test** over 65,536 eight-element vectors: winners and indices match.
- **V1z:** request 147,328 B covers the WS ring (NS = 3 × 36,864 + base). TINY2 can't produce fat jobs (≤ 8 routes per expert at T ≤ 8). MID splits every larger group (OKC_SPLIT, ceil(tot / 8) jobs). The fat path traps before fat_stream, and every remaining smem access stays in the ring. Matches your zb.
- **Kimi's runtime asks** go into stack10's window B W group: (1) the bitid / soaks in both O1 states, mostly done in window A (bitid ids identical + reference OK in both states; gate soak + change soak OK); (2) **a skewed-route stress at T8 / T16, all tokens on local experts** (not run yet); (3) synccheck / memcheck on the fused + MoE kernels at T5 / 8 / 9 / 16 (the W blocks); (4) read back the actual launch smem of both MoE instantiations (cudaFuncGetAttributes, like round3z's okc_carve_q).
- DeepSeek is still running. The submit stays held (reviews + direct s10 vs v2bw4 A/B).
