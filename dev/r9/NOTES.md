# bf16_proj r9 NOTES (stage 1, 2026-10-24 21:45 UTC -> 02:00 UTC)

## SCORE FIRST
- Board: dev/cz7/cand_cz7_f3.py 1.342x (9f74265e). Leader 1.610x. No r9 check run yet (bf16 checks 0 left until 00:00 UTC).
- **cand_r9_a.py** (md5 958026bc) = r7 frozen2b (lzk, BF16-bit exception records, lean) + qkv16 entry
  (lzk var 19 = NB2 RBW2 D1 MINB3 GM1, cluster S4: the geometry of cz7's qkv16 winner C138) + window-position guard
  (-100 <= 2Q-127 <= 0, else that layer stays plain BF16). Locally verified (below). Exact-file check: after 00:00.

## Build
- dev/r9/mkfrozen.py (copy of r7's, tag r9) with --core lzk_core_final.py --int lzk_int_final.py --lean; reproduces
  frozen2b byte for byte (md5 97cfebaa) with r7's core, so the only diffs vs frozen2b are: variant 19 (macro + LZK_VARS),
  LZK_WEXP_MIN/MAX guard in _lzk_encode, the qkv16 table row, comments.
- sm_90a ptxas: var 19 = 80 regs (<= 85 for 3 CTAs/SM), 0 spill, 0 stack; other variants unchanged (64-128 regs).

## Local verification of cand_r9_a (5070 Ti, all via dev/gpurun)
- test_lzk.py (LZK_CORE=lzk_core_final.py): all 65536 patterns x 120 windows bit-exact; real weights verify; every
  variant (incl. 19) x S {1,2,4,8} x evict x m: probe rows on exception columns exact; adversarial 59/blk exact;
  guards fire. ALL OK (test_lzk_r9a.log).
- exact_check.py (Opus independent decoder; seeds 5151, 1, 20261024): every element of all 4 layers bit-exact; one-hot
  sweep over EVERY column through the real kernel for all 9 frozen entries (incl. qkv16 var19 S4) and all variants x
  S{1,2}: 0 non-bit-exact. ALL OK (exact_r9a.log).
- adv_check.py: CAP=64 blocks with +-0/subnormal/huge/edge exponents exact through var19 S4; rejections: 65/blk,
  +-inf, nan, rate 3e-3, wide spread, window too low (q=0), **window too high (q=74), edge q=64**; edge q=63 accepted.
  ALL OK (adv_r9a.log).
- replay_test.py --mock --force-frozen (prepare on fresh weights seed 1234; the 4 S>1 entries are not co-resident on
  the 70-SM GPU so they are forced): kernel_fn captured once per shape, 100 replays at m 1/8/16/32 + 20 at m 2/4/12/24,
  fresh inputs + cold L2 + check_implementation each: ALL OK (replay_r9a.log).
- gate_r5 --mock: 9 tests + 260 nearby + graph ALL OK (gate_r9a.log).
- compute-sanitizer on var 19 (san_lzk.py, 128x2048 with up to 58 exceptions/blk, S 1/2/4/8, m 1..32): memcheck 0,
  racecheck 0 hazards (filtered + unfiltered), synccheck 0.

## Checks (hypothesis at launch, result on return)
- **Check 1: de61ee2a533d4445** (launched 00:00:34 UTC; cand_r9_a.py exact file, md5 958026bc). Hypothesis: = frozen2 (1.349x, 16bd05c5)
  within noise, + qkv16 -0.6..-0.9 us judge (cz7's C138 geometry gave 11.6-11.8 vs plain L4 12.5-12.7 in 3 runs) if
  lzk var 19 (GM1 patch) behaves like lskc C138 (epilogue patch). Refute: qkv16 judge >= 12.4 -> var 19's GM1
  prologue/patch costs more than lskc's at S4 (then freeze qkv16 back to L4 or use the check-2 A/B winner).

## lzx (part b): x staged once per CTA in smem (dev/r9/lzx_core.py, r9_int.py)
- Why: at m=16/32, lzk/lsk warps split K and every warp loads its own x fragments, so x goes through L2 once per
  16-row block: pooler32 with RBW2 = 64 MB of x vs 50 MB of planes (L2->SM bound: judge 18.1 us vs compressed floor
  ~14.2); m=32 load is our weakest m<=32 load (d32 1.27x). Our m<=32 shapes sit 0.7-4 us above the compressed floor
  (2.3 us + bytes/4.3 TB/s): qkv1 +1.8, qkv16 +2.8, qkv32 +3.9, poo32 +4.1, unp32 +3.0.
- Kernel: WN warps own different row blocks (RBW each) at one shared K range; the CTA's x slice [MT x K/S] is copied
  to smem once (cp.async, XOR-swizzled 16-B segments; XS 0 = all up front in <= 8 commit groups, XS 3/4 = per-chunk
  ring prefetch) and stays resident; W planes stream global->registers exactly as lzk (D chunks in flight). Split-K
  over a cluster of S CTAs; partials reduce-scattered over DSMEM (rank o owns BN/S rows, sums S partials in fixed
  order). Exceptions: per rank after the main loop, each warp patches its own FP32 partials for exceptions whose
  column is in the rank's K range, x read from the resident smem slice (x*(-Wa) then x*W, exact products) -> one-hot
  probe rows bit-exact. No patch area, no gathers, patch cost ~0 (local LAB).
- Variants: NB4 {100: 8w RBW1 D4, 101: 8w D2 MINB2, 102: 4w RBW2 D2, 103: 4w D3, 104/105: per-chunk ring}, NB2
  {110-115 same}, NB1 {120: 8w D4, 122: 4w RBW2 D2}, NB8 lab {130, 131} for m=128. sm_90a 78-190 regs, 0 spills.
- Local: test_lzx.py --sweep: 3304 GEMM configs (every variant x S 1/2/4/8 x evict x m 1..128 x 4 layers +
  unp-1024 slice) vs FP64 + probe rows on exception columns exact; 150 one-hot sweeps over every column bit-exact;
  adversarial (+-0, subnormal, 1e30, up to 53/blk) exact. compute-sanitizer (828 launches): memcheck 0, racecheck 0
  hazards, synccheck 0. Gate 9+260+graph ALL OK with the local sweep's adoptions; replay_test 100x ALL OK.
- Local timing (5070 Ti, 100 KB smem/SM -> 1 CTA/SM and max 6 clusters of 8: NOT representative): lzx wins o1-o32
  (22.5 vs 26.6), qkv1/8 vs Triton, loses pooler32 135 vs lzk 78 (6 waves of clusters locally vs 1 on the H200).
- **Check 2 (after check 1 returns): cand_r9_s1.py sweep** (= cand_r9_a + lzx + r9_int with R9_TUNE; adopt >= 0.3 us
  over the r9a entry; prints R9 lines with inc, plain (r3f1) entry, top 6, LAB patch/nopatch, then [r9-table]).
  Hypothesis: lzx beats the lzk/lsk entries at m=32 by >= 1 us (poo32, unp32, qkv32: x traffic 8x lower) and at
  m=16 by >= 0.3 us; o1-o32 (short K, 4-8 chunks per warp in lsk) -0.3..-1 us; qkv16 A/B shows var19-S4 vs plain L4;
  NB8 m=128 lab tells whether an mma.sync x-in-smem tile is anywhere near cuBLAS (expected: no, >= 1.5x slower).
  Refute: lzx loses everywhere at m>=16 by > 1 us -> the per-CTA lockstep/occupancy (1-2 CTAs/SM, cluster 8) costs
  more than the x traffic saves; next step then = ring-buffer x (smaller smem, 3-4 CTAs/SM) + in-loop patch.
- Update 23:25 UTC: **ring variants** (XS = -4: 4 x-chunk slots, smem independent of K/S -> 3-9 CTAs/SM; exception
  patch moved INTO the loop: after chunk c's MMAs, a ballot over the warp's records finds exceptions of chunk c and
  patches from the slot, before the slot can be refilled). Ring order: wait_group(R-2) -> __syncthreads -> refill slot
  of chunk c-1 -> compute c -> patch c (refill strictly after the barrier that proves every warp finished chunk c-1).
  Variants 140-143 (NB4), 150-153 (NB2) incl. MINB3 4-warp ones. Resident variants 104/105/114/115 are resident (own
  slot per chunk) with per-chunk prefetch, NOT a ring (no reuse).
  Local: test_lzx --sweep 6344 configs + 278 one-hot full-column sweeps bit-exact, adversarial exact; memcheck 0 /
  synccheck 0 (1340 launches); racecheck 0 hazards on the ring variants (320 launches) -- and racecheck DOES see
  cp.async WAR: a deliberately broken copy (refill before the barrier) reports ~27k hazards (/tmp/r9_racetest).
  Local timing (5070 Ti): ring fixes the local occupancy loss (poo32 lzx 84 vs resident 135, lzk 78; o32 lzx 24.7 vs
  26.6); locally x re-reads are cheap (GDDR7 896 GB/s vs fast L2), so the H200 decides.
- cand_r9_s1.py (md5 below) = cand_r9_a + lzx (24 variants) + r9_int sweep; gate 9+260+graph ALL OK, replay 100x ALL OK
  with the local sweep's lzx adoptions (o1-o32, qkv1/8/16/32, unp8, poo32).
bcc9da6f (rebuilt 23:30 with a docstring fix -> see Checks for the launched md5)
- 23:40 UTC: + NB1 variants 123 (4 warps) / 124 (2 warps, 4 CTAs/SM) for qkv1/qkv8 balance (36/72 tiles). Final
  check-2 file **cand_r9_s1.py md5 ed37d76c** (26 lzx kernels): test_lzx --sweep 6704 configs + 306 full-column one-hot
  sweeps ALL OK; memcheck/racecheck 0 on 123/124; gate 9+260+graph ALL OK; replay 100x ALL OK.
