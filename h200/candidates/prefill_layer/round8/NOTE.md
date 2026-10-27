# prefill_layer round 8 candidates

- 01_cand_r8_f1.py (= problems/prefill_layer/cand_r8_f1.py, sha256 927a9ad6...): check a6a5636239524474 = 1.417x
  [1.396, 1.438], 5/5 (board f2 1.376). = cand_r6_f2 + persistent hot-only dequant (16,512,4,16) + quack G2 128x192
  c2 at T=753 / 128x256 c2 at T=3012. Built by problems/prefill_layer/r8/mk_r8.py --minimal (see NOTES.md ROUND 8).
- **02_cand_r8_f2.py (= problems/prefill_layer/cand_r8_f2.py, sha256 d1b877bd...) = SUBMIT RECOMMENDATION**: exact-file
  check 773bf78c3cb44b0e = 1.424x [1.402, 1.445], 5/5. = r8_f1 + pre-gathered quack GEMM1 at T=753 (in-layer -2.6%),
  T=3012 G1 pre-gathered + dynamic persistent 128x192 c2 pingpong (alone -7.5%, in-layer -2%), G2 128x208 c2 pp dyn,
  cold K1/K2 overlapped on the side stream at 3012 (in-layer -1%), 16K rownorm 4 / qkpost 2 warps.
  Judge samples of the paths (routing-draw noise +-3%): F1 1.417 / 1.478, F2 1.429, F3 1.406, final 1.424.
- mk_r8.py + lab_block8*.py: the generator and the four in-prepare LABs (r8 dir in problems/prefill_layer/r8).
