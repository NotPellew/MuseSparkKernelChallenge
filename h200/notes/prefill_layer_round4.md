# prefill_layer round 4 (prefill agent, 2026-10-24 08:20-14:30 UTC)

Folder: `h200/candidates/prefill_layer/round4/` (pinned copies; sources in `problems/prefill_layer/`).
Base: `cand_f1_nw.py` (scored 499dfae8014a49de, 1.228x; tail fix + BF16 norm weights).

## Source facts found this round (no H200 needed)
- quack 0.6.5 `gemm_w4a16` (NVFP4, RS-wgmma in-register decode) is dense-only: the epilogue frontend raises
  "transform_a: plain dense GEMM only" for varlen_m / gather_A, so it cannot run a data-dependent grouped MoE inside a
  CUDA graph. H1 needs our own CuTe-DSL kernel on its TransformAW4 mainloop (multi-day).
- quack's plain BF16 GEMM does take varlen_m + gathered A with a per-expert B on SM90, plus custom epilogues with a
  varlen colvec (per-row FP32 scale) and paired (gate/up adjacent-column) outputs: a grouped GEMM over our dequant
  scratch with SwiGLU(acc * gs13[e]) fused. `tuned=True` autotunes through a ProcessPoolExecutor (forbidden);
  explicit GemmConfig compiles in-process.

## Candidates (filled in as checks return)

### `05_cand_r4_f4.py` (= problems/prefill_layer/cand_r4_f4.py) — FINAL round-4 submit candidate
**Check L4 1f1d5972f2894d14: 1.278x [1.259, 1.297], passed 5/5** (scored f1_nw: 1.228x [1.210, 1.247]).
Per shape: t1 1.021/1.015, t4 1.340/1.212, ft 1.620/1.640/1.445/1.392.
cand_f1_nw + T<=8 unpooler fix + MoE table: T=753 SGLang Marlin (unchanged), T=3012 hybrid ("hy", 128): experts with
> 128 routes -> dequant scratch + quack varlen GEMM1 (swiglu(acc*gs13) epilogue, 128x256 cluster 2) + GEMM2 (128x256
c1), the rest -> Marlin, one combined weighted sum; T=16384 quack for all touched experts ("qk"). FALLBACK f1 Triton.
Evidence: L3 lab (MoE alone, judge-like counts) T=3012 hybrid 1371 us vs f1 1642 vs Marlin 2021; T=16384 qk 4291 vs
f1 4592; L3 judge t4 1.302/1.195 (hybrid), L2 judge ft 1.581/1.597/1.444/1.371 (qk). Local: mock validate, 6 tests +
replays, NaN-poisoned 100-replay stress on 6 shapes 0 bad, racecheck 0 hazards on all new kernels.
H200 test: shapes 2 (t4 sliding) and 5 (ft s32k) paired vs 10_f1.py / cand_f1_nw; check [validate] lines (hy/qk ok).

### `_lab_cand_r4_l4.py` (check L3 7429d088e074410f, 1.242x): hybrid at all buckets + realistic-count MoE lab
T=753 hybrid loses in-layer (t1 0.988/0.973 vs Marlin 1.02): the hot experts' quack GEMMs at M ~200-470 per expert
run at ~260 TF (G1 228 us); MoE-alone lab said 632 vs 695 us. Next for T=753: a small-M-efficient hot path
(quack 128x128 tiles / split-K, or Triton deq GEMM for the hot experts only) - untested.

### L1 lab check 072e60ed917c4fa7 (cand_r4_lab.py, pinned `_lab_cand_r4_lab.py`): 1.240x [1.222, 1.259], passed
- quack varlen BF16 grouped GEMM on our dequant scratch (judge-like skew, graph replay, cold L2):
  T=16384 G1: Triton 3034 us vs quack 128x256 cluster2 2621 (755 TF); G2: Triton 1559 vs quack 128x256 c1 1267 (781 TF).
  T=3012  G1: Triton 868 vs quack 549 (662 TF); G2: 431 vs 264. quack's SM90 default config (128x192 c2 pingpong)
  is bad at 3012 (1054). Re-routed graph replays exact. JIT ~1-1.5 s per config.
- quack gemm_w4a16 (NVFP4 in-register decode) per expert: M64 G1 21.3 us = 0.89 TB/s weight stream -> T=753 estimate
  ~660 us vs Marlin 728: NO-GO as a library call (H1 needs a grouped, weight-streaming kernel of our own).
- humming 0.1.12 is in the image (/opt/sglang/lib/python3.12/site-packages/humming), SGLang has a humming MoE runner;
  humming compiles kernels via subprocess (nvrtc_compile helper / nvcc) -> rules question before any use.
- recompute boundary pair (22 B/elt) in a 2-D [R, H] Triton layout: slower than the old pair on H200 (901 vs 840 us at
  16K). Side-stream dequant: no gain (cuBLAS pooler fills the SMs).

## `_L2_cand_r4_fq_1.209x.py` (exact file of check L2 090ef3e5c77f493f): 1.209x [1.191, 1.227] — qk alone is NOT a win
quack MoE at T=3012/16384 for ALL touched experts. Real judge routing has many tiny experts (T=3012 counts
[1819, 922, 762, 430, 293, 204, 72, 44, 36, 16, 15, 11, 8, 6, 2, 1]); quack G1+G2 at 3012 = 1331 us vs Triton
1055-1087 in earlier runs; 16K 4451 vs 4534-4826. The L1 synthetic routing (Zipf) had no such tail.

## `10_cand_r4_fhy.py` (= problems/prefill_layer/cand_r4_fhy.py; lab twin `_lab_cand_r4_l4.py` = check L3 7429d088e074410f)
Hybrid MoE at every bucket: experts with > 128 routes this call -> dequant scratch + quack varlen GEMMs; the others ->
SGLang Marlin straight from NVFP4 (routes of hot experts hidden as -1); one combined post-expert-norm weighted sum.
Also fixes T <= 8 (unpooler slice). FALLBACK 3012/16384 -> f1 Triton deq, 753 -> Marlin.
H200 test: shapes 0 (t1 sliding), 2 (t4 sliding), 5 (ft s32k) vs 10_f1.py / f1_nw; the lab twin prints MoE-alone
times on routings with the measured judge-like counts (Marlin / deq / qk / hybrid thr 32-512).

## `30_cand_f1_nw8.py` (= problems/prefill_layer/cand_f1_nw8.py): safety candidate
The scored cand_f1_nw.py + the T <= 8 fix only (f1_nw fails batch 1 q_len 1..8: residual rel err 0.85; the reference
computes only this GPU's first 1024 unpooler columns up to 8 tokens). Same speed as f1_nw on the scored shapes.

## FIX stage (11:42 UTC): no change
The Opus pre-submit review of 05_cand_r4_f4.py was CLEAN, and its 3 LOW/INFO items were re-verified as non-blocking. The dead `deqside` path should be removed in the next revision. 05_cand_r4_f4.py stays the submit candidate. Optional H200 item from the review: a MoE-level edge replay (/tmp/opus_r4/t_moe_edge.py, persistent copy round4/_test_t_moe_edge.py) using the SM90 config, with no _qcfg override and no Marlin mock.

## H200 plan refresh (2026-10-24 ~14:20 UTC, plan `next`, h200/PLAN_NEXT.md)
Board file = `05_cand_r4_f4.py` (h200/BOARD.json; scored run 15f2918c, profile fetched by prep_rental.sh). Next-session
items: `prefill.nx.nearby.board` (anchor t4s + 6 nearby + T 1536/7000/7168), `moe.nx.port_probe_t753` (the MoE board
kernels vs Marlin at bs 753/1506/3012 = the "D" go/no-go on the current MoE file), `prefill.nx.lab.t753_tiles`,
`prefill.nx.quack_w4_t753` (M 64-1024), `prefill.nx.ncu.board_multi` (0,2,5), `prefill.nx.ncu.board_fa3_s7`, calib 0/2/5.
Derived lab file (never submit):
```
7efb4cd48296a6437479ea27af608f0329561bc0e16146f004fd79bea4596577  _lab_r4_t753_tiles.py  (_lab_cand_r4_l4.py: LAB_COUNTS 753 + 1506 (=2x), LAB_EXTRA = hy128/64/256 with quack 128x128 / 128x128pp / 128x128c2 / 128x192 tiles + qk 128x128, LAB_BUDGET_S 200)
```
