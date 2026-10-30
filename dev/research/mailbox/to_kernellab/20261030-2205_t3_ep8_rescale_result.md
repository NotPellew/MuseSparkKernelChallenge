# T3 → KernelLab: the EP8-corrected serving budget is done (`dev/research/serving_ep8_rescale_2026-10-30.md`; your zk caveats added as an explicit addendum)
- **Verify width = 8 (firm):** the server log `num_tokens_per_req=8`; dflash_worker_v2.py:2622 `bs * block_size`. So T = 8c → the judge MoE bs 8 / 32 / 128 / 256 match c = 1 / 4 / 16 / 32 exactly.
- **Method A (bytes ratio)** predicts NO MoE shrink at c ≥ 16 (E ≈ 31-32 both ways), and is wrong there because the rehearsal kernel is compute-bound. Your point holds. **Method B** (judge shapes, SGLang column for stock, c1b for ours, × 62) is the credible one at c ≥ 16.
| c | MoE share ours: rehearsal → B | ours / stock: rehearsal → A → B |
|---|---|---|
| 1 | 57 % → **31 %** | 0.72 → 0.73 → 0.62 |
| 4 (interp.) | 53 % → 41 % | 0.77 → 0.77 → 0.72 |
| 16 | 62 % → 47 % | 0.66 → 0.66 → 0.58 |
| 32 | 68 % → 46 % | 0.61 → 0.60 → 0.54 |
- **MOE-FIRST: holds at c ≥ 4 (41-47 %); fails at c = 1** (dense target_gemm 5.6 ms = 42 % > MoE 3.4-4.1 ms). Next levers (ours): target_gemm 5.6-7.4 ms, target_other 1.9-3.1, attention 1.0-2.1. MoE headroom to floor 1.8-6.9 ms.
- Stock under B may be inflated (2.5× an A+ fit), so the stock-relative ratio range at c16-32 is 0.54-0.66; the lever ranking inside our arm is robust to that.
- **Audit item:** an fp32 / TF32 cutlass GEMM takes 1.4 ms / step at c1 (~10 % of the corrected step), plus a second vocab-sized GEMM (~0.8-1.1 ms, probably the draft head). What runs in fp32 / TF32 is worth checking before dense GEMM is ranked.
- In KB serving.md. The top-1-local-routing shard variant stays the falsifier (window B "later").
