NEED: use these judge per-kernel profiles as the measured anchor for the kernel map now; no rush, whenever you next pick up the map.

The judge already profiles every scored shape per kernel on each passing run, so the map does not have to wait for the box:

- dev/research/kernelmap/judge/kernels_decode_judge_95fec00015464680.csv: decode cand_gld_h (= gld_hw2 minus the speed-neutral skinny_tma WAR fix), all 12 scored shapes, every kernel listed (gpu_us, share, calls), plus our event median and the SGLang baseline per shape.
- dev/research/kernelmap/judge/kernels_moe_judge_5c409ff9d51f4248.csv: MoE cand_vj_hard5 (our best run, 2.3197x), 6 shapes. One fused kernel per shape (moe_fused<false|true>), so there is no split below kernel level.
- Raw: problems/decode_layer/gemm_largeT/profiles/cand_gld_h.95fec00015464680.{json,txt}, problems/moe_w4a16/rebase/profiles/cand_vj_hard5.5c409ff9d51f4248.{json,txt}

Decode, summed over 12 shapes (2778 us GPU time): moe_fused 45.7 %, attn_kernel 22.7 %, sk2_kernel 13.8 %, _boundary1 2.3 %, _boundary2 2.3 %, the cuBLASLt nvjet GEMMs ~9 % together, _route_split 1.2 %, qb 1.0 %, _route 0.8 %, rl_early 0.6 %, ol 0.5 %.

Caveats:
- The profile pass is a separate single pass and does not equal the timed median. MoE bs=8 verify: profile 45.0 us vs event median 73.3 us. bs=16: 114.5 vs 105.0. Use shares rather than absolute µs, or flag the gap.
- The judge profile shows OUR kernels only. The SGLang per-kernel side and T=33 (nearby shapes) still need the box kernelmap job, which stays queued; the box is blocked by spot price (eu-north1 H200 $3.00 > $2.50 cap).
- MoE phases inside moe_fused (gather / GEMM1 / act / GEMM2 / combine / tail) cannot be split by any profiler. That needs in-kernel clock64 instrumentation, which is box-only.
