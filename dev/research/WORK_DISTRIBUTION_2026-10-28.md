# SM work distribution, decode layer, 2026-10-28

Measurement of where the scored decode-layer launches leave SMs idle or unevenly loaded, and how many microseconds that costs. No candidate was edited.

## Pass

Candidate is `problems/decode_layer/rebase/cand_vj_np2b.py`. `cand_vj_np2w.py` is the same kernels plus the `skinny_tma_kernel` consume-before-arrive change. Graph-node ncu on np2w returned `LaunchFailed` after `sk2_kernel` and `attn_kernel` (jobs 0456, 0472, 0483, including an application-replay attempt). This pass uses the ncu invocation that already covered every kernel of all 12 shapes on np2b (job 0235, `problems/decode_layer/rebase/lab/fusion_profile.sh`).

Jobs, all rc 0, output check OK: `0500-wd-a6` shapes 0–3 (36 kernels), `0501-wd-b6` shapes 4–7 (38), `0502-wd-c6` shapes 8–9 (18), `0503-wd-d6` shapes 10–11 (18). 110 kernel rows, matching the scored list. Raw exports: `dev/research/workdist/results/{a,b,c,d}_raw.csv` with the matching `.order.json`.

Flags, copied from `fusion_profile.sh`, plus `sm__cycles_active.min`: `--profile-from-start off --graph-profiling node --cache-control all --clock-control none --section PmSampling --pm-sampling-interval 1000`. Device NVIDIA H200, 132 SMs, cc 9.0. The box clock lock was 1980 MHz and ncu was started with `--clock-control none` (the report warns that clocks were left unmodified). `--cache-control all` flushes L2 before every profiled kernel, so the durations are per-kernel cold times, not the overlapped graph increment.

The `WorkloadDistribution` section is present in ncu 2025.3.1 and was not passed. Passing it LaunchFailed on this graph (job 0456), and the details page of this pass has no per-SM series. The long instance columns (152–247 values) are PM-sampling timelines, not one value per SM.

## Column labels

MEASURED from ncu: grid (`launch__grid_size`, the CTA count, not an nsys GrdX), block, waves (`launch__waves_per_multiprocessor`), duration (`gpu__time_duration.sum`, unit µs in the details page), `sm__cycles_active` avg/max/min (cycles), DRAM throughput as % of peak sustained elapsed.

MEASURED CTAs/SM: the minimum of `launch__occupancy_limit_{blocks,registers,shared_mem,warps,barriers}`. That is how many CTAs can reside, not how many did. A 1-CTA glue launch can still show occupancy 6.

DERIVED fill: if waves < 1, fill = waves; if waves is not an integer above 1, fill is the fractional part; otherwise 1.

DERIVED imbalance: `1 - avg/max`, shown as a percent. DERIVED loss µs: `duration × (1 - avg/max)`. DERIVED idle SMs: `max(0, 132 - min(grid, 132))`. A 132-long per-SM cycle list was not in the export, so idle is the grid arithmetic. Kernels whose cycle min is 0 are the ones with idle SMs; kernels with grid ≥ 132 have min well above 0.

Score weights: sliding 46, full 16, total 372. Rank key is loss µs × weight.

## Full table

| shape | stage | kernel | grid | block | CTAs/SM | waves | fill | dur µs | cyc avg | cyc max | cyc min | imb % | loss µs | idle | DRAM % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| decode 1 sliding | qkv | `sk2_kernel` | 96 | 288 | 1.00 | 0.73 | 0.73 | 11.74 | 12268 | 18123 | 0 | 32.3 | 3.79 | 36 | 50.6 |
| decode 1 sliding | attn | `attn_kernel` | 32 | 128 | 3.00 | 0.08 | 0.08 | 5.89 | 1568 | 7663 | 0 | 79.5 | 4.68 | 100 | 2.0 |
| decode 1 sliding | o | `sk2_kernel` | 256 | 288 | 2.00 | 0.97 | 0.97 | 7.04 | 8507 | 9579 | 7518 | 11.2 | 0.79 | 0 | 37.4 |
| decode 1 sliding | bnd1 | `_boundary1` | 1 | 512 | 1.00 | 0.01 | 0.01 | 6.24 | 66 | 8757 | 0 | 99.2 | 6.19 | 131 | 0.3 |
| decode 1 sliding | pr | `sk2_kernel` | 128 | 416 | 1.00 | 0.97 | 0.97 | 19.52 | 28666 | 32028 | 0 | 10.5 | 2.05 | 4 | 65.0 |
| decode 1 sliding | route | `_route_split` | 1 | 256 | 6.00 | 0.00 | 0.00 | 5.66 | 58 | 7684 | 0 | 99.2 | 5.62 | 131 | 0.1 |
| decode 1 sliding | moe | `moe_fused` | 132 | 288 | 1.00 | 1.00 | 1.00 | 32.16 | 52860 | 54543 | 52388 | 3.1 | 0.99 | 0 | 56.4 |
| decode 1 sliding | un | `sk2_kernel` | 128 | 416 | 1.00 | 0.97 | 0.97 | 5.73 | 6298 | 7130 | 0 | 11.7 | 0.67 | 4 | 23.2 |
| decode 1 sliding | bnd2 | `_boundary2` | 1 | 512 | 1.00 | 0.01 | 0.01 | 5.92 | 62 | 8248 | 0 | 99.2 | 5.88 | 131 | 0.4 |
| decode 1 full | qkv | `sk2_kernel` | 96 | 288 | 1.00 | 0.73 | 0.73 | 10.94 | 11170 | 16566 | 0 | 32.6 | 3.56 | 36 | 54.4 |
| decode 1 full | attn | `attn_kernel` | 252 | 128 | 3.00 | 0.64 | 0.64 | 11.90 | 16665 | 18175 | 16451 | 8.3 | 0.99 | 0 | 36.6 |
| decode 1 full | o | `sk2_kernel` | 256 | 288 | 2.00 | 0.97 | 0.97 | 6.88 | 8483 | 9278 | 7369 | 8.6 | 0.59 | 0 | 38.3 |
| decode 1 full | bnd1 | `_boundary1` | 1 | 512 | 1.00 | 0.01 | 0.01 | 5.82 | 61 | 8045 | 0 | 99.2 | 5.78 | 131 | 0.3 |
| decode 1 full | pr | `sk2_kernel` | 128 | 416 | 1.00 | 0.97 | 0.97 | 20.03 | 28743 | 33028 | 0 | 13.0 | 2.60 | 4 | 63.3 |
| decode 1 full | route | `_route_split` | 1 | 256 | 6.00 | 0.00 | 0.00 | 5.44 | 56 | 7355 | 0 | 99.2 | 5.40 | 131 | 0.1 |
| decode 1 full | moe | `moe_fused` | 132 | 288 | 1.00 | 1.00 | 1.00 | 31.30 | 51221 | 53160 | 50897 | 3.6 | 1.14 | 0 | 57.9 |
| decode 1 full | un | `sk2_kernel` | 128 | 416 | 1.00 | 0.97 | 0.97 | 5.98 | 6478 | 7608 | 0 | 14.9 | 0.89 | 4 | 22.2 |
| decode 1 full | bnd2 | `_boundary2` | 1 | 512 | 1.00 | 0.01 | 0.01 | 5.86 | 62 | 8121 | 0 | 99.2 | 5.81 | 131 | 0.4 |
| decode 16 sliding | qkv | `sk2_kernel` | 96 | 288 | 1.00 | 0.73 | 0.73 | 11.23 | 11388 | 17023 | 0 | 33.1 | 3.72 | 36 | 53.3 |
| decode 16 sliding | attn | `attn_kernel` | 256 | 128 | 3.00 | 0.65 | 0.65 | 9.63 | 12249 | 14246 | 9721 | 14.0 | 1.35 | 0 | 18.8 |
| decode 16 sliding | o | `sk2_kernel` | 256 | 288 | 2.00 | 0.97 | 0.97 | 7.33 | 8971 | 9992 | 7734 | 10.2 | 0.75 | 0 | 36.1 |
| decode 16 sliding | bnd1 | `_boundary1` | 16 | 512 | 1.00 | 0.12 | 0.12 | 6.08 | 1009 | 8386 | 0 | 88.0 | 5.35 | 116 | 2.9 |
| decode 16 sliding | pr | `sk2_kernel` | 128 | 416 | 1.00 | 0.97 | 0.97 | 19.58 | 28711 | 32172 | 0 | 10.8 | 2.11 | 4 | 65.1 |
| decode 16 sliding | route | `_route_split` | 16 | 256 | 6.00 | 0.02 | 0.02 | 5.47 | 876 | 7416 | 0 | 88.2 | 4.83 | 116 | 0.7 |
| decode 16 sliding | moe | `moe_fused` | 132 | 288 | 1.00 | 1.00 | 1.00 | 73.89 | 127273 | 128137 | 126133 | 0.7 | 0.50 | 0 | 70.5 |
| decode 16 sliding | un | `sk2_kernel` | 256 | 288 | 2.00 | 0.97 | 0.97 | 16.29 | 24435 | 26225 | 21076 | 6.8 | 1.11 | 0 | 67.4 |
| decode 16 sliding | bnd2 | `_boundary2` | 16 | 512 | 1.00 | 0.12 | 0.12 | 6.08 | 988 | 8450 | 0 | 88.3 | 5.37 | 116 | 2.9 |
| decode 16 full | qkv | `sk2_kernel` | 96 | 288 | 1.00 | 0.73 | 0.73 | 11.62 | 11868 | 17778 | 0 | 33.2 | 3.86 | 36 | 51.6 |
| decode 16 full | attn | `attn_kernel` | 264 | 256 | 2.00 | 1.00 | 1.00 | 89.28 | 150053 | 155645 | 144412 | 3.6 | 3.21 | 0 | 78.2 |
| decode 16 full | o | `sk2_kernel` | 256 | 288 | 2.00 | 0.97 | 0.97 | 7.01 | 8741 | 9578 | 7400 | 8.7 | 0.61 | 0 | 37.6 |
| decode 16 full | bnd1 | `_boundary1` | 16 | 512 | 1.00 | 0.12 | 0.12 | 6.21 | 1012 | 8661 | 0 | 88.3 | 5.48 | 116 | 2.8 |
| decode 16 full | pr | `sk2_kernel` | 128 | 416 | 1.00 | 0.97 | 0.97 | 19.68 | 28739 | 32467 | 0 | 11.5 | 2.26 | 4 | 64.8 |
| decode 16 full | route | `_route_split` | 16 | 256 | 6.00 | 0.02 | 0.02 | 5.82 | 963 | 8006 | 0 | 88.0 | 5.12 | 116 | 0.6 |
| decode 16 full | moe | `moe_fused` | 132 | 288 | 1.00 | 1.00 | 1.00 | 87.01 | 149644 | 150606 | 148532 | 0.6 | 0.56 | 0 | 68.2 |
| decode 16 full | un | `sk2_kernel` | 256 | 288 | 2.00 | 0.97 | 0.97 | 16.19 | 24432 | 26155 | 21188 | 6.6 | 1.07 | 0 | 67.5 |
| decode 16 full | bnd2 | `_boundary2` | 16 | 512 | 1.00 | 0.12 | 0.12 | 6.05 | 991 | 8403 | 0 | 88.2 | 5.33 | 116 | 2.9 |
| decode 32 sliding | qkv | `sk2_kernel` | 96 | 288 | 1.00 | 0.73 | 0.73 | 12.77 | 13265 | 19723 | 0 | 32.7 | 4.18 | 36 | 47.4 |
| decode 32 sliding | attn | `attn_kernel` | 256 | 128 | 3.00 | 0.65 | 0.65 | 11.10 | 15011 | 16852 | 12855 | 10.9 | 1.21 | 0 | 32.6 |
| decode 32 sliding | o | `sk2_kernel` | 256 | 256 | 2.00 | 0.97 | 0.97 | 8.10 | 10061 | 11355 | 8276 | 11.4 | 0.92 | 0 | 32.7 |
| decode 32 sliding | bnd1 | `_boundary1` | 32 | 512 | 1.00 | 0.24 | 0.24 | 6.11 | 1981 | 8466 | 0 | 76.6 | 4.68 | 100 | 5.5 |
| decode 32 sliding | pr | `sk2_kernel` | 128 | 288 | 1.00 | 0.97 | 0.97 | 17.18 | 25854 | 27783 | 0 | 6.9 | 1.19 | 4 | 64.2 |
| decode 32 sliding | pr | `sk2_kernel` | 96 | 320 | 1.00 | 0.73 | 0.73 | 6.75 | 5969 | 9112 | 0 | 34.5 | 2.33 | 36 | 27.7 |
| decode 32 sliding | route | `_route_split` | 32 | 256 | 6.00 | 0.04 | 0.04 | 5.50 | 1745 | 7404 | 0 | 76.4 | 4.21 | 100 | 1.2 |
| decode 32 sliding | moe | `moe_fused` | 132 | 576 | 1.00 | 1.00 | 1.00 | 105.50 | 175802 | 180979 | 173675 | 2.9 | 3.02 | 0 | 68.4 |
| decode 32 sliding | un | `sk2_kernel` | 128 | 256 | 1.00 | 0.97 | 0.97 | 17.31 | 26040 | 27875 | 0 | 6.6 | 1.14 | 4 | 63.3 |
| decode 32 sliding | bnd2 | `_boundary2` | 32 | 512 | 1.00 | 0.24 | 0.24 | 6.08 | 1991 | 8392 | 0 | 76.3 | 4.64 | 100 | 5.6 |
| decode 32 full | qkv | `sk2_kernel` | 96 | 288 | 1.00 | 0.73 | 0.73 | 13.02 | 14151 | 20248 | 0 | 30.1 | 3.92 | 36 | 46.5 |
| decode 32 full | attn | `attn_kernel` | 264 | 256 | 2.00 | 1.00 | 1.00 | 171.78 | 284897 | 296684 | 277387 | 4.0 | 6.82 | 0 | 81.3 |
| decode 32 full | o | `sk2_kernel` | 256 | 256 | 2.00 | 0.97 | 0.97 | 8.00 | 10034 | 11175 | 8054 | 10.2 | 0.82 | 0 | 33.2 |
| decode 32 full | bnd1 | `_boundary1` | 32 | 512 | 1.00 | 0.24 | 0.24 | 6.14 | 2005 | 8558 | 0 | 76.6 | 4.70 | 100 | 5.5 |
| decode 32 full | pr | `sk2_kernel` | 128 | 288 | 1.00 | 0.97 | 0.97 | 17.34 | 26146 | 27943 | 0 | 6.4 | 1.12 | 4 | 63.6 |
| decode 32 full | pr | `sk2_kernel` | 96 | 320 | 1.00 | 0.73 | 0.73 | 6.69 | 5826 | 9026 | 0 | 35.5 | 2.37 | 36 | 27.9 |
| decode 32 full | route | `_route_split` | 32 | 256 | 6.00 | 0.04 | 0.04 | 5.60 | 1809 | 7554 | 0 | 76.1 | 4.26 | 100 | 1.2 |
| decode 32 full | moe | `moe_fused` | 132 | 576 | 1.00 | 1.00 | 1.00 | 95.04 | 159019 | 164043 | 156933 | 3.1 | 2.91 | 0 | 63.3 |
| decode 32 full | un | `sk2_kernel` | 128 | 256 | 1.00 | 0.97 | 0.97 | 18.66 | 27261 | 30342 | 0 | 10.2 | 1.89 | 4 | 58.9 |
| decode 32 full | bnd2 | `_boundary2` | 32 | 512 | 1.00 | 0.24 | 0.24 | 6.18 | 2008 | 8559 | 0 | 76.5 | 4.73 | 100 | 5.5 |
| verify 1 sliding | qkv | `sk2_kernel` | 96 | 288 | 1.00 | 0.73 | 0.73 | 11.10 | 11272 | 16964 | 0 | 33.6 | 3.73 | 36 | 53.6 |
| verify 1 sliding | attn | `attn_kernel` | 33 | 256 | 2.00 | 0.12 | 0.12 | 8.51 | 2982 | 12411 | 0 | 76.0 | 6.47 | 99 | 1.6 |
| verify 1 sliding | o | `sk2_kernel` | 256 | 288 | 2.00 | 0.97 | 0.97 | 7.26 | 8714 | 9909 | 7620 | 12.1 | 0.88 | 0 | 36.4 |
| verify 1 sliding | bnd1 | `_boundary1` | 8 | 512 | 1.00 | 0.06 | 0.06 | 5.95 | 497 | 8242 | 0 | 94.0 | 5.59 | 124 | 1.5 |
| verify 1 sliding | pr | `sk2_kernel` | 128 | 416 | 1.00 | 0.97 | 0.97 | 19.71 | 28669 | 32341 | 0 | 11.4 | 2.24 | 4 | 64.5 |
| verify 1 sliding | route | `_route_split` | 8 | 256 | 6.00 | 0.01 | 0.01 | 5.50 | 451 | 7469 | 0 | 94.0 | 5.17 | 124 | 0.4 |
| verify 1 sliding | moe | `moe_fused` | 132 | 288 | 1.00 | 1.00 | 1.00 | 51.39 | 88383 | 89360 | 87919 | 1.1 | 0.56 | 0 | 69.6 |
| verify 1 sliding | un | `sk2_kernel` | 128 | 416 | 1.00 | 0.97 | 0.97 | 5.95 | 6834 | 7544 | 0 | 9.4 | 0.56 | 4 | 22.4 |
| verify 1 sliding | bnd2 | `_boundary2` | 8 | 512 | 1.00 | 0.06 | 0.06 | 6.11 | 496 | 8515 | 0 | 94.2 | 5.76 | 124 | 1.2 |
| verify 1 full | qkv | `sk2_kernel` | 96 | 288 | 1.00 | 0.73 | 0.73 | 11.46 | 11431 | 17581 | 0 | 35.0 | 4.01 | 36 | 52.1 |
| verify 1 full | attn | `attn_kernel` | 252 | 256 | 2.00 | 0.95 | 0.95 | 15.74 | 24514 | 25018 | 22996 | 2.0 | 0.32 | 0 | 28.0 |
| verify 1 full | o | `sk2_kernel` | 256 | 288 | 2.00 | 0.97 | 0.97 | 7.33 | 8813 | 10166 | 7842 | 13.3 | 0.98 | 0 | 36.0 |
| verify 1 full | bnd1 | `_boundary1` | 8 | 512 | 1.00 | 0.06 | 0.06 | 6.14 | 508 | 8561 | 0 | 94.1 | 5.78 | 124 | 1.5 |
| verify 1 full | pr | `sk2_kernel` | 128 | 416 | 1.00 | 0.97 | 0.97 | 19.94 | 28573 | 32732 | 0 | 12.7 | 2.53 | 4 | 63.8 |
| verify 1 full | route | `_route_split` | 8 | 256 | 6.00 | 0.01 | 0.01 | 5.54 | 454 | 7513 | 0 | 94.0 | 5.20 | 124 | 0.4 |
| verify 1 full | moe | `moe_fused` | 132 | 288 | 1.00 | 1.00 | 1.00 | 45.54 | 77633 | 78653 | 76875 | 1.3 | 0.59 | 0 | 65.7 |
| verify 1 full | un | `sk2_kernel` | 128 | 416 | 1.00 | 0.97 | 0.97 | 5.89 | 6623 | 7456 | 0 | 11.2 | 0.66 | 4 | 22.6 |
| verify 1 full | bnd2 | `_boundary2` | 8 | 512 | 1.00 | 0.06 | 0.06 | 6.11 | 491 | 8512 | 0 | 94.2 | 5.76 | 124 | 1.2 |
| verify 16 sliding | qkv | `qb_kernel` | 108 | 256 | 1.00 | 0.82 | 0.82 | 15.23 | 18749 | 23648 | 0 | 20.7 | 3.16 | 24 | 56.9 |
| verify 16 sliding | attn | `attn_kernel` | 128 | 256 | 2.00 | 0.48 | 0.48 | 12.93 | 16490 | 20085 | 0 | 17.9 | 2.31 | 4 | 15.6 |
| verify 16 sliding | o | `ol_projection` | 128 | 256 | 1.00 | 0.97 | 0.97 | 8.13 | 10612 | 11221 | 0 | 5.4 | 0.44 | 4 | 43.7 |
| verify 16 sliding | bnd1 | `_boundary1` | 128 | 512 | 1.00 | 0.97 | 0.97 | 6.56 | 8191 | 8992 | 0 | 8.9 | 0.58 | 4 | 20.1 |
| verify 16 sliding | pr | `nvjet_sm90_tss_96x64_64x10_4x2_h` | 96 | 384 | 1.00 | 0.73 | 0.73 | 25.34 | 29527 | 41712 | 0 | 29.2 | 7.40 | 36 | 65.6 |
| verify 16 sliding | route | `_route` | 128 | 256 | 5.00 | 0.19 | 0.19 | 6.21 | 7712 | 8330 | 0 | 7.4 | 0.46 | 4 | 8.0 |
| verify 16 sliding | moe | `moe_fused` | 132 | 576 | 1.00 | 1.00 | 1.00 | 153.38 | 257811 | 260643 | 250808 | 1.1 | 1.67 | 0 | 70.5 |
| verify 16 sliding | un | `nvjet_sm90_tst_128x64_64x8_1x2_h` | 128 | 384 | 1.00 | 0.97 | 0.97 | 20.61 | 31584 | 33179 | 0 | 4.8 | 0.99 | 4 | 71.2 |
| verify 16 sliding | bnd2 | `_boundary2` | 128 | 512 | 2.00 | 0.48 | 0.48 | 6.78 | 8580 | 9413 | 0 | 8.9 | 0.60 | 4 | 19.6 |
| verify 16 full | qkv | `qb_kernel` | 108 | 256 | 1.00 | 0.82 | 0.82 | 15.58 | 18989 | 24243 | 0 | 21.7 | 3.38 | 24 | 55.7 |
| verify 16 full | attn | `attn_kernel` | 264 | 384 | 2.00 | 1.00 | 1.00 | 102.75 | 170722 | 171753 | 169511 | 0.6 | 0.62 | 0 | 68.3 |
| verify 16 full | o | `ol_projection` | 128 | 256 | 1.00 | 0.97 | 0.97 | 7.65 | 9813 | 10311 | 0 | 4.8 | 0.37 | 4 | 46.5 |
| verify 16 full | bnd1 | `_boundary1` | 128 | 512 | 1.00 | 0.97 | 0.97 | 6.66 | 8269 | 9189 | 0 | 10.0 | 0.67 | 4 | 19.9 |
| verify 16 full | pr | `nvjet_sm90_tss_96x64_64x10_4x2_h` | 96 | 384 | 1.00 | 0.73 | 0.73 | 25.44 | 29835 | 41885 | 0 | 28.8 | 7.32 | 36 | 65.5 |
| verify 16 full | route | `_route` | 128 | 256 | 5.00 | 0.19 | 0.19 | 6.24 | 7664 | 8449 | 0 | 9.3 | 0.58 | 4 | 8.0 |
| verify 16 full | moe | `moe_fused` | 132 | 576 | 1.00 | 1.00 | 1.00 | 153.76 | 257238 | 260429 | 248277 | 1.2 | 1.88 | 0 | 70.3 |
| verify 16 full | un | `nvjet_sm90_tst_128x64_64x8_1x2_h` | 128 | 384 | 1.00 | 0.97 | 0.97 | 20.45 | 31258 | 33132 | 0 | 5.7 | 1.16 | 4 | 71.8 |
| verify 16 full | bnd2 | `_boundary2` | 128 | 512 | 2.00 | 0.48 | 0.48 | 6.72 | 8323 | 9253 | 0 | 10.1 | 0.68 | 4 | 19.8 |
| verify 32 sliding | qkv | `nvjet_sm90_tst_72x64_64x12_1x1_v` | 128 | 384 | 1.00 | 0.97 | 0.97 | 18.78 | 27305 | 29602 | 0 | 7.8 | 1.46 | 4 | 48.9 |
| verify 32 sliding | attn | `attn_kernel` | 128 | 256 | 2.00 | 0.48 | 0.48 | 16.19 | 24337 | 25916 | 0 | 6.1 | 0.99 | 4 | 24.9 |
| verify 32 sliding | o | `rl_early_projection` | 128 | 256 | 1.00 | 0.97 | 0.97 | 9.66 | 12614 | 13356 | 0 | 5.6 | 0.54 | 4 | 37.4 |
| verify 32 sliding | bnd1 | `_boundary1` | 256 | 512 | 1.00 | 1.94 | 0.94 | 10.88 | 15539 | 16739 | 8844 | 7.2 | 0.78 | 0 | 24.2 |
| verify 32 sliding | pr | `nvjet_sm90_tss_80x128_64x8_4x2_h` | 120 | 384 | 1.00 | 0.91 | 0.91 | 30.88 | 45307 | 50557 | 0 | 10.4 | 3.21 | 12 | 55.3 |
| verify 32 sliding | route | `_route` | 256 | 256 | 5.00 | 0.39 | 0.39 | 7.10 | 9397 | 9957 | 7696 | 5.6 | 0.40 | 0 | 14.0 |
| verify 32 sliding | moe | `moe_fused` | 132 | 576 | 1.00 | 1.00 | 1.00 | 197.02 | 329726 | 334837 | 324754 | 1.5 | 3.01 | 0 | 69.5 |
| verify 32 sliding | un | `nvjet_sm90_tst_128x128_64x6_1x1_` | 128 | 384 | 1.00 | 0.97 | 0.97 | 24.32 | 37768 | 39398 | 0 | 4.1 | 1.01 | 4 | 61.2 |
| verify 32 sliding | bnd2 | `_boundary2` | 256 | 512 | 2.00 | 0.97 | 0.97 | 9.76 | 13629 | 14715 | 8523 | 7.4 | 0.72 | 0 | 27.2 |
| verify 32 full | qkv | `nvjet_sm90_tst_72x64_64x12_1x1_v` | 128 | 384 | 1.00 | 0.97 | 0.97 | 18.72 | 27257 | 29330 | 0 | 7.1 | 1.32 | 4 | 49.1 |
| verify 32 full | attn | `attn_kernel` | 264 | 384 | 2.00 | 1.00 | 1.00 | 183.62 | 304995 | 307285 | 303103 | 0.7 | 1.37 | 0 | 75.5 |
| verify 32 full | o | `rl_early_projection` | 128 | 256 | 1.00 | 0.97 | 0.97 | 9.76 | 12783 | 13635 | 0 | 6.2 | 0.61 | 4 | 37.0 |
| verify 32 full | bnd1 | `_boundary1` | 256 | 512 | 1.00 | 1.94 | 0.94 | 11.30 | 16365 | 17355 | 9618 | 5.7 | 0.64 | 0 | 23.3 |
| verify 32 full | pr | `nvjet_sm90_tss_80x128_64x8_4x2_h` | 120 | 384 | 1.00 | 0.91 | 0.91 | 31.01 | 45259 | 50404 | 0 | 10.2 | 3.17 | 12 | 55.0 |
| verify 32 full | route | `_route` | 256 | 256 | 5.00 | 0.39 | 0.39 | 7.07 | 9386 | 9930 | 7807 | 5.5 | 0.39 | 0 | 14.0 |
| verify 32 full | moe | `moe_fused` | 132 | 576 | 1.00 | 1.00 | 1.00 | 189.09 | 315262 | 320923 | 310401 | 1.8 | 3.34 | 0 | 68.8 |
| verify 32 full | un | `nvjet_sm90_tst_128x128_64x6_1x1_` | 128 | 384 | 1.00 | 0.97 | 0.97 | 24.13 | 37379 | 38925 | 0 | 4.0 | 0.96 | 4 | 61.5 |
| verify 32 full | bnd2 | `_boundary2` | 256 | 512 | 2.00 | 0.97 | 0.97 | 9.73 | 13665 | 14690 | 8569 | 7.0 | 0.68 | 0 | 27.2 |


## Glue at T ≤ 32

`_boundary1`, `_route_split`, and `_boundary2` at T ≤ 32 are in the table and are not ranked. Each is one program per token (grid 1, 8, 16, or 32). Occupancy does not fill the machine: cycle min is 0, imbalance is 76–99%, and the loss is 4.21–6.19 µs per launch. 24 launches, sum of losses 126.6 µs, sum of loss×weight 3925. That is the known fixed latency chain. No new experiment.

At T = 256 the same kernels are ordinary grids. verify 32 `_boundary1` is 256 CTAs, 1.94 waves, fill 0.94, imbalance 5.7–7.2%, loss 0.64–0.78 µs. The second wave is almost full. It is not a top loss.

## Ranked losses

Non-glue loss×weight sums to 4980. The eight largest shape×kernel rows:

1. **verify 16 sliding pooler, `nvjet_sm90_tss_96x64_…`, loss 7.40 µs × 46 = 341.** Grid 96, 1 CTA/SM (shared memory binds), 0.73 waves, 36 idle SMs, cycle min 0, imbalance 29.2%, duration 25.34 µs, DRAM 65.6%. The full-layer twin is the same grid and 7.32 µs × 16 = 117. Cause: too few CTAs. The tile launches a partial wave, and the SMs that do run are uneven. Cheapest experiment: one shape, verify 16 sliding, a pooler tile or split whose `launch__grid_size` is at least 132, same ncu metrics. The verify-32 tile below is 120 and still short, so 120 is not the control.

2. **verify 1 sliding attention, loss 6.47 µs × 46 = 298.** Grid 33, block 256, occupancy 2, 0.12 waves, 99 idle SMs, imbalance 76.0%, duration 8.51 µs, DRAM 1.6%. Cause: too few CTAs. The full-layer twin at the same batch launches 252 CTAs, imbalance 2.0%, loss 0.32 µs. Cheapest experiment: one shape, verify 1 sliding, a head or query split that moves the grid toward 132, same ncu. If the grid stays near 33, the sliding KV does not have another independent block and this remainder is a latency floor.

3. **decode 1 sliding attention, loss 4.68 µs × 46 = 215.** Grid 32, occupancy 3, 0.08 waves, 100 idle SMs, imbalance 79.5%, duration 5.89 µs, DRAM 2.0%. Same cause as row 2. The full-layer twin is grid 252, imbalance 8.3%, loss 0.99 µs. Same experiment, on decode 1 sliding.

4. **decode 32 sliding qkv `sk2_kernel`, loss 4.18 µs × 46 = 192.** Grid 96, block 288, 1 CTA/SM, 0.73 waves, 36 idle SMs, imbalance 32.7%, duration 12.77 µs. Cause: too few CTAs. `sk2` has no cross-CTA reduction, so the grid stays 96 unless the K dimension is split. Cheapest experiment: one shape, decode 1 sliding (same launch, loss 3.79 µs), a K-split whose grid is at least 132, same ncu. That one launch is also decode 1 sliding 3.79 µs × 46 = 175, verify 1 sliding 3.73 × 46 = 171, decode 16 sliding 3.72 × 46 = 171, and the four full-layer twins at weight 16 (3.56–4.01 µs). Eight rows, sum of loss×weight 955. One K-split test covers the set.

5. **decode 1 sliding qkv `sk2_kernel`, loss 3.79 µs × 46 = 175.** Same grid, waves, and idle count as row 4 (imbalance 32.3%, duration 11.74 µs). Same experiment. A prior np2b ncu (job 0235) measured this kernel at 11.10 µs and 34.4% imbalance. Same shape of result.

6. **verify 1 sliding qkv `sk2_kernel`, loss 3.73 µs × 46 = 171.** Same 96-CTA launch (imbalance 33.6%, duration 11.10 µs). Same experiment as row 4.

7. **decode 16 sliding qkv `sk2_kernel`, loss 3.72 µs × 46 = 171.** Same 96-CTA launch (imbalance 33.1%, duration 11.23 µs). Same experiment as row 4.

8. **verify 32 sliding pooler, `nvjet_sm90_tss_80x128_…`, loss 3.21 µs × 46 = 148.** Grid 120, 1 CTA/SM, 0.91 waves, 12 idle SMs, imbalance 10.4%, duration 30.88 µs, DRAM 55.3%. The full-layer twin is 3.17 µs × 16 = 51. Cause: too few CTAs, a short last wave. The older roofline table prints grid 8 and waves 0.91 for this kernel. Waves 0.91 with 1 CTA/SM is 120 CTAs (`120/132 = 0.91`). 8 was an nsys GrdX, not the CTA count. `launch__grid_size` here is 120. Cheapest experiment: one shape, verify 32 sliding, a tile whose CTA count is 132 or 264, same ncu.

Just under the cut: verify 16 sliding qkv `qb_kernel`, grid 108, 0.82 waves, 24 idle SMs, loss 3.16 µs × 46 = 145 (full twin 3.38 × 16 = 54). Same "too few CTAs" cause, different kernel. And the second pooler `sk2_kernel` at decode 32 (grid 96, block 320, the launch after the grid-128 pooler): decode 32 sliding loss 2.33 µs × 46 = 107. Same 0.73-wave hole as qkv.

Full-attention kernels that already fill the machine are a different, smaller effect. decode 32 full attention is grid 264, 1.00 wave, 0 idle, imbalance 4.0%, duration 171.78 µs, DRAM 81.3%, loss 6.82 µs × 16 = 109. The loss is a few percent of a long, busy kernel, not an idle-SM gap.

## MoE, attention, pooler timelines

`sm__cycles_active` on `moe_fused` stays tight because the launch is a full wave of 132 CTAs and the grid barrier keeps every SM active. Idle is 0 on all 12 shapes. Formula loss is 0.50–3.34 µs (largest weighted: decode 32 sliding 3.02 × 46 = 139, verify 32 sliding 3.01 × 46 = 138). That number does not see phase-A end times.

No new instrumentation was added. Saved stamps from `problems/decode_layer/moegap/phase_exact.py` (default candidate `rebase/lab/v_moedbg.py`, file `moegap/results/phase_exact.json`, 5 reps × 132 CTAs) give the median across reps of max(A_done) − min(A_done):

| shape | ncu imb | ncu loss µs | phase-A spread µs | source |
|---|---:|---:|---:|---|
| decode 1 sliding | 3.1% | 0.99 | 2.1 | prior MEASURED, ROOFLINE §4 job 0252. `exact_0.pt` is absent, so this pass did not recompute it |
| decode 32 sliding | 2.9% | 3.02 | 3.23 | MEASURED from `phase_exact.json` (ROOFLINE §4 quotes 4.4 for job 0252) |
| verify 16 sliding | 1.1% | 1.67 | 9.22 | MEASURED from `phase_exact.json` (ROOFLINE §4 quotes 11.3) |
| verify 32 full | 1.8% | 3.34 | 14.37 | MEASURED from `phase_exact.json` (ROOFLINE §4 quotes 16.1) |

At verify 16 and verify 32 the stamp spread is several times the cycle-imbalance loss. Cause: serialized phases. CTAs finish phase A apart, then wait at the barrier, so cycle-active time looks even. Cheapest experiment: one shape, verify 16 sliding, a finer stream-K only on the tail of phase A, read back with the existing `phase_exact.py`.

Attention and the pooler have no per-CTA stamp reader in that script. Their distribution is the ncu table above. They do not sit behind a 132-wide grid barrier, and the idle-SM column is the result (tiny sliding attention; the 96-CTA pooler).

## What a full wave looks like

Output projection `sk2` at grid 256 is 2 CTAs/SM and 0.97 waves on every T ≤ 32 shape. Imbalance 8–13%, loss 0.59–0.98 µs. The first pooler `sk2` at grid 128 is 0.97 waves and about 1–2.6 µs. Those tails are real and small next to the 96-CTA launches.
