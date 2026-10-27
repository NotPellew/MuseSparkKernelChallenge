CLEAN

**Issues found:** none — no blocker, major, or minor issue was confirmed in `problems/attention_decode/cand_r2a_frozen.py`. I found no rule violation, wrong-attention path, precision reduction, graph-replay hazard, or nearby-shape routing defect that warrants changing the file before submission.

## Independent diff and reachability review

- I diffed the file against `cand_c1_frozen.py` first. The scored changes are the `h128` full-verify selections at B16/B32, new C1 decode configurations, and the shared C1 softmax/masking changes (`cand_r2a_frozen.py:613-749,1975-1987`). The check profile confirms `dec_kernel<..., false>` on the C1 decode shapes and FA3 on the two `h128` shapes (`profiles/cand_r2a_frozen.8eb3f8034dbb426f.txt:40-52,88-96,110-117`).
- The new FP8-probability (`P8`) implementation is not instantiated by the launcher: decode uses `dec_kernel<..., false>` and the other FP8-QK verify path uses `ver_kernel<..., false>` (`cand_r2a_frozen.py:1673-1677,1684-1687`). The executed C1 PV paths retain FP16 probabilities and FP32 accumulation. The new `vf_kernel` keeps Q in FP16, which is finer than permitted E4M3, and also uses FP16 P with FP32 accumulation (`cand_r2a_frozen.py:1332-1448,1504-1516`).
- All table and heuristic K1 configurations have `PV_FP8=0` (`cand_r2a_frozen.py:1967,1975-1987`). I found no reachable lower-precision PV change, sparse/top-k path, or attention-weight-based value skipping.

## hdim-128 two-KV-head proof

- The cache view merges exactly the two adjacent 64-element heads into one 128-element head without changing pages, token rows, or cache contents (`cand_r2a_frozen.py:1925-1929`). For original KV head `g = h // 8`, `_pre_kernel` stores quantized Q at `g*64` and explicit FP8 zeros at `(1-g)*64` (`cand_r2a_frozen.py:1795-1799`). Thus each 128-dot is exactly `q_h · K_g + 0 · K_other`; no rounding or dequantization of the other K head can enter the logit for finite FP8 cache values.
- The nonzero Q half is computed by the same normalization/RoPE and E4M3 conversion as the 64-dim path. The zero half is not derived from Q and cannot acquire a nonzero value through scaling. There is no addition or mixing of the two original Q heads before quantization.
- `_post_kernel` selects exactly output half `g` for query head `h` and computes RMSNorm over only those 64 values (`cand_r2a_frozen.py:1817-1823`). FA3's other V-half output is therefore discarded before RMSNorm and cannot contaminate the result. The selected half uses the softmax weights from `K_g` with `V_g`, as required.
- The explicit softmax scale remains `sm_scale * qk_scale_factor` (`cand_r2a_frozen.py:1937-1941`), matching `baseline.py:119-123`; it is correctly not changed to `1/sqrt(128)`. Cache lengths, query offsets, page table, causal flag, and window are also unchanged. `num_splits` and `pack_gqa` alter scheduling, not coverage or precision.
- New K/V are divided independently by the tensor `k_scale` and `v_scale` before FP8 storage (`cand_r2a_frozen.py:1802-1806`). For scaled caches, `h128` passes independent K and V descales of shape `[B,1]` (`cand_r2a_frozen.py:1933-1941`). This is the correct FA3 contract for the viewed single KV head: upstream checks `[batch, num_heads_k]` for each descale ([FA3 `flash_api.cpp`](https://github.com/sgl-project/sgl-flash-attn/blob/f89bc230/hopper/flash_api.cpp)). The problem's scales are per-tensor scalars, so one scale covers both 64-dim halves; K and V scales are not conflated.

## C1 changed-math review

- `POFF` multiplies both softmax numerator and denominator by `2^8`; it is removed when forming split LSEs (`cand_r2a_frozen.py:675-684,1164-1167,1323-1325,1616-1618`). The cross-warp and cross-split merges consume the normalized partial and corrected LSE consistently. This does not skip small-probability values or change the attention set.
- Scores remain unscaled only until the tile maximum; the maximum and exponentials then use `sc = sm_log2 * k_scale`, and masking still occurs before both (`cand_r2a_frozen.py:641-684,786-839,1382-1435`). Valid KV scales are positive. Full tiles use the mask-free specialization only when every key is valid and, for verify, visible to both rows owned by that warp (`cand_r2a_frozen.py:1112-1116,1292-1302,1584-1597`). Tail and window edges remain masked.
- Lazy rescaling multiplies every prior accumulator and denominator by the same per-head alpha whenever any lane updates a maximum (`cand_r2a_frozen.py:659-674,813-828,1409-1424`). Skipping the update only when all alphas equal one is exact.

## Freeze, graph, and fresh-input rules

- `TUNE=False` (`cand_r2a_frozen.py:38`), and `_tune()` is called only under that flag at import (`cand_r2a_frozen.py:2459-2477`). It is not called by `kernel_fn`. The H200 log contains only C1 build time and the static table, with no sweep (`profiles/cand_r2a_frozen.8eb3f8034dbb426f.log:1-2`). The retained tuning function definitions do not execute.
- `kernel_fn` dispatches only from `config` and page-table shape (`cand_r2a_frozen.py:2024-2061`). Q, output, and partial workspaces are allocated afresh from shapes; persistent state is limited to constants, hardware properties, compilation, and self-resetting counters. No input-derived output or attention data is cached.
- The tensor-to-host reads in `_attn_torch` and `_attn_torch128` (`cand_r2a_frozen.py:1848-1850,1904-1906`) are local no-FA3 stand-ins, not the H200 submission path. With no FA3 and the normal `FORCE=None`, `_choice` replaces hybrid selections (`cand_r2a_frozen.py:2047-2049`); with FA3, `_run_h128` calls `_fa3` instead (`cand_r2a_frozen.py:1930-1945`). The passed H200 graphs exercised the real FA3 route.
- I found no reference import, harness/frame inspection, timing patch, harness I/O, network use, secret access, loaded-module edit, or explicit process launch. Import performs constant setup and ordinary `load_inline` compilation only.

## Nearby shapes and routing

- Fixed table entries retain the attended-span guard of 0.8–1.25 times the tuned span (`cand_r2a_frozen.py:2019-2031`). Only the B16/B32 full-verify entries select fixed-split `h128`; other contexts do not inherit those split counts.
- Untuned verify uses `h128` only for full attention, batch at least 8, two KV heads, and head dim 64; it uses `num_splits=0`, FA3's own heuristic (`cand_r2a_frozen.py:2034-2046`). Batch-1 and sliding cases retain the 64-dim hybrid. Decode does not use the untuned `h128` route, and DP-head cases cannot satisfy `_h128_ok`.
- The 128-dim view preserves page geometry and uses the same page table. FA3 documents arbitrary page block sizes, and the candidate adds no page-1-only indexing. I found no context-keyed table without a span guard and no nearby 1M, q_len, scale, or window-edge correctness defect.

## Validation evidence

- Judge check `8eb3f8034dbb426f`: 16/16 tests passed, 1.5622037635x, with the real H200 `h128` path checked and graph-timed on B16/B32 full verify (`profiles/cand_r2a_frozen.8eb3f8034dbb426f.json:3848-3860`).
- Using `dev/gpurun` and `.venv-judge/bin/python`, I ran six eager `h128` cases against the provided reference/cache checks: full/sliding, page 1/16/64, q_len 4/8, window edges, scale 1/64, and unequal K/V scales. Every case passed. On every case I also verified byte-for-byte that the zero halves are exactly zero and the nonzero halves equal the 64-dim Q conversion.
- I ran six C1 cases eagerly and captured/replayed each on three fresh inputs: full mixed lengths with page 16 and scale 1/64, sliding window edges, and both verify kernel variants. All eager checks and all 18 graph replays passed.
- Local hardware is sm_120 without FA3, so the local `h128` executions used its torch stand-in; they validate the candidate's Q construction, cache scaling, output split, and reference equivalence, not an additional H200 FA3 run. The actual FA3 evidence is the passed H200 check plus the API/source and argument-equivalence review above.
