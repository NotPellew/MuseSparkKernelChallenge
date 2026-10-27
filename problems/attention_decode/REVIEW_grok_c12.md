CLEAN

## Issues

None.

## Evidence

Candidate `problems/attention_decode/cand_r12_frozen_c.py`, md5 `c7ad99607c04789f5803cfa6b0616158` (prefix `c7ad9960`). Board row `cand_r12_frozen_b.py`, md5 `8b7445a0829234ed52af3668608b255f`. Local GPU: RTX 5070 Ti, sm_120, opt-in shared memory 101376 bytes. Runs went through `dev/gpurun` with `OKC_MEM=8G`. No `okc` CLI.

### (a) Delta and regeneration

Both files regenerate byte-identical:

- F-c12: `python3 r12/mk_r12frozen.py cand_r11_frozen_b.py <out> --push-b1 --pipe "f1=2,0,8,132,1,1,1,0;s1=16,0,8,1,1,0,0,1;s16=6,0,8,1,1,0,1,0;s32=7,0,8,1,1,1,1,0" --sw --unr --pw "14848=8:full" --pf`
- F-b12: the same generator with `--push-b1 --pipe "f1=2,0,8,66,1,1"` only.

CUDA section hashes against F-b12: `_C1_CU`, `_MT_CU`, `_WV_CU`, and `_WV8_CU` are identical. `_SL_CU` grows 44885 to 52205 bytes (swap-AB tile, unrolled merge, SW/UNR launch arms). `_WV9_CU` grows 59563 to 60539 bytes (PW wait, programmatic launch, the blocked pre-kernel config). The Python diff is the header, `_sl_geom` sw/unr bits, the 8-element route update, the usable check `any(c[1][5:])`, `/w` `/u` in `_fmt`, `_R12_PW` host glue, compact RoPE in `_pre_kernel_r`, `_pre_kernel_rb` / `_pre_rb`, and `_BUILD_EST`. Nothing else moves.

Exact check `bd62bb2dc1af4b97`: speedup 2.1570986352562587, CI [2.124742155727415, 2.1894551147851025], tests 16/16. Judge paired lab R12-9 `aab4f7013cd44245`, every changed shape faster than F-b12 with the CI above 1, controls on the unchanged routes, SCORE ×1.0153:

| shape | route | paired | CI |
|---|---|---|---|
| sd1 | sl/n16/p/u | ×1.0304 | [1.0217, 1.0394] |
| fd1 | sl/n2/c132/p/q/w | ×1.0132 | [1.0049, 1.0204] |
| sv16 | wv9 BN64 OVL | ×1.0742 | [1.0687, 1.0794] |
| sd32 | sl/n7/p/q/w | ×1.0618 | [1.0573, 1.0654] |
| fv1 | wv9 BN64 OVL | ×1.0561 | [1.0520, 1.0586] |
| sd16 | sl/n6/p/w | ×1.0185 | [1.0141, 1.0216] |
| sv32 | wv9 BN64 OVL | ×1.0388 | [1.0355, 1.0435] |
| sv1 control | wv/s33 | ×1.0023 | [0.9933, 1.0092] |
| fv16 control | wv9 TU | ×0.9997 | [0.9957, 1.0018] |

Load ratios: d1 ×1.0234, d16 ×1.0051, d32 ×1.0123, v1 ×1.0190, v16 ×1.0233, v32 ×1.0090. Errors on the lab stayed at the route's previous error except sliding v16 (0.0082 to 0.0103), which is the compact-RoPE quantization and is still under the 3% floor.

### (b) SW

Swap-AB is decode-only (`static_assert` `!VER && NW == 8`). The host also forces the SW bit off unless `length == 1` and `nw == 8`, so verify never enters it. Decode has `jA == jB == 0`, so the two halves of the base m16n8k16 tile are the same 8 query heads, and the swapped tile's single `lo`/`hi` pair matches that. Scores, the xor-4/8/16 max, and the scratch store (`me[2 + 4*g + dm]`, `me[2 + 32 + 4*g + dm]`) land on the same linear 64-dim rows the existing in-CTA merge reads. The merge, the cluster push, PIPE, and the epilogue are the shared code.

Against the same inputs with the SW bit cleared:

- full d1, launched ns=2 PIPE+SW: 0 bf16 byte diffs, reference relative L2 3.5e-3.
- sliding d16, launched ns=6 SW: 4 bf16 bytes differ, both sides pass, both report relative L2 4.6e-3.
- sliding d32, launched ns=7 PIPE+SW: 2 bf16 bytes differ, both sides pass, both report relative L2 4.5e-3.

A different accumulation order does not have to be bitwise. Harness, stress, and the sanitizers below cover these routes.

### (c) UNR

The unrolled merge is 16 index-clamped loads. For `k >= NS` the weight is 0 and the index is clamped to 0, so it does not read past the grouped loop's staging. At `NS == 16` the fmax / ex2 / fma order is the same as the grouped loop (`k = 0..15`). No route requests `ns > 16` with UNR, and `_sl_geom` never grows a cluster past 16, so ranks are not dropped. The host turns UNR off for verify the same way it turns SW off.

The bound is not enforced in code. `_sl_geom` keeps the UNR bit while it searches smaller cluster sizes. This GPU reports `sl_clusters` occupancy 0 for every 16-CTA cluster (smem 32 KB through 164 KB). Occupancy at 8 CTAs is 17 (32–48 KB) or 6 (64–96 KB). The scored sliding d1 entry requests ns=16 with UNR and push, and the launch that comes back is ns=8, push=1, unr=1, smem=75920. The same shrink happens on the other in-band sliding-B1 shapes (ctx 1700, 2048, 2600). `ROUTE_BAD` was `push_ns1=0`, `unr_lt16=4`.

That launch is still correct here. On the scored sliding d1 input, UNR at ns=8 matched the grouped merge bitwise (0 output byte diffs) and passed the reference (relative L2 3.7e-3). Harness, the 2000-replay soak, memcheck, synccheck, and racecheck all ran that fallback and passed. The 16-rank body itself did not execute on this GPU. It is what H200 runs: cluster 16 is the first size `_sl_geom` tries, UNR adds no shared memory over F-b12's sliding d1 push (which already schedules ns=16 there), and exact check `bd62bb2d` ran `sl_kernel<false, 8, 0, false, false, true>` and passed. The template name does not encode the cluster size. The paired ×1.030 against F-b12's ns=16 push is the lab evidence that the fast path, not the ns=8 fallback, is what the judge timed.

### (d) PW

Scope is `_R12_PW = {14848: (8, 'full')}` only. Full verify B1 upgrades `(64, 6, 2, 1, 0)` to VAR 14848 and then, because the layer is full and `_cid9` of `14848|16384` is compiled, to 31232. Sliding layers with VAR 14848 keep `_pre_r`. FUSE (bit 16) is clear, so the in-kernel new-token store stays in `if constexpr (FUSE)` and the pre-kernel is the only writer. NOFC (bit 4) is clear on both 14848 and 31232, so the consumer still executes `if (!NOFC) fence_async_smem()` at line 6567 (`fence.proxy.async.shared::cta`). That fence is not in the WV9 diff.

Loader order at lines 6271–6287: two page-table lookahead loads (inputs: `p.pt`, sequence), then `asm volatile("griddepcontrol.wait;" ::: "memory")`, then `issue_q` of `p.q8`, then the K/V `cp.async` loop. The wait has a compiler memory clobber, so those reads are not hoisted. Consumers read shared memory only after the mbarriers those copies fill.

`_pre_kernel_rb` calls `gdc_launch_dependents()` as its first statement, before the stores. That is the overlap of WV9's page-table prologue. It is not a missing release. In PTX, `griddepcontrol.wait` waits until prerequisite grids have completed and their memory operations are visible to the waiting grid. `griddepcontrol.launch_dependents` only tells the scheduler that dependents may start once every CTA has issued it or exited. It does not make `wait` return, and it does not publish memory. A dependent that uses `wait` still sees a finished primary. The trigger-after-the-last-store rule would apply to a flag the consumer spins on. This consumer spins on `griddepcontrol.wait`.

Blocked pre-kernel versus `_pre_r`, the accurate `_pre`, and `reference.py`, full layers (RoPE off, the only shipped PW scope). Byte diffs of q8 and of the written K and V rows:

| shape | tokens | q / k / v vs `_pre_r`, `_pre`, and reference | tail rows |
|---|---|---|---|
| full q_len 1 | 1 | 0 | 0 |
| full q_len 5 | 5 | 0 | 0 |
| full q_len 8 | 8 | 0 | 0 |
| scored full v1 | 8 | 0 | 0 |
| full batch 3, q_len 8 | 24 | 0 | 0 |

q_len 5 is not a multiple of TOK=8. The masked tail did not write cache rows outside `cache_loc`, including when the dummy location is 0. On a sliding layer, where PW does not use `_pre_rb`, fast RoPE versus the accurate pre-kernel differed by 1 K byte of 16384 (below).

### (e) Compact RoPE

`--pf` edits only `_pre_kernel_r`. `_pre_kernel_rb` keeps libdevice `cos`/`sin` and is compiled with `ROPE=false` on full layers. The new math is the same as SL `norm_rope8`: fp64 `fma(-rint(a * 0.15915494309189535), 6.283185307179586, a)`, then `fast_cosf` / `fast_sinf` (SL uses `__sincosf` on that reduced angle).

Against torch fp32 `cos`/`sin` (what `reference.py` `_rope` calls), over 20 positions from 0 through 2^20+15 and the 32 RoPE frequencies at theta 500000: max absolute cos/sin error 4.17e-7, p99 2.98e-7. After the same rotation of 4096 RMS-normalized vectors and a cast to FP8 E4M3, 21 of 5,242,880 bytes differ.

Shipped `_pre_kernel_r` versus the reference's fp32 RoPE and versus the old accurate pre-kernel:

- sliding verify B16, ctx 80000: q8 0 of 131072 bytes, K 1 of 16384, V 0.
- sliding q_len 8 at ctx 1048576 (positions past 2^20): 0 bytes on q, K, and V.

V is unnormalized in both, so a V diff would have been a real mismatch. Queries stay FP8 E4M3, which is the coarsest rounding TASK.md allows. Scored sliding-verify outputs landed at relative L2 6.5e-2 to 8.3e-2 against bounds of 0.15. The 8% cache check is inside `check_implementation`, and those cases passed.

### (f) Routing

No table entry requests cluster size 1 with push. Full d1 is ns=2, ncl=132, PIPE+SW+push. Sliding d1 is ns=16, UNR+push. Sliding d16 is ns=6, SW+push. Sliding d32 is ns=7, PIPE+SW+push. The fallback that strips PIPE/SW/UNR keeps the requested ns and the push bit (`c[1][:5]`), which is ns=16 or ns=2, both at least 2.

`_sl_geom` can still return n=1 with the push bit set, because the search order ends at 1 and the bit is not cleared. It did not on any routed shape. A direct request of ns=1, push, ncl=132, max_tok=80000 came back as ns=2: n=1's tile scratch does not fit in 101376 bytes, and a smaller cluster only needs more scratch. On this GPU n=2 at the full-d1 smem (92392) has occupancy 35, so the search stops there. `ROUTE_BAD push_ns1=0` across the 16 tests, 12 scored shapes, 11 nearby shapes, and 20 extras (short contexts, the 0.8 and 1.25 span edges, page 16 and 64, kv_scale 1/64, batch 2/8/64, dp heads).

Shapes outside the tuned span band, or with a page size other than 1, miss the table. They take the heuristic: sliding SL with no push and no UNR, full decode C1, or the existing WV9 verify heuristic. dp heads (128/16) stay on the h128 path. Examples: ctx 1630 sliding B1 is just under the band and launches ns=8 with push=0; ctx 120000 full B1 is over the band and uses C1; ctx 70000 full B1 is inside the band and launches PIPE+SW at ns=2.

### (g) Local runs

`harness_ad.py --graph` (eager plus two fresh-input replays), all inside the reference bound:

- tests: 32/32 PASS, including ctx 1048576 full q_len 8 (relative L2 9.8e-2, bound 0.15) and the dp-head cases.
- scored: 24/24 PASS. Sliding decode errors about 4e-3 to 5e-3. Full verify B1 2.3e-2 against a bound of 0.072. Sliding verify about 6e-2 to 8e-2 against 0.15.
- nearby: 22/22 PASS.

`r12/attn_stress.py`, 4 fresh inputs per shape, capture once, L2 flush, reference check: 18/18 OK, 0 failures. The set is the gate list (scored routes, ctx 10/500/1.7K/3K/20K/80K/100K, pages 1/16/64, kv_scale 1/64, batch 2).

Sanitizers, each with a control that actually fired. Candidate runs reported 0 errors or 0 hazards, and the driver printed `done ALL OK` with a passing reference check on every shape:

- memcheck, synccheck, racecheck on the SL push routes, including natural sliding d1 / d16 / d32 and forced PIPE+SW `sl=2,0,8,132,1,1,1`. Racecheck used `--racecheck-memcpy-async no`.
- the same three tools on PIPE+SW at ctx 9000 and on scored full d1, plus forced SW at ns=6 and PIPE+SW at ns=7.
- the same three tools on WV9 normal (full v1 at ctx 3000 and ctx 80000, full v16, sliding v16) and racecheck on the `-DWV9_SYNC_LOAD` build.

Positive controls:

- synccheck: divergent `__syncthreads`, `ERROR SUMMARY: 16 errors`.
- racecheck, tiny shared race: `RACECHECK SUMMARY: 1 hazard`.
- racecheck, `san_sl.py` `pos:` build with the new-token `__syncthreads` removed: `1 hazard`.
- memcheck: a 4-byte store one byte past a 16-byte `cudaMalloc`, `Invalid __global__ write`, `ERROR SUMMARY: 7 errors`. A first attempt stored one past a `torch.zeros(4)` and reported 0 errors, because the caching allocator's block is larger than the tensor. That run is not the control.

Replay soak, guild t/42: one synced replay as the golden (also reference-checked), then 2000 queued graph replays, `synchronize` every 20, bitwise compare of the bf16 output to that golden. 0 mismatches on all six shapes: sliding d1 (UNR fallback), full d1 (PIPE+SW), sliding d16 (SW), sliding d32 (PIPE+SW), full v1 (PW), sliding v16 (compact RoPE).

## Residual

`_sl_geom` does not clear UNR when the launched cluster is below 16, and it does not clear push when the launched cluster is 1. Neither fired on a shape this GPU can schedule the way the judge does. Cluster 16 is absent here, so the local sliding-d1 run is the ns=8 fallback, which is correct but is not the 16-rank body. Cluster 1 with push was not reachable: the explicit route is gone, and the smem of n=1 is larger than the smem of n=2. A device that can place some cluster of size at least 2 will not select n=1. A device that can place 16 CTAs will not select the UNR fallback.
