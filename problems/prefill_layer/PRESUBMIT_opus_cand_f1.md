# Pre-submit review: cand_f1.py (judge check e15271ba5102415e, 1.197x)

Reviewer: Opus, 2026-10-24. Local box: RTX 5070 Ti (sm_120). Scripts are in /tmp/pf1/ (not candidate files). Nothing in
problems/prefill_layer was modified except this file.

## 1. Hash proof
`python3 dev/okc_hash.py e15271ba5102415e problems/prefill_layer/cand_f1.py`
-> `MATCH job=e15271ba5102415e file=problems/prefill_layer/cand_f1.py problem=muse_prefill_layer status=done`

## 2. Frozen / no tuning at import, prepare, kernel_fn
- `TUNE = False` is the only assignment (line 117); every use (`prepare` lines 1790, 1794, 1799) reads the module value.
- `_tune`, `_tune_moe/attn/misc/e2e`, `_graph_time` (the only CUDA-event timing) and `_synth_routing` (the only use
  of `SWEEP_SKEW`) are reached only via `if TUNE: _tune(state)` -> dead code in this file. `BOOST_SKEW` is likewise
  used only by `_router_boost` (tune-only). `time` is used only inside `_tune*`.
- The frozen path runs `_validate_frozen`: graph-captured MoE-only replays (6 fresh synthetic routings) and 3 whole-layer
  replays per non-default MoE bucket vs the torch reference / the eager Marlin plan. No timing; it can only drop a bucket
  back to Marlin on a correctness miss. Judge log: both deq buckets "-> ok" (MoE 5.0e-3, layer 4.1-4.5e-3, ids equal).
  Judge prepare took 9.3 s (setup record), well inside 300 s.

## 3. Rules lens (line-by-line read of all 1813 lines)
- NVFP4 stays NVFP4: `w13r/w2r` (uint8 E2M1) and `w13s/w2s` (E4M3) are byte clones; `gs*2^8` is an exact
  power-of-two rescale of the FP32 global scale. The BF16 `scratch13/scratch2` buffers are allocated EMPTY in prepare
  and refilled inside every timed call by `_dequant_kernel` for exactly the experts that call routes to (the GEMMs read
  only those experts). Proven below: NaN-poisoning the whole scratch before every eager call and every graph replay
  changes nothing (all checks pass, no NaN), so no call ever reads a value it did not write itself. The dequant cost is
  in the profile (672-829 us per call at T=16384, 717-791 us at T=3012).
- Decode exactness: `_dequant_kernel` at the frozen tile (32,256,4) with the inline-asm decode reproduces
  e2m1*sf*2^-8 EXACTLY (bf16 == fp64 value) for all 32 experts of w13 and w2 of the judge-like weights; with the
  global scale it is within 1 fp32 ulp of `nvfp4.dequantize` (max rel 1.16e-7; the helper rounds sf*gs first). The skip
  path leaves experts with zero routes untouched (/tmp/pf1/decode_exact.py: DECODE EXACT).
- BF16 activations where SGLang keeps BF16: pn (GEMM1 input), inter (GEMM1 output after SiLU*up, FP32 epilogue then one
  bf16 rounding), y (GEMM2 output), the weighted sum, all BF16; FP32 accumulation everywhere.
- Router: one [T,512] GEMM of BF16 hi|lo with FP32 output, summed in FP32 in the routing kernel (allowed form).
- FP8 KV stays FP8: `_qkpost_kernel` stores k/kscale, v/vscale as E4M3 to cache_loc; `fa3c` copies the FP8 bytes of
  each request's first cache_seqlens[b] rows into a contiguous buffer every call (no caching), FA3 reads FP8.
- Queries: E4M3 of the normalized q, qk_scale_factor folded into softmax_scale (the reference's FP8 form).
- Every key: FA3 with causal + full context (full layers) or window (2047, 0) (sliding); no sparsity/skipping.
- CUDA graphs: no host syncs or value-dependent allocation/branching in kernel_fn (`_plan_for` branches on T bucket,
  page_table width, page_size, window, kv_scale, rope_theta = shapes/config only; scheduler_metadata is None for prefill).
  Side stream fork/join is capture-safe; `record_stream` only when not capturing.
- Fresh inputs: nothing derived from `data` survives a call; `state["cnt"]` is zeroed at the start of each call's
  routing section, `state["cur"]` by the align kernel each call.
- No reference import, no harness access, no patching of other modules, no processes/network.

## 4. Correctness at large T on every path
Paths on the H200: T bucket 753 (T < 1506.x) -> SGLang Marlin (the baseline's own MoE); buckets 3012 (1506 < T < ~7025)
and 16384 (T > ~7025) -> dequant scratch + Triton BF16 grouped GEMM (BM 128, GM 8, 264-program persistent grid).
Fallback if `_validate_frozen` misses: Marlin for that bucket. ("tri", the fused NVFP4 Triton GEMM, is only the
default when sglang/Marlin is missing, i.e. never on the judge.)

- Root cause of the earlier T=16384 failures (check 2 rel 0.537, r2b replays 0.54/0.78): `_align_kernel` zeroed `cnt`
  in the same CTA that loaded it. cand_f1's align never writes cnt (line 359-379); cnt is memset per call on the side
  stream before the routing kernel, and the main stream joins before align. Align stress with cand_f1's kernel:
  0/1500 mismatches at 4, 8 and 16 warps (tests/test_align_race.py; the racy r2b kernel failed 1144/1500 at 16 warps).
- Judge evidence: check e15271ba passed the 5 tests (T=4096 runs the deq path) and all 48 checked timed repetitions,
  6 of them per T=16384 shape (4 shapes) and per T=3012 shape (2), plus 6 MoE-only + 3 layer replays per deq bucket in
  prepare. With the old race (~1 in 3 replays wrong) the chance of all ~60 deq executions passing would be ~1e-10.
- No other inter-kernel race found by reading: routing (atomics into zeroed cnt) -> align (reads cnt, writes
  cur/base/total/bexp/padding) -> scatter (atomics on cur, bounded by base counts) -> dequant (reads counts copy in
  base) -> GEMM1 -> GEMM2 -> wsum (posmap), each a separate launch on one stream; no intra-kernel read-after-write.
- Index math: 64-bit row offsets in the GEMMs, dequant, wsum, boundary, qkpost, gather; inter/y sized for the worst
  case (all T*8 routes local); grouped (GM=8) tile mapping is a bijection including the last partial group.

## 5. Local runs (sm_120, `dev/gpurun`, graph replays of kernel_fn on fresh judge-like inputs)
Harness: /tmp/pf1/review_local.py loads cand_f1.py unmodified and only (a) swaps FA3 for a graph-capturable torch
stand-in with FA3's semantics (so the fa3/fa3c code incl. `_kv_gather_kernel` runs), (b) lowers the pipeline stage
count of the frozen deq GEMMs to fit 101 KB smem (GEMM1 s4->s2, GEMM2@3012 s4->s3; BM/BN/BK/GM/warps/264-program grid
identical; GEMM2@16384 unchanged). Marlin is not available locally, so the 753 bucket and the validation base plan
use the file's "tri" default. Every case: reference.generate_input via case_fields (judge-like local_start/skew),
NaN-fill of the whole dequant scratch, eager call -> reference.check_implementation; then one captured graph replayed
on 2 fresh inputs (scratch NaN-filled before each replay), each checked. prepare's `_validate_frozen` passed locally
for both deq buckets (MoE 5.0e-3, layer 4e-4).

- 5 TASK tests + 6 dev_harness NEARBY (page 64, kv_scale 1/64, agentic/mixed spread, odd T, T=1999/2048/4096 on the deq
  path): 33/33 checks PASS.
- Bucket edges / nearby (fixed spread): T=1507 (smallest deq T), B3/B4 ctx 80000 full q753 (deq + fa3c @3012),
  B4 ctx 80000 sliding q753, T=7030 full ctx 2000 (16384 bucket, fa3c pack_gqa), B1 ctx 50000 full q8192 (fa3c),
  B1 ctx 4096 sliding q8192 page 64 outliers kv 1/64: all PASS (eager + 2 replays).
- Scored T=16384 shapes, judge-like routing (11-19 of 32 experts touched, top expert 8.2k-15.4k routes):
  ctx0 full, s32k sliding (default router and router_seed 2026: 2.18 routes/token), f32k (fa3c pack_gqa),
  f64k (fa3c): all PASS, eager + 2 fresh-input replays each, no NaN, update err 2.0e-2..5.7e-2 vs bounds 4.8e-2..1.4e-1.
- Decode exactness and align race: see sections 3 and 4.

## 6. ISSUE (major, fix before submit): fa3c hands FA3 uninitialized KV rows past cache_seqlens
`_attention` "fa3c" (lines 643-654) allocates `kc/vc = torch.empty((batch, s_max, 2, 64))`, s_max = page_table width *
page_size, and `_kv_gather_kernel` (556-567) writes only rows j < cache_seqlens[b]. Rows [cache_seqlens[b], s_max) keep
whatever the allocator block held. FA3's contiguous-KV path (the TMA path, per NOTES) loads K/V in whole kBlockN tiles
bounded by the tensor's S, not by cache_seqlens; scores of those columns are masked, but P(=0) x V(NaN) = NaN in the
PV MMA. E4M3 has NaN encodings (0x7F/0xFF), common in recycled bf16/fp32/int bytes.

- Scored shapes are NOT affected: page 1 + fixed spread -> s_max == cache_seqlens[b], empty tail (that is why the
  judge passed). Affected: full layers on the fa3c table entries (T bucket 3012 with ctx ~>72k; T bucket 16384 with
  1024 <= ctx < ~72k) whenever page_size > 1 and (ctx + q_len) % page != 0, or batch > 1 with uneven lengths
  (agentic/mixed spread). E.g. the scored t4-full shape with 64-token pages (80753 -> 80768: 15 garbage rows/request).
- Probe (eager, page-64 t4-full): the 15 tail rows a 128-row tile reads past seqlen held 7-18 NaN-pattern V bytes
  per request. With a stand-in that reads exactly up to the 128-row tile boundary (FA3-TMA-like), these nearby
  shapes FAIL with NaN outputs and garbage routing ("expert id out of range"): B4 ctx 80000 full q753 page 64 (eager
  and replay 1), B4 ctx 80000 full q753 agentic (eager, replay 1), B2 ctx 30000 full q4096 page 64 agentic kv 1/64,
  B8 ctx 6000 full q1000 mixed. With a stand-in that reads only rows < cache_seqlens, all of them PASS, so the
  gather/MoE are correct and the tail is the only cause. Not reproduced on a real FA3 (no sm_90 here): verdict
  PLAUSIBLE, high confidence (the team's own tests/test_gather.py pre-zeroed its buffers, so this was never exercised).
- Fix (zero cost on the scored shapes, where the tail is empty): zero-fill the tail in `_kv_gather_kernel`:
  ```
  inb = j < S
  tl.store(ko_ptr + dst, tl.load(kc_ptr + phys[:, None] * W + c, mask=m[:, None], other=0), mask=inb[:, None])
  tl.store(vo_ptr + dst, tl.load(vc_ptr + phys[:, None] * W + c, mask=m[:, None], other=0), mask=inb[:, None])
  ```
  (grid already covers cdiv(s_max, 128) blocks). Gating fa3c off for page_size > 1 alone would not cover agentic
  batch > 1, so prefer the zero fill.
- Fix verified locally on a copy (/tmp/pf1/cand_f1_tailfix.py, only those 3 lines changed): the 4 failing nearby
  shapes PASS eager + 2 replays each (12/12) even with the strictest stand-in that reads EVERY buffer row.
  After the fix the file needs a new check (content hash changes); expected per-shape timing identical.

## 7. Profiles: this check (e15271ba) vs earlier passing runs (no prefill board entry exists)
| shape | sweep1 f41c1f67 | r2b f7b0ecd9 | f1 e15271ba | f1 MoE/attn path |
|---|---|---|---|---|
| t1 sliding (w46) | 1.024 | 1.017 | 1.026 | Marlin, fa3 |
| t1 full (w16) | 1.015 | 1.018 | 1.015 | Marlin, fa3 |
| t4 sliding (w46) | 1.008 | 1.009 | 1.145 | deq 1208+791 us vs Marlin ~2300+53 |
| t4 full (w16) | 1.002 | 1.003 | 1.071 | deq 1054+717 us; fa3c 1554+43 vs fa3 ~1640-1650 |
| ft ctx0 full (w16) | 0.997 | 1.002 | 1.531 | deq 4654+673 vs Marlin 9.3-11.5 ms |
| ft s32k sliding (w138) | 1.015 | 1.002 | 1.543 | deq 4907+828 |
| ft f32k full (w16) | 1.005 | 1.010 | 1.392 | deq 4324+829; fa3c 4276 vs 4529-4531 |
| ft f64k full (w16) | 1.018 | 1.015 | 1.315 | deq 4295+790; fa3c 7606 vs 7748-8132 |
No shape got slower: t1 full 1.015 vs 1.015/1.018 and t1 sliding are the unchanged Marlin path (within the +-1.5% CI).
Prepare 9.3 s on the judge.

## 8. Nearby-shape speed (estimate from the H200 profiles, not measured)
The deq path's fixed cost is the dequant of the touched experts (~39 us per expert, both banks). At the low edge of
the 3012 bucket (T ~1507-2000, ~15 experts touched) deq ~= 0.6 ms dequant + ~0.6 ms GEMMs vs Marlin ~1.3 ms: about
break-even, not drastically slower; worst case (all 32 experts touched at T~1507) ~1.3 ms dequant + GEMMs, i.e. up to
~1.4x slower MoE, which the judge-like skewed router does not produce. fa3c's gather adds <= ~1-2% of attention time.

## 9. Non-issues checked
- `_t_bucket(1506)` ties log-distance and picks 753 (Marlin) deterministically.
- T <= 8 sliced unpooler is not handled, but prefill q_len is 200-16384 per reference.generate_input.
- inv_freq hardcodes theta 500000 (= ROPE_THETA, as baseline.py does); RoPE only when config rope_theta != 0.
- Dead tuning code (timing via CUDA events) remains in the file but is unreachable with TUNE=False.
