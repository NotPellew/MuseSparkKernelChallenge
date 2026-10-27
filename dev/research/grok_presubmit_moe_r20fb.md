CLEAN

No issues. fc (`cand_r20_fc.py`, md5 `06c8d8f01d680730ffd6bbef7a021610`, 5153 lines) is fb plus a Python prepare sweep. The device source is fb's. The two defects from `REVIEW_grok_r20fa.md` (no consumer proxy fence, no T < 91 guard) are fixed in source and in the rebuilt sm_90a SASS. Notes that do not block a submit are at the bottom of each section.

Submit candidate is fc. The H200 exact check below is fb (same kernels, no sweep). This review did not run `okc check` or `okc submit` and did not edit candidate source.

## Issues

None.

## Evidence

### (a) Delta

| file | md5 | lines |
| --- | --- | --- |
| `r20/cand_r20_fa.py` | `82ac212a7957477d25e5d58366277596` | 5089 |
| `r20/cand_r20_fb.py` | `a507374d2a208a8d97dfe4db4ca60d64` | 5128 |
| `r20/cand_r20_fc.py` | `06c8d8f01d680730ffd6bbef7a021610` | 5153 |

fb vs fa is four behavioral edits (`/tmp/fb_fa.diff`):

- `WS_MINBS = {128: 91}`. `_run_chunk` takes wsk only when `WS_MINBS.get(b, 0) <= bs <= ws_mx[b]`. The self-test lower edge uses the same floor.
- `WSK_COOP = 1`. `wsk_fused` passes `cudaLaunchAttributeCooperative`. A non-success return from `cudaLaunchKernelExC` is cleared with `cudaGetLastError` and returned. `_ws_fused1_core` raises `_WskRefused`. `_run_chunk` catches that, logs once (`ws_refused_logged`), and falls through to `_run_chunk_r19`.
- `WSK_PFENCE` defaults to 1. Every consumer lane executes `fence.proxy.async.shared::cta` before `__syncwarp` and before lane 0's empty `mbarrier.arrive`, both in the steady release (`wait<1>`, previous stage `rel`) and in the task-end release (`wait<0>`, stage `prev`).
- The same `fence_proxy_async()` was added on the board PT release and under `if constexpr (BK)` on the BK release. No compiled board variant sets those bits (section e).

`_wsk_source()` of fb and fc are identical (50997 bytes, cache key `f8dbafa35fb5`). fc vs fb is the sweep in section "fc delta" plus `WSK_SWEEP = 1` and the footer comment.

### (b) Guard edges

`BUCKETS` is `(1, 4, 8, 16, 32, 128, 256, 512, 1024)`. `_bucket` is nearest in log space, tie to the smaller key. With `WS_MINBS[128] = 91` and `mx >= 362`:

| bs | bucket | path |
| --- | --- | --- |
| 63, 64 | 32 | board. 64 ties 32 and 128; 32 wins |
| 65, 90 | 128 | below 91, so r19 (board). mkw has no bucket 128 |
| 91–181 | 128 | wsk, 91 sizes |
| 182–362 | 256 | wsk, 181 sizes. 362 is closer to 256 than to 512 (log distance 0.3465 vs 0.3467) |
| 363, 364 | 512 | not wsk. On H200 that bucket is the r19 mkw hybrid |

Local sm_120 twin (`mk_twin.py` into `/tmp`, `WSK_LOCAL_S=3`, `WSK_LOCAL_KPS=1`), `dev/gpurun`, fc twin, `mx` 1024 on both buckets. `kernel_fn` vs the fp32 reference, rdy sum 0:

- Edges 64, 65, 90, 91, 180, 181, 182, 360, 361, 362, 363: wsk was called exactly on 91, 180, 181, 182, 360, 361, 362. All `ok`, rdy 0.
- Author `t_fb.py` T1 on the fb twin: 64, 65, 89, 90, 91, 92, 128, 180, 181, 182, 256, 362. `T_FB ALL OK`.
- Skewed 91, 128, 182 and six fresh replays at 91, 181, 182, 362: all ok, rdy 0.

### (c) Consumer fence, source and sm_90a SASS

Source, both consumer sites, fb and fc: `if (WSK_PFENCE) fence_proxy_async();` then `__syncwarp();` then lane 0 `mbar_arrive(bars + 8*(S+slot))`. The asm is `fence.proxy.async.shared::cta` with a memory clobber. `lds128` / `lds64` are `ld.shared` with a memory clobber. `KS=1`, so the red-barrier arrives are constexpr-dead. `EP=0`, so the epilogue path is dead.

Rebuilt with the local CUDA 13.4 nvcc, `arch=compute_90a,code=sm_90a`, from the emitted fb `_wsk_source()` (`/tmp/r20fb_wsk.cu`). Cubin `/tmp/r20fb_mine.cubin`:

`REG:88 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:656`

Function `wsk::wsk_gemm<4,1,4,4,32,1,0,1,0,2>`. 4976 instructions. 16 `FENCE.VIEW.ASYNC.S`. 12 `SYNCS.ARRIVE` with immediate `0x34020` (empty barrier base; full base is `0x34000`).

Each of those 12 arrives is predicated lane-0 (`@!P0` / `@!P1` / `@!P2` / `@!P3`). Walking back to the basic-block leader: an unpredicated `FENCE.VIEW.ASYNC.S` sits in the same block, no real `LDS` between fence and arrive, and no branch target lands in `(fence, arrive]`. Addresses:

| arrive | fence |
| --- | --- |
| `0x39c0` | `0x3980` |
| `0x4900` | `0x4890` |
| `0x5760` | `0x5720` |
| `0x66a0` | `0x6630` |
| `0x79c0` | `0x7980` |
| `0x8910` | `0x8840` |
| `0xab90` | `0xab50` |
| `0xbab0` | `0xba30` |
| `0xc390` | `0xc350` |
| `0xd2c0` | `0xd230` |
| `0xdd70` | `0xdd30` |
| `0xeca0` | `0xec10` |

Before each of those fences the block has `WARPGROUP.DEPBAR.LE`, four `@!PT LDS RZ, [RZ]` (ptxas scoreboard placeholders), and `MEMBAR.ALL.CTA`. ptxas deleted the `__syncwarp`. The fence is unpredicated, so the whole warp executes it, and the arrive is the only predicated op. The `LDS.128` after the steady arrive is at `+0x900` (2304 bytes, the next k-step of the stage still owned).

The other four fences are the mbarrier-init fence at `0x210` and three producer fences at `0x10370`, `0x10ff0`, `0x11250`. FA's cached cubin (`/tmp/moe_wsk_04d59db9224f`, 4904 ops) has 4 `FENCE.VIEW.ASYNC.S` and the same 12 empty arrives. Each FA empty arrive's nearest earlier fence is the init fence, about `0x3700` bytes earlier. fb adds the 12 consumer fences and keeps the 12 arrives and the 4 pre-existing fences.

The judge image's ptxas reported `66r0L/210KB@32/occ1` for this source (`r20/profiles/cand_r20_fb.c66627ca60e141bb.log`). That is a different register allocation of the same source, still occupancy 1 (below).

Local sm_120 runs do not execute this SASS. `WSK_HOPPER` is off there, and the twin shrinks the ring. The fence claim rests on the cubin above.

### (d) Cooperative launch

`_wsk_grid = num_sms * max(1, ws_occ[vi].get(bs, 1))`. Occupancy comes from `cudaOccupancyMaxActiveBlocksPerMultiprocessor` with that bs's dynamic smem, after `wsk_set_max_smem`. The map is filled contiguously from bs 1 until smem or occupancy fails, so the `.get(..., 1)` default is not used for a size the sweep or the dispatch will launch.

Block is 640 threads. Occupancy 2 needs `2 * regs * 640 <= 65536`, i.e. at most 51 registers. The local cubin has 88. The judge measured 66. Both are occupancy 1 (`2*88*640 = 112640`, `2*66*640 = 84480`). The judge log is `occ1`. A driver that reported occupancy 2 would ask for a grid the hardware cannot co-reside; prepare's self-test or the fc sweep would refuse that bucket and leave it on r19.

`cudaLaunchAttributeCooperative` is the only launch attribute on `wsk_fused` (`a.pdl = 0`). Programmatic stream serialization stays on the dependent combine, as in fa. Judge profiles 4 and 5 have no overlap line: bs128 is wsk 201.2 µs + combine 4.4 µs = 205.5 µs; bs256 is 259.9 + 8.3 = 268.2 µs. Board shapes (bs 1, 8, 16, 32) still print "GPU busy (kernels overlap: PDL or streams)". With occupancy 1 and grid = num_sms, combine cannot overlap wsk. That is the fa relationship plus a cooperative attribute on wsk. Check `c66627ca60e141bb` passed 5/5 on an H200, so the cooperative launch was accepted for the scored shapes.

Eager refusal: `t_fb.py` T3 doubles the grid. Both bs128 and bs256 print `cudaError 720`, fall back to r19, match the reference, leave rdy at 0, and log the refusal once. Restoring the grid, bs128 matches again. T2: `WSK_COOP` 1 and 0 are bitwise equal at 96, 128, 181, 200, 256, and a cooperative CUDA graph replays four fresh inputs correctly with rdy 0.

A refusal inside a capture still invalidates that capture, and the fallback would then launch r19 into it. The sweep exists so a size that refuses eagerly is never published, and the judge's later `kernel_fn` capture does not record it. The center size is launched eagerly before its own self-test capture. See the fc section for the order.

### (e) Dormant PT / BK fences

`r20/rev/board_sass_diff.py`, `OKC_NOLOCK=1`, `MOE_ARCH=9.0`, fa against fb. 27 functions each (`moe_w4a16_d543598aca1c` vs `moe_w4a16_60aa4c918ad9`). identical 27, different 0. `BOARD SASS IDENTICAL`. fc's board CUDA is fb's, so the same result covers fc. The PT and BK fences added in the source are not in any compiled board kernel.

### (f) Local runs

All under `dev/gpurun` on the RTX 5070 Ti, twins in `/tmp` (frozen files untouched).

- `t_fb.py` on the fb twin: `T_FB ALL OK` (T1 edges, T2 coop/graph, T3 refusal).
- `t_fc.py` on the fc twin: `T_FC ALL OK`. P1 enables `[128, 256]` and the sweep logs `91-181 (91 sizes)` and `182-362 (181 sizes)`. P2 injects a cooperative refusal at bs 150: bucket 128 logs `_WskRefused: cudaError 720` and stays off, bucket 256 still sweeps `182-362` and stays on. bs 100, 150, 181, 200, 362 match the reference, rdy 0.
- compute-sanitizer memcheck and synccheck, `--kernel-name regex=wsk`, `SAN_BS=64,65,90,91,181,182,362,363`, `san_fused.py` on the fc twin (direct `_ws_fused`, so the kernel runs even below the guard). Both: `items=8 wrong=0 rdy_nonzero=0`, `ERROR SUMMARY: 0 errors`.
- Worst eager relative error on these shapes is about `2.6e-03` against the fp32 reference. Prepare self-test worst is `5.18e-04`.

These runs execute the shrunk sm_120 ring (`82r / 41KB@32 / occ1` on the twin), not the shipped S=4 KPS=4 wgmma kernel. Sanitizer inputs at these edges are the normal distribution. Skewed coverage is the eager checks in (b).

### H200 check already on file (fb)

`okc status c66627ca60e141bb`: done, H200, passed, 5/5, no flags. speedup `1.977461`, CI `[1.9478, 2.0071]`, score `6800.89` µs, baseline `13448.5` µs. Prepare log: `66r0L/210KB@32/occ1`, buckets `[128, 256]`, worst rel err `4.77e-04`, wsk prepare 44.6 s. No sweep line, so this check is fb. FA's check `e197b550` was 2.0025×. The fb CI contains that point. fc's kernels are fb's, so a later fc score should match this check; the sweep runs in prepare, which is outside the scored region.

Per-shape µs from `r20/profiles/cand_r20_fb.c66627ca60e141bb.txt`: bs1 33.12, bs8 78.48, bs16 109.07, bs32 138.46, bs128 215.16, bs256 266.84.

## fc delta

fc vs fb is Python only. Device source, cubin, and board SASS are fb's.

The sweep is inside `_wsk_prepare`, after the bucket-center graph self-test (`del g` and the rdy check) and before `state["ws_mx"][b] = mx` / `state["ws"][b] = ent`. On any exception the existing handler synchronizes, zeros rdy, logs `bucket B keeps the r19 path`, and does not publish that bucket. Other buckets are independent.

### Does the sweep cover every size dispatch can route to wsk?

Yes. Dispatch uses wsk only when the bucket is in `state["ws"]` and `WS_MINBS.get(b, 0) <= bs <= ws_mx[b]`. The sweep builds

`dsz = [bb for bb in 1..BS_CHUNK if _bucket(bb) == b and WS_MINBS.get(b, 0) <= bb <= mx]`

and publishes `ws_mx[b] = mx` only after that loop. `BS_CHUNK` is 1024, and `kernel_fn` chunks above that, so a single `_run_chunk` never sees a larger bs. With `mx >= 362` the sets are exactly 91–181 and 182–362 (272 sizes, both contiguous). If occupancy dies earlier, dispatch and the sweep stop at the same `mx`.

Each iteration calls `_ws_fused` directly, so `WSK_COOP` and `_wsk_grid(state, vi, bb)` use that size's smem and occupancy. The input is a prefix of one normal synth row at `dsz[-1]` (`hidden_states[:bb]` is contiguous; ids and weights are made contiguous), compared with `_run_chunk_r19` at relative error `1e-2`. `_ws_fused1` and the r19 path each allocate their own output, so the comparison is not a buffer aliased with itself.

Local fc twin, `mx` 1024: `[wsk] bucket 128: sweep bs 91-181 (91 sizes) launched, worst vs r19 4.2e-04` and `bucket 256: sweep bs 182-362 (181 sizes), worst vs r19 3.1e-04`. On H200 the same kernel's dynamic smem at bs 362 is about 225 KB plus 1024 B static, under the 227 KB opt-in, and the fb check already enabled bucket 256, so `mx` reaches 362 there too. fc itself has no H200 check yet.

The lo/mid/hi self-test is still the fp32 check, and it still captures only the bucket center. The sweep is the launch-and-agree-with-r19 pass over the rest.

### Does a refusal or a mismatch disable only that bucket, and before capture?

It disables only that bucket, and it does so before the bucket is published. The judge's later `kernel_fn` capture therefore does not record wsk for it.

- Refusal. `t_fc.py` P2 adds `num_sms` to the grid only at bs 150 (inside bucket 128, not one of 91 / 128 / 180). Log: `bucket 128 keeps the r19 path (_WskRefused: cudaError 720)`, then bucket 256 sweeps 182–362 and is enabled. `ws == [256]`. bs 100, 150, 181, 200, 362 match the reference and rdy is 0. The cleared launch error does not poison the next bucket. `wsk_fused` returns before combine, so a refused launch does not touch rdy; the handler zeros rdy anyway.
- Mismatch. A fresh process returned zeros from `_ws_fused` only at bs 200 (bucket 256, not a self-test size). Log: `bucket 128: sweep bs 91-181` succeeded, then `bucket 256 keeps the r19 path (RuntimeError: sweep bs=200: rel err vs r19 1.000e+00)`. `ws == [128]`, `ws_mx == {128: 1024}`, rdy 0. Afterwards bs 100, 128, 150, 181 still call wsk; bs 200, 256, 362 do not; all seven match the reference.

The comment in fc says this happens before any capture. The center-size self-test capture runs first and is deleted (`del g`) before the sweep. A refusal at a non-center size is an eager launch after that capture has ended. A refusal at the center size happens on the eager `run()` that precedes `torch.cuda.graph`. In both cases the failed bucket is unpublished, so the refused launch is not in a graph the judge will replay. The scored shapes (bs 128 and bs 256) are the center sizes, which prepare already capture-tests.

### Does the sweep leave rdy at 0 and leave no other state behind?

Yes on the runs above.

- Each `_ws_fused1` ends in `combine(..., nrdy=32)`, which zeros rdy. `_rel` calls `.float()`, which synchronizes, so the next iteration starts after that combine. The explicit rdy check after the loop is redundant and passed.
- Clean sweep: rdy sum 0, `ws_refused_logged` stays unset (the sweep does not go through `_run_chunk`). `ws` is `{128, 256}` and nothing else was added.
- Failed bucket: handler zeros rdy, does not set `ws[b]` or `ws_mx[b]`. The other bucket stays as it was. Confirmed for both the bs-150 refusal and the bs-200 mismatch.
- Launch-config errors are cleared inside `wsk_fused` before the exception propagates. The following bucket's sweep then ran.

Tensors allocated by the sweep are locals. The self-test graph is deleted before the sweep starts.

### What does the sweep add to prepare time?

On this machine, about 0.6–0.7 s for all 272 sizes.

Warm fc twin, two fresh processes after the compile was cached:

- `WSK_SWEEP=0`: full `prepare` 4.403 s, wsk timer `prepare 1.0s`, buckets `[128, 256]`.
- `WSK_SWEEP=1`: full `prepare` 4.995 s, wsk timer `prepare 1.7s`, both sweep lines present.

Delta 0.592 s on the whole prepare and 0.7 s inside the wsk timer. That includes 272 wsk launches, 272 r19 launches, and a host sync per size, on the shrunk sm_120 ring. The author's ~0.3 s is the right order for H200 kernel time and was not re-measured here. Either number is inside prepare, not inside the scored `kernel_fn`.

A fourth prepare inside the same process hit a CUDA OOM while retaining earlier weight copies (about 12 GB held by that process). A fresh process prepares fc, including the sweep, without OOM. That was the harness, not the candidate.

## Notes

- fb's geomean is 1.977× against fa's 2.0025×. The CI overlaps. fc does not change the kernels, so it does not change that score. bs128 and bs256 in the fb profile are the wsk shapes; the four smaller shapes stay on the board.
- Local tests do not execute the shipped Hopper ring. The fence and the 27-kernel board identity are the sm_90a evidence. Functional, refusal, sweep, and sanitizer evidence is the sm_120 twin.
- The sweep compares a nested prefix against r19 at `1e-2`. It does not draw an independent input per size and it does not capture a graph per size. The center size is capture-tested against its own eager output at `1e-3`, and lo/mid/hi are tested against fp32 at `1e-2`.
- "Before any capture" in the fc comment describes the judge graph. Prepare's own center capture has already succeeded and been destroyed before the sweep.
