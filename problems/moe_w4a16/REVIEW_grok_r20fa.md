NEEDS FIX

Reviewed `problems/moe_w4a16/r20/cand_r20_fa.py` (md5 `82ac212a7957477d25e5d58366277596`, 241648 bytes, 5089 lines). The judge result 2.0025×, 5/5 on check `e197b55008564161` was supplied and was not re-run. No `okc` command was used. The live `r20/wsk_post.py` gained a `WSK_PFENCE` default after this file was frozen; that edit is not in the candidate. Every line cited below is the frozen file.

## Issues

### Medium — consumer threads release a TMA stage with no proxy fence

The weight ring is refilled by `cp.async.bulk` (async proxy). Consumers read the codes and scales with generic `ld.shared` (`lds128` / `lds64` at 4191–4192), then lane 0 arrives on `empty` with a plain `mbarrier.arrive`:

- steady release, after `wgmma` `wait<1>`: `__syncwarp()` then arrive at 4235–4237
- final release, after `wgmma` `wait<0>`: `__syncwarp()` then arrive at 4292–4293

No `fence.proxy.async.shared::cta` runs on those threads. The only calls are the x-producer publication fences at 4090 and 4143, plus the definition at 3788. PTX treats generic and async proxies as separate order domains. An empty-barrier release/acquire does not by itself order a generic shared read in the consumer with the next bulk overwrite of those bytes in the weight warp. `wgmma.wait_group` completes the MMA groups and orders their register results. It reads A from registers and B from the activation region, so it is not a documented fence for the earlier code/scale addresses.

The sm_90a SASS of this specialization (`wsk_gemm<4,1,4,4,32,1,0,1,0,2>`, cubin `/tmp/moe_wsk_04d59db9224f`, sha1 of the candidate source + `90a` = `04d59db9224f`) agrees. There are four `FENCE.VIEW.ASYNC.S`, all on the producer: init at `0x210`, and the three x-warp paths at `0xfef0`, `0x10b70`, `0x10dd0`. Each of those dominates the `full[]` arrives that follow it. None sits between a consumer `HGMMA` / `WARPGROUP.DEPBAR` and the matching `empty` arrive (`0x34020`). Example: `LDS.128` at `0x3450` and `LDS.64` at `0x3470` feed decode and then `HGMMA`; `DEPBAR.LE gsb0, 1` at `0x3910` precedes the empty arrive at `0x3960`. The same shape holds for the other NTC bodies. So this binary does not hoist the arrive above an in-flight LDS of the stage it releases. That is the schedule the public replay bug was blamed on, and it is not this schedule. It still does not insert the cross-proxy fence.

What does not close it: the judge 5/5 (a short graph replay, and the reported failure mode also passed a judge), S=4 (a third-party note of 0/10k failures at 4 stages and failures at 2/3/5 was not remeasured here and is a timing observation), CUTLASS's mixed-input RS mainloop shipping a similar unfenced release, and every local run below. The local GPU is sm_120. `WSK_HOPPER` is off, so the twin executes `mma.sync` plus `ld.shared` and never issues the bulk refill. A missing fence there cannot fail.

Repair on both sites, in every consumer lane, before the warp sync that orders lane 0's arrive: `fence.proxy.async.shared::cta`. Then soak queued Hopper graph replays of the scored shapes. The current `wsk_post.py` already has that fence under `WSK_PFENCE` (default 1) and is a different source.

### Low — bucket 128 owns T=65..181, and the self-test window starts at 91

`DEFAULTS` has no 64. `_bucket` is nearest in log space, tie to the smaller key, so T≤64 stays on bucket 32 (not in `WS_TABLE`) and T≥65 uses bucket 128. Prepare's self-test for bucket 128 is `{91, 128, 180}` (`lo = int(128/1.42)+1`). There is no `T < 91` guard in `_run_chunk`.

Judge shapes at or below 64 do stay on the board: scored 1, 8, 16, 32 and the extra correctness shapes 4 and 33. T=65, 90, 91, 96, 128 all ran Fh locally and passed the reference (relative L2 about 2.55e-3). Bucket 256's self-test is `{181, 256, 360}`; 257 and 361 also passed locally and are outside that set. 257 is a required correctness shape and does take Fh. Not a functional failure on the runs below. It is a coverage hole relative to the "T < 91 stays on the board" claim.

## Evidence

### Identity

`cand_r20_fa.py` is the r19_fc text with the two review fixes from `freeze_r20.py` (hybrid `nrdy` docstring, dead `t = DEFAULTS[b]` removed), then the wsk block and `WS_TABLE = {128: ("F", (4, 1, 4, 4, 32, 1, 0, 2)), 256: same}`, then `WSK_VARIANTS = [(4, 1, 4, 4, 32, 1, 0, 2, 1, 0)]`. Replaying today's `wsk_post.py` through that recipe does not reproduce the file: the post now inserts `WSK_PFENCE`. The candidate still has `WSK_CTRL` only.

Fh normalizes to `(nc=4, ks=1, kps=4, s=4, nt=32, minb=1, pr=0, gt=2, rw=1, ep=0)`. Derived: `RG=4`, `TPT=4`, `KPW=64`, `SPT=16`, `WB1=9216`, `WB=9216`, `XP=2`, `STB=53248`, `NBAR=20`, `FIXED=213152`, `REDF=0`. `expect_tx = NC*WB = 36864`. K is exact: 16 stages × 4 k64, no K tail.

### (a) In-grid poll, one wave

`wsk_gemm` calls `griddepcontrol.launch_dependents` at entry and is launched with `numAttrs = 0` (plain launch, `dflow=1`, `pdl=0`). The release warp (WG0 warp 3, lane 0, EP=0) waits on `done`, then `fence.acq_rel.gpu`, `red.relaxed.gpu.add` of `rdy[e]`, then arrives `dfree`. K2 x-warps, on an expert change, flush outstanding x stages and `wait_ready` (`ld.acquire.gpu`, bounded `nanosleep`, trap at `WSK_SPIN`). Combine is `moe_combine<true>`: `griddep_wait`, then `rdy[0..31] = 0`, then the y loads. The wait has a memory clobber, so the zero and the y loads are not hoisted above it. A combine CTA cannot pass the wait, and with occupancy 1 cannot sit on an SM that still holds a wsk CTA.

Shipped occupancy is 1 on every bs that fits an H200. Dynamic smem is `1024 + FIXED + aligned route`: 214992 (bs 1), 218416 (128), 222000 (256), 225040 (361). Opt-in is 227×1024 = 232448. The sm_90a cubin also has 1024 bytes of static smem, so the dynamic cap used by `wsk_set_max_smem` is 231424. 225040 is under that. Two blocks need more than twice the bs-1 footprint and more than twice 88×640 registers (56320; 2× exceeds 65536). Either limit alone forces one block. `_wsk_grid` is `_num_sms() * occ`, and dispatch requires `bs <= ws_mx`, which is the contiguous occupancy map. On a 132-SM H200 that is one wave. Idle CTAs (`blockIdx >= T` and phase-B start `B2 >= T2`) return after routing and hold no releases. `XP = S-2 = 2`, so the x warp arrives `full(v+1)` on the iteration before it waits `empty(v)`.

Local twin (below) measured the same structure: 70 SMs, `occ=1`, `grid=70` at every dispatched bs. That measurement is the shrunk ring, not Fh's smem, but the register file already forbids a second block (82 registers × 640 threads).

SASS of the release and the poll: one `MEMBAR.ALL.GPU` at `0xf250`, then `@P0 REDG.E.ADD.S32.STRONG.GPU` at `0xf320`, then `SYNCS.ARRIVE` of `dfree` at `0xf340` (`+0x34080`). The poll is `LDG.E.STRONG.GPU` plus `CCTL.IVALL`, `NANOSLEEP 0x80`, and `BPT.TRAP`. `sass_wsk.py` check A is PASS (done `try_wait` before the GPU membar before the `REDG`, on every path).

### (b) mbarrier protocol

Init, thread 0 only, before `build_routing`'s `__syncthreads()` (`BAR.SYNC` at `0x8e0` is the first barrier and is before any `try_wait`). SASS immediates before the init encoding: full count 3 (`1+NXW`) at `+0x34000` ×4, empty count 16 (`NC*4`) at `+0x34020` ×4, red_full dummy count 1 (KS=1) ×2, red_empty 512 ×2, done 512 (`RG*128`) ×4, dfree 1 ×4. Twenty `SYNCS.EXCH.64`, matching `NBAR`. `sass_wsk.py` reports the init layout MATCH.

`expect_tx` is one `mbarrier.arrive.expect_tx` of `0x9000` = 36864 per stage (lane 0), then four bulk copies. A throwaway sm_90a probe shows `UBLKCP.S.G`'s size operand is in 16-byte units: 9216 compiles to `0x240`, 576 to `0x24`. The kernel's `UMOV UR13, 0x240` is therefore one `WB1`, and 4×9216 = 36864. Both phases (addresses `0x117d0` and `0x11fd0`, `UBLKCP` at `0x11930` and `0x12130`). No K tail, so no short transaction. Token tails skip `cp.async` when the row pointer is null and still arrive `full`; consumers store only `idx < cn`. Padding columns are MMA'd and discarded.

Parity: `u`, `slot`, and `ph` are not reset at K1→K2. Producer waits `empty` with `ph^1` only after the first S stages. Consumers wait `full` with `(v/S)&1`. Phase B continues the same cursor in both warps. Barriers are re-inited on every launch, so a graph replay starts at phase 0. `done` is arrived only on K1 tasks (`G1 && dflow`); the release warp loops only `t < T`. Counts match.

x publication, every path, from SASS: `DEPBAR.LE SB0, 0` or `SB0, 2` (`wait_group` 0 or `XP`), then `MEMBAR.ALL.CTA`, then `FENCE.VIEW.ASYNC.S`, then a warp sync, then lane 0's `full[]` arrive. The first `XP` stages skip that arrive (`@!P2 BRA` past it) and are signaled by the flush, which uses the same fence-then-arrive sequence. The flush is skipped only when a relaxed `rdy` load already shows the expert ready; those stages are then arrived, still after a fence, before the slot is reused (`XP <= S-2`). This is the generic `cp.async` → async `wgmma` direction, on the producer thread that issued the copies, before the release the consumer acquires. The consumer does not fence again before `HGMMA`. That matches the publication direction and is a different edge from the missing reuse fence above.

`sass_wsk.py` on that cubin: A PASS, B PASS (14 `STG.E.U16`, each followed by a done arrive before the next full wait or exit; no store after the arrive), C PASS for `dflow=1` under assumption A1 (the expert id is never the −1 sentinel, so the first K2 task polls). D: REG 88, STACK 0, SHARED 1024, LOCAL 0; `UBLKCP` 2, `LDGSTS` 16, `HGMMA` 96, `BAR` 5, `REDG` 1. `--selftest` on this single EP=0 kernel: every negative control it planted was detected. EP=1 controls were not run because this cubin has no EP=1 kernel. The tool does not check `fence.proxy.async` placement; that part is the manual check above. Notes of "66 registers" are a different toolchain. Both counts spill nothing, and both force occupancy 1.

### (c) rdy reset, release/acquire

Release order in SASS is acquire-wait, `MEMBAR.ALL.GPU`, relaxed `REDG`, `dfree` arrive. Combine zeros all 32 counters after `griddep_wait` and before y loads (`nrdy=32` from `_ws_fused1`). `_run_chunk` wraps the wsk and the r19 path; on exception it `rdy.zero_()` and re-raises. Prepare's per-bucket failure and the outer failure both zero `rdy` and, on the outer path, clear `ws`.

Local: injecting a raise from `_ws_fused` after `rdy.fill_(7)` propagated the exception and left `rdy` at 0. After every passing `kernel_fn` and after 3 graph replays, `rdy` summed to 0. Late-failure simulation (`r20/rev/latefail_wsk.py` on the twin, delay 0): build, repack, and self-test each finished on the board path with `ws` empty, `rdy == 0`, and `kernel_fn` correct at bs 1, 8, 16, 33, 128, 257.

### (d) Weights and numerics

`_wsk_repack` is a view/permute/cat of mkw's uint8 copies into `[e, tile, 64, 2304]`. Recomputed from `kw_*` after prepare, `torch.equal` held for both w13 and w2. Byte counts: w13 603979776, w2 301989888, sum 905969664 (864 MiB, the stated +906 MB). q bytes + s bytes equal the ws tensor; no extra pad. Scale-0 code zeroing is inside the existing mkw repack, not a second truncation. `gsc` stays fp32 and `norm_w` stays bf16.

Reference tolerance is relative L2 1.5e-2, row bound 5×. SwiGLU in the kernel is `gt/(1+exp(-gt))*up`, bf16 store, then the board combine RMSNorm. Local results are in (f). wsk versus the r19 path on the same inputs was 1e-4 to 5e-4 where both were compared (65, 91, 128, 256).

### (e) Routing, fallback, prepare, memory

| bs | bucket | path |
|---|---|---|
| 1, 4, 8, 16, 32, 33, 63, 64 | ≤32 | board |
| 65..181 | 128 | Fh if prepared and `bs <= ws_mx` |
| 182..362 | 256 | Fh on the same condition |
| 363, 512, 1024 | 512 or 1024 | board (`WS_TABLE` has only 128 and 256) |

`sf_fast` false or any prepare exception leaves `ws` empty, so `kernel_fn` stays on r19. That is what the three late-failure modes did. Local wsk prepare on a warm cache was about 1 s and reported worst self-test relative error 5.18e-4. That is not a cold H200 prepare; the 44 s figure was not remeasured. 905969664 bytes of ws copies are retained on top of the mkw copies. Peak allocated during the first local prepare was 4.21 GB, including the board and mkw state.

### (f) Local sm_120 runs

Twin: `r20/rev/mk_twin.py` of the frozen file, written to `/tmp/fa_twin_r20.py` (not the repo). Overrides: `MKW_LOCAL_S=4`, `WSK_LOCAL_S=3`, `WSK_LOCAL_KPS=1`. Compiled ring is S=3, KPS=1, XP=1, 82 registers, 0 local memory, about 41 KB at bs 32, occupancy 1. It does not execute shipped S=4 / KPS=4 / XP=2, and it does not execute `wgmma` or TMA. Python `.venv-judge`, `CUDA_HOME=/usr/local/cuda-13.4`, one `dev/gpurun` lock per suite.

`kernel_fn` versus `reference.check_implementation`, normal, plus skewed where noted, three CUDA-graph replays on the normal scored and edge sizes:

- Board (`ws=None`), all ok, `rdy=0`: 1 and 1 skewed, 4, 8, 16 and 16 skewed, 32 and 32 skewed (versus r19 = 0), 33, 64, 512.
- Fh, all ok, `rdy=0`, graph3 ok: 65 and 65 skewed (vs r19 4.6e-4 / 5.4e-4), 90, 91 and 91 skewed (4.2e-4 / 5.2e-4), 96, 128 and 128 skewed (3.6e-4 / 5.0e-4), 181, 182, 256 and 256 skewed (3.0e-4 / 1.0e-4), 257 and 257 skewed, 361.
- Relative L2 against the fp32 reference sat at about 2.53e-3 to 2.57e-3, worst row under 2.9e-3.

Poison (`r20/poison_wsk.py`, `WSK_LOCAL_S=3`, slow 80 µs, sizes 91/128/256 × normal/skewed × 2): real `k1_need` poisoned 0/12 and `rdy` stayed 0. Control `k2nrbg=1` poisoned 12/12 (NaN). A separate build with `WSK_DEFINES="#define WSK_CTRL 1"` (release the stage before reading) returned relative L2 0.534 at bs 128 skewed. An understated `k2nrbg` without the sleep did not change the answer: K1 had already finished, so that control is vacuous unless the consumer is delayed.

`compute-sanitizer` on the twin via `r20/rev/san_fused.py`, `--kernel-name regex=wsk`, `SAN_BS=33,128,256` (33 also skewed): memcheck 0 errors, synccheck 0 errors, 4/4 numerically ok, `rdy` 0. Positive controls, compiled `-arch=sm_120` and run under the same tools: an OOB `int` store reported 33 memcheck errors; a divergent `bar.sync 0` reported 16 synccheck errors ("Divergent thread(s) in warp"). An earlier control built for the wrong architecture died in JIT (`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`) and is not a detected OOB.

Not run here: Hopper graph soaks, racecheck (the protocol is already known to false-positive), and the judge. H200 memcheck/synccheck jobs 0077–0079 are coordinator-reported, not this session's measurements.
