# Decode megakernel desk (Grok), 2026-10-29

Board file `problems/decode_layer/np2rr_v2b/cand_v2bw4.py` (md5 7e60888d). Board score **2.1229×**. Judge: H200 sm_90a, 132 SMs, CUDA 13.0, CUDA-graph replay, cold L2. `idle_budget_sonnet.md` was not in `dev/research/megakernel/` at write time. No other file in that directory was read.

Labels: **MEASURED** file:line, **DERIVED** arithmetic on those numbers, **ESTIMATE** judgement.

## Verdict

Do not build a fused decode layer. The 37 µs "idle" on decode-1 sliding is not time between kernels. Programmatic dependent launch (PDL) already overlaps the launches. What remains is work inside attention, the glue latency chains, and the MoE. Fusing those onto a neighbor was measured slower (F2, np2g, b1px, b2fold, M-CHUNK). A single 132-CTA persistent kernel also cannot host attention: attention's best grid is not 132, and each extra tile per CTA costs about 1 µs.

Among the partitions below, today's chain ranks first. The only residue that is not already a measured loss is a TINY-only (M ≤ 4) same-CTA W2 pipeline inside the existing MoE kernel. Build that only if the falsifier in §6 beats 1.5 µs. It will not close the ~15% gap to the leaders. That gap is the MoE's own lost time (12.9% of score if it vanished) and attention (5.6%).

## 1. The 37 µs is in-kernel

`ROOFLINE_np2b.md:13` defines **incr** as end(kernel) − end(previous). Incrs sum to the span. **dur** is the kernel's own interval. Overlap already off the critical path is **DERIVED** as max(0, dur − incr), assuming the nsys interval is [end − dur, end]. A real hole in front of a kernel is max(0, incr − dur).

Decode-1 sliding, np2b, MEASURED `ROOFLINE_np2b.md:232-241` (span 83.3 µs). v2bw4 later deleted the route row (§3).

| stage | incr µs | dur µs | already overlapped (dur−incr) | hole (incr−dur) | lost vs floor |
|---|---:|---:|---:|---:|---:|
| qkv | 10.05 | 10.05 | 0 | 0 | 3.65 |
| attn | 5.42 | 5.79 | 0.37 | 0 | 4.83 |
| o | 3.82 | 6.00 | 2.18 | 0 | 0.99 |
| bnd1 | 5.20 | 5.44 | 0.24 | 0 | 4.61 |
| pr | 15.92 | 18.53 | 2.61 | 0 | 2.23 |
| route | 3.66 | 6.32 | 2.66 | 0 | 3.07 |
| moe | 31.22 | 31.04 | 0 | 0.18 | 11.58 |
| un | 3.01 | 5.62 | 2.61 | 0 | 1.59 |
| bnd2 | 4.99 | 5.06 | 0.07 | 0 | 4.40 |
| sum | 83.29 | | **10.74** | **0.18** | 37.0 |

**DERIVED:** about 10.7 µs of kernel time is already hidden behind the previous kernel. The only positive hole on this shape is 0.18 µs, in front of the cooperative MoE. The 37.0 µs in `ROOFLINE_np2b.md:229` is incr minus the byte/launch floor, so it sits inside the kernels.

MoE incr − dur on the other shapes in that file (`:253,:267,:281,:325,:339,:353,:367,:381,:395`): holes of 0 to 0.4 µs where incr > dur (d1 full 30.61−30.94 is overlap; verify-16/32 are +0.4 to +0.7 µs). **ESTIMATE:** the cooperative-launch hole is ≤ 0.4 µs on every scored shape. Deleting it everywhere is about **+0.2%** score (§5 method). That is the entire inter-kernel prize in front of the MoE.

PDL is what produces the overlap. `BFP_PDL_N = 2` (`cand_v2bw4.py:12783`): two weight stages issue before `griddepcontrol.wait`. Raising it to 4 or 16, and L2-prefetching the next kernel's weights, both lost (`ROOFLINE_np2b.md:487-514`, jobs 0293, 0284, 0374/0375). K8 already starts 0.9–1.7 µs before K7 ends (KB `decode_layer.md` D-L1-O7SPLITK). There is no idle launch gap left to fuse away.

Per-shape lost µs (the in-kernel upper bound, not a gap) are the §2 table, MEASURED 0235: decode-1 sliding 37.0 of 83.3 (44%), up to verify-32 full 138.8 of 487.1. Ranked score if that lost time vanished: MoE 12.87%, attention 5.59%, bnd1 3.10%, bnd2 3.01%, pr 2.89%, qkv 2.84%, route 2.36%, un 1.81%, o 1.13% (`ROOFLINE_np2b.md:75-85`). Glue removal, which also skips the work, measured +9.42% for all three (`:111`). That number is an upper bound: the norms and the top-k still have to run.

## 2. Facts every design has to survive

**Attention cannot change its grid to share a persistent launch.** Job 0548, KB `attention_decode.md:209`: one tile per CTA is 5.25 µs (decode-1 sliding); 2 tiles 6.43; 4 tiles 7.78. About **1 µs per extra pipelined tile**. The cluster epilogue is **+1.35 µs** versus the global merge at the same tile count. hard3 keeps one tile per CTA on the scored sliding shapes for that reason. Full-layer attention at T=32 is a 252-CTA grid (`ROOFLINE_np2b.md:248`). A 132-CTA megakernel more than doubles tiles per CTA on that shape.

**Attention cannot run during qkv.** Each qkv CTA owns its rows across all of K (`kernel_map_2026-10-29.md:170`). q is not ready until that CTA finishes. The 36 SMs qkv leaves idle (96 of 132, `ROOFLINE_np2b.md:163`) have nothing to attend. Prefetching K/V during qkv was PDLKV, job 0391: **REAL LOSS** 1.0083 and 1.0061 (`ROOFLINE_np2b.md:736-754`). Early trigger hid 0.2–1.2 µs of the sliding prologue and slowed qkv by 0.2–1.3 µs. The prologue itself cost attention 0.7–1.8 µs.

**A grid-wide wait is a ~6 µs floor at T=1.** D-B1PX, single counter, in-graph reset: chain minus removed-ideal was +5.8 / +6.3 µs at T=1 and +47–51 µs at T=32 (KB `decode_layer.md:383`). The poll, not the byte count, is the floor.

**One CTA cannot finish the layer.** D-B2FOLD, job 0615: last-CTA tail 3.68–5.31 µs at T=1 and 8.93–14.46 µs hot at T=8, against a 1.5 µs bar (KB `:395`). M-FZ and M-ZGC are the same serialization on the MoE combine (KB `moe_w4a16.md:111`, `:116`). M-FC-L1B models a pure last-arriver at 19–195 µs.

**Glue is a latency chain, and more CTAs do not shorten it.** Job 0431: 8-CTA clusters and a warp top-8 were slower (`ROOFLINE_np2b.md:849-868`). The chain is PDL wait, one L2 round trip, two reductions, store drain. F2 v2 (job 0335) moved that chain onto the unpooler epilogue plus a grid barrier and lost 2.23% (`:635-651`). np2g moved routing onto the MoE prologue and lost: MoE grew 3.7–6.0 µs where `_route_split` had been 3.7–4.4 µs (`:756-785`).

**MoE A→B "readiness" was built and lost.** Phase A streams at 3.6–3.8 TB/s. The A→B bubble is 2–3 PM samples of idle DRAM, about 3–4.5 µs. Barrier wait is ~1 µs. A-finish spread is 2–7 µs at T ≤ 32 and **11–16 µs at T=128/256** (`ROOFLINE_np2b.md:144-157`). M-CHUNK (per 256-column flags) was a **REAL LOSS** 1.0135: B started up to 2.5 µs earlier at bs8 and finished 1 µs later (KB `moe_w4a16.md:297-305`). Cause, same note: a phase-B unit needs the job's whole K, and each CTA credits doneA only at the end of its whole phase A. WGS is already per-stage ready (`doneAs`, `cand_v2bw4.py:5705`); starting B at a CTA's own A end saves 0.1–1.8% (`moe_w4a16.md:321-324`). A deeper ring (M-RINGNS) made every T ≤ 16 MoE slower. M-FC-EG (weights before the x join) was noise and slowed the first MMA. M-FC-FINSS0 spilled (40 stores) inside the 96-register WGS kernel. M-HOLES-FFPI was noise.

**WGS text and smem are poisonous.** Any edit that grows the WGS kernel or moves `Smem` re-schedules the stage loop. Measured ~0.8% for a table-only change, ~2–3% when the text grew (KB `infra.md` WGS codegen note). preflight does not catch it. Cooperative launch fails if occupancy drops below 1 CTA/SM: 112 registers did that (box 0611, same note). Decode's fused sk2 at T=32 is 12 warps at 124/134 registers; a 13th warp caps the SM sub-partition at 128 registers per thread (D-T32-ROUTE-DESK, `decode_layer.md:394`).

**L2 prefetch of the next weights is the wrong tool.** Three measured negatives: one-CTA side prefetch −12% / −29% (0284, and the cooperative MoE waited for that CTA); sk2 self-prefetch −2.8% / −4.8% (0293); extra attention CTAs prefetching o and the pooler head, REAL LOSS ~0.4% (0375). L2-resident o saved 0.24 µs. L2-resident 16 MB of the pooler saved 0.48 µs. sk2 at these sizes is bound by its ring and its ramp, not by cold DRAM. Background traffic slows the latency-bound kernel it runs under (`ROOFLINE_np2b.md:706-722`).

**Smem does not allow two stages' rings at once.** DERIVED from `launch_sk2` (`cand_v2bw4.py:11046-11057`), TU = 768 when compressed:

| stage | threads / regs (MEASURED) | dynamic smem (DERIVED) | resident |
|---|---|---|---|
| qkv `<1,8,3,1,4,2,6>` | 96 CTAs | SST 26 624 × 6 stages ≈ **167 KB** plus the escape table | 1 CTA/SM |
| fused pooler+router `<1,8,4,1,8,1,6>` | 544 threads, 84/90 regs, 0 spill (np2rr HANDOFF, v2bw4 preflight) | SST 32 768 × 6 ≈ **206 KB** | 1 CTA/SM, 128 CTAs |
| attention | own grid, 32 CTAs at decode-1 sliding, 252 at decode-1 full | 58–94 KB (0374 text); q8 5-stage 115 712 B (KB A-LP-STAGE) | not the MoE grid |
| MoE ring | tiny 145 regs; WGS **96** regs | `UNIT_BYTES` = 36 864 (`:6109`). OKC_NS 3 or 4 → **111–147 KB** of ring before `sizeof(Smem)` (`:8882-8889`) | cooperative 132, must stay ≥ 1/SM |

Hopper opt-in smem is 227 KB. The fused pooler ring plus one 36 KB expert unit is 242 KB. **DERIVED:** the next stage's weights cannot sit in a second smem ring beside the pooler or the MoE. A same-kernel "prefetch" is a phase change that reuses the ring after the producer is done, which is a barrier, not an overlap. That is why this design does not repeat the L2 prefetch: there is no legal smem destination for those bytes while the current stage is still using the ring. PDL already places them in the **next kernel's** ring, and that is the overlap in the table above.

**Epoch flags already exist and are not free.** Router quarter-done is `(old & 3) == 3` after `atom.add.release.gpu` plus `fence.acq_rel.gpu` (`cand_v2bw4.py:10746-10748`). Tile-done is `(old & 31) == 31` on `fused_cnt[32]` (`:10765`). `fused_cnt` is allocated once in prepare and not cleared per replay (`:12380`). Attention's cooperative merge uses two counters: the last arriver resets the idle one and bumps the epoch (`:4104-4105`, `:4266-4267`). Copy that. Do not copy b1px's single counter that is stored to 0 at entry: the reset itself is a grid race under overlap, and the acquire spin measured ~6 µs.

**Graph and judge re-check.** Timed calls are graph replays with a cold L2 and fresh inputs (`TASK.md:90-96`, `:100-104`). The judge re-checks outputs during timing repetitions (KB `infra.md` stack8b lesson): a flag that is wrong on replay 17 fails the submit after the tests passed. No host sync, no alloc, no branch on input values inside the graph. Counters that live in `prepare()` state are legal. Values derived from `data` must not be reused on the next replay.

**setmaxnreg.** ptxas keeps it only with `__launch_bounds__` (KB `infra.md`, `cuda-setmaxnreg` note). A warp-specialized megakernel that forgets the bounds silently runs at the high register count and drops occupancy. Grep SASS for `SETMAXREG`.

## 3. Designs

Score method for every number in §5: six loads, each `46·sliding + 16·full`, score scales by the geomean of (old load / new load), times 2.1229. Shape times are v2bw4 spans where a same-session measurement exists, else the np2b 0235 span as a proxy.

| shape | µs used | source |
|---|---:|---|
| d1 s/f | 79.7 / 85.2 | MEASURED job 0565, v2bw4 (HANDOFF np2rr_v2b) |
| d16 s/f | 136.9 / 225.8 | same |
| v1 s/f | 102.9 / 103.2 | same |
| d32 s/f | 176.9 / 319.8 | PROXY np2b 0235. v2bw4 vs gld_hw2 was noise at T ≥ 32 |
| v16 s/f | 252.1 / 337.6 | PROXY 0235 |
| v32 s/f | 322.6 / 487.1 | PROXY 0235 |

v2bw4's chain, which is the baseline partition: at T ≤ 16 the route kernel is already gone (4 routing warps inside sk2f, `NP_RRW` 4, `:10322`). Eight launches: qkv, attn, o, bnd1, fused pr+route, moe, unpooler, bnd2. T = 32 still has separate pooler, router, and `_route_split` (MT == 2 has no routing warps). T ≥ 128 uses cuBLAS / v18 for the dense GEMMs and keeps bnd1, route, moe, bnd2.

### 3.1 Full megakernel — one cooperative launch, all stages

**Schedule.** Grid is 132 CTAs for the whole call, because the MoE phase is cooperative (`cand_v2bw4.py:8898-8901`) and a kernel cannot become cooperative halfway. Phases reuse one ring. They do not run two rings.

- T = 1..16: all 132 CTAs stream qkv (the 96-CTA config spread over 132 was measured −0.2 to +0.75 µs, job 0414, so this part is free). Attention then runs on as many CTAs as the tile count wants; the extras spin. That is the 0548 constraint: do not give a CTA a second tile. o, bnd1, pooler+router use the same 132. Routing warps are the existing NP_RRW pattern, legal only while the consumer stays at ≤ 12 warps and ≤ 96–128 regs (D-T32). MoE reuses the ring. Unpooler and bnd2 reuse it again.
- T = 32: no 13th warp. Routing stays a separate phase of the same 132, which puts top-8 on the critical path the way np2g did. **ESTIMATE** that phase costs the 4.0 µs `_route_split` (D-T32) rather than hiding it.
- T = 128/256: do not do this. Unpooler and pr already sit at 80–94% of the practical ridge (KB G-1). WGS codegen from a fatter kernel is a measured −0.8% to −3% on these shapes, which are two of the six loads. Attention on 132 CTAs instead of 252–264 adds tiles.

**Registers and smem.** One launch bound for the whole kernel forces one register budget. MoE tiny wants ~145 regs, WGS must stay at 96, sk2 fused wants 84–90 across 544 threads, attention wants its own `setmaxnreg` split (`cand_v2bw4.py:4922-4931`). A single function that contains all of them will not keep those numbers: ptxas schedules the whole function (the WGS lesson). The workable shape is separate `__global__` functions per phase that the persistent kernel **does not** call, i.e. not one kernel. `setmaxnreg` inside one function can split producer and consumer warps, but it cannot turn a 145-reg MoE phase and a 96-reg WGS phase into the same live binary without one of them spilling. Spilling the WGS epilogue was an instant reject (FINSS0, 40 spill stores).

**Prefetch across stages.** Not L2. Not a second ring (does not fit, §2). The only legal prefetch is the one PDL already does: the next phase's TMA into the ring **after** the previous phase's generic loads have retired and `fence.proxy.async.shared::cta` has run (NP_WAR_FENCE, `:5658`). Issuing it earlier is job 0293.

**Sync.** No `cudaGridSync` and no b1px counter.

- Per-token output norms (8192-wide ρ(a), ρ(s1), ρ(f), ρ(s2)) and the top-8 need a global view. Do the reduction the way v2bw4's router already does: each CTA `atom.add.release` of a partial into a prepare-time buffer, completion is `(old & (ncta-1)) == ncta-1` when ncta is a power of two, then `fence.acq_rel.gpu` before the last CTA reads partials. Attention's two-counter epoch (`:4266`) covers a non-power-of-two grid: last arriver resets the **other** counter. Ping-pong survives back-to-back replays with no host store.
- Top-8 only needs the 256 logits of that token. v2bw4 already does it on four warps once the router tile counter hits 32, while pooler consumers keep streaming (`bar.arrive`, `:10774`). Keep that. Do not make 132 CTAs each redo the top-8 (np2g).
- MoE `doneAs` stays the per-stage ready count inside the MoE phase. Do not replace it with a grid barrier.
- Memory model: release store or release-add, then acquire load or acquire-add. TMA that reads a generic global store needs `fence.proxy.async.global` on the writer (NP_GLOBAL_PROXY_FENCE, `:5664`). A generic LDS of a TMA stage needs the shared proxy fence before the empty-arrive. Cross-kernel handoff does not need a reader fence (KB proxy-fence rule); inside one kernel the same-CTA RAW does.
- Cold L2 makes the flag's first acquire a miss. Budget **ESTIMATE** 0.3–0.8 µs for that miss. Budget the ~6 µs D-B1PX floor if every CTA spins until the last CTA arrives.

**Graph.** One cooperative node, grid 132, captured once. Epoch counters are prepare tensors, device-only. No zeroing from the host between replays. The judge's mid-run re-check sees a new `data` and the next epoch; the previous epoch's partials must not be read. Ping-pong buffers, not a single slot. T ≥ 128 stays on today's launches so a bug in the fused path cannot change the cuBLAS shapes. Prepare still does the lossless 12-bit pack and the NVFP4 repack. No FP8 matmul, no sparse attention, no value cached from `data`.

**What it does not buy.** q is late, so attention stays a 5.4 µs incr after qkv (0.37 µs already overlapped). bnd1 and bnd2 stay latency chains unless they overlap a long stream. The only long stream after bnd1 is the pooler, and O1 already tried the linear form of that overlap without a megakernel. After bnd2 there is no next stream.

### 3.2 (a) Attention fused into qkv

**Schedule.** One non-cooperative launch. qkv CTAs keep today's 96-wide sk2. When a CTA finishes its rows it sets a per-row epoch flag. Attention CTAs, same grid or a second region of the same grid, acquire that flag and run today's `attn_kernel` body. T ≤ 32 only. T ≥ 128 stays two kernels: full attention wants 252+ CTAs and is bandwidth-plus-compute (`ROOFLINE_np2b.md:167`).

**Regs / smem.** qkv's ring is ~167 KB. Attention's K/V ring is 58–94 KB. They do not co-reside. The attention ring is allocated in the same smem after qkv drops its ring, which means attention starts only when that CTA is done with qkv. That is the dependency that already exists. `setmaxnreg` can drop the qkv consumer from its high count to attention's count at the phase change, with launch bounds, or the fused function lands at the max of both and occupancy falls. **ESTIMATE** from the QKSW sweep (8 warps already lost): a fatter function costs more than the 0.37 µs of overlap it might add.

**Prefetch.** K/V TMA before q is ready is PDLKV. It does not differ from 0391 in any way that helps: the bytes are the same, the bus is the same bus qkv is using, and 0391 slowed qkv. A prefetch that waits until qkv's TMA queue is idle is the last 0.37 µs, which is already overlapped by PDL.

**Sync.** Per-row epoch flag, ping-pong, acquire before any read of that row of qkv. KV cache writes are a returned output: same `fence.proxy` rules as today, and the flag must not release the cache line early. No grid barrier. Attention's existing split-KV merge (two epoch counters) stays.

**Graph.** Same as today plus one fewer node at T ≤ 32. Re-check is safe if the epoch advances every replay. Illegal if a CTA reuses the previous replay's q because the flag wrapped. Use a 32-bit epoch, not a single bit.

### 3.3 (b) Barrier-free MoE

Two readings. One is already dead. One is a narrow residue.

**Dead reading: cross-CTA K-split of W2 with fp32 accumulate.** W2's K is the 4096-wide SwiGLU output. A CTA that owns a slice of W2's N needs every K slice. The CTA that produced one K slice cannot free the consumer. Publishing per-tile flags is M-CHUNK. Accumulating fp32 partials across CTAs is a grid reduction of 4096 floats per pair (16 KB). That is the M-FZ / F2-atomic class: last arriver serializes, or atomics collide. WGS `doneAs` already releases a stage when its eight warpgroup epilogues finish (`:5705`). The bubble that remains is the whole-K dependence plus the A-finish spread, not a missing flag.

**Residue: same CTA owns the whole job, TINY only (M ≤ 4, decode T = 1).** Pipeline inside the CTA: one 256-wide SwiGLU chunk, then that chunk's K-slice of W2 into an fp32 accumulator of the 4096 outputs, no `doneA` between them. 4096 fp32 / 256 threads = 16 registers of accumulator, which fits a tiny CTA and does not fit WGS (96-reg cap, FINSS0). No second ring: W2's 36 KB unit replaces W13's unit in the same slots after the chunk's generic loads and the proxy fence. The grid barrier in front of the combine stays, or becomes a per-token arrival count of local experts. It does not become a last-CTA combine (L1b, M-FZ).

T = 8 and T = 16 stay on today's two phases. TG (two groups, M ≤ 4) already won standalone bs1 and lost bs8/bs16 (KB M-UNITREADY-TG). This residue is that idea taken one step further, and it is unmeasured in decode. It does not touch the WGS binary, so the codegen tax is avoided only if the TINY function is a separate compilation (it already is).

**Why this is not the L2 prefetch.** The W2 bytes are loaded into the ring the consumer is about to use, after the producer of that chunk is done, on the same CTA. No extra traffic during phase A's saturated 3.6 TB/s stream. M-RINGNS failed because it deepened the ring and lengthened the A tail; this residue does not add in-flight bytes, it changes the order of two consumers of one ring. The risk is the opposite of a prefetch win: phase A at 82–86% of the ceiling may slow down if the W2 issue shares the TMA unit. **That risk is the falsifier.**

**Sync.** Per-job chunk counter in smem (the CTA owns the job, so no global flag between A and B). Global epoch only for the combine: `ss` ping-pong already exists (`ss` / `ss1`, `:5713-5714`). Do not reset `ctr` from the host. The kernel already picks `gen & 1`.

**Graph.** Same one MoE node. No new launch. Re-check stays correct if TINY and the other builds do not share a counter.

### 3.4 Partitions that keep two or three kernels

**(P1) [qkv + attention] | [bnd1 + pooler + route + MoE + unpooler + bnd2].**
First kernel is (a). Second kernel is cooperative for its whole life, so bnd1 and the pooler run on the 132-wide grid and cannot start until attention releases every SM. Today the pooler overlaps bnd1 by 2.61 µs (d1 sliding, DERIVED) because they are different grids and the pooler is not cooperative. Folding them into the MoE's cooperative launch **gives that overlap back**. Smem phases are sequential (§2). Remaining boundary: attention → back-half. Its cost is attention's incr (5.4 µs sliding, 11–39 µs full on np2b), almost all of it real work, plus ≤ 0.4 µs of coop hole.

**(P2) [qkv + attention + o + bnd1] | [MoE] | [unpooler + bnd2].**
Three kernels. The first is (a) plus the F2/b1px glue pattern. The MoE boundary stays, and its hole is ≤ 0.4 µs. The unpooler boundary is the one PDL already overlaps by 2.61 µs (d1) and 0.9–1.7 µs (D-L1). bnd2 on the unpooler tail is F2, measured −2.23%, or D-B2FOLD, measured too slow for one CTA. This partition keeps the expensive edges and fuses the edge 0391 already lost.

**(P3) post-attention chain: qkv | attn | o | [bnd1 + pr + route + MoE + un + bnd2].**
Attention keeps its grid. The back kernel is still one cooperative launch, so the same overlap loss as P1 on the bnd1/pooler side, and the same WGS-text risk if the MoE source grows. T ≥ 128 must stay out: cuBLAS unpooler is the ridge kernel (G-1).

## 4. Scores

Method in §3. Realistic means "what the measured cousins did." Best means "the launch tax disappears and nothing else moves," which F2 and np2g say does not happen. Best is an upper bound, not a plan.

| design | realistic score | best score | biggest risk to the estimate |
|---|---:|---:|---|
| today (v2bw4) | **2.1229** | 2.1229 | span proxy at T ≥ 32 is np2b 0235, not a v2bw4 timeline |
| full megakernel | **2.12 (−0.1%)** | **2.14 (+1.0%)** | best assumes +1.5 µs on every shape from deleting bnd1 and bnd2 launches. 0335 and 0390 put that work back on the critical path and lost. Realistic subtracts ~0.5% WGS/text tax on the two verify-large loads (DERIVED from the 0.8% codegen note, halved because T ≤ 32 might be a separate binary) and adds the 0.3 µs coop hole |
| (a) qkv+attn | **2.10 (−1.0%)** | **2.126 (+0.14%)** | realistic copies 0391's ~1% loss. Best is +0.5 µs on d1s and v1s only (DERIVED +0.14%). Risk: 0548's 1 µs/tile if the fused grid is coarser than attention's |
| (b) barrier-free, all shapes | **2.12 (≈0)** | **2.16 (+1.9%)** | best is −4 µs on the six T ≤ 16 shapes and no WGS damage. M-CHUNK already started B earlier and finished later. Realistic is −1 µs barrier at T ≤ 16 and −0.8% time at T ≥ 32 if the WGS binary is touched: **DERIVED +0.08%**, i.e. noise |
| (b) TINY only, M ≤ 4, separate binary | **2.125 (+0.1%)** | **2.14 (+0.7%)** | realistic −1 µs on d1 only (the barrier, not the bubble). Best −3 µs on d1s and d1f, nothing elsewhere (DERIVED). Risk: TMA-unit sharing slows phase A, which is 15 of the 30 µs |

Worked best-case for the full kernel, DERIVED. +1.5 µs on every shape:

| load | base µs·weight | new | ratio |
|---|---:|---:|---:|
| d1 | 5029.4 | 4936.4 | 1.0188 |
| d16 | 9910.2 | 9817.2 | 1.0095 |
| d32 | 13254.2 | 13161.2 | 1.0071 |
| v1 | 6384.6 | 6291.6 | 1.0148 |
| v16 | 16998.2 | 16905.2 | 1.0055 |
| v32 | 22633.2 | 22540.2 | 1.0041 |

Geomean of ratios 1.00995 → **2.144**. A 1.5 µs win restricted to T ≤ 32 (the fusion must not touch cuBLAS) is geomean 1.0083 → **2.141**. Neither is a 15% move. Recovering the MoE's lost column (`ROOFLINE_np2b.md:75`, 12.87% of score) would be. This desk does not know how to do that; the readiness attempts say the lost column is not a missing barrier.

## 5. Partition ranking

Boundary cost is the critical-path hole max(0, incr − dur) where §9 has both numbers, else the PDL launch floor 0.55–0.66 µs (MEASURED k-graphfloor, `ROOFLINE_np2b.md:27`) when the successor is not cooperative. Glue incr of ~5 µs is **not** a boundary cost: job 0431 and the work-skip ablation put ~2–3.5 µs of it in the chain itself (`:104-110`). "PDL hides it" means the successor's weight TMA into **its own** smem is already in flight before `griddepcontrol.wait`. It does not mean the successor's math starts early.

| partition | boundaries that remain | cost of each remaining boundary | realistic / best score | build risk | falsifier |
|---|---|---|---|---|---|
| **today, 8–10 kernels** | every edge in §1 | holes ≤ 0.4 µs; PDL already hides 0.2–2.7 µs of the next ring (d1 table) | **2.1229 / 2.1229** | none | none. This is the winner |
| (b) TINY pipeline inside today's MoE, no new kernel boundary | unchanged | unchanged. The A→B edge is in-kernel | **2.125 / 2.14** | medium. TINY binary only. One TMA-unit regression wipes the 1 µs | §6. Do this only after §6 passes |
| (b) all-shape K-split + fp32 partials | unchanged | unchanged | **2.12 / 2.16** | high. WGS text, 96-reg spill, occupancy. M-CHUNK is the prior | already failed (M-CHUNK, M-RINGNS). Do not rebuild |
| P3 back-half one kernel, front stays qkv \| attn \| o | o → back; and inside the back kernel the phases are sequential | o → coop back: **ESTIMATE** loses today's 2.6 µs pr-during-bnd1 overlap, and adds ≤ 0.4 µs only if the back kernel is not coop. Net **ESTIMATE −1 to −3 µs** at T ≤ 32 | **2.11 / 2.13** | high. One function, four rings time-sliced, WGS codegen if MoE is in the same TU | a spans compare of "bnd1 and pooler forced onto a 132-coop launch" against today's incr. No-go if pr incr grows ≥ 1 µs |
| P1 [qkv+attn] \| [everything else] | one, attn → coop back-half | attn incr stays ~5–39 µs (the chain). Coop hole ≤ 0.4 µs. Loses pr-during-bnd1 overlap | **2.10 / 2.13** | very high. (a) plus P3 | 0391 already no-go for the front edge |
| (a) alone, rest unchanged | attn fused away; all later edges stay | later edges unchanged and already hidden by PDL | **2.10 / 2.126** | high, and the measured cousin lost | 0391 is the falsifier. It fired |
| P2 three kernels [qkv+attn+glue] \| MoE \| [un+bnd2] | two: glue→MoE, MoE→un | glue→MoE ≤ 0.4 µs hole but the glue chain is now on the front kernel's tail (F2 class). MoE→un already overlapped 2.6 µs; fusing bnd2 onto un is F2 | **2.09 / 2.12** | high | 0335 and 0391. Both fired |
| full megakernel | none | pays 132-wide attention (≈ 1 µs per extra tile, 0548) and sequential rings | **2.12 / 2.14** | extreme. Occupancy, WGS schedule, graph epoch, one binary for 145-reg and 96-reg phases | §6. A toy that cannot beat PDL by 1.5 µs kills this too |

Where a boundary stays, PDL weight pre-stage **does** hide the successor's ramp when the successor is a non-cooperative sk2 (o during attn, pr during bnd1, un during MoE). It **does not** hide a cooperative MoE behind the pooler: MoE cannot be resident until the pooler grid exits, and the stamp after entry shows the wait is 0.1–0.2 µs (`ROOFLINE_np2b.md:129-140`). The scheduling hole is the ≤ 0.4 µs incr−dur, not a missing prefetch.

## 6. Falsifier (top option)

Top option is "(b) TINY, and the full megakernel only if handoff itself is expensive." Both die if a flag handoff is not cheaper than a kernel edge plus PDL. The probe is a toy, not a port of vjeux.

**What to measure,** on H200 later, not in this desk. Two graph-captured arms, cold L2, median of ≥ 50 replays:

1. **PDL pair.** Kernel A: 128 CTAs, each TMA-streams 256 KB through a 2-slot ring (a stand-in for a short tail), then `griddepcontrol.launch_dependents`. Kernel B: 132 CTAs, cooperative, `griddepcontrol.wait`, then TMA-streams 36 KB (one MoE unit). No flag.
2. **Fused.** One cooperative 132-CTA kernel. 128 workers do A's stream, then `atom.add.release` into an epoch counter (attention's ping-pong, not a store of zero). Phase B's 36 KB TMA starts when `(old & 127) == 127`. The other 4 CTAs wait on that epoch. Same bytes, same order.

Report three times: A-only duration, B-only duration, and the pair's critical path (end of B − start of A).

**Go:** fused critical path beats the PDL pair by **≥ 1.5 µs**, and A's duration grows by **< 0.4 µs** when B's TMA is allowed to issue from workers that have finished. 1.5 µs on every shape is DERIVED **+1.0%** score (§4). That is the smallest move that is worth a rewrite of a kernel this size. Under 1.5 µs the engineering cannot pay for itself even if the rest of the fusion is free.

**No-go:** delta **< 0.8 µs**, or A grows by **≥ 0.4 µs**. 0.8 µs everywhere is DERIVED about **+0.5%**, the size of the wins already banked by local edits, and 0375 showed a second stream costs more than that. Also no-go if the fused kernel needs a grid barrier to see A's stores: that reintroduces D-B1PX.

**Local compile gate, before any GPU** (this is the only step that is allowed on this machine). One compilation, through `dev/tools/nvcc13`, sm_90a, `-Xptxas -v`. Pass the gate only if: no spill stores, dynamic smem of the toy ≤ 96 KB, `__launch_bounds__` present, and SASS shows the epoch acquire is not above the first TMA of A (ptxas hoists loads above waits; KB M-K3BUG). Fail that gate and do not book a box. This desk did not compile it: the verdict does not depend on the toy's register count, and a second agent's nvcc may be holding the compile slots.

## 7. Order

1. **Keep today's 8–10 kernel chain.** It is the best score at the lowest risk. PDL has already collected the inter-kernel overlap. Further 0.5% wins, if any, are inside MoE and attention, which are other lanes.
2. **Optional, only after §6 says go:** (b) TINY same-CTA pipeline, separate binary, M ≤ 4, no WGS edit, no new launch. Realistic +0.1%, best +0.7%, and only on the decode-1 load.
3. **Do not build** (a), P1, P2, P3, or the full megakernel. The cousins (0391, 0335, 0390, 0508, 0615, M-CHUNK, 0284, 0293, 0375, 0548) are the no-go.

## 8. Prior art, and why it does not transfer

Hazy Research, "Look Ma, No Bubbles!" (27 May 2025, https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles): one persistent kernel for Llama-1B, batch 1, H100, interpreter per SM, next instruction's weight load overlaps the current instruction. That win is real when the alternative is dozens of short launches with **no** PDL and the model fits in a few milliseconds of bandwidth. Our layer already runs PDL, the successor's ring is already in flight, and the measured overlap is the §1 table. Their chunked down-projection (start W2 on a ready chunk of the hidden state) is design (b). It works there because one SM owns the whole token and the accumulator stays on that SM. Our WGS splits K across 132 SMs to hit 3.6 TB/s. The chunk's consumer is then a different SM, and the fp32 reduce is the reduction that M-FZ lost.

Mirage Persistent Kernel (https://github.com/mirage-project/mirage, OSDI 2026 paper arXiv:2512.22219): an SM-level task graph inside one launch, so an idle SM can start the next operator. The 36 SMs qkv does not use look like that opportunity. They cannot start attention, because q is not produced until K is consumed, and issuing K/V from them is the 0391 loss.

MonoMoE (arXiv:2609.04244, FlashInfer): one persistent kernel for a quantized MoE decode, warp specialization, readiness flags, routing and both projections overlapped with the weight stream. Reported gains are against vLLM Triton grouped GEMM and a FlashMoE FP8 port, up to 1.54× on the MoE operator. Our MoE is already a persistent kernel at 82–86% of the DRAM ceiling inside the phases. The readiness flag they add is M-CHUNK / `doneAs`, which we have, and the routing-in-prologue is np2g, which lost.

TensorRT-LLM fused MoE keeps the two grouped GEMMs (up and down) with the activation between them. That is our phase A and phase B. Collapsing the barrier helps when the barrier is the long pole. Ours is ~1 µs (`ROOFLINE_np2b.md:151`). The long pole is the A-finish spread and the whole-K dependence.

## 9. Source index

- Spans, floors, ablations, MoE stamps, prefetch: `problems/decode_layer/rebase/ROOFLINE_np2b.md` §2, §3, §4, §5, §9, §12–§16, §18.
- Math, launch order, bytes: `dev/research/kernel_map_2026-10-29.md` §0–§5.
- Do-not-retry: `dev/kb/decode_layer.md` D-B1PX, D-B2FOLD, D-L1-O7SPLITK, D-T32-ROUTE-DESK, D-RF-NP2RR2B; `dev/kb/attention_decode.md` A-SP-B1; `dev/kb/moe_w4a16.md` M-FZ, M-ZGC, M-CHUNK, M-RINGNS, M-UNITREADY-TG, M-FC-L1B, M-FC-EG, M-FC-FINSS0, M-HOLES-FFPI.
- Codegen and occupancy: `dev/kb/infra.md` WGS note, cooperative-launch note, judge re-check note.
- Board kernel: `cand_v2bw4.py` lines cited inline. v2bw4 spans: `problems/decode_layer/np2rr_v2b/HANDOFF.md` job 0565.
- Rules: `problems/decode_layer/TASK.md` §Rules, §How a run is timed.
