# DESIGN r20: warp-specialized NVFP4 wgmma engine ("wsk") for buckets 8-128

Status 2026-10-27 13:20 UTC. Base: cand_r19_fc.py (checked 5b993804, 1.928x), unmodified. All work lives in r20/.

## 0. Why, in numbers (what the engine must achieve)

- The judge floor counts only 0.75 of the touched experts (reference.speed_of_light_ns, ROUTING_SHARE). True bytes
  per expert = 28.3 MB (W13 18.87 + W2 9.44). Touched experts (floor / 0.75): bs1 2.6, bs8 8.4, bs16 11.9, bs32 16.0,
  bs128 22.9, bs256 24.6.
- The H200 sustains **4.40-4.45 TB/s** on plain reads with at least 64 KB in flight per SM (rental lab.dram_cuda,
  2026-10-27). Our weight stream alone reaches 3.5-3.75 TB/s (r15 probes). The full board K1 reaches 3.15-3.42 TB/s
  (ncu at bs16/32), with "wait" and "selected" stalls, i.e. issue/latency on the same warps that load.
- Every shape at 4.0 TB/s on the true bytes, plus 5 us, gives a geomean of about 2.59x. The leader sits at 2.62x.
  So the gap to the top is a weight stream near the roofline with the decode hidden under it, not a new algorithm.
- Consumer budget: at 4.2 TB/s, each SM receives 3.9 code words (8 weights each) per cycle. At ~16.5 instructions
  per word (section 2) that is IPC 0.5 per SMSP. The board issues 21.6 per word at IPC 0.55-0.6, which is why it is
  co-bound.

## 1. What is different from the refuted TMA rings (r14 BK, r15 PT) and from mkw

- PT (producer-warp TMA ring) lost because:
  - consumers were the board's mma.sync loop, which still loads x fragments per k32 and runs a named barrier per
    super-step;
  - its CTAs had 8 consumer warps per SM against the board's 16;
  - its empty barrier took 256 per-thread arrivals.
  Its "weights-only" probe still included the consumer loop and its barriers.
- mkw lost at bs <= 512 because each k64 step is a serial chain (cp.async wait, fence, __syncthreads, LDS, decode,
  wgmma) at 8 warps/SM, and its ring restarts per task.
- wsk changes all of the following at once:
  - one producer warp issues every global->smem copy (TMA only: 1D bulk for weights, 2D tensor-map rows for x);
  - consumers never issue a load or run a CTA barrier; they wait on a per-stage mbarrier (one try_wait per stage);
  - x comes from smem via the wgmma descriptor, so there are no x-fragment instructions;
  - the empty barrier takes one arrival per consumer warp;
  - the ring runs across task boundaries (the producer fills task t+1 while consumers finish task t);
  - there are 16 consumer warps per SM (4 consumer warpgroups), the board's latency-hiding level.

## 2. Instruction budget per code word (8 weights, one thread)

| item | board (bs32) | wsk |
|---|---|---|
| dequant13 (L13) | 9 | 9 |
| scale HMUL2 | 4 | 4 |
| scale prep (PRMT + IMAD) | 1 (k-permuted x) | 2 (x natural-k from smem) |
| MMA | 1 HMMA per n8 | 1 wgmma (any N) |
| x B fragments | ~0.3-0.5 | 0 |
| weight loads | LDG 0.25 + ring | LDS 0.25 + 0.125 |
| loop / ring / address / barrier | ~5-6 | ~1 (mbarrier wait per stage, fence/commit/wait per k64) |
| total | ~21.6 (measured SASS) | ~16.5 (target, to be confirmed from SASS) |

- The scale costs one more instruction in wsk. The board's trick needs x permuted in registers, which a natural-k
  smem B operand cannot reproduce at 16-B granularity. This was checked: no 16-B chunk permutation lets two k16
  slices of a thread share a 16-group.

## 3. Warp roles and register budget

- CTA = 1 + NC warpgroups, 1 CTA/SM (2 CTAs/SM as a variant). NC is in {2, 4}.
- WG0 is the producer warpgroup:
  - warp 0 is the producer (lane 0 does the barrier bookkeeping; all 32 lanes issue copies);
  - warps 1-3 exit after the role split. In stage 2, warp 1 becomes the DFL release warp.
- WG1..WGNC are consumers. Consumer c = (rgi, ksi): rgi in [0, RG) picks the 64-row tile inside the task's row group,
  ksi in [0, KS) picks the k-slice. RG = NC / KS.
- Registers:
  - Hopper: setmaxnreg.dec 40 in WG0, setmaxnreg.inc in the consumers. NC 4 gives (65536 - 128*40)/512 = 118, so 112.
    NC 2 gives 168 (launch cap).
  - Consumer need per thread at RW = 1: acc N/2 (N=16: 8), two A buffers of 16 regs (wgmma reads A asynchronously,
    one commit group per k64, wait<1>), decode temps ~16, addresses / loop ~20. That is 80-100 for N <= 32.
  - N = 64 (bs128 hot chunks) needs ~130, so it uses NC 2 or the 2-CTA layout.
- Local sm_120 has no setmaxnreg and no wgmma (compiled out). Each wgmma is emulated as mma.sync over the same
  swizzled smem tile, as in mkw.

## 4. Task scheduling

- Routing: mkw's build_routing in every CTA, before the role split. Pairs, order and the first-slot rule are the
  board's. NT8 = NTMAX/8 gives chunks of <= NTMAX pairs per expert. NRBG = 128 / RG row groups of RG x 64 rows.
- Task t = (active expert, row group, chunk), chunk fastest, experts in id order. Per-expert pair counts come from
  routing (SI_CNT) and set the chunk count ceil(c / NTMAX).
- Static round robin: CTA b runs t = b, b+G, ... (G = grid = #SMs x CTAs/SM). Producer and consumers decode the same
  sequence independently, so no task ids pass through smem.
- Quantization: a task is 64 x RG rows x full K = RG x 144 KB, taking about RG x 4.4 us at the per-SM rate. Tasks per
  CTA (avg):

  | config | bs8 | bs16 | bs32 | bs128 |
  |---|---|---|---|---|
  | KS4 / RG1 (NC4) | 8.2 | 11.5 | 15.5 | ~23 (NTMAX 32) |
  | KS2 / RG2 (NC4) | 4.1 | 5.8 | 7.8 | ~11 |
  | KS2 / RG1 (NC2, 2 CTA/SM) | 4.1 | 5.8 | 7.8 | ~11 |

  Expected tail loss is about 0.5 / tasks-per-CTA. So KS4 is the default at bs8-32 and KS2 at bs128.
- Later stages: a dynamic queue (atomic counter, reset by the last CTA) and finer last tasks.

## 5. Shared memory ring (per CTA, Hopper 227 KB)

- Stage u covers KPS k64 steps of the current task for every consumer WG:
  - `[codes: NC x KPS x 2048 B][scales: NC x KPS x 256 B][pad to 1024][x: KS x KPS x NTMAX x 128 B]`, rounded to 1 KB;
  - codes / scales: consumer c's 64-row tile, its k64 steps ksi*(64/KS) + j*KPS .. +KPS;
  - x: for each k-slice, KPS sub-tiles of NTMAX rows x 128 B, 128B-swizzled K-major and 1024-aligned. This is the
    wgmma B operand, read by the RG consumers of that k-slice.
- Example NC4 / KS4 / KPS2 / NTMAX16: 18 KB weights + 16 KB x = 34 KB per stage, S = 6 (204 KB).
- Weights use a third lossless copy: a pure permutation of mkw's repack (same bytes, same L13 code placement):
  - codes `[e][tile 128][k64 64][4 rb][512 B]`, scales `[e][tile][k64][4 rb x 64 B]`;
  - a consumer's stage slice is then 1 contiguous bulk copy of KPS x 2 KB plus 1 of KPS x 256 B;
  - cost ~0.9 GB of GPU memory and ~0.1 s in prepare (torch permute of the mkw copy).
- x uses a 2D tensor map over x [bs, 4096] bf16 with box {64, 1}, SWIZZLE_128B and L2 promotion 256B.
  - It takes one TMA per (token, k64), cn x KPS x KS per stage, spread over the 32 producer lanes.
  - TMA applies the swizzle from smem address bits [7:9]: row n at tile + 128 n gets chunk i at i ^ (n & 7), as wgmma
    expects. The local emulation reads the same pattern, so the local test checks this.
  - Encoding runs once per call on the host (cudaGetDriverEntryPoint, no -lcuda) and is captured with the graph like
    every other pointer argument.
- Padded token rows (cn < N) hold stale smem. They only feed output columns that are never stored (D[:, n] depends
  only on B row n).
- Also in smem: mbarriers full[S] and empty[S]; the reduction buffers (KS > 1), `NBUF x (KS-1) x RG x 128 x NTMAX/2`
  fp32 with NBUF = ceil(S / SPT) + 1; the routing area.

## 6. mbarrier protocol

- full[s]: count 1 plus tx bytes.
  - The producer (lane 0) waits empty[s] (parity ((u/S)-1)&1, skipped for u < S).
  - Lane 0 then does arrive.expect_tx(full[s], bytes(task)) before any copy of the stage is issued (__syncwarp after).
  - Then all lanes issue: lane c < NC issues 2 bulk copies for consumer c; lanes 0..31 issue the x rows.
  - Every copy completes on full[s].
- Consumers: every thread runs try_wait.parity(full[s], (u/S)&1) at the stage's first k64 step. TMA writes are
  async-proxy writes made visible by the mbarrier completion, and wgmma reads through the async proxy, so no proxy
  fence is needed. LDS of the weights is ordinary acquire through the same wait.
- empty[s]: count NC x 4 (one arrival per consumer warp).
  - A warp arrives for stage u after its wgmma.wait<1> that follows the first wgmma group of stage u+1, or after
    wait<0> at a task end.
  - At that point every wgmma reading stage u's x is complete, and its LDS results were consumed by the decode.
  - The producer's TMA into the slot happens after its wait on empty, so there is no WAR hazard. This is CUTLASS's
    consumer_release pattern.
- Reduction (KS > 1): mbarriers red_full[b] (count (KS-1) x 4 x RG warps) and red_empty[b] (count RG x 4).
  - Writers (ksi > 0) wait red_empty for the buffer's previous use, store partial acc, then arrive red_full.
  - The reader (ksi = 0) waits red_full, sums, runs the epilogue, then arrives red_empty.
  - Named barriers are not used here: a writer can run a whole task ahead (bounded by the ring), which would
    double-count bar.arrive generations.
- Phase safety: the per-stage empty/full handshake bounds any WG's lead to S stages. NBUF x SPT >= S + 1 keeps
  reduction buffers from aliasing (argument in r20/wsk_post.py).

## 7. Decode / wgmma overlap

- Decoded A fragments stay in registers (RS-wgmma, mkw's validated layout and dequant13). No bf16 A tile goes to
  smem: at N <= 32 the A side is the whole cost, and an smem round trip would add 4 STS + 4 LDS per word.
- Per k64 step per consumer thread:
  - LDS.128 codes + LDS.64 scales;
  - 4 x (scale2x, dequant13, 4 HMUL2) into A[buf];
  - wgmma.fence, 4 x wgmma m64nNk16 (k16 slices; descriptors at x sub-tile + 32 s), commit, wait<1>.
- So the decode of step k overlaps the tensor-core execution of step k-1. Across WGs, 4 WGs per SM give the warp
  scheduler 16 independent decode streams.
- The N per task is chosen from the chunk's count: 8 / 16 / 32 / 64, one instantiation each.
- Ping-pong between WGs (one decodes while the other runs MMA) is unnecessary here. At N <= 32 the tensor core is
  idle more than 90% of the time, and the latency to hide is the ALU chain, which more warps hide.

## 8. How it plugs in (K1 / K2 / DFL)

- Stage 1 (today): wsk K1 (plain launch, griddepcontrol.launch_dependents at start), then the bucket's board K2
  (PDL, DF off: griddepcontrol.wait before inter loads), then the board's combine (PDL, nrdy 0).
  - inter layout, pair order and K3 are unchanged. No DF counter is touched.
  - The loss vs the board's DFL is its overlap (B0 - B = 3-6 us).
- Stage 2 (DFL): wsk K1 releases rdy[e] once per task, so K2 needs k1_need(e) = ceil(c/NTMAX) x NRBG releases.
  - K2 is the board's DFL K2 with (nt8 = NTMAX/8, adapt 0, nrbg = NRBG) passed explicitly.
  - Releases come from WG0 warp 1:
    - consumers (ksi = 0) arrive on a done[t % D] mbarrier after their inter stores;
    - warp 1 waits, then fence.acq_rel.gpu, then red.relaxed.gpu.add;
    - a back-pressure barrier rfree[] keeps consumers from lapping it.
  - This is the board's "CTA barrier, then warp-0 fence + relaxed red" pattern, with an mbarrier as the CTA-scope
    sync. It keeps the fence off the consumer path.
  - Combine resets the counters (nrdy 32). Gate: the poison test with slow K1 CTAs, plus NOPOLL / NOREL controls.
- Stage 3: wsk K2, the same engine with GATED = false, fp32 y epilogue, and inter as the B operand via a tensor map
  over inter [bs*8, 4096]. Under DFL, the producer issues the first stages' weights before the acquire poll and x
  after it (mkw's wfirst ordering, with an mbarrier instead of commit groups).
- Stage 4: bs1 (2.6 experts, 3.1x floor today, the worst ratio) and bs256 cold side on the engine. Plus a dynamic task
  queue, x-resident tiles (N <= 8: x loaded once per expert run) and finer last tasks if the H200 profile shows a
  tail.

## 9. Predicted per-bucket times (FULL, judge us; assumes wsk K1 at 4.0-4.2 TB/s + 4.5 us ramp/tail)

| bs | now (r19_fc) | K1 now (est) | wsk K1 | stage 1 FULL | stage 2 (DFL) | stage 3 (+K2) | judge floor | stage 3 / floor |
|---|---|---|---|---|---|---|---|---|
| 8 | 79.3 | ~52 | ~43 | ~73 | ~70 | ~63 | 37.3 | 1.7 |
| 16 | 109.7 | ~71 | ~59 | ~101 | ~97 | ~85 | 52.5 | 1.6 |
| 32 | 136.6 | ~94 | ~78 | ~124 | ~120 | ~105 | 70.8 | 1.5 |
| 128 | 221.4 | ~150 | ~110 | ~186 | ~181 | ~165 | 101.3 | 1.6 |

- Stage 3 at these numbers gives geomean ~2.29x (bs1 and bs256 unchanged). 2.5 needs bs1 and bs256 on the engine too
  (stage 4).
- Kill criterion for stage 1: if wsk K1-alone is not at least 8% faster than the board K1-alone at bs16 or bs32 on the
  H200, the decoupling hypothesis is wrong. In that case read the ncu stall mix before building stages 2-3.

## 10. Staged plan (each stage: in-prepare paired A/B vs r19_fc's kernels; r19_fc = fallback)

1. **Stage 1, K1 at buckets 8 / 16 / 32 / 128** (r20/wsk_post.py on cand_r19_fc.py).
   - Lab entries:
     - B (board DFL path);
     - B0 (board kernels, DF off);
     - S1 variants: wsk K1 + board K2 (DF off) for NC4 / KS4 / KPS2, NC4 / KS2, KPS1 / KPS4, S;
     - K-alone K1 for B0's K1 vs each wsk variant.
   - Adopt per bucket only if FULL beats B by >= 1% in mean and median. Then freeze cand_r20_*.py with a per-bucket
     table, prepare self-tests and the board fallback per bucket.
2. **Stage 2, DFL release warp.** A/B: S1 vs S2 vs B. Poison gate.
3. **Stage 3, wsk K2.** A/B: S2 vs S3 vs B, plus K-alone K2.
4. **Stage 4, bs1 / bs256 / tail work**, driven by the H200 profiles.

- Every stage builds as a separate load_inline module. On any build or self-test failure the bucket keeps r19_fc's
  path.
- Rules respected: lossless permutation only (no wider storage), graph-capturable, no host sync, shapes-only
  branching.

## 11. Revisions after checks r20a / r20b (2026-10-27 13:00-13:45 UTC): wsk v3 + stages 2-4 built

- **r20a (v1 on the judge)** lost everywhere. The streaming-only probes reached only 1.3-2.8 TB/s, so the producer was
  the limit.
- **r20b (streaming microbenchmarks, 512 MB)** gave the cost model:
  - TMA itself is not capped: ops >= 8 KB, or 8 lanes issuing in one instruction, reach the 4.4 TB/s DRAM roof
    with 64 KB in flight at 1 CTA/SM;
  - each TMA warp-instruction costs the issuing warp ~110-130 ns;
  - tensor-map row copies cost ~30 ns each in the SM's TMA unit;
  - v1 issued ~4 TMA instructions per 18 KB stage (codes, scales, x-row loops), which bounds it at ~0.7-0.9 us
    per stage.
- **v3 changes** (section 5 / 6 superseded where they differ):
  - weights: one 2304-B block per (64-row tile, k64), codes then scales. A consumer's stage slice is one contiguous
    bulk copy, and the NC lanes issue in ONE TMA instruction per stage;
  - x: WG0 warps 1-2 copy the stage's rows with cp.async (16 B, swizzled destination). For stage v, each thread runs
    wait_group<XP>, then fence.proxy.async, then __syncwarp, then lane 0 arrives on full[v]. full = 1 (expect_tx)
    + 2 arrivals + tx bytes;
  - **XP <= S - 2**: consumers release stage v only after stage v+1's first wgmma wait. So release(v) needs
    full(v+1), and an x warp waiting on empty(v + S) must already have signalled v+1. The first build with
    XP = S - 1 deadlocked locally; the bounded-spin trap caught it;
  - before a DFL poll that may block, the x warps flush every pending arrival, so the consumers never wait on stages
    whose copies already landed;
  - consumers: role dispatch on a __shfl_sync'd warp index. That puts the stage descriptor in uniform registers
    (4 HGMMA back to back on gdesc[UR]), at ~81 instructions per k64 step (~20 per code word; v1 29, board 21.6).
- **Stage 2 (DFL)**: WG0 warp 3 releases rdy[e] once per task. Consumers arrive per thread on a done ring after
  their inter stores (with dfree back-pressure). The release is fence.acq_rel.gpu + red.relaxed.gpu.
  - The board's DFL K2 polls with k1_need = ceil(cnt / ntmax) x NRBG (nt8 = ntmax / 8, adapt 0).
  - Poison gate (local): 0/52 poisoned; control (understated k1_need) 52/52.
- **Stage 3 (wsk K2, GT = 0)**: W2 via the same engine, y fp32 epilogue, PDL launch.
  - The x warps alone run griddepcontrol.wait (df 0) or poll rdy[e] (acquire, df 1) before their first inter load.
  - The weight producer streams W2 from the kernel start.
- **Stage 4 (fused, GT = 2)**: one persistent launch.
  - Each CTA runs its K1 tasks (releasing), then its K2 tasks (x warps poll, flushing first), all through one ring,
    so W2 streams while K1 drains and there is no K2 launch / ramp.
  - Deadlock-free with every CTA resident (grid = SMs x occupancy, plain launch): phase A depends on nothing of
    phase B, and the flush before a poll makes a CTA's own phase-A stages complete.
- All variants build for sm_90a with 66-92 regs, 0 spill, STACK 0. Judge checks of v3 and stages 2-4 start
  10-28 (r20c / r20d labs) and in the H200 session.

## 12. Later additions (13:45-15:00 UTC), all locally green, first H200 timing pending

- **Fused balance:** phase B's round robin continues phase A's: CTA b's first K2 task is (b - T1 mod G) mod G. Each
  CTA's total is then ceil or floor of (T1 + T2) / G; without it, bs1 gave the busiest CTA 5 tasks against an average
  of 3.8.
- **x-warp mapping:** no divisions. Thread = 16-B chunk cc of rows n0, n0 + 8, ...; the swizzle term is a per-thread
  constant and the row pointers are cached per task.
- **RW 2:** two adjacent 64-row tiles per consumer warpgroup. They share the stage cursor, the B descriptor and the
  wgmma fence / commit / wait; the producer issues NC x RW bulk copies in ONE TMA instruction per stage.
- **EP 1, epilogue warp:**
  - Consumers write their accumulators to smem (red_full, per-thread arrivals) and go straight on.
  - WG0 warp 3 sums the k-slices and stores (SwiGLU -> inter, or y), frees the buffer (red_empty), and with dflow
    releases rdy[e] after __syncwarp with lane-0 fence.acq_rel.gpu + red.relaxed.
  - Motivation: at KS 4 the ksi = 0 consumer ran ~300-500 extra instructions per task (~25-35% of its mainloop),
    and the shared ring paces every consumer to the slowest one.
  - It also drops 10 registers (fused KS4 / NT16 90 -> 80).
- **HW entry at bucket 256:** r19's hot / cold split, with the cold experts (<= thr tokens) on the fused kernel and the
  hot ones on mkw W128.
  - Chain: mkw_split, then fused wsk (plain launch), then mkw K1 / K2 hot (PDL with exit waits), then the combine
    (resets the counters).
  - Every wsk CTA is resident before any mkw CTA can start, so no cross-kernel spin can block it.
- **Consumer budget (sm_90a SASS):** ~20-21 instructions per code word (decode core 15).
  - The scale prep cannot drop to the board's 1 per word: with a natural-k B operand each thread touches exactly one
    word per 16-element scale group.
  - At IPC 0.6 per SMSP the consumers sustain ~4.0 TB/s, which is the realistic roof on this weight data
    (4.02-4.10 best measured).
  - So the H200 IPC decides it. RW 2 (~19 / word) and EP are the margins.
- **Gates (local):**
  - correctness of every path at bs 1-361;
  - DFL poison with controls on every edge (board K2, wsk K2, fused, EP, RW 2, HW);
  - functional positive controls;
  - memcheck / synccheck 0;
  - frozen-file gate (r20/rev/gate_frozen.sh) on two trial tables;
  - SASS ordering audit (r20/rev/sass_wsk.py: A / B / C with 15 / 15 mutation controls; the EP update is in progress).
