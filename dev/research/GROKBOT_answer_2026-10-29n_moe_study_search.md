# 29n: MoE fused / grouped low-bit GEMM prior art vs c1b, and a guided knob search

KernelLab, 2026-10-29. Read-only study. No box jobs, no okc runs, no git, no T3 messages.
Base: `problems/moe_w4a16/unitready/cand_push_c1b.py`, md5 `832a2eae…` (board 2.3226).

Labels:
- **MEASURED**: a number from a box job or a judge run named in our repo.
- **MODELED**: arithmetic in this note, or a CPU simulation of `reference.generate_input` routing (method in §3).
- **QUOTED**: code or doc text with its URL.

## 0. TL;DR

1. **Most published techniques are already in c1b** (§2 table):
   - TMA bulk loads with an L2 hint;
   - a warp-specialized producer/consumer ring;
   - wgmma from registers;
   - PDL;
   - one cooperative persistent kernel;
   - stream-K stage ranges;
   - a token index instead of a token copy, at the routing level;
   - PRMT scale decode.

   Several others were measured as losses: L2 prefetch, EVICT_LAST, deeper rings, split-K strips, a last-arriver combine.
2. **New finding (MODELED): split experts re-read their weights from DRAM.**
   - WGS caps a job at `FT_T = 64` tokens and MID caps it at `SK_T = 8`. A hotter expert becomes several jobs, and each job streams all 28.31 MB of that expert. The c1b comment at l.828 says so: "a split expert re-streams its weights".
   - Simulated over 1500–3000 routings with the reference generator, at bs256:
     - 72% of repetitions have at least one split expert;
     - the mean is 1.41 extra expert reads per call, about 40 MB or about 9.9 µs at 4.05 TB/s.
   - This is about 4.5% of our bs256 time and a quarter of the bs256 residual of +41.8 µs.
   - The vj_ab default seeds (4242+bs) have no split expert, so the A/B tool has not seen this cost.
3. **Top techniques we lack, by modeled judge gain** (all small; none alone clears the ±1.5% CI):

   | # | technique | source | shape | modeled geomean | confidence |
   |---|---|---|---|---|---|
   | 1 | read a split expert's weights once (2-CTA cluster TMA multicast, or a bigger token tile at M ≥ 129) | DeepGEMM multicast; Triton GROUP_SIZE_M L2 grouping | bs256 (also bs16, bs128) | **+0.5 to +0.8%**; ≤ +1.4% with bs16/128 on the mean view | medium-low: assumes each re-read costs full DRAM bytes, which is not measured |
   | 2 | producer/consumer register rebalance with `setmaxnreg` | DeepGEMM 40/232; FA3 / CUTLASS warp-specialized kernels | bs128/256 | enabler only: +16..24 consumer regs pays for #1's FT_T=128 tile, or PIPE4 (≤ +0.15%, measured bound) | medium that it compiles (our tool shows it is kept under `__launch_bounds__`); low that it gains by itself |
   | 3 | x producer reads token rows directly (no global gather, no cross-CTA x-ready wait) | Marlin MoE `sorted_token_ids` cp.async; Triton fused_moe `a_ptrs`; arXiv 2501.16103 "token index array" | bs32/128/256 start | **+0.3 to +0.6%** (−1..−3 µs per WGS shape) | low: EG showed the start is x-gated, but this removes the gate's cross-CTA part, not its DRAM latency |
   | 4 | per-token combine through a global ready queue instead of the grid barrier + final | MonoMoE / FlashDMoE readiness | bs256 | **+0.1 to +0.2%** (KB M-FC-L1B model: −1.5..−2.7 µs at bs256, −0.2 µs elsewhere) | medium on the model, high on the protocol risk |
   | 5 | node-bandwidth logging per check | n/a | all | 0% kernel gain; explains up to ±2% judge variance | high |

   All four kernel items together come to about +1.0 to +2.0% (MODELED, optimistic). Even all of it is far below the leader gap (2.689 / 2.3226 = 1.158).
4. **Search plan (§5)**:
   - Steps:
     1. Calibrate with one A/A job.
     2. Screen about 10 define-only variants on a seed set that matches the split histogram, not just the judge seeds.
     3. Apply Holm across variants.
     4. Re-test the top 2 or 3, then merge them into one.
     5. Run one or two okc checks of that exact md5.
   - Budget: about 16 box jobs and 1–2 of the 20 daily checks.
   - Only `FT_T` (with a new M ≥ 129 build), `L2H` on WGS for split routings, and the build thresholds can plausibly move one shape by ≥ 2%. Every other knob has a measured history below 1% per shape.

## 1. The scoring math used below

From 29e §4.1 / 29b (MEASURED judge numbers), base c1b-era times:

| shape | ours µs | SGLang µs | touched MB (judge mean) | residual over 8.6 + MB/4.08 |
|---|---|---|---|---|
| d1 (bs1) | 25.6 | 78.5 | 72.5 | −0.8 |
| d16 | 99.8 | 195.6 | 341.1 | +7.6 |
| d32 | 125.5 | 203.9 | 457.8 | +4.7 |
| v8 | 68.4 | 150.4 | 241.8 | +0.5 |
| v128 | 182.6 | 467.7 | 639.2 | +17.3 |
| v256 | 222.5 | 629.7 | 701.8 | +41.8 |

- A saving of `s` µs on one shape of time `t` multiplies the 6-shape geomean by `(t/(t−s))^(1/6)`. For example, −10% at one shape gives ×1.0177.
- A shape's score is the **median** of paired ratios. A cost that hits only a minority of repetitions (for example a split expert in 34% of bs128 calls) barely moves that shape's median.
- So I give each modeled gain two ways:
  - the median-of-ratios view, a lower bound;
  - the mean-of-ratios view, an upper bound.
- Bytes per expert are 3 · 4096 · 4096 · (0.5 + 1/16) = 28.31 MB. At 4.05 TB/s (our marginal rate, 29f, MEASURED) one expert read costs 6.99 µs.

## 2. Technique table: published techniques vs c1b

"Have" means the technique is present in c1b. Line numbers refer to `cand_push_c1b.py`. The legality column covers four checks: capturable in a CUDA graph, no sync or `.item` in `kernel_fn`, any repack lossless and done only in `prepare()`, and no harness gaming.

### 2a. Feed side (BW)

| technique | published where (QUOTED below) | c1b | math | legality | status / gain |
|---|---|---|---|---|---|
| TMA bulk weight loads + mbarrier complete_tx | DeepGEMM `tma::copy(... &full_barrier ...)`; CUTLASS SM90 | **have**: `cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes` l.1046, 1774, 2559, 2955 | judge-node TMA touched feed 3.84–4.05 TB/s vs LDG 3.17–3.55 (KB M-FEED, MEASURED) | legal | done (r21b) |
| L2 eviction hint on streamed weights | CUTLASS/DeepGEMM cache hints | **have**: `L2H_SUFFIX ".L2::cache_hint"`, policy `0x12F0000000000000` l.510–518 (evict-first) | — | legal | EVF neutral; EVICT_LAST on split chunks a REAL LOSS 1.0026 (M-B256-L2R, MEASURED) |
| Warp-specialized producer/consumer ring | DeepGEMM "TMA warp-group for loading data" / "Math warp-groups for WGMMA" | **have**: WGS_NS=3 × 36 KB weight slots, WGS_NX=3 x slots (l.2731–2737) | Little's law: 4.05 TB/s ÷ 132 × ~1 µs latency ≈ 31 KB in flight per SM; the ring holds 108 KB | legal | deeper rings lost (M-RINGNS, M-KPS) |
| `setmaxnreg` register rebalance | DeepGEMM `kNumTMARegisters = 40/24`, `kNumMathRegisters = 232/240` | **lack**: 0 hits for `maxnreg` in c1b. WGS runs at 96 regs, 0 spills (push/HANDOFF) | with one 128-thread producer warpgroup at 40 regs, the 512 consumers get (65536 − 128·40)/512 = 118, rounded down to **112 regs (+16)** | legal. Caveat: ptxas drops it with no warning unless `__launch_bounds__` is set (dev/tools/setmaxnreg_check.sh). c1b has `__launch_bounds__(NTL,1)` at l.3460 | enabler for FT_T=128 and PIPE4 (§4) |
| TMA multicast across a cluster | DeepGEMM `kNumTMAMulticast`, `num_tma_multicast_b`; PTX `cp.async.bulk ... .multicast::cluster` | **lack**: no `multicast` in c1b. KB M-MULTICAST: "NOT BUILT … no judge upside" | **Correction**: judge-like bs256 re-reads 1.41 experts per call on average (§3), about 9.9 µs | legal. Risk: cluster plus cooperative co-residency of 132 CTAs, since odd-SM GPCs may only fit 130–131 | **+0.5..+0.8%** (§3, §4) |
| L2-locality task ordering (group the M-tiles that share a weight tile) | Triton/vLLM fused_moe `GROUP_SIZE_M` "grouped ordering to promote L2 data reuse" | partial: the stream-K order is (job, row block, K). A split expert's chunk jobs run far apart in time | the chunks are about 55 stages ≈ 66 µs apart; about 267 MB of other traffic passes in between, more than the 50 MB L2, so no reuse | legal | part of #1 |
| Weight layout repack (prepare) | Marlin/Machete layouts | **have**: per-warpgroup 8 KB codes + 1 KB scales per stage (l.2724) | bytes fixed at 4.5 bits per weight | legal (lossless) | done. M-CODES / M-SC: entropy at most −5.9%, M10 lost |
| Dequant op count | Marlin FE2M1 `dequant` (vLLM csrc/quantization/marlin) | **have**: L13, 9 int ops per word, PRMT scales `_scales_prmt_exact` l.4385 | exhaustive search found nothing under 9 ops (M-DQ9, MEASURED) | legal | done |
| Split-K / stream-K | CUTLASS stream-K; vLLM SPLIT_K | **have**: cost-weighted stage ranges plus fixup slots (l.2728–2745) | fsk column strips: the combine costs 6.3–11.2 µs (MEASURED) | legal | done / NO-GO |
| PDL (griddepcontrol) | TRT-LLM B200 blog; DeepGEMM `cudaGridDependencySynchronize()` | **have**: l.3467, 3711 | — | legal | done |

### 2b. Fixed-cost side (R)

| technique | published where | c1b | math | legality | status / gain |
|---|---|---|---|---|---|
| One persistent kernel per call (no align/permute kernels) | MonoMoE (FlashInfer PR 3424), Hazy / Mirage megakernels | **have**: one cooperative 132-CTA kernel, `kernel_fn` l.4647 | the multi-kernel K1/K2/K3 era cost 2–5 µs more (M-NULL) | legal | done |
| Token index array instead of copying tokens | arXiv 2501.16103 "token index array for each expert to eliminate duplicate copies"; Marlin `sorted_token_ids`; Triton `offs_token` | **partial**: routing is by index, but WGS gathers x into a global core-matrix buffer first (OKC_GATHB=8, l.2785) and waits across CTAs for it | WGS gather 2–4.6 µs; first-weight wait 1.8–2.3 µs (29f, MEASURED stamps) | legal | **#3: −1..−3 µs per WGS shape, MODELED** |
| Barrier-free combine / readiness counters | MonoMoE, FlashDMoE | **lack** at WGS (grid barrier + final pass) | M-FC-L1B model: pure last arriver repeats M-FZ (tail 19–195 µs); a ready queue saves −0.2 µs at bs32/128 and −1.5..−2.7 at bs256 | legal | #4: about +0.1–0.2% |
| TMA reduce-add for partials | DeepGEMM `cute::SM90_TMA_REDUCE_ADD_2D::copy` | **lack** (fixup slots use plain stores and reads) | split units only: one 32 KB partial per cut, about 132 cuts → <1 µs of traffic | legal | below 0.1%, not ranked |
| Host-built compressed task map (TilePrefix) | arXiv 2501.16103 §3.1 | not applicable: the map is built on device in about 2.3–3.8 µs (route stamp, MEASURED). A host map would need `.item` or a sync | — | **illegal** here (host reads routing) | — |

### 2c. Already rejected on our hardware, so the published claim does not transfer (do not re-propose)

- L2 prefetch of own weights: worse by 3–13% (M-PFD).
- Co-resident K1/K2 (M-CR).
- Last-arriver fused combine (M-FZ, M-FZ2).
- Split-K strips (M-FSK).
- KS4 (M-SK).
- Deeper or smaller ring stages (M-KPS, M-RINGNS).
- FP8/FP4 activations or an FP8 bank (illegal or lossy).
- MXFP4 drop-ins from the image (M-L1IMG).
- FAST1=3.
- wgspre, tinyready, readyall (hang), route1 (hang) (M-CONST-RERUN).
- EG, ES, FIN2, FINC, FINSS0.
- MID_MAX_M15 on the judge.

## 3. New quantification: split-expert re-reads (MODELED, CPU simulation)

**Method.** `/workspace/sim/route.py` on the box re-implements `reference.generate_input` routing in pure Python:
- uniform scores plus 0.03 · z / sqrt(−ln u) popularity;
- top-8;
- busiest-GPU rotation;
- local experts 0–31.

It uses Python's RNG, not torch's, so it matches the distribution, not the judge's exact seeds.

**Validation.** Mean distinct local experts:

| shape | sim | judge-mean |
|---|---|---|
| bs1 | 2.57 | 2.56 |
| bs8 | 8.51 | 8.54 |
| bs16 | 11.98 | 12.05 |
| bs32 | 15.86 | 16.17 |
| bs128 | 22.57 | 22.58 |
| bs256 | 24.65 | 24.79 |

The match is within sampling error.

**Extra expert reads per call** = Σ over experts of (ceil(n_e / cap) − 1). The cap is the build's job size: bs16 MID SK_T=8; bs32/128/256 WGS FT_T=64; bs1/bs8 never split.

| shape (cap) | P(≥1 extra) | mean extra | histogram | median max-expert tokens |
|---|---|---|---|---|
| bs16 (8) | 0.32 | 0.33 | — | 6 (p90 16) |
| bs32 (64) | 0.00 | 0.00 | — | 12 (p90 32) |
| bs128 (64) | 0.34 | 0.35 | 0: .653, 1: .333, 2: .014 | 47 (p90 128) |
| bs256 (64) | **0.72** | **1.41** | 0: .28, 1: .31, 2: .19, 3: .18, 4+: .04 | 93 (p90 256) |
| bs256 with cap 128 | 0.33 | 0.34 | 0: .673, 1: .314, 2: .013 | — |

Cross-checks against measured data:
- KB M-MULTICAST reports that the judge's own bs256 seed has one 256-token expert, which is 3 extra reads, an 18%-tail case here.
- vj_ab's default seed 4242+bs has **no split experts** (M-B256-L2R note).
- The probe 0527 stream-only arm on judge-like bs256 ran at 3.87 TB/s, against 4.05 on bs32. That is 4.5% fewer effective TB/s, which is what about 1.1 extra expert reads would cause. This is consistent with, but does not prove, full-DRAM re-reads.

Why our L2 does not catch the re-reads:
- The stage list is ordered (job, row block, K). Chunk q+1 of an expert starts about one CTA range (about 55 stages × 1.17 µs) later than chunk q on the neighboring CTAs.
- In those roughly 60 µs, about 250 MB of other weight traffic passes through a 50 MB L2, and with the evict-first hint.
- This also explains why L2R's EVICT_LAST lost: it pinned lines for a reader 60 µs away.

Modeled saving if every re-read is removed (7.0 µs per expert at 4.05 TB/s):

| shape | mean µs saved | median µs saved | geomean, median view | geomean, mean view |
|---|---|---|---|---|
| bs256 | 9.96 | 6.99 | ×1.0053 | ×1.0080 |
| bs128 | 2.45 | 0 | ×1.0000 | ×1.0023 |
| bs16 | 2.28 | 0 | ×1.0000 | ×1.0041 |
| **sum** | | | **+0.5%** | **+1.4%** |

The bs256 part with a 128-token tile instead of full dedupe: mean 7.50, median 6.99, ×1.0053 / ×1.0059.

## 4. Techniques we lack, ranked by modeled judge gain

### #1 Read a split expert's weights once (bs256 first; bs16/128 on the tail)

Three ways to build it, cheapest first:

**(a) Bigger token tile for M ≥ 129, as a new build.** FT_T 64 → 128 gives WGS_NT 8 → 16 n8 tiles.
- Accumulators per consumer thread go from 64·64/128 = 32 to 64 fp32.
- At the 96-register cap this will almost surely spill. GATHB=16 already spilled 0→516 B (push/sweep/HANDOFF).
- It needs (b) or a smaller-M consumer layout.
- Expected bs256 saving: mean 7.5 µs, median 7.0 µs, so ×1.005–1.006 geomean, **if** the bigger tile costs nothing per stage.
- It does cost: n16 stages are slower per byte at 96 regs. The WGSA table rises from 158 to 207 cost units between NT 4 and 8, so the per-stage cost is not linear. Net gain is uncertain.
- Preflight shows within an hour on PC ptxas whether this is dead.

**(b) 2-CTA cluster with TMA multicast of the weight stage.**
- Each CTA of the pair owns one token chunk of the same (expert, row block, K range). The leader issues `cp.async.bulk…multicast::cluster` with a CTA mask so both smem rings fill from one DRAM read. DeepGEMM does this on A or B (quoted in §6).
- No accumulator growth.
- Risks:
  - cooperative plus cluster launch co-residency at 132 CTAs;
  - the stage-range scheduler must pair split chunks;
  - the empty barrier must count both CTAs' consumers, as DeepGEMM does with `empty_barriers[i]->init(kNumTMAMulticast * kNumMathThreads / 32)`.
- Saving is the full dedupe: bs256 mean 9.96 µs.

**(c) Lockstep scheduling without clusters.**
- Give chunk-job q's stage range to a CTA whose range starts at the same in-job offset as chunk 0's CTA. Both then read the same lines within about 1 µs, so the follower hits L2 or merges in the L2 miss queue.
- This is scheduler-only work (`wgs_split` / cost tables), but it fights the stream-K balance. The follower is L2-fed and faster, so the cost table needs a "shadow job" weight.
- Saving: most of (b), MODELED. Unproven: L2 miss merging on H100 for near-simultaneous TMA reads of the same lines.

All three are legal: there is no host sync, the routing is read on device, and the bytes are unchanged.

**Cheapest first measurement (1 box job):** a vj_ab A/B of c1b against c1b itself on `AB_SEEDS` bs256 seeds chosen with 0 vs 3 split experts.
- Find the seeds with the sim's method on the box; the real torch generator is needed, and the bs:seed form is supported.
- This measures the µs per extra expert read directly.
- If it is well under 7 µs, L2 already merges the reads and #1 is dead.

### #2 `setmaxnreg` producer/consumer rebalance

- **Math.** Consumers go from 96 to 112 regs. That is +16 per thread, or +8 KB of register file per warpgroup.
- **Gains that need it:**
  - (a) above;
  - PIPE4 (4 af buffers, `wgmma.wait_group 3`). PIPE4's measured bound is ≤ +0.15% on the scored shapes (M-B256-PIPE4), so **alone it is not worth a check**.
- **Legality:** legal.
- **Toolchain:** kept only under `__launch_bounds__`, which c1b has.
- **Structure:** the producer must be a whole warpgroup. NTL becomes 512 + 128, which may change NW / NTL defines.

### #3 Direct token-row x loads in the WGS x producer

- **Published form.**
  - Marlin MoE: `cp_async4_pred(&sh_a_stage[...], &A[sorted_row * a_gl_stride + ...])`.
  - Triton: `a_ptrs = a_ptr + (offs_token[:, None] // top_k * stride_am + ...)`.
- **Math.**
  - The start chain today: route (2.3–3.8 µs), then a gather to global, then a cross-CTA x-ready wait, then a TMA x stage. The gather plus first-weight exposure is 2–4.6 µs plus 1.8–2.3 µs (29f, MEASURED).
  - Direct row loads keep route → first x stage and drop the cross-CTA wait.
  - Cost per stage: rows × 512 B of extra L2 traffic per x slice instead of one bulk copy. M-I3 measured x at 19.2% of L2 sectors already, with ~97% of stalls non-memory.
- **MODELED:** −1..−3 µs at bs32/128/256, so ×1.003–1.006 geomean.
- **Legality:** legal.
- T3 called this a large WGS rewrite, and EG's failure shows that only the cross-CTA part is removable.

### #4 Ready-queue combine (L1b variant)

The KB already models it at −0.2 µs at bs32/128 and −1.5..−2.7 µs at bs256: ×1.001–1.002. The orchestrator ruling is already "≤ +0.25% for real protocol risk". Keep it parked.

### #5 Node-bandwidth logging

- Not a kernel change. Contiguous copies ran at 4.04–4.09 TB/s on our nodes and 4.4+ elsewhere (29f).
- A ±4% node bandwidth swing moves the score ±2–3% (29f table: BW 4.05 → 4.45 at R 8.6 gives 2.465 → 2.677).
- When comparing a check to the board, log `dram_cuda` or the stream probe of the node, if the harness exposes it, or judge only paired box A/B.

## 5. Guided parameter search (PART 2)

### 5.1 Knobs in c1b and whether they can move a shape by ≥ 2%

≥ 2% on one shape = ×1.0033 geomean.

| knob (define) | line | range to try | shapes | history | ≥ 2% possible? |
|---|---|---|---|---|---|
| `OKC_FT_T` (WGS job token cap), via a **new M ≥ 129 build** | l.399, l.581 | 64, 96, 128 | bs256 (bs128 tail) | never tried at WGS. Spill gate first | **yes** (split re-reads, §3). Likely spills without #2 |
| `OKC_L2H` = 0 on the WGS build only | l.510 | 1 (evict-first), 0 (normal) | bs256/128 split routings | EVF neutral (old kernel); L2R (evict-last) loss | maybe: normal priority may let some re-reads hit. Cheap, define-only |
| build thresholds `TINY2_MAX_M`, `MID_MAX_M`, WGS lower bound | builds | MID_MAX_M 16 (base) vs 15 lost on judge; TINY2 8 | bs8/16 | MID15 judge loss | yes, but already explored; skip |
| `OKC_WGSNX` | l.2730 | 2, 3 (4 does not fit: 3·36 + 4·32 KB > 227 KB) | bs32–256 | nx2 generated, preflight PASS | probably < 1% |
| `OKC_WGSGS` | l.2788 | 1, 2 (4 serializes, C7512) | bs32–256 | gs1 preflight PASS but war 3 → 24 | < 1%; war risk |
| `OKC_GATHB` | l.2785 | 4, 8 (16 spills) | WGS start | — | < 1% (start is 2–4.6 µs total) |
| `OKC_WGSREORD` | l.2779 area | 0, 1 | bs32 | re0 preflight PASS | < 1% |
| `OKC_WGSDFIN` | l.2788 area | 2 (base), 3 | bs32–64 | MP6 tested 3 | < 1% |
| `OKC_WGSA` / `OKC_WGSB` cost tables | l.2751–2756 | ±10% on NT 1–2 (bs32) and NT 5–8 (bs128/256) entries; fit with t_fit2 on stamps, not by blind jobs | WGS | combo_m798 gave +0.45 / +0.94 / +0.17% per shape | < 1% per shape (MEASURED history) |
| small-build `OKC_NS`, `FAST1`, `WSBLK` | host defines | NS2; FAST1=1; MID WSBLK=1 | bs8/16 | queued in push/sweep (4 variants) | < 1% expected (NS4/5 lost at ≤1%) |
| `OKC_DYNK`, `OKC_FPF`, `OKC_FCOST` | various | ±1 step | non-WGS | old tuners | < 1% |

**Honest reading:** after combo_m798 and the sweep lane, only the split-related knobs (`FT_T` build and `L2H` on WGS) have a mechanism worth ≥ 2% on a shape. The rest are a tie-break screen. Run them only because they are cheap and already generated.

### 5.2 Cheap proxy and statistics

- **Tool:** `dev/tools/vj_ab.py` paired A/B. It uses CUDA-graph replay, a 256 MB L2 flush per replay, alternating order, and subtracts the empty graph. Run `--blocks 5 --reps 24`, then `abstat.py` v2.1.
- **Seed set (important, new):** `AB_SEEDS=judge,128:s1,…,256:s1,…`.
  - Add 6 bs256 and 4 bs128 seeds whose split counts match §3's histogram. For bs256 that is about 2 seeds with 0, 2 with 1, 1 with 2 and 1 with 3 extra reads.
  - Add 3 bs16 seeds with one >8-token expert.
  - Pick them with a CPU pass of the real torch generator on the box image.
  - Without this, judge seeds plus 4242+bs can neither see nor reward the split mechanism.
  - Weight each shape's verdict by the seed mix, so that "median of reps" is approximated.
- **A/A calibration:** 1 job, `vj_ab.py run moe` in aa mode, same seeds and block count. Per shape, take the A/A ratio spread and set the noise threshold at its 97.5th percentile. Call a variant a WIN or LOSS on a shape only beyond that threshold.
- **Holm:**
  - The primary hypothesis per variant is the aggregate ratio (seed-weighted geomean over the 6 shapes). Apply Holm across the k variants screened together, at α = 0.05.
  - Per-shape results are secondary (Holm over 6 inside a variant), used only to explain a result.
  - A variant passes the screen if its Holm-adjusted aggregate shows a WIN and it has no per-shape REAL LOSS.
- **Gates before any box job:**
  - preflight PASS;
  - 0 new spills;
  - war count not above c1b's 3;
  - fence counts unchanged;
  - a per-arm timeout, because readyall and route1 hung.

### 5.3 Job budget

| stage | jobs | content |
|---|---|---|
| 0 | 1 | A/A calibration on the new seed set |
| 1 | 1 | **mechanism probe:** c1b on 0-split vs 3-split bs256 seeds; measure µs per extra expert read. If < 3 µs, drop #1 and FT_T |
| 2 | ~10 | screen: L2H=0 on WGS; FT_T 96/128 M ≥ 129 build (if preflight shows 0 spills); nx2; gs1; re0; GATHB 4; the 4 queued small-build sweep variants |
| 3 | 2–3 | re-run the top 2–3 on fresh seeds (`AB_SEED_BASE` changed) |
| 4 | 1 | merged define set (winners only) vs c1b, A/B + A/A |
| **total** | **~15–16** box jobs | |
| confirm | 1–2 okc checks | the **exact md5** of the stage-4 file |

Rules for the confirm step:
- Submit only if that check of the same md5 beats the board 2.3226 by more than the check's own interval.
- If it does not, do not submit. Report the paired box result instead; a judge-node bandwidth swing can hide a +0.5% kernel gain.
- 2 checks use 10% of the 20/day budget.

## 6. Quoted sources

1. **vLLM Triton fused_moe** (same kernel family SGLang ships): https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/fused_moe.py l.140–148, 162, 186:
   > "# This is done in a grouped ordering to promote L2 data reuse."
   > `num_pid_in_group = GROUP_SIZE_M * num_pid_n` … `pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)`
   > `offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)`
   > `a_ptrs = a_ptr + (offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak)`
2. **vLLM Marlin MoE (wna16, incl. FE2M1/FE4M3 NVFP4):** https://github.com/vllm-project/vllm/blob/main/csrc/moe/marlin_moe_wna16/marlin_template.h l.279, 356–357, 885–891:
   > `constexpr int moe_block_size = m_block_size_8 ? 8 : (16 * thread_m_blocks);`
   > `// parallel: num valid moe blocks` / `int parallel = num_tokens_past_padded / moe_block_size;`
   > `sorted_row = sh_rd_block_sorted_ids[row];` … `cp_async4_pred(&sh_a_stage[a_sh_wr_trans[i]], &A[true_idx], row < block_num_valid_tokens);`

   These are direct token-row A loads. Each 64-token moe block also streams its expert's weights again, which is the same split cost as ours.
3. **DeepGEMM SM90 grouped GEMM:** https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh
   > `constexpr uint32_t kNumTMARegisters = (kNumPipelineUnrolls == 0 ? 40 : 24);`
   > `constexpr uint32_t kNumMathRegisters = (kNumPipelineUnrolls == 0 ? 232 : 240);`
   > `// TMA warp-group for loading data` `cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();`
   > `const uint32_t num_tma_multicast_b = (not kIsTMAMulticastOnA and is_tma_multicast_valid) ? kNumTMAMulticast : 1;`
   > `empty_barriers[i]->init(kNumTMAMulticast * kNumMathThreads / 32);`
   > `cute::SM90_TMA_REDUCE_ADD_2D::copy(&tensor_map_cd, ...)`
4. **arXiv 2501.16103** (Alibaba, "Static Batching of Irregular Workloads on GPUs … MoE", Hopper): https://arxiv.org/html/2501.16103
   > "we introduce a token index array for each expert to eliminate duplicate copies of token tensors."
   > "a compressed auxiliary array, namely TilePrefix … can be either pre-computed on the host and then copied to the device, or directly generated on the device."

   The host variant is illegal for us (it needs a sync). We already have the device variant.
5. **PTX ISA 9.4** (https://docs.nvidia.com/cuda/parallel-thread-execution/): it lists `.multicast::cluster` for `cp.async.bulk` / `cp.async.bulk.tensor` (sm_90+). `setmaxnreg` is a reserved instruction keyword.
6. **In-repo, already-read prior-art coverage** (not re-fetched): DESIGN_r9_prior-art §2/§6 and 29b §4. They cover MonoMoE, FlashInfer cutlass_fused_moe / trtllm-gen, TRT-LLM B200 PDL blog, CUTLASS stream-K and grouped schedulers, FA3 scheduler, Hazy, Mirage MPK, Machete, and the SGLang post-norm kernels.
7. **Our code:**
   - `cand_push_c1b.py` l.824–845 (job split; l.828 "a split expert re-streams its weights");
   - l.510–518 (L2 hint);
   - l.1046 / 2955 (bulk TMA);
   - l.2724–2790 (WGS ring, cost tables, GS / GATHB / REORD / DFIN);
   - l.3460 (`__launch_bounds__`);
   - l.3467 / 3711 (griddepcontrol).
   - `dev/tools/setmaxnreg_check.sh` (C7508: dropped without launch bounds);
   - `dev/kb/moe_w4a16.md` M-B256-PROBE / L2R / MULTICAST / FC-L1B / PIPE4 / CONST-RERUN.

## 7. What is modeled vs measured, and open risks

- **MEASURED:** per-shape times, residuals, route / gather / barrier stamps, the TMA and LDG feeds, the PIPE4 bound, the L2R loss, and the probe 0527 stream rate.
- **MODELED:**
  - §3 split statistics (CPU sim of the generator's distribution, not torch's exact RNG);
  - the 7 µs-per-extra-read cost (it assumes no L2 reuse);
  - every geomean gain in §4.
- **Biggest open risk.** If H100 L2 already serves part of the re-reads, #1 shrinks proportionally. The stage-1 probe job (0 vs 3 split seeds) settles it for 1 box job before anyone writes code.
