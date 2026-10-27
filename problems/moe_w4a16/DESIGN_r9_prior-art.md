# muse_moe_w4a16 — round 9 design, prior-art angle

2026-10-24 ~22:15 UTC. Opus design agent. No checks, no submits. Inputs: NOTES.md (rounds 1-11), PLAN.md,
dev/research/hypotheses_moe_w4a16.md, moe_opus.md, moe_kimi.md, dev/h200_lab/RESULTS.md, board profile
profiles/cand_r15_f1.4faa57f1d8974d4a.txt, r15 probe logs (r15/profiles_c*.log, r15/profiles/*.log).
Prior-art sources were read only (pre-existing read-only copies under /tmp/kimi_moe_src.STzTEe/: chord @7ca91d8,
flashinfer v0.7.0.post1 @946200d, humming @db930af, TensorRT-LLM, vllm; SGLang files under /tmp/moe_src_sglang_files/).
New local evidence (this round, via dev/gpurun): sm_90 SASS hot-loop mix of the board kernels, an sm_90 register probe
of wide-token-tile variants, and a 40-seed routing distribution. Scripts: problems/moe_w4a16/r9pa_tools/.

## 0. Summary

1. Board 1.741×. The practical ceiling (touched weights read once at 4.3 TB/s + 3 µs) is 2.76×. The leader (2.523×) has
   closed 80% of our remaining log-gap to that ceiling. That is what you get from every shape streaming at about
   4.0 TB/s with about 5 µs of non-streaming time (2.50×).
2. Shares of our remaining log-gap: bs256 28.5%, bs1 19.3%, bs128 18.3%, bs16 12.4%, bs8 10.9%, bs32 10.7%.
   bs128 and bs256 are 47% of the gap, and they are compute-bound for one structural reason: fixed 16-token tiles.
3. At bs128/bs256, fixed 16-token tiles redo the dequant 1.21×/1.52× (27.4/38.1 tile passes against 22.6/25.1
   touched experts). They also pad the MMA 1.47×/1.28× (54.9/76.2 n8 units against 37.3/59.5), and they read the
   weights again through L2. Probe at bs256 K1: compute-only 206 µs, weights-only 139.5 µs, full 222 µs.
4. bs8/16/32 are co-bound: compute-only ≈ weights-only, and the full kernel takes 1.11-1.13× the larger of the two.
   On top of that, K2 has a granularity tail (busy 0.70-0.89). bs1 is phase-serial: the 25 MB of W2 streams only
   after W13, at ramp rates.
5. Prior art at decode sizes is not ahead of us. Chord's tuned H200 W4A16 decode (INT4, cheaper dequant than NVFP4)
   reaches 3.0-3.4 TB/s; our weights-only rate is 3.3-3.7 TB/s and our K1 bs16 full rate is about 3.2 TB/s.
6. Our dequant is the leanest seen: 11 ALU ops + 4 HMUL2 per 8 codes. Marlin FP4 needs 14 per 8, Humming fp_to_fp
   16 per 8. TMA/bulk producer rings, cp.async rings, stream-K and L2 prefetch are already refuted on this H200.
7. What transfers:
   - tile = all of an expert's tokens, so each weight is dequantized once ("K-gated BLOCK_M" in Chord/DeepGEMM-int;
     MonoMoE puts all of an expert's ≤8 rows in one tile);
   - a semi-static token-tile anchor (Chord);
   - per-expert sentinel handoff from up- to down-projection with launch-parity counters on a co-resident
     persistent grid (MonoMoE);
   - SSQ partials in the W2 epilogue plus a one-pass finalize (SGLang Helion verify megakernel R2/R3, TRT-LLM
     finalize).
8. The design is XP-flow. The work unit is an *expert pass*: one expert's row group × all of its tokens (≤64 per
   pass), on register-direct weights. The activations are a fragment-ordered smem tile shared by the CTA, so each
   weight is dequantized once per pass. The pass list is ordered hot-first.
9. Later stages, built on that engine:
   - S3: one persistent K1+K2 kernel with per-expert completion counters, so W2 work of early experts overlaps W13
     streaming of later ones;
   - S4: z = y·(1+w)·gs in BF16 plus per-pair ssq partials, which turns K3 into one pass.
10. Predicted per stage (geo): S1 wide passes at bs128/256 → 1.90×; + S2 lean loop → 1.96×; + S3 dataflow → 2.07×;
    + S4 → 2.10× (range 1.94-2.24×). That is about #45-55 on the current board, not the leader.
11. Reaching 2.5× also needs the remaining ~20% of compute hidden on every shape, i.e. a dynamic-instruction or IPC
    gain that no public kernel shows. This is assumption R2, to be measured on the rental.
12. Local probe: the existing template fits RB1 × 32-token tiles at 2 CTAs/SM (128 regs, no spill, 38 KB SASS).
    RB1 × 64 spills 88 B and RB2 × 32 spills 160 B. C5's a4both ran at 223 regs and 1 CTA/SM (only -11 µs on K1),
    so the x path must be restructured to keep 2 CTAs/SM.
13. Every stage is a new variant per bucket, with in-prepare paired A/B against the R1 board entry and fallback to it.
    S1 and S2 are mma.sync only and testable locally on sm_120. wgmma RS is an optional S5 for the hot passes only.
14. Riskiest assumptions: (R1) XP keeps 2 CTAs/SM and its gain scales with dequant passes; (R2) compute time scales
    with dynamic instructions at IPC ≈ 0.55; (R3) dataflow overlap beats the extra SASS and the polling.
15. Cheapest tests: R1 = one judge lab check (S1 A/B with compute-only and weights-only probes at bs128/256);
    R2 = 10 minutes of ncu on the rental (stall reasons, inst_executed); R3 = one judge lab check with per-CTA
    globaltimer timelines.

## 1. Where the remaining gap is

Board run 4faa57f1d8974d4a (cand_r15_f1.py). Bytes = touched experts' W13+W2 (codes + scales, 28.31 MB per expert;
20-seed means from PLAN.md). "Practical floor" = bytes / 4.3 TB/s + 3 µs. Share = ln(ours / practical) / Σ.

| shape | SGLang µs | ours µs | speedup | official floor | bytes MB | practical floor | ours − floor | ln gap | share | effective BW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bs1   |  77.74 |  34.32 | 2.265 |  11.42 |  73.6 |  20.1 |  14.2 | 0.534 | **19.3%** | 2.14 TB/s |
| bs16  | 188.64 | 114.28 | 1.651 |  52.52 | 336   |  81.1 |  33.1 | 0.342 | 12.4% | 2.94 |
| bs32  | 197.38 | 142.37 | 1.386 |  70.76 | 443   | 106.0 |  36.3 | 0.295 | 10.7% | 3.11 |
| bs8   | 141.44 |  82.28 | 1.719 |  37.32 | 249   |  60.9 |  21.4 | 0.301 | 10.9% | 3.03 |
| bs128 | 459.42 | 257.42 | 1.785 | 101.34 | 654   | 155.1 | 102.3 | 0.507 | **18.3%** | 2.54 |
| bs256 | 623.90 | 356.05 | 1.752 | 108.94 | 684   | 162.1 | 194.0 | 0.787 | **28.5%** | 1.92 |

- Practical ceiling: 2.76×. Leader 2.523× = 80% of our log-gap to it.
- Calibration: every shape at 3.6 / 3.8 / 4.0 / 4.2 TB/s + 5 µs gives 2.27 / 2.38 / **2.50** / 2.62×.
- So leader-class means each shape memory-bound at about 4.0 TB/s effective, compute hidden, one ramp and one tail.

**Routing work (40 seeds, r9pa_tools/route_dist.py).**

| shape | pairs | touched experts E | max tok/E | passes @16-tok tiles (today) | passes @32 | passes @64 | n8 units @16 | n8 units exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bs1   |   2.7 |  2.67 |  1.0 |  2.7 |  2.7 |  2.7 |   5.3 |  2.7 |
| bs8   |  13.3 |  8.30 |  3.9 |  8.3 |  8.3 |  8.3 |  16.6 |  8.3 |
| bs16  |  25.2 | 11.85 |  7.6 | 11.8 | 11.8 | 11.8 |  23.7 | 12.2 |
| bs32  |  48.5 | 15.55 | 13.8 | 15.9 | 15.6 | 15.6 |  31.9 | 16.9 |
| bs128 | 197.7 | 22.55 | 60.9 | 27.4 | 24.1 | 23.0 |  54.9 | 37.3 |
| bs256 | 374.1 | 25.10 | 97.3 | 38.1 | 29.1 | 26.2 |  76.2 | 59.5 |

- bs≤32 already tile at 8 tokens and dequantize once per expert.
- bs128/256 run the fixed 16-token configuration: (8,2,2,2) with NT8=2, no adapt. The extra dequant passes and MMA
  padding there are the main item in the table.

**Measured split (in-prepare graph µs, ~5 µs fixed included; r14/r15 probes).**

| kernel | full | weights only | loads (w + x) | compute only | reading |
|---|---:|---:|---:|---:|---|
| bs16 K1 R1  |  74.5 |  65.9 |  67.1 |  67.0 | co-bound; full = 1.11 × max |
| bs16 K2 R1  |  42.6 |  38.6 |  39.4 |  39.3 | co-bound + granularity tail (busy 0.70-0.85) |
| bs32 K1 R1  | 100.9 |  84.0 |  85.9 |  89.4 | compute-leaning; 1.13 × max |
| bs32 K2 R1  |  56.3 |  47.5 |  50.0 |  51.3 | co-bound + tail |
| bs256 K1 (M = R1) | 222 | 139.5 | 157.3 | 206.4 | compute-bound (re-dequant, padded MMA, L2 re-reads) |
| bs256 K2    | 121   |  —    |  86.5 | 111   | compute-bound |

**Hot-loop SASS of the board kernels (sm_90, r9pa_tools/loopmix.py).**
- The compute body of bs16 K1 `<8,4,2,1,2049>` is 554 instructions per k256 super-step (32 warp-q-words), i.e.
  17.3/qw: 6 LOP3, 3.6 IMAD.SHL, 1.4 SHF, 4 HMUL2, 1 HMMA, 0.5 PRMT, 0.5 LEA, 0.25 LDS.
- Per super-step it adds:
  - a ring-issue block of 67 instructions, including 40 IMAD.MOV ring copies;
  - an x-ring block of about 70 instructions (16 LDGSTS, 24 LEA, BAR.SYNC, DEPBAR).
- That makes about 21.6 dynamic instructions per q-word. Calibrated against compute-only probes, issue runs at only
  about 0.55 IPC per SMSP. Removing about 5% of the MOVs (U2) did not pay on d1 kernels (round 10), so the compute
  side is not simply issue-count-bound. See R2.

## 2. Prior art: mechanisms and what each is worth here

| mechanism (source) | what it does | status here | worth here |
|---|---|---|---|
| Swap-AB / register-A weights, tokens on MMA-N (Machete mainloop; Humming `wgmma.cuh` issue() L126-179; TRT-LLM `sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_prescale.hpp`; Chord decode `optimizations.md` L111) | dequantized weight is the register operand, a few tokens cost one m16n8k16 | ours since C1 | 0 (have) |
| Fragment-ordered lossless prepack + shift/mask dequant (Marlin `dequant.h` L393-407: 7 ops / 4 codes; Humming `fp_to_fp` dequant_single.cuh L86: ~4 ops / 2 codes) | E2M1 → BF16 bit placement, exponent bias folded into the scale | ours: L11 layout, 11 ops / 8 codes + 4 HMUL2, exact | 0; ours is leaner |
| TMA / bulk producer warp + mbarrier stage rings, setmaxnreg producer/consumer split (DeepGEMM, TRT-LLM WS kernels, Humming WS, MonoMoE launcher thread) | deep smem staging without registers | **refuted here**: per-warp BK +10..+88 µs; CTA-ring PT +6..+39 µs, weights-only slower than the register ring | < 0 |
| cp.async multi-stage smem ring (Marlin, Chord decode `humming.cuh` producer.load_stage, Humming indexed) | smem weight stages | lost 5-10% at bs≤32 (r8 A, r14 C5); at bs128/256 superseded by register r2n2 + xs2 | ≤ 0 |
| Stream-K / Marlin stripes with lock reduce (Marlin, Humming scheduler; Chord turns it *off* for short-K down) | tail balance via K-split | r12 hybrid stream-K: -0.5% bs128, worse at bs256 | ≈ 0 |
| **Token tile covering all of an expert's routed tokens** (Chord / DeepGEMM-int masked "K-gated BLOCK_M" `optimizations.md` L221; Chord tok_e block-M model; MonoMoE all ≤8 rows of an expert in one WGMMA N) | each weight dequantized once per expert pass, no second K pass | **missing**: bs128/256 run fixed 16-token tiles; C5 a4both (32-token adaptive) measured at 1 CTA/SM only (223 regs) | bs128 −35..−55 µs, bs256 −75..−125 µs → **+7..+11% geo** |
| Semi-static token-tile schedule (Chord `wmma.cuh` L85-93, `humming.cuh` L86) | tile 0 unconditional, j ≥ 1 behind a warp-uniform guard; Chord measured 186 vs 216 µs vs fully dynamic | needed by variable-width passes | enabler |
| x through swizzled cp.async smem, ldmatrix B fragments (Chord decode) | activation fragments without global latency | we have the equivalent: fragment-ordered x ring, conflict-free LDS.128, 1 load = 2 k16 B fragments | 0 (have); generalize to W ≤ 8 |
| 2-CTAs/SM window via `__launch_bounds__` cap (Chord `optimizations.md` L51: +3..+14%) | latency hiding beats register room | ours: minb per variant | enabler; XP must keep 2 CTAs/SM (R1) |
| WGMMA RS + batched commit, `wait<1>` (Chord: −3..−6% gate/up) / `wait<K_WAIT_MAX>` with 4 k-blocks per commit group (TRT-LLM prescale L1084-1093) | async tensor work overlaps the next dequant; no B registers, one instruction per k16 for all N | not tried for MoE; in-house hand-written wgmma (SS) is judge-correct (dev/r5/wg_v3.py) | hot passes only: −5..−15 µs at bs256; optional S5 |
| **Per-expert sentinel handoff up → down, launch-parity counters, co-resident persistent grid, cross-expert pipeline stitching, deferred epilogue** (MonoMoE design doc §Execution model L18-30, §Site #2 L185, §Reset discipline L474) | down-projection of expert e starts once e's rows are published; no grid barrier; graph-replay safe | not tried (our r1 "mega" used grid barriers and never won) | bs1 −3..−7, bs8 −3..−5, bs16/32 −2..−5, bs128/256 −6..−12 µs → **+4..+6% geo** |
| SSQ partials in the W2 epilogue + one-pass finalize (SGLang Helion verify megakernel R2/R3 docstring); clusters/DSMEM + PDL + BF16 finalize (SGLang `fused_post_expert_norm_weighted_sum_trtllm.py` L56-77: cluster 8/4/2/1 by tokens) | K3 without block reductions; more CTAs per token at small bs | K3 = 1 CTA/token, FP32 y, two in-CTA reductions | −0.5..−1.5 µs/shape → +1..+2% geo |
| Hot-first / cost-aware ordering (Chord tok_e tables; hpc-ops device task maps) | balance variable-cost units | static round-robin | enabler for XP's variable pass cost |
| Routing tally with `__match_any_sync` overlapped with input prefetch (MonoMoE prepare_moe_topk) | shorter prologue | per-CTA build_routing, ~2 µs before the first weight load | −0.5..−1 µs/shape (XP makes task → expert a popc lookup) |
| CUTLASS PRMT-LUT E2M1 converter; Marlin INT4 lop3 magic; native `cvt.e2m1x2` (SM100+) | — | not applicable (more ops, wrong format, or not on SM90) | 0 |

## 3. The design: XP-flow (expert-pass engine + per-expert dataflow)

### 3.1 Work unit: the expert pass

- A pass is (local expert e, token range of e of up to NMAX tokens).
- Experts with n_e ≤ NMAX get one pass, so each weight element is dequantized once. Hot experts (>NMAX, 0.7 per
  call at bs256 with NMAX = 64) get ceil(n_e/NMAX) passes.
- A task is (pass, row group of RG rows, full K or a K-slice). Task → expert is a lookup: passes are contiguous per
  expert. That needs only the active-expert mask and the per-expert counts, not the full pair lists. The CTA can
  therefore issue its first weight loads right after a `__match_any_sync`/ballot tally over the ids, before the
  pair lists are built (MonoMoE routing mechanics).
- Per pass, W = ceil(min(n_e, NMAX)/8) n8 sub-tiles. The MMA micro-loop is semi-static (Chord):
  - sub-tile 0 is unconditional;
  - sub-tiles 1..W−1 run behind one warp-uniform switch on the width class {1, 2, 4, 8}, decided once per task;
  - one shared dequant feeds every class, so SASS grows only by the MMA/LDS micro-loops.

### 3.2 Tiles, warps and resources per bucket (primary config; alternatives in the sweep)

| buckets | engine | NW | KS | RB | NMAX | rows/task | CTAs/SM | weights | x stage |
|---|---|---|---|---|---|---|---|---|---|
| 1, 8, 16, 32 | R1 (board) narrow engine, lean loop from S2 | 8 | 8/4/4/2 | 2 | 8 (16 adaptive at bs32) | 32-128 | 2 | register ring DSS1, PW prologue | XR2 ring (as board) |
| 128, 256 (+512, 1024 nearby) | **XP wide** | 8 | 1 | 1 | 32 (S1a) → 64 (S1b) | 128 | 2 | register ring DSS1 (or per-warp cp.async S2 ring, swept) | **one CTA-wide x ring**: 2 slots × (NMAX/8) n8 tiles × 4 KB (k256 per slot) = 32 KB (NMAX 32) / 64 KB (NMAX 64) |

Why each choice:
- **RB = 1** for wide passes: the local sm_90 probe gives RB1×W4 128 regs, 0 spill (38 KB SASS); RB2×W4 spills 160 B;
  RB1×W8 spills 88 B with today's x path.
- **KS = 1**: all 8 warps work on the same pass and k-range, so one x ring serves the whole CTA and there is no
  split-K smem reduction.
- **x stage, gather**: each thread owns fixed (token-row, 16-B chunk) pairs for the whole pass. Its global source
  advances by +512 B per super-step and its smem destination is slot-base + immediate, so the gather costs about
  8 LDGSTS + 1 IADD per thread per super-step. Today's ring spends 24 LEA + 16 LDGSTS per warp-super-step.
- **x stage, reads**: LDS.128 in fragment order. One 16-B load per lane = B fragments for 2 k16 steps of one n8 tile,
  conflict-free; this is the existing K-permuted layout and needs no ldmatrix.
- **x stage, sync**: one `cp.async.wait_group` + `bar.sync` per super-step.
- **W8 (NMAX 64)**: load B fragments just in time per k16 (2 registers per n8), not a uint4 per n8 per k32 chunk
  hoisted by ptxas. That is the register fix that keeps W8 at ≤128 regs. Check: sm_90 `-Xptxas -v` before any
  judge time.
- **Smem**: x ring 32-64 KB + routing about 6 KB per CTA, so 2 CTAs/SM fit in 227 KB.

### 3.3 Pipeline per warp (one k256 super-step, RB1)

```
issue weight LDG.128 ×5 for super-step s+DSS (ring, compile-time offsets)       [PW: stage 0..DSS-1 before the wait]
wait x slot s (cp.async.wait_group<1>; bar.sync over the CTA); issue my x chunks for s+1
for cc in 0..7 (k32):            // #pragma unroll 2 to cap live registers
    for j in 0..1 (k16):
        a0..a3 = dequant(q[cc][j]) * scale (11 ALU + 4 HMUL2, unchanged)
        HMMA sub-tile 0 (unconditional)
        switch(wclass): HMMA sub-tiles 1..W-1 with B = LDS.128 x fragments (loaded per cc, 4 regs per n8)
```
- Accumulators: 4·W registers (≤32).
- Epilogue as today: SwiGLU → BF16 inter for K1; for K2 see §3.6.
- Per-q-word instruction model: D0 ≈ 18-20 + 1.5·W. Today it is D0 ≈ 19.4 + 2.2·W.

### 3.4 Scheduling

- Pass list = active experts in descending n_e (hot first). Within a pass, tasks are the row groups.
- Tasks are dealt round-robin (task t → CTA t mod G).
- With hot-first order the expensive (large-W) tasks run in the first rounds and the cheap W = 1 tasks fill the
  last round. This is LPT over 6.25 tasks/CTA at bs256 K1 (1651 tasks / 264 CTAs) and gives a short tail without
  atomics.
- Deterministic and identical in every CTA, as today.

### 3.5 Launch / PDL structure

**S1/S2:** unchanged chain K1 → K2 (PDL, PW prologue above `griddepcontrol.wait`) → K3 (PDL). Lesson 2 applies:
inter is read only after the wait, through `asm volatile` loads; SASS audit with r10/sass_dep10.py.

**S3, dataflow:** one persistent kernel `moe_flow` with grid G = SMs × occupancy, checked co-resident with the
occupancy API in prepare (else the 3-kernel path).
- Task list: [K1 tasks, expert-major hot-first] ++ [K2 tasks, same expert order], dealt round-robin. CTAs whose K1
  share ends early start K2 tasks one round earlier, so the K1 tail is filled with K2 work.
- K1 task end:
  - `__syncthreads()`;
  - thread 0 issues `fence.acq_rel.gpu` and `red.release.gpu.add done[par][e], 1`.
- K2 task:
  - issues its DSS weight stages first (weights do not depend on K1);
  - polls `ld.acquire.gpu done[par][e] == need[e]` with `__nanosleep` backoff;
  - only then gathers inter through cp.async / volatile loads.
- Counter reset (MonoMoE §Reset discipline): `par` comes from a per-CTA launch counter. Each CTA zeroes its slice of
  the other parity's counters in the prologue. The buffer is zeroed once in prepare. Graph-replay safe, no host
  re-init.
- Deadlock-free by construction: every CTA is resident at launch, and only K1 tasks (which wait on nothing) gate K2
  polls.
- K3 stays a separate PDL launch after `moe_flow`.
- SASS budget ≤ 48 KB: one shared engine, with a runtime flag selecting the epilogue and the x source.
- S3-lite, the A/B alternative: keep separate K1 (c1) and K2 (c1) launched with PDL at K1 start, and replace K2's
  `griddepcontrol.wait` with the same per-expert polls.

### 3.6 Finalize (S4)

- K2 epilogue: computes z = acc·gs·(1+w) in FP32 (w is the BF16 `post_norm_w`, never stored wider) and stores z as
  BF16, as SGLang does.
- It also writes the per-(pair, row group) partial Σz² as FP32 into `ssq[p][rg]`: deterministic, no atomics.
- K3: one pass over grid (token, H-chunk):
  - sum the slot's ssq partials in fixed order;
  - out = Σ_s g_s·z_s·rsqrt(mean+1e-8);
  - duplicate-expert credit as today; zero rows for tokens with no local slot.
- With the ssq precomputed there is no cross-CTA reduction. For bs ≤ 32, H is split over 8/4 CTAs per token (the
  TRT-LLM finalize cluster sizes) without needing DSMEM.

### 3.7 Rules and lessons checklist

- NVFP4 codes/scales stay NVFP4, repacked losslessly (L11, unchanged). `post_norm_w` stays BF16.
- BF16 activations, inter and z; FP32 accumulation and norms.
- Graph-capturable: static grids by bs/config; device-side routing on fresh ids every call; nothing cached from
  `data`.
- PDL and dataflow loads ordered after the wait or the acquire, audited in sm_90 SASS. This means no
  LDG/LDGSTS/LDG.CONSTANT of inter before ACQBULK or the poll.
- Every new cp.async/x-ring kernel: compute-sanitizer racecheck with 0 hazards; synccheck for the CTA-wide bar.sync.
- Nearby shapes: passes adapt to any bs; hot experts split at NMAX; bs > 1024 chunked as today.
- Build failure or self-test failure → that bucket's board R1 entry (lesson 6), not a generic path.

### 3.8 Predicted per-shape times (judge µs) and score

| stage | bs1 | bs16 | bs32 | bs8 | bs128 | bs256 | geo |
|---|---:|---:|---:|---:|---:|---:|---:|
| board R1 | 34.3 (2.27) | 114.3 (1.65) | 142.4 (1.39) | 82.3 (1.72) | 257.4 (1.78) | 356.1 (1.75) | **1.741** |
| S1 XP wide passes (128/256) | 34.3 | 114.3 | 141.0 | 82.3 | 213 (2.16) | 258 (2.42) | **1.90** |
| + S2 lean loop (all) | 33.8 | 110.3 | 134.0 | 80.3 | 208 | 252 | **1.96** |
| + S3 per-expert dataflow | 28.8 | 106.3 | 131.0 | 76.3 | 200 | 242 | **2.07** |
| + S4 SSQ / one-pass finalize | 28.0 (2.78) | 105.0 (1.80) | 130.0 (1.52) | 75.3 (1.88) | 198 (2.32) | 240 (2.60) | **2.10** |
| low / high (all stages) | 31 / 26 | 111 / 99 | 137 / 124 | 79 / 71 | 220 / 190 | 270 / 215 | 1.94 / 2.24 |

**How S1 was derived.** Per-SMSP instructions = passes·D0 + n8·h, scaled by the calibrated bs256 compute-only probe
(IPC ≈ 0.55); full ≈ 1.06-1.10 × max(compute, weights-only).
- bs256 K1, NMAX 32: compute 201 → ~154 µs, memory ~120-135, full ~163 (−54).
- bs256 K1, NMAX 64: compute ~126 → full ~146 (−71).
- bs256 K2: −31..−40.
- bs128: K1 −27, K2 −17.
- Lower bound is C5's measured a4both at 1 CTA/SM (bs256 FULL −4.8, median −9.6 µs). That is why "2 CTAs/SM" is
  assumption R1.

**How S2, S3 and S4 were derived.**
- S2: dynamic 21.6 → ~18 instructions per q-word (ring copies via ping-pong without spills, hoisted x addressing,
  task-crossing out of the hot loop) − IPC caveat (R2).
- S3: the W2 phase of early experts overlaps W13 streaming; one ramp and one tail instead of two.
  - bs1 is the biggest winner: 25 MB of W2 at ramp rates leaves the critical path except the last expert's share.
  - Minus +1-2 µs cold-icache cost for the bigger kernel.
- S4: K3 has about 1 µs exposed today (C3/C5 accounting), so −0.5..−1.5 µs.

## 4. Staged build plan

Each stage is a set of new variants registered next to the frozen R1 table. Each one:
- adds a per-bucket in-prepare self-test (a failure switches that bucket to its R1 entry, driver_r10+ behavior) and
  an in-prepare paired A/B: 3 synthetic routings × 8 alternating rounds, graph replay, cold L2, FULL plus K-alone
  plus probes, printed to the log;
- freezes winners into a file without the tuning code (freeze_r15.py pattern, `--strip`);
- passes the local gate before its check: r11/final_gate11.sh (eager, graph, duplicate experts, 40-100 judge-like
  replays incl. bs 4/33/257/128-skewed/600/1100, racecheck, sm_90 PDL audit, SASS/regs).

**Stage 0 — local, no check.**
- XP template variants (NMAX 32/64, KS 1, RB 1, wclass switch, CTA-wide x ring, hot-first pass list, popc
  task→expert).
- Gates:
  - sm_90 `-Xptxas -v`: ≤128 regs, 0 spill, ≤40 KB SASS per kernel;
  - local sm_120 correctness at every shape (mma.sync, so testable): XP forced at bs 1-1100, skewed, duplicates;
  - racecheck and synccheck.
- Note: the bs128/256 smem sizes exceed the local 99 KB only for NMAX 64. Test NMAX 32 locally at all bs; force
  NMAX 64 at bs ≤ 33.

**Stage 1 — S1, bs128/256 (+512/1024).** One lab check + one freeze check.
- Lab, timed = R1. In prepare:
  - FULL A/B: R1 vs XP{NMAX32 reg-ring, NMAX32 cp.async S2, NMAX64 reg-ring} at buckets 128, 256 and 128-skewed
    synthetic;
  - K1/K2 alone;
  - compute-only (PR2) and weights-only (PR3) probes for R1 vs XP at bs256;
  - per-CTA end-time spread (MOE_TIM) for the hot-first order.
- Decision: adopt XP at a bucket if FULL ≤ −8% (bs256) / −5% (bs128) and the self-test passes. Freeze. Expected
  +8-9% geo.
- Checks the R1 risk directly.

**Stage 2 — S2, lean loop, all buckets.**
- Variants:
  - U2-style ping-pong ring only where ptxas shows 0 spill;
  - x gather with per-thread fixed rows;
  - the task-crossing prefetch moved out of the super-step body;
  - XP narrow (W=1-2) at bs32 as an alternative to R1.
- One lab check with FULL A/B per bucket, then freeze. Adopt per bucket at ≥ 1.5% FULL gain.
- Expected +2-4% geo. Gate it on the rental's ncu result (R2): if stalls are not issue- or latency-driven, re-scope.

**Stage 3 — S3, per-expert dataflow.**
- `moe_flow` (persistent, role switch) and S3-lite (two co-resident kernels with polls) as alternative paths per
  bucket.
- Self-test includes 200 graph replays with fresh inputs at bs 1/16/128-skewed/257 (counter parity across replays),
  plus a deadlock watchdog in the local debug build (bounded spins).
- One lab check: FULL A/B vs the S2 table at all six buckets + MOE_TIM timelines (K1/K2 task start/end per CTA).
- Adopt per bucket at ≥ 2% FULL gain. Expected +5-6% geo (bs1 most).

**Stage 4 — S4, finalize.**
- K2-SSQ epilogue (BF16 z + ssq partials) + one-pass K3 (H split 8/4/1 by bs). A/B vs the current K3 at all
  buckets.
- Checks:
  - precision: rel L2 vs FP32 reference ≤ 3e-3;
  - per-row bound on 128-skewed (outlier channels) and near-zero rows;
  - sm_90 SASS: the K3 z/ssq loads after ACQBULK.
- Can share a check with Stage 3. Expected +1-2% geo.

**Stage 5 (optional) — wgmma RS for XP passes with W ≥ 4.**
- Warpgroup = 4 warps × 16 rows (RB1 maps directly onto the m64 A fragment); B = the CTA's x ring in the wgmma
  K-major layout.
- Batched commit with `wait<1>`; dequant double-buffered A registers.
- sm_90a only, so it cannot be tested on sm_120. Only if the rental's ncu shows the tensor pipe or B-fragment issue
  as the limiter in hot passes. Expected −5..−15 µs at bs256.

Check budget per stage: 1 lab + 1 exact-file freeze. That is ≤ 8 checks for S1-S4, matching "at most 8 of
2026-10-25's".

## 5. Riskiest assumptions and the cheapest test for each

**R1 — XP keeps 2 CTAs/SM and its gain tracks the removed dequant/MMA work at bs128/256.**
- Against it: C5's a4both (32-token adaptive, RB2) needed 223 regs, ran at 1 CTA/SM and only gained −11 µs on K1.
- For it: the local probe (r9pa_tools/compile_probe.py) shows RB1×W4 at 128 regs/0 spill, and a CTA-wide x ring of
  32-64 KB fits two CTAs.
- Cheapest test: the Stage 1 lab check. One judge check covers it: FULL + K-alone + compute-only + weights-only of
  XP vs R1 at bs256/128.
- Kill criterion: XP compute-only at bs256 > 0.85 × R1 compute-only, or FULL gain < 4%. If that happens, fall back
  to "hot experts only" passes (n_e > 16) layered on R1.

**R2 — compute-side time scales with dynamic instruction count at roughly constant IPC (~0.55/SMSP).**
- Contradicting evidence: U2 removed about 5% of the instructions on d1 kernels and did not speed them up. A
  CTA-wide `bar.sync` per super-step, cold i-cache, or register-bank conflicts could be the real limiter.
- Cheapest test: ncu on the H200 rental (about 10 min, with the R1 board file and the Stage 1 XP lab file):
  - kernels: K1 bs16 `<8,4,2,1,2049>` and bs256 `<8,2,2,2,2049>`, plus XP bs256;
  - `smsp__inst_executed`, `smsp__issue_active`;
  - `smsp__pcsamp_warps_issue_stalled_{long_scoreboard,barrier,no_instruction,math_pipe_throttle,wait,short_scoreboard,mio_throttle}`;
  - `sm__pipe_{alu,fma,tensor}_cycles_active`, and `dram__throughput` for full vs PR2/PR3 builds.
- Decides S2's scope, and whether wgmma (S5) or occupancy is the next lever.

**R3 — per-expert dataflow overlaps W2 work with W13 streaming without costing more than it saves.**
- Costs: polls, K1 at the same occupancy, +SASS cold fetch (lab: 32 KB ≈ +2 µs, 128 KB ≈ +31 µs), and counter
  traffic.
- Cheapest test: the Stage 3 lab check on the judge, with MOE_TIM timelines. It shows whether K2 task starts move
  before K1's last-CTA end, and FULL A/B at bs1/bs8 (where the predicted gain is largest: −5/−4 µs).
- Kill criterion: bs1 FULL gain < 2 µs, or any replay mismatch. Then keep the 3-kernel chain and try only S3-lite at
  bs1/bs8.

## 6. Prior art that does not transfer (do not spend checks)

- **TMA / bulk weight streaming**, any form: per-warp, CTA-ring and producer-warp variants were all measured slower
  on this H200.
- **cp.async weight rings at bs ≤ 32**: measured slower.
- **L2 prefetch of own or next-GEMM weights**: measured slower.
- **Last-arriver fused combine**: measured slower.
- **Stream-K**: measured neutral.
- **Marlin/Humming as libraries**: indexed mode re-reads weights per block, not EP-aware; ≈ Marlin at small M.
- **FlashInfer/TRT-LLM SM90 W4A16 MoE**: MXFP4 only; converting would be lossy.
- **FP8/FP4 activation paths**: break the BF16 rule.
- **CUTLASS PRMT-LUT FP4 conversion**: more ops than L11.
- **Lossless scale compression**: about 5.6% of bytes. Generator scales are log-normal, but `wide_scales` exists in
  nvfp4.py, so held-out weights may not compress. Last-mile only.
