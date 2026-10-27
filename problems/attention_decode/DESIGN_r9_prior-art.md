# DESIGN r9 (prior-art angle): WV9, one warp-specialized FP8 verify kernel for all six verify shapes

2026-10-24 22:15 UTC, design stage only (no checks, no submits). Base file: `cand_r8_frozen_a.py` (checks 4f2b5307 1.8586x and
b0479874 1.8647x). Per-shape numbers: `profiles/cand_r8_frozen_a.4f2b53078a224cf9.txt`. Tags: [V] verified in source or
in a judge/H200 measurement, [L] verified locally (sm_90a compile + SASS, no GPU run), [I] inferred or estimated.

Prior art read (read-only, untrusted copies under /tmp):
- FA3 = sgl-flash-attn f89bc230 `hopper/` (the exact FA3 that SGLang and our board call), /tmp/opus_attention_src/fa3
- TRT-LLM XQA SM90 (`csrc/xqa/mha_sm90.cu` as vendored by FlashInfer 0.7.0.post1) and FlashInfer's Hopper FP8
  prefill (`include/flashinfer/attention/hopper/quantization/`), /tmp/opus_attention_src/fi
- FlashMLA 0f11e178 (docs `20250422-new-kernel-deep-dive.md`, `20250929-hopper-fp8-sparse-deep-dive.md`,
  `csrc/cuda_kernels/smxx/decode/get_decoding_sched_meta/`), /tmp/r9pa_flashmla/src
- SGLang path = `baseline.py` (FA3 hdim 64, q -> E4M3); FA4 exp emulation / conditional rescale as summarized in
  `dev/research/attention_opus.md`
- CUDA C++ Best Practices Guide, Table 5 "Throughput of Native Arithmetic Instructions" (fetched 2026-10-24 UTC)

## 0. Bottom line

1. The verify family (V1/V16/V32, sliding and full) is 69% of the gap to a practical floor, and the B1 shapes are 49%.
   Full decode B16/B32 are 2.6% (C1 already runs at 3.5 TB/s). Sliding decode is 18.5%, but none of the prior art below
   addresses it.
2. **Why FA3 h128 (the board route at full v16/v32) is slow, read from its source:** in the paged non-TMA path the
   producer warpgroup loads the page table inside the per-tile loop, uncoalesced and synchronously (`paged_kv.h` L136,
   `mainloop_fwd_sm90_tma_gmma_ws.hpp` L1028-1062), with `kStages = 2` on sm_90 (`flash_fwd_launch_template.h` L48).
   Each 160-key tile therefore waits about 2 dependent DRAM round trips. Measured: 2.3 us per tile at both B16 and B32,
   29-32 cycles per key, 2.2 TB/s. C1 decode moves the same bytes at 19 cycles per key (3.5 TB/s). [V numbers, I cause]
3. **Why our WV8 is slow:** the consumers do everything. They spend about 60 warp-instructions per key: they issue the
   loads, convert V to f16 (114 instr per warp-tile), run the softmax, and meet at a CTA-wide barrier on every 64-key
   tile. The FP8-PV byte transpose cost as much as the f16 conversion (R8-2: 907 vs 838 cycles). [V R8 PROF]
4. **Design (WV9):** FA3's structure with FA3's producer bottleneck removed. It takes 1 CTA per SM and 3 warpgroups:
   - a producer warpgroup, with a page-table ring 2-4 tiles ahead, cp.async 128-byte rows completing on mbarriers, and
     FA3's LDSM.T + PRMT + STSM V transpose
   - 2 consumer warpgroups, one per KV head (XQA's M = 8 tokens x 8 heads = 64 geometry), each doing:
     - FP8 QK as `QGMMA 64x128x32`
     - FP8 PV as an RS `QGMMA 64x64x32`, with FA3's zero-cost C-register permutation
     - FA3's IntraWGOverlap
   - FlashMLA-style token-uniform persistent splits, computed in the kernel from the fresh lengths
   - a PDL merge for B >= 2 and a cluster/DSMEM merge for B1
   - the fused q/k norm, RoPE and new-K/V path in producer warps (as XQA's IO warps do)
5. **Local probe [L]** (`r9_prior_art/wv9_probe_sm90a.cu`): the consumer loop is 417 SASS per warp per 128-key tile,
   which is 26 warp-instructions per key against WV8's ~60. Consumer registers reach 140 of 232, producer 38 of 40, with
   0 spills, no wgmma serialization (C7514), and `QGMMA.64x128x32` SS plus `QGMMA.64x64x32` RS present.
6. **The binding resource after the rework is the XU pipe, not issue.** MUFU.EX2 needs 128 per key (8 cycles) and the
   P -> E4M3 pack needs 128 results per key (4-8 cycles; Table 5 lists float->16-bit at 16 results/clk/SM). That gives
   12-16 cycles per key against about 19 cycles per key of memory at 3.5 TB/s, so WV9 is memory-bound only if XU is
   kept 65-85% busy. FA3 h128 and WV8 reach about 55%. [I]
7. **Predicted** (mid, with range): full v16 161 -> 110 (100-122) us and full v32 296 -> 210 (190-240) us. Sliding v16
   17.2 -> 9 us, sliding v32 25.9 -> 12 us, sliding v1 10.0 -> 8 us, full v1 21.0 -> 13 us. Score **1.859 -> 2.26**
   (2.09-2.39), which closes 46% of the log-gap to the 2.844 leader. Decode is unchanged.
8. **Staged plan:** 5 lab checks plus about 3 frozen checks. Each stage is an import-time A/B against the board route in
   a lab file that is the board file byte-identical plus a separate WV9 build, and the board route stays the fallback.
   Expected gains per stage: S1 sync full verify +6.0%, S2 overlap +2.2%, S3 token-uniform + fusion +1.3%, S4 sliding
   v16/v32 +5.3%, S5 B1 verify +5.5%.
9. **Three riskiest assumptions (section 5):**
   - XU rate of the MUFU + F2FP mix: microbenchmark in the first lab check.
   - A 1-CTA/SM producer reaching at least 3.4 TB/s on page-1 gathers: a LOADONLY variant in the same check.
   - Overlap actually converting sum-of-phases into max-of-phases at 2 consumer warpgroups per SM: PROF/DIAG in the
     S1/S2 lab checks, and ncu on the rental.

## 1. Per-shape table (judge check 4f2b5307, us after the judge's graph-cost subtraction)

Practical floor = 3.5 us (one kernel: launch plus 3 dependent cold DRAM trips plus epilogue) + KV bytes at the measured
3.74 TB/s 128-byte gather ceiling. The TASK floor (4.8 TB/s) is not reachable for the B1 and sliding shapes. Gap shares
are linear: w x (ours - floor) / load_ours, normalized over the 12 shapes. "If at pfloor" is the score gain if only that
shape reached its practical floor. Script: `r9_prior_art/score_r9.py`.

| shape (weight) | SGLang | ours | x | board route (GPU us) | TASK floor | pfloor | %score/us | if at pfloor | share of practical gap | share of TASK gap |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 sliding (46) | 20.34 | 7.17 | 2.84 | SL n16 (6.2) | 0.11 | 3.64 | 1.24 | +5.2% | 11.6% | 13.4% |
| D1 full (16) | 31.20 | 17.99 | 1.73 | SL-full n2/c132 + merge (10.6 + 2.5) | 4.27 | 8.98 | 0.43 | +4.5% | 10.3% | 9.1% |
| D16 sliding (46) | 26.58 | 9.36 | 2.84 | SL n6/p (7.6) | 1.65 | 5.75 | 0.40 | +1.5% | 3.8% | 4.7% |
| D16 full (16) | 199.94 | 94.33 | 2.12 | C1 dec_kernel (95.1) | 63.18 | 91.11 | 0.14 | +0.4% | 1.2% | 6.5% |
| D32 sliding (46) | 31.06 | 13.49 | 2.30 | SL n7/p (11.3) | 3.29 | 8.00 | 0.21 | +1.2% | 3.1% | 3.3% |
| D32 full (16) | 384.98 | 185.87 | 2.07 | C1 dec_kernel (186.0) | 126.35 | 178.73 | 0.07 | +0.5% | 1.4% | 6.7% |
| V1 sliding (46) | 22.74 | 10.02 | 2.27 | WV s33/d/f + merge (6.1 + 2.5) | 0.12 | 3.64 | 0.96 | +8.0% | **16.3%** | 14.6% |
| V1 full (16) | 36.11 | 20.99 | 1.72 | pre + wv8 25089 + merge (1.1 + 14.2 + 9.1, busy 17.9) | 4.28 | 8.98 | 0.34 | +4.7% | 10.7% | 8.5% |
| V16 sliding (46) | 29.33 | 17.21 | 1.70 | SL n6/w16 (15.9) | 1.86 | 5.75 | 0.23 | +2.9% | 6.9% | 5.3% |
| V16 full (16) | 204.75 | 160.88 | 1.27 | pre + FA3 h128 (prep 3.0, main 154.8, comb 6.8) + post | 63.39 | 91.11 | 0.08 | +6.9% | **14.6%** | 11.8% |
| V32 sliding (46) | 34.34 | 25.85 | 1.33 | SL n7 (24.6) | 3.72 | 8.00 | 0.13 | +2.5% | 6.1% | 4.4% |
| V32 full (16) | 389.66 | 296.44 | 1.31 | pre + FA3 h128 (prep 3.5, main 288.7, comb 6.6) + post | 126.78 | 178.73 | 0.05 | +6.6% | **14.0%** | 11.7% |

Load speedups: D1 2.32, D16 2.28, D32 2.11, V1 2.04, **V16 1.37, V32 1.32**, score 1.8587. With every shape at its
practical floor the score is 3.13, so the 2.844 leader is consistent with near-floor kernels everywhere. Reaching the
#50 snapshot (2.090) needs about +12.5%.

## 2. Prior art on this sub-problem, and what each mechanism is worth here

### 2.1 Cycles per key (both KV heads, 128 query rows, one SM at 1.98 GHz)

| kernel (measured) | us | keys per SM | cycles per key | effective TB/s |
|---|---|---|---|---|
| C1 decode, full d32 (memory-bound reference) | 186.0 | 19.4K | 19.0 | 3.52 |
| FA3 h128 main, full v32 | 288.7 | 19.4K | 29.5 | 2.27 |
| FA3 h128 main, full v16 | 154.8 | 9.7K | 31.6 | 2.12 |
| WV8 /d, full v16 s33 (R8-1) | ~171 | 9.7K | ~35 | ~1.9 |
| WV8 LOADONLY (ring only), full v16 / v32 | 122 / 234 | | ~24 | ~2.8 |
| **WV9 target** | | | **<= 21** | **>= 3.2** |

A verify kernel that matches decode speed would run full v16/v32 at about 100/192 us, which alone is worth about +12%.

### 2.2 Mechanisms

| # | mechanism | where (prior art) | our evidence | adopt? | worth here |
|---|---|---|---|---|---|
| M1 | Producer warpgroup + consumer warpgroups, `setmaxnreg` 40/232 (non-TMA, 2 MMA WGs) | FA3 `flash_fwd_kernel_sm90.h` L88-89, mainloop `load()` L1028 ff.; XQA (QK WG, PV WG, 4 IO warps, `mha_sm90.cu` L66-104) | WV8 consumers spend 613 of 3115 cycles per tile issuing loads (R8 PROF); CTA-wide `__syncthreads` per tile | **yes** | consumer instructions about 60 -> 26 per key [L] |
| M2 | Page-table ring prefetched >= 2 tiles ahead (FA3 does *not* do this); 4 stages | FA3 loads the page table synchronously per tile with `kStages=2`; FlashInfer FP8 sparse loader prefetches offsets only 1 tile ahead (`mainloop_sparse_load.cuh` L246-330) | FA3 at 2.3 us per tile (about 2 DRAM trips); C1, with page-table entries ahead and private rings, at 3.52 TB/s | **yes, the core fix** | FA3 2.2 TB/s -> target >= 3.3 TB/s |
| M3 | FP8 PV, with V transposed by the producer using LDSM.T x4 + `byte_perm` 0x6420/0x7531 + STSM, and keys permuted to match `permute_Cregs_fp8` (pure register renaming) | FA3 mainloop L806-827, `utils.h` L561-576; FlashInfer `SmemTransposeFP8_64x64`; XQA transposes on the PV WG (L988) | NOVT diagnostic: V conversion costs 28/55 us at fB16/fB32; WV8's FP8PV transpose (8 LDS + 16 PRMT + 8 STS per 32 B) gained nothing | **yes** | most of the 28/55 us; also removes 64 F2FP (V->f16) per key from XU |
| M4 | IntraWGOverlap: QK(k) and PV(k-1) in flight together, softmax(k) under PV(k-1), single S; variant "2S" issues QK(k+1) before softmax(k) | FA3 L1372-1420 (`fwd_step`, `warpgroup_wait<1>`); XQA has it only as a TODO (L851) | PROF: QK + PV issue/wait about 15% of the tile | yes (variant bits) | about 8-12% of tile time [I] |
| M5 | 128-key tiles at M=64 per WG (FA3 hdim-64 FP8 one-WG tile 64x128, `tile_size.h` L52) | FA3 | max shuffles, alpha, O rescale and waits are per tile; we use 64-key tiles | yes (N=128 full; N=64 sliding/B1) | about 3 warp-instr per key |
| M6 | Token-uniform persistent split, computed on device from live lengths (greedy contiguous block ranges per SM, fixed per-split overhead) | FlashMLA `get_decoding_sched_meta.cu` (1-warp kernel); HPC-Ops `assign_task`; FA3 `prepare_varlen_num_blocks` (+3.0-3.5 us node on our board) | WV8 s33 at B16 = 528 CTAs on 264 slots (2 waves + agentic ±7.5% tail); h128 needs a prepare node | yes, in-kernel (one warp scan of <= B lengths; no extra node) | -3..-6% at full v16/v32; removes the prepare node |
| M7 | Split combine: PDL-overlapped merge (FlashMLA, FA3 combine) vs last-CTA merge with self-wrapping `atom.acq_rel.gpu.inc` (XQA L1424-1440) vs DSMEM cluster merge (our SL; ClusterFusion) | as listed | board: prepare + combine + pre + post = 13 us at v16/v32; wv8 merge of 132 partials 9.1 us (overlapped) at full v1 | PDL merge for B >= 2 (atom.inc as A/B); cluster for B1 | -8..-10 us at full v16/v32; -2..-4 us at B1 |
| M8 | Q/K norm, RoPE and new-K/V store in producer (IO) warps; consumers see ready E4M3 Q | XQA IO warps (`mha_sm90.cu` L1246-1300, USE_INPUT_KV + RoPE); FA3 AppendKV/rotary in producer | WV /f (FUSE) -1.8 us at sliding B1, neutral at full B1 (R4-4) | yes (S3) | removes pre-kernel (1.1-1.9 us) and post-kernel (1.6-1.7 us) |
| M9 | P scaled into E4M3 range: FA3 `Max_offset=8` (P <= 256) vs XQA x448 | FA3 `softmax.h` L64-79; XQA L906 | WV8 fp8 variants error 0.0037-0.0098 (bound ~0.116) | FA3's 2^8 (exact descale) | precision, not speed |
| M10 | FA4 exp2 polynomial on the FMA pipe for a fraction of scores | FA4 `ex2_emulation` | WV8: poly-exp **lost** 3-6% (issue-bound) | only if S0 shows XU-bound, as a knob (12.5/25%) | 0..-8% XU [I] |
| M11 | Inter-WG ping-pong scheduler barrier | FA3 `UseSchedulerBarrier` (only FP8 hdim >= 128, L391) | XWG reorder: softmax 1183 -> 989 cycles but PV +429 (R8-4) | knob only | small at hdim 64 (GEMMs about 10% of the tile) |
| M12 | Row sum from the tensor core (ones column in Vt, PV N=72) | (our idea; no source seen) | FADD 68 of 417 consumer SASS [L] | knob (S2) | -4 warp-instr per key; l consistent with the E4M3 P actually used |
| - | FlashMLA seesaw (two WGs share one O; for O too big to hold twice) | FlashMLA 2025-04 doc | our O is 64x64 per WG (32 regs) | no | not needed |
| - | FlashMLA "crossover" (cluster of 2 shares dequantized KV via `st.async`) | FlashMLA 2025-09 doc | we need no dequant (FP8 QK/PV); one CTA already holds both heads | no | - |
| - | XQA geometry with one CTA per KV head, P through smem to a PV WG | XQA L767-1000 | 64 B gathers (2.29 vs 3.69 TB/s, check 1); P via STS + fence + barrier per tile | geometry only | - |
| - | Per-row TMA / XQA page-1 build | XQA `tensorMap.cpp` | WV /t: 2.1x slower (R7) | no | - |
| - | Q in registers (RS QK) | FA3 says no (`MmaQK_is_RS = false`, "register bandwidth is a bottleneck", mainloop L96) | - | knob only (8 regs) | ~0 |

SGLang's own path (baseline.py) is FA3 hdim 64 with one MMA WG (64 x 128 tile, `tile_size.h` L52), 64-byte per-head
gathers, 2 stages, PackGQA forced, plus prepare and combine nodes. That gives 205/390 us at v16/v32. Our h128 view
fixed only the row size (128 B); WV9 also fixes the producer chain and the consumer work.

## 3. The design: WV9

### 3.1 Kernel structure

- `wv9_kernel<N, STAGES, VAR>`, `__launch_bounds__(384, 1)`, 1 CTA per SM, dynamic smem about 211 KB (N=128, 4 stages).
  Grid G = min(#SMs, work chunks): 132 on the H200, taken from device properties at import.
- **WG0, producer (`setmaxnreg.dec` 40; 56 if the Q/RoPE warp needs it):**
  - **P0, loader.** Holds a page-table ring: one coalesced LDG.128 per lane covers a whole 128-key tile's entries,
    loaded 2-4 tiles ahead. At issue time it STS'es them to a 2 x 512 B smem slot, so each row's entry is an LDS
    broadcast (a register-shuffle mapping forces a dynamic local array; the probe spilled until this was changed).
  - P0 issues `cp.async.cg` 16 B for K and V, 4 whole 128-byte rows per LDGSTS (the COAL mapping). It writes no rows for
    new tokens, and zero-fills rows past the segment end with src-size 0 (no other writer exists for those rows). Then
    it issues `cp.async.mbarrier.arrive.noinc` on `landed[s]` (count 32).
  - **P1, transposer and patcher.** Waits `landed[s]`. If the tile holds the request's new tokens, P1:
    - reads k/v from `qkv` (bf16), applies RMSNorm(k) (+ RoPE on sliding layers) and quantizes to E4M3 / k_scale
    - `st.global`s the rows to `cache_loc`, and STS'es the same bytes into the K and Vraw rows
  - Then P1 transposes Vraw (both heads) into `Vt[s]` with LDSM.T + `byte_perm` + STSM (FA3 mapping),
    `fence.proxy.async`, and arrives on `full[s]` (per-thread, count 32).
  - **P2, schedule and Q.** Computes the CTA's segment list from `seq_lens` (section 3.5) into smem. For each segment's
    request it builds the Q tile: bf16 -> RMSNorm (+ RoPE at seq + j, fp64 mod-2pi as now) -> E4M3, written into
    swizzled `Q[slot]` (2 slots). Then `fence.proxy.async` and arrive on `q_full[slot]`.
  - **P3** is a spare (second transposer, head-split, as an A/B knob).
- **WG1/WG2, consumers, KV head h = 0/1 (`setmaxnreg.inc` 232).** Rows are r = token x 8 + group-head, 64 per WG.

### 3.2 Tiles and shared memory (N = 128 keys)

| buffer | layout | bytes |
|---|---|---|
| K[s] | [128 keys][128 B = head0 64 B, head1 64 B], SW128 | 16 KB |
| Vraw[s] | same | 16 KB |
| Vt[s] | 2 heads x [64 dims][128 keys], K-major, SW128 (keys in FA3's permuted order) | 16 KB |
| stages | 4 x 48 KB | 192 KB |
| Q[2] | [64 rows][128 B], SW128 | 16 KB |
| page-table slots, segment list, mbarriers | | < 3 KB |

Descriptors are as proven on the H200 by WV8:
- QK B operand = K + 64h (+32 for the second k32 step); A = Q + 64h (+32).
- PV B operand = Vt_h + 32·ks; A = P registers.

N=64 config for sliding/B1: 24 KB per stage x 6 stages + Q = 162 KB.

### 3.3 Barriers (all per-thread arrivals; R5 found lane-0-only releases racecheck-unclean)

- `landed[s]` (32, noinc) -> `full[s]` (32) -> consumers -> `empty[s]` (256 consumer threads) -> loader refills s.
  The empty arrival comes after `wgmma.wait` of the PV that read Vt[s], so K, Vraw and Vt of stage s are all free.
  The transposer finished Vraw[s] before `full[s]`.
- `q_full[2]` and `q_empty[2]` for per-segment Q tiles. The segment list is written before the first `q_full` arrive,
  so the consumers read it after that wait.

### 3.4 Consumer loop (FA3 IntraWGOverlap, per segment)

```
wait q_full[q]; m = -inf; l = 0; O = 0                       // O: 32 fp32 regs (64x64 per WG)
tile 0: wait full[s0]; fence.proxy.async; QK -> S (2x QGMMA 64x128x32 SS); commit; wait<0>     // peeled (no C7514)
        mask if edge tile; softmax -> P (E4M3 A-fragments, FA3 C-reg permutation), m, l
for tile k = 1..:
   wait full[s_k]; fence.proxy.async                         // consumer has no cp.async in flight: cheap MEMBAR
   wgmma.fence; QK(s_k) -> S; commit                         // overlaps PV(k-1)
   PV(P, Vt[s_{k-1}] head h) -> O (4x QGMMA 64x64x32 RS); commit
   wait<1>                                                   // QK(k) done, PV(k-1) still running
   mask only on edge tiles (window start, new-token causal, segment end; FA3's masked/unmasked step split)
   rowmax(raw S) -> m_new; alpha = ex2(m - m_new); P32 = ex2(S*c - (m_new - 8)); l = l*alpha + rowsum(P32)
   wait<0>; arrive empty[s_{k-1}]
   P = cvt.rn.satfinite.e4m3x2(P32) (2 per F2FP); O *= alpha
tail: PV(last); wait<0>; arrive empty; segment epilogue (3.6); arrive q_empty[q]
```

- `c = sm_scale * 5.473 * k_scale * log2(e)`. v_scale is applied in the epilogue. Q is E4M3 and P is E4M3, both as
  FA3/SGLang do, so the rules hold. The R8 FP8 variants measured error 0.004-0.010 against a bound of about 0.116.
- Variant bits:
  - 2S: QK(k+1) issued right after wait<1>, which costs +64 regs and fits in about 204.
  - Ones-column row sum (PV N=72).
  - Poly-exp fraction.
  - Inter-WG stagger.
  - LAZY rescale.

### 3.5 Scheduler: token-uniform, in-kernel (FlashMLA metadata, no extra launch, nothing cached)

1. Each request has keys [lo_b, n_b + L), with lo_b = window ? max(n_b - (W-1), 0) : 0, so the 8 new tokens are the
   tail.
2. Unit = 64-key chunk: C_b = ceil((n_b + L - lo_b) / 64), with prefix P_b and total U.
3. CTA i takes chunks [floor(iU/G), floor((i+1)U/G)). Its segments are the intersections with each [P_b, P_{b+1}). This
   gives at most 2-3 segments per CTA:
   - full v32: about 150 tiles per CTA, so each request spans about 4 CTAs
   - sliding v32: about 8 chunks per CTA
4. Partial slot of a segment = its global segment index (a pure function of seq_lens, B, G). The merge kernel
   recomputes the same map. Lengths are read fresh on every call; nothing derived from inputs survives the call.
5. Work per CTA differs by at most one 64-key chunk: about 0.7 us of tail, against a measured 7.5% length spread and
   2-wave grids today.

### 3.6 Epilogue and merge

- **B >= 2 (full and sliding):**
  - Per segment, each WG writes normalized O (64 x 64 fp32) and lse = m + log2 l - 8 to the workspace (32 KB per
    segment, about 5 MB at v32).
  - `wv9_merge` (PDL; `griddepcontrol.wait` before any workspace load via `ld.global.cg` asm volatile; gate rows may be
    loaded before the wait, which is SASS-checked per lesson 2) merges <= 6 partials per row and applies
    RMSNorm(o x v_scale) x sigmoid(gate) -> bf16.
  - A/B: XQA's in-kernel last-arriver merge with a self-wrapping `atom.acq_rel.gpu.inc` counter (no reset store, no
    memset node).
- **B1 (S5):** cluster launch (`cudaLaunchKernelEx`, non-portable size allowed, `cudaOccupancyMaxActiveClusters`
  printed as [sl-occ] today). After the last tile: partial to own smem, cluster barrier, CTA r merges rows
  [r·128/NS, (r+1)·128/NS) from all NS CTAs over DSMEM (SL v2's one-round merge).
  - Sliding v1: one cluster of 8/11/16 CTAs covers the request and writes the final bf16 output directly (one launch).
  - Full v1: G=132 with clusters of 2/4, then a PDL merge of 66/33 partials.

### 3.7 Launch, PDL, fallback

- `kernel_fn` = [wv9] -> [wv9_merge (PDL)] for B >= 2, or [wv9-cluster] (+ merge for full v1).
- S1/S2 keep the board's hybrid pre-kernel (q8 + new K/V stored). There WV9 is launched without PDL, so its loads of
  q8 and of the new cache rows are ordered by the stream. S3 removes the pre-kernel.
- WV9 is a separate load_inline extension. Its build failure, or an import-time self-check failure on the H200 (one
  synthetic replay vs the FP32 E4M3-q reference), routes each shape back to the board route: h128 for full v16/v32,
  SL for sliding v16/v32, WV/wv8 for v1 (lesson 6). dp heads, `q_len` > 8 and non-power-of-2 pages always use the
  board route.

### 3.8 Correctness invariants (lessons)

- **No cp.async (not even zero-fill) targets a row that P1 patches.** New-token rows are written only by STS before
  `full[s]`; this is the SL race lesson.
- **Masked rows have finite bytes.** Rows past a segment end are zero-filled, since E4M3 0x7F/0xFF is NaN and 0 x NaN
  would poison PV. K garbage is fine because masking overwrites S.
- **Proxy fences.**
  - P1's STS of Vt and of patched rows is followed by `fence.proxy.async` before its arrive.
  - Consumers fence after `full[s]` for the cp.async-written K. FA3 omits this fence; R7 measured fence costs at about
    3% only when cp.async was in flight in the same thread.
  - Q writes are fenced before `q_full`.
- **Phases.** The parity of a stage = (use count) & 1. The loader waits `empty[s]` with parity ((k/ST) - 1) & 1 for
  k >= ST. The probe compiles this pattern.
- **Spans.**
  - Any B, any L <= 8 (rows j >= L are zero Q rows and are not stored).
  - Page 1/16/64 (`pt[key >> lg] << lg | key & mask`) and any kv_scale.
  - ctx up to 1M: the page-table ring streams, and the segment list is O(B).
  - Sliding windows <= 4096 with per-row lo_j.
- **Test gates.**
  - compute-sanitizer racecheck, synccheck and memcheck with 0 findings on the emulation build.
  - Judge-like replays: kernel_fn captured once, fresh inputs, cold L2, reference check on every replay, >= 100 on the
    B32/B1/ctx-1M shapes.

### 3.9 Per-key budget (one SM, both heads, 1.98 GHz; consumer counts from the probe [L], rates from Table 5 [V])

| resource | per key | cycles | note |
|---|---|---|---|
| DRAM, 256 B at 3.55 TB/s (gather 3.74) | 256 B | **18.9** (17.9) | the target bound |
| XU: MUFU.EX2 (16/clk) | 130 | 8.1 | 128 scores + alpha |
| XU?: F2FP P -> E4M3 (float->16-bit listed at 16 results/clk) | 64 instr / 128 results | 4.0-8.0 | **risk 1**: same pipe as MUFU? per instruction or per result? |
| FMA pipe (FFMA + FADD + FMUL, 128/clk) | about 336 lane-ops | 2.6 | |
| ALU: FMNMX (64/clk on cc 9.0) | 136 lane-ops | 2.1 | |
| issue: consumers 26 + producer 6-9 warp-instr | 32-35 | 8.0-8.8 | WV8 about 15 |
| tensor: QK + PV FP8 (8192 FLOP/clk) | 32768 FLOP | 4.0 | h128 does 2x (zero halves) |
| smem traffic (K/V write, Vt read+write, wgmma reads) | about 768 B | about 6 | |

So the target is about 19-21 cycles per key if XU is about 70-80% busy and overlapped with DRAM, and 24-26 if not.

### 3.10 Predicted times and score (mid, with range)

| shape | board | WV9 mid | range | basis |
|---|---|---|---|---|
| full v32 | 296.4 | **210** | 190-240 | 19.4K keys x 20.5 cycles + about 3 us prologue + merge/tail about 3 us |
| full v16 | 160.9 | **110** | 100-122 | same, half the keys |
| sliding v32 | 25.85 | **12** | 10-15 | 498 keys per SM (about 8 chunks) x 21 cycles + about 3.4 us first landing + merge about 1.5 us |
| sliding v16 | 17.21 | **9** | 7.5-11.5 | 249 keys per SM |
| sliding v1 | 10.02 | **8** | 7-9.5 | one cluster, about 128 keys per CTA, DSMEM merge, no merge kernel |
| full v1 | 20.99 | **13** | 12-16 | 607 keys per SM (about 5 tiles), cluster pre-merge + PDL merge, no pre-kernel |

Score: **2.262 mid** (pessimistic 2.094, optimistic 2.392); loads V1 2.82, V16 2.13, V32 2.00, decode unchanged.

| after stage | changes | score |
|---|---|---|
| S1 sync, static splits | full v16 125, v32 240 | 1.971 (+6.0%) |
| S2 overlap | 115 / 222 | 2.010 (+8.2%) |
| S3 token-uniform + FUSE + merge v2 | 110 / 210 | 2.035 (+9.5%) |
| S4 sliding v16/v32 | 9 / 12 | 2.143 (+15.3%) |
| S5 B1 verify | v1 8 / 13 | 2.262 (+21.7%) |
| S6 (optional) WV9-D for full d1 | 18 -> 12.5 | 2.320 (+24.8%) |

## 4. Staged build plan

Each lab check uses one lab file: `cand_r8_frozen_a.py` byte-identical plus an appended, import-time, sm_90-only lab
that builds `ad_wv9_*` as a separate extension. The lab times on synthetic shapes (ctx 80000, agentic ±7.5%, page 1,
q_len 8, two seeds) with:
- a 512 MB cold-L2 flush before every replay and CUDA-graph replay
- median of 15 for the screen, then 3 x 25 alternating replays for finalists, paired against the board route in the
  same run
- every config self-checked (output error vs the FP32 E4M3-q reference, plus new-K/V error)

Decision rule (as R8): a variant >= 3% under the board route in FINAL on both seeds is frozen for that shape. A frozen
file is the board file plus the WV9 build plus table entries; any WV9 failure routes to the board route.

| stage | build | local (5070 Ti, sm_120) | judge lab A/B | expected |
|---|---|---|---|---|
| **S0+S1** (lab R9-L1, then frozen R9-F1 if it wins) | WV9-sync: producer (P0 loader + page-table ring, P1 transposer), consumers synchronous per tile, N=128, 4 stages. Static per-request splits (grid = splits x B) so `wv8_merge` is reused. q8 and new K/V from the board's pre-kernel. Sliding masks as in WV. | WV9_EMU (QGMMA -> mma.sync m16n8k32 e4m3 over the same swizzled smem, as WV8's `emu_qk`/`emu_pv8`; setmaxnreg compiled out): 16 tests + scored + nearby, eager + graph replays with fresh inputs; racecheck/synccheck/memcheck 0. sm_90a: ptxas 0 spills, no C7514, QGMMA in SASS. | (a) **XU microbench** (risk 1). (b) **LOADONLY** at fB16/fB32 with loader warps {1,2} x stages {3,4,5} x page-table-ahead {2,4}, GB/s vs C1 decode on the same cache (risk 2). (c) WV9-sync vs h128 at full v16/v32, splits {~132/B, 2x}. (d) WV9-sync at sliding v16/v32 vs SL. (e) PROF (clock64 phase sums per WG) + DIAG NOEXP/NOCVT. | full v16 ~125, v32 ~240 (+6%) |
| **S2** (lab R9-L2) | Overlap bits: IntraWGOverlap, 2S, ones-column row sum, poly-exp {0, 12.5, 25%} (only if S0 says XU-bound), inter-WG stagger, LAZY | same emulation suite per bit; register check (2S <= 232, 0 spills) | all bits x full v16/v32 + sliding v16/v32; PROF per bit | 115 / 222 (+2.2%) |
| **S3** (lab R9-L3, then frozen R9-F2) | Persistent token-uniform scheduler (3.5); FUSE prologue in P1/P2 (pre-kernel gone); `wv9_merge` v2 (variable segments, PDL) vs in-kernel atom.inc last-arriver merge | emulation + stress: B {1..40}, lengths mixed/agentic/fixed, ctx 1..1M, page 1/16/64, kv_scale 1/64, edges; PDL SASS check (no workspace load before ACQBULK) | full v16/v32 + nearby (B 8/24/40, ctx 40K/120K) vs board; merge variants | 110 / 210 (+1.3%) |
| **S4** (lab R9-L4, frozen with S5) | N=64 instantiation, sliding windows + RoPE in FUSE, token-uniform | emulation on all sliding verify tests (edges, window edges, kv_scale) | sliding v16/v32: WV9 (N 64/128, stages 4/6) vs SL n6/w16, n7 | 9 / 12 (+5.3%) |
| **S5** (lab R9-L5, then frozen R9-F3) | Cluster epilogue: sliding v1 (one cluster, direct output), full v1 (cluster 1/2/4 pre-merge + PDL merge) | emulation with portable clusters <= 8 (the 5070 Ti has no non-portable clusters) | sliding v1 vs WV s33/d/f; full v1 vs wv8 25089; cluster sizes; [sl-occ] | v1 8 / 13 (+5.5%) |
| S6 (optional) | WV9-D: same producer, mma.sync decode consumer (M=16), cluster epilogue | emulation | full d1 vs SL-full n2/c132 | d1 full 12.5 (+2.6%) |

Budget: 5 lab checks + 3 frozen checks = 8 (the S1 and S4 freezes can ride on the next stage's frozen check). One
check in flight at a time, with the hypothesis written in NOTES.md before launch.

**Rental (ncu via `h200/ncu.sh`; clocks locked with `-lgc 1980`, `--clock-control none`):**
1. FA3 h128 at fB32 (board): confirm the producer page-table/landing stall (WG0 long_scoreboard) and consumer XU duty.
   This validates the M2 diagnosis without a check.
2. WV9 (S1/S2 builds):
   - `sm__inst_executed_pipe_xu` and `sm__pipe_*_cycles_active`
   - `smsp__average_warp_latency_issue_stalled_{math_pipe_throttle,long_scoreboard,barrier,mio_throttle}` per role
   - `dram__throughput`
   - `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}` (transposer)

## 5. The three riskiest assumptions and the cheapest test for each

1. **XU budget.** The softmax mix of MUFU.EX2 and F2FP (f32 -> E4M3x2) must cost at most about 13 cycles per key per SM.
   That holds if F2FP either runs at >= 16 instructions/clk (32 results) or uses a different pipe than MUFU.
   - Table 5 lists float -> half/bf16 at 16 results/clk/SM on cc 9.0, and FlashMLA's FP8 analysis uses that rate.
   - If F2FP shares MUFU's 16/clk at 2 results per instruction, XU = 16 cycles per key against 19 of memory, and WV9
     needs about 85% XU duty. A realistic 70-78% gives full v32 about 230-245 us instead of about 210, and a score of
     about 2.20 instead of 2.26.
   - **Cheapest test:** one microbenchmark in the S0/S1 lab check, with no ncu needed. Each case runs 132·k CTAs x 8 warps
     in an unrolled loop of independent ops, measured with clock64 and globaltimer:
     - (a) `ex2.approx.ftz.f32` alone
     - (b) `cvt.rn.satfinite.e4m3x2.f32` alone
     - (c) the 2:1 softmax interleave
     - (d) `cvt.rn.f16x2.e4m3x2`
   - Decision: if (c) costs > 13 cycles per key equivalent, S2 enables the poly-exp fraction and the ones-column row
     sum, and the plan uses the pessimistic column.
2. **Producer gather rate.** One loader warp per SM (1 CTA/SM, page-table ring, 4 x 32 KB stages, arrive.noinc
   completion) must sustain >= 3.4 TB/s on page-1 128-byte gathers.
   - Evidence both ways: C1 decode reaches 3.52 TB/s (2 CTAs/SM, 4 warps with private rings); WV8's ring alone reached
     2.86 (CTA barrier, 2-wave grid); FA3 reaches 2.2.
   - **Cheapest test:** the WV9 LOADONLY variant in the same lab check (consumers only wait and release) at fB16/fB32,
     sweeping loader warps {1, 2}, stages {3, 4, 5} and page-table-ahead {2, 4}, with C1 decode on the same cache as
     the yardstick. Go if >= 3.3 TB/s.
   - If below: split K and V loads over P0/P3 and drop to N=64 x 6 stages. Rental ncu `lg_throttle`/`mio_throttle` on P0
     decides further.
3. **Overlap efficiency.** With only 2 consumer warpgroups per SM (WV8 had 4 at 2 CTAs/SM), FA3's IntraWGOverlap plus
   desynchronized per-WG mbarriers must turn sum-of-phases into max-of-phases: per-key cost <= 21 cycles (XU duty >= 75%).
   - FA3 h128's consumers sit at about 55% XU because its producer starves them; WV8's lockstep phases also sat at about
     55%.
   - If WV9-overlap stays >= 26 cycles per key, the full v16/v32 gain shrinks to about 12% (v32 about 255) and S4/S5
     carry the plan.
   - **Cheapest test:** the S1/S2 lab PROF phase sums (wait-full, QK, softmax, PV, wait-PV per WG) and DIAG
     NOEXP/NOCVT deltas give cycles per key and the dominating phase on the judge. On the rental, ncu XU pipe % and
     stall mix confirm it.
   - Register feasibility, the other half of this risk, is already settled [L]: 140/232 regs with one S buffer, room
     for 2S, 0 spills, no C7514.

## 6. Parked or rejected (with reason)

- **f16 S accumulators with ex2.f16x2:**
  - It saves no MUFU work: `ex2.approx.f16x2` lowers to 2 MUFU.EX2.F16 on sm_90a ([V-sass], attention_opus.md).
  - It also lowers the S precision below FA3's fp32, which is the integrity line.
- **Integer-pipe E4M3 packing or direct exp-to-E4M3 code:** these are approximate-exp tricks with possible review risk.
  Only consider them if risk 1 materializes and poly-exp is insufficient.
- **L2 persistence or prefetch to survive the flush:** this is gaming; also measured useless (MoE/decode_layer labs).
- **Patching FA3:** it is an in-image binary. WV9 is the replacement.
- **The FlashInfer plan wrappers and XQA builds:** not callable (host plan; page >= 16).

## 7. Files

- `problems/attention_decode/DESIGN_r9_prior-art.md` (this file)
- `problems/attention_decode/r9_prior_art/wv9_probe_sm90a.cu`: the sm_90a SASS/register probe (build line and results in
  its header; not functional)
- `problems/attention_decode/r9_prior_art/score_r9.py`: the per-shape table, gap shares and stage predictions
- Prior-art copies (read-only, untrusted): /tmp/opus_attention_src/{fa3,fi}, /tmp/r9pa_flashmla/src. Best Practices
  Table 5 snapshot: /tmp/r9pa_cudadoc/bp.html
