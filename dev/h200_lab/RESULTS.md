# H200 lab results (append-only)

**ORCHESTRATOR 20:25 UTC — JUDGE THROUGHPUT (read before launching any check):** our whole team gets ONE judge slot every ~12 min (≈4.6 jobs/hour for all tracks together), strictly first-come-first-served by creation time, no cancel. ~26 of our jobs are queued now, so a check launched now starts around 02:00 UTC — after your stage deadlines — and every extra check also delays tomorrow's first results. From now on: launch a new check only if it is (a) the final verification of the exact frozen file you will propose for submission, or (b) one decisive experiment you cannot answer locally; at most ONE new check per track until the queue drains. Prefer folding experiments into checks you were going to run anyway. Record every pending job in NOTES.md so a later round can collect results; do not sit polling for hours — implement locally meanwhile, and return on time with pending job ids listed.**


Format: `## <date> <job> on <host problem>: <modules>` then compact numbers and what each decides for which track.
Only judge-H200 numbers go here (local 5070 Ti numbers only as labelled sanity).


## ab35bbb3a21f4c9d — lab-only check 1 (host prefill starter), 2026-10-23 16:51 UTC (recorded by orchestrator; lab agent was stopped by a session limit)
Raw lines: dev/h200_lab/profiles/lab_check1.ab35bbb3a21f4c9d.log (grep LAB).
- **Env:** H200, 132 SMs, **L2 60 MB**, smem opt-in 227 KB, clocks locked SM 1980 / mem 3201 MHz, drv 580.159.03. Libs: flashinfer 0.7.0.post1 (mm_bf16, bmm_bf16, tinygemm_bf16, mm_fp8, mm_bf16_fp4), deep_gemm 0.2.1.post1+muse (bf16_gemm_nn/nt/tn/tt, bf16_m_grouped_gemm_nt_masked, bf16_mega_moe, cublaslt_*, fp4 ops), sgl_kernel 0.4.9, hpc, cuda.bindings 13.4.3, cuda.core 1.2.1, pynvml, CUTLASS DSL 4.8.0 (cute), tilelang 0.1.12, Triton gdc (PDL) yes, torch _grouped_mm/_scaled_mm/_scaled_grouped_mm, nvcc present. cupti-python: no.
- **Hardware counters: NOT available** (RmProfilingAdminOnly=1, euid 65534, no CAP_SYS_ADMIN/PERFMON; torch.profiler metrics deprecated/none). → Infer from timings; ncu needs the rented H200.
- **Graph costs:** 512 MB flush 126 µs (4.24 TB/s). Empty graph 4.8 µs; 1 tiny Triton kernel cold 4.3 µs event time (kernel span 0.67 µs). Chain of N tiny kernels: **~0.96 µs per extra node** (g1), 1.17 (g132); with PDL 0.87–0.88 (g1), **0.63 µs/node at g132 with early trigger**.
- **PDL overlap** (kernels with real work, not filling the GPU): extra kernel costs 10.4 µs plain vs **1.2 µs (grid 66) / 1.8 (132) / 4.5 (264) with PDL** → PDL lets partial-grid kernels overlap almost entirely.
- **memset node vs zero_/fill_ kernel:** identical (4.9 µs at 4 KB, 18.9 µs at 64 MB).
- **Fork/join in a graph:** −1.2 µs for 4 tiny kernels; −11.6 µs when 4 kernels of 66–132 CTAs overlap on 2 streams.
- **DRAM read (Triton, cold L2, 256 MB):** 132 CTAs × 16 KB in flight = 2.0–2.8 TB/s only; **≥264 CTAs (or ≥32 KB in flight/SM) needed for 4.2–4.4 TB/s**; one-shot best 4.46 TB/s. torch copy_ 4.33 TB/s (r+w), bf16 sum 3.75 TB/s.
- **Size ramp (grid 264, cold):** 4 MB 2.54 µs (1.65 TB/s), 8 MB 3.50, 16 MB 5.60 (3.0), 32 MB 9.6 (3.5), 64 MB 17.0 (3.9), 128 MB 32.2 (4.2). Warm-L2 read: 32 MB 6.4 TB/s.

## ca88fb481a864e6f — bf16 round-2 cand_libs.py (in-prepare library + icache battery), 1.196× [1.178, 1.214] (recorded by orchestrator)
Raw: dev/r2/profiles/cand_libs.ca88fb481a864e6f.log. Times are graph event µs incl. ~4.3 µs base (compare columns, not absolutes).
- **Instruction fetch is real:** straight-line probe kernel 8 KB SASS ≈ +0 µs, 32 KB ≈ +2 µs, **128 KB ≈ +31 µs first launch** (+11–13 µs second launch in the same graph). → keep hot kernels small; wstream's size is a prime suspect for its ~3 µs fixed overhead; big mega-kernels (MoE, decode_layer) should check their SASS size.
- **flashinfer tinygemm_bf16 (tinygemm2) wins unpooler-1024 m1/m8:** 9.28 vs incumbent 10.53/10.37 (−1.1–1.25 µs); loses badly at m ≥ 16 and on other layers. pooler m1/m8: 23.46/23.17 vs 23.52/23.65 (tie).
- cuBLAS variants: cubt (transposed weight) wins qkv16 (17.86 vs 17.79 inc ~tie), unpooler16/32 (21.63/21.82 vs 22.72/22.43, −1 µs), unpooler64 22.11 vs 22.40; addmm wins poo32 (23.58 vs 24.19). cuBLASLt (flashinfer mm_bf16 cublaslt) lt#k: qkv128 20.16 vs 20.61; poo256 ltb 32.35 / cudnn 32.00 vs 32.83.
- deep_gemm bf16_gemm_nt: no wins (≈ incumbent or worse) at m 64–256. SGLang router_gemm (rg): slower than incumbent (14.05/16.64 vs 10.43).

## 592f4a002163407b — compression lab check 1 (host prefill starter + dev/compress/lab_exp.py, Triton decode-in-kernel), 2026-10-23 19:2x UTC
Raw: dev/compress/profiles/cz_check1.592f4a002163407b.log (grep LAB). Host prefill tests passed. Lab 67 s. Times = graph event us incl. ~5 us base (empty_us 5.06).
- **H200 bit-exact decode:** True for qkv/o/pooler/unpooler (synthetic weights, generator math), inline-PTX and pure-Triton decoders, BK 256/128; probe rows on exception columns exact; GEMM rel err = incumbent's (1.6e-3).
- **Triton compressed GEMM (12-bit planes, escape code + fused/separate COO patch) loses everywhere** vs the incumbent (frozen TUNED, same run): best-of-sweep comp - inc = pooler m1/8/16/32 +8.9/+9.3/+3.9/+12.9 us, qkv +10.3/+10.4/+10.8/+12.8, unpooler(1024) m1/8 +2.1/+1.8, unpooler(8192) m16/32 +10.7/+15.1, o +2.9/+3.2/+3.3/+4.2.
- Cost split (cz_decode, incumbent tiling): pooler m1 inc 22.8 | 2-prmt pseudo-decode, no patch 25.4 | exact decode no patch 27.0 | + fused patch 33.3 | + separate patch kernel 29.9 | pure-Triton decode 47.0. So the Triton structure itself (uint8 planes -> regs -> STS -> LDSM -> wgmma, serialized wgmma waits) is already slower than bf16 before any decode; the fused tl.dot patch adds ~6 us.
- **Decision (compression track):** the Triton decode-in-kernel route is dead on the H200. Next: Marlin-style CUDA kernel (fragment-ordered planes, LDG straight to mma.sync A registers, no smem for W; dev/compress/czk.cu) in lab check 2.

## 126c2749871c45e4 — bf16 r2 check A (cand_r2a.py: lean CUDA split-K "lsk" sweep), 1.275× [1.256, 1.294] (bf16_r2 agent)
Raw: dev/r2/profiles/cand_r2a.126c2749871c45e4.log. ev µs incl. ~5.06 empty graph.
- **A lean register-direct kernel removes most of the split-K/fixed overhead:** lsk = W prepacked in mma.m16n8k16 A-fragment order
  and x read in natural layout, both global->registers (ld.global.nc v4, no smem ring, no producer warp), 8 K-split warps per CTA,
  optional cluster split-K reduced over DSMEM; 10-20 KB SASS. Net (1 launch, minus empty): o1 4.61 vs Triton 4.86; qkv1 10.40 vs
  12.10; unp-1024 m1 3.65 vs 4.96; router m1 4.00 vs 5.12 (no fill kernel). 2nd launch on another cold weight (+coldW): lsk adds
  1.5-1.9 µs less than Triton -> confirms the fixed cost is per-kernel latency/structure, not bandwidth.
- Judge per shape: qkv m1/8/16 −1.7/−2.3/−1.2 µs, pooler m1/8/16 −2.0/−2.2/−0.9, unp-1024 m1/8 −2.1/−1.4, router m1..32 −0.6..−1.1,
  o1 −0.4. lsk with NB=4 tokens-per-fragment and only 16 W rows per warp loses at m=32 (x traffic 2x W).
- Decides: any track with skinny (m<=32) weight-streaming GEMMs should try register-direct fragments + DSMEM split-K before smem rings.

## 6139a01c36284bd0 — bf16 r2 check B (cand_r2b.py: Triton TMA-descriptor GEMM sweep, all 35 shapes), 1.221× [1.202, 1.239]
Raw: dev/r2/profiles/cand_r2b.6139a01c36284bd0.log.
- Triton 3.8 TMA + tl.dot (wgmma) never beats cuBLAS on BF16 m>=128 (qkv128 23.5 vs 20.0; poo256 38.1 vs 33.0; o/unp lose 0.5-5 µs).
- It wins the FP32-hi/lo router at every m (atomic split-K): m256 13.09 vs 14.40, m128 11.62 vs 12.48; and o m8/16/32 (K=1024,
  swap-AB 16/32 x 64 x 256, split 1) by 0.3-0.4 µs.

## 537aa7593d2d4c14 — decode_layer round-2 check A (cand_r2a.py, in-prepare layer sweep), 1.461x [1.439, 1.483], 2026-10-23 19:52 UTC
Raw: problems/decode_layer/profiles/cand_r2a.537aa7593d2d4c14.log. Whole-layer graph us incl. ~4.6 us base, synthetic ctx 80K, cold L2.
- **Side-stream L2 prefetch (cp.async.bulk.prefetch.L2 kernel on a forked stream) of the next GEMMs' weights (o 16.8 MB + 0-50% of the 67 MB pooler) issued during latency-bound attention LOSES on every shape: +2..+6 us** (T1 sliding 95.0 -> 97.7..98.9; T128 306.5 -> 309..312). Prefetching the unpooler slice / selected experts' W2 during the MoE: -0.5..-4 us in-sweep, not confirmed by the judge. -> Weight prefetch into L2 from a separate kernel is not a free win on the H200; don't plan on it.
- C1 (attention track's CUDA decode kernel) in-layer: full B16 288.8 vs Triton K1 341.0, full B32 376.9 vs 481.0 (judge: d16 full 309 -> 258 us, d32 full 497 -> 384 us).
- Stage attribution (prefix graphs) per shape: T1 sliding qkv 12.3 (+4.6 base) / attention 10.5 / o 6.3 / boundary 4.7 / pooler+router 24.9 / experts 20.5 / unpooler 7.2 / ffn boundary 3.6 us.

## f9f17633f8aa4c82 — moe_w4a16 C4 (cand_r2a_lab.py: L2-prefetch knob sweep + LAB warmcold), 1.548× [1.525, 1.572]
Raw: problems/moe_w4a16/profiles/cand_r2a_lab.f9f17633f8aa4c82.log.
- **warmcold** (our K1/K2 on 1-2 experts, n tokens each; graph event us incl. ~5 us fixed; cold = 512 MB flush before each replay,
  warm = no flush): e1 n1 K1 17.4/16.3 K2 16.3/14.3 | e1 n8 20.3/18.0, 18.8/14.5 | e1 n32 38.8/34.0, 33.4/29.6 | e1 n128 63.1/56.9,
  56.2/53.9 | e2 n1 24.1/22.2, 18.1/16.4 | e2 n32 58.3/53.7, 34.5/31.1 | e2 n128 107.8/102.6, 60.9/55.2. Weights in L2 only help 5-10%:
  the mma.sync W4A16 GEMV-style kernels are in-SM bound (issue / dependency latency / instruction fetch), not DRAM-latency bound.
- **L2 prefetch is harmful here:** prefetch.global.L2 per lane or cp.async.bulk.prefetch.L2 of the warp's own next 1-8 k256 weight
  slices (2.3 KB each) costs +3-13% per kernel at every bs; createpolicy evict_first loads neutral (±1%); bulk-prefetching the next
  GEMM's weights (8-48 MB) into L2 during the first GEMM is neutral at best (16 MB after the last task) and up to +10% worse.

## b1c44eac8f354d78 on muse_attention_decode (cand_r2a.py, in-import sweep), 1.550x [1.527, 1.573] (attention_decode round 2)
- **FA3 hdim-128 view for GQA with 2 kv heads x 64 dims ("h128"):** view the FP8 cache [pages, page, 2, 64] as
  [pages, page, 1, 128] and give FA3 a block-diagonal q ([q,0] / [0,q], FP8 zeros exact), so FA3 gathers each
  token's 128 B K/V row once for all 16 q heads. Full-layer verify (L=8, ctx 80K): B16 165 us vs 203 (64-dim FA3),
  B32 300 vs 387 (FA3 main kernel 285 us = 2.2 TB/s). Loses at batch 1 (40.6 vs 35.0) and on sliding windows
  (30.6 vs 24.3 at B1). FA3's own split heuristic (num_splits=0) is within 0.5% of the best explicit value.
  Relevant for decode_layer if it uses FA3 for verify.
- **mma.sync f16 verify kernel (C1 vf, M=128 rows per CTA, fp8->f16 tile conversion):** issue-bound, 1.5x slower
  than FA3 at B16/B32 full (306 / 581 us). On sm_90 mma.sync cannot compete with FA3's wgmma for M=128.
- Gather ceiling (Triton, 128 B rows via page table, cold L2): 3.74 TB/s (reconfirms check 2).

## f7b0ecd921844a40 — prefill_layer round-2 check A (cand_r2b.py, in-prepare MoE sweep + judge-like replay guards), 1.009× [0.994, 1.025]
Raw: problems/prefill_layer/profiles/cand_r2b.f7b0ecd921844a40.log. Graph-replay µs, cold L2, synthetic routing skewed like the judge's (1.8 local routes/token, top expert ~95% of tokens).
- **Intra-kernel race found by H200-only replay failures** (~1 in 3 replays wrong, sm_120 never): a single-CTA Triton kernel that `tl.load`s a small vector and then `tl.store`s to the same addresses races, because small tensors are replicated across warps and the owning warp's store can land before the other warps' loads. Decides (all tracks): never load-then-overwrite the same global buffer inside one Triton kernel without a barrier; reset counters with a memset node instead. Confirmed locally by forcing a wider window: the racy kernel at 16 warps fails 1144/1500 stress runs on sm_120, the fixed one 0/1500 (problems/prefill_layer/tests/test_align_race.py).
- MoE alone at T=16384: Marlin 11.6 ms vs dequant-scratch (touched experts only, 0.44 ms) + Triton bf16 grouped GEMMs (GEMM1 128x128x64 w8 s4 GM8 3.0 ms ≈ 660 TF, GEMM2 1.47 ms) = 5.1 ms; torch._grouped_mm on the same scratch 5.7 ms. T=3012: 1.37 vs Marlin 2.17 ms. T=753: Marlin 0.64 wins (deq 0.68).
- Dequant NVFP4 -> bf16 scratch, all 32 experts (0.9 GB read + 3.2 GB write): 1.26 ms with (32 rows x 256 K, 4 warps) programs vs 1.52 ms at (64x128) ≈ 3.3 TB/s.

## 18233e6caa944fd3 — compression lab check 2 (host prefill starter + dev/compress/lab_cz2.py, CUDA czk via NVRTC), ran 21:35 UTC
Raw: dev/compress/profiles/cz_check2.18233e6caa944fd3.log (grep LAB). Host passed; lab 21 s; empty graph 4.59 us. Event us, same run, re-timed winners.
- **NVRTC works on the judge** (cuda.bindings 13.4.3 nvrtc + cuModuleLoadData, 3.8 s for 29 kernels, no nvcc / torch headers) -> a cheap way to ship CUDA in a lab check.
- **Decode is free on the H200:** decode-only stream of 50 MB of planes (no MMA): raw 12.5 us = 4.01 TB/s, exact 6-op decode 13.0 us = 3.88 TB/s (2.6 T weights/s). In-GEMM: exact decode vs 2-prmt pseudo-decode +0.1-0.4 us; exception patch (0.01-0.014 %) +0.1-0.5 us. H200 bit-exact decode True.
- **But czk loses to the incumbent:** comp - inc = pooler m1/8/16/32 -0.16/-0.21/+3.6/+5.6 us; qkv +1.0/+1.4/+3.1/+8.6; unpooler(1024) m1/8 +0.4/+1.0, (8192) m16/32 +4.5/+7.2; o +1.3/+1.6/+2.3/+3.7. Near m (2/4/12/24) same picture.
- **Cause = kernel structure, not compression:** the same czk on plain bf16 (fragment order) is +2.7 (pooler m1) to +11 us (qkv m32) slower than the incumbent; compressed vs plain at the same config saves 0.4-3.7 us. Cost grows with m (MT=4 at m=32 is worst), W prefetch depth U 4 vs 8 does not help -> suspected limiter: x fragments loaded only 1 step ahead from L1/L2 (exposed L2 latency under DRAM load) + MT=4 register pressure. Incumbent Triton keeps x in its cp.async pipeline.
- Projection (dev/compress/project2.py, dispatch comp only where it wins): bf16_proj 1.1890 -> 1.1905.
- **Decision (compression track):** a compressed kernel must first match the incumbent's byte-streaming efficiency on plain bf16; the format/decode side is solved (free). Next: x through the deep pipeline (smem per CTA), measured in checks 3/4 only partially (they still prefetch x 1 step ahead).

## (pending) compression lab checks 3-4: 17e88335f9404a0c (cz_check3.py), 64125780b6e9408d (cz_check4.py)
Host prefill starter + dev/compress/lab_cz2.py (CUDA czk.cu, built on the GPU with NVRTC; Marlin-style fragment-ordered
12-bit planes, LDG/cp.async straight to mma.sync). Queued 19:18 / 19:52 / 20:26 UTC; team queue 30 deep and not moving
at 20:56 UTC. Fetch: `okc status <job> --json`, then `python dev/compress/project2.py <log>` for the projected geo-mean.

## b157635cb08b4108 — bf16 r2 check C (cand_r2c.py), 1.279× [1.260, 1.298]
Raw: dev/r2/profiles/cand_r2c.b157635cb08b4108.log.
- **One-kernel Triton split-K with a one-round-trip reduce** (partials to per-split slots; the CTA that completes the tile's k-block
  count sums all slots with independent static_range loads, fixed order; no memset): qkv m32 split 3: 16.83 vs 18.24 µs ev for the
  classic last-arriver loop (judge 12.94 vs 13.94). The reduce loop's dependent loads were the split-K tail.
- **Self-resetting atomic workspace (atomics into a zeroed ws, last CTA copies the tile out and re-zeroes it) is SLOWER than
  atomics into a fresh output + a fill kernel** at router m64/128/256 (+0.8..1.0 µs): an extra acq_rel counter atomic + reload +
  re-zero on the critical tail costs more than one ~1 µs fill node. Don't use it to "save" a memset.
- lsk (register-direct fragments) with more CTA rows at m>=64 re-reads W from L2 per row: 2-4x slower than cuBLAS. Not a path for m>=64.

## c59ef1f562db4cb5 — moe_w4a16 C5 (cand_r3a_lab.py: fused-combine option + LAB smscale, xloc), 1.547× [1.524, 1.571]
Raw: problems/moe_w4a16/profiles/cand_r3a_lab.c59ef1f562db4cb5.log.
- **smscale** (our K1/K2 with the grid cut to N SMs; graph us incl. ~5 us fixed): bs8 K1 132:60.6 99:70.6 66:78.0 33:111.9;
  bs32 K1 98.5/119.1/133.9/206.8; bs256 K1 210.1/243.9/306.8/532.3 (K2 similar). Fits t = a + b/N with a ≈ bytes/4.3-4.6 TB/s:
  DRAM time and SM time add (no overlap). With 33 SMs each SM sustains ~3.4 warp-IPC; with 132 SMs only ~1.6. A kernel whose
  per-warp prefetch is shallow (≈2.3-4.6 KB/warp, 16-24 warps/SM) stalls once the memory system is loaded. Relevant to any
  register-prefetch GEMV (bf16_proj, decode_layer).
- **xloc**: 8 experts x 8 tokens, same 8 tokens for every expert (x in L1) K1 59.8 / K2 48.7 vs a distinct 8-token group per
  expert (x from L2) K1 67.5 / K2 50.5 us.
- **Last-arriver combine folded into the GEMM** (per-CTA end-of-tasks arrival counters; the last CTA combines): far slower
  (bs8 93->109 us, bs128 295->485) — the last-finishing CTA serialises most tokens' combines. Per-task fences instead stall on
  the in-flight weight loads (local). Keep a separate PDL combine kernel.

## 3038c0ad14e14285 — decode_layer round-2 check A2 (cand_r2m.py: MoE track R2 kernels in-layer + knob sweep), 1.450x [1.429, 1.472], 2026-10-23 21:21 UTC
Raw: problems/decode_layer/profiles/cand_r2m.3038c0ad14e14285.log. Whole-layer graph us incl. ~4.9 us base.
- In-layer MoE R2 knobs (same kernels as the MoE track's C4): own-weight L2 prefetch pf2/pf4 (bulk or per-line) + evict_first: +3..+5 us at T1/T8, +11 at T16, +20..+29 at T32, +33..+40 at T128, +56..+68 at T256. evict_first alone and K1->W2 L2 prefetch (16 MB at K1 start / 32 MB at its last task): within +-3 us. Confirms the MoE track: expert GEMMs are issue-bound; L2 weight prefetch does not pay.
- **The judge draws the router weights per run** (router seed picked for a target expert load), so a sweep's synthetic inputs route differently from run to run: A vs A2 on identical synthetic inputs, T32 sliding layer 160 vs 217 us. In-sweep numbers are only comparable within one check; tune MoE-sensitive knobs per run or on judge-like loads.

## bf16 r5 checks 882df745 / 29b06066 / daadb73d / d57f8bfd (wg: TMA/bulk ring + wgmma swap-AB + split-K; sweeps adopted nothing; 1.282-1.288x) + frozen r3f1 b5810d1e 1.277x [1.258, 1.296]
Raw: dev/r5/profiles/cand_r5{a,b,c,d}.*.log (grep "^WG"), notes h200/notes/bf16_r5_round5.md.
- **Hand-written wgmma (m64nNk16, SS descriptors, 128B swizzle) is correct on the judge** (load_inline sm_90a, 18-25 s build
  for ~24 template variants) but a swap-AB split-K GEMM built on it loses to cuBLAS at m128/256 (qkv128 20.5 vs 19.7,
  poo128 27.3 vs 26.2, qkv256 27.2 vs 22.5 ev us), to lsk at m<=32 (+0.7..2.5 us) and to the Triton TMA router (+1.5..4.5).
- **Prepacked weights + 1-D cp.async.bulk beat 2-D TMA tiles of a row-major weight by 0.6-1.4 us** at the same tiling
  (contiguous 8 KB blocks vs 64-128 rows x 128 B segments 8-16 KB apart).
- **Split-K across CTAs has a large fixed cost on this design:** null-mode probes (no loads/MMA) S16 +2.2..2.7 us, S6 at
  BM128 +4.5 us over S1. Staging all slot loads in flight made it worse (+1.2..1.8); a cluster/DSMEM reduce was no better
  (clusters >= 4 at 1 CTA/SM co-schedule badly). Scattered 2-byte BF16 epilogue stores cost ~0.5-1 us per 0.6 MB output.
- One consumer warpgroup with BM 64 beat two warpgroups with BM 128 everywhere (and 1 WG x 2 row blocks).
- compute-sanitizer racecheck flags WAR hazards for a lane-0-only mbarrier release after __syncwarp when the stage is
  refilled by cp.async.bulk; per-thread arrivals (count 128 x warpgroups) are clean and cost nothing measurable.

## 2026-10-25 41c942ba86d041fe / 67d1cefb8e754528 / ff0698abd61f4c26 on muse_attention_decode: r10 labs (WV9 merge / TU / sliding / pre-kernel)
Raw: problems/attention_decode/r10/profiles/cand_r10_lab{3,4,5}.*.log (grep LAB10). Every replay reference-checked, fresh
inputs each replay, cold L2; 0 bad in ~4,500 replays. us incl. ~4.5 graph overhead; ratio = route / variant, paired.
- **A split-merge kernel's grid can be the tail:** WV9's wv_merge (one 256-thread CTA per output row, 80 regs + 11 KB
  smem -> 3/SM; the main kernel holds the whole register file so none can wait early) ran 5 / 10 waves after the main
  kernel at B16 / B32 L8 (~11 / ~20 us). One warp per row (merge_t, B*L*2 CTAs, one wave): x1.08-1.09 end to end; the
  main kernel alone is only 1-2% under it. Decides: any track with a split-K / split-KV merge sized per row should
  check its wave count after the main kernel (decode o9i uses the same WV9 + wv_merge).
- ptxas holds a 256-thread kernel at 32 registers (full occupancy) and defers loads behind dependent math unless
  `__launch_bounds__(256, 2)`: then all partial loads issue back to back.
- Static per-request splits (s = 128 / B) lose to FA3's oversubscribed grid when lengths are mixed (longest = 4 x ctx):
  x0.73-0.83 vs h128; token-uniform splits (TU, 132 CTAs over the batch's tiles) 1.9-2.8x faster than static there and
  x1.02-1.05 on agentic lengths.
- Triton RoPE prologue: a permuted second load (d ^ 1) + late scalar loads cost ~1.8 us at B32 L8 (cold L2); loading
  every scalar first and splitting the loaded rows into (even, odd) pairs gives bit-identical output (sliding pre-kernel
  9.6 -> 7.8 us incl. graph).

## prefill_layer round 10 (63d449a6 / 57835ac5 / 06a520c9 / 26d29a6d, 2026-10-25 03:54-04:36 UTC): "ckw" RS-wgmma decode-once NVFP4 expert GEMMs
Raw: problems/prefill_layer/r10/profiles/*.log (grep LAB). Kernel: problems/prefill_layer/r10/ckw_block.py.
- **RS-wgmma fed straight from the fx NVFP4 decode is correct on the H200**: a warp's 16-row slice of the
  wgmma.m64nNk16 A register fragment is exactly the mma.sync m16n8k16 A layout, so register-decoded W4 fragments
  (dequant + hmul2 by the E4M3 scale) go into wgmma RS with tokens as N (16..256) from a 128B-swizzled K-major smem
  tile (descriptor as bf16 r5). Self-test / diag rel 2.9e-3 uniform over warps and token%8.
- **Taking ALL experts of a T=753 prefill through it (no BF16 dequant scratch, no quack, no fx) wins**: MoE alone
  445/515 us vs 509/635 (fx cold + dequant + quack hot), in-layer 1x753 -8..-12%; judge t1 sliding 1.20-1.30 ->
  1.38-1.41x; exact-file check 1.484x (prefill board 1.393). At T=3012 all-experts loses (hot experts need many
  128-token passes); experts <= 256 routes there: MoE -8%.
- A warp-specialized version (1 producer warp: TMA box for the token tile + 1-D bulk copies of contiguous weight
  chunks, mbarrier ring, no block barrier in the main loop) was NOT faster than the plain cp.async + __syncthreads
  ring (cold-alone +10%). The judge profile shows ~1000 cycles per 64-k step per SM even on small-N tasks -> the
  limiter is neither the load path style nor the MMA; needs ncu.
- **cp.async.cg ... .L2::cache_hint with a createpolicy (evict_first / evict_last) policy raised "illegal
  instruction" on the H200** (ptxas folded the policy into a uniform memory descriptor); sticky error, whole run lost.
