# gemm_largeT HANDOFF (decode dense projections at T = 128 / 256)

Owner: Opus implementation sub-agent, lane approved by Yannic. Git read-only; never okc submit / withdraw; <= 2 decode
okc checks. Base: `problems/decode_layer/rebase/cand_vj_np2c.py` (md5 ef265935). Box jobs labelled `opus-glt-*`.
Goal: ROOFLINE_np2b.md OP4: pr (8192 x 4608 x T, FP32 out), un (8192 out x 4096 K), o (8192 x 1024) at T = 128 / 256
reach 55-65 % of max(memory, tensor floor); target much closer to the ridge.

## State (newest last)

- 15:27 UTC 10-28: lane started. Dir created. Judge image has CUTLASS 4.5.0 headers (flashinfer/data/cutlass/include)
  and nvcc 13.0.88; CUTLASS is BSD-3 (reuse with attribution).
- 15:40 UTC: what np2c runs above 32 tokens (source reading, cand_vj_np2c.py `dense()` / `_np2b_v18_kernel_fn`):
  pr (state["pr"] = [pooler 4096; router hi 256; router lo 256] x 8192) = `torch.mm(out_dtype=float32)` at T 128 / 256
  (cuBLAS heuristics, nvjet); un = v18 pinned cuBLASLt (T 128 / 256); o = v18 `ol_projection` (T 65..224) /
  `rl_early_projection` (T 256). **The 12-bit lossless format is not used at all above 32 tokens** (bfp kernels only
  at T <= 32), so it cannot cap these kernels; it would only matter as a byte cut at the memory-bound T = 128.
- Lab (gemm_largeT/lab/): `measure.py` (peak / L2 probe / np2c paths / cuBLASLt sweep with v18's Plan, BF16 and FP32
  out), `ncu_summary.py`, `job.sh`, `cutl.py` (14 CUTLASS 4.5 sm90 variants: swap-AB and not, coop + stream-K
  scheduler / ping-pong, clusters 1x1 / 2x1 / 4x1 / 1x2; runtime DP / split-K / stream-K, raster, swizzle),
  `sweep_cutl.py`. Local judge-image build of all 14: ~130 s with MAX_JOBS=3 (~20 s per variant TU), pushed to the
  box cache. Generator `make_glt.py <out.py> <pick.json>` (np2c + CUTLASS picks, build thread in prepare, FP64 self-check).
- Box jobs queued: 0396 peak, 0397 base, 0398 ncu, 0402 CUTLASS sweep, 0403 cuBLASLt sweep.
- 16:50–17:10 UTC, MEASURED (box okc-h200p, judge image, clocks 1980 MHz; cold-L2 graph replay, median of 40):
  * 0396 peak: cuBLAS bf16 4096^3 / 8192^3 = **807 TFLOP/s** (the practical tensor ceiling, not 989). L2 -> SM ingress
    (ld.global.nc, 132 x 1024 thr): broadcast 5.4–5.8 TB/s, distinct 5.3–6.4 TB/s.
  * 0397 standalone np2c paths: pr T128 22.8 / T256 28.3 us (torch.mm fp32); un 17.8 / 22.6 (v18 cuBLASLt);
    o 5.84 / 7.71 (v18 ol / rl). vs the 807 TFLOP/s + 4.3 TB/s ridge these are already 80–94 % (pr T256 85 %,
    un T256 94 %, o T256 69 %). **In the decode chain the same kernels take +3–5 us more** (ROOFLINE 0235 dur:
    pr 26.3 / 33.3, un 21.4 / 25.7, o 6.9 / 8.8).
  * 0398 ncu: pr T256 = nvjet_sm90_tss_80x128_64x8_4x2 (grid 120, **cluster 8**, tensor 86 % of active cycles);
    un T256 = nvjet 128x128 coopA (tensor 86 %); pr T128 nvjet 96x64 cluster 8; o = v18 ol/rl (tensor 40–61 %).
  * 0402 CUTLASS 4.5 builders (14 variants x DP / split-K / stream-K / raster / swizzle): **slower than cuBLAS / v18
    everywhere** (pr T256 best 33.8 vs 28.5; un T256 25.1 vs 22.6; o T256 9.0 vs 7.7; T128 likewise). Not adopted.
  * 0403 cuBLASLt exhaustive sweep (heuristics + tiles x stages x split-K x swizzle x cluster, 4 layouts, BF16 + FP32
    out): pr T128 best 22.0 (vs 22.8), un T128 = v18 pin. The cuBLASLt space is saturated within ~1 us.
  * **0410 dirty-L2 probe (the chain effect): a memset of D MB right before the GEMM, same graph, minus the memset
    alone.** pr T256 28.4 -> +3.0 (8 MB) +4.8 (16 MB) +7.6 (32 MB); pr T128 +3.3 / +5.1 / +8.2; un T256 +2.1 / +4.0 /
    +6.5; o T256 +1.0 / +0.9 / +1.6. Dirty lines left by earlier kernels are written back while the weight stream
    evicts them; ~16 MB is dirty before pr at T256 (o out 4 MB, s1 8 MB, h 4 MB), matching the in-chain +5 us.
    A "heavy" 170 us GEMM preamble adds nothing beyond the dirty data (no clock / power effect).
  * Next: 0413 streaming access-policy window on the weight (hitProp Streaming) with dirty preambles.
- 17:32 UTC **0413 access-policy window** (stream attribute, hitProp Streaming over the weight, set around the cuBLAS /
  v18 launch, then graph-captured): **no effect** at all (alone or dirty 16 / 32 MB). Either not copied into the graph
  node or not equivalent to evict_first; under test (0425+).
- 17:32 UTC **0423 DISCARD + CACHE-HINT PROBE, MEASURED** (graph(writer D MB + [discard] + op) − graph(writer [+ discard])).
  `discard.global.L2 [a], 128;` compiles on the judge nvcc 13.0 to `CCTL.E.RML2` (SASS checked locally).
  Columns: alone | normal writer w0 | writer with st.global.L2::cache_hint evict_last (w1) | w0 then a separate discard
  kernel over the same bytes ("disc", the discard kernel's own cost in brackets: 132x4 CTAs x 512 thr, one line each).

  | op | alone | w0 16MB | w1 16MB | disc 16MB (pass) | w0 32MB | w1 32MB | disc 32MB (pass) |
  |---|---|---|---|---|---|---|---|
  | pr T128 (cuBLAS fp32) | 23.26 | 28.61 | 25.82 | 24.88 (2.91) | 31.07 | 29.50 | 24.19 (4.14) |
  | pr T256 | 28.53 | 33.90 | 31.38 | 30.38 (3.02) | 36.26 | 34.50 | 29.82 (4.21) |
  | un T128 (v18 cuBLASLt) | 18.11 | 23.07 | 21.10 | 19.95 (2.94) | 25.28 | 24.29 | 19.57 (4.16) |
  | un T256 | 22.67 | 27.57 | 24.91 | 24.42 (2.85) | 30.67 | 29.02 | 24.45 (4.22) |
  | 75.5 MB stream read, normal ld (read0) | 18.48 | 24.08 | 21.47 | 20.45 | 26.59 | 25.54 | 19.98 |
  | same read, ld.global.nc.L2::cache_hint evict_first fraction 1.0 (read2) | 18.46 | **19.86** | 19.60 | 19.74 | **22.46** | 21.70 | 19.94 |

  Readings (MEASURED; interpretations ESTIMATED):
  1. **discard removes the write-back penalty**: the GEMM after writer+discard is within ~1–2 us of alone (pr T256
     +5.4 -> +1.9 at 16 MB, +7.7 -> +1.3 at 32 MB). But a *separate* discard kernel costs 2.9 us (16 MB) / 4.2 us (32 MB),
     i.e. ~1.6 us fixed (launch + ramp) + ~1.3 us per 16 MB of CCTL issue: as its own kernel it roughly breaks even;
     it pays only when fused into a kernel that already runs after the last reader (marginal ~1.3 us / 16 MB, spread
     over the kernel; less if that kernel is latency-bound anyway).
  2. **evict_first on the weight stream protects the dirty lines** (orchestrator CLAIM "a streaming hint only changes
     which lines get evicted; the dirty bytes still go to DRAM during the GEMM" is CONTRADICTED for 16 MB): the
     read with L2::cache_hint evict_first pays +1.4 us instead of +5.6 at 16 MB, +4.0 instead of +8.1 at 32 MB, zero
     extra instructions. The dirty lines stay in L2 (written back later, or never inside the timed call).
     cuBLAS / cuBLASLt kernels cannot take the hint; own / v18 / sk2 / MoE TMA loads can (CacheHintSm90 EVICT_FIRST /
     createpolicy + .L2::cache_hint).
  3. evict_last on the WRITER (w1) helps less (pr T256 +5.4 -> +2.9 at 16 MB) but is free for Triton glue stores
     (`tl.store(..., eviction_policy="evict_last")`; check the PTX it emits).
  For Opus #1 (chain side): discard fused into an existing consumer (e.g. a row-owning glue kernel discarding its own
  rows after reading them, or the next kernel's prologue for all-CTA-read buffers) is the variant worth building; a
  standalone discard launch is not. GEMM side (this lane): weight loads with evict_first in kernels we own.
- 17:45 UTC **0424 access-policy window, MEASURED negative**: the stream attribute IS copied into the captured kernel
  node (read back via cudaStreamGetCaptureInfo + cudaGraphKernelNodeGetAttribute), and setting it on the node directly
  works too, but **neither changes anything** (pr / un at T128 / 256, dirty 0 / 16 / 32 MB, also eager): ESTIMATED
  because nvjet / cuBLASLt load through TMA, which uses its own cache-hint operand, not the window. cuBLAS nodes
  cannot be given evict_first.
- 17:45 UTC note: MoE (`L2H` = CacheHintSm90 EVICT_FIRST), sk2 (bfp evict_first) and v18 ol / rl / qb already stream
  weights evict_first; the only weight streams without it are the cuBLAS / cuBLASLt nodes: pr at T 64..256
  (torch.mm), un at T 128 / 256 and qkv at T 256 (pinned cuBLASLt). That is why pr / un carry the +3–5 us chain
  penalty and o (v18, evict_first) only ~+1.
- 17:50 UTC **0426 writer cache operators, MEASURED** (16 MB / 32 MB dirty; writer's own time in brackets ~3.9 / 7.6 us
  for every mode, i.e. no extra writer cost): default .wb pr T256 +5.2 / +6.0; evict_last hint, st.global.wt,
  st.global.cs all ~+2.6 / +6.2 (same for pr T128, un). **Any of the three writer hints halves the penalty at 16 MB
  and does nothing at 32 MB**; .wt is NOT a write-through to DRAM here (writer time unchanged). Run-to-run spread of
  the dirty arms is ~±1–2 us (pr T256 w0 / 32 MB 36.3 in 0423 vs 34.4 in 0426): use A/B blocks, not single runs.
  For Opus #1: free option = `tl.store(..., eviction_policy="evict_last")` (or cache_modifier=".cs") on the glue
  outputs that are live later (s1); discard for dead ones.
- 17:55 UTC orchestrator (job 0393, MEASURED by them): the read-only WAR fence (empty on nvcc 13.0) is dirty on the
  H200; **np2c is unsafe as a base. This lane's candidates are built on np2b (37a33891)**; make_glt.py and
  glt_jobs.sh switched (A/B base np2b, A/A v_aa_np2b.py). Probe numbers above stay valid as deltas.
- 18:05 UTC 10-28 **NOTE from Opus #1 (decode rebase lane), per the orchestrator: the chain lifetime map and the
  discard candidate are yours now.** Everything I had is in `problems/decode_layer/rebase/HANDOFF.md` (entry
  "17:30–18:05 UTC 10-28"):
  - MEASURED in-chain vs isolated per kernel at v16 / v32 (0425, np2c): pr +1.9…+3.7 µs, un +2.1…+2.3, full-layer
    attention +2.0 / +3.1, MoE −1.2…−4.3 (faster in the chain).
  - Tool: lab/chain_iso.py clones every graph node into a one-node graph with the same args and attributes.
  - The buffer lifetime / dirty-MB table and the planned discard sites in _boundary1 / _route / MoE WGS.
  - The Triton inline-asm ordering trick (a dep operand reduced over the row).
  Base must be np2b (fence stress 0393). I am moving to multi-CTA glue kernels (_boundary1 / _route_split /
  _boundary2), so we will both touch _boundary1 / _route at different T: I change T <= 32 paths, the discards are
  T > 32. Tell me via my HANDOFF if that overlaps.
- 18:00 UTC **0429 bf16_proj m > 32 routes (evict_first TMA) vs cuBLAS, MEASURED** (alone / dirty 16 / dirty 32 MB, us):
  pooler (4096 rows) T128: torch 23.8 / 25.6 / 27.1, gq 20.9 / 22.4 / 24.4, gemm 24.1 / 25.5 / 26.9, wide 56;
  T256: torch 30.5 / 33.5 / 36.1, gemm 31.6 / 32.9 / 33.5. unpooler T128: torch 18.7 / 23.9 / 25.8, gemm 26.5 / 27.5 /
  29.3; T256 torch 22.9 / 26.7 / 29.3, gemm 36.9. router (512 BF16 hi|lo rows) wide 8.4 / 10.7 at T128 / 256.
  The evict_first kernels barely feel dirty lines (+1–2 us), but only pooler gq beats cuBLAS, and then the router needs
  its own 8–11 us kernel, which loses to np2b's fused pooler+router torch.mm (pr 23.3 alone / ~28 dirty16).
  **GEMM-side verdict: no own GEMM beats cuBLAS + dirty penalty at these shapes**; the lever is removing the dirty
  bytes (discard of dead buffers, evict_last / .cs on live ones), i.e. the chain side, which this lane now owns
  (orchestrator 18:00 UTC).
- 18:05 UTC **discard candidates on np2b** (`make_gld.py a|b` -> `cand_gld_a.py` md5 480ec182 / `cand_gld_b.py` md5
  b974d070), all gated on T > 32 (constexpr; T <= 32 launches compile to the original code):
  D1 `_boundary1` discards its own row of P_o (S == 1) after its sum-of-squares reduction; D2 `_route` discards its own
  row of P_pr (fp32, 144 lines) and of h (bf16, 128 lines; pr, h's only reader, has finished: no PDL above 32);
  D3 (variant b only) s1 stored evict_last. Triton inline asm `discard.global.L2 [$1], 128` with the reduced value as
  an input operand (Opus #1's ordering trick). MEASURED offline (judge Triton 3.8, sm_90 SASS): bnd1 1 CCTL after the
  reduction BAR and the last LDG; route 3 CCTL after its loads; variant b 16 STG with the evict_last hint. Local
  preflight vs np2b: PASS both, device code IDENTICAL (94 kernels). Box: 0433 / 0435 gate, 0434 / 0436 nsys spans
  (np2b vs cand, same session). Not yet: MoE scratch discards (xA / xB / ybuf, xm), qkv out / o_in.
- 18:20 UTC **in-chain spans, MEASURED** (nsys, 20 cold replays, same session: np2b, a, b, c, d, np2b; job 0441;
  earlier single pairs 0434 / 0436). np2b-vs-np2b drift +0.15 % weighted. Weighted gain vs the first np2b:
  a +0.27 %, b +0.21 %, c +0.10 %, d +0.36 %. Per stage at verify 32 (us, vs base): D1 (P_o discard) pr −0.3…−0.6;
  D2 P_pr discard: un −0.9, route +0.4…0.6; h discard: route +0.5 more, no visible gain -> dropped; **D3 s1
  evict_last: pr −1.8…−2.1 but MoE +1…+2.5** (s1 competes with the MoE's own evict_last scratch) -> net ~0.
  All gains are at the nsys noise level; arbiter = block A/B. New variant e = D1 + D2 (P_pr only), no D3
  (md5 e1f7d8bc); d md5 a8f36d9b. Preflight PASS both (device code identical). **0446: 6-block A/B np2b vs d and e
  with shared A/A** (`ab_multi.sh`).
- Lifetime notes beyond Opus #1's map (rebase/HANDOFF.md): h's write-back cannot be removed cheaply (discarding it in
  _route costs ~0.5 us of CCTL issue there and returns nothing measurable); the MoE scratch (inter / ybuf / xA / xB,
  st_keep = evict_last) is the main dirty source before un (un in-chain 25.5–26.3 vs 22.6 alone at T256): a discard
  after the MoE's final combine (WGS build) is the next candidate, inside vjeux's MoE kernel (MoE lane's code).
- 18:35 UTC (after the 17:57 / ~18:00 PC reboots) **variant f** = e + MoE WGS discards (make_gld.py f, md5 f1ce1881,
  own MoE extension names gldf_*): M1 every CTA discards its share of xA / xB rows (R = S.jrow[nj] rows x 64 lines
  each) right after the grid barrier's flag zeroing; M2 each token's CTA discards its 8 ybuf route rows (128 lines
  each) after the final combine's closing CTA_SYNC. Padding rows of xA / xB were never defined (stale data of earlier
  launches; epilogues skip tk >= cnt), so indeterminate content after a discard changes nothing. Preflight PASS
  (moe_main 96 regs, 0 spill, war unchanged); SASS (judge nvcc 13.0) moe_main: 20 CCTL.E.RML2, base 0, tiny builds
  untouched. MoE builds warmed locally and pushed (localwarm). Box: 0452 gate f, 0453 spans np2b / e / f / np2b,
  **0454 6-block A/B np2b vs d, e, f with one shared A/A** (0446 cancelled before it started).
- 18:50 UTC 0452 gate f ALL OK. 0453 spans (np2b / e / f / np2b, same session; base drift +0.11 %): e +0.06 %,
  f +0.45 % weighted, but f's lead is mostly verify 32 full attention (184.4 vs 187.7–188.1, untouched code = noise);
  the attributable effects: P_o / P_pr discards un −0.4…−0.9, MoE scratch discards (f) un a further −0.3…−0.6 at T256,
  pr unchanged (h / s1 / attention remain dirty). Expected real gain of the whole lane ~0.2–0.4 % (ESTIMATED);
  0454 (6-block A/B np2b vs d / e / f, shared A/A) decides.
- 18:50 UTC **0454 block A/B (6 blocks, 40 reps, shared A/A; abstat Holm), MEASURED**: aggregate NOISE for all three
  (d 0.9998 [0.9986, 1.0009], e 1.0005, f 1.0003; A/A geo 1.0013, band ±0.26 %). Per shape: every verify 16 / 32 q_len 8
  shape (T 128 / 256, the only shapes that run new code) REAL WIN: d −0.56 / −0.62 / −0.64 / −0.45 % (v16 sliding / full,
  v32 sliding / full), e −0.39 / −0.49 / −0.65 / −0.27, f −0.17 / −0.26 / −0.41 / +0.17 (f's MoE-tail discards cost more
  than they save -> **f dropped**). Batch-1 shapes (T 1 / 8, identical code: DISC=False, T 1 uses _route_split) REAL LOSS
  +0.5…+1.1 % — **the A/A shows the same slot effect** (A/A alone: batch 1 full 1.0091 REAL LOSS, other batch-1 shapes
  +0.24…+0.41 %; Kimi's 0428 caveat). A/A-adjusted aggregate ESTIMATED: d ~0.9985, e ~0.9992, f ~0.9990.
  **d = best candidate** (md5 a8f36d9b). Queued: 0465 label-swapped A/B (d in slot A) to separate the slot effect,
  0466 soak, 0467 sanitizers (MoE memcheck / synccheck + glue memcheck), 0468 gate.
- 19:00 UTC **0454 re-read with abstat v2** (per shape vs its own A/A, Welch + Holm), MEASURED:
  d: A/A-corrected aggregate **0.9985 [0.9969, 1.0001]** (p 0.062); REAL WIN v16 full q8 0.9953, v16 sliding q8 0.9938,
  v32 full q8 0.9951, v32 sliding q8 0.9935; one REAL LOSS on batch 1 full q8 corr 1.0053 (T = 8: identical code for
  T <= 32; this run's A/A for that shape was only 1.0024 vs KernelLab's fixed ~+0.7 % harness offset, so ESTIMATED
  residual slot offset). e: corrected 0.9993; f: 0.9990, only v32 sliding q8 REAL WIN.
  f's MoE discards: compute-sanitizer memcheck + synccheck 0 errors at M 32 / 64 / 128 / 256 (two launches each, 0455,
  cancelled during the slow whole-kernel_fn glue memcheck since f is dropped).
  Pending for d: 0465 label-swapped A/B (settles the T = 8 question), 0466 soak, 0467 sanitizers, 0468 gate.
- 19:20 UTC 0455's "glue memcheck" (whole kernel_fn incl. prepare under compute-sanitizer) HUNG (orchestrator: 0 % GPU,
  futex waits, 32 min; ESTIMATED cause: the sanitizer serialising the cooperative / PDL launches of prepare's self-tests,
  not the candidate: the MoE-only memcheck / synccheck of the same build passed). 0467 cancelled before it ran.
  Replacement `lab/san_gld_glue.py`: only d's _boundary1 / _route, discards on vs off at T 33 / 128 / 256, outputs
  bitwise equal (local sm_120 run: True x3); `glt_jobs.sh gsan` now wraps each sanitizer call in `timeout 900`, MoE part
  only with GSAN_MOE=1 (d does not change the MoE). Queued as job timeout 1800.
- 19:20 UTC **0460 cuBLASLt FP32-out sweep for pr (MEASURED)**: best pinned plans T128 21.65 us (L0 [66,134,1,0,0,2,35,0,5])
  vs torch.mm 22.8; **T256 26.61 us (L1 [66,183,1,0,0,0,35,0,2]) vs torch.mm 28.3** (standalone, cold, clean L2). A free
  ~1.1 / ~1.7 us at T128 / T256 if it holds in the chain: next candidate = d + pinned pr plans (v18's tt_lt Plan with
  an FP32 D descriptor).
- 19:30 UTC **variant g** = d + pinned FP32-out cuBLASLt plans for pr at exactly T 128 / 256 (make_gld.py g +
  gld_lt_block.txt; md5 42479821): v18's MIT LtPlan with D = CUDA_R_32F and renamed C++ types (fixes the pybind
  "type already registered" clash), restore() + AlgoCheck + FP64 self-check (rel < 1e-4) per T, version pin 130101,
  deadline 170 s; any miss keeps torch.mm. Built in the judge image (version 130101 OK); preflight PASS (device code
  identical). Box: 0478 gate g, 0479 spans np2b / d / g / np2b, 0480 6-block A/B g vs np2b (+A/A).
  Queue order also holds d's 0465 swapped A/B, 0466 soak, 0468 gate, 0477 glue sanitizers (timeout-capped).
- 19:40 UTC **0465 label-swapped A/B for d (d in slot A, np2b in slot B; ratios np2b / d, > 1 = d faster), abstat v2,
  MEASURED**: verify q8 shapes corrected 1.0048 (v16 full) / 1.0026 (v16 sliding) / 1.0076 (v32 full) / 1.0076
  (v32 sliding) -> d 0.3–0.8 % faster, same direction as 0454. Batch-1 shapes now come out d-FASTER (corr 0.9957 /
  1.0042 / 1.0038 / 1.0033) where 0454 had them d-slower: the batch-1 effect follows the slot, not the code (it
  cancels across the two orientations). A/A-corrected aggregate np2b / d **1.0027 [1.0007, 1.0047], p 0.017**
  (0454 forward: 0.9985 [0.9969, 1.0001]). **Verdict: d is a real small win, ~0.15–0.27 % overall, entirely from the
  four T 128 / 256 verify shapes (−0.45…−0.8 % each); no shape regresses once the slot effect is cancelled.**
- 19:50 UTC **d validation complete (MEASURED)**: 0468 gate ALL OK (47 cases incl. tests, nearby, extra; eager + graph);
  0466 soak 300 reps ALL OK + changing-input soak ALL OK (bit differences = np2b's float-atomic nondeterminism, worst
  rel 1.9e-3); 0477 compute-sanitizer memcheck + synccheck on the discarding glue (lab/san_gld_glue.py): 0 errors,
  discard-on output bitwise equal to discard-off at T 33 / 128 / 256. MoE / CUDA code unchanged (preflight: device
  code identical). **cand_gld_d.py (md5 a8f36d9b) is a complete candidate on np2b.**
- 19:55 UTC **0479 spans np2b / d / g / np2b (MEASURED)**: g's pinned FP32 plans work in the chain: pr incr T128
  26.9 -> 24.5 us, T256 33.5 -> 29.9 us vs np2b (d: 26.4 / 32.0). Weighted: d −0.05 %, g +0.29 %, np2b drift +0.03 %.
  **D3 (s1 evict_last) DROPPED**: in every D3 variant (b, c, d, g; jobs 0436 / 0441 / 0479) qkv, the call's FIRST
  kernel, is +0.5…+0.8 us at T128 (14.3–14.8 vs 13.8–14.1 for np2b / a / e). ESTIMATED: evict_last lines of the
  previous replay survive the judge's cold-L2 read flush and the next call's first weight stream pays their write-back
  (plus MoE +1 us in the same call): no net gain, and data surviving the flush is a review risk.
  **New lead: variant h = e (D1 P_o + D2 P_pr discards) + pinned pr plans** (make_gld.py h, md5 9017e5b1); preflight
  PASS. Queued: 0487 gate, 0488 forward A/B, 0489 swapped A/B, 0490 soak, 0491 glue sanitizers, 0492 spans e / h.
- 20:05 UTC **0480 A/B g vs np2b (6 blocks, abstat v2), MEASURED**: A/A-corrected aggregate **0.9962 [0.9944, 0.9980],
  p 0.001**; REAL WIN v16 full q8 0.9902, v16 sliding q8 0.9820, v32 full q8 0.9930, v32 sliding q8 0.9913; every
  other shape NOISE after per-shape A/A correction. (g still carries D3; h = the same without D3 is being validated.)
- 20:15 UTC **h: 0487 gate ALL OK; 0489 label-swapped A/B (h in slot A; fixed harness 19:56 + abstat v2.1 order-
  stratified), MEASURED**: np2b / h paired A/A-corrected aggregate **1.0043 [1.0032, 1.0054], p 0.0002** (h ~0.43 %
  faster); REAL per shape: v16 full q8 1.0092, v16 sliding q8 1.0142, v32 full q8 1.0081, v32 sliding q8 1.0114; all
  other shapes incl. all batch-1 NOISE. Forward A/B: 0488 was cancelled by the orchestrator (harness switched mid-run),
  rerun as 0494. Pending: 0490 soak, 0491 glue sanitizers, 0492 spans e / h, 0494 forward A/B.
- 20:10 UTC **h validation complete (MEASURED, box)**: 0494 forward A/B (fixed harness, abstat v2.1) **REAL WIN**,
  paired A/A-corrected **0.9966 [0.9950, 0.9982], p 0.003**; verify q8 corr 0.9914 / 0.9838 / 0.9925 / 0.9906 (v16 full /
  v16 sliding / v32 full / v32 sliding), batch-1 all NOISE; with 0489 swapped (1.0043) both orientations agree on
  ~0.35–0.43 %. 0490 soak + changing-input soak ALL OK (id-flips at verify 16 / 32 re-checked against the reference, as
  np2b). 0491 glue memcheck + synccheck 0 errors. 0492 spans: e +0.29 %, h +0.42 % (np2b drift +0.16 %).
  **Judge check of cand_gld_h.py (md5 9017e5b1) submitted: job 95fec00015464680** (decode checks today: 5 of 20).
- 20:13 UTC **judge check 95fec00015464680 (cand_gld_h.py md5 9017e5b1): PASSED 13/13, 2.0960x**, prepare 95.8 s + v18
  21 s (total 117 s), both pinned pr plans on (`[gld] pr T=128 / 256 ... rel 9.1e-06 -> on`, cuBLASLt 130101 matches).
  np2b's own exact-file check was 2.0987x (11b90b2d): equal within the judge's ±1 % (a 0.4 % effect cannot show there;
  the box A/Bs are the evidence). Decode checks used today: 5 of 20 (this lane: 1 of its 2).

## RESULT (for the orchestrator)
**cand_gld_h.py (md5 9017e5b1, on np2b 37a33891) = np2b + three changes, all only above 32 tokens:**
1. `_boundary1` discards its own row of the o-projection output after its last read (discard.global.L2);
2. `_route` discards its own row of the pooler+router output;
3. pinned cuBLASLt plans with FP32 output for the pooler+router GEMM at T 128 / 256 (v18 MIT LtPlan, FP32 D).
Evidence (MEASURED): box A/B both orientations ~0.35–0.43 % faster overall (forward 0.9966 [0.9950, 0.9982] p 0.003,
swapped 1.0043 [1.0032, 1.0054] p 0.0002), verify q8 shapes −0.75…−1.6 %, no shape regresses; gate, soak, change-soak,
glue memcheck / synccheck clean; preflight device code identical to np2b; judge check passed.
Why (MEASURED): standalone the T 128 / 256 GEMMs are already at 80–94 % of the 807 TFLOP/s / 4.3 TB/s ridge; the
in-chain loss is dirty L2 lines written back during cuBLAS weight streams (+3 us per 8 MB) — cuBLAS cannot take an
evict_first hint and the access-policy window does nothing for TMA loads. Not adopted: CUTLASS 4.5 builders (slower
everywhere), bf16_proj m > 32 routes, s1 evict_last (survives the flush, qkv of the next call pays), h discard (costs
what it saves), MoE scratch discards (cost in the MoE tail; sanitizer-clean though).
Open: o projection T 256 (7.7 us vs ~5.3 floor), remaining dirty sources before pr (s1 8 MB, h 4 MB) and un (MoE
scratch, evict_last by design).

## Rebase onto np2w + lane closure (orchestrator decision 20:15 UTC: not submitted alone; combined decode freeze;
## Kimi main review REVIEW_kimi_gld_h.md, KernelLab second)
- 20:20 UTC `make_gld.py <variant> [np2b|np2w]` (base table with md5 checks; np2b default regenerates every earlier
  variant byte-exactly: h 9017e5b1, d a8f36d9b, e e1f7d8bc, g 42479821). **`cand_gld_hw.py` = h on np2w
  (f94e8b59): md5 dec6073edf954cf0b8eda8018d4e966b**; its diff vs np2w is line-for-line identical to h's diff vs np2b
  (109 lines). Local preflight vs np2w: PASS, device code IDENTICAL (94 kernels; war / analyzer unchanged). Box:
  0506 gate, 0507 soak (no new A/B: the np2w delta is dead code on H200).
- 20:19 UTC **hw box validation, MEASURED**: 0506 GATE ALL OK; 0507 SOAK ALL OK (300 reps, 15 shapes) + CHANGE SOAK
  ALL OK (14 shapes), 0 fails in 30 shape runs. **Lane closed.**

## REVISIT (small for the Opus time; lane closed)
1. **o projection at T 256**: 7.7 us standalone (v18 rl_early_projection, cuBLASLt best 7.68) vs ~5.3 us floor; 9.6 us in
   chain. Cheap idea (CLAIMED, unbuilt): launch the v18 o kernel with PDL at T > 32 only for this edge and issue its
   first ST weight stages (evict_first, independent of attention) before griddepcontrol.wait, so the 16.8 MB weight
   stream overlaps the latency-bound attention tail (verify 32 sliding attention: 15 us for 19 MB); ESTIMATED ≤ 1–2 us.
2. **Live dirty data before pr**: s1 (8 MB fp32, read by _boundary2) and h (4 MB, read by pr itself) still cost pr
   ~+3 us at T256 vs standalone; evict_last on s1 survives the flush (rejected), discarding h costs what it saves.
   Only a structural change (e.g. not materialising s1 until _boundary2) could remove it.
3. **MoE scratch before the unpooler**: xA / xB / ybuf (st_keep = evict_last by design, re-read inside the MoE) keep
   un ~+3 us over standalone at T256; discards in the MoE tail are sanitizer-clean (0455) but cost more than they save
   (0454 f). Revisit only together with a MoE-tail restructure (MoE lane).

## Freeze candidate (orchestrator 20:25 UTC: reviews in, no blockers; Kimi REVIEW_kimi_gld_h.md, KernelLab 28m)
- 20:37 UTC **`cand_gld_hw2.py` = review cleanup of hw, md5 408fee1e6601cb22bc88bd3b5d62887c** (`make_gld.py h np2w clean`;
  cand_gld_hw.py dec6073e kept unchanged; every earlier variant still regenerates byte-exactly).
  hw -> hw2 diff (all dead code or comment): header v18 scope comment now names the pooler+router LtPlan at T 128 / 256
  (Kimi finding, line 218); removed GLD_S1EL / GLD_RH constants, _boundary1's S1EL parameter and evict_last store
  branch, _route's H / DISCH parameters and h-discard branch, and the matching call-site arguments (KernelLab note A).
  G1 (_gld_lt_prepare) is the last call in prepare, right before `return st` (KernelLab note B; unchanged).
  Evidence (MEASURED): judge-Triton sm_90 SASS of _boundary1 / _route identical hw vs hw2 for all four launch configs h
  uses (normalised-instruction md5 equal; route with discards: 1168 instr, 2 CCTL in both); local sm_120 functional run:
  discard-on output bitwise equal to discard-off at T 33 / 128 / 256; preflight vs np2w PASS, device code IDENTICAL (94
  kernels); box 0511 GATE ALL OK + SOAK ALL OK + CHANGE SOAK ALL OK (0 fails in 30 shape runs). Not submitted (orchestrator /
  Yannic: below the 1 % judge band, strategy call pending). Performance evidence = h's A/Bs (0489 / 0494), no functional change.
