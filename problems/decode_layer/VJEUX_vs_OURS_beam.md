# VJEUX vs OURS — decode_layer static comparison (research sub-agent)

**TL;DR.** vjeux's `muse_decode_layer.py` (2.0860×, job `51521bb48c3b4fa3`) is a single fused submission that ports three of their own component-board winners into one layer: their `muse_attention_decode` fused kernel (QK-norm + RoPE + FP8 cache write + split-KV + merge + `rmsnorm·sigmoid(gate)`), their `muse_moe_w4a16` NVFP4 expert kernel (three builds by M), and their `muse_bf16_proj` dense module (WGMMA/TMA, optional lossless 12-bit, fused pooler+router, per-(layer,m) autotune). Our board row `cand_o11a_cz_frozen.py` (1.8253×) keeps SGLang's FA3 for attention, our own Triton/lskc projections, our r19 `mkw` MoE hybrid at T256, and a frozen plan table. The estimated ~14% gap is concentrated in (a) attention on every scored shape (fused agent kernel vs FA3 + our glue), (b) dense projections where vjeux's WGMMA/TMA + 12-bit + per-shape autotune + fused pooler/router beats our Triton split-K/cuBLAS and frozen cz plans, and (c) MoE where vjeux's three builds (M≤8/9..63/64+) plus PRMT scale decode and WGS ring are tuned per token count. vjeux also runs the whole layer under PDL for T≤32, which our candidate does not do uniformly. Risk items to verify on H200 tonight: vjeux's atomic-sum (gluev2) boundary path, its sentinel-guarded workspaces, and the `fence.proxy.async` placement in its attention kernel; no in-grid waits / cooperative-launch hazards observed in static read, but the attention kernel is enormous and must be traced.

---

## 1. Scope and method

- Read-only comparison. Sources:
  - vjeux: `/home/yannic/okc_ext/okc-2026/muse_decode_layer.py` (13,771 lines, Apache-2.0, job `51521bb48c3b4fa3`).
  - ours board row: `problems/decode_layer/cand_o11a_cz_frozen.py` (1.8253× scored).
  - ours candidate: `problems/decode_layer/cand_o12b_frozen.py` (1.8283× check, not swapped).
- Our repo docs: `AGENTS.md`, `problems/decode_layer/TASK.md`, `dev/kb/decode_layer.md`, `problems/decode_layer/NOTES.md`.
- No code copied, no execution, no `okc`.

## 2. Top-level structure

| item | vjeux | ours (o11a cz) |
|---|---|---|
| File shape | one `submission.py`-style file, `prepare(weights)` + `kernel_fn(data,state)` | same |
| Attention backend | fused agent kernel (`_decode_attention7`) for q_len∈{1,8} when `_supported7`/`_att_fits7`; FA3 fallback otherwise | SGLang FA3 everywhere (`attn_sliding`/`attn_full` default `"fa3"`); no fused attention in board file (F-d port pending in o12) |
| Dense projections | `bfp_*` module: WGMMA/TMA kernels, optional 12-bit lossless, per-(layer,m) autotune, fused pooler+router | Triton split-K / cuBLASLt, frozen `CZ_PLAN` lskc variants, `_tune`/`_tune3*` plan sweeps |
| MoE | `muse_moe_w4a16` kernel, 3 builds (M≤8, 9..63, 64+), PRMT scale decode, WGS ring, Marlin fallback | MoE agent fused kernel + r19 `mkw` hot/cold hybrid at T256, Marlin fallback, DFL routing |
| PDL | `PDL=True`, `PDL_MAX_T=32`, per-kernel `griddepcontrol.wait` before first read of producer data | Triton `tl.extra.cuda.gdc_wait/launch_dependents` per kernel, gated by `_pdl(T)` (varies; many kernels `USE_PDL=pdl`) |
| Sentinel guards | `_GUARDS` / `SCRATCH_SENTINEL` around every workspace; `_check_guards()` after tuner + attn self-test | component-level checks only |
| Prepare time | ~85 s nvcc parallel (`_att7`, `_moe`, tiny, tiny2, mid) + `_tune` + `_attn_selftest`; deadline 300 s | 213.8 s (cz), deadline 250, failsafe 290 |

## 3. Sub-block comparison

### 3.1 Norms / residual boundaries

- **vjeux**: two paths chosen by `gluev2` per T in `_tune`:
  - `v2=True`: o projection with no K split (`_gemm_o`, per-program rows) + boundary's four per-token sums via atomic (`_bnd1_apply`, `_bnd2_sums`/`_bnd2_apply`). Norms formed as `rmsnorm·(1+w)` in FP32 at use.
  - `v2=False`: split-K dense o projection + `_boundary1`/`_boundary2` Triton kernels (`rmsnorm`, residual update `α·s+β·rmsnorm(a)`).
  - Tuner picks per T by graph replay (cold L2).
- **ours**: `_boundary1`/`_boundary2` Triton kernels with `USE_PDL`; plus megakernel/PDL+32KB pre-stage variants adopted at chain level.
- **Load/MMA**: Triton, CUDA cores for norms; no tensor core. **Warp spec**: 16 warps for `_boundary*`; 8 for apply. **Persistent**: no. **Fusion**: o-projection + boundary fused only in `v2` (`gemm_o` writes `a_out`+`sums`, then `bnd1_apply`). **PDL**: yes for T≤32.
- **Weights**: norms BF16 `(1+w)`, applied in FP32. Same as ours.
- **Tuning**: vjeux tunes gluev2 per T; ours tunes via `_tune`/stage attribution.
- **Risk**: vjeux's atomic-sum path (`sums = zeros`, then `_bnd1_apply` accumulates) — if a producer hasn't completed, atomic reads stale; mitigated by PDL wait + launch order. Our candidate same pattern. Check `fence.proxy.async` before consumer empty arrives (see §6).

### 3.2 QKV projection

- **vjeux**: three backends selected per (T, "qkv") in `_tune`/`mm_pick`:
  - `"bfp"` (compressed 12-bit WGMMA/TMA) via `_bfp_gemm(state,"qkv",...)` when T≤`BFP_MAX_T`=32 and bfp present;
  - `True` (cuBLAS `torch.mm`) above;
  - `False` (Triton split-K `dense`).
  - PIN_PICK forces cuBLAS at T=128/256.
  - QKV is `[T,2304] = x @ qkv_gate.T`; vjeux stores `qkv` as BF16 contiguous.
- **ours**: `dense(x, state["qkv"], T)` Triton or cuBLASLt (`_tune` alternatives include c1); lskc `qkv_gate` variants in `CZ_PLAN` for T=1,8,16 (and maybe more). No WGMMA/TMA 12-bit at T>32? Our lskc runs at all T where plan says lskc.
- **Load path**: vjeux bfp uses TMA 2-D loads + WGMMA (sm_90) for skinny/wide kernels; ours uses cp.async? Our lskc uses `ld.global.nc` (LDG, non-coherent cached) + mma.sync. Triton dense uses standard loads.
- **MMA**: vjeux bfp: WGMMA (sm_90) in wide kernels; mma.sync in skinny. Ours: mma.sync in lskc; Triton may use tensor cores via tl.dot.
- **Warp spec**: vjeux bfp wide: `nwg` warpgroups; skinny: 8 warps. Ours lskc: `WK=8` warps per CTA.
- **Persistent**: no (split-K has multiple CTAs but not persistent).
- **Fusion**: qkv alone; QK-norm/RoPE/cache-write fused into attention agent (vjeux) vs our Triton `_qk_prep` kernel.
- **PDL**: vjeux `_pdl(T)` for T≤32.
- **Weights**: BF16 (or 12-bit lossless where bfp compresses). vjeux `bfp_COMPRESS={"qkv_gate",...}`.
- **Tuning**: vjeux per-(T,layer) autotune incl. nearby (`bfp__nearby_choice`); ours frozen plans + `_tune3`.
- **Risk**: vjeux's bfp compressed path has escape table; sentinel guards. Our lskc has exception list.

### 3.3 Attention (incl. sliding/full, verify q_len 8)

This is the biggest structural difference.

- **vjeux**: fused agent attention `_decode_attention7` (lifted from their attention entry) for q_len∈{1,8}:
  - kernels inside: QK-norm, RoPE, FP8 cache write, split-KV FP8 attention, merge, per-head RMSNorm·sigmoid(gate). All in one CUDA extension (`ATT7_CUDA_SRC`), one `run` launch (host `_launch7` plans CTAs/workspaces).
  - Load path: cp.async + TMA (page indices by TMA, `OKC_TMAPG=1`), mbarriers; WGMMA? It uses `mma.sync` (m16n8k16 f32 f16; m16n8k32 e4m3). PV as FP8 wgmma (`OKC_PV8=1`) on sm_90.
  - Warp spec: producer warpgroup (128 threads) + consumer warpgroups; cluster launches; cooperative finalize for single-request grids.
  - PDL: `_pdl(cfg["batch"]*cfg["q_len"])` passed to launcher; `ATT_HAS_PDL=True`.
  - FP8 queries and KV cache as SGLang; softmax P in e4m3 where FA3 rounds to e4m3.
  - For unsupported shapes (batch>512, page not power of 2, q_len not 1/8, etc.) falls to FA3 path with Triton `_qk_prep`.
- **ours**: FA3 path everywhere:
  - `dense(x, qkv)` (qkv projection) → Triton `_qk_prep` (QK-norm, RoPE, FP8 cache write, gate) → FA3 (`flash_attn_with_kvcache`) or Triton split-K attention (`_attn_split`/`_attn_combine`) → o_in.
  - No fused attention in board file. o12 attention port (F-d) adopted only `t32s`,`t256s` SL2 kernels; WV9 consumer cuts at T256 full. These are attention-only wins, not all shapes.
- **Load/MMA**: vjeux attention uses TMA/cp.async + mma.sync + WGMMA? (PV wgmma). Ours FA3 uses cuDNN/FA3 internals (unknown to us) + Triton cp.async for split path.
- **Persistent**: vjeux uses cooperative grid launches (cluster barriers) but not persistent across calls; ours no.
- **Fusion**: vjeux fuses QK-norm+RoPE+cache write+attention+merge+norm-gate into one kernel. Ours splits into qkv (dense) + `_qk_prep` + FA3 + (gate applied later in `_after_attention`? Actually o_in from attention, gate applied in `_after_attention` dense_ng or `_decode`? In FA3 path gate is separate tensor passed to `_after_attention` and applied in o projection `dense_ng`).
- **PDL**: vjeux yes for T≤32 decode/verify; ours `_pdl(T)` on `_qk_prep` and attention split kernels.
- **Weights**: attention has no weights except inv_freq (RoPE) and qk scale. Same.
- **Tuning**: vjeux attention backend by shape (q_len, window, batch) via `_supported7`/`_att_fits7`; no prepare-time tuning of attention kernels (compiled fixed). Ours no attention tuning in prepare (FA3 fixed).
- **Risk**: vjeux attention kernel is huge; `_att_fits7` guards 32-bit index math. Sentinel guards on workspace/cluster buffers. Our candidate relies on FA3 correctness (well-tested). Risk for rebase: integrating fused attention may break correctness on edge shapes (batch 64×150k context noted).

### 3.4 O projection

- **vjeux**: in `_after_attention`, if `gate is None` (agent attention path), o_in already carries `rmsnorm(o)·sigmoid(gate)`? Actually agent attention returns o_in = attention output (1024-dim), gate applied later. Wait `_decode_attention7` returns out.view(T,1024); gate passed separately? In vjeux kernel_fn agent path calls `_after_attention(data,state,o_in,None,T)` (gate=None), and `_after_attention` handles gate is None by dense(o_in) or dense_ng? Let's check: `if gate is None: P,S=dense(o_in,state["o"],T)` else `dense_ng`. So gate is None means no gate fusion in o projection; but agent attention already applied norm-gate? The comment says "gate is None when o_in already carries rmsnorm(o) * sigmoid(gate)". So vjeux's agent attention fuses the per-head norm-gate into attention output, eliminating separate gate application. Then o projection is plain dense. Good.
  - Dense backend per (T,"o"): bfp/skinny/gemm/torch via mm_pick; PIN_PICK forces bfp at T=32 (`(32,"o"):"bfp"`).
  - v2 path fuses o projection + boundary (gemm_o).
- **ours**: o projection via `dense(o_in, state["o"], T)` or `dense_ng` (when gate present, FA3 path). In agent? Our board uses FA3 path, so gate present → dense_ng fuses gate into o projection. lskc `o` variants in CZ_PLAN for some T? CZ_LSKC_LAYERS includes "o" but CZ_PLAN lines show only qkv/pooler/unpooler? Let's check: grep showed o in layers but CZ_PLAN maybe not. Actually `_lsk` for o maybe not adopted (D8 blocked). So our o projection is Triton/cuBLAS.
- **Load/MMA**: vjeux bfp compressed (12-bit) for o when selected; ours BF16 (or lskc if plan).
- **Tuning**: vjeux tunes o per T; ours `_tune` tunes plan but not dense backend (except lskc variants in `_tune3`).
- **Risk**: vjeux's fused norm-gate in attention requires exact match; our FA3 path keeps gate separate. Numerical differences in attention output checked against FP8-rounded reference.

### 3.5 Router

- **vjeux**: router is part of `pr` (pooler+router concatenated weights) in bfp module: `st["pr"] = cat([pooler, hi, lo],0)` where hi/lo are BF16 hi/lo of FP32 router (SGLang style above 8 tokens). `_bfp_gemm(state,"router",h,T,N_EXPERTS,HIDDEN)` produces logits FP32. Routing kernel `_route`/`_route_split`/`_route_a`/`_route_b` (Triton) computes top-8 biased sigmoid scores. Router weights BF16 hi+lo with FP32 accumulation (matches SGLang above 8 tokens).
- **ours**: router stored as BF16 hi+lo (`state["router_hi"]`, `state["router_lo"]`), same approach. Routing via Triton `_route*` kernels. Top-8 biased sigmoid.
- **Load/MMA**: vjeux bfp router uses WGMMA/TMA wide kernel (fp32 accumulation). Ours uses Triton split-K / skinny kernels. **Warp spec**: vjeux wide warpgroups; ours 8-16 warps.
- **Fusion**: vjeux has optional fused pooler+router (`bfp_fused_pooler_router`) for T≤32, one launch reading h once. Ours has separate pooler and router (or `_route` combined after). **This is a likely gain source.**
- **PDL**: yes for T≤32.
- **Weights**: BF16 hi+lo. Same.
- **Tuning**: vjeux autotunes router per T (skinny vs wide). Ours frozen.
- **Risk**: none new.

### 3.6 Pooler

- **vjeux**: pooler `[T,4096] = h @ pooler.T` (h is `[T,8192]`). Dense backend per (T,"pr"/pool): bfp/skinny/gemm. Fused with router for T≤32 (`bfpf`). Compression enabled (`bfp_COMPRESS` includes "pooler").
- **ours**: pooler via dense/lskc (`CZ_PLAN` has lskc at T=1,8,16,32 for pooler). No fused pooler+router in board file (vjeux has it).
- **Load/MMA**: vjeux WGMMA/TMA; ours mma.sync/cp.async or Triton.
- **Fusion**: vjeux fused pooler+router (one launch) for T≤32. Ours separate.
- **Weights**: BF16 or 12-bit lossless (both).
- **Tuning**: vjeux per T; ours frozen.
- **Risk**: none new.

### 3.7 MoE experts + combine

- **vjeux**: `muse_moe_w4a16` kernel:
  - 3 builds by M: tiny (M≤4), tiny2 (M≤8), mid (M≤16), main (M≥64, WGS). Selected in `_moe(M)` by token count. Each launch handles at most `_MA_MMAX` tokens (scratch sized for MMAX).
  - NVFP4 weights repacked (`_repack_q`, `_repack_s`, `_pack_codes`, `_pack_scales`), PRMT scale decode when all block-scale bytes are normal e4m3 (`_ma_scales_prmt_exact`), else LUT build.
  - WGS ring (stream-K style) for main build; `_wgs_copy` variants.
  - Combine: `_moe_combine` (Triton) sums top-k expert outputs with weights.
  - Routing: `_moe_align` (Triton) sorts tokens by expert.
  - PDL: `MOE_HAS_PDL=True`, `ext.okc_set_pdl(1 if _pdl(T) else 0)`.
  - Marlin fallback (`_marlin_experts`) if moe pick is marlin or agent unavailable.
- **ours**: MoE agent fused kernel + r19 `mkw` hot/cold hybrid at T256 only:
  - `mkw` splits experts into hot (W128) and cold (a2 DFL3 pair) at T256; cold uses `_ms_gemm1`/`_ms_gemm2` with DFL; hot uses pdl mode 3/1.
  - `_ms_moe_dispatch` chooses mkw only when plan has mkw and bucket 256 and token count in window [182,256].
  - Otherwise `_ms_moe` (standard fused). DFL routing. Marlin fallback.
  - wsk (fenced) in o12b replaces mkw at T256 (not yet adopted on board).
- **Load/MMA**: vjeux uses WGMMA? Their kernel is CUDA with mma.sync (e4m3) and PRMT; ours same NVFP4 mma.sync. Both use cp.async/TMA? vjeux's `_ma_ext` compiles with TMA? Defines include `OKC_NW`, etc. Need check TMA usage in MOE_CUDA_SRC. Likely cp.async + TMA for weights. Ours uses cp.async in lskc-style? MoE uses its own loads.
- **Warp spec**: vjeux: tiny 8 warps, main 16 warps (NW=16) with WGS. Ours: varies by build.
- **Persistent**: no (but WGS ring processes multiple tokens).
- **Fusion**: vjeux fuses expert GEMM1+GEMM2+SwiGLU? The `_moe_w13` and `_moe_w2` are separate Triton kernels (GEMM1, then GEMM2), combine separate. Actually `_moe_w13` computes inter, `_moe_w2` computes output. Ours similar.
- **PDL**: vjeux yes for T≤32; ours mkw/moe uses pdl flags per plan.
- **Weights**: NVFP4 (codes + scales) repacked. Both. vjeux PRMT scale decode when scales normal; ours uses LUT or direct. **vjeux may have faster scale decode on sm_90.**
- **Tuning**: vjeux tunes MoE backend per T in `_tune` (marlin vs agent) and marlin_cfg (block size, atomic). Ours tunes moe_pick per T in `_tune`.
- **Risk**: vjeux's scratch sizing depends on all builds (JMAX); sentinel guards. Our mkw has atomic-then-zero workspace? `state["rdy"]` zeroed on exception. Check §6.

### 3.8 Unpooler

- **vjeux**: unpooler `[T,8192] = y @ unpooler.T` (or slice for T≤8: `[y @ unpooler[:1024].T, 0,...]`). Dense backend per (T,"un"): bfp/skinny/gemm. PIN_PICK forces bfp at T=1,8. Compression enabled. For T≤8 uses `unpool_slice` (1024 rows) to save work.
- **ours**: unpooler via dense/lskc (`CZ_PLAN` has lskc at T=16 for unpooler? Actually lines showed `('unpooler', 16): ('lskc', (104, 1, 1, 0))`). For T≤8 slice.
- **Load/MMA**: vjeux WGMMA/TMA; ours mma.sync/Triton.
- **Fusion**: none.
- **Weights**: BF16 or 12-bit.
- **Tuning**: vjeux per T; ours frozen.
- **Risk**: none new.

### 3.9 Residuals / final norm

- **vjeux**: `_boundary2` (or v2 path) computes `s = α2·s + β2·rmsnorm(f*(1+w))`, then final `rmsnorm(s)*(1+w)` returned. `g_next` norm. Our candidate same formula. Norms in FP32.
- **ours**: same.
- **Risk**: none new.

## 4. Bucket-specific notes (scored)

Scored buckets: decode T1/T16/T32 (q_len 1), verify T8/T128/T256 (q_len 8); sliding/full. Context ~80k.

| bucket | vjeux attention | ours attention | vjeux dense | ours dense | vjeux MoE | ours MoE |
|---|---|---|---|---|---|---|
| T1 decode | fused agent (q_len1) | FA3 | bfp (T≤32) + fused pooler/router (T≤32) | Triton/cuBLAS + lskc qkv at T1 | tiny build (M≤4) | standard MoE |
| T16 decode | fused agent (q_len1) | FA3 | bfp (T≤32) | Triton/cuBLAS + lskc at T16 | mid build (M≤16) | standard MoE |
| T32 decode | fused agent (q_len1) | FA3 | bfp (T≤32) + bfp o (PIN) | Triton/cuBLAS | main build (M≥64) maybe + mid | standard MoE |
| T8 verify | fused agent (q_len8) | FA3 | bfp (T≤32) + fused pooler/router | Triton/cuBLAS + lskc | tiny2 build (M≤8) | standard MoE |
| T128 verify | FA3 path (q_len8 but batch? supported if batch≤512) actually fused agent if q_len=8 and supported | FA3 | cuBLAS (PIN at 128) | Triton/cuBLAS | main build | standard MoE (mkw not at 128) |
| T256 verify | fused agent (q_len8) if supported | FA3 | cuBLAS (PIN at 256) | Triton/cuBLAS | main build | mkw hot/cold hybrid (if plan) |

Note: vjeux's fused agent attention applies at T128/T256 verify too (q_len=8, batch≤32), so it replaces FA3 on all verify shapes. Our o12 attention port only adopted SL2 rows at T32 sliding and T256 sliding (attention-only), not full. So vjeux's attention advantage is likely largest on T128/T256 full verify.

## 5. Estimated ~14% advantage (estimate)

Label: estimate, from code structure only; tonight's H200 run must confirm.

- **Attention: estimated 6–9% of the 14%.** vjeux fuses QK-norm+RoPE+cache write+split-KV+merge+norm-gate into one kernel with TMA/cp.async and FP8 PV wgmma, and applies it on every scored shape. Our board uses FA3 + separate `_qk_prep` + gate in o projection. FA3 is strong, but the fused kernel avoids intermediate BF16/FP8 round trips and extra launches. Biggest on verify T8/T128/T256 full where vjeux's WV9-style consumer cuts and FP8 PV are tuned.
- **Dense projections: estimated 3–5%.** vjeux's bfp module: WGMMA/TMA skinny+wide kernels, lossless 12-bit compression (escape-corrected), per-(layer,m) autotune with cold-L2 graph replay, nearby-bucket fallback, and fused pooler+router (one launch, reads h once) for T≤32. Our candidate uses Triton split-K/cuBLASLt with frozen cz plans; our `_tune` tunes plan variants but not the dense backend itself (except lskc variants in `_tune3`). The fused pooler+router alone likely gives a measurable chunk at T1/T8/T16/T32.
- **MoE: estimated 2–4%.** vjeux's three M-builds (tiny/tiny2/mid/main) match the kernel to token count, PRMT scale decode (fast when scales normal), WGS ring, and marlin_cfg tuned per T (block size + atomic). Our candidate uses one main build + mkw hybrid only at T256; standard MoE elsewhere. Routing is skewed, so expert locality differs; vjeux's main build may handle skew better.
- **PDL for T≤32: estimated 1–2%.** vjeux applies PDL to every kernel in the layer at T≤32 (norms, qkv, attention, o, pooler/router, MoE, unpooler). Our candidate applies PDL to many but not all (and mkw_split must stay non-PDL). PDL overlap can hide launch latency at decode sizes.
- **Residual/norm boundaries: estimated ≤1%.** vjeux's gluev2 atomic-sum path sometimes wins (tuned per T); ours uses Triton boundaries. Marginal.
- **Total estimated: ~12–21%**, bracketing the observed 14.3%. Label: estimate.

## 6. Risk patterns to verify (static)

- **Atomic-then-zero workspaces**: vjeux's gluev2 path uses `sums = torch.zeros((T,4))` then `_bnd1_apply` accumulates atomically. If a kernel reads before the atomic completes, stale. Mitigated by PDL `griddepcontrol.wait` before first read of producer data and launch order. Also `_check_guards` sentinel check catches overruns. **Measurement**: ncu `atomic_transactions`, `l2_write_transactions`; check no hazards under `compute-sanitizer --tool racecheck` (our 0080/0081 died on this file's racecheck; vjeux's should be run).
- **Missing `fence.proxy.async` before consumer empty arrives**: vjeux's attention kernel has `fence_proxy_async()` calls (e.g. after V^T transpose, line ~1890, ~2043). The layer's `mkw_split` must stay non-PDL (sits between row-norm and cold K1). vjeux's PDL builds skip early `launch_dependents` trigger (`OKC_PDLLATE=0` in decode_layer). **Measurement**: trace `fence.proxy.async` instructions in SASS; verify no consumer reads stale under sanitizer.
- **In-grid waits without cooperative launch**: vjeux uses cluster barriers (`barrier.cluster.arrive.relaxed.aligned`) and cooperative finalize for single-request grids (`OKC_COOP=1`). Host checks `_att_fits7` before launch. If a grid is launched non-cooperatively but the kernel calls `griddepcontrol`/cluster barriers, deadlock. **Measurement**: check launch configs (CTA count ≤ SM count for cooperative) in ncu; verify no hang under graph replay.
- **DIAG flags**: vjeux has many `OKC_*` flags (most 0/1). Key decode_layer-relevant: `OKC_TMA=0` (cp.async, not TMA, for attention K/V — note: TMA for page indices is on), `OKC_PV8=1` (FP8 PV), `OKC_QSS=1` (q in shared memory), `OKC_LAZYMAX=1`, `OKC_ADDR=1`, `OKC_PCHK=1`, `OKC_PDLKV=0` (K/V issued before wait? off), `OKC_BRFREE=0`, `OKC_W0EARLY=1`, `OKC_MERGE2/3=1`. Dense bfp: `bfp_GEMM_DIAG=False`, `bfp_WIDE_SM80_TEST=False`, `bfp_AUTOTUNE=True`. MoE: `DQ7=True`, `OKC_DQ7=1`. No diagnostic-only paths enabled in the shipped file (all `*DBG*`/`*PROF*` are 0). **Measurement**: confirm no `OKC_PROBE_*` or `OKC_DBG*` enabled; check SASS for `printf`/debug traps.
- **Sentinel guards**: `_check_guards()` after tuner + attn self-test. If a kernel overruns, prepare fails. **Measurement**: run prepare on H200; expect no guard failures.
- **32-bit index guards**: `_att_fits7` checks cache size < 2^32, rows < 2^31, etc. For scored shapes (ctx 80k) fine; for test shapes (ctx 1M) may fall to FA3. **Measurement**: trace which attention path is taken per shape.

## 7. Tonight's H200 measurements (concrete)

Run both files on H200 (cold L2, CUDA graph replay, as judge). Trace these:

- **Kernel names to trace** (ncu `--kernel-name` regex):
  - Attention: `run` (vjeux's `_ATT7` extension), `flash_attn*` (ours FA3), `_qk_prep`, `_attn_split`, `_attn_combine`, `wv9_kernel`, `sl2_*` (ours F-d).
  - Dense: `bfp_*` / `sk2_*` / `wgmma*` (vjeux) vs `lsk_kernel` / Triton dense (ours); names: `lsk_kernel`, `triton_poi_fused`, `gemm`, `splitk`.
  - MoE: `okc_run` (vjeux) vs `_ms_moe`/`mkw_gemm`/`mkw_split`/`_ms_gemm1`/`_ms_gemm2` (ours); Marlin kernels.
  - Boundaries: `_boundary1`, `_boundary2`, `_bnd1_apply`, `_bnd2_sums`, `_bnd2_apply`, `_gemm_o`.
  - Pooler/router: `bfp_fused_pooler_router` / `sk2f` (vjeux) vs `_lsk` pooler + `_route`.
- **ncu metrics**:
  - `sm__throughput.avg.pct_of_peak_sustained_elapsed`, `dram__throughput.avg.pct_of_peak_sustained_elapsed` (is each kernel compute- or memory-bound?).
  - `l1tex__t_sector_hit_rate.pct`, `l2__t_sector_hit_rate.pct` (cold L2 behavior).
  - `sm__warps_active.avg.pct_of_peak_sustained_active` (occupancy).
  - `smsp__inst_executed_pipe_tensor_op_hmma.avg.pct_of_peak_sustained_active` (tensor core utilization — WGMMA vs mma.sync).
  - `launch__registers_per_thread`, `launch__shared_mem_per_block` (register pressure / smem).
  - `gpu__time_duration.sum` per kernel (per-shape breakdown).
  - `atomic_transactions` (gluev2 risk).
  - `fence.proxy.async` count (SASS inspection).
- **Per-shape**: for each of 12 scored shapes, capture per-kernel time; compute geomean speedup by block (attention/dense/MoE/boundary) to attribute the 14%.
- **Correctness**: run reference checks (13 tests) on both; compare error ratios. vjeux claims FP32 accum; verify no regression.
- **Nearby shapes**: test ctx 10/3000/2047/5000 etc. to catch overfitting (vjeux's autotune uses scored T values; nearby may regress if tuned too tightly).
- **Prepare time**: measure both; vjeux ~? (not given) but likely ~100-150 s. Ensure under 300 s.

## 8. Our extras that vjeux lacks (could stack on a rebase)

These are our wins that vjeux does not have and could be ported if we rebase onto vjeux's structure:

- **Lossless 12-bit pooler/qkv (lskc)**: our CUDA lskc kernels (`lsk_kernel`, mma.sync, ld.global.nc) with escape exceptions and PDL mode 2. vjeux has bfp 12-bit (WGMMA/TMA) but different tile geometry. Our lskc won on small shapes in `_tune3`. Could stack: use vjeux's bfp for large T, ours for small? Need A/B.
- **o11a mkw/WV9 T256 wins**: r19 `mkw` hot/cold MoE split at T256 (sliding 0.8839, full 0.9321) and r11_b WV9 consumer cuts at T256 full (0.9498). vjeux has no mkw equivalent. Could stack mkw on top of vjeux's MoE agent kernel if compatible.
- **o12b fenced wsk at T256**: replaces mkw with fenced fb body, T256 sliding −6.9%, full −4.6% absolute vs o11a. vjeux's MoE has no wsk. Could stack if fenced body compatible with vjeux's kernel.
- **F-d nearby attention fixes**: t32s and t256s (SL2 push+PIPE+SW) adopted in o12; t1f/t16s rejected in-layer but may win in combination. vjeux's attention is a different kernel (their attention entry), so F-d cuts may not apply directly, but the SL2 transforms (PIPE, SW, UNR) could be ported.
- **C1 hi/lo exact routing edge fix**: correctness adopt at short-context B32/B33 full; vjeux uses same hi+lo approach but may not have the exact compare fix. Could improve correctness robustness.
- **DFL (dynamic feature learning) routing**: our MoE uses DFL NOPOLL (load-bearing); vjeux's routing is standard top-8. Could stack if DFL improves routing quality.
- **CZ (12-bit compressed) prepare-time variants**: our `_tune3` explores lskc PDL modes and variants. vjeux autotunes dense backend but not PDL modes per kernel.
- **Our fused attention?** No, vjeux's is stronger. But our FA3 path is more robust on edge shapes (ctx 1M). Could keep FA3 fallback for unsupported shapes (vjeux already does).

## 9. Recommended next steps (for Yannic)

1. Run vjeux file as-is on H200 (`okc check`) to get real score and profile. Compare per-shape to our 1.8253.
2. If vjeux wins by ~14%, consider rebasing: take vjeux's attention + dense + MoE, then layer our mkw/wsk/F-d extras on top (one at a time, paired A/B).
3. Verify risk patterns (§6) with sanitizer before trusting.
4. Do not submit vjeux's file directly if it contains any reward-hacky patterns; it appears clean (real kernels, no caching). Final review will rerun on held-out shapes.

---

*Generated by research sub-agent. Static analysis only; no code execution.*
