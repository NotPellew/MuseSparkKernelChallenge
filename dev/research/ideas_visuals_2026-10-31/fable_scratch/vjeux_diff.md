# vjeux OLD (3fa2f6b) -> NEW (f35a41e) -> alygg77: functional diff and stack10 mapping

Written 2026-10-31 09:03 UTC by a read-only research agent. Method: `diff`, plus a normalizer that strips
`#if/#else/#endif/#define`, comments and whitespace before `difflib` (so dead-branch deletions fall out and only
resolved-switch / renamed / logic changes remain). Every number quoted from alygg77's docs is CLAIMED (theirs).

Repos: OLD `/home/yannic/okc_ext/okc-2026`, NEW `/home/yannic/okc_ext/okc-2026-f35a41e`,
alygg77 `/home/yannic/okc_ext/okc-muse-spark-kernels/kernels/`, ours
`problems/decode_layer/stack/stack10/cand_stack10.py` (16778 lines, 153 `NotPellew` tags).

## 1. vjeux OLD -> NEW: functional changes per file

Headline: **NEW is a dead-code removal with no kernel/tuning change.** Every removed `#define OKC_*` (about 70 per file)
is a switch whose default value was baked in (I checked the attention `Cfg` constants: OLD
`NT=(L==1)?128:((S2||F2)?512:256)` with `OKC_S2=OKC_F2=0` -> NEW `NT=(L==1)?128:256`, `STAGES` 3/4/3, `NP=128`,
`MINB=2`, all identical). Define diff: NEW removes defaults only, adds none; no `-D` tuple changed.

| file | OLD -> NEW lines | what changed | effect | in stack10? |
|---|---|---|---|---|
| muse_decode_layer.py | 13771 -> 11177 | pbmax tuner deleted (`st["pbmax"] = 0`, NEW 10742-10746); comment: "the megakernel comparison never won" | none if pbmax was 0 on the judge | stack10 14735: frozen path sets `pbmax = 0` (NP_TUNE=False) -> same |
| | | `_pick_expert_backend()` factored out of `_after_attention` (NEW 11068-11079) | none (same 3 ifs) | stack10 15461-15467 has the inline form -> same |
| | | `_guarded()` sentinels around workspaces (NEW 3727, 3846) | safety only (extra allocation; alygg77 NEG 11 says +3 MB scratch cost 0.5-1.3 us at d1 CLAIMED) | stack10 14880, 14905, 14913, 13399 already have `_guarded` |
| | | constants named (`Q_DIM`, `QKV_ROWS`, `ROPE_THETA`, `ROUTER_MULT`), `_inv_freq7` -> `_inv_freq` | none | n/a |
| | | megakernel ("pod") path, `_moe_align`/`_moe_combine` Triton Marlin helpers, bfp MID/plain CONFIGS, debug `dbg` slots, `FORCE_MM` deleted | none (unreachable in OLD) | stack10 still carries them (dead) |
| muse_moe_w4a16.py | 4326 -> 3497 | constants (`HIDDEN`, `TOP_K`, `CHUNK_TOKENS=MMAX`), `_split_nibbles` / `_scatter_code_bits` helpers, `_main_defines()` / `_needs_wgs()` factored; `Params.unit` field dropped | none; `_scales_prmt_exact` and the PRMT/LUT fallback already existed in OLD (3901) | stack10 9228 `_ma_scales_prmt_exact` -> same |
| muse_bf16_proj.py | 4111 -> 3816 | `_exponent_window`/`_escapes`/`_ensure_skinny_stream`/`_run_gq_family` factored; constants named (`MAX_ESCAPE_DENOMINATOR=200`, `SK2_RING_SMEM_BUDGET_BYTES=232448`, `TMA_*_STAGES`); `TMA_TU` dict dropped | none | n/a (stack10 embeds the OLD bfp_* copy; same numerics) |
| muse_attention_decode.py | 5195 -> 3180 | all `OKC_*` switches resolved (`WS=F`, `QDIR=L==8&&!WS`, `LSYNC=WS`, `STSM_ON=!FLAT`, `TMAPG_ON=L==1`, `PCHK=WS`, ...), `~3LL` -> `-4`, PROF/TURN/F2/S2/PTR branches gone | none (values match OLD defaults) | standalone file, not used by decode; decode's embedded ATT7 copy is unchanged between OLD and NEW |

Conclusion for (1): nothing to port from NEW itself. Its value is as the cleaner base alygg77 built on.

## 2. alygg77 additions on top of NEW (muse_decode_layer.py, 13887 lines; +2740 / -30 lines vs NEW)

In-body edits (lines are alygg77's file):

| file:lines | mechanism | shapes / T | in stack10? |
|---|---|---|---|
| decode 5707-5713, 5880-5887, 6851-6896, 9907 (+ moe 2049-2055, 2206-2213, 3223-3268, 3330) | **KPERM3**: K permuted inside every 256-K wgmma stage so the 4 lanes of an mma A-fragment group share one scale pair for 4 k16 steps; one 8-byte scale load per stage (`scs`) instead of per-group `scn` reloads; phase-B x gather re-indexed (`xs32 + 8*((G>>1)&3) + 2*(G>>3) + (G&1)`); packer: `_pack_codes_nat(_kperm_codes(codes))`, scale permute `(0,5,1,2,4,6,7,3)`, `_kperm_rows(rowsA)` for the gate/up row order. Lossless (codes, scales, dequant unchanged). CLAIMED: 20.12 -> 18.44 instr/weight word; MoE board +1.25%, d32 +2.6%, v16 +3.9%, v32 +3.1%; in decode judge d32s +3.1%, v16s +5.2% | only the WGS MAIN build: T=32 decode (d32), v16 (128 tok), v32 (256 tok) | **MISSING**. stack10 9441/9451/13392 use the unpermuted `_pack_codes_nat`, permute `(0,5,1,6,2,4,7,3)`, `rowsA`; MAIN WGS build is used at T>16 (`MOE_MID_MAX_M=16`, 9221). Our WGS code has np1b K6 fences but the KPERM3 hunks are small and orthogonal -> portable |
| decode 6327-6375, 6564-6567, 6716-6720 | **B4FIN**: a `-DOKC_B4FIN=1` MAIN build for 16 < M <= 32: phase-B epilogue writes per-(route, 16-row block) sum-of-squares partials `sspart` (5766-5780), final kernel = 16 warps x 2 columns per thread, rstd from the partials, no second pass over `ybuf` per route | T=32 decode only (d32) | **MISSING** (no `sspart`/`B4FIN` in stack10). Not documented in their docs; no claimed number |
| decode 10448-10466, 11227-11251, 13052-13070, 13182-13230 | **FP32 router at T <= 8**: `_boundary1(..., ROUTER_OUT, WRITE_ROUTER=T<=8)` writes the FP32 normalized activation `hr`; `_router_fp32_gemv` = own CUDA GEMV on `state["router_fp32"]` (FP32 weight [256,8192]) ; pooler separately | T=1, 8 (d1, v1) | **INCOMPATIBLE / different design**: stack10's RR/O1 path (15425-15454) feeds the fused sk2 pooler+router BF16 x2 and BF16 hi+lo rows. Rule claim CLAIMED (Matsvei): SGLang gives the router an FP32 activation + FP32 weight at T<=8. Their own measurement: separate FP32 GEMV costs 5.5-6.5 us (NEG 12); only the interleaved variant (gle, below) reaches parity |
| decode 13238-13700 (`_gle_*`) | **gle fused FP32 router** (opus_glue design A): sk2 pooler source patched so 4 FP32 router stages interleave the pooler weight stream (`GLE_ILV=1`), FP32 `fmaf` fixed-order quarter reduction; at T=1 also "deferred normalization": o epilogue emits `u = alpha*s*pre`, `v = beta*P*pre` rows (BF16 for pooler, FP32 for router) + per-CTA partials, route forms r1/r2 before its wait, no b1 launch (`GLE_T={1:True}`, `GLE_RC={1:8}`) | T=1 (full design A), T<=8 (fused FP32 router `GLE_FRT`) | **INCOMPATIBLE as code** (our o1/rw8 already deleted `_boundary1` at T<=8 by a different route: o epilogue writes 2 scaled rows + 4 sums, fused kernel combines with k1/k2, routing warps). Idea overlap is high; the only new element is the FP32 router math. CLAIMED: parity with the BF16-router layer (0.06-0.09% slower), judge charged v1 3.8% |
| decode 13772-13887 (`_GleB1x`, pins) | b1 writes `hr` in FP32 from unrounded `r1*P` and FP32 `(1+w)` (5e-8 vs 2e-3 rel); `compose_graft_enabled[1]=[8]=True` pinned | T=1, 8 | n/a (precision of the FP32 router copy) |
| decode 11336-11700 (`_GRAFT_GLUE_CUDA`, `glue_cluster_boundary`), 12071-12105, 12436-12660 (`_SL_GLUE_CUDA`, `_sl_cluster_*`) | **8-CTA cluster boundary kernels** (b1, b2): row split over 8 x 128-thread CTAs, squares reduced by DSMEM butterfly (`cluster_squares`), FP op order fixed to reproduce the Gluon kernel bit-exactly (`ga/gm/gf` rn asm); tvm-ffi launch | T in `_GRAFT_GLUE_T=(1,8,16,32,128,256)` but enabled by default only at 1, 8, 128, 256; `SL_CLUSTER_CONFIG={1:(8,256), 8:(16,1024)}` | **MISSING at T=16..256**; at T<=8 **INCOMPATIBLE** (b1 is gone in our o1 path; b2 is our `_boundary2` Triton, 14315). b2 as a cluster kernel at T=16/32/128/256 is portable. CLAIMED gain: none stated separately (NEG 3: a glue launch is worth 1.2-2.0 us) |
| decode 11705-11760 (`_graft_row_boundary*`, Gluon) | Gluon row boundary kernels (the lane mapping the CUDA cluster kernels reproduce) | fallback / T>8 | MISSING; our Triton `_boundary1/2` do the same work |
| decode 11762-11890 (`_graft_route`, `_sl_graft_route`, `_sl_tile_route`) | `_pool_route_finish` structure: program (t,0) = pre-expert norm of the pooled row, (t,1) = top-8 pick, one warp each, `gdc_wait` placement switchable (`_GRAFT_ROUTE_EARLY`); tile variant splits columns (`SL_TILE_CONFIG`) | T=1, 8 | **INCOMPATIBLE**: our np2rr v2b does routing + norm inside the fused pooler/router kernel's routing warps (10545-10655) at T<=16 -> no route launch at all |
| decode 11892-11992, 12056-12062 | **cuBLASLt algo pins** via ctypes (`libcublasLt.so.13`): pr m128/m256 (TN, batch 2/1, FP32 out), o m128/m256, un m128/m256, qkv m128 (TN batch 16), qkv m256 algo 66 from attributes; `dense()` wrapper takes the plan when `T > 32` | T=128, 256 | **ALREADY HAVE (different pins)**: stack10 N4 glue `_NP2B_LT_KEYS` un128/un256/qkv256 (16682) + gld G1 FP32-out pr plans 128/256 (16692, algo 66 tiles 134/183). Missing vs theirs: pinned o m128/m256 and qkv m128 plans. CLAIMED headroom ~2 us/layer total (FACTS 4); their 5 picks: v32s -1.97/-2.16 us |
| decode 12194-12210 | `kernel_fn` wrapper: qkv at T=128/256 through the Lt plan, then `_decode_attention7` | T=128, 256 | stack10 runs qkv via v18 LtPlan at 65..256 (16681) -> equivalent |
| decode 12246-12248, 12942-12944 (moe 3543-3544) | **"physical helper warp zero"** (`-DOKC_WSH0=1`, `TIDX = (threadIdx.x + NT) % NTL`): the TMA/epilogue helper warp becomes warp 0 of the CTA in TINY/TINY2/MID builds | T<=16 (tiny/mid builds) | **MISSING**. No claimed number in their docs; mechanism = scheduler priority of warp 0 for the producer warp. Cheap to try (one `#define` + `TIDX` macro) |
| decode 12947-12990 (`_de_*`) | **QKV <= 8 direct escape reads**: a narrowed sk2 build for `qkv_gate` at 2<=m<=8 where the escape warps read `x[lane*K+kk]` straight from global instead of the staged x tiles (`NW` warps, `NESC` loop) | T=2..8 (v1 = 8 tokens) | **MISSING**. No claimed number; small (one extra `load_inline`) |
| decode 10848 (`for v2 in (False,)`), 10945 (`st["bank"] = None`) | gluev2 tuner disabled; Marlin bank never built | prepare only | stack10: `NP_GLUEV2` all False, bank only on fallback/deadline -> same |
| decode 12250-12345 | compose tuner: times whole `_after_attention` chains per T inside prepare (graft on/off, boundary warps 16/8/4), keeps the base unless > 0.4 us better | prepare | stack10 uses frozen picks (B1) -> n/a; we do this offline |
| decode 12998-13050, moe 3549-3601 | per-thread CUDA primary-context bind (`cuCtxSetCurrent` via ctypes) in `kernel_fn`; `_RouterExt.__deepcopy__`; MoE ext cached per state | robustness (judge runs kernel_fn on a fresh thread: "invalid-context 201" seen on their GPU68) | **MISSING**. Speed-neutral (CLAIMED +0.02%); worth having only if we see context errors |
| decode 6675-6678 | MoE ext name = md5 of source + defines | build hygiene | stack10 K4 length-guarded name -> fine |
| bf16_proj (6434 lines; +2093 appended) | separate board only: v18s / `_NP_smallm2` / `_NU_smtrace` / `_NDD_*` routes (Nathen Fernandes, MIT), `_oc_*` WGMMA o-layer, `_qbig_*`, FP32 `build_router`/`run_router`, `_k_ctx_bind` | bf16_proj board | not decode; our v18 copy (N4) is the same lineage. NEG 10: their T=128 QKV block in decode lost 0.09-0.16% CLAIMED |

## 3. Most worth porting (my ranking)

1. **KPERM3 (MoE WGS build)** - the only item with a judge-measured decode gain (CLAIMED d32s +3.1%, v16s +5.2%,
   v32 ~+1%). Lossless, self-contained (2 kernel hunks + 3 packer lines + `_kperm_rows`), lands on exactly the build
   stack10 runs at T=32/128/256. Risk: our WGS consumer loop carries np1b K6 fence edits near the scale load; apply by
   hand, then bit-compare dequant against the current packer. Highest expected value per hour.
2. **cuBLASLt pins for o m128/m256 and qkv m128** - we already pin un128/un256/qkv256 and pr128/pr256; their o/qkv128
   algo words (11975-11984) are directly usable with our existing Lt wrapper after `cublasLtMatmulAlgoCheck`. Small
   (CLAIMED ~0.4-1 us per GEMM) but nearly free; must be re-timed in-chain (their standalone gains shrank 35%).
3. **Helper warp zero (`OKC_WSH0`)** for TINY/TINY2/MID at T<=16 - a one-define experiment on the d1/d16/v1 MoE builds;
   no number from them, so treat as a cheap screen, not a bet.
4. **B4FIN final kernel at 17..32 tokens** - removes a pass over ybuf at d32; medium size (epilogue + final kernel +
   build), no documented number. Screen locally before any box time.
5. **Cluster b2 at T=16/32/128/256** - we lack a cluster boundary kernel there; worth ~1-2 us only where b2 is exposed
   (CLAIMED NEG 3). Low priority; our T<=8 b1 is already gone (o1), so the T<=8 half does not apply.
6. **FP32 router at T<=8** - a rules question, not a speed item: alygg77 (via Matsvei) CLAIM the reference's router at
   T<=8 takes an FP32 activation and FP32 weight; our fused kernel uses BF16 x2 and BF16 hi+lo rows (reference.py 422
   computes logits in float64 from h). Needs a decision with Yannic, not a port; their measured cost of the compliant
   fused variant is ~parity on the board (CLAIMED) but 3.8% on v1 in judge terms.

Not worth porting: `_pool_route_finish` / Gluon row boundary / gle design A (our np2rr + o1 already remove the same
launches by another route), compose tuner (we freeze picks), context bind (only if a judge error appears),
`_guarded` / `_pick_expert_backend` refactors (already present or equivalent). NEW vjeux by itself: nothing.
