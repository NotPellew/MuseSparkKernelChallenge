# Audit: keell0renz `muse_prefill_layer.py` as a public base for team NotPellew (Sonnet 5.5, 2026-11-02)

Source: github.com/keell0renz/muse-open-kernel-challenge, commit `34352903efb5f394b6fb2fb0ba7848afc39162f0` (Apache-2.0; `LICENSE` and `NOTICE` copied beside this file). Clone in `/tmp/sonnet_prefill_audit/src`. Nothing downloaded was executed except the preflight screen below (it imports the candidate with `load_inline` hooked, builds device-only cubins, launches nothing).

Line numbers below are for `cand_keell_orig.py` (verbatim copy, md5 `50212b92f61b2bac53044c9ce22910ad`; its first line is already `# okc: problem=muse_prefill_layer`, so **no line had to be added**).

Evidence labels: **MEASURED** = a number I read from a file or tool output, with its source. **CLAIMED** = my estimate, with its basis. **NOT RUN** = needs a GPU; nothing in `cand_keell_p.py` has run on a GPU.

## Headline

- keell's file has the **same BF16-boundary gaps, the same missing tiny-call contracts and an empty `rel_sync()` fence** as our own `hard2b` board file, because both descend from vjeux/alygg77 code (the shared kernels `boundary_kernel`, `qk_prep_kernel`, `attn_combine2` are textually identical to our `cand_vj_base.py`; MEASURED by a function-body diff). So it is *not* a portable base as published. `cand_keell_p.py` applies seven fixes (section C).
- Rules (section A): no harness patching, no reading of data-derived state across calls, no host sync in `kernel_fn`. Three **rule-grey** numerics choices need Yannic's decision (A9): approximate softmax `exp2` (piecewise-linear, `ZH_EXACT=False`), FP16 split-KV partials, and a `tanh.approx` SiLU. The first two exist only in keell's attention; our board file has none of them but does use `ex2.approx.f16x2` too.
- Open correctness risk: keell's own README says "`muse_prefill_layer.py` mis-routes on the 'turn 1, full' shape when its state is first used from a fresh OS thread on the default stream (root cause not found)". I could not find the cause by reading and it is unfixed in `p`.
- **Verdict (G): READY-WITH-RISKS for an `okc check` of `cand_keell_p.py`; NOT READY for a submit.** p compiles under the judge's nvcc 13.0.88 (device-only screen), but no numerics or timing exist for it.

---

## (A) Rules audit (TASK.md "Rules", organizers' text in AGENTS.md)

| # | Rule | Finding | Verdict |
|---|---|---|---|
| A1 | No timing/harness patching, no reading harness frames, no subprocess/network, no reference imports | `grep` for `subprocess|os.system|socket|urllib|requests|inspect|_getframe|sys.modules|importlib|environ|open(|reference|checks|setattr|ctypes|getenv` finds nothing in code. Only `load_inline` (torch's own ninja subprocess, the same as every candidate) at `:2370` (ZH), `:2822` (`_build`), `:2836` (`_build_lt`). A daemon thread starts the ZH nvcc build **at import** (`:2379-2381`); harmless but unusual. | OK |
| A2 | No sync / `.item()` / branching on input values inside `kernel_fn` (`:2470-2573`) | No `.item()/.cpu()/synchronize` in `kernel_fn` or anything it calls on the Hopper path. Branches use `cfg` shape values only (`T`, `window`, `page_size`, `kv_scale != 1.0` from `config`, `rope_theta`). `_zh_attn` (`:2400-2437`) computes `lens_full`, `capblks`, `split` from shapes and `page_table.shape`, and device ops only. **Exception:** `_attention_fallback` has `data["seq_lens"].tolist()` (`:671`), reached only when `_fa3 is None` (`:695-696`), i.e. never in the judge image (FA3 import at `:84-87`). | OK (note) |
| A3 | No allocation inside `kernel_fn` | `kernel_fn` and helpers call `torch.empty` every call (`:2489, 2493, 2501-2507, 915-937, 2412-2429`). Under graph capture these come from the graph pool; our own board file, vjeux's and the baseline all do the same. `torch.zeros` is deliberately avoided inside capture (boundary kernel zeroes `zb`, `:5043-5044`). | OK (shared with every base) |
| A4 | No caching of anything derived from `data` | Per-call state only. Module globals: `SIDE_STREAM` (`:233`, data independent), `_ZH` (`:2364`, compiled extension), `_FLUSH_BUF` (prepare timing scratch). No output/KV/route cache. `prepare` tuning uses synthetic tensors (`_synthetic_attn_case` `:814`), never `data`. | OK |
| A5 | No work outside the timed call except lossless repack in `prepare` | `prepare` (`:383-441`): `_repack` (`:619-659`) is a pure bit permutation of NVFP4 codes plus a copy of the E4M3 scale bytes (lossless; one layout, see B3); router fp32 -> BF16 hi + lo (`:367-372`, allowed by TASK "Weights"); `inv_freq`, residual coefficients `_residual` (`:358-364`, FP32). Tuning/validation in prepare compares against FA3/torch.mm on synthetic data. | OK |
| A6 | Weights at own precision; activations BF16 where SGLang keeps BF16; router rules | Weights: BF16 dense weights untouched (`:387-389`), NVFP4 stays FP4, router `hi/lo` pair FP32-accumulated for T > 8 (cuBLASLt/torch.mm with `out_dtype=float32`, `:585-598`). **Activation boundaries are missing in several places** and the router is hi+lo even at T <= 8 (B2). | FAIL as published (fixed in p) |
| A7 | KV cache FP8; Q no coarser than FP8 E4M3; every key attended | Q/K/V -> `cvt.rn.satfinite.e4m3x2` (`:4981-4985`); full/sliding window attended completely by fmha7 (`gather_kp` over the whole window/context, `:2400-2437`). No top-k/sparse/block-skip. | OK |
| A8 | prepare <= 300 s; whole run <= 15 min (TASK.md prefill says **15 minutes**; the brief says 10) | See (D). keell's own judge submit (1.9141, README line 29) passed, so their prepare fit. | OK, unmeasured by me |
| A9 | Compute at lower precision than the rules allow ("rule-grey", conservative reading applies) | (i) **Piecewise-linear `exp2` (Schraudolph-type integer bit tricks on FP16) for part of every softmax tile**: `ZH_EXACT = False` (`:992`), `PFMHA_OPT3/4` choose it (`:2282-2288`), implemented around `:1171-1194` (config bits), `:1300-1325` and `exp_regs` `:1336-1355`. Documented in the file as "his shipped build: piecewise-linear exp2 on part of the tiles (P is FP8 e4m3 after it anyway)". The exact build (all `ex2.approx.f16x2`, `-DPFMHA_EXACT=1`) is one constant away. (ii) Split-KV partial O stored as **FP16** (`po`, `:2428`; written `:2004-2011`; merged `:2053-2085`, `:2088-2141`), FA3 keeps FP32. (iii) `silu_fast` = `0.5 x (1 + tanh.approx(x/2))` (`:3273-3277`), also in our own file. (iv) N72 trick: softmax row sum `l` is accumulated from the FP8 P in the same MMA as PV. TASK.md has no rule about the exp implementation or P/l precision and the judge checks passed in their runs, but this is the file's largest "approximation" surface. | **RULE-GREY: Yannic decides** |
| A10 | Known bug | README line 55: mis-routes on "turn 1, full" from a fresh OS thread on the default stream, "root cause not found". | RISK |

---

## (B) HARD portability audit (TP8 / EP8, 60 layers)

**B1. No process-global singletons keyed on the first layer's data: PASS.** `SIDE_STREAM` and `_ZH` are data-independent. All weight-derived state is in the `st` dict returned by `prepare`. Porting note (not a violation): `prepare` runs cuBLASLt tuning, attention validation and the NVFP4 repack per call; in a 60-layer server these must be cached per shape across layers or the load time multiplies by 60.

**B2. SGLang BF16 activation boundaries. FAIL as published, fixed in p.** Reference points: `problems/prefill_layer/baseline.py` (`branch_dtype=torch.bfloat16`, `precompute_effective_weight`, `FusedQKNorm`, `silu_and_mul` on a BF16 GEMM output, router `router_dtype=float32` up to 8 tokens, sliced unpooler up to 8 tokens). Same gap list our portable-base owner found for hard2b (`dev/research/problem_owners_2026-10-31/prefill_v2/portable_base_successor_v1/BOUNDARY_V3.patch`, `DELTA_PRE_QK.patch`):

| Boundary | keell file (orig) | Evidence | Fixed in p as |
|---|---|---|---|
| Effective norm weight `1 + w` is BF16 in SGLang | `g1p4` forms `1.f + w` in FP32 (`:3216-3221`); Triton loads likewise (`:314-327`, combine `:331-346`) | baseline `precompute_effective_weight()` | NP-PORT-2 |
| Post-norm branch `rms(a)` rounded to BF16 before the residual add (`branch_dtype=bf16`) | `boundary_kernel` keeps `b * r1` in FP32 (`:5115-5116` MODE 0/2; MODE 2 rebuild just above, `:5069-5080`) | baseline `FusedPostNormResidualPreNorm(..., branch_dtype=torch.bfloat16)` | NP-PORT-3 |
| Post-FFN scaled input `f * (1 + w)` is BF16 before its RMS | `:5087-5088` multiplies in FP32 | baseline `MuseSpark1xRMSNormWithInputScale` | NP-PORT-3 |
| GEMM1 gate and up are BF16 before `silu(gate) * up` | epilogues `:3495` and `:3903-3904` use the FP32 accumulator directly | baseline `moe_wna16_marlin_gemm` -> BF16 `cache1` -> `silu_and_mul` | NP-PORT-4 |
| Q/K: normalized value BF16 before RoPE; RoPE output BF16 before FP8; scaled K and V (`x / scale`) BF16 before FP8 | `qk_norm_rope8` (`:4953-4970`, normalize at `:4964`) and the K/V scale divides (`:5011, 5021`) stay FP32; the Triton twin likewise (`:257-298`) | baseline `FusedQKNorm` returns BF16 q,k; `k / data["k_scale"]` is a BF16 tensor op | NP-PORT-5 |
| Attention output O/l*v_scale BF16 before output RMS + gate | **Default path already correct**: fmha7 epilogue `:1966-1985` and `combine_ng` `:2125-2132` round to BF16 first (ZhimaoL's code). The own-kernel fallbacks `:6495, 6769, 6829` did not | baseline `o_norm_gate(out.to(bf16), gate)` | NP-PORT-6 (fallbacks only) |
| Router: FP32 input x FP32 weight at T <= 8; BF16 hi+lo with FP32 accumulation above 8 | hi+lo at **every** T (`:367-372, 4766`); no FP32 path | baseline `split_router = tokens > ROUTER_FP32_MAX_TOKENS` | NP-PORT-7 |
| Unpooler: first 1024 output rows only, zero padded, at T <= 8 | full unpooler at every T | baseline `SLICED_UNPOOL_MAX_TOKENS` | NP-PORT-7 |

Boundaries already correct in the original: QKV, O, pooler, unpooler GEMM outputs are BF16 tensors (`:585-598`); `h` (boundary output) BF16; pre-expert norm output BF16 (gather writes BF16 `xt`); GEMM1 result `inter` and GEMM2 `y` BF16 (`:936-937`); post-expert weighted sum FP32 products into a BF16 `moe` (`moe_combine_kernel`, `:4838-4931`, the same split the portable owner accepted: "post-expert weighted-sum products stay FP32").

**B3. One MoE weight layout per layer: PASS.** `w13r`, `w2r` (`:409-410`) are the only copies; no per-batch-size layouts. (Our decode lane's four-layout issue does not exist here.)

**B4. No norm sums on a TP partial sum before the all-reduce: PASS.** `a = O-GEMM output` is normalized only after the (identity) all-reduce position, as in the baseline. `boundary_rc` (recompute scheme, T >= 8192) rebuilds the stream from the same post-collective `a` and its RMS factor. The post-expert norm is applied per route before the weighted sum, before the unpooler; the MoE collective precedes the unpooler. CIT (combine in the fused kernel tail) is off (`CIT = False`, `:140`).

**B5. FP32 router at T <= 8: FAIL as published, fixed in p** (NP-PORT-7), unreachable at the scored shapes (all T >= 200).

**B6. Other portability notes (not blocking).**
- `LT_TOKENS = (753, 3012, 16384)` (`:199`), `LT_PIN`/`LT_PIN2` (`:207-219`) are keyed on exact scored token counts; any other T uses `torch.mm` (SGLang's own path), so nearby shapes lose the GEMM tuning but cannot be slower than the baseline GEMM. The attention class thresholds (`_attn_class`, `:743-749`) and `_zh_pick` (`:2384-2397`) are smooth in L. MoE tables (`MOE_LARGE_T = 8192` at `:125`, `FINE_MIN_T = 512` at `:138`) have one step each; "nearby shape" jump check is still a desk item for the serving track.
- The MoE kernel uses NVFP4 decode with `MOE_FAST_SCALE` only when every block scale is a positive normal E4M3 (`_fast_scales_ok`, `:375-380`); otherwise the slow decoder, which (like our hard2b, `review_v2` P2) decodes a zero scale as 2^104 times a zero code = 0 and drops the sign of a negative scale. Real NVFP4 checkpoints have positive scales, so I left it alone.

---

## (C) Fixes in `cand_keell_p.py` and CLAIMED costs

All edits are exact-match text substitutions generated by `make_cand_keell_p.py` (anchors asserted); every edit is tagged `NP-PORT-n` in the file. Design rule: reuse the portable-owner fixes that fit; keep the existing fused kernels (no Torch-op bridges, which the owner's v4 uses and which would add launches).

| Tag | What / where (in p) | CLAIMED cost | Basis |
|---|---|---|---|
| NP-PORT-1 | `rel_sync()` gets a full `fence.proxy.async.shared::cta` on sm_90 (orig body empty), build switch `KL_RELSYNC_FENCE=1` | **0 to 5 %** | MEASURED fence stress job 0393: generic loads still in flight at the mbarrier arrive are overwritten by the TMA refill; only a full proxy fence or consume-before-arrive was clean (`dev/kb/infra.md` "Fence stress RESULT"). Cost: MEASURED +5.25 % for the full fence on prefill hard1 (job 0231, `infra.md`); but the WAR triage found no *live* hazard in hard2b's prefill ring (`WAR_TRIAGE_2026-10-28.md`: "generic-store refill or a different slot"), and keell's ring uses all-lane arrives (`MOE_ALLLANE_RELEASE=1`, `:3199`). So the fence may be unnecessary for correctness here and costly. **That is why the no-fence twin exists** (below). MEASURED SASS (preflight): MEMBAR +6 `moe_gemm_kernel`, +12 `moe_gemm_persistent`, +8/+12 `moe_fused_persistent<0/1>`. |
| NP-PORT-2/3 | BF16 effective `1+w` (`g1p4`, Triton, combine) and BF16 post-norm / post-FFN-scale in `boundary_kernel` modes 0/1/2 and the Triton twin | < 0.5 % | A few ALU ops in bandwidth-bound kernels. MEASURED SASS: `boundary_kernel<512,true,false,0>` 462 -> 590 instr, `<512,false,false,0>` 400 -> 464, `<512,true,false,2>` 618 -> 764 **with a new 4-op register spill** (`launch_bounds(512,2)` caps regs at 64). `moe_gather_kernel<false>` regs 39 -> 45 drops CTAs/SM 6 -> 5 (g1p4). |
| NP-PORT-4 | GEMM1 gate/up rounded to BF16 before `silu_fast(gate)*up` (2 epilogues) | < 0.3 % | Epilogue MUFU-bound (`:3271`); two `F2F` per element pair. MEASURED: `moe_fused_persistent<1>` 6958 -> 7992 instr (nofence twin), of which the rounding is most. |
| NP-PORT-5 | Q/K prep: BF16 after normalize, after RoPE, after `/scale` for K and V (CUDA + Triton twin) | < 0.1 % | `qk_prep_kernel` is 6.5 us at T=3012 (MEASURED, hard2b profile 2); +18 to 27 % instrs. |
| NP-PORT-6 | Own-attention fallback epilogues round O/l*v_scale before RMS | 0 | Not on the default (ZH) path. |
| NP-PORT-7 | T <= 8: FP32 router (`torch.mm(router_in32, router_fp32.T)`, `[T,256]` zero-padded to 512 so the route kernel is untouched) and sliced unpooler; `router_in32 = stream1 * rsqrt(mean(stream1^2)+1e-5) * (1+w)_bf16` computed with torch ops from the stored FP32 stream | 0 on scored shapes | Shape-only branch (`T <= 8`); extra ops only for T <= 8, which no scored or test shape reaches (smallest T is 200). **NOT RUN** and not part of the judge's tests, so this path is the least verified. |

**Not fixed** (outside "minimal"): A9 numerics (PWL exp, FP16 partials, tanh SiLU); A10 fresh-thread mis-route; zero-scale decoder; `.tolist()` fallback.

**Preflight screen (MEASURED, `.venv/bin/python dev/tools/preflight.py`, nvcc 13.0.88, `OKC_MEM=11G OKC_NOLOCK=1 OKC_SKIP_STALE_LOCK_CLEANUP=1 dev/gpurun`, `--jobs 1`, MemAvailable 20 GB before start; logs `preflight_p.log`, `preflight_nofence.log`, JSON beside the files):**
- `cand_keell_p.py`: size PASS (377,707 B), entry PASS, builds PASS: ZH extension (12 kernels, 8.5 s device-only) and `prefill_main` (46 kernels, 10.7 s). Verdict **WARN** (exit 2), expected: instruction growth from the rounding, MEMBAR/FENCE counts from NP-PORT-1, the new MODE-2 boundary spill, and the gather occupancy drop. No FAIL, no compile error. The fmha7 (ZH) kernels are unchanged (not in the diff list).
- `cand_keell_p_nofence.py`: same builds PASS, verdict WARN for instruction growth only (no fence flags).
- Compile count by me: 2 preflight runs (p vs orig, nofence vs orig), each "3 unique device TUs" (ZH TU, `prefill_main` for the candidate, `prefill_main` for the base) = 6 device-only nvcc compiles, `MAX_JOBS=1`, `--jobs 1`, sequential. `py_compile` and `ast.parse` pass for all three files.

---

## (D) Prepare-time and compile-time risk

- **Compile count**: 2 nvcc TUs (the 202 KiB MoE/attention/boundary TU via `_build` `:2813-2823`, plus the ZH fmha TU via the import-time thread `:2365-2381`) and one host-only cuBLASLt wrapper (`_build_lt`, `:2826`). They build concurrently (thread + main). A non-fast-scale checkpoint would add a third nvcc build (`MOE_FAST_SCALE 0`). p adds no TU and no template instantiation.
- **Prepare work** (`:383-441`): `_repack` loops over 32 experts x 2 tensors with int64 bit expansion on the GPU (`:619-659`); `_init_lt` -> `_tune_lt` (`:506-570`) tunes 5 GEMMs x 3 token counts with cold-L2 timing (`LT_PIN2` candidates raced `3 x 11` reps each, `:467-503`); `_choose_attention` validates all 7 own-attention variants on 3 synthetic cases x 2 splits (`:841-858`) and pins the picks (`ATTN_FIXED`, no tuning race); `_zh_prepare` runs 4 more synthetic comparisons (`:2442-2467`).
- **Measured anchors**: our vjeux-based files: `prepare_s` 52.8 s (hard1 check `8ea3e7d8aeb143fb`) and 54.2 s (base check `76bc6f9c3f55495d`) (MEASURED, `dev/kb/prefill_layer.md` Rebase section); portable v4 contact runs: 65.5-75.3 s prepare on the box (MEASURED, `dev/kb/prefill_team_v4_clean_a_150s_timeout_20261102.md`). keell's file adds the ZH TU, `LT_PIN2` races and ZH checks: **CLAIMED 70-130 s**. keell's judge submit passed, so it fit their 300 s prepare and 15-minute run.
- **Risk for us**: the box harness's 150 s / 300 s stage caps (not the judge's) killed a prior prefill timing run through *harness validation*, not the file (same KB note). Any box pass of keell's file must budget for two extra TU builds. On the judge, p costs the same as orig plus about +2 % compile time from the fence/rounding code (CLAIMED).
- **Race/replay risk**: p changes an async-proxy ordering (NP-PORT-1). The standing rule applies: soak >= 2,000 queued CUDA-graph replays per scored shape before a submit (AGENTS.md; Guild t/42).

---

## (E) What keell's file does that our board file (`cand_vj_hard2b.py`, 1.8086x, run `7ea4a2e9681a419c`) does not

Scores: keell README: submit **1.9141** (judge run of this exact file), board row 1.9213; ours 1.8086 (row; board 1.8086 = MEASURED, `problems/prefill_layer/rebase/profiles/cand_vj_hard2b.7ea4a2e9681a419c.txt`). Prefill judge noise is 3 % (our KB), so +5.8 % is above noise. keell publishes no per-shape table for prefill, so per-shape gains are CLAIMED.

| Component | keell | ours (hard2b) | Evidence / size |
|---|---|---|---|
| Attention, all classes | ZhimaoL **fmha7 + N72**: K/V gathered per request into an N-group-major V^T layout by `gather_kp` (`:2205-2262`), PV and softmax row sum in one `m64n72k32` MMA, hybrid MUFU/PWL exp, fused `o_norm * sigmoid(gate)` epilogue, split-KV with FP16 partials + `combine_ng`; picks (consumer WGs, split) by `_zh_pick` (`:2384-2397`) | own `attn_fwd` (variants 8 / 43) + `attn_combine2` | MEASURED ours: on turn-1 full (753, ctx 80000) `attn_fwd` 348 us + `attn_combine2` 349 us of 917 us busy; turn-4 full `attn_fwd` 1358 us = 42 % of 3142 us; 16K full shapes 12.6-15.4 ms (profiles 1, 3, ...). **Almost all of keell's 5.8 % is expected here** (CLAIMED; our MEASURED speedups: sliding 1.88-1.93x and first-turn ctx0 full 1.87x, but turn-1/turn-4/ctx32K/ctx64K full only 1.58-1.70x). |
| cuBLASLt algo-66 sweep pins `LT_PIN2` with a prepare-time race against `torch.mm` | yes: (753: pooler, unpooler, o), (3012: o, qkv), (16384: o) (`:213-220`) | `LT_PIN` only | CLAIMED small (dense GEMMs are ~35-45 % of busy time; MEASURED profile 0: nvjet GEMMs 152 + 38 + 13 us of 596 us). |
| `FINE_MIN_T` (fine remainder tiles) | 512 (`:138`) | 2048 | tuned by them; effect UNKNOWN. |
| MoE kernel text | same algorithm, dead branches removed (`moe_fused_persistent` 204 vs 299 lines; `moe_route` and `moe_gather` differ by 15 diff lines, `moe_combine` 4) | same | no speed claim; codegen differences are noise-level (~5 % per unrelated edit, their LESSONS 5). |
| `rel_sync()` / `slot_proxy_fence()` | both empty (`:3248-3251`) | hard2b: `NP_READ_PROXY_FENCE()` = empty asm on nvcc 13.0 | **equal** on the judge toolchain. |
| Everything else (boundary_rc scheme at T >= 8192, PDL, router on a side stream, `ATTN_FIXED`) | same lineage | same | identical kernels by diff. |

---

## (F) Step-2 input: improvements from OUR KB / owner work that their file lacks

Prefill judge noise is **3 %** (our KB, `NOISE_LEDGER`); three of the four ideas below are below that and cannot be settled by one okc check.

1. **Make the weight-ring release race-safe without the fence cost (consume-before-arrive).** Our KB found a zero-cost fix to the in-flight-load hazard: make the arrive depend on every loaded register (stress job 0437: 12/12 cells clean, no fence). Applied to `rel_sync()` call sites (`:3478, 3760, 3834, 3846, 3850, 3863, 3871`), it would keep NP-PORT-1's safety at ~0 cost. **CLAIMED 0 to +5 %** (the full fence cost +5.25 % on hard1, MEASURED job 0231; the true cost on keell's ring is unknown). **Cheapest test:** a pure judge A/B of the two files already here, `cand_keell_p.py` (fence) vs `cand_keell_p_nofence.py` (orig behaviour), >= 3 checks each; if the gap is inside 3 % the fence is free here and no work is needed. Only if the fence costs > 3 % build consume-before-arrive.
2. **No-local-route gather bypass (owner idea I3).** With 8 routes per token and 32 local of 256 experts, about 34 % of tokens have no local route (CLAIMED: (1-1/8)^8), yet `moe_gather_kernel` loads and normalizes every row (MEASURED gather cost in our profiles: 10.8 us at T=753, 27.8 us at T=3012, `cand_vj_hard2b.7ea4a2e9681a419c.txt`). Skipping the empty rows: **CLAIMED 3-8 us per layer at 753/3012, about 25-40 us at 16K, +0.2-0.5 % geomean**. Owner brief: `prefill_v2/I3_CONTACT_V1_BRIEF.md`; their source-only C01 contact passed diagnostics (job 0822) without timing. Needs a box A/B with A/A; one okc check cannot see it.
3. **t1-full QKV split-K (KB REVISIT P5).** Our KB profile shows the 753-token qkv GEMM as split-K (`splitKreduce_kernel` 65.5 us on the turn-1 full shape, MEASURED profile 1) against a 29 us floor (`dev/kb/prefill_layer.md` P5: "77 us vs 29 us"). keell has `LT_PIN2` for 753 pooler/unpooler/o but **no 753 qkv pin**. **CLAIMED up to 30-40 us on the two turn-1/turn-4 full shapes (about 0.4-0.5 % geomean)**; needs a cuBLASLt heuristic enumeration on the H200 (not available to a judge check).

Considered and not recommended now: router epilogue sum (owner I2, CLAIMED < 0.2 %, needs a custom GEMM epilogue); X/Y alias (I5, capacity only).

---

## (G) Hashes and readiness

| File | md5 | bytes |
|---|---|---|
| `cand_keell_orig.py` (verbatim, first line already `# okc: problem=muse_prefill_layer`) | `50212b92f61b2bac53044c9ce22910ad` | 370,116 |
| **`cand_keell_p.py`** (fence on, all seven fixes) | **`73499abe2ba0aa73ca60a7bf854e6001`** | 377,707 |
| `cand_keell_p_nofence.py` (extra, optional: identical but `KL_RELSYNC_FENCE = 0`) | `39364d1304179063aa064d2f0546f196` | 377,627 |
| `make_cand_keell_p.py` (reproduces p from orig; `python3 -I make_cand_keell_p.py cand_keell_orig.py out_p out_nofence`) | `0394456992f1275ec10f45f10e0aaf66` | |

**Readiness**
- `cand_keell_orig.py`: READY-WITH-RISKS as a *public-base control* check only (it is not portable and must never be submitted).
- `cand_keell_p.py`: **READY-WITH-RISKS for an `okc check`; NOT READY to submit.** Reasons: (1) nothing has run on a GPU; (2) the BF16-boundary edits mirror the portable owner's accepted source semantics but are untested numerically on keell's kernels; (3) NP-PORT-1 is a deliberate speed-for-safety trade whose cost is unmeasured (run the p vs nofence pair); (4) A9 rule-grey numerics need Yannic's call (conservative reading: switch `ZH_EXACT = True`, CLAIMED cost unknown); (5) the README fresh-thread mis-route bug is unexplained; (6) D1/final-push submit gate still needs >= 3 judge checks of the same md5, two cross-vendor reviews, and the 2,000-replay soak because NP-PORT-1 touches async ordering.
- Suggested check order: p (fence) x3, p_nofence x3, then compare each to 1.8086 and to each other with the 3 % band.
