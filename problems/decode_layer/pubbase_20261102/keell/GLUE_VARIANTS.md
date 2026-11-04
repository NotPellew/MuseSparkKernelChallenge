# Small-T glue variants on p3_sow6 (2026-11-02/03, Opus sub-agent)

Base: `cand_keell_p3_sow6.py` md5 `68f7db0ff4729299fe171d0c05437820` (judge 2d1e5d4a 2.1159). Each variant = base + ONE
exact-once patch, generator in `glue_v/` (shared machinery `glue_v/gen_common.py`, base md5 asserted, refuses to
overwrite). Labels: MEASURED = judge profile / local receipt; CLAIMED = estimate with basis. Portability: no variant
touches the FP32 router at T <= 8, any BF16 boundary, the MoE layout, the all-reduce order or the gathered width; no
WGS MoE kernel change.

## V2: cluster boundary 2 at T <= 8 — `cand_keell_p3_sow6_v2.py` md5 `f5d5c02b7abd0e606655a73d24794c96`, 897,632 B

- Patch (`glue_v/make_v2.py`): `_graft_after_attention` drops the `T <= 8 or` short-circuit in front of
  `_graft_boundary(post=True)`. At T <= 8 the [1, T, 8192] BF16 all-gather buffer (unpooler writes its 1024 columns in
  place) now goes to the file's own `b2c` (8-CTA cluster, DSMEM reductions, `glue_cluster_boundary<4,32,POST=true>`),
  the kernel T = 16 already uses; it is built at every prepare (`_graft_glue_module()`), so no new build. FP32 / split /
  1024-wide branches still fall back to Triton `_boundary2`.
- N2b: b2c reads all 8192 gathered columns after `griddepcontrol.wait` (no tail statistic, no zero-tail shortcut);
  pre-wait it reads only s1 (boundary 1's output), gates and norm gains, like `_boundary2`. BF16 boundaries identical:
  bf16(f), bf16(bf16(f) * bf16(1 + w_post)) before the sum of squares, bf16(post-norm) before beta2, FP32 s2,
  bf16(1 + w_next), BF16 out.
- Local (MEASURED, sm_120, device code cut verbatim from the generated file, `glue_v/local_v2_b2c_test.py` ->
  `glue_v/local_v2_b2c_test.json`): 36 cases (T = 1, 2, 4, 8 x zero / nonzero / x300 tail x 3 weight seeds) vs the
  file's Triton `_boundary2`: out BF16 max 1 ulp, at most 0.012 % of elements differ; s2 max rel diff 2.0e-7; rel-L2
  vs an FP64 emulation 1.7117e-3 for both kernels (identical to 4 digits). 240 queued CUDA-graph replays bit-identical to
  eager. Dispatch: v2 sends T = 1 / 8 gather buffers to b2c, FP32 / 1024-wide / S = 2 return False (Triton), p3_sow6
  keeps the short-circuit.
- Preflight vs p3_sow6 (judge nvcc 13.0.88): PASS, device code IDENTICAL (88 kernels) — the glue module is a tvm-ffi
  build outside the preflight set; its source is unchanged (`cand_keell_p3_sow6_v2.preflight.{log,json}`).
- CLAIMED: d1s / d1f / v1s / v1f −0.8 to −1.7 µs each; nothing else moves. Basis: profiled spans in 2d1e5d4a, Triton
  `_boundary2` 4.6-5.1 µs vs the same-template cluster b1 2.9-3.2 µs at T = 1 / 8 (b2c adds one BF16 multiply per
  element); one row per CTA (8192 columns, ~110 KB of loads, two CTA-wide reductions) becomes 8 CTAs per row. The low end
  allows for b2c spans of 4.8-5.6 µs seen at T = 16 (they include waits on the unpooler tail). Board (headroom table
  weights): +0.3 to +0.6 %, below the 1 % decode noise band for one check.
- Async: no new async copy / mbarrier / atomic; launch order unchanged (one launch replaced by one cluster launch). The
  2,000-replay soak applies before a submit (cluster + PDL launch at T <= 8 is new for boundary 2).

## V4: CUDA route kernel at T = 1..8 — `cand_keell_p3_sow6_v4.py` md5 `0138929bb425c40b40f1d53fe36ba7dd`, 909,391 B

SUPERSEDED by V4b (G3 Sol BLOCKED V4: guard lacked operand alignment checks; scope wording). Do not check V4.

- Patch (`glue_v/make_v4.py`, source pieces `glue_v/rt_src.py`): at T = 1..8 the Triton `_graft_route` launch is replaced
  by `np_route_kernel` with the SAME launch structure: grid (T, 2), one warp per program ((t, 0) pre-expert norm,
  (t, 1) top-8 routing), PDL attribute, `griddepcontrol.wait` then `launch_dependents` (as EARLY = False), same inputs
  and outputs (ids, weights, local ids, x). Before the wait it reads only prepare-time constants (router bias; g_preexp
  lines prefetched to L1). The kernel is appended to the existing FP32 router module (`_ROUTER_FP32_CUDA`, built at
  every prepare): no new nvcc invocation (compile of that TU 0.6 s locally). Guard `_np_rt_ok` (exact operand dtypes /
  shapes / contiguity of the `_graft_route` call, int32 local_start); otherwise Triton. T = 16 / 32 (`_sl_tile_route`)
  and T >= 128 unchanged. `NP_RT_MAX_T = 0` restores the parent path.
- Arithmetic = L2's bit-exact transcription of Triton 3.8's sm_90 JIT build of this call (make_p3_sow3.py): the helper
  block is verbatim (K0 assert), route / norm differ from L2 only in I/O plumbing (K0 diff, 35 lines, no arithmetic
  line).
- Local (MEASURED, sm_120, the file's own router-module source built with the file's binding;
  `glue_v/local_v4_route_test.py` -> `.json`): 216 cases (M = 1..8 x 9 routing kinds incl. ties, +-0, extreme,
  empty / all-local, odd local_start x 3 seeds): I1 tree-120 build vs the file's Triton `_graft_route`: ids, weights,
  local ids, x bitwise, 0 failures. I2 tree-90 (H200) build: ids / weights / local ids vs Triton bitwise 0 failures; x vs
  the emulator generated from Triton's sm_90 PTX DAG bitwise 0 failures (E0 generator check 0 failures; the H200 x
  differs from this GPU's Triton x in 6 elements over all cases, the expected other sum order). Replays (tree 90): 2,160
  queued CUDA-graph replays + 1,296 PDL early-launch replays (producers write pooled / logits late), 0 mismatches.
  D1: `_graft_after_attention` with stubs around the branch: same ids / x / local ids / weights reach the MoE call at
  M = 1, 2, 3, 5, 8, Triton route launches 1 -> 0; `_np_rt_ok` rejects T = 9, no ext, BF16 logits, FP32 pooled, BF16
  bias, FP32 g, int64 local_start, strided logits, NP_RT_MAX_T = 0.
- Preflight vs p3_sow6: PASS, device code IDENTICAL (88 kernels). Router module via adapter
  (`glue_v/compile_v4_router.py`, judge nvcc 13.0.88, sm_90): router_fp32_kernel regs 40 / 206 instr (unchanged kernel);
  np_route_kernel regs 231, spill 0, stack 0, 2,024 instr, 8 CTAs / SM (`glue_v/compile_v4_router.preflight.log`).
- CLAIMED: −0.5 to −1.0 µs at d1s / d1f / v1s / v1f (route span 2.8-3.2 µs in 2d1e5d4a). Basis: Triton's routing program
  is the longer of the two (its SASS has 128 SHFL: per pick an argmax over 5 butterfly levels of value + index plus a
  5-level masked sum, ~350 cycles; 8 picks ~1.6 µs); this one needs 2 REDUX + 1 SHFL per pick (~0.8 µs); the norm
  program (~1-1.3 µs) then bounds the kernel. Board +0.2 to +0.35 %, below the noise band for one check.
- Async: no new async copy / mbarrier / atomic; launch order unchanged (same PDL edges). Soak before a submit only
  because the replaced kernel is new code on a PDL edge.

## V4b: V4 + G3 fixes — `cand_keell_p3_sow6_v4b.py` md5 `e5a61c7e2aba4fba7912fbe632166175`, 910,551 B

- Generator `glue_v/make_v4b.py` (imports make_v4's patches, changes only the guard, its call and comments). Fixes of
  `REVIEW_sol_p3sow6_v4.md`:
  1. `_np_rt_ok(T, state, pooled, logits, data, ids, wts, lids, xm)` now also requires 16-byte alignment of every operand
     the kernel accesses with 16-byte vector loads / stores (pooled, x: uint4; logits, router bias: float4; g_preexp:
     uint4), 4-byte alignment of the scalar ones (local_start, ids, weights, local ids), and dtype / shape (T, 8) /
     contiguity / device of the four outputs. Anything else takes the Triton `_graft_route`.
  2. Scope: **T = 1..8** (every T from 1 to 8, as tested; smooth for nearby shapes). `NP_RT_MAX_T = 8` is commented
     "T = 1..8"; the kernel comment, the dispatch comment and the file header say T = 1..8. T = 16 / 32 and T >= 128 keep
     their parent kernels.
- CUDA kernel and launcher: V4's (only the scope comment line differs); SASS via adapter (`glue_v/compile_v4b_router.py`,
  judge nvcc 13.0.88): np_route_kernel regs 231, spill 0, 2,024 instr, 8 CTAs / SM — same as V4; router_fp32_kernel
  unchanged (40 regs, 206 instr).
- Local (MEASURED, sm_120, `glue_v/local_v4_route_test.py --file cand_keell_p3_sow6_v4b.py` -> `local_v4b_route_test.json`,
  PASS): identity as V4 (216 cases, I1 / I2 / E0 0 failures, 2,160 graph + 1,296 PDL replays 0 mismatches), D1 glue
  same values to the MoE, Triton route launches 1 -> 0 at M = 1, 2, 3, 5, 8. Guard negatives all rejected, including the
  reviewer's offset views (bias pointer 4 mod 16, g_preexp 2 mod 16) and logits / pooled / x offset views, int64 ids,
  wrong weights shape, strided local ids, FP32 x, T = 9, NP_RT_MAX_T = 0. Scope scan with valid operands: accepted T
  over 1..33 = [1, 2, 3, 4, 5, 6, 7, 8] exactly.
- Preflight vs p3_sow6: PASS, device code IDENTICAL (88 kernels).
- CLAIMED, async notes: as V4 (−0.5 to −1.0 µs at d1s / d1f / v1s / v1f; soak before a submit).

## V1: route folded into the last pooler CTA — NOT BUILT (fails the "does not delay MoE start more than it saves" gate)

Desk analysis (2026-11-02 ~23:10 UTC), inputs MEASURED, conclusion CLAIMED:
- Saved: one kernel edge pooler -> route. MEASURED size: a PDL edge costs 0.512 µs (D-HANDOFF-R2, job 0638); the MoE
  enters 0.29-0.35 µs after its predecessor's last CTA (D-RF-NP2RR-P4, job 0530).
- Added on the same critical path: (a) the last-arriver detection (128 x atom.add.release.gpu + fence.acq_rel.gpu in the
  last CTA) is an in-kernel handoff, MEASURED slower than a PDL edge (0.768 vs 0.512 µs, D-HANDOFF-R2); (b) the
  routing runs in ONE CTA's 8 consumer warps after every pooler CTA has finished: at T = 8 each warp must do a top-8 and
  a 4096-wide norm in series (~+0.5-0.8 µs over V4's 16 parallel warps); (c) the MoE is cooperative and 1 CTA / SM, so
  the MoE CTA for the last pooler CTA's SM is dispatched only after that CTA's routing (one MoE CTA ~0.3-1 µs late; SOW
  and WGS b4 split work statically, so the MoE end moves with it).
- Net: saving ≤ 0.5 µs against ≥ 0.26 µs (a) + 0.3-1 µs (c) (+ (b) at T = 8): expected ≤ 0, i.e. the L2 pattern
  (routing serialized in front of the MoE) on the other side of the edge. V4 already takes the part of the route cost
  that is pure compute, with no change to the edges.
- What would change the verdict: routing that finishes BEFORE the pooler's last stage (router stages first + routing
  warps, stack10's np2rr v2bw4 class, MEASURED REAL WIN at d1 in the BF16-router world, KB D-RF-NP2RR2B) with the
  norm left where it is. That is a rewrite of the fused FP32 kernel's stage order (multi-hour, sm_90a-only timing), not
  a tail patch.

## V3: cuBLASLt plans at T = 128 / 256 — NOT BUILT (no faster COMPUTE_TYPE-only plan to port)

- keell already pins cuBLASLt plans for every large-T dense GEMM (`_GRAFT_LT_PICKS` + `_GRAFT_QKV256`, built in the
  final prepare by `_graft_lt_plan`). Decoded with the judge's cuBLASLt 13.1.0.1 (130101, the same version stack10 pins;
  `glue_v/decode_lt_picks.py` -> `.out`): every plan has SPLITK_NUM 1 and REDUCTION_SCHEME 0 (none): no split-K
  reduction at all, so the COMPUTE_TYPE-only rule holds trivially.
- vs stack10's tuned plans (`GLD_LT_PR`, `tt_lt__LT_H200_FIXED`), config [id, tile, splitK, red, swz, custom, stages,
  inner, cluster]:
  | GEMM | keell | stack10 | in-chain spans keell 2d1e5d4a vs stack10 b51f1ab5 (µs, s / f) |
  |---|---|---|---|
  | pr T256 (FP32 out) | 66,183,1,0,0,0,35,0,2 | identical | 32.0 / 32.7 vs 30.8 / 32.0 |
  | pr T128 (FP32 out) | 66,134,1,0,0,6,35,0,7 | 66,134,1,0,0,2,35,0,5 | 25.3 / 24.9 vs 24.9 / 24.1 |
  | un T128 | 66,18,1,0,0,3,35,0,5 | identical | (o + un 28.9 / 29.3 vs un 20.6 / 20.8) |
  | un T256 | 66,20,1,0,0,7,35,0,5 | 66,20,1,0,0,4,35,0,2 | 25.4 / 26.5 vs 26.7 / 24.7 |
  | qkv T256 | 66,124,1,0,0,0,35,0,2 | identical | 20.4 / 20.8 vs 20.4 / 20.2 |
  The two differing plans are within 0.4-0.8 µs with mixed signs (single profiled replays; inside noise). The only pr
  T128 swap worth considering is ≤ 0.8 µs at v16 (≤ +0.05 % board): not worth a check.
- The real large-T gaps to stack10 are NOT cuBLASLt plans: qkv T128 stack10 `qb_kernel` (v18/v14 custom, MIT) 14.0 /
  13.8 µs vs keell nvjet 17.2 / 17.5; o T128 stack10 `ol_projection` 7.1 / 6.9 vs keell ≈ 8.3 (28.9 − un 20.6). A port
  of those (or of bf16 hyb2's qkvbig, MEASURED 13.85 vs 15.46 µs on the bf16 board) is ≈ −3 to −4.5 µs at v16s / v16f,
  CLAIMED ≈ +0.2-0.3 % board; a module port, outside V3's scope.

## V5: v18 dense kernels at T = 128 — `cand_keell_p3_sow6_v5.py` md5 `07473f23da0167325149c10b6c135d46`, 933,324 B

- Patch (`glue_v/make_v5.py`): a section appended at the end with Nathen Fernandes' v18 kernels (MIT notice in full,
  repo / commit 86aff75e / file named) copied VERBATIM by AST statement slices from our two judge-validated files (source
  md5s asserted by the generator): qkvbig (`tt_v14_qkv_*`, from `bf16_proj/finalpush_20261102/cand_hyb2.py` c3e90b88,
  G3-reviewed plain-text extract, bf16 judge 28c58e7c qkv m128 13.85 vs 15.46 µs) and ol_projection (`OLAYER_*`, from
  `stack/stack10/cand_stack10.py` 1c7a451e, decode judge b51f1ab5 / 5107ee25). Then NotPellew glue:
  - only the routed instances are built: qkvbig config 0 (`qb_kernel<64,36,128,3,8,539,5>`, the same pruning line as
    cand_hyb2.py) and `ol_projection<128,128,4,3,1,1,1>` (= v18's / stack10's `OLAYER_NEARBY_CONFIGS[128]`);
  - prepare: both nvcc builds start on a CPU thread before the parent prepare (overlap with the base builds); the parent
    prepare runs unchanged; then, only on an H200 (sm_90 + name) and only if the builds finished by 230 s, each kernel
    is warm-launched and fp64-checked at T = 128 (normal and 1 %-outlier inputs + probe rows, cand_hyb2.py's bars:
    rel L2 < 6e-3, probe < 1e-3); any failure / exception / late build keeps the cuBLASLt plan. No timing-based adopt
    (in-chain judge spans decide; a standalone timing misses the chain's L2 state, KB G-2);
  - dispatch: `_rq_gemm` (consulted first by `dense()` at T > 32 and by kernel_fn's qkv at T = 128 / 256; p3_sow6's
    returns None, chen_rq = {}) returns the v18 result only for T = 128, name "qkv" [128, 8192] / "o" [128, 1024],
    BF16, 2-D, 16-byte aligned (non-contiguous x is made contiguous). Shape-only; T = 256 and every other GEMM unchanged.
- Numerics (source reading, as the cand_hyb2 / stack10 reviews): FP32 wgmma accumulation; qkvbig's 3-CTA cluster
  split-K exchanges FP32 partials (st.async v4.f32) summed in fixed rank order; ol_projection has no split-K; one BF16
  rounding of the completed value; ol_projection's epilogue writes plain BF16 [T, 8192] (no norm sums: no O1). Weights:
  qkvbig uses `qkv_gate` as is (2304 % 36 == 0, no copy); ol_projection reads a lossless tiled / swizzled copy of `o`
  (`pack_olayer`, +16 MB).
- Compile (judge nvcc 13.0.88, sm_90a; adapter `glue_v/compile_v5_v18.py`, log `glue_v/compile_v5_v18.preflight.log`):
  qb_kernel regs 90, spill 0, 1,377 instr, namespace `qb_e12dcf82a592343f` = cand_hyb2's (same source text);
  ol_projection regs 90, spill 0, 575 instr. Preflight vs p3_sow6: PASS, device code IDENTICAL (88 kernels).
- Local (MEASURED, sm_120 control flow with fake GEMMs; `glue_v/local_v5_logic_test.py` -> `.json`, PASS): X0 all 20
  extracted statements byte-identical to their sources, routed instances as above; R1 `_rq_gemm` routes only T = 128
  qkv / o (T 127 / 129 / 256, un, pr, wrong K, 3-D, FP32, misaligned, no state fall through; non-contiguous made
  contiguous); R2 `dense()` returns [1, 128, 8192], S = 1 from V5 (parent cuBLASLt path not called) and the parent path
  without V5 state; A1 adopt both correct GEMMs, reject per GEMM a 1.01-scaled or wrong-shape kernel; P1 prepare: not
  armed on this GPU, armed fast -> both routes, builds later than NP5_JOIN_S -> no routes (prepare returns at the
  deadline), adopt exception -> no routes. Correct GEMM vs fp64 with outliers: rel L2 1.66e-3 (bar 6e-3). Note: the
  fp64 bar would NOT catch a BF16-rounded 8-way split-K (adopted in A1); FP32-only reduction rests on the source reading.
- CLAIMED (v16s / v16f only, T = 128): qkv −1.6 to −3.5 µs (judge spans: keell nvjet 17.2 / 17.5 vs stack10 qb_kernel
  14.0 / 13.8 in-layer; bf16 board per-cell 15.46 -> 13.85); o −1.2 to −1.6 µs (keell's o ≈ 28.9 − 20.6 = 8.3 / 8.5,
  the un plan is the same config in both files, vs stack10 ol_projection 7.1 / 6.9). Total −2.8 to −5 µs per v16 shape,
  board +0.18 to +0.32 % (headroom weights 0.047 / 0.016 %/µs), below the 1 % band for one check.
- Prepare: +2 nvcc builds on a background thread (cand_hyb2 measured its two-build block at 75.7 s incl. timing, on the
  bf16 board); not measured on the decode judge — watch the `[np5]` lines in the check log. Async content (TMA,
  mbarriers, cluster st.async, wgmma): soak before a submit.

## Stack (prepared, NOT checked): `cand_keell_p3_sow7.py` md5 `a9bbabcb4e5469279c65ee7ebe6fa56c`, 946,434 B

- = p3_sow6 (68f7db0f, already with PT) + V2 + V4b + V5, in that order, by ONE generator `glue_v/make_p3_sow7.py` that
  imports the three single-variant patch sets (each generator still reproduces its own file: v2 f5d5c02b, v4b
  e5a61c7e, v5 07473f23). Only difference to the single files: V5's section is anchored on V4b's last line (after V4b's
  helpers) instead of on the last prepare block. Top-level AST delta vs p3_sow6 = exactly the union of the three
  variants' deltas; the only entry two variants share is `_graft_after_attention` (V2's boundary-2 line + V4b's route
  branch, disjoint lines) (`glue_v/stack_p3_sow7_astdiff.txt`).
- V6 slot (WGS Arm A, `OKC_WGSDAI`): none of V2 / V4b / V5 touches `MOE_CUDA_SRC`, `_moe` or the MoE defines. The
  generator loads the MoE lane's `make_p3_sow6_v6.py` patch list and asserts each anchor matches exactly once inside
  `MOE_CUDA_SRC` and nowhere else; `--v6 --out NAME` applies them last, region-restricted (dry run: 947,129 B, md5
  0b197a54, not written).
- Preflight vs p3_sow6: PASS, device code IDENTICAL (88 kernels) (`cand_keell_p3_sow7.preflight.{log,json}`); the new
  modules compile as in the single files (router module with np_route_kernel, qkvbig, ol_projection).
- Local on the stacked file (MEASURED sm_120): route identity / replays / glue / guard (`local_p3_sow7_route_test.json`,
  PASS: 216 cases 0 failures, accepted T = 1..8 exactly) and V5 control flow (`local_p3_sow7_logic_test.json`, PASS).
- CLAIMED (sum of the singles, if additive): d1s / d1f / v1s / v1f −1.3 to −2.7 µs each (V2 + V4b), v16s / v16f −2.8 to
  −5 µs (V5): board ≈ +0.7 to +1.3 % over p3_sow6's draw. Gates: each single's G3 + check first; the stack needs its
  own two reviews, one check, and the 2,000-replay soak (cluster b2, PDL route kernel, v18 TMA / cluster kernels) before
  a submit.
