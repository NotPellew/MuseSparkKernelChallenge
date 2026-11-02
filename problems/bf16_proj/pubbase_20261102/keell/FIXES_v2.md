# FIXES_v2: cand_keell_p2.py (builder: Sonnet 5.5, 2026-11-02)

Base: `cand_keell_p.py` md5 f1d6e029069fe3278576d3658e0f8147 (Sol G3 verdict BLOCKED, `REVIEW_sol.md`).
Result: `cand_keell_p2.py` md5 **2b77b9f3e6aa7a54971d25bbc1beac4d** (648878 bytes; p is untouched).
Reproduce: `python3 gen_p2.py` (asserts p's md5, asserts every replacement matches exactly once, writes p2).
Diff p -> p2: 3 hunks, 5 lines changed, 2 comment lines added (`diff cand_keell_p.py cand_keell_p2.py`). No CUDA body is touched.

## Changes

| # | blocker | p line (p2 line) | change |
|---|---|---|---|
| 1 | B1 | 2257 (2257) | `FORCE_GX = {("unpooler", 8)}` -> `FORCE_GX = set()` |
| 2 | B1 | 2258-2259 (2258) | `PROVEN_GX`: the two `uk-s4x` entries (unpooler m=1, m=8) removed; the router entries stay |
| 3 | B1 | before the `GVI = ...` line, p 2438 (p2 2438-2439) | new line `GXP = [_e for _e in GXP if _e[1] == "router" or not (_e[4] >> 26) & 15]`, so every non-router path with V bits 26-29 (red.add family: `_RD`/`_ZF`/`_PZ`/`_XZ`) is gone before `GVI` is built (so no kernel instance is compiled) and before the bake enumerates `GXP` (p 3840) |
| 4 | B2 | 6291 (6292) | chenwainuo `RQ = True` -> `RQ = False` |

## Why

- B1: `reda2()` rounds an FP32 split-K partial to BF16 (`__floats2bfloat162_rn`) and then does `red.global.add.noftz.bf16x2`. The partial is rounded before the cross-CTA sum, so the GEMM is not FP32-accumulated and rounded once. In p the only non-router entries that reached it were the `GRD` entries `uk-s4z`, `uk-s4x` and `uk-s4w4x` (unpooler, S=4, V = 1 | _ZF or _XZ).
  - The router `redemit<float>` FP32 atomics keep working. The router GRD entries (`rk-s8z`, `rk-s16w8z`, `rk-s16w8x`, ...) have `ly == "router"`, so the filter leaves them alone, and `PROVEN_GX` still names `rk-s16w8x/z`, `rk-s8z`.
  - I read the base GVC inventory: its only `1 << 26` V values are on the router (p 2237 and 2240). `_gvinst()` forces router V to 0 anyway (p 2279). The `GEP`/`GB`/`GCX` additions have V bits <= 24, and the `gb`/`gc` loops are dead (`continue` / `()`).
  - The filter therefore removes exactly the three uk entries. If the grid, bake, `GVI` index or `FORCE_GX` still referenced one, an unfiltered `GXP` row would be needed, and none is.
- B2: with `RQ = False`, `_rqstart` is never called (p 2985-2986), `st["rq"]` stays `{}` (p 3033), the RS32 section is skipped (p 3049, 3054), and the RS128 / RS32 kernels (`rq_pk` -> `cvt.rn.bf16x2.f32` -> `cp.reduce.async.bulk.tensor ... add`) are never compiled or baked. `_v6_cands` finds no retained rq plan, so no rq route reaches the nearby m=9..127.

## Shapes -> fallback (CLAIMED from source; no prepare was run)

- unpooler m=8 and the nearby unpooler m=2..7 (chenwainuo default via the m=8 selection): the gv/r6 path with FP32 cluster DSMEM reduction (or the next cheapest validated candidate). The uk-s4x candidate and the forced pick are gone. Unpooler m=1 is vjeux, as before.
- qkv_gate m=32 (was RS32 `t32s6hzw-k7`, forced) and nearby m=9..31: gv/r6 FP32 path, or the existing pinned LT / v6 non-rq routes.
- o m=16 (was RS32, K splits 2) and nearby m=9..15: gv/r6.
- pooler m=16 (was RS32, K splits 3-5): gv/r6.
- qkv_gate / pooler / unpooler m=128 (was RS128 `d2s5hzwP`, K splits 7 / 4 / 2) and nearby m=9..127: the pinned cuBLASLt (nvjet) path in the file, which splits K only with COMPUTE_TYPE (FP32) reduction (p 2766), or r6. m=256 was already pruned to `ag`.
- router: unchanged (rgemv FP32 at m <= 8; FP32 atomics elsewhere).

## Prepare time

Strictly less work: the three uk instances (3 fewer `GVI` entries, so fewer `case` branches and template instances in the gv module), their bakes and the m=1/m=8 forced-pick bake, plus the whole RS128 and RS32 compile threads (`_rqstart` x2, the largest background CPU compile) and their bakes at m=16/32/128. The RS128 and RS32 extension sources are not compiled, since `_rqstart` is never called. CLAIMED: a clearly shorter prepare, and a smaller risk of hitting `PREPARE_BUDGET_S`. I did not measure it.

## CLAIMED cost (nothing measured; first judge profile of p2 will measure it)

- Dropped paths were selected only when they beat the FP32 fallback by their margin: uk 3 % (`MARGIN_GX` 0.97), RS32 3 % (0.97), RS128 2 % (0.98). If those margins held, the upper bound on loss is about the margin on each affected cell, roughly 2-3 % of that cell's time. The affected scored cells and our own times (AUDIT_sonnet.md table): unpooler 8 (4.53 us), qkv 32 (12.03), o 16 (5.30), pooler 16 (14.18), qkv 128 (13.94), pooler 128 (20.53), unpooler 128 (18.91). A margin is a lower bound on the gain, so the real loss can be larger. I have no judge number for keell's rs128 versus its pinned-LT fallback.
- This estimate is only an order of magnitude. The decisive evidence is one okc check of p2's md5 and its `profiles/*.txt`.
- p2 can only lose against p and never gains on it, so keell's other gains (router rgemv, v6 table, vjeux paths) stay. Do not claim p's measured/expected speedup for p2.

## FP32-partial variant (described, NOT built)

- RS32/RS128 keep their MMA mainloop. The epilogue would write FP32 accumulators (no `rq_pk`) to an FP32 workspace via an FP32 TMA reduce-add (`CU_TENSOR_MAP_DATA_TYPE_FLOAT32`, 4 B/elt, so twice the smem/store traffic and an `stmatrix.b16` swap for a plain `st.shared.v4.f32`). The last arriver (an existing per-tile counter, as in RED 1 of `rs_*`) or a PDL-launched finalize kernel would then convert once to BF16 and re-zero the workspace.
- The file already has the pieces to copy: an FP32 workspace plus a counter (`ws` / `cnt`, p 181, 290, 473, 1886-1990) and a finalize kernel (p 181-325). The cost would be extra smem for FP32 staging, more bytes through L2 (m=128 x N fp32 per K split), and an added tail latency.
- A fix after the fact (changing only the final reducer after `rq_pk()`) does not work, as Sol notes: the partial is already rounded.
- gv `redemit<__nv_bfloat16>` could do the same with FP32 `red.add.v4.f32` (as the router's `redemit<float>` does) into an FP32 workspace, plus a last-arriver convert. The file has this pattern at the `ws` / `cnt` path (S > 1, V bit 5).

## Other BF16-before-reduce patterns in p2 (whole-file grep, CUDA strings, Triton, PTX)

The patterns grepped: `red.*bf16/f16`, `atom*.add.*bf16/f16`, `atomicAdd` on bf16/half, `cp.reduce.async.bulk`, `cvt.rn.bf16x2` / `__floats2bfloat162_rn` / `__float22bfloat162` / `__float2half2`, workspaces and split buffers of bf16/f16, cuBLASLt reduction scheme, DSMEM exchanges, torch-level sums of partials. There is no Triton in the file.

- **Still present as source, unreachable in p2** (not compiled: no GVI instance can have V bits 26-29 with bf16 out; RS kernels are not compiled with `RQ = False`):
  - 653-669 `reda2` / `redemit<bf16>` (instantiated by `gvl<...>` only for GVI entries with V bits 26-29, and p2 has none for non-router; the call sites at 1168 and 1622 are `if constexpr`, so the bf16 branch is discarded for every instance that remains);
  - 5445-5448 `rq_pk` and 5943-6073 `cp.reduce.async.bulk.tensor ... add` (RS128/RS32).
- **No other BF16-before-reduce pattern.** Remaining atomics and reduces:
  - `atomicAdd(float*)` / `red.global.add.v2.f32` / `v4.f32` into FP32 workspaces or the FP32 router output (p 290-291, 473, 652, 1810, 3959, 9413);
  - integer counters (`atomicAdd(cnt, 1)`, `red.release.gpu.global.add.u32`);
  - smem FP32 atomics (7315);
  - DSMEM FP32 reductions (`cs[idx] = float4`, `ld.shared::cluster.v4.f32`);
  - every `__floats2bfloat162_rn` use at 325, 8032 and 10896 is the single final conversion of the completed output (after the FP32 workspace sum, the DSMEM sum, or a full-K accumulator). 10896 is the `ol_projection` full-K epilogue and does not split K.
  - cuBLASLt split-K is only accepted with `CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE` (p 2766).
  - The `ws` allocations are float32 (2586, 3011, 4721).
- Triton / `torch` split-K: none in this file. The `torch.sum` hits are flush or LUT helpers.

## Checks run

- `python3 -m py_compile` and `ast.parse`: OK.
- `.venv/bin/python dev/tools/preflight.py cand_keell_p2.py --base cand_keell_p.py --jobs 1` (via `OKC_NOLOCK=1 dev/gpurun`, `MAX_JOBS=1`, `OKC_SKIP_STALE_LOCK_CLEANUP=1`, MemAvailable 19 GB at the start, no other nvcc running): the single static device TU (`ext0`, 11 kernels: ol_projection x2, routertail_small x9) compiles (nvcc 13.0.88), 0 spills. The compile section is identical to p's. **Verdict FAIL is only the `entry: no TASK.md above the candidate` check**, which fails for p (the base) as well because the file sits outside a problem dir with a TASK.md; it is an environment artifact, not a code finding. The gv/rs/rq/skinny kernels are generated inside `prepare()` with runtime-built instance lists, so preflight does not see them. Log: `preflight_p2.log`, `cand_keell_p2.preflight.json`.
- Not run: any import / prepare / GPU execution (no authority).
