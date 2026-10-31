# SK2_ROLE_TRACE_CHECK: every `SK2_ROLE` entry vs the real graph order (stack10 + v2bw4, FT-1 decode nsys)

Verdict: **all match.** All 13 `SK2_ROLE` keys, in all 12 shapes of both candidates, sit at the graph position their label implies. Nothing needs changing in `tt/roles.py`. The NAME_ROLE kernels of the T=128 / T=256 shapes also match their positions.

## Method (read-only; no GPU, no git, no okc; `gm.sqlite` not opened)

- Source: `h200/results/ft1/decode/p2/nsys_cand.sqlite` (stack10) and `nsys_board.sqlite` (v2bw4). Both were opened with `mode=ro` under `OKC_NOLOCK=1 dev/gpurun`.
- Each shape's segment is cut with the `_ft1_marker` kernels. The begin marker has gridX = `begin` and the end marker has gridX = `end`, both from `plan_cand.json` / `plan_board.json` (begin = 1..12, end = 4097..4108).
- The segment holds 24 timed iterations. I split it into 24 equal blocks and checked that every block has the same kernel-name sequence (`identical_iters=True` for all 24 segments). One block is listed below.
- The role column is `tt.roles.role_of` applied to the raw kernel name, so it is the label `roles.py` gives today.
- The `bfp_SK2_PICK` template keys come from the candidates' own source. I extracted the `bfp_SK2_CONFIGS` / `bfp_SK2_PICK` / `bfp__sk2_geom` block (`from bfp_SK2_CONFIGS` to `def bfp__sk2_src`), ran it, and formed the key (MT, TOKR, NT, NWR, WSK, UPW, NSTAGE) exactly as `bfp__sk2_src` builds `launch_sk2<...>`.
- The fused-pooler key is built the same way from `flines`.
- The `bfp_SK2_PICK` tables of the two candidates are byte-identical (diff over that block is empty).
- Scripts: `/tmp/sk2chk/trace.py`, `/tmp/sk2chk/pick.py` (scratch, not in the repo). Raw traces: `/tmp/sk2chk/cand.txt`, `/tmp/sk2chk/board.txt`.

## Per key: graph position, implied role, label, PICK mapping

Positions are indices inside one iteration (0 = `_replica_flush`). "Implied role" comes from the position relative to attn / `_boundary1` / router / route / `moe_fused` / `_boundary2`.

| sk2 key | where it occurs (side: shapes, position) | position in the graph | implied role | label in `roles.py` | `bfp_SK2_PICK` / source mapping | ok |
|---|---|---|---|---|---|---|
| (1,8,3,1,4,2,6) | both: d1s d1f v1s v1f, pos 1 | first kernel, before `attn_kernel` | qkv | qkv | PICK (qkv_gate, tokr 8) = `qkv8_r176` | yes |
| (1,8,4,1,4,1,4) | both: d1s d1f v1s v1f, pos 3 | right after `attn_kernel` | o | o | PICK (o, 8) = `o8h_r88` | yes |
| (1,8,4,1,8,1,6) | **v2bw4** only: d1s d1f v1s v1f, pos 5 (after `_boundary1`, before `moe_fused`) | before the MoE | pooler | pooler | not in PICK. It is the fused pooler+router `sk2f`, config `pooler`, tokr 8 -> (1,8,4,1,8,1,6) (v2bw4 calls `bfp_fused_pooler_router(h, state)` -> `bfp__sk2_tokr(m)` = 8) | yes |
| (1,8,1,1,8,2,4) | both: d1s d1f v1s v1f, pos 6 (v2bw4 pos 7), after `moe_fused`, before `_boundary2` | after the MoE | unpooler | unpooler | PICK (unpooler, 8) = `slice8_r192` | yes |
| (1,16,3,1,4,2,5) | both: d16s d16f, pos 1 | before attn | qkv | qkv | PICK (qkv_gate, 16) = `qkv16_r176` | yes |
| (1,16,4,1,4,1,4) | both: d16s d16f, pos 3 | right after attn | o | o | PICK (o, 16) = `o8h_r88` | yes |
| (1,16,4,1,8,1,5) | **stack10**: d1s d1f v1s v1f (pos 4) AND d16s d16f (pos 5, after `_boundary1`); **v2bw4**: d16s d16f (pos 5). All before `moe_fused`. | before the MoE | pooler | pooler | PICK (pooler, 16) = `pooler` -> (1,16,4,1,8,1,5). It is also the `sk2f` fused-pooler key for tokr 16: stack10's `o1` path calls `bfp_fused_pooler_router(x2, state, m=T, tokr=16)` for T <= 8 (cand_stack10.py:15445), which gives the same key. | yes |
| (1,16,4,1,4,1,5) | both: d16s d16f, pos 7, after `moe_fused`, before `_boundary2` | after the MoE | unpooler | unpooler | PICK (unpooler, 16) = `unpooler16h_r100` | yes |
| (2,32,3,1,4,2,4) | both: d32s d32f, pos 1 | before attn | qkv | qkv | PICK (qkv_gate, 32) = `qkv32_r208` | yes |
| (2,32,2,2,2,2,3) | both: d32s d32f, pos 3 | right after attn | o | o | PICK (o, 32) = `o32h_r100` | yes |
| (2,32,2,2,2,2,5) | both: d32s d32f, pos 5 (after `_boundary1`, before the router `sk2<2,32,1,1,8,1,4>` at pos 6 and `_route_split` at pos 7) | before router / route / MoE | pooler | pooler (fixed) | PICK (pooler, 32) = `pooler32_r144` | yes |
| (2,32,1,1,8,1,4) | both: d32s d32f, pos 6, directly after the pooler, before `_route_split` and `moe_fused` | where routing happens | router | router | PICK (router, 32) = `router` | yes |
| (2,32,4,2,2,2,3) | both: d32s d32f, pos 9, after `moe_fused` (pos 8), before `_boundary2` (pos 10) | after the MoE | unpooler | unpooler (fixed) | PICK (unpooler, 32) = `unpooler32_r144` | yes |

The three d32 keys that were not touched by the fix (qkv, o, router) were checked the same way and match. The fixed pair (pooler `...,2,5`, unpooler `4,2,2,2,3`) is confirmed on both candidates and both layer types.

## Graph orders seen (one iteration; `[...]` = role from `roles.py`)

- **stack10 d1s d1f v1s v1f** (8 kernels): flush, sk2<1,8,3,1,4,2,6> [qkv], attn, sk2<1,8,4,1,4,1,4> [o], sk2<1,16,4,1,8,1,5> [pooler], moe_fused<0>, sk2<1,8,1,1,8,2,4> [unpooler], _boundary2. There is no `_boundary1` here (MEASURED); that the o1 path fuses it into the pooler launch is my CLAIMED reading of the source (`sk2_set_o1f`), not verified.
- **v2bw4 d1s d1f v1s v1f** (9 kernels): flush, qkv, attn, o, `_boundary1`, sk2<1,8,4,1,8,1,6> [pooler], moe_fused<0>, sk2<1,8,1,1,8,2,4> [unpooler], `_boundary2`.
- **both d16s d16f** (9 kernels): flush, sk2<1,16,3,1,4,2,5> [qkv], attn, sk2<1,16,4,1,4,1,4> [o], `_boundary1`, sk2<1,16,4,1,8,1,5> [pooler], moe_fused<0>, sk2<1,16,4,1,4,1,5> [unpooler], `_boundary2`.
- **both d32s d32f** (11 kernels): flush, sk2<2,32,3,1,4,2,4> [qkv], attn, sk2<2,32,2,2,2,2,3> [o], `_boundary1`, sk2<2,32,2,2,2,2,5> [pooler], sk2<2,32,1,1,8,1,4> [router], `_route_split`, moe_fused<0>, sk2<2,32,4,2,2,2,3> [unpooler], `_boundary2`.
- **both v16s v16f (T=128)** and **v32s v32f (T=256)** (10 kernels): flush, [qkv], attn, [o], `_boundary1`, [pooler], `_route`, `moe_fused<1>`, [unpooler], `_boundary2`.
  - **No sk2 kernels here**, so no `SK2_ROLE` entry applies.
  - NAME_ROLE labels in these shapes match their positions:
    - T=128: `qb_kernel` (qkv), `ol_projection` (o), `nvjet_sm90_tss_80x64_64x11` (pooler), `nvjet_sm90_tst_128x64_64x8` (unpooler).
    - T=256: `nvjet_sm90_tst_72x64_64x12` (qkv), `rl_early_projection` (o), `nvjet_sm90_tss_144x64_64x8` (pooler), `nvjet_sm90_tst_128x128_64x6` (unpooler).

## Cross-check with `bfp_SK2_PICK` (full table, both candidates)

Keys computed from the source; "seen" = observed in the traces above.

| tokr | qkv_gate | o | pooler | unpooler | router |
|---|---|---|---|---|---|
| 8 | (1,8,3,1,4,2,6) seen | (1,8,4,1,4,1,4) seen | PICK `pooler8h_r72` -> (1,8,1,2,2,4,3), **not seen** (the graph uses the fused `sk2f` pooler, (1,8,4,1,8,1,6) in v2bw4) | (1,8,1,1,8,2,4) seen | (1,8,1,1,8,1,6), not seen (router fused) |
| 16 | (1,16,3,1,4,2,5) seen | (1,16,4,1,4,1,4) seen | (1,16,4,1,8,1,5) seen | (1,16,4,1,4,1,5) seen | (1,16,1,1,8,1,6), not seen (router fused) |
| 32 | (2,32,3,1,4,2,4) seen | (2,32,2,2,2,2,3) seen | (2,32,2,2,2,2,5) seen | (2,32,4,2,2,2,3) seen | (2,32,1,1,8,1,4) seen |

## Findings

1. **No mismatch.** Every observed sk2 key's label equals the role implied by its position, and every observed key equals the key the source derives from `bfp_SK2_PICK` (or the `sk2f` fused-pooler config), for qkv, o, pooler, unpooler and router.
2. **Latent gap (not a mismatch).** Two keys that `bfp_SK2_PICK` can derive are not in `SK2_ROLE`: (1,8,1,2,2,4,3) (pooler, tokr 8, `pooler8h_r72`) and (1,8,1,1,8,1,6) / (1,16,1,1,8,1,6) (router, tokr 8 / 16). Neither appears in any trace of either candidate, because the T <= 16 pooler+router run as the fused `sk2f` kernel. If a future candidate runs them as separate launches, `role_of` returns `unmapped` with `sk2 key ... not in SK2_ROLE`, which is visible and not silently wrong. Optional minimal addition, only if T3 wants it future-proof: `(1,8,1,2,2,4,3): "pooler"`, `(1,8,1,1,8,1,6): "router"`, `(1,16,1,1,8,1,6): "router"`. I did not edit anything.
3. **Observation for the T <= 8 shapes.** There is no separate router kernel at d1 / v1 / d16 (the fused pooler kernel also does the router, per the `ROLE_COMPONENTS` note that `pooler` takes the router when the shape has no router kernel), so these tables show no `router` role there. This matches the traces and is not an error.
