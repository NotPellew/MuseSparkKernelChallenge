# LABEL_FIX_DIFF: final/ vs final_v2/ (window B final tables; roles.py d32 pooler/unpooler label fix)

Written by `final_v2/tools/diff_final.py`. Claim to prove: **only** the role labels of the d32 (T=32) pooler / unpooler kernels changed; every number, every other row, every other file is identical.

The fix (tt/roles.py `SK2_ROLE`): `sk2<2,32,2,2,2,2,5>` (graph: after `_boundary1`, BEFORE the router = the pooler) was labelled `unpooler`, and `sk2<2,32,4,2,2,2,3>` (graph: after the MoE = the unpooler) was labelled `pooler`.

## Verdict: **PASS**

Per-cell rule (csv): changed cell is on a d32 row, is not numeric / empty, and is equal to the old cell after masking `pooler` / `unpooler` to one token; the `shape` cell never changes. Per-line rule (md / json): equal after the same masking and the line contains `pooler`.

- files in final/: 42; files in final_v2/ (without MANIFEST.md / this report): 42
- byte-identical: 34
- changed: 8

## Changed files

| file | changed csv cells | changed md / json lines | all label-only? |
|---|---|---|---|
| decode_stack10_agent.csv | 0 | 45 | yes |
| decode_stack10_agent.md | 0 | 43 | yes |
| decode_stack10_numeric.csv | 44 | 0 | yes |
| decode_stack10_numeric.md | 0 | 6 | yes |
| decode_v2bw4_agent.csv | 0 | 49 | yes |
| decode_v2bw4_agent.md | 0 | 49 | yes |
| decode_v2bw4_numeric.csv | 47 | 0 | yes |
| decode_v2bw4_numeric.md | 0 | 5 | yes |

## Changed cells by (file, column, old -> new, distinct shapes)

### decode_stack10_numeric.csv

| column | old | new | cells | d32 shapes |
|---|---|---|---|---|
| floor_note | `components pooler` | `components unpooler` | 2 | 2 (batch=32 ctx=80000 layer=full; batch=32 ctx=80000 layer=sliding) |
| floor_note | `components unpooler` | `components pooler` | 2 | 2 (batch=32 ctx=80000 layer=full; batch=32 ctx=80000 layer=sliding) |
| moved_to_from | `+0.40 us from sk2<2,32,2,2,2,2,3> [o] (rule B gives it to this kernel, rule A to the previous one); -2.22 us t` | `+0.40 us from sk2<2,32,2,2,2,2,3> [o] (rule B gives it to this kernel, rule A to the previous one); -2.22 us t` | 1 | 1 (batch=32 ctx=80000 layer=full) |
| moved_to_from | `+0.42 us from sk2<2,32,2,2,2,2,3> [o] (rule B gives it to this kernel, rule A to the previous one); -2.30 us t` | `+0.42 us from sk2<2,32,2,2,2,2,3> [o] (rule B gives it to this kernel, rule A to the previous one); -2.30 us t` | 1 | 1 (batch=32 ctx=80000 layer=sliding) |
| moved_to_from | `+0.54 us from sk2<2,32,4,2,2,2,3> [pooler] (rule B gives it to this kernel, rule A to the previous one); net r` | `+0.54 us from sk2<2,32,4,2,2,2,3> [unpooler] (rule B gives it to this kernel, rule A to the previous one); net` | 1 | 1 (batch=32 ctx=80000 layer=sliding) |
| moved_to_from | `+0.56 us from sk2<2,32,4,2,2,2,3> [pooler] (rule B gives it to this kernel, rule A to the previous one); net r` | `+0.56 us from sk2<2,32,4,2,2,2,3> [unpooler] (rule B gives it to this kernel, rule A to the previous one); net` | 1 | 1 (batch=32 ctx=80000 layer=full) |
| operation | `kernel sk2<2,32,2,2,2,2,5> [unpooler]` | `kernel sk2<2,32,2,2,2,2,5> [pooler]` | 2 | 2 (batch=32 ctx=80000 layer=full; batch=32 ctx=80000 layer=sliding) |
| operation | `kernel sk2<2,32,4,2,2,2,3> [pooler]` | `kernel sk2<2,32,4,2,2,2,3> [unpooler]` | 2 | 2 (batch=32 ctx=80000 layer=full; batch=32 ctx=80000 layer=sliding) |
| role | `pooler` | `unpooler` | 16 | 2 (batch=32 ctx=80000 layer=full; batch=32 ctx=80000 layer=sliding) |
| role | `unpooler` | `pooler` | 16 | 2 (batch=32 ctx=80000 layer=full; batch=32 ctx=80000 layer=sliding) |

### decode_v2bw4_numeric.csv

| column | old | new | cells | d32 shapes |
|---|---|---|---|---|
| floor_note | `components pooler` | `components unpooler` | 2 | 2 (batch=32 ctx=80000 layer=full; batch=32 ctx=80000 layer=sliding) |
| floor_note | `components unpooler` | `components pooler` | 2 | 2 (batch=32 ctx=80000 layer=full; batch=32 ctx=80000 layer=sliding) |
| moved_to_from | `+0.30 us from sk2<2,32,2,2,2,2,3> [o] (rule B gives it to this kernel, rule A to the previous one); -2.22 us t` | `+0.30 us from sk2<2,32,2,2,2,2,3> [o] (rule B gives it to this kernel, rule A to the previous one); -2.22 us t` | 1 | 1 (batch=32 ctx=80000 layer=full) |
| moved_to_from | `+0.32 us from sk2<2,32,2,2,2,2,3> [o] (rule B gives it to this kernel, rule A to the previous one); -2.21 us t` | `+0.32 us from sk2<2,32,2,2,2,2,3> [o] (rule B gives it to this kernel, rule A to the previous one); -2.21 us t` | 1 | 1 (batch=32 ctx=80000 layer=sliding) |
| moved_to_from | `+0.54 us from sk2<2,32,4,2,2,2,3> [pooler] (rule B gives it to this kernel, rule A to the previous one); net r` | `+0.54 us from sk2<2,32,4,2,2,2,3> [unpooler] (rule B gives it to this kernel, rule A to the previous one); net` | 1 | 1 (batch=32 ctx=80000 layer=full) |
| operation | `kernel sk2<2,32,2,2,2,2,5> [unpooler]` | `kernel sk2<2,32,2,2,2,2,5> [pooler]` | 2 | 2 (batch=32 ctx=80000 layer=full; batch=32 ctx=80000 layer=sliding) |
| operation | `kernel sk2<2,32,4,2,2,2,3> [pooler]` | `kernel sk2<2,32,4,2,2,2,3> [unpooler]` | 2 | 2 (batch=32 ctx=80000 layer=full; batch=32 ctx=80000 layer=sliding) |
| role | `pooler` | `unpooler` | 18 | 2 (batch=32 ctx=80000 layer=full; batch=32 ctx=80000 layer=sliding) |
| role | `unpooler` | `pooler` | 18 | 2 (batch=32 ctx=80000 layer=full; batch=32 ctx=80000 layer=sliding) |

## Changed md / json lines (counts; every line passes the masked-equality rule)

- decode_stack10_numeric.md: 6 lines, first at line 45
- decode_v2bw4_numeric.md: 5 lines, first at line 44

## Agent tables: regrouped rows (multiset comparison; the d32 kernels move between role groups, so group aggregates of the groups that gain / lose one are recomputed)

### decode_stack10_agent.csv

22 rows/lines only in final/, 22 only in final_v2/, 91 identical in total; of the final/-only rows 4 differ from a final_v2/ row ONLY by the pooler/unpooler word (label cells, e.g. `moved_to_from`) and are not listed

- only in final/: `sk2<1,8,1,1,8,2,4> | sk2<2,32,2,2,2,2,5> | sk2<1,16,4,1,4,1,5>|unpooler`
- only in final/: `sk2<1,8,1,1,8,2,4>|unpooler`
- only in final/: `sk2<1,8,1,1,8,2,4>|unpooler`
- only in final/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,16,4,1,8,1,5>|pooler`
- only in final/: `sk2<1,16,4,1,4,1,5>|unpooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4> | sk2<2,32,4,2,2,2,3> | sk2<1,16,4,1,4,1,5>|unpooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4>|unpooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4>|unpooler`
- only in final_v2/: `sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5>|unpooler`
- only in final_v2/: `sk2<1,16,4,1,8,1,5>|pooler`
- only in final_v2/: `sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,16,4,1,4,1,5> | sk2<2,32,4,2,2,2,3>|unpooler`

### decode_stack10_agent.md

21 rows/lines only in final/, 21 only in final_v2/, 121 identical in total; of the final/-only rows 1 differ from a final_v2/ row ONLY by the pooler/unpooler word (label cells, e.g. `moved_to_from`) and are not listed

- only in final/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<2,32,2,2,2,2,5> / sk2<1,16,4,1,4,1… |  | (all shapes) |  | 14.43 | 14.42 | 13.57 | 3.58 | 3.92`
- only in final/: `| SHAPE | unpooler | sk2<1,8,1,1,8,2,4> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 2.24 > 2x group median 1.03 |  |  `
- only in final/: `| SHAPE | unpooler | sk2<1,8,1,1,8,2,4> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | time-moved flag (rule A 3.58 / rule B 4`
- only in final/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2,3> |  | (all shapes) |  | 13.62 | 13.68 | 18.13 | 17.34 | 17.01 | 0.00 | 0.00 | 2.`
- only in final/: `| SHAPE | pooler | sk2<2,32,4,2,2,2,3> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 13.68 / r`
- only in final/: `| SHAPE | pooler | sk2<2,32,4,2,2,2,3> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 13.62 / ru`
- only in final/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2,3> | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  | `
- only in final/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2,3> | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  `
- only in final/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2,3> | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2,3> | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2,3> | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2,3> | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | `
- only in final/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  | `
- only in final/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2,3> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | unpooler | sk2<1,16,4,1,4,1,5> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<2,32,4,2,2,2,3> / sk2<1,16,4,1,4,1… |  | (all shapes) |  | 13.62 | 13.68 | 13.57 | 3.58 | 3.92`
- only in final_v2/: `| SHAPE | unpooler | sk2<1,8,1,1,8,2,4> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 2.24 > 2x group median 0.98 |  |  `
- only in final_v2/: `| SHAPE | unpooler | sk2<1,8,1,1,8,2,4> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 2.05 > 2x group median 0.9`
- only in final_v2/: `| SHAPE | unpooler | sk2<2,32,4,2,2,2,3> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 13.68 /`
- only in final_v2/: `| SHAPE | unpooler | sk2<2,32,4,2,2,2,3> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 13.62 / `
- only in final_v2/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> |  | (all shapes) |  | 14.43 | 14.42 | 18.13 | 17.34 | 17.01 | 0.45 | 0.43 | 2.`
- only in final_v2/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  | `
- only in final_v2/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  `
- only in final_v2/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | `
- only in final_v2/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  | `
- only in final_v2/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | unpooler | sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2,3> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`

### decode_v2bw4_agent.csv

24 rows/lines only in final/, 24 only in final_v2/, 79 identical in total; of the final/-only rows 3 differ from a final_v2/ row ONLY by the pooler/unpooler word (label cells, e.g. `moved_to_from`) and are not listed

- only in final/: `sk2<1,8,1,1,8,2,4> | sk2<2,32,2,2,2,2,5> | sk2<1,16,4,1,4,1,5>|unpooler`
- only in final/: `sk2<1,8,1,1,8,2,4>|unpooler`
- only in final/: `sk2<1,8,1,1,8,2,4>|unpooler`
- only in final/: `sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,4,2,2,2,3>|pooler`
- only in final/: `sk2<1,16,4,1,4,1,5> | sk2<2,32,2,2,2,2,5>|unpooler`
- only in final/: `sk2<2,32,2,2,2,2,5>|unpooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4> | sk2<2,32,4,2,2,2,3> | sk2<1,16,4,1,4,1,5>|unpooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4>|unpooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4>|unpooler`
- only in final_v2/: `sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,8,1,1,8,2,4> | sk2<1,16,4,1,4,1,5> | sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,8,4,1,8,1,6> | sk2<1,16,4,1,8,1,5> | sk2<2,32,2,2,2,2,5>|pooler`
- only in final_v2/: `sk2<1,16,4,1,4,1,5> | sk2<2,32,4,2,2,2,3>|unpooler`
- only in final_v2/: `sk2<2,32,4,2,2,2,3>|unpooler`

### decode_v2bw4_agent.md

24 rows/lines only in final/, 24 only in final_v2/, 106 identical in total; of the final/-only rows 0 differ from a final_v2/ row ONLY by the pooler/unpooler word (label cells, e.g. `moved_to_from`) and are not listed

- only in final/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<2,32,2,2,2,2,5> / sk2<1,16,4,1,4,1… |  | (all shapes) |  | 14.08 | 14.16 | 13.26 | 3.86 | 3.41`
- only in final/: `| SHAPE | unpooler | sk2<1,8,1,1,8,2,4> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 2.21 > 2x group median 1.0`
- only in final/: `| SHAPE | unpooler | sk2<1,8,1,1,8,2,4> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | time-moved flag (rule A 3.41 / rule B 3.87 us (`
- only in final/: `| SHAPE | unpooler | sk2<2,32,2,2,2,2,5> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 14.16 /`
- only in final/: `| SHAPE | unpooler | sk2<2,32,2,2,2,2,5> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 14.08 / `
- only in final/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… |  | (all shapes) |  | 13.46 | 13.49 | 18.69 | 17.70 | 18.85`
- only in final/: `| SHAPE | pooler | sk2<2,32,4,2,2,2,3> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 13.49 / r`
- only in final/: `| SHAPE | pooler | sk2<2,32,4,2,2,2,3> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 13.46 / ru`
- only in final/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  | `
- only in final/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  `
- only in final/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  | `
- only in final/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  `
- only in final/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  `
- only in final/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  `
- only in final/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  | `
- only in final/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  | `
- only in final/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | unpooler | sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2,5> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final/: `| GROUP | unpooler | sk2<2,32,2,2,2,2,5> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<2,32,4,2,2,2,3> / sk2<1,16,4,1,4,1… |  | (all shapes) |  | 13.46 | 13.49 | 13.26 | 3.86 | 3.41`
- only in final_v2/: `| SHAPE | unpooler | sk2<1,8,1,1,8,2,4> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 2.21 > 2x group median 0.9`
- only in final_v2/: `| SHAPE | unpooler | sk2<1,8,1,1,8,2,4> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 1.95 > 2x group median 0.96; time-`
- only in final_v2/: `| SHAPE | unpooler | sk2<2,32,4,2,2,2,3> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 13.49 /`
- only in final_v2/: `| SHAPE | unpooler | sk2<2,32,4,2,2,2,3> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 13.46 / `
- only in final_v2/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… |  | (all shapes) |  | 14.08 | 14.16 | 18.69 | 17.70 | 18.85`
- only in final_v2/: `| SHAPE | pooler | sk2<2,32,2,2,2,2,5> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 14.16 / r`
- only in final_v2/: `| SHAPE | pooler | sk2<2,32,2,2,2,2,5> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 14.08 / ru`
- only in final_v2/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  | `
- only in final_v2/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  `
- only in final_v2/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  | `
- only in final_v2/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  `
- only in final_v2/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  `
- only in final_v2/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  `
- only in final_v2/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  | `
- only in final_v2/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  | `
- only in final_v2/: `| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | unpooler | sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2,3> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`
- only in final_v2/: `| GROUP | unpooler | sk2<2,32,4,2,2,2,3> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |`


## Byte-identical files

- attention_agent.csv
- attention_agent.md
- attention_checks.json
- attention_numeric.csv
- attention_numeric.md
- attention_shape_totals.csv
- bf16_agent.csv
- bf16_agent.md
- bf16_checks.json
- bf16_numeric.csv
- bf16_numeric.md
- bf16_offset_regression.json
- bf16_shape_totals.csv
- decode_stack10_checks.json
- decode_stack10_shape_totals.csv
- decode_v2bw4_checks.json
- decode_v2bw4_shape_totals.csv
- floors_curves.md
- floors_pass_p4.md
- gates.json
- moe_agent.csv
- moe_agent.md
- moe_checks.json
- moe_numeric.csv
- moe_numeric.md
- moe_shape_totals.csv
- p4_status.json
- prefill_agent.csv
- prefill_agent.md
- prefill_checks.json
- prefill_dropped_share_rows.csv
- prefill_numeric.csv
- prefill_numeric.md
- prefill_shape_totals.csv

