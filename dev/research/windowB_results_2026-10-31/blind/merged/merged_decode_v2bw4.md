# Merged reviewer answers: decode_v2bw4

Table `decode_v2bw4_agent.csv` md5 `0b19ef4a15c6aea1a360ea50943f3ee0`; prompt md5 `341e38fb`; written by `agent_kit/merge.py merge`. **No majority vote**: a row is CONFIRMED only when at least 2 VALID answers exist, all of them agree on `why_kind`, `needed` and `cut_kind`, and none has confidence `low`; everything else with >= 2 valid answers is DISAGREE (it gets a causal test, not a vote). Invalid rows do not count. Agreement is on the three labels only; a confirmed label is not a confirmed number (`est_us` is shown per reviewer, never merged).

## Reviewers

| reviewer | file | valid rows | file-level problems |
|---|---|---|---|
| kimi | dev/research/windowB_results_2026-10-31/blind/kimi/decode_v2bw4.json | 103 of 103 | - |
| deepseek | dev/research/windowB_results_2026-10-31/blind/deepseek/decode_v2bw4.json | 103 of 103 | - |
| codex | dev/research/windowB_results_2026-10-31/blind/codex/decode_v2bw4.json | 103 of 103 | - |
| kernellab | dev/research/windowB_results_2026-10-31/blind/kernellab/decode_v2bw4.json | 103 of 103 | - |

## Summary

| status | rows |
|---|---|
| DISAGREE | 103 |

## All rows

| row | kind | op/role/phase | shape | status | reason |
|---|---|---|---|---|---|
| 0 | GROUP | kernel/moe/- | (all shapes) | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide) |
| 1 | SHAPE | kernel/moe/- | batch=32 ctx=80000 layer=sliding load=decode 32  | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide) |
| 2 | SHAPE | kernel/moe/- | batch=32 ctx=80000 layer=full load=decode 32 spr | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide) |
| 3 | SHAPE | kernel/moe/- | batch=16 ctx=80000 layer=sliding load=decode 16  | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide) |
| 4 | SHAPE | kernel/moe/- | batch=1 ctx=80000 layer=sliding load=verify 1 q_ | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide) |
| 5 | SHAPE | kernel/moe/- | batch=1 ctx=80000 layer=sliding load=decode 1 | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide) |
| 6 | GROUP | kernel/attn/- | (all shapes) | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=overlap_hide, codex=tile_occupancy, kernellab=fuse_fewer_launches) |
| 7 | SHAPE | kernel/attn/- | batch=32 ctx=80000 layer=full load=decode 32 spr | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=overlap_hide, codex=layout_repack, kernellab=fuse_fewer_launches) |
| 8 | SHAPE | kernel/attn/- | batch=1 ctx=80000 layer=sliding load=verify 1 q_ | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches) |
| 9 | SHAPE | kernel/attn/- | batch=32 ctx=80000 layer=sliding load=decode 32  | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches) |
| 10 | SHAPE | kernel/attn/- | batch=16 ctx=80000 layer=sliding load=decode 16  | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches) |
| 11 | SHAPE | kernel/attn/- | batch=1 ctx=80000 layer=sliding load=decode 1 | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches) |
| 12 | GROUP | kernel/glue/- | (all shapes) | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 13 | SHAPE | kernel/glue/- | batch=1 ctx=80000 layer=sliding load=verify 1 q_ | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 14 | SHAPE | kernel/glue/- | batch=1 ctx=80000 layer=sliding load=verify 1 q_ | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 15 | SHAPE | kernel/glue/- | batch=32 ctx=80000 layer=sliding load=decode 32  | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 16 | SHAPE | kernel/glue/- | batch=32 ctx=80000 layer=full load=decode 32 spr | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 17 | SHAPE | kernel/glue/- | batch=1 ctx=80000 layer=sliding load=decode 1 | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 18 | SHAPE | kernel/glue/- | batch=1 ctx=80000 layer=sliding load=decode 1 | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 19 | SHAPE | kernel/glue/- | batch=16 ctx=80000 layer=sliding load=decode 16  | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 20 | SHAPE | kernel/glue/- | batch=32 ctx=80000 layer=full load=decode 32 spr | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 21 | SHAPE | kernel/glue/- | batch=16 ctx=80000 layer=sliding load=decode 16  | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 22 | GROUP | kernel/router/- | (all shapes) | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_bytes, deepseek=fuse_fewer_launches, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kernellab |
| 23 | GROUP | kernel/qkv/- | (all shapes) | DISAGREE | why_kind differs (kimi=at_floor, deepseek=untested_hypothesis, codex=at_floor, kernellab=at_floor); needed differs (kimi=needed, deepseek=cuttable, codex=needed, kernellab=needed); cut_kind differs (kimi=none, deepseek=tile_occupancy, codex=none, kernellab=fewer_bytes) |
| 24 | GROUP | kernel/unpooler/- | (all shapes) | DISAGREE | why_kind differs (kimi=at_floor, deepseek=untested_hypothesis, codex=untested_hypothesis, kernellab=at_floor); needed differs (kimi=needed, deepseek=cuttable, codex=needed, kernellab=needed); cut_kind differs (kimi=none, deepseek=fuse_fewer_launches, codex=none, kernellab=fewer_bytes) |
| 25 | SHAPE | kernel/unpooler/- | batch=1 ctx=80000 layer=sliding load=verify 1 q_ | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_bytes, deepseek=fuse_fewer_launches, codex=overlap_hide, kernellab=overlap_hide); confidence low: kernellab |
| 26 | SHAPE | kernel/unpooler/- | batch=1 ctx=80000 layer=sliding load=decode 1 | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=fuse_fewer_launches, codex=overlap_hide, kernellab=overlap_hide); confidence low: kernellab |
| 27 | SHAPE | kernel/unpooler/- | batch=32 ctx=80000 layer=sliding load=decode 32  | DISAGREE | why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 28 | SHAPE | kernel/unpooler/- | batch=32 ctx=80000 layer=full load=decode 32 spr | DISAGREE | why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 29 | GROUP | kernel/pooler/- | (all shapes) | DISAGREE | why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 30 | SHAPE | kernel/pooler/- | batch=16 ctx=80000 layer=sliding load=decode 16  | DISAGREE | cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 31 | SHAPE | kernel/pooler/- | batch=32 ctx=80000 layer=sliding load=decode 32  | DISAGREE | why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 32 | SHAPE | kernel/pooler/- | batch=32 ctx=80000 layer=full load=decode 32 spr | DISAGREE | why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 33 | GROUP | kernel/o/- | (all shapes) | DISAGREE | cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 34 | SHAPE | kernel/o/- | batch=32 ctx=80000 layer=sliding load=decode 32  | DISAGREE | cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 35 | SHAPE | kernel/o/- | batch=32 ctx=80000 layer=full load=decode 32 spr | DISAGREE | cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 36 | SHAPE | kernel/o/- | batch=16 ctx=80000 layer=sliding load=decode 16  | DISAGREE | cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 37 | SHAPE | kernel/o/- | batch=1 ctx=80000 layer=sliding load=decode 1 | DISAGREE | cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 38 | SHAPE | kernel/o/- | batch=1 ctx=80000 layer=sliding load=verify 1 q_ | DISAGREE | cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 39 | GROUP | phase/qkv/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 40 | GROUP | phase/attn/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 41 | GROUP | phase/o/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 42 | GROUP | phase/glue/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab |
| 43 | GROUP | phase/pooler/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 44 | GROUP | phase/moe/dequant | (all shapes) | DISAGREE | cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab |
| 45 | GROUP | phase/unpooler/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 46 | GROUP | phase/qkv/dequant | (all shapes) | DISAGREE | cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab |
| 47 | GROUP | phase/attn/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab |
| 48 | GROUP | phase/o/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab |
| 49 | GROUP | phase/glue/compute_alu | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_flops, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab |
| 50 | GROUP | phase/pooler/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab |
| 51 | GROUP | phase/moe/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 52 | GROUP | phase/unpooler/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab |
| 53 | GROUP | phase/qkv/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab |
| 54 | GROUP | phase/attn/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab |
| 55 | GROUP | phase/o/dequant | (all shapes) | DISAGREE | cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: kimi, codex, kernellab |
| 56 | GROUP | phase/pooler/dequant | (all shapes) | DISAGREE | cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab |
| 57 | GROUP | phase/moe/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab |
| 58 | GROUP | phase/unpooler/dequant | (all shapes) | DISAGREE | cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: kimi, codex, kernellab |
| 59 | GROUP | phase/qkv/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab |
| 60 | GROUP | phase/attn/load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: kimi, deepseek, codex, kernellab |
| 61 | GROUP | phase/o/mma | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: kimi, codex, kernellab |
| 62 | GROUP | phase/pooler/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab |
| 63 | GROUP | phase/moe/mma | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab |
| 64 | GROUP | phase/unpooler/mma | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: kimi, codex, kernellab |
| 65 | GROUP | phase/qkv/mma | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab |
| 66 | GROUP | phase/attn/atomics_merge | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=other, codex=sync_removal, kernellab=other); confidence low: kimi, deepseek, codex, kernellab |
| 67 | GROUP | phase/o/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab |
| 68 | GROUP | phase/pooler/mma | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab |
| 69 | GROUP | phase/moe/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab |
| 70 | GROUP | phase/unpooler/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab |
| 71 | GROUP | phase/qkv/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: codex, kernellab |
| 72 | GROUP | phase/o/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab |
| 73 | GROUP | phase/pooler/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: codex, kernellab |
| 74 | GROUP | phase/moe/pdl_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab |
| 75 | GROUP | phase/unpooler/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab |
| 76 | GROUP | phase/o/pdl_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: kimi, deepseek, codex, kernellab |
| 77 | GROUP | phase/pooler/load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab |
| 78 | GROUP | phase/moe/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: deepseek, codex, kernellab |
| 79 | GROUP | phase/pooler/atomics_merge | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=other, codex=sync_removal, kernellab=other); confidence low: deepseek, codex, kernellab |
| 80 | GROUP | phase/moe/load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab |
| 81 | GROUP | phase/pooler/pdl_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab |
| 82 | GROUP | phase/moe/atomics_merge | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=other, codex=sync_removal, kernellab=other); confidence low: deepseek, codex, kernellab |
| 83 | GROUP | phase/attn/dequant | (all shapes) | DISAGREE | cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: kimi, codex, kernellab |
| 84 | GROUP | phase/glue/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 85 | GROUP | phase/attn/mma | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: kimi, codex, kernellab |
| 86 | GROUP | phase/glue/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab |
| 87 | GROUP | phase/attn/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab |
| 88 | GROUP | phase/glue/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab |
| 89 | GROUP | phase/glue/load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: kimi, deepseek, codex, kernellab |
| 90 | GROUP | phase/qkv/load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab |
| 91 | GROUP | phase/unpooler/load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab |
| 92 | GROUP | phase/qkv/pdl_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab |
| 93 | GROUP | phase/router/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 94 | GROUP | phase/router/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab |
| 95 | GROUP | phase/router/mma | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab |
| 96 | GROUP | phase/router/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab |
| 97 | GROUP | phase/router/dequant | (all shapes) | DISAGREE | cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab |
| 98 | GROUP | phase/router/pdl_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab |
| 99 | GROUP | phase/router/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: deepseek, codex, kernellab |
| 100 | GROUP | phase/unpooler/pdl_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab |
| 101 | GROUP | phase/glue/pdl_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: kimi, deepseek, codex, kernellab |
| 102 | GROUP | phase/o/load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab |

## DISAGREE (each valid reviewer's own words)

### row 0: GROUP kernel/moe/- [(all shapes)]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The achievable-floor gap is consistent with dequantization, synchronization, and memory-latency overhead beyond compulsory expert-byte movement, but no causal arm apportions that gap.
  - mechanism: The fused MoE kernel streams routed NVFP4 expert codes and scales, then performs dequantization, matrix math, and combine; actual routing determines the byte floor, while scheduling determines how much of that traffic is exposed.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 79.8211 us summed across the represented shapes. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 79.8211 (claimed), rule_risk none
  - why_lost: 88.209 µs at decode 32 full against a 65.1446 µs achievable stream floor (23.0644 µs over). No stamps arm exists for this candidate, so the split between the dequant loop, the MMA and the wait is untested; the ncu mix (40.417% dequant, 20.314% barrier_wait) points at a dequant/MMA serialization, and read as time the dequant share would be 35.6514 µs.
  - mechanism: NVFP4 expert weights (283.1155 MB at decode 32 full) are expanded to BF16 inside moe_fused and fed to wgmma; ncu books 40.417% of the kernel's PC samples in the dequant loop, 15.47% in MMA and 20.314% in barrier_wait.
  - falsifier: stamps arm on moe_fused at decode 32 full bracketing the dequant loop: if the conversion is the limiter the dequant bracket should measure about 35.6514 µs; if the dequant and MMA brackets together measure about 65.1446 µs the kernel is at its stream floor and the hypothesis is false.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 90.336 us against the supplied achievable floor 65.1446 us. Hypothesis: conversion dependency chains, uneven routed jobs and grid publication/finalization leave exposed overhead beyond mandatory weight transport. The floor uses actual routing for the sampled input; its excess over the implied SOL basis is not removable work. Sampling does not separate these causes.
  - mechanism: A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the excess, eliminating that work diagnostically should reduce the measured interval toward 65.1446 us; if it remains near 90.336 us, transport or launch behavior explains more. Then verify any correct scheduling change on the complete replay.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 79.8211 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 88.209 us vs floor 58.9824 us (ratio 1.4955); d32s 90.336 us vs floor 58.9824 us (ratio 1.5316); d16s 78.064 us vs floor 58.9824 us (ratio 1.3235); v1s 56.176 us vs floor 41.2877 us (ratio 1.3606); d1s 22.56 us vs floor 11.7965 us (ratio 1.9124). Hypothesis: with few tokens per expert the job pool keeps too few weight bytes in flight (prologue: routing count after the wait, ring fill, dependent expert stages), so the kernel runs below stream bandwidth; at larger batch per-expert tile shapes and the dequant/MMA path may set the pace instead of HBM.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth.
  - falsifier: bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 1: SHAPE kernel/moe/- [batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The achievable-floor gap is consistent with dequantization, synchronization, and memory-latency overhead beyond compulsory expert-byte movement, but no causal arm apportions that gap.
  - mechanism: The fused MoE kernel streams routed NVFP4 expert codes and scales, then performs dequantization, matrix math, and combine; actual routing determines the byte floor, while scheduling determines how much of that traffic is exposed.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 25.1914 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 25.1914 (claimed), rule_risk none
  - why_lost: 90.336 µs at decode 32 sliding against a 65.1446 µs achievable stream floor (25.1914 µs over). No stamps arm exists for this candidate, so the split between the dequant loop, the MMA and the wait is untested; the ncu mix (39.199% dequant, 19.95% barrier_wait) points at a dequant/MMA serialization, and read as time the dequant share would be 35.4108 µs.
  - mechanism: NVFP4 expert weights (283.1155 MB at decode 32 sliding) are expanded to BF16 inside moe_fused and fed to wgmma; ncu books 39.199% of the kernel's PC samples in the dequant loop, 15.131% in MMA and 19.95% in barrier_wait.
  - falsifier: stamps arm on moe_fused at decode 32 sliding bracketing the dequant loop: if the conversion is the limiter the dequant bracket should measure about 35.4108 µs; if the dequant and MMA brackets together measure about 65.1446 µs the kernel is at its stream floor and the hypothesis is false.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 90.336 us against the supplied achievable floor 65.1446 us. Hypothesis: conversion dependency chains, uneven routed jobs and grid publication/finalization leave exposed overhead beyond mandatory weight transport. The floor uses actual routing for the sampled input; its excess over the implied SOL basis is not removable work. Sampling does not separate these causes.
  - mechanism: A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the excess, eliminating that work diagnostically should reduce the measured interval toward 65.1446 us; if it remains near 90.336 us, transport or launch behavior explains more. Then verify any correct scheduling change on the complete replay.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 25.1914 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32s 90.336 us vs floor 58.9824 us (ratio 1.5316). Hypothesis: with few tokens per expert the job pool keeps too few weight bytes in flight (prologue: routing count after the wait, ring fill, dependent expert stages), so the kernel runs below stream bandwidth; at larger batch per-expert tile shapes and the dequant/MMA path may set the pace instead of HBM.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth.
  - falsifier: bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 2: SHAPE kernel/moe/- [batch=32 ctx=80000 layer=full load=decode 32 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The achievable-floor gap is consistent with dequantization, synchronization, and memory-latency overhead beyond compulsory expert-byte movement, but no causal arm apportions that gap.
  - mechanism: The fused MoE kernel streams routed NVFP4 expert codes and scales, then performs dequantization, matrix math, and combine; actual routing determines the byte floor, while scheduling determines how much of that traffic is exposed.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 23.0644 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 23.0644 (claimed), rule_risk none
  - why_lost: 88.209 µs at decode 32 full against a 65.1446 µs achievable stream floor (23.0644 µs over). No stamps arm exists for this candidate, so the split between the dequant loop, the MMA and the wait is untested; the ncu mix (40.417% dequant, 20.314% barrier_wait) points at a dequant/MMA serialization, and read as time the dequant share would be 35.6514 µs.
  - mechanism: NVFP4 expert weights (283.1155 MB at decode 32 full) are expanded to BF16 inside moe_fused and fed to wgmma; ncu books 40.417% of the kernel's PC samples in the dequant loop, 15.47% in MMA and 20.314% in barrier_wait.
  - falsifier: stamps arm on moe_fused at decode 32 full bracketing the dequant loop: if the conversion is the limiter the dequant bracket should measure about 35.6514 µs; if the dequant and MMA brackets together measure about 65.1446 µs the kernel is at its stream floor and the hypothesis is false.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 88.209 us against the supplied achievable floor 65.1446 us. Hypothesis: conversion dependency chains, uneven routed jobs and grid publication/finalization leave exposed overhead beyond mandatory weight transport. The floor uses actual routing for the sampled input; its excess over the implied SOL basis is not removable work. Sampling does not separate these causes.
  - mechanism: A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the excess, eliminating that work diagnostically should reduce the measured interval toward 65.1446 us; if it remains near 88.209 us, transport or launch behavior explains more. Then verify any correct scheduling change on the complete replay.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 23.0644 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 88.209 us vs floor 58.9824 us (ratio 1.4955). Hypothesis: with few tokens per expert the job pool keeps too few weight bytes in flight (prologue: routing count after the wait, ring fill, dependent expert stages), so the kernel runs below stream bandwidth; at larger batch per-expert tile shapes and the dequant/MMA path may set the pace instead of HBM.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth.
  - falsifier: bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 3: SHAPE kernel/moe/- [batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The achievable-floor gap is consistent with dequantization, synchronization, and memory-latency overhead beyond compulsory expert-byte movement, but no causal arm apportions that gap.
  - mechanism: The fused MoE kernel streams routed NVFP4 expert codes and scales, then performs dequantization, matrix math, and combine; actual routing determines the byte floor, while scheduling determines how much of that traffic is exposed.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 12.9194 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 12.9194 (claimed), rule_risk none
  - why_lost: 78.064 µs at decode 16 sliding against a 65.1446 µs achievable stream floor (12.9194 µs over). No stamps arm exists for this candidate, so the split between the dequant loop, the MMA and the wait is untested; the ncu mix (55.938% dequant, 6.152% barrier_wait) points at a dequant/MMA serialization, and read as time the dequant share would be 43.6674 µs.
  - mechanism: NVFP4 expert weights (283.1155 MB at decode 16 sliding) are expanded to BF16 inside moe_fused and fed to wgmma; ncu books 55.938% of the kernel's PC samples in the dequant loop, 4.097% in MMA and 6.152% in barrier_wait.
  - falsifier: stamps arm on moe_fused at decode 16 sliding bracketing the dequant loop: if the conversion is the limiter the dequant bracket should measure about 43.6674 µs; if the dequant and MMA brackets together measure about 65.1446 µs the kernel is at its stream floor and the hypothesis is false.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 78.064 us against the supplied achievable floor 65.1446 us. Hypothesis: conversion dependency chains, uneven routed jobs and grid publication/finalization leave exposed overhead beyond mandatory weight transport. The floor uses actual routing for the sampled input; its excess over the implied SOL basis is not removable work. Sampling does not separate these causes.
  - mechanism: A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the excess, eliminating that work diagnostically should reduce the measured interval toward 65.1446 us; if it remains near 78.064 us, transport or launch behavior explains more. Then verify any correct scheduling change on the complete replay.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 12.9194 (claimed), rule_risk none
  - why_lost: Kernel per shape: d16s 78.064 us vs floor 58.9824 us (ratio 1.3235). Hypothesis: with few tokens per expert the job pool keeps too few weight bytes in flight (prologue: routing count after the wait, ring fill, dependent expert stages), so the kernel runs below stream bandwidth; at larger batch per-expert tile shapes and the dequant/MMA path may set the pace instead of HBM.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth.
  - falsifier: bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 4: SHAPE kernel/moe/- [batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The achievable-floor gap is consistent with dequantization, synchronization, and memory-latency overhead beyond compulsory expert-byte movement, but no causal arm apportions that gap.
  - mechanism: The fused MoE kernel streams routed NVFP4 expert codes and scales, then performs dequantization, matrix math, and combine; actual routing determines the byte floor, while scheduling determines how much of that traffic is exposed.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 10.0143 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 10.0143 (claimed), rule_risk none
  - why_lost: 56.176 µs at verify 1 sliding against a 46.1617 µs achievable stream floor (10.0143 µs over). No stamps arm exists for this candidate, so the split between the dequant loop, the MMA and the wait is untested; the ncu mix (53.52% dequant, 7.568% barrier_wait) points at a dequant/MMA serialization, and read as time the dequant share would be 30.0654 µs.
  - mechanism: NVFP4 expert weights (198.1809 MB at verify 1 sliding) are expanded to BF16 inside moe_fused and fed to wgmma; ncu books 53.52% of the kernel's PC samples in the dequant loop, 4.746% in MMA and 7.568% in barrier_wait.
  - falsifier: stamps arm on moe_fused at verify 1 sliding bracketing the dequant loop: if the conversion is the limiter the dequant bracket should measure about 30.0654 µs; if the dequant and MMA brackets together measure about 46.1617 µs the kernel is at its stream floor and the hypothesis is false.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 56.176 us against the supplied achievable floor 46.1617 us. Hypothesis: conversion dependency chains, uneven routed jobs and grid publication/finalization leave exposed overhead beyond mandatory weight transport. The floor uses actual routing for the sampled input; its excess over the implied SOL basis is not removable work. Sampling does not separate these causes.
  - mechanism: A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the excess, eliminating that work diagnostically should reduce the measured interval toward 46.1617 us; if it remains near 56.176 us, transport or launch behavior explains more. Then verify any correct scheduling change on the complete replay.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 10.0143 (claimed), rule_risk none
  - why_lost: Kernel per shape: v1s 56.176 us vs floor 41.2877 us (ratio 1.3606). Hypothesis: with few tokens per expert the job pool keeps too few weight bytes in flight (prologue: routing count after the wait, ring fill, dependent expert stages), so the kernel runs below stream bandwidth; at larger batch per-expert tile shapes and the dequant/MMA path may set the pace instead of HBM.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth.
  - falsifier: bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 5: SHAPE kernel/moe/- [batch=1 ctx=80000 layer=sliding load=decode 1]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The achievable-floor gap is consistent with dequantization, synchronization, and memory-latency overhead beyond compulsory expert-byte movement, but no causal arm apportions that gap.
  - mechanism: The fused MoE kernel streams routed NVFP4 expert codes and scales, then performs dequantization, matrix math, and combine; actual routing determines the byte floor, while scheduling determines how much of that traffic is exposed.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 8.6316 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 8.6316 (claimed), rule_risk none
  - why_lost: 22.56 µs at decode 1 sliding against a 13.9284 µs achievable stream floor (8.6316 µs over). No stamps arm exists for this candidate, so the split between the dequant loop, the MMA and the wait is untested; the ncu mix (41.535% dequant, 14.007% barrier_wait) points at a dequant/MMA serialization, and read as time the dequant share would be 9.3703 µs.
  - mechanism: NVFP4 expert weights (56.6231 MB at decode 1 sliding) are expanded to BF16 inside moe_fused and fed to wgmma; ncu books 41.535% of the kernel's PC samples in the dequant loop, 4.06% in MMA and 14.007% in barrier_wait.
  - falsifier: stamps arm on moe_fused at decode 1 sliding bracketing the dequant loop: if the conversion is the limiter the dequant bracket should measure about 9.3703 µs; if the dequant and MMA brackets together measure about 13.9284 µs the kernel is at its stream floor and the hypothesis is false.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 22.56 us against the supplied achievable floor 13.9284 us. Hypothesis: conversion dependency chains, uneven routed jobs and grid publication/finalization leave exposed overhead beyond mandatory weight transport. The floor uses actual routing for the sampled input; its excess over the implied SOL basis is not removable work. Sampling does not separate these causes.
  - mechanism: A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the excess, eliminating that work diagnostically should reduce the measured interval toward 13.9284 us; if it remains near 22.56 us, transport or launch behavior explains more. Then verify any correct scheduling change on the complete replay.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 8.6316 (claimed), rule_risk none
  - why_lost: Kernel per shape: d1s 22.56 us vs floor 11.7965 us (ratio 1.9124). Hypothesis: with few tokens per expert the job pool keeps too few weight bytes in flight (prologue: routing count after the wait, ring fill, dependent expert stages), so the kernel runs below stream bandwidth; at larger batch per-expert tile shapes and the dequant/MMA path may set the pace instead of HBM.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth.
  - falsifier: bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 6: GROUP kernel/attn/- [(all shapes)]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=overlap_hide, codex=tile_occupancy, kernellab=fuse_fewer_launches)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The gap is consistent with exposed KV/dequantization and synchronization work, but a streaming floor alone cannot identify the controlling critical path.
  - mechanism: Attention reads FP8 K/V, dequantizes, and performs score/value math over every required key; full-context decode has substantial KV traffic, whereas short sliding shapes can expose fixed and dependency overhead.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 56.2275 us summed across the represented shapes. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 56.2275 (claimed), rule_risk none
  - why_lost: 170.417 µs against a 137.2058 µs stream floor (33.2112 µs over) while 51.352% of the samples sit in barrier_wait: the KV dequant and the smem staging are not hidden under the MMA, so the tensor cores idle while HBM still holds the bytes. At decode 1 the same kernel is 5.088 µs against a 0.6643 µs achievable floor: the fixed cost again.
  - mechanism: the FP8 KV cache (606.208 MB at decode 32 full) is staged through smem and dequantized to BF16 for the FA3-style MMA; ncu books 51.352% barrier_wait and 23.105% unattributed at decode 32 full, plus 18.358% in the dequant.
  - falsifier: stamps arm on attn_kernel splitting work, barrier_wait and load at decode 32 full: if the 33.2112 µs excess is the unhidden KV dequant the barrier bracket should carry roughly 33.2112 µs above its floor share; if the brackets sum to about 137.2058 µs the kernel is at its stream floor and the hypothesis is false.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 170.417 us against the supplied achievable floor 137.206 us. Hypothesis: cache/page-index setup, split scheduling, cooperative merge and epilogue dominate the small sliding workload; the full-context member additionally exposes paged-cache transport and decode. The phase shares do not prove the causal split.
  - mechanism: The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a bytes-only causal arm preserving actual page addresses, transactions and staging on the full-context member: if gather transport is the limiter, expect it to remain near 170.417 us rather than reach the supplied 137.206 us floor. Separately use a diagnostic merge-ablation arm and stamps around setup/main-loop/finalization on verify sliding: if setup/merge explains its excess, expect its interval to approach its own supplied floor 0.6643 us rather than remain near 8.208 us. Require lower complete replay time, not a transfer of overlap.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 56.2275 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 170.417 us vs floor 126.2933 us (ratio 1.3494); d32s 10.048 us vs floor 3.2331 us (ratio 3.1078); d16s 8.048 us vs floor 1.6166 us (ratio 4.9785); v1s 8.208 us vs floor 0.1092 us (ratio 75.1465); d1s 5.088 us vs floor 0.1092 us (ratio 46.582). Hypothesis: on sliding layers the KV bytes are tiny and the kernel is latency-bound (launch, split partial merge, serial walk of the window per CTA); on the full layer at batch 32 the extra time over the stream floor is split/merge overhead and tail effects across the grid.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth.
  - falsifier: bytes-only arm (same KV loads, no softmax/MMA/merge): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 7: SHAPE kernel/attn/- [batch=32 ctx=80000 layer=full load=decode 32 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=overlap_hide, codex=layout_repack, kernellab=fuse_fewer_launches)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The gap is consistent with exposed KV/dequantization and synchronization work, but a streaming floor alone cannot identify the controlling critical path.
  - mechanism: Attention reads FP8 K/V, dequantizes, and performs score/value math over every required key; full-context decode has substantial KV traffic, whereas short sliding shapes can expose fixed and dependency overhead.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 33.2112 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 33.2112 (claimed), rule_risk none
  - why_lost: 170.417 µs against a 137.2058 µs stream floor (33.2112 µs over) while 51.352% of the samples sit in barrier_wait: the KV dequant and the smem staging are not hidden under the MMA, so the tensor cores idle while HBM still holds the bytes.
  - mechanism: the FP8 KV cache (606.208 MB at decode 32 full) is staged through smem and dequantized to BF16 for the FA3-style MMA; ncu books 51.352% barrier_wait and 23.105% unattributed at decode 32 full, plus 18.358% in the dequant.
  - falsifier: stamps arm on attn_kernel splitting work, barrier_wait and load at decode 32 full: if the 33.2112 µs excess is the unhidden KV dequant the barrier bracket should carry roughly 33.2112 µs above its floor share; if the brackets sum to about 137.2058 µs the kernel is at its stream floor and the hypothesis is false.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 170.417 us against the supplied achievable floor 137.206 us. Hypothesis: paged-cache gather/operand staging and decode prevent the full-context stream from reaching the supplied stream floor; large barrier samples locate waits but cannot distinguish transport from dependency/issue limits.
  - mechanism: The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Use a bytes-only causal arm preserving the actual page addresses, transactions and staging, plus a diagnostic merge-ablation arm and stamps around prologue/main-loop/finalization. If gather transport explains the full-context gap, bytes-only should remain near 170.417 us; if setup/merge explains sliding excess, its diagnostic ablation should move that shape toward the cited floor 137.206 us. Measure the whole replay and reject improvements that merely shift overlap.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 33.2112 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 170.417 us vs floor 126.2933 us (ratio 1.3494). Hypothesis: on sliding layers the KV bytes are tiny and the kernel is latency-bound (launch, split partial merge, serial walk of the window per CTA); on the full layer at batch 32 the extra time over the stream floor is split/merge overhead and tail effects across the grid.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth.
  - falsifier: bytes-only arm (same KV loads, no softmax/MMA/merge): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 8: SHAPE kernel/attn/- [batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The gap is consistent with exposed KV/dequantization and synchronization work, but a streaming floor alone cannot identify the controlling critical path.
  - mechanism: Attention reads FP8 K/V, dequantizes, and performs score/value math over every required key; full-context decode has substantial KV traffic, whereas short sliding shapes can expose fixed and dependency overhead.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 7.5437 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `tile_occupancy`, confidence `medium`, est_us 7.5437 (claimed), rule_risk none
  - why_lost: 8.208 µs at verify 1 sliding against a 0.6643 µs floor: the KV bytes per launch are only 0.5243 MB, so this is the fixed launch, prologue and tail of the kernel, not a bandwidth problem (7.5437 µs over).
  - mechanism: the FP8 KV cache (0.5243 MB at verify 1 sliding) is staged through smem and dequantized to BF16 for the FA3-style MMA; ncu books 5.208% barrier_wait and 81.25% unattributed at verify 1 sliding.
  - falsifier: kernel-removed arm: drop the attn launch from the graph at verify 1 sliding; if the excess is this kernel's own fixed cost the shape total should fall by about 7.5437 µs, and if it falls by less the time merely moves to the neighbouring slots.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 8.208 us against the supplied achievable floor 0.6643 us. Hypothesis: cache/page-index setup, split scheduling, cooperative merge and epilogue dominate the small sliding workload; the cited row alone does not separate those costs from paged-load latency. The phase shares do not prove the causal split.
  - mechanism: The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Use a causal stamps arm separating setup, key traversal and cooperative finalization, paired with a diagnostic merge-ablation arm preserving the key loads and attention arithmetic. If setup/merge causes the excess, the diagnostic interval should approach the supplied floor 0.6643 us rather than remain near 8.208 us. A bytes-only control that retains similar latency would instead implicate paged-load startup. Require a lower whole replay, not shifted overlap.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 7.5437 (claimed), rule_risk none
  - why_lost: Kernel per shape: v1s 8.208 us vs floor 0.1092 us (ratio 75.1465). Hypothesis: on sliding layers the KV bytes are tiny and the kernel is latency-bound (launch, split partial merge, serial walk of the window per CTA); on the full layer at batch 32 the extra time over the stream floor is split/merge overhead and tail effects across the grid.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth.
  - falsifier: bytes-only arm (same KV loads, no softmax/MMA/merge): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 9: SHAPE kernel/attn/- [batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The gap is consistent with exposed KV/dequantization and synchronization work, but a streaming floor alone cannot identify the controlling critical path.
  - mechanism: Attention reads FP8 K/V, dequantizes, and performs score/value math over every required key; full-context decode has substantial KV traffic, whereas short sliding shapes can expose fixed and dependency overhead.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 5.5882 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `tile_occupancy`, confidence `medium`, est_us 5.5882 (claimed), rule_risk none
  - why_lost: 10.048 µs at decode 32 sliding against a 4.4598 µs floor: the KV bytes per launch are only 15.5189 MB, so this is the fixed launch, prologue and tail of the kernel, not a bandwidth problem (5.5882 µs over).
  - mechanism: the FP8 KV cache (15.5189 MB at decode 32 sliding) is staged through smem and dequantized to BF16 for the FA3-style MMA; ncu books 2.482% barrier_wait and 71.562% unattributed at decode 32 sliding, plus 13.547% in the dequant.
  - falsifier: kernel-removed arm: drop the attn launch from the graph at decode 32 sliding; if the excess is this kernel's own fixed cost the shape total should fall by about 5.5882 µs, and if it falls by less the time merely moves to the neighbouring slots.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 10.048 us against the supplied achievable floor 4.4598 us. Hypothesis: cache/page-index setup, split scheduling, cooperative merge and epilogue dominate the small sliding workload; the cited row alone does not separate those costs from paged-load latency. The phase shares do not prove the causal split.
  - mechanism: The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Use a causal stamps arm separating setup, key traversal and cooperative finalization, paired with a diagnostic merge-ablation arm preserving the key loads and attention arithmetic. If setup/merge causes the excess, the diagnostic interval should approach the supplied floor 4.4598 us rather than remain near 10.048 us. A bytes-only control that retains similar latency would instead implicate paged-load startup. Require a lower whole replay, not shifted overlap.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 5.5882 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32s 10.048 us vs floor 3.2331 us (ratio 3.1078). Hypothesis: on sliding layers the KV bytes are tiny and the kernel is latency-bound (launch, split partial merge, serial walk of the window per CTA); on the full layer at batch 32 the extra time over the stream floor is split/merge overhead and tail effects across the grid.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth.
  - falsifier: bytes-only arm (same KV loads, no softmax/MMA/merge): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 10: SHAPE kernel/attn/- [batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The gap is consistent with exposed KV/dequantization and synchronization work, but a streaming floor alone cannot identify the controlling critical path.
  - mechanism: Attention reads FP8 K/V, dequantizes, and performs score/value math over every required key; full-context decode has substantial KV traffic, whereas short sliding shapes can expose fixed and dependency overhead.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 5.4607 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `tile_occupancy`, confidence `medium`, est_us 5.4607 (claimed), rule_risk none
  - why_lost: 8.048 µs at decode 16 sliding against a 2.5873 µs floor: the KV bytes per launch are only 7.7595 MB, so this is the fixed launch, prologue and tail of the kernel, not a bandwidth problem (5.4607 µs over).
  - mechanism: the FP8 KV cache (7.7595 MB at decode 16 sliding) is staged through smem and dequantized to BF16 for the FA3-style MMA; ncu books 6.361% barrier_wait and 75.573% unattributed at decode 16 sliding, plus 9.16% in the dequant.
  - falsifier: kernel-removed arm: drop the attn launch from the graph at decode 16 sliding; if the excess is this kernel's own fixed cost the shape total should fall by about 5.4607 µs, and if it falls by less the time merely moves to the neighbouring slots.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 8.048 us against the supplied achievable floor 2.5873 us. Hypothesis: cache/page-index setup, split scheduling, cooperative merge and epilogue dominate the small sliding workload; the cited row alone does not separate those costs from paged-load latency. The phase shares do not prove the causal split.
  - mechanism: The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Use a causal stamps arm separating setup, key traversal and cooperative finalization, paired with a diagnostic merge-ablation arm preserving the key loads and attention arithmetic. If setup/merge causes the excess, the diagnostic interval should approach the supplied floor 2.5873 us rather than remain near 8.048 us. A bytes-only control that retains similar latency would instead implicate paged-load startup. Require a lower whole replay, not shifted overlap.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 5.4607 (claimed), rule_risk none
  - why_lost: Kernel per shape: d16s 8.048 us vs floor 1.6166 us (ratio 4.9785). Hypothesis: on sliding layers the KV bytes are tiny and the kernel is latency-bound (launch, split partial merge, serial walk of the window per CTA); on the full layer at batch 32 the extra time over the stream floor is split/merge overhead and tail effects across the grid.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth.
  - falsifier: bytes-only arm (same KV loads, no softmax/MMA/merge): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 11: SHAPE kernel/attn/- [batch=1 ctx=80000 layer=sliding load=decode 1]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The gap is consistent with exposed KV/dequantization and synchronization work, but a streaming floor alone cannot identify the controlling critical path.
  - mechanism: Attention reads FP8 K/V, dequantizes, and performs score/value math over every required key; full-context decode has substantial KV traffic, whereas short sliding shapes can expose fixed and dependency overhead.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 4.4237 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `tile_occupancy`, confidence `medium`, est_us 4.4237 (claimed), rule_risk none
  - why_lost: 5.088 µs at decode 1 sliding against a 0.6643 µs floor: the KV bytes per launch are only 0.5243 MB, so this is the fixed launch, prologue and tail of the kernel, not a bandwidth problem (4.4237 µs over).
  - mechanism: the FP8 KV cache (0.5243 MB at decode 1 sliding) is staged through smem and dequantized to BF16 for the FA3-style MMA; ncu books 26% barrier_wait and 49% unattributed at decode 1 sliding.
  - falsifier: kernel-removed arm: drop the attn launch from the graph at decode 1 sliding; if the excess is this kernel's own fixed cost the shape total should fall by about 4.4237 µs, and if it falls by less the time merely moves to the neighbouring slots.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 5.088 us against the supplied achievable floor 0.6643 us. Hypothesis: cache/page-index setup, split scheduling, cooperative merge and epilogue dominate the small sliding workload; the cited row alone does not separate those costs from paged-load latency. The phase shares do not prove the causal split.
  - mechanism: The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Use a causal stamps arm separating setup, key traversal and cooperative finalization, paired with a diagnostic merge-ablation arm preserving the key loads and attention arithmetic. If setup/merge causes the excess, the diagnostic interval should approach the supplied floor 0.6643 us rather than remain near 5.088 us. A bytes-only control that retains similar latency would instead implicate paged-load startup. Require a lower whole replay, not shifted overlap.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 4.4237 (claimed), rule_risk none
  - why_lost: Kernel per shape: d1s 5.088 us vs floor 0.1092 us (ratio 46.582). Hypothesis: on sliding layers the KV bytes are tiny and the kernel is latency-bound (launch, split partial merge, serial walk of the window per CTA); on the full layer at batch 32 the extra time over the stream floor is split/merge overhead and tail effects across the grid.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth.
  - falsifier: bytes-only arm (same KV loads, no softmax/MMA/merge): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 12: GROUP kernel/glue/- [(all shapes)]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 45.1213 us summed across the represented shapes. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 45.1213 (claimed), rule_risk none
  - why_lost: 13.312 µs against a 0.6554 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (12.6566 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 1.0486 MB apiece; at decode 32 full the role moves 13.312 µs, 20.3125 times its 0.6554 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 32 full slot should fall by about 13.312 µs, and it is false if it only falls by the 0.6554 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.88 us against the supplied achievable floor 0.5159 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.5159 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 45.1213 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 13.312 us vs floor 0.6554 us (ratio 20.3125); d32s 13.344 us vs floor 0.6554 us (ratio 20.3613); d16s 8.912 us vs floor 0.3277 us (ratio 27.1973); v1s 9.648 us vs floor 0.1638 us (ratio 58.8867); d1s 8.656 us vs floor 0.0205 us (ratio 422.6563). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 13: SHAPE kernel/glue/- [batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 4.3641 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 4.3641 (claimed), rule_risk none
  - why_lost: 4.88 µs against a 0.0819 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (4.7981 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 0.3932 MB apiece; at verify 1 sliding the role moves 4.88 µs, 59.5703 times its 0.0819 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the verify 1 sliding slot should fall by about 4.88 µs, and it is false if it only falls by the 0.0819 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.88 us against the supplied achievable floor 0.5159 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.5159 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 4.3641 (claimed), rule_risk none
  - why_lost: Kernel per shape: v1s 4.88 us vs floor 0.0819 us (ratio 59.5703). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 14: SHAPE kernel/glue/- [batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 4.2521 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 4.2521 (claimed), rule_risk none
  - why_lost: 4.768 µs against a 0.0819 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (4.6861 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 0.3932 MB apiece; at verify 1 sliding the role moves 4.768 µs, 58.2031 times its 0.0819 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the verify 1 sliding slot should fall by about 4.768 µs, and it is false if it only falls by the 0.0819 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.768 us against the supplied achievable floor 0.5159 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.5159 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 4.2521 (claimed), rule_risk none
  - why_lost: Kernel per shape: v1s 4.768 us vs floor 0.0819 us (ratio 58.2031). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 15: SHAPE kernel/glue/- [batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 3.9451 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.9451 (claimed), rule_risk none
  - why_lost: 4.816 µs against a 0.2185 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (4.5975 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 1.0486 MB apiece; at decode 32 sliding the role moves 4.816 µs, 22.0459 times its 0.2185 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 32 sliding slot should fall by about 4.816 µs, and it is false if it only falls by the 0.2185 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.816 us against the supplied achievable floor 0.8709 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.8709 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.9451 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32s 4.816 us vs floor 0.2185 us (ratio 22.0459). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 16: SHAPE kernel/glue/- [batch=32 ctx=80000 layer=full load=decode 32 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 3.9291 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.9291 (claimed), rule_risk none
  - why_lost: 4.8 µs against a 0.2185 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (4.5815 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 1.0486 MB apiece; at decode 32 full the role moves 4.8 µs, 21.9727 times its 0.2185 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 32 full slot should fall by about 4.8 µs, and it is false if it only falls by the 0.2185 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.8 us against the supplied achievable floor 0.8709 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.8709 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.9291 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 4.8 us vs floor 0.2185 us (ratio 21.9727). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 17: SHAPE kernel/glue/- [batch=1 ctx=80000 layer=sliding load=decode 1]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 3.86 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.86 (claimed), rule_risk none
  - why_lost: 4.336 µs against a 0.0102 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (4.3258 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 0.0492 MB apiece; at decode 1 sliding the role moves 4.336 µs, 423.4375 times its 0.0102 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 1 sliding slot should fall by about 4.336 µs, and it is false if it only falls by the 0.0102 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.336 us against the supplied achievable floor 0.476 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.476 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.86 (claimed), rule_risk none
  - why_lost: Kernel per shape: d1s 4.336 us vs floor 0.0102 us (ratio 423.4375). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 18: SHAPE kernel/glue/- [batch=1 ctx=80000 layer=sliding load=decode 1]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 3.844 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.844 (claimed), rule_risk none
  - why_lost: 4.32 µs against a 0.0102 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (4.3098 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 0.0492 MB apiece; at decode 1 sliding the role moves 4.32 µs, 421.875 times its 0.0102 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 1 sliding slot should fall by about 4.32 µs, and it is false if it only falls by the 0.0102 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.32 us against the supplied achievable floor 0.476 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.476 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.844 (claimed), rule_risk none
  - why_lost: Kernel per shape: d1s 4.32 us vs floor 0.0102 us (ratio 421.875). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 19: SHAPE kernel/glue/- [batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 3.7733 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.7733 (claimed), rule_risk none
  - why_lost: 4.544 µs against a 0.1638 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (4.3802 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 0.7864 MB apiece; at decode 16 sliding the role moves 4.544 µs, 27.7344 times its 0.1638 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 16 sliding slot should fall by about 4.544 µs, and it is false if it only falls by the 0.1638 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.544 us against the supplied achievable floor 0.7707 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.7707 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.7733 (claimed), rule_risk none
  - why_lost: Kernel per shape: d16s 4.544 us vs floor 0.1638 us (ratio 27.7344). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 20: SHAPE kernel/glue/- [batch=32 ctx=80000 layer=full load=decode 32 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 3.7371 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.7371 (claimed), rule_risk none
  - why_lost: 4.608 µs against a 0.2185 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (4.3895 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 1.0486 MB apiece; at decode 32 full the role moves 4.608 µs, 21.0938 times its 0.2185 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 32 full slot should fall by about 4.608 µs, and it is false if it only falls by the 0.2185 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.608 us against the supplied achievable floor 0.8709 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.8709 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.7371 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 4.608 us vs floor 0.2185 us (ratio 21.0938). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 21: SHAPE kernel/glue/- [batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 3.5973 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.5973 (claimed), rule_risk none
  - why_lost: 4.368 µs against a 0.1638 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (4.2042 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 0.7864 MB apiece; at decode 16 sliding the role moves 4.368 µs, 26.6602 times its 0.1638 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 16 sliding slot should fall by about 4.368 µs, and it is false if it only falls by the 0.1638 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.368 us against the supplied achievable floor 0.7707 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.7707 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.5973 (claimed), rule_risk none
  - why_lost: Kernel per shape: d16s 4.368 us vs floor 0.1638 us (ratio 26.6602). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 22: GROUP kernel/router/- [(all shapes)]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_bytes, deepseek=fuse_fewer_launches, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The floor gap may contain routing arithmetic, weight-stream inefficiency, and small-kernel overhead; no causal arm separates them.
  - mechanism: The separate router GEMM reads router weights and computes scores; the floor assumes the permitted BF16 hi/lo representation with FP32 accumulation.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 4.7213 us summed across the represented shapes. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 4.7213 (claimed), rule_risk none
  - why_lost: 2.3366 µs over a 2.7514 µs floor on a shape where the GEMM is one tile wide: the kernel pays a full launch, prologue and epilogue for 8.3886 MB, and the ncu samples show a third in 'other' code rather than in MMA.
  - mechanism: the router GEMM (8.3886 MB of weights, one skinny tile) runs 5.088 µs at decode 32 full against a 2.7514 µs achievable floor; ncu books 27.147% barrier_wait, 23.546% MMA and 36.565% unattributed.
  - falsifier: kernel-removed arm: compute the router in the pooler epilogue and drop the launch; if launch and tail are the cost the decode 32 full slot should fall by about 2.3366 µs, and it is false if the pooler grows by the same 2.3366 µs.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 5.136 us against the supplied achievable floor 2.7514 us. Hypothesis: small output-grid utilization and hi/lo operand staging/reduction impose fixed overhead beyond router bytes; no causal arm isolates it.
  - mechanism: A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Use a kernel-removed causal arm with the exact router math and logits produced in a fused pooler launch, plus a bytes-only control of the separate router. If separate-node overhead causes the gap, the separate interval 5.136 us should collapse toward the transport floor 2.7514 us without an equal pooler/selection increase. Require a lower complete replay time.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us 4.7213 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 5.088 us vs floor 1.7476 us (ratio 2.9114); d32s 5.136 us vs floor 1.7476 us (ratio 2.9388). Hypothesis: a tiny GEMM that cannot fill the GPU; its time is launch plus latency, not bytes.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes.
  - falsifier: kernel-removed arm (router folded into the pooler as at the other shapes): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 23: GROUP kernel/qkv/- [(all shapes)]

why_kind differs (kimi=at_floor, deepseek=untested_hypothesis, codex=at_floor, kernellab=at_floor); needed differs (kimi=needed, deepseek=cuttable, codex=needed, kernellab=needed); cut_kind differs (kimi=none, deepseek=tile_occupancy, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: At the group median, this row is at the frozen achievable floor; above-floor member shapes remain separate evidence and are not declared optimal.
  - mechanism: The QKV projection streams packed weights, dequantizes, and performs GEMM/epilogue work; tile scheduling and memory latency can leave time above the compulsory byte floor.
  - falsifier: (none)
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `tile_occupancy`, confidence `medium`, est_us 4.1539 (claimed), rule_risk none
  - why_lost: no stamps arm exists for this candidate, but the shape of the row is the skinny GEMM again: at decode 32 sliding it is 1.8428 µs over its 9.6462 µs stream floor while decode 16 down to decode 1 sit between 1.0417 and 1.0052 of their own floors, so the excess is prologue, epilogue and tail rather than the weight stream.
  - mechanism: the fused QKV GEMM streams 37.7487 MB of weights at decode 32 sliding; 11.489 µs against a 7.8643 µs nominal and 9.6462 µs achievable floor, with ncu 22.365% dequant / 21.429% barrier_wait / 8.197% MMA.
  - falsifier: stamps arm on the qkv kernel at decode 32 sliding with the work phase bracketed: if the excess is prologue and tail the work phase should stamp under 9.6462 µs and the gap should sit in the entry/exit brackets; if work stamps at 11.489 µs the GEMM itself is off its stream floor.
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor. This GROUP judgment uses the table median; deviating members remain visible in the per-shape numeric rows and are not declared individually optimal.
  - mechanism: Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32f 11.232 us vs floor 7.8643 us (ratio 1.4282); d32s 11.489 us vs floor 7.8643 us (ratio 1.4609); d16s 10.048 us vs floor 7.8643 us (ratio 1.2777); v1s 9.92 us vs floor 7.8643 us (ratio 1.2614); d1s 9.696 us vs floor 7.8643 us (ratio 1.2329). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth.
  - falsifier: (none)

### row 24: GROUP kernel/unpooler/- [(all shapes)]

why_kind differs (kimi=at_floor, deepseek=untested_hypothesis, codex=untested_hypothesis, kernellab=at_floor); needed differs (kimi=needed, deepseek=cuttable, codex=needed, kernellab=needed); cut_kind differs (kimi=none, deepseek=fuse_fewer_launches, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: At the group median, this row is at the frozen achievable floor; above-floor member shapes remain separate evidence and are not declared optimal.
  - mechanism: The unpooler reads the routed expert outputs and writes the combined activation stream; payload streaming, layout, and launch/dependency overhead share the measured time.
  - falsifier: (none)
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 1.7613 (claimed), rule_risk none
  - why_lost: 3.856 µs at verify 1 sliding against a 2.7514 µs floor (1.1046 µs over): at the one-request shapes the GEMM reads 8.3886 MB for a single-row output, so the per-CTA prologue and epilogue are a larger share than at decode 32; the excess is the fixed part, not the stream.
  - mechanism: the unpooler GEMM streams 8.3886 MB of weights at verify 1 sliding; 3.856 µs against a 1.7476 µs nominal and 2.7514 µs achievable floor.
  - falsifier: kernel-removed arm: fold the unpooler into the _boundary2 repack that follows it; if the fixed cost is in the launch and epilogue the verify 1 sliding slot should fall by about 1.1046 µs, and it is false if the fused kernel grows by the same 1.1046 µs.
- **codex**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The supplied achievable comparison cannot be interpreted as a uniform projection-role verdict. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Add causal stamps carrying matrix-dimension/call-site tags without changing dispatch. If the identity diagnosis holds, the raw node currently labeled unpooler, whose rule-A interval is 14.16 us, will be identified as the source pooler. A tag confirming the current label rejects this diagnosis; do not infer a speedup from relabeling.
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32f 14.08 us vs floor 13.981 us (ratio 1.0071); d32s 14.16 us vs floor 13.981 us (ratio 1.0128); d16s 13.264 us vs floor 13.981 us (ratio 0.9487); v1s 3.856 us vs floor 1.7476 us (ratio 2.2064); d1s 3.408 us vs floor 1.7476 us (ratio 1.9501). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes.
  - falsifier: (none)

### row 25: SHAPE kernel/unpooler/- [batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_bytes, deepseek=fuse_fewer_launches, codex=overlap_hide, kernellab=overlap_hide); confidence low: kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The deviation may come from layout, excess activation traffic, or exposed launch/dependency work rather than compulsory payload bytes.
  - mechanism: The unpooler reads the routed expert outputs and writes the combined activation stream; payload streaming, layout, and launch/dependency overhead share the measured time.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 1.1046 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 1.1046 (claimed), rule_risk none
  - why_lost: 3.856 µs at verify 1 sliding against a 2.7514 µs floor (1.1046 µs over): at the one-request shapes the GEMM reads 8.3886 MB for a single-row output, so the per-CTA prologue and epilogue are a larger share than at decode 32; the excess is the fixed part, not the stream.
  - mechanism: the unpooler GEMM streams 8.3886 MB of weights at verify 1 sliding; 3.856 µs against a 1.7476 µs nominal and 2.7514 µs achievable floor.
  - falsifier: kernel-removed arm: fold the unpooler into the _boundary2 repack that follows it; if the fixed cost is in the launch and epilogue the verify 1 sliding slot should fall by about 1.1046 µs, and it is false if the fused kernel grows by the same 1.1046 µs.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 3.856 us against the supplied achievable floor 2.7514 us. Hypothesis: sliced small-token launches expose startup/consumer wait or short-stream scheduling rather than the same limit as larger projections; no causal removal distinguishes them.
  - mechanism: The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Use a dependency-satisfied bytes-only causal arm and stamps immediately around the predecessor wait. If startup/short-stream scheduling is causal, the small projection should move toward 2.7514 us; unchanged time near 3.856 us rejects that explanation. Require a lower whole replay rather than moving delay into the preceding expert node.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `low`, est_us 1.1046 (claimed), rule_risk none
  - why_lost: Kernel per shape: v1s 3.856 us vs floor 1.7476 us (ratio 2.2064). Hypothesis: the gap is prologue / PDL wait / epilogue latency on a small skinny GEMM rather than weight streaming.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes.
  - falsifier: bytes-only arm of the kernel: if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 26: SHAPE kernel/unpooler/- [batch=1 ctx=80000 layer=sliding load=decode 1]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=fuse_fewer_launches, codex=overlap_hide, kernellab=overlap_hide); confidence low: kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The deviation may come from layout, excess activation traffic, or exposed launch/dependency work rather than compulsory payload bytes.
  - mechanism: The unpooler reads the routed expert outputs and writes the combined activation stream; payload streaming, layout, and launch/dependency overhead share the measured time.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 0.6566 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 0.6566 (claimed), rule_risk none
  - why_lost: 3.408 µs at decode 1 sliding against a 2.7514 µs floor (0.6566 µs over): at the one-request shapes the GEMM reads 8.3886 MB for a single-row output, so the per-CTA prologue and epilogue are a larger share than at decode 32; the excess is the fixed part, not the stream.
  - mechanism: the unpooler GEMM streams 8.3886 MB of weights at decode 1 sliding; 3.408 µs against a 1.7476 µs nominal and 2.7514 µs achievable floor.
  - falsifier: kernel-removed arm: fold the unpooler into the _boundary2 repack that follows it; if the fixed cost is in the launch and epilogue the decode 1 sliding slot should fall by about 0.6566 µs, and it is false if the fused kernel grows by the same 0.6566 µs.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 3.408 us against the supplied achievable floor 2.7514 us. Hypothesis: sliced small-token launches expose startup/consumer wait or short-stream scheduling rather than the same limit as larger projections; no causal removal distinguishes them.
  - mechanism: The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Use a dependency-satisfied bytes-only causal arm and stamps immediately around the predecessor wait. If startup/short-stream scheduling is causal, the small projection should move toward 2.7514 us; unchanged time near 3.408 us rejects that explanation. Require a lower whole replay rather than moving delay into the preceding expert node.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d1s 3.408 us vs floor 1.7476 us (ratio 1.9501). Hypothesis: the gap is prologue / PDL wait / epilogue latency on a small skinny GEMM rather than weight streaming.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes.
  - falsifier: bytes-only arm of the kernel: if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 27: SHAPE kernel/unpooler/- [batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic]

why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The unpooler reads the routed expert outputs and writes the combined activation stream; payload streaming, layout, and launch/dependency overhead share the measured time.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 14.16 µs at decode 32 sliding sits on the measured stream arm, 16.2683 µs for the 67.1089 MB this kernel must read (achievable ratio 0.8704), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 67.1089 MB at decode 32 sliding and is measured at 14.16 µs against a 13.981 µs nominal and 16.2683 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The supplied achievable comparison cannot be interpreted as a uniform projection-role verdict. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Add causal stamps carrying matrix-dimension/call-site tags without changing dispatch. If the identity diagnosis holds, the raw node currently labeled unpooler, whose rule-A interval is 14.16 us, will be identified as the source pooler. A tag confirming the current label rejects this diagnosis; do not infer a speedup from relabeling.
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32s 14.16 us vs floor 13.981 us (ratio 1.0128). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes.
  - falsifier: (none)

### row 28: SHAPE kernel/unpooler/- [batch=32 ctx=80000 layer=full load=decode 32 spread=agentic]

why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The unpooler reads the routed expert outputs and writes the combined activation stream; payload streaming, layout, and launch/dependency overhead share the measured time.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 14.08 µs at decode 32 full sits on the measured stream arm, 16.2683 µs for the 67.1089 MB this kernel must read (achievable ratio 0.8655), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 67.1089 MB at decode 32 full and is measured at 14.08 µs against a 13.981 µs nominal and 16.2683 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The supplied achievable comparison cannot be interpreted as a uniform projection-role verdict. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Add causal stamps carrying matrix-dimension/call-site tags without changing dispatch. If the identity diagnosis holds, the raw node currently labeled unpooler, whose rule-A interval is 14.08 us, will be identified as the source pooler. A tag confirming the current label rejects this diagnosis; do not infer a speedup from relabeling.
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32f 14.08 us vs floor 13.981 us (ratio 1.0071). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes.
  - falsifier: (none)

### row 29: GROUP kernel/pooler/- [(all shapes)]

why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: At the group median, this row is at the frozen achievable floor; above-floor member shapes remain separate evidence and are not declared optimal.
  - mechanism: The pooler reads its packed weights and activation stream and performs the projection/epilogue; the floor includes the router-folded assumption where applicable.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 13.456 µs at decode 32 full sits on the measured stream arm, 16.2683 µs for the 67.1089 MB this kernel must read (achievable ratio 0.8271), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 67.1089 MB at decode 32 full and is measured at 13.456 µs against a 13.981 µs nominal and 16.2683 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The supplied achievable comparison cannot be interpreted as a uniform projection-role verdict. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Add causal stamps carrying matrix-dimension/call-site tags without changing dispatch. If the identity diagnosis holds, the raw node currently labeled pooler, whose rule-A interval is 13.488 us, will be identified as the source unpooler. A tag confirming the current label rejects this diagnosis; do not infer a speedup from relabeling.
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32f 13.456 us vs floor 13.981 us (ratio 0.9624); d32s 13.488 us vs floor 13.981 us (ratio 0.9647); d16s 18.689 us vs floor 15.7286 us (ratio 1.1882); v1s 17.696 us vs floor 15.7286 us (ratio 1.1251); d1s 18.848 us vs floor 15.7286 us (ratio 1.1983). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes.
  - falsifier: (none)

### row 30: SHAPE kernel/pooler/- [batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic]

cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The pooler reads its packed weights and activation stream and performs the projection/epilogue; the floor includes the router-folded assumption where applicable.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 18.689 µs at decode 16 sliding sits on the measured stream arm, 18.193 µs for the 75.4975 MB this kernel must read (achievable ratio 1.0273), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 75.4975 MB at decode 16 sliding and is measured at 18.689 µs against a 15.7286 µs nominal and 18.193 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor.
  - mechanism: The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d16s 18.689 us vs floor 15.7286 us (ratio 1.1882). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes.
  - falsifier: (none)

### row 31: SHAPE kernel/pooler/- [batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic]

why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The pooler reads its packed weights and activation stream and performs the projection/epilogue; the floor includes the router-folded assumption where applicable.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 13.488 µs at decode 32 sliding sits on the measured stream arm, 16.2683 µs for the 67.1089 MB this kernel must read (achievable ratio 0.8291), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 67.1089 MB at decode 32 sliding and is measured at 13.488 µs against a 13.981 µs nominal and 16.2683 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The supplied achievable comparison cannot be interpreted as a uniform projection-role verdict. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Add causal stamps carrying matrix-dimension/call-site tags without changing dispatch. If the identity diagnosis holds, the raw node currently labeled pooler, whose rule-A interval is 13.488 us, will be identified as the source unpooler. A tag confirming the current label rejects this diagnosis; do not infer a speedup from relabeling.
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32s 13.488 us vs floor 13.981 us (ratio 0.9647). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes.
  - falsifier: (none)

### row 32: SHAPE kernel/pooler/- [batch=32 ctx=80000 layer=full load=decode 32 spread=agentic]

why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The pooler reads its packed weights and activation stream and performs the projection/epilogue; the floor includes the router-folded assumption where applicable.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 13.456 µs at decode 32 full sits on the measured stream arm, 16.2683 µs for the 67.1089 MB this kernel must read (achievable ratio 0.8271), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 67.1089 MB at decode 32 full and is measured at 13.456 µs against a 13.981 µs nominal and 16.2683 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The supplied achievable comparison cannot be interpreted as a uniform projection-role verdict. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Add causal stamps carrying matrix-dimension/call-site tags without changing dispatch. If the identity diagnosis holds, the raw node currently labeled pooler, whose rule-A interval is 13.456 us, will be identified as the source unpooler. A tag confirming the current label rejects this diagnosis; do not infer a speedup from relabeling.
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32f 13.456 us vs floor 13.981 us (ratio 0.9624). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes.
  - falsifier: (none)

### row 33: GROUP kernel/o/- [(all shapes)]

cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: At the group median, this row is at the frozen achievable floor; above-floor member shapes remain separate evidence and are not declared optimal.
  - mechanism: The output projection reads packed weights and attention output, then performs dequantization, GEMM, and epilogue traffic; short shapes can be dominated by latency rather than peak bandwidth.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 4.032 µs at decode 32 full sits on the measured stream arm, 4.7654 µs for the 16.7772 MB this kernel must read (achievable ratio 0.8461), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 16.7772 MB at decode 32 full and is measured at 4.032 µs against a 3.4953 µs nominal and 4.7654 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor. This GROUP judgment uses the table median; deviating members remain visible in the per-shape numeric rows and are not declared individually optimal.
  - mechanism: The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32f 4.032 us vs floor 3.4953 us (ratio 1.1536); d32s 4.544 us vs floor 3.4953 us (ratio 1.3); d16s 3.936 us vs floor 3.4953 us (ratio 1.1261); v1s 3.872 us vs floor 3.4953 us (ratio 1.1078); d1s 3.92 us vs floor 3.4953 us (ratio 1.1215). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes.
  - falsifier: (none)

### row 34: SHAPE kernel/o/- [batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic]

cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The output projection reads packed weights and attention output, then performs dequantization, GEMM, and epilogue traffic; short shapes can be dominated by latency rather than peak bandwidth.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 4.544 µs at decode 32 sliding sits on the measured stream arm, 4.7654 µs for the 16.7772 MB this kernel must read (achievable ratio 0.9535), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 16.7772 MB at decode 32 sliding and is measured at 4.544 µs against a 3.4953 µs nominal and 4.7654 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor.
  - mechanism: The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32s 4.544 us vs floor 3.4953 us (ratio 1.3). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes.
  - falsifier: (none)

### row 35: SHAPE kernel/o/- [batch=32 ctx=80000 layer=full load=decode 32 spread=agentic]

cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The output projection reads packed weights and attention output, then performs dequantization, GEMM, and epilogue traffic; short shapes can be dominated by latency rather than peak bandwidth.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 4.032 µs at decode 32 full sits on the measured stream arm, 4.7654 µs for the 16.7772 MB this kernel must read (achievable ratio 0.8461), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 16.7772 MB at decode 32 full and is measured at 4.032 µs against a 3.4953 µs nominal and 4.7654 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor.
  - mechanism: The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32f 4.032 us vs floor 3.4953 us (ratio 1.1536). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes.
  - falsifier: (none)

### row 36: SHAPE kernel/o/- [batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic]

cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The output projection reads packed weights and attention output, then performs dequantization, GEMM, and epilogue traffic; short shapes can be dominated by latency rather than peak bandwidth.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 3.936 µs at decode 16 sliding sits on the measured stream arm, 4.7654 µs for the 16.7772 MB this kernel must read (achievable ratio 0.8259), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 16.7772 MB at decode 16 sliding and is measured at 3.936 µs against a 3.4953 µs nominal and 4.7654 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor.
  - mechanism: The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d16s 3.936 us vs floor 3.4953 us (ratio 1.1261). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes.
  - falsifier: (none)

### row 37: SHAPE kernel/o/- [batch=1 ctx=80000 layer=sliding load=decode 1]

cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The output projection reads packed weights and attention output, then performs dequantization, GEMM, and epilogue traffic; short shapes can be dominated by latency rather than peak bandwidth.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 3.92 µs at decode 1 sliding sits on the measured stream arm, 4.7654 µs for the 16.7772 MB this kernel must read (achievable ratio 0.8226), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 16.7772 MB at decode 1 sliding and is measured at 3.92 µs against a 3.4953 µs nominal and 4.7654 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor.
  - mechanism: The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d1s 3.92 us vs floor 3.4953 us (ratio 1.1215). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes.
  - falsifier: (none)

### row 38: SHAPE kernel/o/- [batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8]

cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The output projection reads packed weights and attention output, then performs dequantization, GEMM, and epilogue traffic; short shapes can be dominated by latency rather than peak bandwidth.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 3.872 µs at verify 1 sliding sits on the measured stream arm, 4.7654 µs for the 16.7772 MB this kernel must read (achievable ratio 0.8125), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 16.7772 MB at verify 1 sliding and is measured at 3.872 µs against a 3.4953 µs nominal and 4.7654 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor.
  - mechanism: The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: v1s 3.872 us vs floor 3.4953 us (ratio 1.1078). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes.
  - falsifier: (none)

### row 39: GROUP phase/qkv/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 4.8067 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 4.8067 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 49.574% of the samples at decode 1 sliding: an unattributed bucket cannot be a cause, and read as time it would be 4.8067 µs of unknown work. It is larger than the kernel's whole achievable gap (0.0498 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at decode 1 sliding: if the bucket hides real work a bracket should measure about 4.8067 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 49.574%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 9.696 us; a repeatable reduction below that same 9.696 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 40: GROUP phase/attn/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 39.3748 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 39.3748 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 81.25% of the samples at verify 1 sliding: an unattributed bucket cannot be a cause, and read as time it would be 6.669 µs of unknown work. The kernel's whole achievable gap at that shape is 7.5437 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at verify 1 sliding: if the bucket hides real work a bracket should measure about 6.669 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 81.25%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 8.208 us; a repeatable reduction below that same 8.208 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 41: GROUP phase/o/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 1.9916 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.9916 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 50.805% of the samples at decode 1 sliding: an unattributed bucket cannot be a cause, and read as time it would be 1.9916 µs of unknown work. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at decode 1 sliding: if the bucket hides real work a bracket should measure about 1.9916 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 50.805%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 3.92 us; a repeatable reduction below that same 3.92 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 42: GROUP phase/glue/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 2.168 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 2.168 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 50% of the samples at decode 1 sliding; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at decode 1 sliding: if staging is the limiter the slot should stay near 2.168 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 50%; it is not an exclusive time. Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.336 us; a repeatable reduction below that same 4.336 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the glue kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 43: GROUP phase/pooler/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 6.7487 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 6.7487 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 35.967% of the samples at verify 1 sliding: an unattributed bucket cannot be a cause, and read as time it would be 6.3647 µs of unknown work. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at verify 1 sliding: if the bucket hides real work a bracket should measure about 6.3647 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 35.967%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 17.696 us; a repeatable reduction below that same 17.696 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 44: GROUP phase/moe/dequant [(all shapes)]

cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that dequant work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places recurrent stalls in dequantization instructions; their share-derived time can overlap loads, matrix math, and other work. The largest descriptive phase equivalent is 43.6674 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and preserving-output dequantization ablation on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 43.6674 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the dequant bucket is 55.938% of the samples at decode 16 sliding; read as time that share x clean is 43.6674 µs, the wrong size for a section that overlaps the weight fetch, and the table gives the bucket no floor, so it sizes no cut. It is larger than the kernel's whole achievable gap (12.9194 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the code that expands the stored low-precision weights/activations to BF16 before the MMA; this is conversion ALU and issue, not DRAM traffic.
  - falsifier: stamps brackets around the dequant loop at decode 16 sliding: if the bucket is real serialized work the bracket should measure about 43.6674 µs; if it measures a small fraction of that the samples are waiting inside the loop, not converting.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Bit extraction, permutation and conversion reconstruct operands. In the experts this includes NVFP4 decode; in compressed BF16 projections it includes exact reconstruction and escapes; router conversions are not evidence of lossy weights. Maximum sampled share among the row's members is 55.938%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a diagnostic compute-only/decode-ablation arm retaining the same byte traffic and staging but substituting ready operand fragments on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 78.064 us; a repeatable reduction below that same 78.064 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'dequant': unpacking int4/FP8 to BF16 before the MMA.
  - falsifier: compute-only arm (dequant + MMA on resident data) of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 45: GROUP phase/unpooler/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 6.1188 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 6.1188 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 52.074% of the samples at decode 1 sliding: an unattributed bucket cannot be a cause, and read as time it would be 1.7747 µs of unknown work. It is larger than the kernel's whole achievable gap (0.6566 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at decode 1 sliding: if the bucket hides real work a bracket should measure about 1.7747 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 52.074%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 3.408 us; a repeatable reduction below that same 3.408 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 46: GROUP phase/qkv/dequant [(all shapes)]

cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that dequant work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places recurrent stalls in dequantization instructions; their share-derived time can overlap loads, matrix math, and other work. The largest descriptive phase equivalent is 2.9469 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and preserving-output dequantization ablation on batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 2.9469 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the dequant bucket is 29.707% of the samples at verify 1 sliding; read as time that share x clean is 2.9469 µs, the wrong size for a section that overlaps the weight fetch, and the table gives the bucket no floor, so it sizes no cut. It is larger than the kernel's whole achievable gap (0.2738 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the code that expands the stored low-precision weights/activations to BF16 before the MMA; this is conversion ALU and issue, not DRAM traffic.
  - falsifier: stamps brackets around the dequant loop at verify 1 sliding: if the bucket is real serialized work the bracket should measure about 2.9469 µs; if it measures a small fraction of that the samples are waiting inside the loop, not converting.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Bit extraction, permutation and conversion reconstruct operands. In the experts this includes NVFP4 decode; in compressed BF16 projections it includes exact reconstruction and escapes; router conversions are not evidence of lossy weights. Maximum sampled share among the row's members is 29.707%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a diagnostic compute-only/decode-ablation arm retaining the same byte traffic and staging but substituting ready operand fragments on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 9.92 us; a repeatable reduction below that same 9.92 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'dequant': unpacking int4/FP8 to BF16 before the MMA.
  - falsifier: compute-only arm (dequant + MMA on resident data) of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 47: GROUP phase/attn/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 87.5125 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a barrier-removed causal arm on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 87.5125 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 51.352% of the samples at decode 32 full: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor. It is larger than the kernel's whole achievable gap (33.2112 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at decode 32 full: if the stall is real the barrier bracket should measure about 87.5125 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 51.352%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 170.417 us; a repeatable reduction below that same 170.417 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 48: GROUP phase/o/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 1.2983 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a barrier-removed causal arm on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.2983 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 32.616% of the samples at verify 1 sliding: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at verify 1 sliding: if the stall is real the barrier bracket should measure about 1.2629 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 32.616%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 3.872 us; a repeatable reduction below that same 3.872 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 49: GROUP phase/glue/compute_alu [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_flops, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that compute_alu work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at integer/ALU work, suggesting index or routing arithmetic without establishing a compute-throughput bound. The largest descriptive phase equivalent is 3.884 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence.
  - falsifier: Run a compute-only causal arm and arithmetic ablation on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 3.884 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: compute_alu is 75.758% of the samples at decode 32 sliding: the arithmetic is required work but the kernel's cost is the launch around it, so the share does not locate the excess.
  - mechanism: PC samples in the elementwise activation arithmetic of the boundary kernels.
  - falsifier: compute-only arm with the elementwise math removed at decode 32 sliding: if the ALU is the floor the slot should fall by about 3.6485 µs; a much smaller drop means the launch, not the math, is the cost.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Scalar/vector instructions implement gates, normalization, reductions and selection rather than the large tensor products. Maximum sampled share among the row's members is 83.594%; it is not an exclusive time. Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Run a diagnostic compute-only ALU-ablation arm retaining the same launch and memory traffic, followed by a correct fused implementation on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.592 us; a repeatable reduction below that same 4.592 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny. This row is the ncu PC-sampling phase 'compute_alu': scalar ALU work (index math, norm/elementwise math).
  - falsifier: compute-only arm of the glue kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 50: GROUP phase/pooler/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 7.5464 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 7.5464 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 41.18% of the samples at decode 32 sliding: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at decode 32 sliding: if the stall is real the barrier bracket should measure about 5.5544 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 41.18%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 13.488 us; a repeatable reduction below that same 13.488 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 51: GROUP phase/moe/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 24.2045 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 24.2045 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 36.054% of the samples at decode 1 sliding: an unattributed bucket cannot be a cause, and read as time it would be 8.1338 µs of unknown work. The kernel's whole achievable gap at that shape is 8.6316 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at decode 1 sliding: if the bucket hides real work a bracket should measure about 8.1338 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 36.054%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 22.56 us; a repeatable reduction below that same 22.56 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 52: GROUP phase/unpooler/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 6.1528 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a barrier-removed causal arm on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 6.1528 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 46.387% of the samples at decode 16 sliding: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at decode 16 sliding: if the stall is real the barrier bracket should measure about 6.1528 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 46.387%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 13.264 us; a repeatable reduction below that same 13.264 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 53: GROUP phase/qkv/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 2.683 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 2.683 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 26.337% of the samples at decode 16 sliding: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor. It is larger than the kernel's whole achievable gap (0.4018 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at decode 16 sliding: if the stall is real the barrier bracket should measure about 2.6463 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 26.337%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 10.048 us; a repeatable reduction below that same 10.048 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 54: GROUP phase/attn/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 3.209 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 3.209 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 21% of the samples at decode 1 sliding; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost. The kernel's whole achievable gap at that shape is 4.4237 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at decode 1 sliding: if staging is the limiter the slot should stay near 1.0685 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 21%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 5.088 us; a repeatable reduction below that same 5.088 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 55: GROUP phase/o/dequant [(all shapes)]

cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that dequant work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places recurrent stalls in dequantization instructions; their share-derived time can overlap loads, matrix math, and other work. The largest descriptive phase equivalent is 0.7021 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a compute-only causal arm and preserving-output dequantization ablation on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.7021 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the dequant bucket is 16.998% of the samples at decode 32 full; read as time that share x clean is 0.6854 µs, the wrong size for a section that overlaps the weight fetch, and the table gives the bucket no floor, so it sizes no cut. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the code that expands the stored low-precision weights/activations to BF16 before the MMA; this is conversion ALU and issue, not DRAM traffic.
  - falsifier: stamps brackets around the dequant loop at decode 32 full: if the bucket is real serialized work the bracket should measure about 0.6854 µs; if it measures a small fraction of that the samples are waiting inside the loop, not converting.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Bit extraction, permutation and conversion reconstruct operands. In the experts this includes NVFP4 decode; in compressed BF16 projections it includes exact reconstruction and escapes; router conversions are not evidence of lossy weights. Maximum sampled share among the row's members is 16.998%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a diagnostic compute-only/decode-ablation arm retaining the same byte traffic and staging but substituting ready operand fragments on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.032 us; a repeatable reduction below that same 4.032 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'dequant': unpacking int4/FP8 to BF16 before the MMA.
  - falsifier: compute-only arm (dequant + MMA on resident data) of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 56: GROUP phase/pooler/dequant [(all shapes)]

cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that dequant work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places recurrent stalls in dequantization instructions; their share-derived time can overlap loads, matrix math, and other work. The largest descriptive phase equivalent is 4.3793 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and preserving-output dequantization ablation on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 4.3793 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the dequant bucket is 23.235% of the samples at decode 1 sliding; read as time that share x clean is 4.3793 µs, the wrong size for a section that overlaps the weight fetch, and the table gives the bucket no floor, so it sizes no cut. It is larger than the kernel's whole achievable gap (0.655 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the code that expands the stored low-precision weights/activations to BF16 before the MMA; this is conversion ALU and issue, not DRAM traffic.
  - falsifier: stamps brackets around the dequant loop at decode 1 sliding: if the bucket is real serialized work the bracket should measure about 4.3793 µs; if it measures a small fraction of that the samples are waiting inside the loop, not converting.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Bit extraction, permutation and conversion reconstruct operands. In the experts this includes NVFP4 decode; in compressed BF16 projections it includes exact reconstruction and escapes; router conversions are not evidence of lossy weights. Maximum sampled share among the row's members is 23.235%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a diagnostic compute-only/decode-ablation arm retaining the same byte traffic and staging but substituting ready operand fragments on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 18.848 us; a repeatable reduction below that same 18.848 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'dequant': unpacking int4/FP8 to BF16 before the MMA.
  - falsifier: compute-only arm (dequant + MMA on resident data) of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 57: GROUP phase/moe/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 18.022 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 18.022 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 20.314% of the samples at decode 32 full: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor. The kernel's whole achievable gap at that shape is 23.0644 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at decode 32 full: if the stall is real the barrier bracket should measure about 17.9188 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 20.314%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 88.209 us; a repeatable reduction below that same 88.209 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 58: GROUP phase/unpooler/dequant [(all shapes)]

cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that dequant work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places recurrent stalls in dequantization instructions; their share-derived time can overlap loads, matrix math, and other work. The largest descriptive phase equivalent is 3.441 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a compute-only causal arm and preserving-output dequantization ablation on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 3.441 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the dequant bucket is 24.439% of the samples at decode 32 full; read as time that share x clean is 3.441 µs, the wrong size for a section that overlaps the weight fetch, and the table gives the bucket no floor, so it sizes no cut. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the code that expands the stored low-precision weights/activations to BF16 before the MMA; this is conversion ALU and issue, not DRAM traffic.
  - falsifier: stamps brackets around the dequant loop at decode 32 full: if the bucket is real serialized work the bracket should measure about 3.441 µs; if it measures a small fraction of that the samples are waiting inside the loop, not converting.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Bit extraction, permutation and conversion reconstruct operands. In the experts this includes NVFP4 decode; in compressed BF16 projections it includes exact reconstruction and escapes; router conversions are not evidence of lossy weights. Maximum sampled share among the row's members is 24.439%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a diagnostic compute-only/decode-ablation arm retaining the same byte traffic and staging but substituting ready operand fragments on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 14.08 us; a repeatable reduction below that same 14.08 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'dequant': unpacking int4/FP8 to BF16 before the MMA.
  - falsifier: compute-only arm (dequant + MMA on resident data) of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 59: GROUP phase/qkv/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 0.5313 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.5313 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 4.624% of the samples at decode 32 sliding; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost. The kernel's whole achievable gap at that shape is 1.8428 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at decode 32 sliding: if staging is the limiter the slot should stay near 0.5313 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 4.624%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 11.489 us; a repeatable reduction below that same 11.489 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 60: GROUP phase/attn/load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at global loads, consistent with memory-latency exposure but insufficient to establish a bandwidth bound. The largest descriptive phase equivalent is 1.7093 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a bytes-only causal arm for global traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.7093 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: load is 2% of the samples at decode 1 sliding: issuing loads is the stream the floor is built from, so this bucket is the work, not an excess. The kernel's whole achievable gap at that shape is 4.4237 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the global loads of the kernel's weight/activation stream.
  - falsifier: bytes-only arm (the same loads with the MMA and the epilogue removed) at decode 1 sliding: the slot should fall to about 0.1018 µs if the loads are the floor; if it falls further the bytes were not the limit.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Global load instructions fetch weights, metadata or activations; asynchronous transport and its waits may be sampled elsewhere. Maximum sampled share among the row's members is 2%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a bytes-only arm preserving addresses, transaction widths and stage dependencies, paired with a compute-only arm on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 5.088 us; a repeatable reduction below that same 5.088 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'load': warps waiting on global/TMA loads.
  - falsifier: bytes-only arm (same loads, no math) of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 61: GROUP phase/o/mma [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that mma work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at matrix-math instructions, which can reflect math-pipeline pressure or dependencies rather than throughput alone. The largest descriptive phase equivalent is 0.5962 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a compute-only causal arm and tile ablation on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.5962 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: mma is 13.12% of the samples at decode 32 sliding; the time in MMA is the floor's own work, so a share here says the kernel is doing its math, not where an excess is. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples issuing the tensor-core (wgmma) instructions; this is the useful math of the kernel.
  - falsifier: compute-only arm (loads kept, MMA issue removed) at decode 32 sliding: if MMA is the limiter the slot should fall by about 0.5962 µs; if it barely moves the kernel is bound by the loads or the barriers instead.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Tensor-core instructions perform the required dot products; sampled issue or scoreboard waits do not measure exclusive arithmetic latency. Maximum sampled share among the row's members is 13.12%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a diagnostic MMA-ablation bytes-only arm preserving address streams, operand conversion and barrier traffic on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.544 us; a repeatable reduction below that same 4.544 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'mma': warps issuing or waiting on tensor-core MMA.
  - falsifier: compute-only arm (operands from shared memory/registers, no global loads) of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 62: GROUP phase/pooler/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 1.204 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.204 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 6.388% of the samples at decode 1 sliding; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost. It is larger than the kernel's whole achievable gap (0.655 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at decode 1 sliding: if staging is the limiter the slot should stay near 1.204 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 6.388%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 18.848 us; a repeatable reduction below that same 18.848 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 63: GROUP phase/moe/mma [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that mma work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at matrix-math instructions, which can reflect math-pipeline pressure or dependencies rather than throughput alone. The largest descriptive phase equivalent is 13.6687 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and tile ablation on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 13.6687 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: mma is 15.47% of the samples at decode 32 full; the time in MMA is the floor's own work, so a share here says the kernel is doing its math, not where an excess is. The kernel's whole achievable gap at that shape is 23.0644 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the tensor-core (wgmma) instructions; this is the useful math of the kernel.
  - falsifier: compute-only arm (loads kept, MMA issue removed) at decode 32 full: if MMA is the limiter the slot should fall by about 13.6459 µs; if it barely moves the kernel is bound by the loads or the barriers instead.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Tensor-core instructions perform the required dot products; sampled issue or scoreboard waits do not measure exclusive arithmetic latency. Maximum sampled share among the row's members is 15.47%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a diagnostic MMA-ablation bytes-only arm preserving address streams, operand conversion and barrier traffic on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 88.209 us; a repeatable reduction below that same 88.209 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'mma': warps issuing or waiting on tensor-core MMA.
  - falsifier: compute-only arm (operands from shared memory/registers, no global loads) of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 64: GROUP phase/unpooler/mma [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that mma work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at matrix-math instructions, which can reflect math-pipeline pressure or dependencies rather than throughput alone. The largest descriptive phase equivalent is 1.1527 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a compute-only causal arm and tile ablation on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.1527 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: mma is 9.217% of the samples at decode 1 sliding; the time in MMA is the floor's own work, so a share here says the kernel is doing its math, not where an excess is. The kernel's whole achievable gap at that shape is 0.6566 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the tensor-core (wgmma) instructions; this is the useful math of the kernel.
  - falsifier: compute-only arm (loads kept, MMA issue removed) at decode 1 sliding: if MMA is the limiter the slot should fall by about 0.3141 µs; if it barely moves the kernel is bound by the loads or the barriers instead.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Tensor-core instructions perform the required dot products; sampled issue or scoreboard waits do not measure exclusive arithmetic latency. Maximum sampled share among the row's members is 9.217%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a diagnostic MMA-ablation bytes-only arm preserving address streams, operand conversion and barrier traffic on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 3.408 us; a repeatable reduction below that same 3.408 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'mma': warps issuing or waiting on tensor-core MMA.
  - falsifier: compute-only arm (operands from shared memory/registers, no global loads) of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 65: GROUP phase/qkv/mma [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that mma work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at matrix-math instructions, which can reflect math-pipeline pressure or dependencies rather than throughput alone. The largest descriptive phase equivalent is 0.9207 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and tile ablation on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.9207 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: mma is 8.197% of the samples at decode 32 full; the time in MMA is the floor's own work, so a share here says the kernel is doing its math, not where an excess is. The kernel's whole achievable gap at that shape is 1.5858 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the tensor-core (wgmma) instructions; this is the useful math of the kernel.
  - falsifier: compute-only arm (loads kept, MMA issue removed) at decode 32 full: if MMA is the limiter the slot should fall by about 0.9207 µs; if it barely moves the kernel is bound by the loads or the barriers instead.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Tensor-core instructions perform the required dot products; sampled issue or scoreboard waits do not measure exclusive arithmetic latency. Maximum sampled share among the row's members is 8.197%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a diagnostic MMA-ablation bytes-only arm preserving address streams, operand conversion and barrier traffic on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 11.232 us; a repeatable reduction below that same 11.232 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'mma': warps issuing or waiting on tensor-core MMA.
  - falsifier: compute-only arm (operands from shared memory/registers, no global loads) of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 66: GROUP phase/attn/atomics_merge [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=other, codex=sync_removal, kernellab=other); confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that atomics_merge work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at atomic/merge work, suggesting reduction serialization or contention without measuring a causal saving. The largest descriptive phase equivalent is 0.1018 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a causal ablation of the atomic merge on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.1018 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: atomics_merge is 2% of the samples at decode 1 sliding: the merge is a serialization point whose cost depends on the split count, and a sample share does not give its time. The kernel's whole achievable gap at that shape is 4.4237 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the split-K/stream-K reduction atomics that merge partial tiles.
  - falsifier: stamps brackets around the merge at decode 1 sliding: if the merge is serialized it should measure about 0.1018 µs and drop when the split count is halved; if it stays flat the samples are not merge time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Counters, publication, last-arriver selection and split-result coordination connect independent work items; the instruction label is not the duration of a global phase. Maximum sampled share among the row's members is 2%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a diagnostic coordination-ablation arm with pre-established dependencies and stamps around merge publication, followed by a correct reduced-counter implementation on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 5.088 us; a repeatable reduction below that same 5.088 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'atomics_merge': split partial merge via atomics.
  - falsifier: ablation arm with the merge replaced by a plain store of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 67: GROUP phase/o/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 0.1126 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.1126 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 2.603% of the samples at decode 32 full; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at decode 32 full: if staging is the limiter the slot should stay near 0.105 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 2.603%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.032 us; a repeatable reduction below that same 4.032 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 68: GROUP phase/pooler/mma [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that mma work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at matrix-math instructions, which can reflect math-pipeline pressure or dependencies rather than throughput alone. The largest descriptive phase equivalent is 1.1669 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and tile ablation on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.1669 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: mma is 8.512% of the samples at decode 32 full; the time in MMA is the floor's own work, so a share here says the kernel is doing its math, not where an excess is. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples issuing the tensor-core (wgmma) instructions; this is the useful math of the kernel.
  - falsifier: compute-only arm (loads kept, MMA issue removed) at decode 32 full: if MMA is the limiter the slot should fall by about 1.1454 µs; if it barely moves the kernel is bound by the loads or the barriers instead.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Tensor-core instructions perform the required dot products; sampled issue or scoreboard waits do not measure exclusive arithmetic latency. Maximum sampled share among the row's members is 8.512%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a diagnostic MMA-ablation bytes-only arm preserving address streams, operand conversion and barrier traffic on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 13.456 us; a repeatable reduction below that same 13.456 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'mma': warps issuing or waiting on tensor-core MMA.
  - falsifier: compute-only arm (operands from shared memory/registers, no global loads) of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 69: GROUP phase/moe/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 2.5583 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 2.5583 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 2.832% of the samples at decode 32 sliding; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost. The kernel's whole achievable gap at that shape is 25.1914 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at decode 32 sliding: if staging is the limiter the slot should stay near 2.5583 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 2.832%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 90.336 us; a repeatable reduction below that same 90.336 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 70: GROUP phase/unpooler/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 0.7769 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.7769 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 5.518% of the samples at decode 32 full; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at decode 32 full: if staging is the limiter the slot should stay near 0.7769 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 5.518%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 14.08 us; a repeatable reduction below that same 14.08 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 71: GROUP phase/qkv/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 0.1859 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.1859 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 1.618% of the samples at decode 32 sliding; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs. The kernel's whole achievable gap at that shape is 1.8428 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at decode 32 sliding: if the store is pure floor the slot should fall by about 0.1859 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 1.618%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 11.489 us; a repeatable reduction below that same 11.489 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 72: GROUP phase/o/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 0.0994 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0994 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 2.45% of the samples at decode 32 full; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at decode 32 full: if the store is pure floor the slot should fall by about 0.0988 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 2.45%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.032 us; a repeatable reduction below that same 4.032 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 73: GROUP phase/pooler/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 0.1497 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.1497 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 1.11% of the samples at decode 32 sliding; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at decode 32 sliding: if the store is pure floor the slot should fall by about 0.1497 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 1.11%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 13.488 us; a repeatable reduction below that same 13.488 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 74: GROUP phase/moe/pdl_wait [(all shapes)]

cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that pdl_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at grid-dependency waits, consistent with predecessor latency exposed at kernel entry but not a measurement of removable wait. The largest descriptive phase equivalent is 0.284 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm for the dependency wait on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.284 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: pdl_wait is 1.259% of samples at decode 1 sliding under ncu, which serializes the graph and hides the real wait; the phase is dependency time by definition, and a share cannot size it. The kernel's whole achievable gap at that shape is 8.6316 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples inside griddepcontrol.wait, i.e. resident CTAs waiting for the predecessor's grid to complete.
  - falsifier: stamps arm on the same phase at decode 1 sliding: under a graph replay the wait should measure about 0.284 µs or more; if it stamps near zero the ncu bucket is an artifact of the serialized replay.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: The GDC wait protects reads of prior-node outputs. PC sampling of that instruction is neither a direct wait stopwatch nor an end-to-end saving. Maximum sampled share among the row's members is 1.259%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a causal stamps arm immediately bracketing GDC wait, paired with a dependency-satisfied control retaining the same launch geometry on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 22.56 us; a repeatable reduction below that same 22.56 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'pdl_wait': CTAs sitting in griddepcontrol.wait for the previous kernel.
  - falsifier: kernel-removed arm of the previous kernel plus stamps at griddepcontrol.wait of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 75: GROUP phase/unpooler/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 0.0939 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0939 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 1.129% of the samples at verify 1 sliding; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs. The kernel's whole achievable gap at that shape is 1.1046 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at verify 1 sliding: if the store is pure floor the slot should fall by about 0.0435 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 1.129%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 3.856 us; a repeatable reduction below that same 3.856 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 76: GROUP phase/o/pdl_wait [(all shapes)]

cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that pdl_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at grid-dependency waits, consistent with predecessor latency exposed at kernel entry but not a measurement of removable wait. The largest descriptive phase equivalent is 0.014 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a barrier-removed causal arm for the dependency wait on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.014 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: pdl_wait is 0.358% of samples at decode 1 sliding under ncu, which serializes the graph and hides the real wait; the phase is dependency time by definition, and a share cannot size it. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples inside griddepcontrol.wait, i.e. resident CTAs waiting for the predecessor's grid to complete.
  - falsifier: stamps arm on the same phase at decode 1 sliding: under a graph replay the wait should measure about 0.014 µs or more; if it stamps near zero the ncu bucket is an artifact of the serialized replay.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: The GDC wait protects reads of prior-node outputs. PC sampling of that instruction is neither a direct wait stopwatch nor an end-to-end saving. Maximum sampled share among the row's members is 0.358%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a causal stamps arm immediately bracketing GDC wait, paired with a dependency-satisfied control retaining the same launch geometry on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 3.92 us; a repeatable reduction below that same 3.92 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'pdl_wait': CTAs sitting in griddepcontrol.wait for the previous kernel.
  - falsifier: kernel-removed arm of the previous kernel plus stamps at griddepcontrol.wait of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 77: GROUP phase/pooler/load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at global loads, consistent with memory-latency exposure but insufficient to establish a bandwidth bound. The largest descriptive phase equivalent is 0.0292 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for global traffic on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0292 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: load is 0.155% of the samples at decode 1 sliding: issuing loads is the stream the floor is built from, so this bucket is the work, not an excess. The kernel's whole achievable gap at that shape is 0.655 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the global loads of the kernel's weight/activation stream.
  - falsifier: bytes-only arm (the same loads with the MMA and the epilogue removed) at decode 1 sliding: the slot should fall to about 0.0292 µs if the loads are the floor; if it falls further the bytes were not the limit.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Global load instructions fetch weights, metadata or activations; asynchronous transport and its waits may be sampled elsewhere. Maximum sampled share among the row's members is 0.155%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a bytes-only arm preserving addresses, transaction widths and stage dependencies, paired with a compute-only arm on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 18.848 us; a repeatable reduction below that same 18.848 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'load': warps waiting on global/TMA loads.
  - falsifier: bytes-only arm (same loads, no math) of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 78: GROUP phase/moe/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 0.3942 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.3942 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 0.505% of the samples at decode 16 sliding; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs. The kernel's whole achievable gap at that shape is 12.9194 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at decode 16 sliding: if the store is pure floor the slot should fall by about 0.3942 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 0.505%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 78.064 us; a repeatable reduction below that same 78.064 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 79: GROUP phase/pooler/atomics_merge [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=other, codex=sync_removal, kernellab=other); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that atomics_merge work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at atomic/merge work, suggesting reduction serialization or contention without measuring a causal saving. The largest descriptive phase equivalent is 0.0194 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation of the atomic merge on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0194 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: atomics_merge is 0.103% of the samples at decode 1 sliding: the merge is a serialization point whose cost depends on the split count, and a sample share does not give its time. The kernel's whole achievable gap at that shape is 0.655 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the split-K/stream-K reduction atomics that merge partial tiles.
  - falsifier: stamps brackets around the merge at decode 1 sliding: if the merge is serialized it should measure about 0.0194 µs and drop when the split count is halved; if it stays flat the samples are not merge time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Counters, publication, last-arriver selection and split-result coordination connect independent work items; the instruction label is not the duration of a global phase. Maximum sampled share among the row's members is 0.103%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a diagnostic coordination-ablation arm with pre-established dependencies and stamps around merge publication, followed by a correct reduced-counter implementation on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 18.848 us; a repeatable reduction below that same 18.848 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'atomics_merge': split partial merge via atomics.
  - falsifier: ablation arm with the merge replaced by a plain store of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 80: GROUP phase/moe/load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at global loads, consistent with memory-latency exposure but insufficient to establish a bandwidth bound. The largest descriptive phase equivalent is 0.1491 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for global traffic on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.1491 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: load is 0.203% of the samples at decode 1 sliding: issuing loads is the stream the floor is built from, so this bucket is the work, not an excess. The kernel's whole achievable gap at that shape is 8.6316 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the global loads of the kernel's weight/activation stream.
  - falsifier: bytes-only arm (the same loads with the MMA and the epilogue removed) at decode 1 sliding: the slot should fall to about 0.0458 µs if the loads are the floor; if it falls further the bytes were not the limit.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Global load instructions fetch weights, metadata or activations; asynchronous transport and its waits may be sampled elsewhere. Maximum sampled share among the row's members is 0.203%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a bytes-only arm preserving addresses, transaction widths and stage dependencies, paired with a compute-only arm on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 22.56 us; a repeatable reduction below that same 22.56 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'load': warps waiting on global/TMA loads.
  - falsifier: bytes-only arm (same loads, no math) of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 81: GROUP phase/pooler/pdl_wait [(all shapes)]

cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that pdl_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at grid-dependency waits, consistent with predecessor latency exposed at kernel entry but not a measurement of removable wait. The largest descriptive phase equivalent is 0.0276 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm for the dependency wait on batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0276 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: pdl_wait is 0.184% of samples at decode 32 full under ncu, which serializes the graph and hides the real wait; the phase is dependency time by definition, and a share cannot size it. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples inside griddepcontrol.wait, i.e. resident CTAs waiting for the predecessor's grid to complete.
  - falsifier: stamps arm on the same phase at decode 32 full: under a graph replay the wait should measure about 0.0248 µs or more; if it stamps near zero the ncu bucket is an artifact of the serialized replay.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: The GDC wait protects reads of prior-node outputs. PC sampling of that instruction is neither a direct wait stopwatch nor an end-to-end saving. Maximum sampled share among the row's members is 0.184%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a causal stamps arm immediately bracketing GDC wait, paired with a dependency-satisfied control retaining the same launch geometry on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 13.456 us; a repeatable reduction below that same 13.456 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'pdl_wait': CTAs sitting in griddepcontrol.wait for the previous kernel.
  - falsifier: kernel-removed arm of the previous kernel plus stamps at griddepcontrol.wait of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 82: GROUP phase/moe/atomics_merge [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=other, codex=sync_removal, kernellab=other); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that atomics_merge work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at atomic/merge work, suggesting reduction serialization or contention without measuring a causal saving. The largest descriptive phase equivalent is 0.2487 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation of the atomic merge on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.2487 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: atomics_merge is 0.282% of the samples at decode 32 full: the merge is a serialization point whose cost depends on the split count, and a sample share does not give its time. The kernel's whole achievable gap at that shape is 23.0644 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the split-K/stream-K reduction atomics that merge partial tiles.
  - falsifier: stamps brackets around the merge at decode 32 full: if the merge is serialized it should measure about 0.2487 µs and drop when the split count is halved; if it stays flat the samples are not merge time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Counters, publication, last-arriver selection and split-result coordination connect independent work items; the instruction label is not the duration of a global phase. Maximum sampled share among the row's members is 0.282%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a diagnostic coordination-ablation arm with pre-established dependencies and stamps around merge publication, followed by a correct reduced-counter implementation on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 88.209 us; a repeatable reduction below that same 88.209 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'atomics_merge': split partial merge via atomics.
  - falsifier: ablation arm with the merge replaced by a plain store of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 83: GROUP phase/attn/dequant [(all shapes)]

cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that dequant work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places recurrent stalls in dequantization instructions; their share-derived time can overlap loads, matrix math, and other work. The largest descriptive phase equivalent is 31.2852 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a compute-only causal arm and preserving-output dequantization ablation on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 31.2852 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the dequant bucket is 18.358% of the samples at decode 32 full; read as time that share x clean is 31.2852 µs, the wrong size for a section that overlaps the weight fetch, and the table gives the bucket no floor, so it sizes no cut. The kernel's whole achievable gap at that shape is 33.2112 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the code that expands the stored low-precision weights/activations to BF16 before the MMA; this is conversion ALU and issue, not DRAM traffic.
  - falsifier: stamps brackets around the dequant loop at decode 32 full: if the bucket is real serialized work the bracket should measure about 31.2852 µs; if it measures a small fraction of that the samples are waiting inside the loop, not converting.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Bit extraction, permutation and conversion reconstruct operands. In the experts this includes NVFP4 decode; in compressed BF16 projections it includes exact reconstruction and escapes; router conversions are not evidence of lossy weights. Maximum sampled share among the row's members is 18.358%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a diagnostic compute-only/decode-ablation arm retaining the same byte traffic and staging but substituting ready operand fragments on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 170.417 us; a repeatable reduction below that same 170.417 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'dequant': unpacking int4/FP8 to BF16 before the MMA.
  - falsifier: compute-only arm (dequant + MMA on resident data) of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 84: GROUP phase/glue/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 1.1249 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.1249 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 11.45% of the samples at decode 32 full: an unattributed bucket cannot be a cause, and read as time it would be 0.5496 µs of unknown work.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at decode 32 full: if the bucket hides real work a bracket should measure about 0.5496 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 28.814%; it is not an exclusive time. Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 3.904 us; a repeatable reduction below that same 3.904 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the glue kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 85: GROUP phase/attn/mma [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that mma work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at matrix-math instructions, which can reflect math-pipeline pressure or dependencies rather than throughput alone. The largest descriptive phase equivalent is 7.2598 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a compute-only causal arm and tile ablation on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 7.2598 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: mma is 5.067% of the samples at decode 32 sliding; the time in MMA is the floor's own work, so a share here says the kernel is doing its math, not where an excess is. The kernel's whole achievable gap at that shape is 5.5882 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the tensor-core (wgmma) instructions; this is the useful math of the kernel.
  - falsifier: compute-only arm (loads kept, MMA issue removed) at decode 32 sliding: if MMA is the limiter the slot should fall by about 0.5091 µs; if it barely moves the kernel is bound by the loads or the barriers instead.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Tensor-core instructions perform the required dot products; sampled issue or scoreboard waits do not measure exclusive arithmetic latency. Maximum sampled share among the row's members is 5.067%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a diagnostic MMA-ablation bytes-only arm preserving address streams, operand conversion and barrier traffic on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 10.048 us; a repeatable reduction below that same 10.048 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'mma': warps issuing or waiting on tensor-core MMA.
  - falsifier: compute-only arm (operands from shared memory/registers, no global loads) of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 86: GROUP phase/glue/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 0.1794 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.1794 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 4.237% of the samples at decode 32 full; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at decode 32 full: if the store is pure floor the slot should fall by about 0.1654 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 4.237%; it is not an exclusive time. Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 3.904 us; a repeatable reduction below that same 3.904 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the glue kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 87: GROUP phase/attn/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 0.855 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.855 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 10.417% of the samples at verify 1 sliding; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs. The kernel's whole achievable gap at that shape is 7.5437 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at verify 1 sliding: if the store is pure floor the slot should fall by about 0.855 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 10.417%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 8.208 us; a repeatable reduction below that same 8.208 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 88: GROUP phase/glue/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 0.0662 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence.
  - falsifier: Run a barrier-removed causal arm on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0662 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 1.515% of the samples at decode 16 sliding: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at decode 16 sliding: if the stall is real the barrier bracket should measure about 0.0662 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 1.515%; it is not an exclusive time. Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.368 us; a repeatable reduction below that same 4.368 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the glue kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 89: GROUP phase/glue/load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at global loads, consistent with memory-latency exposure but insufficient to establish a bandwidth bound. The largest descriptive phase equivalent is 0.0992 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence.
  - falsifier: Run a bytes-only causal arm for global traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0992 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: load is 0.763% of the samples at decode 32 full: issuing loads is the stream the floor is built from, so this bucket is the work, not an excess.
  - mechanism: PC samples issuing the global loads of the kernel's weight/activation stream.
  - falsifier: bytes-only arm (the same loads with the MMA and the epilogue removed) at decode 32 full: the slot should fall to about 0.0366 µs if the loads are the floor; if it falls further the bytes were not the limit.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Global load instructions fetch weights, metadata or activations; asynchronous transport and its waits may be sampled elsewhere. Maximum sampled share among the row's members is 2.542%; it is not an exclusive time. Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Run a bytes-only arm preserving addresses, transaction widths and stage dependencies, paired with a compute-only arm on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 3.904 us; a repeatable reduction below that same 3.904 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny. This row is the ncu PC-sampling phase 'load': warps waiting on global/TMA loads.
  - falsifier: bytes-only arm (same loads, no math) of the glue kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 90: GROUP phase/qkv/load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at global loads, consistent with memory-latency exposure but insufficient to establish a bandwidth bound. The largest descriptive phase equivalent is 0.0268 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for global traffic on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0268 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: load is 0.267% of the samples at decode 16 sliding: issuing loads is the stream the floor is built from, so this bucket is the work, not an excess. The kernel's whole achievable gap at that shape is 0.4018 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the global loads of the kernel's weight/activation stream.
  - falsifier: bytes-only arm (the same loads with the MMA and the epilogue removed) at decode 16 sliding: the slot should fall to about 0.0268 µs if the loads are the floor; if it falls further the bytes were not the limit.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Global load instructions fetch weights, metadata or activations; asynchronous transport and its waits may be sampled elsewhere. Maximum sampled share among the row's members is 0.267%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a bytes-only arm preserving addresses, transaction widths and stage dependencies, paired with a compute-only arm on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 10.048 us; a repeatable reduction below that same 10.048 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'load': warps waiting on global/TMA loads.
  - falsifier: bytes-only arm (same loads, no math) of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 91: GROUP phase/unpooler/load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at global loads, consistent with memory-latency exposure but insufficient to establish a bandwidth bound. The largest descriptive phase equivalent is 0.0171 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for global traffic on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0171 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: load is 0.129% of the samples at decode 16 sliding: issuing loads is the stream the floor is built from, so this bucket is the work, not an excess. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples issuing the global loads of the kernel's weight/activation stream.
  - falsifier: bytes-only arm (the same loads with the MMA and the epilogue removed) at decode 16 sliding: the slot should fall to about 0.0171 µs if the loads are the floor; if it falls further the bytes were not the limit.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Global load instructions fetch weights, metadata or activations; asynchronous transport and its waits may be sampled elsewhere. Maximum sampled share among the row's members is 0.129%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a bytes-only arm preserving addresses, transaction widths and stage dependencies, paired with a compute-only arm on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 13.264 us; a repeatable reduction below that same 13.264 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'load': warps waiting on global/TMA loads.
  - falsifier: bytes-only arm (same loads, no math) of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 92: GROUP phase/qkv/pdl_wait [(all shapes)]

cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that pdl_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at grid-dependency waits, consistent with predecessor latency exposed at kernel entry but not a measurement of removable wait. The largest descriptive phase equivalent is 0.0138 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm for the dependency wait on batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0138 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: pdl_wait is 0.139% of samples at verify 1 sliding under ncu, which serializes the graph and hides the real wait; the phase is dependency time by definition, and a share cannot size it. The kernel's whole achievable gap at that shape is 0.2738 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples inside griddepcontrol.wait, i.e. resident CTAs waiting for the predecessor's grid to complete.
  - falsifier: stamps arm on the same phase at verify 1 sliding: under a graph replay the wait should measure about 0.0138 µs or more; if it stamps near zero the ncu bucket is an artifact of the serialized replay.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: The GDC wait protects reads of prior-node outputs. PC sampling of that instruction is neither a direct wait stopwatch nor an end-to-end saving. Maximum sampled share among the row's members is 0.139%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a causal stamps arm immediately bracketing GDC wait, paired with a dependency-satisfied control retaining the same launch geometry on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 9.92 us; a repeatable reduction below that same 9.92 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'pdl_wait': CTAs sitting in griddepcontrol.wait for the previous kernel.
  - falsifier: kernel-removed arm of the previous kernel plus stamps at griddepcontrol.wait of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 93: GROUP phase/router/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 1.8604 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.8604 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 36.565% of the samples at decode 32 full: an unattributed bucket cannot be a cause, and read as time it would be 1.8604 µs of unknown work. The kernel's whole achievable gap at that shape is 2.3366 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at decode 32 full: if the bucket hides real work a bracket should measure about 1.8604 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 36.565%; it is not an exclusive time. A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 5.088 us; a repeatable reduction below that same 5.088 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the router kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 94: GROUP phase/router/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 1.4733 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.4733 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 28.686% of the samples at decode 32 sliding: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor. The kernel's whole achievable gap at that shape is 2.3846 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at decode 32 sliding: if the stall is real the barrier bracket should measure about 1.4733 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 28.686%; it is not an exclusive time. A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 5.136 us; a repeatable reduction below that same 5.136 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the router kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 95: GROUP phase/router/mma [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that mma work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at matrix-math instructions, which can reflect math-pipeline pressure or dependencies rather than throughput alone. The largest descriptive phase equivalent is 1.3219 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and tile ablation on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.3219 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: mma is 25.737% of the samples at decode 32 sliding; the time in MMA is the floor's own work, so a share here says the kernel is doing its math, not where an excess is. The kernel's whole achievable gap at that shape is 2.3846 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the tensor-core (wgmma) instructions; this is the useful math of the kernel.
  - falsifier: compute-only arm (loads kept, MMA issue removed) at decode 32 sliding: if MMA is the limiter the slot should fall by about 1.3219 µs; if it barely moves the kernel is bound by the loads or the barriers instead.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Tensor-core instructions perform the required dot products; sampled issue or scoreboard waits do not measure exclusive arithmetic latency. Maximum sampled share among the row's members is 25.737%; it is not an exclusive time. A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Run a diagnostic MMA-ablation bytes-only arm preserving address streams, operand conversion and barrier traffic on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 5.136 us; a repeatable reduction below that same 5.136 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes. This row is the ncu PC-sampling phase 'mma': warps issuing or waiting on tensor-core MMA.
  - falsifier: compute-only arm (operands from shared memory/registers, no global loads) of the router kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 96: GROUP phase/router/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 0.3442 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.3442 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 6.702% of the samples at decode 32 sliding; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost. The kernel's whole achievable gap at that shape is 2.3846 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at decode 32 sliding: if staging is the limiter the slot should stay near 0.3442 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 6.702%; it is not an exclusive time. A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 5.136 us; a repeatable reduction below that same 5.136 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the router kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 97: GROUP phase/router/dequant [(all shapes)]

cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that dequant work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places recurrent stalls in dequantization instructions; their share-derived time can overlap loads, matrix math, and other work. The largest descriptive phase equivalent is 0.2819 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and preserving-output dequantization ablation on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.2819 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the dequant bucket is 5.54% of the samples at decode 32 full; read as time that share x clean is 0.2819 µs, the wrong size for a section that overlaps the weight fetch, and the table gives the bucket no floor, so it sizes no cut. The kernel's whole achievable gap at that shape is 2.3366 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the code that expands the stored low-precision weights/activations to BF16 before the MMA; this is conversion ALU and issue, not DRAM traffic.
  - falsifier: stamps brackets around the dequant loop at decode 32 full: if the bucket is real serialized work the bracket should measure about 0.2819 µs; if it measures a small fraction of that the samples are waiting inside the loop, not converting.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Bit extraction, permutation and conversion reconstruct operands. In the experts this includes NVFP4 decode; in compressed BF16 projections it includes exact reconstruction and escapes; router conversions are not evidence of lossy weights. Maximum sampled share among the row's members is 5.54%; it is not an exclusive time. A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Run a diagnostic compute-only/decode-ablation arm retaining the same byte traffic and staging but substituting ready operand fragments on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 5.088 us; a repeatable reduction below that same 5.088 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes. This row is the ncu PC-sampling phase 'dequant': unpacking int4/FP8 to BF16 before the MMA.
  - falsifier: compute-only arm (dequant + MMA on resident data) of the router kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 98: GROUP phase/router/pdl_wait [(all shapes)]

cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that pdl_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at grid-dependency waits, consistent with predecessor latency exposed at kernel entry but not a measurement of removable wait. The largest descriptive phase equivalent is 0.0282 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm for the dependency wait on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0282 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: pdl_wait is 0.554% of samples at decode 32 full under ncu, which serializes the graph and hides the real wait; the phase is dependency time by definition, and a share cannot size it. The kernel's whole achievable gap at that shape is 2.3366 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples inside griddepcontrol.wait, i.e. resident CTAs waiting for the predecessor's grid to complete.
  - falsifier: stamps arm on the same phase at decode 32 full: under a graph replay the wait should measure about 0.0282 µs or more; if it stamps near zero the ncu bucket is an artifact of the serialized replay.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: The GDC wait protects reads of prior-node outputs. PC sampling of that instruction is neither a direct wait stopwatch nor an end-to-end saving. Maximum sampled share among the row's members is 0.554%; it is not an exclusive time. A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Run a causal stamps arm immediately bracketing GDC wait, paired with a dependency-satisfied control retaining the same launch geometry on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 5.088 us; a repeatable reduction below that same 5.088 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes. This row is the ncu PC-sampling phase 'pdl_wait': CTAs sitting in griddepcontrol.wait for the previous kernel.
  - falsifier: kernel-removed arm of the previous kernel plus stamps at griddepcontrol.wait of the router kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 99: GROUP phase/router/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 0.0138 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0138 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 0.268% of the samples at decode 32 sliding; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs. The kernel's whole achievable gap at that shape is 2.3846 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at decode 32 sliding: if the store is pure floor the slot should fall by about 0.0138 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 0.268%; it is not an exclusive time. A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 5.136 us; a repeatable reduction below that same 5.136 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the router kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 100: GROUP phase/unpooler/pdl_wait [(all shapes)]

cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that pdl_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at grid-dependency waits, consistent with predecessor latency exposed at kernel entry but not a measurement of removable wait. The largest descriptive phase equivalent is 0.0256 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm for the dependency wait on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0256 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: pdl_wait is 0.182% of samples at decode 32 full under ncu, which serializes the graph and hides the real wait; the phase is dependency time by definition, and a share cannot size it. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples inside griddepcontrol.wait, i.e. resident CTAs waiting for the predecessor's grid to complete.
  - falsifier: stamps arm on the same phase at decode 32 full: under a graph replay the wait should measure about 0.0256 µs or more; if it stamps near zero the ncu bucket is an artifact of the serialized replay.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: The GDC wait protects reads of prior-node outputs. PC sampling of that instruction is neither a direct wait stopwatch nor an end-to-end saving. Maximum sampled share among the row's members is 0.182%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a causal stamps arm immediately bracketing GDC wait, paired with a dependency-satisfied control retaining the same launch geometry on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 14.08 us; a repeatable reduction below that same 14.08 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'pdl_wait': CTAs sitting in griddepcontrol.wait for the previous kernel.
  - falsifier: kernel-removed arm of the previous kernel plus stamps at griddepcontrol.wait of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 101: GROUP phase/glue/pdl_wait [(all shapes)]

cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that pdl_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at grid-dependency waits, consistent with predecessor latency exposed at kernel entry but not a measurement of removable wait. The largest descriptive phase equivalent is 0.0366 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence.
  - falsifier: Run a barrier-removed causal arm for the dependency wait on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0366 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: pdl_wait is 0.763% of samples at decode 32 full under ncu, which serializes the graph and hides the real wait; the phase is dependency time by definition, and a share cannot size it.
  - mechanism: PC samples inside griddepcontrol.wait, i.e. resident CTAs waiting for the predecessor's grid to complete.
  - falsifier: stamps arm on the same phase at decode 32 full: under a graph replay the wait should measure about 0.0366 µs or more; if it stamps near zero the ncu bucket is an artifact of the serialized replay.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: The GDC wait protects reads of prior-node outputs. PC sampling of that instruction is neither a direct wait stopwatch nor an end-to-end saving. Maximum sampled share among the row's members is 0.763%; it is not an exclusive time. Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Run a causal stamps arm immediately bracketing GDC wait, paired with a dependency-satisfied control retaining the same launch geometry on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.8 us; a repeatable reduction below that same 4.8 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny. This row is the ncu PC-sampling phase 'pdl_wait': CTAs sitting in griddepcontrol.wait for the previous kernel.
  - falsifier: kernel-removed arm of the previous kernel plus stamps at griddepcontrol.wait of the glue kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 102: GROUP phase/o/load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at global loads, consistent with memory-latency exposure but insufficient to establish a bandwidth bound. The largest descriptive phase equivalent is 0.0062 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for global traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0062 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: load is 0.153% of the samples at decode 32 full: issuing loads is the stream the floor is built from, so this bucket is the work, not an excess. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples issuing the global loads of the kernel's weight/activation stream.
  - falsifier: bytes-only arm (the same loads with the MMA and the epilogue removed) at decode 32 full: the slot should fall to about 0.0062 µs if the loads are the floor; if it falls further the bytes were not the limit.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Global load instructions fetch weights, metadata or activations; asynchronous transport and its waits may be sampled elsewhere. Maximum sampled share among the row's members is 0.153%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a bytes-only arm preserving addresses, transaction widths and stage dependencies, paired with a compute-only arm on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.032 us; a repeatable reduction below that same 4.032 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'load': warps waiting on global/TMA loads.
  - falsifier: bytes-only arm (same loads, no math) of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

## UNCONFIRMED / NO_VALID


## Invalid rows by reviewer (first reason)

- **kimi**: 0 invalid
- **deepseek**: 0 invalid
- **codex**: 0 invalid
- **kernellab**: 0 invalid
