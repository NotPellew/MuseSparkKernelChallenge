# Merged reviewer answers: decode_stack10

Table `decode_stack10_agent.csv` md5 `b88c47074488fac6c5e5f87603f3624b`; prompt md5 `341e38fb`; written by `agent_kit/merge.py merge`. **No majority vote**: a row is CONFIRMED only when at least 2 VALID answers exist, all of them agree on `why_kind`, `needed` and `cut_kind`, and none has confidence `low`; everything else with >= 2 valid answers is DISAGREE (it gets a causal test, not a vote). Invalid rows do not count. Agreement is on the three labels only; a confirmed label is not a confirmed number (`est_us` is shown per reviewer, never merged).

## Reviewers

| reviewer | file | valid rows | file-level problems |
|---|---|---|---|
| kimi | dev/research/windowB_results_2026-10-31/blind/kimi/decode_stack10.json | 113 of 113 | - |
| deepseek | dev/research/windowB_results_2026-10-31/blind/deepseek/decode_stack10.json | 113 of 113 | - |
| codex | dev/research/windowB_results_2026-10-31/blind/codex/decode_stack10.json | 113 of 113 | - |
| kernellab | dev/research/windowB_results_2026-10-31/blind/kernellab/decode_stack10.json | 113 of 113 | - |

## Summary

| status | rows |
|---|---|
| DISAGREE | 113 |

## All rows

| row | kind | op/role/phase | shape | status | reason |
|---|---|---|---|---|---|
| 0 | GROUP | kernel/moe/- | (all shapes) | DISAGREE | why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide) |
| 1 | SHAPE | kernel/moe/- | batch=32 ctx=80000 layer=sliding load=decode 32  | DISAGREE | why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide) |
| 2 | SHAPE | kernel/moe/- | batch=32 ctx=80000 layer=full load=decode 32 spr | DISAGREE | why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide) |
| 3 | SHAPE | kernel/moe/- | batch=16 ctx=80000 layer=sliding load=decode 16  | DISAGREE | why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide) |
| 4 | SHAPE | kernel/moe/- | batch=1 ctx=80000 layer=sliding load=verify 1 q_ | DISAGREE | why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide) |
| 5 | SHAPE | kernel/moe/- | batch=1 ctx=80000 layer=sliding load=decode 1 | DISAGREE | why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide) |
| 6 | GROUP | kernel/attn/- | (all shapes) | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=overlap_hide, codex=tile_occupancy, kernellab=fuse_fewer_launches) |
| 7 | SHAPE | kernel/attn/- | batch=32 ctx=80000 layer=full load=decode 32 spr | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=overlap_hide, codex=layout_repack, kernellab=fuse_fewer_launches) |
| 8 | SHAPE | kernel/attn/- | batch=1 ctx=80000 layer=sliding load=verify 1 q_ | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches); confidence low: kimi |
| 9 | SHAPE | kernel/attn/- | batch=32 ctx=80000 layer=sliding load=decode 32  | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches) |
| 10 | SHAPE | kernel/attn/- | batch=16 ctx=80000 layer=sliding load=decode 16  | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches) |
| 11 | SHAPE | kernel/attn/- | batch=1 ctx=80000 layer=sliding load=decode 1 | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches) |
| 12 | GROUP | kernel/glue/- | (all shapes) | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 13 | SHAPE | kernel/glue/- | batch=1 ctx=80000 layer=sliding load=decode 1 | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 14 | SHAPE | kernel/glue/- | batch=32 ctx=80000 layer=sliding load=decode 32  | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 15 | SHAPE | kernel/glue/- | batch=32 ctx=80000 layer=full load=decode 32 spr | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 16 | SHAPE | kernel/glue/- | batch=32 ctx=80000 layer=full load=decode 32 spr | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 17 | SHAPE | kernel/glue/- | batch=32 ctx=80000 layer=sliding load=decode 32  | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 18 | SHAPE | kernel/glue/- | batch=16 ctx=80000 layer=sliding load=decode 16  | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable) |
| 19 | GROUP | phase/moe/work (median wait return -> last CTA end) | (all shapes) | DISAGREE | why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide) |
| 20 | SHAPE | phase/moe/work (median wait return -> last CTA end) | batch=1 ctx=80000 layer=sliding load=decode 1 | DISAGREE | why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide) |
| 21 | GROUP | phase/o/PDL wait (median CTA: entry -> griddepcontrol.wait returned) | (all shapes) | DISAGREE | why_kind differs (kimi=measured, deepseek=measured, codex=measured, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=needed, codex=needed, kernellab=unknown); cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide) |
| 22 | GROUP | phase/moe/PDL wait (median CTA: entry -> griddepcontrol.wait returned) | (all shapes) | DISAGREE | why_kind differs (kimi=measured, deepseek=measured, codex=measured, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=needed, codex=needed, kernellab=unknown); cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide) |
| 23 | GROUP | phase/pooler/PDL wait (median CTA: entry -> griddepcontrol.wait returned) | (all shapes) | DISAGREE | why_kind differs (kimi=measured, deepseek=measured, codex=measured, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=needed, codex=needed, kernellab=unknown); cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide) |
| 24 | GROUP | kernel/qkv/- | (all shapes) | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_bytes, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=overlap_hide); confidence low: kernellab |
| 25 | GROUP | kernel/router/- | (all shapes) | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_bytes, deepseek=fuse_fewer_launches, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kernellab |
| 26 | GROUP | phase/unpooler/PDL wait (median CTA: entry -> griddepcontrol.wait returned) | (all shapes) | DISAGREE | why_kind differs (kimi=measured, deepseek=measured, codex=measured, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=needed, codex=needed, kernellab=unknown); cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide) |
| 27 | GROUP | phase/qkv/PDL wait (median CTA: entry -> griddepcontrol.wait returned) | (all shapes) | DISAGREE | why_kind differs (kimi=measured, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide) |
| 28 | GROUP | kernel/unpooler/- | (all shapes) | DISAGREE | why_kind differs (kimi=at_floor, deepseek=untested_hypothesis, codex=untested_hypothesis, kernellab=at_floor); needed differs (kimi=needed, deepseek=cuttable, codex=needed, kernellab=needed); cut_kind differs (kimi=none, deepseek=fuse_fewer_launches, codex=none, kernellab=fewer_bytes) |
| 29 | SHAPE | kernel/unpooler/- | batch=1 ctx=80000 layer=sliding load=decode 1 | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_bytes, deepseek=fuse_fewer_launches, codex=overlap_hide, kernellab=overlap_hide); confidence low: kernellab |
| 30 | SHAPE | kernel/unpooler/- | batch=1 ctx=80000 layer=sliding load=verify 1 q_ | DISAGREE | needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=fuse_fewer_launches, codex=overlap_hide, kernellab=overlap_hide); confidence low: kernellab |
| 31 | GROUP | kernel/o/- | (all shapes) | DISAGREE | why_kind differs (kimi=at_floor, deepseek=untested_hypothesis, codex=at_floor, kernellab=at_floor); needed differs (kimi=needed, deepseek=unknown, codex=needed, kernellab=needed); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes); confidence low: deepseek |
| 32 | SHAPE | kernel/o/- | batch=1 ctx=80000 layer=sliding load=verify 1 q_ | DISAGREE | needed differs (kimi=cuttable, deepseek=unknown, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, kernellab |
| 33 | SHAPE | kernel/o/- | batch=1 ctx=80000 layer=sliding load=decode 1 | DISAGREE | needed differs (kimi=cuttable, deepseek=unknown, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, kernellab |
| 34 | SHAPE | kernel/o/- | batch=32 ctx=80000 layer=sliding load=decode 32  | DISAGREE | cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 35 | SHAPE | kernel/o/- | batch=32 ctx=80000 layer=full load=decode 32 spr | DISAGREE | cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 36 | SHAPE | kernel/o/- | batch=16 ctx=80000 layer=sliding load=decode 16  | DISAGREE | cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 37 | GROUP | phase/unpooler/work (median wait return -> last CTA end) | (all shapes) | DISAGREE | cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 38 | GROUP | kernel/pooler/- | (all shapes) | DISAGREE | why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 39 | GROUP | phase/pooler/work (median wait return -> last CTA end) | (all shapes) | DISAGREE | cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 40 | GROUP | phase/qkv/work (median wait return -> last CTA end) | (all shapes) | DISAGREE | cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 41 | GROUP | phase/o/work (median wait return -> last CTA end) | (all shapes) | DISAGREE | cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 42 | SHAPE | kernel/pooler/- | batch=16 ctx=80000 layer=sliding load=decode 16  | DISAGREE | cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 43 | SHAPE | kernel/pooler/- | batch=32 ctx=80000 layer=sliding load=decode 32  | DISAGREE | why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 44 | SHAPE | kernel/pooler/- | batch=32 ctx=80000 layer=full load=decode 32 spr | DISAGREE | why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes) |
| 45 | GROUP | residual/moe/residual | (all shapes) | DISAGREE | why_kind differs (kimi=measured, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); confidence low: kernellab |
| 46 | GROUP | residual/o/residual | (all shapes) | DISAGREE | why_kind differs (kimi=measured, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); confidence low: kernellab |
| 47 | GROUP | residual/unpooler/residual | (all shapes) | DISAGREE | why_kind differs (kimi=measured, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); confidence low: kernellab |
| 48 | GROUP | residual/pooler/residual | (all shapes) | DISAGREE | why_kind differs (kimi=measured, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); confidence low: kernellab |
| 49 | GROUP | residual/qkv/residual | (all shapes) | DISAGREE | why_kind differs (kimi=measured, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); confidence low: kernellab |
| 50 | GROUP | phase/qkv/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 51 | GROUP | phase/attn/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 52 | GROUP | phase/o/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 53 | GROUP | phase/pooler/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab |
| 54 | GROUP | phase/moe/dequant | (all shapes) | DISAGREE | cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab |
| 55 | GROUP | phase/unpooler/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 56 | GROUP | phase/glue/compute_alu | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_flops, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab |
| 57 | GROUP | phase/qkv/dequant | (all shapes) | DISAGREE | cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab |
| 58 | GROUP | phase/attn/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab |
| 59 | GROUP | phase/o/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab |
| 60 | GROUP | phase/pooler/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 61 | GROUP | phase/moe/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 62 | GROUP | phase/unpooler/dequant | (all shapes) | DISAGREE | cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: kimi, codex, kernellab |
| 63 | GROUP | phase/glue/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 64 | GROUP | phase/qkv/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab |
| 65 | GROUP | phase/attn/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab |
| 66 | GROUP | phase/o/dequant | (all shapes) | DISAGREE | cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: kimi, codex, kernellab |
| 67 | GROUP | phase/pooler/dequant | (all shapes) | DISAGREE | cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab |
| 68 | GROUP | phase/moe/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab |
| 69 | GROUP | phase/unpooler/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab |
| 70 | GROUP | phase/qkv/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab |
| 71 | GROUP | phase/attn/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab |
| 72 | GROUP | phase/o/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab |
| 73 | GROUP | phase/pooler/mma | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab |
| 74 | GROUP | phase/moe/mma | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab |
| 75 | GROUP | phase/unpooler/mma | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: kimi, codex, kernellab |
| 76 | GROUP | phase/qkv/mma | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab |
| 77 | GROUP | phase/attn/mma | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: kimi, codex, kernellab |
| 78 | GROUP | phase/o/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab |
| 79 | GROUP | phase/pooler/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab |
| 80 | GROUP | phase/moe/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab |
| 81 | GROUP | phase/unpooler/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab |
| 82 | GROUP | phase/qkv/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: codex, kernellab |
| 83 | GROUP | phase/attn/atomics_merge | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=other, codex=sync_removal, kernellab=other); confidence low: kimi, deepseek, codex, kernellab |
| 84 | GROUP | phase/o/mma | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: kimi, codex, kernellab |
| 85 | GROUP | phase/pooler/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: codex, kernellab |
| 86 | GROUP | phase/moe/load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab |
| 87 | GROUP | phase/unpooler/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, deepseek, codex, kernellab |
| 88 | GROUP | phase/o/load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: kimi, deepseek, codex, kernellab |
| 89 | GROUP | phase/pooler/atomics_merge | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=other, codex=sync_removal, kernellab=other); confidence low: deepseek, codex, kernellab |
| 90 | GROUP | phase/moe/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: deepseek, codex, kernellab |
| 91 | GROUP | phase/unpooler/pdl_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: kimi, deepseek, codex, kernellab |
| 92 | GROUP | phase/o/pdl_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: kimi, deepseek, codex, kernellab |
| 93 | GROUP | phase/pooler/load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab |
| 94 | GROUP | phase/pooler/pdl_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab |
| 95 | GROUP | phase/attn/dequant | (all shapes) | DISAGREE | cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: kimi, codex, kernellab |
| 96 | GROUP | phase/glue/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab |
| 97 | GROUP | phase/glue/load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: kimi, deepseek, codex, kernellab |
| 98 | GROUP | phase/glue/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab |
| 99 | GROUP | phase/glue/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab |
| 100 | GROUP | phase/qkv/load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab |
| 101 | GROUP | phase/attn/load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: kimi, deepseek, codex, kernellab |
| 102 | GROUP | phase/unpooler/load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab |
| 103 | GROUP | phase/moe/atomics_merge | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=other, codex=sync_removal, kernellab=other); confidence low: deepseek, codex, kernellab |
| 104 | GROUP | phase/moe/pdl_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab |
| 105 | GROUP | phase/router/other | (all shapes) | DISAGREE | confidence low: kimi, deepseek, codex, kernellab |
| 106 | GROUP | phase/router/barrier_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab |
| 107 | GROUP | phase/router/mma | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab |
| 108 | GROUP | phase/router/smem_load | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab |
| 109 | GROUP | phase/router/dequant | (all shapes) | DISAGREE | cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab |
| 110 | GROUP | phase/router/epilogue_store | (all shapes) | DISAGREE | needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: deepseek, codex, kernellab |
| 111 | GROUP | phase/router/pdl_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab |
| 112 | GROUP | phase/qkv/pdl_wait | (all shapes) | DISAGREE | cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab |

## DISAGREE (each valid reviewer's own words)

### row 0: GROUP kernel/moe/- [(all shapes)]

why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The achievable-floor gap is consistent with dequantization, synchronization, and memory-latency overhead beyond compulsory expert-byte movement, but no causal arm apportions that gap.
  - mechanism: The fused MoE kernel streams routed NVFP4 expert codes and scales, then performs dequantization, matrix math, and combine; actual routing determines the byte floor, while scheduling determines how much of that traffic is exposed.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 79.6601 us summed across the represented shapes. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `measured`, needed `cuttable`, cut_kind `overlap_hide`, confidence `high`, est_us 79.6601 (claimed), rule_risk none
  - why_lost: 88.128 µs at decode 32 full against a 65.1446 µs achievable stream floor (22.9834 µs over). Stamps put the gap inside the CTA work: 20.992 of the 22.128 µs kernel at decode 1 and 46.848 of 56.016 µs at verify 1 are work, with a PDL wait of only 2.272 µs at decode 1. The dequant loop sits between the weight fetch and the MMA in one warp group, so its conversion time is not hidden under the stream.
  - mechanism: NVFP4 expert weights (283.1155 MB at decode 32 full) are expanded to BF16 inside moe_fused and fed to wgmma; ncu books 40.627% of the kernel's PC samples in the dequant loop, 15.655% in MMA and 20.416% in barrier_wait.
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 90.656 us against the supplied achievable floor 65.1446 us. Hypothesis: conversion dependency chains, uneven routed jobs and grid publication/finalization leave exposed overhead beyond mandatory weight transport. The floor uses actual routing for the sampled input; its excess over the implied SOL basis is not removable work. Sampling does not separate these causes.
  - mechanism: A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the excess, eliminating that work diagnostically should reduce the measured interval toward 65.1446 us; if it remains near 90.656 us, transport or launch behavior explains more. Then verify any correct scheduling change on the complete replay.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 79.6601 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 88.128 us vs floor 58.9824 us (ratio 1.4941); d32s 90.656 us vs floor 58.9824 us (ratio 1.537); d16s 78.256 us vs floor 58.9824 us (ratio 1.3268); v1s 56.016 us vs floor 41.2877 us (ratio 1.3567); d1s 22.128 us vs floor 11.7965 us (ratio 1.8758). Hypothesis: with few tokens per expert the job pool keeps too few weight bytes in flight (prologue: routing count after the wait, ring fill, dependent expert stages), so the kernel runs below stream bandwidth; at larger batch per-expert tile shapes and the dequant/MMA path may set the pace instead of HBM.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth.
  - falsifier: bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 1: SHAPE kernel/moe/- [batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic]

why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The achievable-floor gap is consistent with dequantization, synchronization, and memory-latency overhead beyond compulsory expert-byte movement, but no causal arm apportions that gap.
  - mechanism: The fused MoE kernel streams routed NVFP4 expert codes and scales, then performs dequantization, matrix math, and combine; actual routing determines the byte floor, while scheduling determines how much of that traffic is exposed.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 25.5114 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `measured`, needed `cuttable`, cut_kind `overlap_hide`, confidence `high`, est_us 25.5114 (claimed), rule_risk none
  - why_lost: 90.656 µs at decode 32 sliding against a 65.1446 µs achievable stream floor (25.5114 µs over). Stamps put the gap inside the CTA work: 20.992 of the 22.128 µs kernel at decode 1 and 46.848 of 56.016 µs at verify 1 are work, with a PDL wait of only 2.272 µs at decode 1. The dequant loop sits between the weight fetch and the MMA in one warp group, so its conversion time is not hidden under the stream.
  - mechanism: NVFP4 expert weights (283.1155 MB at decode 32 sliding) are expanded to BF16 inside moe_fused and fed to wgmma; ncu books 40.226% of the kernel's PC samples in the dequant loop, 15.28% in MMA and 20.687% in barrier_wait.
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 90.656 us against the supplied achievable floor 65.1446 us. Hypothesis: conversion dependency chains, uneven routed jobs and grid publication/finalization leave exposed overhead beyond mandatory weight transport. The floor uses actual routing for the sampled input; its excess over the implied SOL basis is not removable work. Sampling does not separate these causes.
  - mechanism: A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the excess, eliminating that work diagnostically should reduce the measured interval toward 65.1446 us; if it remains near 90.656 us, transport or launch behavior explains more. Then verify any correct scheduling change on the complete replay.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 25.5114 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32s 90.656 us vs floor 58.9824 us (ratio 1.537). Hypothesis: with few tokens per expert the job pool keeps too few weight bytes in flight (prologue: routing count after the wait, ring fill, dependent expert stages), so the kernel runs below stream bandwidth; at larger batch per-expert tile shapes and the dequant/MMA path may set the pace instead of HBM.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth.
  - falsifier: bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 2: SHAPE kernel/moe/- [batch=32 ctx=80000 layer=full load=decode 32 spread=agentic]

why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The achievable-floor gap is consistent with dequantization, synchronization, and memory-latency overhead beyond compulsory expert-byte movement, but no causal arm apportions that gap.
  - mechanism: The fused MoE kernel streams routed NVFP4 expert codes and scales, then performs dequantization, matrix math, and combine; actual routing determines the byte floor, while scheduling determines how much of that traffic is exposed.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 22.9834 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `measured`, needed `cuttable`, cut_kind `overlap_hide`, confidence `high`, est_us 22.9834 (claimed), rule_risk none
  - why_lost: 88.128 µs at decode 32 full against a 65.1446 µs achievable stream floor (22.9834 µs over). Stamps put the gap inside the CTA work: 20.992 of the 22.128 µs kernel at decode 1 and 46.848 of 56.016 µs at verify 1 are work, with a PDL wait of only 2.272 µs at decode 1. The dequant loop sits between the weight fetch and the MMA in one warp group, so its conversion time is not hidden under the stream.
  - mechanism: NVFP4 expert weights (283.1155 MB at decode 32 full) are expanded to BF16 inside moe_fused and fed to wgmma; ncu books 40.627% of the kernel's PC samples in the dequant loop, 15.655% in MMA and 20.416% in barrier_wait.
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 88.128 us against the supplied achievable floor 65.1446 us. Hypothesis: conversion dependency chains, uneven routed jobs and grid publication/finalization leave exposed overhead beyond mandatory weight transport. The floor uses actual routing for the sampled input; its excess over the implied SOL basis is not removable work. Sampling does not separate these causes.
  - mechanism: A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the excess, eliminating that work diagnostically should reduce the measured interval toward 65.1446 us; if it remains near 88.128 us, transport or launch behavior explains more. Then verify any correct scheduling change on the complete replay.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 22.9834 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 88.128 us vs floor 58.9824 us (ratio 1.4941). Hypothesis: with few tokens per expert the job pool keeps too few weight bytes in flight (prologue: routing count after the wait, ring fill, dependent expert stages), so the kernel runs below stream bandwidth; at larger batch per-expert tile shapes and the dequant/MMA path may set the pace instead of HBM.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth.
  - falsifier: bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 3: SHAPE kernel/moe/- [batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic]

why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The achievable-floor gap is consistent with dequantization, synchronization, and memory-latency overhead beyond compulsory expert-byte movement, but no causal arm apportions that gap.
  - mechanism: The fused MoE kernel streams routed NVFP4 expert codes and scales, then performs dequantization, matrix math, and combine; actual routing determines the byte floor, while scheduling determines how much of that traffic is exposed.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 13.1114 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `measured`, needed `cuttable`, cut_kind `overlap_hide`, confidence `high`, est_us 13.1114 (claimed), rule_risk none
  - why_lost: 78.256 µs at decode 16 sliding against a 65.1446 µs achievable stream floor (13.1114 µs over). Stamps put the gap inside the CTA work: 20.992 of the 22.128 µs kernel at decode 1 and 46.848 of 56.016 µs at verify 1 are work, with a PDL wait of only 2.272 µs at decode 1. The dequant loop sits between the weight fetch and the MMA in one warp group, so its conversion time is not hidden under the stream.
  - mechanism: NVFP4 expert weights (283.1155 MB at decode 16 sliding) are expanded to BF16 inside moe_fused and fed to wgmma; ncu books 58.534% of the kernel's PC samples in the dequant loop, 4.132% in MMA and 6.119% in barrier_wait.
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 78.256 us against the supplied achievable floor 65.1446 us. Hypothesis: conversion dependency chains, uneven routed jobs and grid publication/finalization leave exposed overhead beyond mandatory weight transport. The floor uses actual routing for the sampled input; its excess over the implied SOL basis is not removable work. Sampling does not separate these causes.
  - mechanism: A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the excess, eliminating that work diagnostically should reduce the measured interval toward 65.1446 us; if it remains near 78.256 us, transport or launch behavior explains more. Then verify any correct scheduling change on the complete replay.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 13.1114 (claimed), rule_risk none
  - why_lost: Kernel per shape: d16s 78.256 us vs floor 58.9824 us (ratio 1.3268). Hypothesis: with few tokens per expert the job pool keeps too few weight bytes in flight (prologue: routing count after the wait, ring fill, dependent expert stages), so the kernel runs below stream bandwidth; at larger batch per-expert tile shapes and the dequant/MMA path may set the pace instead of HBM.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth.
  - falsifier: bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 4: SHAPE kernel/moe/- [batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8]

why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The achievable-floor gap is consistent with dequantization, synchronization, and memory-latency overhead beyond compulsory expert-byte movement, but no causal arm apportions that gap.
  - mechanism: The fused MoE kernel streams routed NVFP4 expert codes and scales, then performs dequantization, matrix math, and combine; actual routing determines the byte floor, while scheduling determines how much of that traffic is exposed.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 9.8543 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `measured`, needed `cuttable`, cut_kind `overlap_hide`, confidence `high`, est_us 9.8543 (claimed), rule_risk none
  - why_lost: 56.016 µs at verify 1 sliding against a 46.1617 µs achievable stream floor (9.8543 µs over). Stamps put the gap inside the CTA work: 20.992 of the 22.128 µs kernel at decode 1 and 46.848 of 56.016 µs at verify 1 are work, with a PDL wait of only 2.272 µs at decode 1. The dequant loop sits between the weight fetch and the MMA in one warp group, so its conversion time is not hidden under the stream.
  - mechanism: NVFP4 expert weights (198.1809 MB at verify 1 sliding) are expanded to BF16 inside moe_fused and fed to wgmma; ncu books 52.115% of the kernel's PC samples in the dequant loop, 4.138% in MMA and 8.566% in barrier_wait.
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 56.016 us against the supplied achievable floor 46.1617 us. Hypothesis: conversion dependency chains, uneven routed jobs and grid publication/finalization leave exposed overhead beyond mandatory weight transport. The floor uses actual routing for the sampled input; its excess over the implied SOL basis is not removable work. Sampling does not separate these causes.
  - mechanism: A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the excess, eliminating that work diagnostically should reduce the measured interval toward 46.1617 us; if it remains near 56.016 us, transport or launch behavior explains more. Then verify any correct scheduling change on the complete replay.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 9.8543 (claimed), rule_risk none
  - why_lost: Kernel per shape: v1s 56.016 us vs floor 41.2877 us (ratio 1.3567). Hypothesis: with few tokens per expert the job pool keeps too few weight bytes in flight (prologue: routing count after the wait, ring fill, dependent expert stages), so the kernel runs below stream bandwidth; at larger batch per-expert tile shapes and the dequant/MMA path may set the pace instead of HBM.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth.
  - falsifier: bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 5: SHAPE kernel/moe/- [batch=1 ctx=80000 layer=sliding load=decode 1]

why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The achievable-floor gap is consistent with dequantization, synchronization, and memory-latency overhead beyond compulsory expert-byte movement, but no causal arm apportions that gap.
  - mechanism: The fused MoE kernel streams routed NVFP4 expert codes and scales, then performs dequantization, matrix math, and combine; actual routing determines the byte floor, while scheduling determines how much of that traffic is exposed.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 8.1996 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `measured`, needed `cuttable`, cut_kind `overlap_hide`, confidence `high`, est_us 8.1996 (claimed), rule_risk none
  - why_lost: 22.128 µs at decode 1 sliding against a 13.9284 µs achievable stream floor (8.1996 µs over). Stamps put the gap inside the CTA work: 20.992 of the 22.128 µs kernel at decode 1 and 46.848 of 56.016 µs at verify 1 are work, with a PDL wait of only 2.272 µs at decode 1. The dequant loop sits between the weight fetch and the MMA in one warp group, so its conversion time is not hidden under the stream.
  - mechanism: NVFP4 expert weights (56.6231 MB at decode 1 sliding) are expanded to BF16 inside moe_fused and fed to wgmma; ncu books 44.467% of the kernel's PC samples in the dequant loop, 6.942% in MMA and 9.555% in barrier_wait.
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 22.128 us against the supplied achievable floor 13.9284 us. Hypothesis: conversion dependency chains, uneven routed jobs and grid publication/finalization leave exposed overhead beyond mandatory weight transport. The floor uses actual routing for the sampled input; its excess over the implied SOL basis is not removable work. Sampling does not separate these causes.
  - mechanism: A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the excess, eliminating that work diagnostically should reduce the measured interval toward 13.9284 us; if it remains near 22.128 us, transport or launch behavior explains more. Then verify any correct scheduling change on the complete replay.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 8.1996 (claimed), rule_risk none
  - why_lost: Kernel per shape: d1s 22.128 us vs floor 11.7965 us (ratio 1.8758). Hypothesis: with few tokens per expert the job pool keeps too few weight bytes in flight (prologue: routing count after the wait, ring fill, dependent expert stages), so the kernel runs below stream bandwidth; at larger batch per-expert tile shapes and the dequant/MMA path may set the pace instead of HBM.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth.
  - falsifier: bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 6: GROUP kernel/attn/- [(all shapes)]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=overlap_hide, codex=tile_occupancy, kernellab=fuse_fewer_launches)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The gap is consistent with exposed KV/dequantization and synchronization work, but a streaming floor alone cannot identify the controlling critical path.
  - mechanism: Attention reads FP8 K/V, dequantizes, and performs score/value math over every required key; full-context decode has substantial KV traffic, whereas short sliding shapes can expose fixed and dependency overhead.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 55.7635 us summed across the represented shapes. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 55.7635 (claimed), rule_risk none
  - why_lost: 170.321 µs against a 137.2058 µs stream floor (33.1152 µs over) while 51.753% of the samples sit in barrier_wait: the KV dequant and the smem staging are not hidden under the MMA, so the tensor cores idle while HBM still holds the bytes. At decode 1 the same kernel is 4.992 µs against a 0.6643 µs achievable floor: the fixed cost again.
  - mechanism: the FP8 KV cache (606.208 MB at decode 32 full) is staged through smem and dequantized to BF16 for the FA3-style MMA; ncu books 51.753% barrier_wait and 22.516% unattributed at decode 32 full, plus 18.852% in the dequant.
  - falsifier: stamps arm on attn_kernel splitting work, barrier_wait and load at decode 32 full: if the 33.1152 µs excess is the unhidden KV dequant the barrier bracket should carry roughly 33.1152 µs above its floor share; if the brackets sum to about 137.2058 µs the kernel is at its stream floor and the hypothesis is false.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 170.321 us against the supplied achievable floor 137.206 us. Hypothesis: cache/page-index setup, split scheduling, cooperative merge and epilogue dominate the small sliding workload; the full-context member additionally exposes paged-cache transport and decode. The phase shares do not prove the causal split.
  - mechanism: The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a bytes-only causal arm preserving actual page addresses, transactions and staging on the full-context member: if gather transport is the limiter, expect it to remain near 170.321 us rather than reach the supplied 137.206 us floor. Separately use a diagnostic merge-ablation arm and stamps around setup/main-loop/finalization on verify sliding: if setup/merge explains its excess, expect its interval to approach its own supplied floor 0.6643 us rather than remain near 8.064 us. Require lower complete replay time, not a transfer of overlap.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 55.7635 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 170.321 us vs floor 126.2933 us (ratio 1.3486); d32s 10.128 us vs floor 3.2331 us (ratio 3.1326); d16s 7.84 us vs floor 1.6166 us (ratio 4.8498); v1s 8.064 us vs floor 0.1092 us (ratio 73.8281); d1s 4.992 us vs floor 0.1092 us (ratio 45.7031). Hypothesis: on sliding layers the KV bytes are tiny and the kernel is latency-bound (launch, split partial merge, serial walk of the window per CTA); on the full layer at batch 32 the extra time over the stream floor is split/merge overhead and tail effects across the grid.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth.
  - falsifier: bytes-only arm (same KV loads, no softmax/MMA/merge): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 7: SHAPE kernel/attn/- [batch=32 ctx=80000 layer=full load=decode 32 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=overlap_hide, codex=layout_repack, kernellab=fuse_fewer_launches)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The gap is consistent with exposed KV/dequantization and synchronization work, but a streaming floor alone cannot identify the controlling critical path.
  - mechanism: Attention reads FP8 K/V, dequantizes, and performs score/value math over every required key; full-context decode has substantial KV traffic, whereas short sliding shapes can expose fixed and dependency overhead.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 33.1152 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 33.1152 (claimed), rule_risk none
  - why_lost: 170.321 µs against a 137.2058 µs stream floor (33.1152 µs over) while 51.753% of the samples sit in barrier_wait: the KV dequant and the smem staging are not hidden under the MMA, so the tensor cores idle while HBM still holds the bytes.
  - mechanism: the FP8 KV cache (606.208 MB at decode 32 full) is staged through smem and dequantized to BF16 for the FA3-style MMA; ncu books 51.753% barrier_wait and 22.516% unattributed at decode 32 full, plus 18.852% in the dequant.
  - falsifier: stamps arm on attn_kernel splitting work, barrier_wait and load at decode 32 full: if the 33.1152 µs excess is the unhidden KV dequant the barrier bracket should carry roughly 33.1152 µs above its floor share; if the brackets sum to about 137.2058 µs the kernel is at its stream floor and the hypothesis is false.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 170.321 us against the supplied achievable floor 137.206 us. Hypothesis: paged-cache gather/operand staging and decode prevent the full-context stream from reaching the supplied stream floor; large barrier samples locate waits but cannot distinguish transport from dependency/issue limits.
  - mechanism: The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Use a bytes-only causal arm preserving the actual page addresses, transactions and staging, plus a diagnostic merge-ablation arm and stamps around prologue/main-loop/finalization. If gather transport explains the full-context gap, bytes-only should remain near 170.321 us; if setup/merge explains sliding excess, its diagnostic ablation should move that shape toward the cited floor 137.206 us. Measure the whole replay and reject improvements that merely shift overlap.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 33.1152 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 170.321 us vs floor 126.2933 us (ratio 1.3486). Hypothesis: on sliding layers the KV bytes are tiny and the kernel is latency-bound (launch, split partial merge, serial walk of the window per CTA); on the full layer at batch 32 the extra time over the stream floor is split/merge overhead and tail effects across the grid.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth.
  - falsifier: bytes-only arm (same KV loads, no softmax/MMA/merge): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 8: SHAPE kernel/attn/- [batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches); confidence low: kimi

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The gap is consistent with exposed KV/dequantization and synchronization work, but a streaming floor alone cannot identify the controlling critical path.
  - mechanism: Attention reads FP8 K/V, dequantizes, and performs score/value math over every required key; full-context decode has substantial KV traffic, whereas short sliding shapes can expose fixed and dependency overhead. The candidate source adds V1z skinny-only dynamic shared-memory sizing and a larger L1 carveout, but sparse NCU sampling and a dominant other bucket prevent assigning this deviation to that change.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 7.3997 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `tile_occupancy`, confidence `medium`, est_us 7.3997 (claimed), rule_risk none
  - why_lost: 8.064 µs at verify 1 sliding against a 0.6643 µs floor: the KV bytes per launch are only 0.5243 MB, so this is the fixed launch, prologue and tail of the kernel, not a bandwidth problem (7.3997 µs over).
  - mechanism: the FP8 KV cache (0.5243 MB at verify 1 sliding) is staged through smem and dequantized to BF16 for the FA3-style MMA; ncu books 6.557% barrier_wait and 74.863% unattributed at verify 1 sliding.
  - falsifier: kernel-removed arm: drop the attn launch from the graph at verify 1 sliding; if the excess is this kernel's own fixed cost the shape total should fall by about 7.3997 µs, and if it falls by less the time merely moves to the neighbouring slots.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 8.064 us against the supplied achievable floor 0.6643 us. Hypothesis: cache/page-index setup, split scheduling, cooperative merge and epilogue dominate the small sliding workload; the cited row alone does not separate those costs from paged-load latency. The phase shares do not prove the causal split.
  - mechanism: The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Use a causal stamps arm separating setup, key traversal and cooperative finalization, paired with a diagnostic merge-ablation arm preserving the key loads and attention arithmetic. If setup/merge causes the excess, the diagnostic interval should approach the supplied floor 0.6643 us rather than remain near 8.064 us. A bytes-only control that retains similar latency would instead implicate paged-load startup. Require a lower whole replay, not shifted overlap.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 7.3997 (claimed), rule_risk none
  - why_lost: Kernel per shape: v1s 8.064 us vs floor 0.1092 us (ratio 73.8281). Hypothesis: on sliding layers the KV bytes are tiny and the kernel is latency-bound (launch, split partial merge, serial walk of the window per CTA); on the full layer at batch 32 the extra time over the stream floor is split/merge overhead and tail effects across the grid.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth.
  - falsifier: bytes-only arm (same KV loads, no softmax/MMA/merge): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 9: SHAPE kernel/attn/- [batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The gap is consistent with exposed KV/dequantization and synchronization work, but a streaming floor alone cannot identify the controlling critical path.
  - mechanism: Attention reads FP8 K/V, dequantizes, and performs score/value math over every required key; full-context decode has substantial KV traffic, whereas short sliding shapes can expose fixed and dependency overhead.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 5.6682 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `tile_occupancy`, confidence `medium`, est_us 5.6682 (claimed), rule_risk none
  - why_lost: 10.128 µs at decode 32 sliding against a 4.4598 µs floor: the KV bytes per launch are only 15.5189 MB, so this is the fixed launch, prologue and tail of the kernel, not a bandwidth problem (5.6682 µs over).
  - mechanism: the FP8 KV cache (15.5189 MB at decode 32 sliding) is staged through smem and dequantized to BF16 for the FA3-style MMA; ncu books 3.915% barrier_wait and 67.196% unattributed at decode 32 sliding, plus 15.661% in the dequant.
  - falsifier: kernel-removed arm: drop the attn launch from the graph at decode 32 sliding; if the excess is this kernel's own fixed cost the shape total should fall by about 5.6682 µs, and if it falls by less the time merely moves to the neighbouring slots.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 10.128 us against the supplied achievable floor 4.4598 us. Hypothesis: cache/page-index setup, split scheduling, cooperative merge and epilogue dominate the small sliding workload; the cited row alone does not separate those costs from paged-load latency. The phase shares do not prove the causal split.
  - mechanism: The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Use a causal stamps arm separating setup, key traversal and cooperative finalization, paired with a diagnostic merge-ablation arm preserving the key loads and attention arithmetic. If setup/merge causes the excess, the diagnostic interval should approach the supplied floor 4.4598 us rather than remain near 10.128 us. A bytes-only control that retains similar latency would instead implicate paged-load startup. Require a lower whole replay, not shifted overlap.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 5.6682 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32s 10.128 us vs floor 3.2331 us (ratio 3.1326). Hypothesis: on sliding layers the KV bytes are tiny and the kernel is latency-bound (launch, split partial merge, serial walk of the window per CTA); on the full layer at batch 32 the extra time over the stream floor is split/merge overhead and tail effects across the grid.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth.
  - falsifier: bytes-only arm (same KV loads, no softmax/MMA/merge): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 10: SHAPE kernel/attn/- [batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The gap is consistent with exposed KV/dequantization and synchronization work, but a streaming floor alone cannot identify the controlling critical path.
  - mechanism: Attention reads FP8 K/V, dequantizes, and performs score/value math over every required key; full-context decode has substantial KV traffic, whereas short sliding shapes can expose fixed and dependency overhead.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 5.2527 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `tile_occupancy`, confidence `medium`, est_us 5.2527 (claimed), rule_risk none
  - why_lost: 7.84 µs at decode 16 sliding against a 2.5873 µs floor: the KV bytes per launch are only 7.7595 MB, so this is the fixed launch, prologue and tail of the kernel, not a bandwidth problem (5.2527 µs over).
  - mechanism: the FP8 KV cache (7.7595 MB at decode 16 sliding) is staged through smem and dequantized to BF16 for the FA3-style MMA; ncu books 7.487% barrier_wait and 77.03% unattributed at decode 16 sliding, plus 6.472% in the dequant.
  - falsifier: kernel-removed arm: drop the attn launch from the graph at decode 16 sliding; if the excess is this kernel's own fixed cost the shape total should fall by about 5.2527 µs, and if it falls by less the time merely moves to the neighbouring slots.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 7.84 us against the supplied achievable floor 2.5873 us. Hypothesis: cache/page-index setup, split scheduling, cooperative merge and epilogue dominate the small sliding workload; the cited row alone does not separate those costs from paged-load latency. The phase shares do not prove the causal split.
  - mechanism: The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Use a causal stamps arm separating setup, key traversal and cooperative finalization, paired with a diagnostic merge-ablation arm preserving the key loads and attention arithmetic. If setup/merge causes the excess, the diagnostic interval should approach the supplied floor 2.5873 us rather than remain near 7.84 us. A bytes-only control that retains similar latency would instead implicate paged-load startup. Require a lower whole replay, not shifted overlap.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 5.2527 (claimed), rule_risk none
  - why_lost: Kernel per shape: d16s 7.84 us vs floor 1.6166 us (ratio 4.8498). Hypothesis: on sliding layers the KV bytes are tiny and the kernel is latency-bound (launch, split partial merge, serial walk of the window per CTA); on the full layer at batch 32 the extra time over the stream floor is split/merge overhead and tail effects across the grid.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth.
  - falsifier: bytes-only arm (same KV loads, no softmax/MMA/merge): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 11: SHAPE kernel/attn/- [batch=1 ctx=80000 layer=sliding load=decode 1]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=overlap_hide, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=fuse_fewer_launches)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The gap is consistent with exposed KV/dequantization and synchronization work, but a streaming floor alone cannot identify the controlling critical path.
  - mechanism: Attention reads FP8 K/V, dequantizes, and performs score/value math over every required key; full-context decode has substantial KV traffic, whereas short sliding shapes can expose fixed and dependency overhead.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 4.3277 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `tile_occupancy`, confidence `medium`, est_us 4.3277 (claimed), rule_risk none
  - why_lost: 4.992 µs at decode 1 sliding against a 0.6643 µs floor: the KV bytes per launch are only 0.5243 MB, so this is the fixed launch, prologue and tail of the kernel, not a bandwidth problem (4.3277 µs over).
  - mechanism: the FP8 KV cache (0.5243 MB at decode 1 sliding) is staged through smem and dequantized to BF16 for the FA3-style MMA; ncu books 15.888% barrier_wait and 55.14% unattributed at decode 1 sliding.
  - falsifier: kernel-removed arm: drop the attn launch from the graph at decode 1 sliding; if the excess is this kernel's own fixed cost the shape total should fall by about 4.3277 µs, and if it falls by less the time merely moves to the neighbouring slots.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.992 us against the supplied achievable floor 0.6643 us. Hypothesis: cache/page-index setup, split scheduling, cooperative merge and epilogue dominate the small sliding workload; the cited row alone does not separate those costs from paged-load latency. The phase shares do not prove the causal split.
  - mechanism: The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Use a causal stamps arm separating setup, key traversal and cooperative finalization, paired with a diagnostic merge-ablation arm preserving the key loads and attention arithmetic. If setup/merge causes the excess, the diagnostic interval should approach the supplied floor 0.6643 us rather than remain near 4.992 us. A bytes-only control that retains similar latency would instead implicate paged-load startup. Require a lower whole replay, not shifted overlap.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 4.3277 (claimed), rule_risk none
  - why_lost: Kernel per shape: d1s 4.992 us vs floor 0.1092 us (ratio 45.7031). Hypothesis: on sliding layers the KV bytes are tiny and the kernel is latency-bound (launch, split partial merge, serial walk of the window per CTA); on the full layer at batch 32 the extra time over the stream floor is split/merge overhead and tail effects across the grid.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth.
  - falsifier: bytes-only arm (same KV loads, no softmax/MMA/merge): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 12: GROUP kernel/glue/- [(all shapes)]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 36.6744 us summed across the represented shapes. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 36.6744 (claimed), rule_risk none
  - why_lost: 13.248 µs against a 0.6554 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (12.5926 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 1.0486 MB apiece; at decode 32 full the role moves 13.248 µs, 20.2148 times its 0.6554 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 32 full slot should fall by about 13.248 µs, and it is false if it only falls by the 0.6554 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.96 us against the supplied achievable floor 0.7707 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.7707 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 36.6744 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 13.248 us vs floor 0.6554 us (ratio 20.2148); d32s 13.104 us vs floor 0.6554 us (ratio 19.9951); d16s 8.976 us vs floor 0.3277 us (ratio 27.3926); v1s 4.96 us vs floor 0.1638 us (ratio 30.2734); d1s 4.4 us vs floor 0.0205 us (ratio 214.8438). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 13: SHAPE kernel/glue/- [batch=1 ctx=80000 layer=sliding load=decode 1]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 3.924 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.924 (claimed), rule_risk none
  - why_lost: 4.4 µs against a 0.0205 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (4.3795 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 0.0983 MB apiece; at decode 1 sliding the role moves 4.4 µs, 214.8438 times its 0.0205 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 1 sliding slot should fall by about 4.4 µs, and it is false if it only falls by the 0.0205 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.4 us against the supplied achievable floor 0.476 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.476 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.924 (claimed), rule_risk none
  - why_lost: Kernel per shape: d1s 4.4 us vs floor 0.0205 us (ratio 214.8438). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 14: SHAPE kernel/glue/- [batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 3.8651 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.8651 (claimed), rule_risk none
  - why_lost: 4.736 µs against a 0.2185 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (4.5175 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 1.0486 MB apiece; at decode 32 sliding the role moves 4.736 µs, 21.6797 times its 0.2185 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 32 sliding slot should fall by about 4.736 µs, and it is false if it only falls by the 0.2185 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.736 us against the supplied achievable floor 0.8709 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.8709 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.8651 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32s 4.736 us vs floor 0.2185 us (ratio 21.6797). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 15: SHAPE kernel/glue/- [batch=32 ctx=80000 layer=full load=decode 32 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 3.8651 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.8651 (claimed), rule_risk none
  - why_lost: 4.736 µs against a 0.2185 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (4.5175 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 1.0486 MB apiece; at decode 32 full the role moves 4.736 µs, 21.6797 times its 0.2185 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 32 full slot should fall by about 4.736 µs, and it is false if it only falls by the 0.2185 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.736 us against the supplied achievable floor 0.8709 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.8709 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.8651 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 4.736 us vs floor 0.2185 us (ratio 21.6797). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 16: SHAPE kernel/glue/- [batch=32 ctx=80000 layer=full load=decode 32 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 3.6891 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.6891 (claimed), rule_risk none
  - why_lost: 4.56 µs against a 0.2185 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (4.3415 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 1.0486 MB apiece; at decode 32 full the role moves 4.56 µs, 20.874 times its 0.2185 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 32 full slot should fall by about 4.56 µs, and it is false if it only falls by the 0.2185 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.56 us against the supplied achievable floor 0.8709 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.8709 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.6891 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 4.56 us vs floor 0.2185 us (ratio 20.874). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 17: SHAPE kernel/glue/- [batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 3.6411 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.6411 (claimed), rule_risk none
  - why_lost: 4.512 µs against a 0.2185 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (4.2935 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 1.0486 MB apiece; at decode 32 sliding the role moves 4.512 µs, 20.6543 times its 0.2185 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 32 sliding slot should fall by about 4.512 µs, and it is false if it only falls by the 0.2185 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.512 us against the supplied achievable floor 0.8709 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.8709 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.6411 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32s 4.512 us vs floor 0.2185 us (ratio 20.6543). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 18: SHAPE kernel/glue/- [batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The kernels sit above their launch/byte floors; small-kernel fixed work and PDL credit shifts are candidates, not measured causes of reclaimable latency.
  - mechanism: The boundary and route-split kernels move activations and routing metadata between major stages; their small measured times make launch, dependency, indexing, and signaling overhead potentially important beside payload traffic.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 3.6293 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.6293 (claimed), rule_risk none
  - why_lost: 4.4 µs against a 0.1638 µs bytes floor with a 0.476 µs latency floor per launch: the boundaries are full kernel launches over tensors that fit in L2, so launch, prologue and tail dominate and the data movement is irrelevant (4.2362 µs over the nominal floor).
  - mechanism: glue is the boundary kernels (_boundary1, _boundary2, _route_split): each repacks one activation tensor between the moe and attention layouts, 0.7864 MB apiece; at decode 16 sliding the role moves 4.4 µs, 26.8555 times its 0.1638 µs bytes floor.
  - falsifier: kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 16 sliding slot should fall by about 4.4 µs, and it is false if it only falls by the 0.1638 µs of bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.4 us against the supplied achievable floor 0.7707 us. Hypothesis: tiny per-token grids, full-row reductions, gate evaluation and separate launches create startup/serialization cost rather than bandwidth saturation; sampled ALU or shared-load shares do not prove an independent latency.
  - mechanism: Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. If launch/reduction overhead is causal, the attributed boundary interval should move toward its supplied floor 0.7707 us and complete replay time should fall; a boundary-only drop with unchanged replay rejects a standalone saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 3.6293 (claimed), rule_risk none
  - why_lost: Kernel per shape: d16s 4.4 us vs floor 0.1638 us (ratio 26.8555). Hypothesis: these are fixed-latency kernels (launch, PDL wait, a dependent read-reduce-write chain on activations) whose cost has nothing to do with bytes; each one adds a few microseconds of chain latency.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny.
  - falsifier: kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 19: GROUP phase/moe/work (median wait return -> last CTA end) [(all shapes)]

why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The achievable-floor gap is consistent with dequantization, synchronization, and memory-latency overhead beyond compulsory expert-byte movement, but no causal arm apportions that gap.
  - mechanism: In-graph globaltimer stamps measure the post-wait work interval including its tail; the achievable-floor gap inside that interval remains descriptive until a causal arm isolates it.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 7.7499 us summed across the represented shapes. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `measured`, needed `cuttable`, cut_kind `overlap_hide`, confidence `high`, est_us 7.7499 (claimed), rule_risk none
  - why_lost: at decode 1 sliding the work phase is 20.992 µs against a 11.7965 µs phase floor; above the achievable band it is 7.0636 µs over, so the conversion and MMA loop runs longer than the weight stream and the loss is inside the CTA, not in a wait.
  - mechanism: stamps: entry -> griddepcontrol.wait returned is the PDL wait, wait return -> last CTA end is the work; the phase floor is the kernel floor x the phase share, and this row is the work half.
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 20.992 us against the supplied achievable floor 13.9284 us. Hypothesis: conversion dependency chains, uneven routed jobs and grid publication/finalization leave exposed overhead beyond mandatory weight transport. The floor uses actual routing for the sampled input; its excess over the implied SOL basis is not removable work. Sampling does not separate these causes. Only the sampled small-token stamped shapes are represented; the verify work member approaches its floor while the decode member retains excess.
  - mechanism: The stamped work window extends from the median CTA wait-return timestamp to the last CTA end and includes the tail; it is a separate pass, not an additive slice of the nsys-exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the excess, eliminating that work diagnostically should reduce the measured interval toward 13.9284 us; if it remains near 20.992 us, transport or launch behavior explains more. Then verify any correct scheduling change on the complete replay.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 7.7499 (claimed), rule_risk none
  - why_lost: Stamped work phase per shape: v1s 46.848 us vs floor 41.2877 us (ratio 1.1347); d1s 20.992 us vs floor 11.7965 us (ratio 1.7795). Hypothesis: with few tokens per expert the job pool keeps too few weight bytes in flight (prologue: routing count after the wait, ring fill, dependent expert stages), so the kernel runs below stream bandwidth; at larger batch per-expert tile shapes and the dequant/MMA path may set the pace instead of HBM.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the stamped 'work (median wait return -> last CTA end)' phase.
  - falsifier: bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 20: SHAPE phase/moe/work (median wait return -> last CTA end) [batch=1 ctx=80000 layer=sliding load=decode 1]

why_kind differs (kimi=untested_hypothesis, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=tile_occupancy, kernellab=overlap_hide)

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The achievable-floor gap is consistent with dequantization, synchronization, and memory-latency overhead beyond compulsory expert-byte movement, but no causal arm apportions that gap.
  - mechanism: In-graph globaltimer stamps measure the post-wait work interval including its tail; the achievable-floor gap inside that interval remains descriptive until a causal arm isolates it.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 7.0636 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `measured`, needed `cuttable`, cut_kind `overlap_hide`, confidence `high`, est_us 7.0636 (claimed), rule_risk none
  - why_lost: at decode 1 sliding the work phase is 20.992 µs against a 11.7965 µs phase floor; above the achievable band it is 7.0636 µs over, so the conversion and MMA loop runs longer than the weight stream and the loss is inside the CTA, not in a wait.
  - mechanism: stamps: entry -> griddepcontrol.wait returned is the PDL wait, wait return -> last CTA end is the work; the phase floor is the kernel floor x the phase share, and this row is the work half.
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 20.992 us against the supplied achievable floor 13.9284 us. Hypothesis: conversion dependency chains, uneven routed jobs and grid publication/finalization leave exposed overhead beyond mandatory weight transport. The floor uses actual routing for the sampled input; its excess over the implied SOL basis is not removable work. Sampling does not separate these causes.
  - mechanism: The stamped work window extends from the median CTA wait-return timestamp to the last CTA end and includes the tail; it is a separate pass, not an additive slice of the nsys-exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the excess, eliminating that work diagnostically should reduce the measured interval toward 13.9284 us; if it remains near 20.992 us, transport or launch behavior explains more. Then verify any correct scheduling change on the complete replay.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us 7.0636 (claimed), rule_risk none
  - why_lost: Stamped work phase per shape: d1s 20.992 us vs floor 11.7965 us (ratio 1.7795). Hypothesis: with few tokens per expert the job pool keeps too few weight bytes in flight (prologue: routing count after the wait, ring fill, dependent expert stages), so the kernel runs below stream bandwidth; at larger batch per-expert tile shapes and the dequant/MMA path may set the pace instead of HBM.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the stamped 'work (median wait return -> last CTA end)' phase.
  - falsifier: bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 21: GROUP phase/o/PDL wait (median CTA: entry -> griddepcontrol.wait returned) [(all shapes)]

why_kind differs (kimi=measured, deepseek=measured, codex=measured, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=needed, codex=needed, kernellab=unknown); cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide)

- **kimi**: why_kind `measured`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A dependency wait is directly measured before kernel work; scheduling exposes predecessor latency rather than payload-byte or arithmetic throughput.
  - mechanism: In-graph globaltimer stamps directly measure entry-to-dependency-wait-return time before useful work; predecessor overlap can hide this interval, so its duration is not an equal graph saving.
  - falsifier: (none)
- **deepseek**: why_kind `measured`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: the phase is 3.104 µs at verify 1 sliding against a 0 µs phase floor (the phase moves no weights): it is the predecessor's tail arriving here, and the stamps note calls it time moved, not removable on its own.
  - mechanism: griddepcontrol.wait samples: the CTAs are resident early (PDL) and spin until the predecessor's grid dependency clears; the wait covers the tail of the previous kernel.
  - falsifier: (none)
- **codex**: why_kind `measured`, needed `needed`, cut_kind `overlap_hide`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The largest cited entry-to-return interval is 3.104 us. The stamps locate delay before dependent work, but do not isolate the wait primitive or prove that deleting it would shorten the replay.
  - mechanism: The stamp interval runs from median CTA entry to return from GDC wait; it includes prologue, barrier initialization and independent weight prefetch, not just the wait instruction.
  - falsifier: (none)
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Stamped median wait per shape: d16s 2.144 us; v1s 3.104 us; d1s 2.096 us. Under programmatic dependent launch this window overlaps the previous kernel's tail, so it is not obviously additive wall time; the table's zero floor is a ceiling on the gain, not an estimate.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the stamped PDL wait: time from CTA entry until griddepcontrol.wait returns.
  - falsifier: Kernel-removed arm of the previous kernel (or an arm that issues launch_dependents earlier in it): if the layer time drops by less than 0.3 us while this wait shrinks, the wait was overlap, not lost time.

### row 22: GROUP phase/moe/PDL wait (median CTA: entry -> griddepcontrol.wait returned) [(all shapes)]

why_kind differs (kimi=measured, deepseek=measured, codex=measured, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=needed, codex=needed, kernellab=unknown); cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide)

- **kimi**: why_kind `measured`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A dependency wait is directly measured before kernel work; scheduling exposes predecessor latency rather than payload-byte or arithmetic throughput.
  - mechanism: In-graph globaltimer stamps directly measure entry-to-dependency-wait-return time before useful work; predecessor overlap can hide this interval, so its duration is not an equal graph saving.
  - falsifier: (none)
- **deepseek**: why_kind `measured`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: the phase is 2.368 µs at verify 1 sliding against a 0 µs phase floor (the phase moves no weights): it is the predecessor's tail arriving here, and the stamps note calls it time moved, not removable on its own.
  - mechanism: griddepcontrol.wait samples: the CTAs are resident early (PDL) and spin until the predecessor's grid dependency clears; the wait covers the tail of the previous kernel.
  - falsifier: (none)
- **codex**: why_kind `measured`, needed `needed`, cut_kind `overlap_hide`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The largest cited entry-to-return interval is 2.368 us. The stamps locate delay before dependent work, but do not isolate the wait primitive or prove that deleting it would shorten the replay.
  - mechanism: The stamp interval runs from median CTA entry to return from GDC wait; it includes prologue, barrier initialization and independent weight prefetch, not just the wait instruction.
  - falsifier: (none)
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Stamped median wait per shape: v1s 2.368 us; d1s 2.272 us. Under programmatic dependent launch this window overlaps the previous kernel's tail, so it is not obviously additive wall time; the table's zero floor is a ceiling on the gain, not an estimate.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the stamped PDL wait: time from CTA entry until griddepcontrol.wait returns.
  - falsifier: Kernel-removed arm of the previous kernel (or an arm that issues launch_dependents earlier in it): if the layer time drops by less than 0.3 us while this wait shrinks, the wait was overlap, not lost time.

### row 23: GROUP phase/pooler/PDL wait (median CTA: entry -> griddepcontrol.wait returned) [(all shapes)]

why_kind differs (kimi=measured, deepseek=measured, codex=measured, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=needed, codex=needed, kernellab=unknown); cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide)

- **kimi**: why_kind `measured`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A dependency wait is directly measured before kernel work; scheduling exposes predecessor latency rather than payload-byte or arithmetic throughput.
  - mechanism: In-graph globaltimer stamps directly measure entry-to-dependency-wait-return time before useful work; predecessor overlap can hide this interval, so its duration is not an equal graph saving.
  - falsifier: (none)
- **deepseek**: why_kind `measured`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: the phase is 2.032 µs at decode 16 sliding against a 0 µs phase floor (the phase moves no weights): it is the predecessor's tail arriving here, and the stamps note calls it time moved, not removable on its own.
  - mechanism: griddepcontrol.wait samples: the CTAs are resident early (PDL) and spin until the predecessor's grid dependency clears; the wait covers the tail of the previous kernel.
  - falsifier: (none)
- **codex**: why_kind `measured`, needed `needed`, cut_kind `overlap_hide`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The largest cited entry-to-return interval is 2.032 us. The stamps locate delay before dependent work, but do not isolate the wait primitive or prove that deleting it would shorten the replay.
  - mechanism: The stamp interval runs from median CTA entry to return from GDC wait; it includes prologue, barrier initialization and independent weight prefetch, not just the wait instruction.
  - falsifier: (none)
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Stamped median wait per shape: d16s 2.032 us; v1s 1.248 us; d1s 1.216 us. Under programmatic dependent launch this window overlaps the previous kernel's tail, so it is not obviously additive wall time; the table's zero floor is a ceiling on the gain, not an estimate.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the stamped PDL wait: time from CTA entry until griddepcontrol.wait returns.
  - falsifier: Kernel-removed arm of the previous kernel (or an arm that issues launch_dependents earlier in it): if the layer time drops by less than 0.3 us while this wait shrinks, the wait was overlap, not lost time.

### row 24: GROUP kernel/qkv/- [(all shapes)]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_bytes, deepseek=tile_occupancy, codex=tile_occupancy, kernellab=overlap_hide); confidence low: kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The floor gap may contain noncompulsory traffic, dequantization, and tile/dependency overhead; the table does not isolate their contributions.
  - mechanism: The QKV projection streams packed weights, dequantizes, and performs GEMM/epilogue work; tile scheduling and memory latency can leave time above the compulsory byte floor.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 4.4569 us summed across the represented shapes. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `tile_occupancy`, confidence `medium`, est_us 4.4569 (claimed), rule_risk none
  - why_lost: where stamps cover the kernel its work phase is already at the floor (8.192 µs of work against a 7.8643 µs floor at decode 1), so the 1.7138 µs excess at decode 32 full is the skinny GEMM's prologue, epilogue and tail rather than the weight stream.
  - mechanism: the fused QKV GEMM streams 37.7487 MB of weights at decode 32 full; 11.36 µs against a 7.8643 µs nominal and 9.6462 µs achievable floor, with ncu 22.6% dequant / 21.077% barrier_wait / 8.314% MMA.
  - falsifier: stamps arm on the qkv kernel at decode 32 full with the work phase bracketed: if the excess is prologue and tail the work phase should stamp under 9.6462 µs and the gap should sit in the entry/exit brackets; if work stamps at 11.36 µs the GEMM itself is off its stream floor.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 11.36 us against the supplied achievable floor 9.6462 us. Hypothesis: larger token tiles expose tensor issue/reduction or ring scheduling beyond the lossless weight stream; the smaller members approach the floor and do not establish the same opportunity.
  - mechanism: Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run bytes-only and compute-only causal arms with the same tile grid, plus stamps for startup/main-loop/tail. If arithmetic or ring scheduling causes the excess, removing it diagnostically should move the representative interval toward 9.6462 us rather than leave it near 11.36 us; then verify the legal tile change under graph replay.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `low`, est_us 4.4569 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 11.36 us vs floor 7.8643 us (ratio 1.4445); d32s 11.312 us vs floor 7.8643 us (ratio 1.4384); d16s 10.256 us vs floor 7.8643 us (ratio 1.3041); v1s 9.936 us vs floor 7.8643 us (ratio 1.2634); d1s 9.824 us vs floor 7.8643 us (ratio 1.2492). Hypothesis: the gap is prologue / PDL wait / epilogue latency on a small skinny GEMM rather than weight streaming.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth.
  - falsifier: bytes-only arm of the kernel: if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 25: GROUP kernel/router/- [(all shapes)]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_bytes, deepseek=fuse_fewer_launches, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The floor gap may contain routing arithmetic, weight-stream inefficiency, and small-kernel overhead; no causal arm separates them.
  - mechanism: The separate router GEMM reads router weights and computes scores; the floor assumes the permitted BF16 hi/lo representation with FP32 accumulation.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 4.3053 us summed across the represented shapes. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 4.3053 (claimed), rule_risk none
  - why_lost: 2.1606 µs over a 2.7514 µs floor on a shape where the GEMM is one tile wide: the kernel pays a full launch, prologue and epilogue for 8.3886 MB, and the ncu samples show a third in 'other' code rather than in MMA.
  - mechanism: the router GEMM (8.3886 MB of weights, one skinny tile) runs 4.912 µs at decode 32 full against a 2.7514 µs achievable floor; ncu books 29.57% barrier_wait, 26.882% MMA and 32.527% unattributed.
  - falsifier: kernel-removed arm: compute the router in the pooler epilogue and drop the launch; if launch and tail are the cost the decode 32 full slot should fall by about 2.1606 µs, and it is false if the pooler grows by the same 2.1606 µs.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 4.912 us against the supplied achievable floor 2.7514 us. Hypothesis: small output-grid utilization and hi/lo operand staging/reduction impose fixed overhead beyond router bytes; no causal arm isolates it.
  - mechanism: A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Use a kernel-removed causal arm with the exact router math and logits produced in a fused pooler launch, plus a bytes-only control of the separate router. If separate-node overhead causes the gap, the separate interval 4.912 us should collapse toward the transport floor 2.7514 us without an equal pooler/selection increase. Require a lower complete replay time.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us 4.3053 (claimed), rule_risk none
  - why_lost: Kernel per shape: d32f 4.912 us vs floor 1.7476 us (ratio 2.8107); d32s 4.896 us vs floor 1.7476 us (ratio 2.8015). Hypothesis: a tiny GEMM that cannot fill the GPU; its time is launch plus latency, not bytes.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes.
  - falsifier: kernel-removed arm (router folded into the pooler as at the other shapes): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 26: GROUP phase/unpooler/PDL wait (median CTA: entry -> griddepcontrol.wait returned) [(all shapes)]

why_kind differs (kimi=measured, deepseek=measured, codex=measured, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=needed, codex=needed, kernellab=unknown); cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide)

- **kimi**: why_kind `measured`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A dependency wait is directly measured before kernel work; scheduling exposes predecessor latency rather than payload-byte or arithmetic throughput.
  - mechanism: In-graph globaltimer stamps directly measure entry-to-dependency-wait-return time before useful work; predecessor overlap can hide this interval, so its duration is not an equal graph saving.
  - falsifier: (none)
- **deepseek**: why_kind `measured`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: the phase is 1.136 µs at decode 16 sliding against a 0 µs phase floor (the phase moves no weights): it is the predecessor's tail arriving here, and the stamps note calls it time moved, not removable on its own.
  - mechanism: griddepcontrol.wait samples: the CTAs are resident early (PDL) and spin until the predecessor's grid dependency clears; the wait covers the tail of the previous kernel.
  - falsifier: (none)
- **codex**: why_kind `measured`, needed `needed`, cut_kind `overlap_hide`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The largest cited entry-to-return interval is 1.136 us. The stamps locate delay before dependent work, but do not isolate the wait primitive or prove that deleting it would shorten the replay.
  - mechanism: The stamp interval runs from median CTA entry to return from GDC wait; it includes prologue, barrier initialization and independent weight prefetch, not just the wait instruction.
  - falsifier: (none)
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Stamped median wait per shape: d16s 1.136 us; v1s 0.96 us; d1s 0.96 us. Under programmatic dependent launch this window overlaps the previous kernel's tail, so it is not obviously additive wall time; the table's zero floor is a ceiling on the gain, not an estimate.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the stamped PDL wait: time from CTA entry until griddepcontrol.wait returns.
  - falsifier: Kernel-removed arm of the previous kernel (or an arm that issues launch_dependents earlier in it): if the layer time drops by less than 0.3 us while this wait shrinks, the wait was overlap, not lost time.

### row 27: GROUP phase/qkv/PDL wait (median CTA: entry -> griddepcontrol.wait returned) [(all shapes)]

why_kind differs (kimi=measured, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); needed differs (kimi=cuttable, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide)

- **kimi**: why_kind `measured`, needed `cuttable`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A dependency wait is directly measured before kernel work; scheduling exposes predecessor latency rather than payload-byte or arithmetic throughput.
  - mechanism: In-graph globaltimer stamps directly measure entry-to-dependency-wait-return time before useful work; predecessor overlap can hide this interval, so its duration is not an equal graph saving.
  - falsifier: (none)
- **deepseek**: why_kind `measured`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: the phase is 0.896 µs at decode 16 sliding against a 0 µs phase floor (the phase moves no weights): it is the predecessor's tail arriving here, and the stamps note calls it time moved, not removable on its own.
  - mechanism: griddepcontrol.wait samples: the CTAs are resident early (PDL) and spin until the predecessor's grid dependency clears; the wait covers the tail of the previous kernel.
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The largest cited entry-to-return interval is 0.896 us. The stamps locate delay before dependent work, but do not isolate the wait primitive or prove that deleting it would shorten the replay. This projection is first in the traced layer replay; no prior layer producer in that replay explains the interval. Prologue/setup, rather than dependency waiting, is the hypothesis.
  - mechanism: The stamp interval runs from median CTA entry to return from GDC wait; it includes prologue, barrier initialization and independent weight prefetch, not just the wait instruction.
  - falsifier: Use a causal stamps arm immediately before and after GDC wait and a dependency-satisfied barrier-removed control for the first node, with graph input ordering preserved. If setup dominates, the entry-to-return interval should remain near 0.896 us despite removing the wait, while the immediate wait interval is much smaller.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Stamped median wait per shape: d16s 0.896 us; v1s 0.896 us; d1s 0.896 us. Under programmatic dependent launch this window overlaps the previous kernel's tail, so it is not obviously additive wall time; the table's zero floor is a ceiling on the gain, not an estimate.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the stamped PDL wait: time from CTA entry until griddepcontrol.wait returns.
  - falsifier: Kernel-removed arm of the previous kernel (or an arm that issues launch_dependents earlier in it): if the layer time drops by less than 0.3 us while this wait shrinks, the wait was overlap, not lost time.

### row 28: GROUP kernel/unpooler/- [(all shapes)]

why_kind differs (kimi=at_floor, deepseek=untested_hypothesis, codex=untested_hypothesis, kernellab=at_floor); needed differs (kimi=needed, deepseek=cuttable, codex=needed, kernellab=needed); cut_kind differs (kimi=none, deepseek=fuse_fewer_launches, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: At the group median, this row is at the frozen achievable floor; above-floor member shapes remain separate evidence and are not declared optimal.
  - mechanism: The unpooler reads the routed expert outputs and writes the combined activation stream; payload streaming, layout, and launch/dependency overhead share the measured time.
  - falsifier: (none)
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 2.0013 (claimed), rule_risk none
  - why_lost: 3.92 µs at decode 1 sliding against a 2.7514 µs floor (1.1686 µs over): at the one-request shapes the GEMM reads 8.3886 MB for a single-row output, so the per-CTA prologue and epilogue are a larger share than at decode 32; the excess is the fixed part, not the stream.
  - mechanism: the unpooler GEMM streams 8.3886 MB of weights at decode 1 sliding; 3.92 µs against a 1.7476 µs nominal and 2.7514 µs achievable floor.
  - falsifier: kernel-removed arm: fold the unpooler into the _boundary2 repack that follows it; if the fixed cost is in the launch and epilogue the decode 1 sliding slot should fall by about 1.1686 µs, and it is false if the fused kernel grows by the same 1.1686 µs.
- **codex**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The supplied achievable comparison cannot be interpreted as a uniform projection-role verdict. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Add causal stamps carrying matrix-dimension/call-site tags without changing dispatch. If the identity diagnosis holds, the raw node currently labeled unpooler, whose rule-A interval is 14.432 us, will be identified as the source pooler. A tag confirming the current label rejects this diagnosis; do not infer a speedup from relabeling.
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32f 14.432 us vs floor 13.981 us (ratio 1.0323); d32s 14.416 us vs floor 13.981 us (ratio 1.0311); d16s 13.568 us vs floor 13.981 us (ratio 0.9705); v1s 3.584 us vs floor 1.7476 us (ratio 2.0508); d1s 3.92 us vs floor 1.7476 us (ratio 2.243). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes.
  - falsifier: (none)

### row 29: SHAPE kernel/unpooler/- [batch=1 ctx=80000 layer=sliding load=decode 1]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=cuttable); cut_kind differs (kimi=fewer_bytes, deepseek=fuse_fewer_launches, codex=overlap_hide, kernellab=overlap_hide); confidence low: kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The deviation may come from layout, excess activation traffic, or exposed launch/dependency work rather than compulsory payload bytes.
  - mechanism: The unpooler reads the routed expert outputs and writes the combined activation stream; payload streaming, layout, and launch/dependency overhead share the measured time.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 1.1686 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 1.1686 (claimed), rule_risk none
  - why_lost: 3.92 µs at decode 1 sliding against a 2.7514 µs floor (1.1686 µs over): at the one-request shapes the GEMM reads 8.3886 MB for a single-row output, so the per-CTA prologue and epilogue are a larger share than at decode 32; the excess is the fixed part, not the stream.
  - mechanism: the unpooler GEMM streams 8.3886 MB of weights at decode 1 sliding; 3.92 µs against a 1.7476 µs nominal and 2.7514 µs achievable floor.
  - falsifier: kernel-removed arm: fold the unpooler into the _boundary2 repack that follows it; if the fixed cost is in the launch and epilogue the decode 1 sliding slot should fall by about 1.1686 µs, and it is false if the fused kernel grows by the same 1.1686 µs.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 3.92 us against the supplied achievable floor 2.7514 us. Hypothesis: sliced small-token launches expose startup/consumer wait or short-stream scheduling rather than the same limit as larger projections; no causal removal distinguishes them.
  - mechanism: The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Use a dependency-satisfied bytes-only causal arm and stamps immediately around the predecessor wait. If startup/short-stream scheduling is causal, the small projection should move toward 2.7514 us; unchanged time near 3.92 us rejects that explanation. Require a lower whole replay rather than moving delay into the preceding expert node.
- **kernellab**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `overlap_hide`, confidence `low`, est_us 1.1686 (claimed), rule_risk none
  - why_lost: Kernel per shape: d1s 3.92 us vs floor 1.7476 us (ratio 2.243). Hypothesis: the gap is prologue / PDL wait / epilogue latency on a small skinny GEMM rather than weight streaming.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes.
  - falsifier: bytes-only arm of the kernel: if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 30: SHAPE kernel/unpooler/- [batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8]

needed differs (kimi=cuttable, deepseek=cuttable, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=fuse_fewer_launches, codex=overlap_hide, kernellab=overlap_hide); confidence low: kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The deviation may come from layout, excess activation traffic, or exposed launch/dependency work rather than compulsory payload bytes.
  - mechanism: The unpooler reads the routed expert outputs and writes the combined activation stream; payload streaming, layout, and launch/dependency overhead share the measured time.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 0.8326 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fuse_fewer_launches`, confidence `medium`, est_us 0.8326 (claimed), rule_risk none
  - why_lost: 3.584 µs at verify 1 sliding against a 2.7514 µs floor (0.8326 µs over): at the one-request shapes the GEMM reads 8.3886 MB for a single-row output, so the per-CTA prologue and epilogue are a larger share than at decode 32; the excess is the fixed part, not the stream.
  - mechanism: the unpooler GEMM streams 8.3886 MB of weights at verify 1 sliding; 3.584 µs against a 1.7476 µs nominal and 2.7514 µs achievable floor.
  - falsifier: kernel-removed arm: fold the unpooler into the _boundary2 repack that follows it; if the fixed cost is in the launch and epilogue the verify 1 sliding slot should fall by about 0.8326 µs, and it is false if the fused kernel grows by the same 0.8326 µs.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 3.584 us against the supplied achievable floor 2.7514 us. Hypothesis: sliced small-token launches expose startup/consumer wait or short-stream scheduling rather than the same limit as larger projections; no causal removal distinguishes them.
  - mechanism: The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Use a dependency-satisfied bytes-only causal arm and stamps immediately around the predecessor wait. If startup/short-stream scheduling is causal, the small projection should move toward 2.7514 us; unchanged time near 3.584 us rejects that explanation. Require a lower whole replay rather than moving delay into the preceding expert node.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: v1s 3.584 us vs floor 1.7476 us (ratio 2.0508). Hypothesis: the gap is prologue / PDL wait / epilogue latency on a small skinny GEMM rather than weight streaming.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes.
  - falsifier: bytes-only arm of the kernel: if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 31: GROUP kernel/o/- [(all shapes)]

why_kind differs (kimi=at_floor, deepseek=untested_hypothesis, codex=at_floor, kernellab=at_floor); needed differs (kimi=needed, deepseek=unknown, codex=needed, kernellab=needed); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes); confidence low: deepseek

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: At the group median, this row is at the frozen achievable floor; above-floor member shapes remain separate evidence and are not declared optimal.
  - mechanism: The output projection reads packed weights and attention output, then performs dequantization, GEMM, and epilogue traffic; short shapes can be dominated by latency rather than peak bandwidth.
  - falsifier: (none)
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 5.28 µs at verify 1 sliding against a 4.7654 µs floor (0.5146 µs over). The window overlaps the attn tail by 2.976 µs, so part of the node time is the predecessor's work arriving through PDL; what is left is the K-tile tail of a 16.7772 MB stream.
  - mechanism: the o GEMM streams 16.7772 MB of weights at verify 1 sliding; 5.28 µs against a 3.4953 µs nominal and 4.7654 µs achievable floor.
  - falsifier: stamps arm on the o kernel at verify 1 sliding: if the excess is the attn tail the work phase should stamp near the 4.7654 µs floor and the entry wait should carry the rest; if work stamps at 5.28 µs the GEMM itself is off its floor.
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor. This GROUP judgment uses the table median; deviating members remain visible in the per-shape numeric rows and are not declared individually optimal.
  - mechanism: The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32f 4.192 us vs floor 3.4953 us (ratio 1.1993); d32s 4.736 us vs floor 3.4953 us (ratio 1.355); d16s 4.032 us vs floor 3.4953 us (ratio 1.1536); v1s 5.28 us vs floor 3.4953 us (ratio 1.5106); d1s 5.232 us vs floor 3.4953 us (ratio 1.4969). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes.
  - falsifier: (none)

### row 32: SHAPE kernel/o/- [batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8]

needed differs (kimi=cuttable, deepseek=unknown, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The deviation may come from projection scheduling, dequantization, or PDL credit assignment rather than compulsory payload traffic.
  - mechanism: The output projection reads packed weights and attention output, then performs dequantization, GEMM, and epilogue traffic; short shapes can be dominated by latency rather than peak bandwidth.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 0.5146 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 5.28 µs at verify 1 sliding against a 4.7654 µs floor (0.5146 µs over). The window overlaps the attn tail by 2.976 µs, so part of the node time is the predecessor's work arriving through PDL; what is left is the K-tile tail of a 16.7772 MB stream.
  - mechanism: the o GEMM streams 16.7772 MB of weights at verify 1 sliding; 5.28 µs against a 3.4953 µs nominal and 4.7654 µs achievable floor.
  - falsifier: stamps arm on the o kernel at verify 1 sliding: if the excess is the attn tail the work phase should stamp near the 4.7654 µs floor and the entry wait should carry the rest; if work stamps at 5.28 µs the GEMM itself is off its floor.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 5.28 us against the supplied achievable floor 4.7654 us. Hypothesis: the small-shape fused residual epilogue and cross-kernel reduction/coordination add work beyond the projection-only floor; sampled stalls and overlap credit cannot quantify its cost.
  - mechanism: The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Use a causal epilogue-ablation arm paired with a correct explicit-boundary control doing the same total math, and stamp projection versus boundary work. If fused epilogue work explains the excess, projection-only time should move toward 4.7654 us; an equal increase in pooler/boundary time rejects an end-to-end saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: v1s 5.28 us vs floor 3.4953 us (ratio 1.5106). Hypothesis: the gap is prologue / PDL wait / epilogue latency on a small skinny GEMM rather than weight streaming.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes.
  - falsifier: bytes-only arm of the kernel: if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 33: SHAPE kernel/o/- [batch=1 ctx=80000 layer=sliding load=decode 1]

needed differs (kimi=cuttable, deepseek=unknown, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `cuttable`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The deviation may come from projection scheduling, dequantization, or PDL credit assignment rather than compulsory payload traffic.
  - mechanism: The output projection reads packed weights and attention output, then performs dequantization, GEMM, and epilogue traffic; short shapes can be dominated by latency rather than peak bandwidth.
  - falsifier: Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the applicable arm should approach the achievable floor with a saving bounded by 0.4666 us on this shape. The floor gap is a ceiling, not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 5.232 µs at decode 1 sliding against a 4.7654 µs floor (0.4666 µs over). The window overlaps the attn tail by 2.592 µs, so part of the node time is the predecessor's work arriving through PDL; what is left is the K-tile tail of a 16.7772 MB stream.
  - mechanism: the o GEMM streams 16.7772 MB of weights at decode 1 sliding; 5.232 µs against a 3.4953 µs nominal and 4.7654 µs achievable floor.
  - falsifier: stamps arm on the o kernel at decode 1 sliding: if the excess is the attn tail the work phase should stamp near the 4.7654 µs floor and the entry wait should carry the rest; if work stamps at 5.232 µs the GEMM itself is off its floor.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: A representative member takes 5.232 us against the supplied achievable floor 4.7654 us. Hypothesis: the small-shape fused residual epilogue and cross-kernel reduction/coordination add work beyond the projection-only floor; sampled stalls and overlap credit cannot quantify its cost.
  - mechanism: The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Use a causal epilogue-ablation arm paired with a correct explicit-boundary control doing the same total math, and stamp projection versus boundary work. If fused epilogue work explains the excess, projection-only time should move toward 4.7654 us; an equal increase in pooler/boundary time rejects an end-to-end saving.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d1s 5.232 us vs floor 3.4953 us (ratio 1.4969). Hypothesis: the gap is prologue / PDL wait / epilogue latency on a small skinny GEMM rather than weight streaming.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes.
  - falsifier: bytes-only arm of the kernel: if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; if it is several us faster, the math/latency path is the loss.

### row 34: SHAPE kernel/o/- [batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic]

cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The output projection reads packed weights and attention output, then performs dequantization, GEMM, and epilogue traffic; short shapes can be dominated by latency rather than peak bandwidth.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 4.736 µs at decode 32 sliding sits on the measured stream arm, 4.7654 µs for the 16.7772 MB this kernel must read (achievable ratio 0.9938), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 16.7772 MB at decode 32 sliding and is measured at 4.736 µs against a 3.4953 µs nominal and 4.7654 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor.
  - mechanism: The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32s 4.736 us vs floor 3.4953 us (ratio 1.355). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes.
  - falsifier: (none)

### row 35: SHAPE kernel/o/- [batch=32 ctx=80000 layer=full load=decode 32 spread=agentic]

cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The output projection reads packed weights and attention output, then performs dequantization, GEMM, and epilogue traffic; short shapes can be dominated by latency rather than peak bandwidth.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 4.192 µs at decode 32 full sits on the measured stream arm, 4.7654 µs for the 16.7772 MB this kernel must read (achievable ratio 0.8797), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 16.7772 MB at decode 32 full and is measured at 4.192 µs against a 3.4953 µs nominal and 4.7654 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor.
  - mechanism: The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32f 4.192 us vs floor 3.4953 us (ratio 1.1993). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes.
  - falsifier: (none)

### row 36: SHAPE kernel/o/- [batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic]

cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The output projection reads packed weights and attention output, then performs dequantization, GEMM, and epilogue traffic; short shapes can be dominated by latency rather than peak bandwidth.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 4.032 µs at decode 16 sliding sits on the measured stream arm, 4.7654 µs for the 16.7772 MB this kernel must read (achievable ratio 0.8461), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 16.7772 MB at decode 16 sliding and is measured at 4.032 µs against a 3.4953 µs nominal and 4.7654 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor.
  - mechanism: The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d16s 4.032 us vs floor 3.4953 us (ratio 1.1536). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes.
  - falsifier: (none)

### row 37: GROUP phase/unpooler/work (median wait return -> last CTA end) [(all shapes)]

cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: At the group median, this row is at the frozen achievable floor; above-floor member shapes remain separate evidence and are not declared optimal.
  - mechanism: The unpooler reads the routed expert outputs and writes the combined activation stream; payload streaming, layout, and launch/dependency overhead share the measured time.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the work phase is 12.544 µs at decode 16 sliding against a 13.981 µs phase floor (the kernel floor x phase share): the work is at the floor, so the kernel's time is the stream it must read.
  - mechanism: stamps: entry -> griddepcontrol.wait returned is the PDL wait, wait return -> last CTA end is the work; the phase floor is the kernel floor x the phase share, and this row is the work half.
  - falsifier: (none)
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor. This GROUP judgment uses the table median; deviating members remain visible in the per-shape numeric rows and are not declared individually optimal.
  - mechanism: The stamped work window extends from the median CTA wait-return timestamp to the last CTA end and includes the tail; it is a separate pass, not an additive slice of the nsys-exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Stamped work phase per shape: d16s 12.544 us vs floor 13.981 us (ratio 0.8972); v1s 2.816 us vs floor 1.7476 us (ratio 1.6113); d1s 2.56 us vs floor 1.7476 us (ratio 1.4648). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the stamped 'work (median wait return -> last CTA end)' phase.
  - falsifier: (none)

### row 38: GROUP kernel/pooler/- [(all shapes)]

why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: At the group median, this row is at the frozen achievable floor; above-floor member shapes remain separate evidence and are not declared optimal.
  - mechanism: The pooler reads its packed weights and activation stream and performs the projection/epilogue; the floor includes the router-folded assumption where applicable.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 13.616 µs at decode 32 full sits on the measured stream arm, 16.2683 µs for the 67.1089 MB this kernel must read (achievable ratio 0.837), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 67.1089 MB at decode 32 full and is measured at 13.616 µs against a 13.981 µs nominal and 16.2683 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The supplied achievable comparison cannot be interpreted as a uniform projection-role verdict. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Add causal stamps carrying matrix-dimension/call-site tags without changing dispatch. If the identity diagnosis holds, the raw node currently labeled pooler, whose rule-A interval is 13.68 us, will be identified as the source unpooler. A tag confirming the current label rejects this diagnosis; do not infer a speedup from relabeling.
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32f 13.616 us vs floor 13.981 us (ratio 0.9739); d32s 13.68 us vs floor 13.981 us (ratio 0.9785); d16s 18.128 us vs floor 15.7286 us (ratio 1.1525); v1s 17.344 us vs floor 15.7286 us (ratio 1.1027); d1s 17.008 us vs floor 15.7286 us (ratio 1.0813). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes.
  - falsifier: (none)

### row 39: GROUP phase/pooler/work (median wait return -> last CTA end) [(all shapes)]

cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: At the group median, this row is at the frozen achievable floor; above-floor member shapes remain separate evidence and are not declared optimal.
  - mechanism: The pooler reads its packed weights and activation stream and performs the projection/epilogue; the floor includes the router-folded assumption where applicable.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the work phase is 17.664 µs at decode 16 sliding against a 15.7286 µs phase floor (the kernel floor x phase share): the work is at the floor, so the kernel's time is the stream it must read.
  - mechanism: stamps: entry -> griddepcontrol.wait returned is the PDL wait, wait return -> last CTA end is the work; the phase floor is the kernel floor x the phase share, and this row is the work half.
  - falsifier: (none)
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor. This GROUP judgment uses the table median; deviating members remain visible in the per-shape numeric rows and are not declared individually optimal.
  - mechanism: The stamped work window extends from the median CTA wait-return timestamp to the last CTA end and includes the tail; it is a separate pass, not an additive slice of the nsys-exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Stamped work phase per shape: d16s 17.664 us vs floor 15.7286 us (ratio 1.123); v1s 16.384 us vs floor 15.7286 us (ratio 1.0417); d1s 16.384 us vs floor 15.7286 us (ratio 1.0417). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the stamped 'work (median wait return -> last CTA end)' phase.
  - falsifier: (none)

### row 40: GROUP phase/qkv/work (median wait return -> last CTA end) [(all shapes)]

cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: At the group median, this row is at the frozen achievable floor; above-floor member shapes remain separate evidence and are not declared optimal.
  - mechanism: The QKV projection streams packed weights, dequantizes, and performs GEMM/epilogue work; tile scheduling and memory latency can leave time above the compulsory byte floor.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the work phase is 8.448 µs at decode 16 sliding against a 7.8643 µs phase floor (the kernel floor x phase share): the work is at the floor, so the kernel's time is the stream it must read.
  - mechanism: stamps: entry -> griddepcontrol.wait returned is the PDL wait, wait return -> last CTA end is the work; the phase floor is the kernel floor x the phase share, and this row is the work half.
  - falsifier: (none)
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor. This GROUP judgment uses the table median; deviating members remain visible in the per-shape numeric rows and are not declared individually optimal.
  - mechanism: The stamped work window extends from the median CTA wait-return timestamp to the last CTA end and includes the tail; it is a separate pass, not an additive slice of the nsys-exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Stamped work phase per shape: d16s 8.448 us vs floor 7.8643 us (ratio 1.0742); v1s 8.192 us vs floor 7.8643 us (ratio 1.0417); d1s 8.192 us vs floor 7.8643 us (ratio 1.0417). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the stamped 'work (median wait return -> last CTA end)' phase.
  - falsifier: (none)

### row 41: GROUP phase/o/work (median wait return -> last CTA end) [(all shapes)]

cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: At the group median, this row is at the frozen achievable floor; above-floor member shapes remain separate evidence and are not declared optimal.
  - mechanism: The output projection reads packed weights and attention output, then performs dequantization, GEMM, and epilogue traffic; short shapes can be dominated by latency rather than peak bandwidth.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the work phase is 4.608 µs at verify 1 sliding against a 3.4953 µs phase floor (the kernel floor x phase share): the work is at the floor, so the kernel's time is the stream it must read.
  - mechanism: stamps: entry -> griddepcontrol.wait returned is the PDL wait, wait return -> last CTA end is the work; the phase floor is the kernel floor x the phase share, and this row is the work half.
  - falsifier: (none)
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor. This GROUP judgment uses the table median; deviating members remain visible in the per-shape numeric rows and are not declared individually optimal.
  - mechanism: The stamped work window extends from the median CTA wait-return timestamp to the last CTA end and includes the tail; it is a separate pass, not an additive slice of the nsys-exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Stamped work phase per shape: d16s 3.072 us vs floor 3.4953 us (ratio 0.8789); v1s 4.608 us vs floor 3.4953 us (ratio 1.3184); d1s 4.608 us vs floor 3.4953 us (ratio 1.3184). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the stamped 'work (median wait return -> last CTA end)' phase.
  - falsifier: (none)

### row 42: SHAPE kernel/pooler/- [batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic]

cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The pooler reads its packed weights and activation stream and performs the projection/epilogue; the floor includes the router-folded assumption where applicable.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 18.128 µs at decode 16 sliding sits on the measured stream arm, 18.193 µs for the 75.4975 MB this kernel must read (achievable ratio 0.9964), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 75.4975 MB at decode 16 sliding and is measured at 18.128 µs against a 15.7286 µs nominal and 18.193 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Under the table's achievable-ratio convention this row is already at the supplied floor. This is a floor-relative classification, not proof of an intrinsic hardware minimum; overlap credit and a different packing/stream microbenchmark can put reported time below that floor.
  - mechanism: The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: (none)
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d16s 18.128 us vs floor 15.7286 us (ratio 1.1525). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes.
  - falsifier: (none)

### row 43: SHAPE kernel/pooler/- [batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic]

why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The pooler reads its packed weights and activation stream and performs the projection/epilogue; the floor includes the router-folded assumption where applicable.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 13.68 µs at decode 32 sliding sits on the measured stream arm, 16.2683 µs for the 67.1089 MB this kernel must read (achievable ratio 0.8409), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 67.1089 MB at decode 32 sliding and is measured at 13.68 µs against a 13.981 µs nominal and 16.2683 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The supplied achievable comparison cannot be interpreted as a uniform projection-role verdict. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Add causal stamps carrying matrix-dimension/call-site tags without changing dispatch. If the identity diagnosis holds, the raw node currently labeled pooler, whose rule-A interval is 13.68 us, will be identified as the source unpooler. A tag confirming the current label rejects this diagnosis; do not infer a speedup from relabeling.
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32s 13.68 us vs floor 13.981 us (ratio 0.9785). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes.
  - falsifier: (none)

### row 44: SHAPE kernel/pooler/- [batch=32 ctx=80000 layer=full load=decode 32 spread=agentic]

why_kind differs (kimi=at_floor, deepseek=at_floor, codex=untested_hypothesis, kernellab=at_floor); cut_kind differs (kimi=none, deepseek=none, codex=none, kernellab=fewer_bytes)

- **kimi**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: No material loss remains relative to the table's measured-stream achievable floor; a ratio below the floor is not negative saving.
  - mechanism: The pooler reads its packed weights and activation stream and performs the projection/epilogue; the floor includes the router-folded assumption where applicable.
  - falsifier: (none)
- **deepseek**: why_kind `at_floor`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: nothing is lost to a cut here: 13.616 µs at decode 32 full sits on the measured stream arm, 16.2683 µs for the 67.1089 MB this kernel must read (achievable ratio 0.837), and no shape in the row is more than five percent above its own floor.
  - mechanism: the kernel streams 67.1089 MB at decode 32 full and is measured at 13.616 µs against a 13.981 µs nominal and 16.2683 µs achievable floor (the achievable basis is the measured stream arm).
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The supplied achievable comparison cannot be interpreted as a uniform projection-role verdict. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Add causal stamps carrying matrix-dimension/call-site tags without changing dispatch. If the identity diagnosis holds, the raw node currently labeled pooler, whose rule-A interval is 13.616 us, will be identified as the source unpooler. A tag confirming the current label rejects this diagnosis; do not infer a speedup from relabeling.
- **kernellab**: why_kind `at_floor`, needed `needed`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: Kernel per shape: d32f 13.616 us vs floor 13.981 us (ratio 0.9739). Against the achievable stream floor the median ratio is at or below one, so this row is at the floor; a ratio below one only says the stream-arm floor is conservative for this size.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes.
  - falsifier: (none)

### row 45: GROUP residual/moe/residual [(all shapes)]

why_kind differs (kimi=measured, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); confidence low: kernellab

- **kimi**: why_kind `measured`, needed `unknown`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: No reclaimable loss is established: the residual is a measurement-basis remainder, not an unexplained critical-path phase.
  - mechanism: This is a cross-pass difference between an unstamped nsys node and the stamped wait-plus-work window; stamp overhead and A/A variation remain in the remainder.
  - falsifier: (none)
- **deepseek**: why_kind `measured`, needed `unknown`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: the residual is 7.136 µs at verify 1 sliding and -1.04 µs at decode 1 sliding; the negative sign proves it is a coverage difference between the median CTAs and the node time, not a phase. It has no floor and no section to cut, so it cannot be turned into a speedup.
  - mechanism: residual = the stamped kernel's duration minus its two stamped phases (work + PDL wait), per shape; it is the part of the kernel the median-CTA stamps do not cover (CTA launch and drain, inter-CTA gaps, median-versus-last-CTA mismatch).
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The representative residual is 7.136 us. Hypothesis: cross-pass differences, timestamp-window construction and instrumentation perturbation account for it; the table explicitly says it is not unexplained or reclaimable time. Whole-graph timing agreement does not align individual node durations.
  - mechanism: This is a signed measurement-basis remainder between an unstamped nsys node duration and a separately stamped entry/wait/work window, not a hardware operation.
  - falsifier: Use a causal stamps arm with node entry, wait boundaries and exit measured on the same replay and per-CTA timeline. If the measurement-basis explanation holds, the matched node interval near 56.352 us should be accounted for by its own stamped intervals; a persistent separately stamped uncovered region would reject it.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Residual per shape: v1s 7.136 us; d1s -1.04 us. Cause not tested: time before the first or after the last stamp, launch ramp, and run-to-run difference between the two passes all fit; a negative value would mean pass-to-pass noise is at least that large.
  - mechanism: Cross-pass residual for moe: the P2 nsys node time minus the stamped phases from the P1 stamp pass.
  - falsifier: Stamp arm with stamps at the first and last instruction of the kernel, taken in the same pass as the node timing: if the residual stays above 0.5 us it is real in-kernel time outside the stamped phases.

### row 46: GROUP residual/o/residual [(all shapes)]

why_kind differs (kimi=measured, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); confidence low: kernellab

- **kimi**: why_kind `measured`, needed `unknown`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: No reclaimable loss is established: the residual is a measurement-basis remainder, not an unexplained critical-path phase.
  - mechanism: This is a cross-pass difference between an unstamped nsys node and the stamped wait-plus-work window; stamp overhead and A/A variation remain in the remainder.
  - falsifier: (none)
- **deepseek**: why_kind `measured`, needed `unknown`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: the residual is 0.544 µs at verify 1 sliding and 1.168 µs at decode 1 sliding; it is the part of the kernel the stamps do not cover (CTA launch and drain, gaps between CTAs). It has no floor and no section to cut, so it cannot be turned into a speedup.
  - mechanism: residual = the stamped kernel's duration minus its two stamped phases (work + PDL wait), per shape; it is the part of the kernel the median-CTA stamps do not cover (CTA launch and drain, inter-CTA gaps, median-versus-last-CTA mismatch).
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The representative residual is 1.504 us. Hypothesis: cross-pass differences, timestamp-window construction and instrumentation perturbation account for it; the table explicitly says it is not unexplained or reclaimable time. Whole-graph timing agreement does not align individual node durations.
  - mechanism: This is a signed measurement-basis remainder between an unstamped nsys node duration and a separately stamped entry/wait/work window, not a hardware operation.
  - falsifier: Use a causal stamps arm with node entry, wait boundaries and exit measured on the same replay and per-CTA timeline. If the measurement-basis explanation holds, the matched node interval near 6.72 us should be accounted for by its own stamped intervals; a persistent separately stamped uncovered region would reject it.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Residual per shape: d16s 1.504 us; v1s 0.544 us; d1s 1.168 us. Cause not tested: time before the first or after the last stamp, launch ramp, and run-to-run difference between the two passes all fit; a negative value would mean pass-to-pass noise is at least that large.
  - mechanism: Cross-pass residual for o: the P2 nsys node time minus the stamped phases from the P1 stamp pass.
  - falsifier: Stamp arm with stamps at the first and last instruction of the kernel, taken in the same pass as the node timing: if the residual stays above 0.5 us it is real in-kernel time outside the stamped phases.

### row 47: GROUP residual/unpooler/residual [(all shapes)]

why_kind differs (kimi=measured, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); confidence low: kernellab

- **kimi**: why_kind `measured`, needed `unknown`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: No reclaimable loss is established: the residual is a measurement-basis remainder, not an unexplained critical-path phase.
  - mechanism: This is a cross-pass difference between an unstamped nsys node and the stamped wait-plus-work window; stamp overhead and A/A variation remain in the remainder.
  - falsifier: (none)
- **deepseek**: why_kind `measured`, needed `unknown`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: the residual is 0.896 µs at verify 1 sliding and 1.248 µs at decode 1 sliding; it is the part of the kernel the stamps do not cover (CTA launch and drain, gaps between CTAs). It has no floor and no section to cut, so it cannot be turned into a speedup.
  - mechanism: residual = the stamped kernel's duration minus its two stamped phases (work + PDL wait), per shape; it is the part of the kernel the median-CTA stamps do not cover (CTA launch and drain, inter-CTA gaps, median-versus-last-CTA mismatch).
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The representative residual is 1.248 us. Hypothesis: cross-pass differences, timestamp-window construction and instrumentation perturbation account for it; the table explicitly says it is not unexplained or reclaimable time. Whole-graph timing agreement does not align individual node durations.
  - mechanism: This is a signed measurement-basis remainder between an unstamped nsys node duration and a separately stamped entry/wait/work window, not a hardware operation.
  - falsifier: Use a causal stamps arm with node entry, wait boundaries and exit measured on the same replay and per-CTA timeline. If the measurement-basis explanation holds, the matched node interval near 4.768 us should be accounted for by its own stamped intervals; a persistent separately stamped uncovered region would reject it.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Residual per shape: d16s 1.232 us; v1s 0.896 us; d1s 1.248 us. Cause not tested: time before the first or after the last stamp, launch ramp, and run-to-run difference between the two passes all fit; a negative value would mean pass-to-pass noise is at least that large.
  - mechanism: Cross-pass residual for unpooler: the P2 nsys node time minus the stamped phases from the P1 stamp pass.
  - falsifier: Stamp arm with stamps at the first and last instruction of the kernel, taken in the same pass as the node timing: if the residual stays above 0.5 us it is real in-kernel time outside the stamped phases.

### row 48: GROUP residual/pooler/residual [(all shapes)]

why_kind differs (kimi=measured, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); confidence low: kernellab

- **kimi**: why_kind `measured`, needed `unknown`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: No reclaimable loss is established: the residual is a measurement-basis remainder, not an unexplained critical-path phase.
  - mechanism: This is a cross-pass difference between an unstamped nsys node and the stamped wait-plus-work window; stamp overhead and A/A variation remain in the remainder.
  - falsifier: (none)
- **deepseek**: why_kind `measured`, needed `unknown`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: the residual is 1.088 µs at verify 1 sliding and 0.944 µs at decode 1 sliding; it is the part of the kernel the stamps do not cover (CTA launch and drain, gaps between CTAs). It has no floor and no section to cut, so it cannot be turned into a speedup.
  - mechanism: residual = the stamped kernel's duration minus its two stamped phases (work + PDL wait), per shape; it is the part of the kernel the median-CTA stamps do not cover (CTA launch and drain, inter-CTA gaps, median-versus-last-CTA mismatch).
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The representative residual is 1.088 us. Hypothesis: cross-pass differences, timestamp-window construction and instrumentation perturbation account for it; the table explicitly says it is not unexplained or reclaimable time. Whole-graph timing agreement does not align individual node durations.
  - mechanism: This is a signed measurement-basis remainder between an unstamped nsys node duration and a separately stamped entry/wait/work window, not a hardware operation.
  - falsifier: Use a causal stamps arm with node entry, wait boundaries and exit measured on the same replay and per-CTA timeline. If the measurement-basis explanation holds, the matched node interval near 18.72 us should be accounted for by its own stamped intervals; a persistent separately stamped uncovered region would reject it.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Residual per shape: d16s 1.056 us; v1s 1.088 us; d1s 0.944 us. Cause not tested: time before the first or after the last stamp, launch ramp, and run-to-run difference between the two passes all fit; a negative value would mean pass-to-pass noise is at least that large.
  - mechanism: Cross-pass residual for pooler: the P2 nsys node time minus the stamped phases from the P1 stamp pass.
  - falsifier: Stamp arm with stamps at the first and last instruction of the kernel, taken in the same pass as the node timing: if the residual stays above 0.5 us it is real in-kernel time outside the stamped phases.

### row 49: GROUP residual/qkv/residual [(all shapes)]

why_kind differs (kimi=measured, deepseek=measured, codex=untested_hypothesis, kernellab=untested_hypothesis); confidence low: kernellab

- **kimi**: why_kind `measured`, needed `unknown`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: No reclaimable loss is established: the residual is a measurement-basis remainder, not an unexplained critical-path phase.
  - mechanism: This is a cross-pass difference between an unstamped nsys node and the stamped wait-plus-work window; stamp overhead and A/A variation remain in the remainder.
  - falsifier: (none)
- **deepseek**: why_kind `measured`, needed `unknown`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: the residual is 0.848 µs at verify 1 sliding and 0.736 µs at decode 1 sliding; it is the part of the kernel the stamps do not cover (CTA launch and drain, gaps between CTAs). It has no floor and no section to cut, so it cannot be turned into a speedup.
  - mechanism: residual = the stamped kernel's duration minus its two stamped phases (work + PDL wait), per shape; it is the part of the kernel the median-CTA stamps do not cover (CTA launch and drain, inter-CTA gaps, median-versus-last-CTA mismatch).
  - falsifier: (none)
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `high`, est_us None (None), rule_risk none
  - why_lost: The representative residual is 0.912 us. Hypothesis: cross-pass differences, timestamp-window construction and instrumentation perturbation account for it; the table explicitly says it is not unexplained or reclaimable time. Whole-graph timing agreement does not align individual node durations.
  - mechanism: This is a signed measurement-basis remainder between an unstamped nsys node duration and a separately stamped entry/wait/work window, not a hardware operation.
  - falsifier: Use a causal stamps arm with node entry, wait boundaries and exit measured on the same replay and per-CTA timeline. If the measurement-basis explanation holds, the matched node interval near 10.256 us should be accounted for by its own stamped intervals; a persistent separately stamped uncovered region would reject it.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Residual per shape: d16s 0.912 us; v1s 0.848 us; d1s 0.736 us. Cause not tested: time before the first or after the last stamp, launch ramp, and run-to-run difference between the two passes all fit; a negative value would mean pass-to-pass noise is at least that large.
  - mechanism: Cross-pass residual for qkv: the P2 nsys node time minus the stamped phases from the P1 stamp pass.
  - falsifier: Stamp arm with stamps at the first and last instruction of the kernel, taken in the same pass as the node timing: if the residual stays above 0.5 us it is real in-kernel time outside the stamped phases.

### row 50: GROUP phase/qkv/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 4.9319 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 4.9319 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 48.29% of the samples at decode 1 sliding: an unattributed bucket cannot be a cause, and read as time it would be 4.744 µs of unknown work. It is larger than the kernel's whole achievable gap (0.1778 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at decode 1 sliding: if the bucket hides real work a bracket should measure about 4.744 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 48.29%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 9.824 us; a repeatable reduction below that same 9.824 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 51: GROUP phase/attn/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 38.3495 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 38.3495 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 77.03% of the samples at decode 16 sliding: an unattributed bucket cannot be a cause, and read as time it would be 6.0392 µs of unknown work. It is larger than the kernel's whole achievable gap (5.2527 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at decode 16 sliding: if the bucket hides real work a bracket should measure about 6.0392 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 77.03%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 7.84 us; a repeatable reduction below that same 7.84 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 52: GROUP phase/o/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 2.7864 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 2.7864 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 53.256% of the samples at decode 1 sliding: an unattributed bucket cannot be a cause, and read as time it would be 2.7864 µs of unknown work. It is larger than the kernel's whole achievable gap (0.4666 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at decode 1 sliding: if the bucket hides real work a bracket should measure about 2.7864 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 53.256%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 5.232 us; a repeatable reduction below that same 5.232 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 53: GROUP phase/pooler/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 6.3052 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm on batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 6.3052 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 37.028% of the samples at decode 1 sliding: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at decode 1 sliding: if the stall is real the barrier bracket should measure about 6.2977 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 37.028%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 17.008 us; a repeatable reduction below that same 17.008 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 54: GROUP phase/moe/dequant [(all shapes)]

cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that dequant work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places recurrent stalls in dequantization instructions; their share-derived time can overlap loads, matrix math, and other work. The largest descriptive phase equivalent is 45.8064 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and preserving-output dequantization ablation on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 45.8064 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the dequant bucket is 58.534% of the samples at decode 16 sliding; read as time that share x clean is 45.8064 µs, the wrong size for a section that overlaps the weight fetch, and the table gives the bucket no floor, so it sizes no cut. It is larger than the kernel's whole achievable gap (13.1114 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the code that expands the stored low-precision weights/activations to BF16 before the MMA; this is conversion ALU and issue, not DRAM traffic.
  - falsifier: stamps brackets around the dequant loop at decode 16 sliding: if the bucket is real serialized work the bracket should measure about 45.8064 µs; if it measures a small fraction of that the samples are waiting inside the loop, not converting.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Bit extraction, permutation and conversion reconstruct operands. In the experts this includes NVFP4 decode; in compressed BF16 projections it includes exact reconstruction and escapes; router conversions are not evidence of lossy weights. Maximum sampled share among the row's members is 58.534%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a diagnostic compute-only/decode-ablation arm retaining the same byte traffic and staging but substituting ready operand fragments on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 78.256 us; a repeatable reduction below that same 78.256 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'dequant': unpacking int4/FP8 to BF16 before the MMA.
  - falsifier: compute-only arm (dequant + MMA on resident data) of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 55: GROUP phase/unpooler/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 5.8974 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 5.8974 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 56.977% of the samples at decode 1 sliding: an unattributed bucket cannot be a cause, and read as time it would be 2.2335 µs of unknown work. It is larger than the kernel's whole achievable gap (1.1686 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at decode 1 sliding: if the bucket hides real work a bracket should measure about 2.2335 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 56.977%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 3.92 us; a repeatable reduction below that same 3.92 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 56: GROUP phase/glue/compute_alu [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_flops, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that compute_alu work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at integer/ALU work, suggesting index or routing arithmetic without establishing a compute-throughput bound. The largest descriptive phase equivalent is 3.875 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence.
  - falsifier: Run a compute-only causal arm and arithmetic ablation on batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 3.875 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: compute_alu is 74.809% of the samples at decode 32 full: the arithmetic is required work but the kernel's cost is the launch around it, so the share does not locate the excess.
  - mechanism: PC samples in the elementwise activation arithmetic of the boundary kernels.
  - falsifier: compute-only arm with the elementwise math removed at decode 32 full: if the ALU is the floor the slot should fall by about 3.543 µs; a much smaller drop means the launch, not the math, is the cost.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Scalar/vector instructions implement gates, normalization, reductions and selection rather than the large tensor products. Maximum sampled share among the row's members is 82.946%; it is not an exclusive time. Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Run a diagnostic compute-only ALU-ablation arm retaining the same launch and memory traffic, followed by a correct fused implementation on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.56 us; a repeatable reduction below that same 4.56 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny. This row is the ncu PC-sampling phase 'compute_alu': scalar ALU work (index math, norm/elementwise math).
  - falsifier: compute-only arm of the glue kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 57: GROUP phase/qkv/dequant [(all shapes)]

cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that dequant work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places recurrent stalls in dequantization instructions; their share-derived time can overlap loads, matrix math, and other work. The largest descriptive phase equivalent is 2.6616 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and preserving-output dequantization ablation on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 2.6616 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the dequant bucket is 26.721% of the samples at verify 1 sliding; read as time that share x clean is 2.655 µs, the wrong size for a section that overlaps the weight fetch, and the table gives the bucket no floor, so it sizes no cut. It is larger than the kernel's whole achievable gap (0.2898 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the code that expands the stored low-precision weights/activations to BF16 before the MMA; this is conversion ALU and issue, not DRAM traffic.
  - falsifier: stamps brackets around the dequant loop at verify 1 sliding: if the bucket is real serialized work the bracket should measure about 2.655 µs; if it measures a small fraction of that the samples are waiting inside the loop, not converting.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Bit extraction, permutation and conversion reconstruct operands. In the experts this includes NVFP4 decode; in compressed BF16 projections it includes exact reconstruction and escapes; router conversions are not evidence of lossy weights. Maximum sampled share among the row's members is 26.721%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a diagnostic compute-only/decode-ablation arm retaining the same byte traffic and staging but substituting ready operand fragments on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 9.936 us; a repeatable reduction below that same 9.936 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'dequant': unpacking int4/FP8 to BF16 before the MMA.
  - falsifier: compute-only arm (dequant + MMA on resident data) of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 58: GROUP phase/attn/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 2.7234 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 2.7234 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 23.364% of the samples at decode 1 sliding; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost. The kernel's whole achievable gap at that shape is 4.3277 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at decode 1 sliding: if staging is the limiter the slot should stay near 1.1663 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 23.364%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.992 us; a repeatable reduction below that same 4.992 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 59: GROUP phase/o/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 1.3487 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a barrier-removed causal arm on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.3487 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 33.449% of the samples at decode 16 sliding: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at decode 16 sliding: if the stall is real the barrier bracket should measure about 1.3487 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 33.449%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.032 us; a repeatable reduction below that same 4.032 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 60: GROUP phase/pooler/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 6.4997 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 6.4997 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 37.475% of the samples at verify 1 sliding: an unattributed bucket cannot be a cause, and read as time it would be 6.4997 µs of unknown work. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at verify 1 sliding: if the bucket hides real work a bracket should measure about 6.4997 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 37.475%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 17.344 us; a repeatable reduction below that same 17.344 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 61: GROUP phase/moe/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 21.95 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 21.95 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 34.504% of the samples at decode 1 sliding: an unattributed bucket cannot be a cause, and read as time it would be 7.635 µs of unknown work. The kernel's whole achievable gap at that shape is 8.1996 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at decode 1 sliding: if the bucket hides real work a bracket should measure about 7.635 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 34.504%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 22.128 us; a repeatable reduction below that same 22.128 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 62: GROUP phase/unpooler/dequant [(all shapes)]

cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that dequant work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places recurrent stalls in dequantization instructions; their share-derived time can overlap loads, matrix math, and other work. The largest descriptive phase equivalent is 3.5438 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a compute-only causal arm and preserving-output dequantization ablation on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 3.5438 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the dequant bucket is 24.555% of the samples at decode 32 full; read as time that share x clean is 3.5438 µs, the wrong size for a section that overlaps the weight fetch, and the table gives the bucket no floor, so it sizes no cut. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the code that expands the stored low-precision weights/activations to BF16 before the MMA; this is conversion ALU and issue, not DRAM traffic.
  - falsifier: stamps brackets around the dequant loop at decode 32 full: if the bucket is real serialized work the bracket should measure about 3.5438 µs; if it measures a small fraction of that the samples are waiting inside the loop, not converting.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Bit extraction, permutation and conversion reconstruct operands. In the experts this includes NVFP4 decode; in compressed BF16 projections it includes exact reconstruction and escapes; router conversions are not evidence of lossy weights. Maximum sampled share among the row's members is 24.555%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a diagnostic compute-only/decode-ablation arm retaining the same byte traffic and staging but substituting ready operand fragments on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 14.432 us; a repeatable reduction below that same 14.432 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'dequant': unpacking int4/FP8 to BF16 before the MMA.
  - falsifier: compute-only arm (dequant + MMA on resident data) of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 63: GROUP phase/glue/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 1.3849 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.3849 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 16.031% of the samples at decode 32 full: an unattributed bucket cannot be a cause, and read as time it would be 0.7592 µs of unknown work.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at decode 32 full: if the bucket hides real work a bracket should measure about 0.7592 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 35.043%; it is not an exclusive time. Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 3.952 us; a repeatable reduction below that same 3.952 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the glue kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 64: GROUP phase/qkv/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 2.6217 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 2.6217 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 25.563% of the samples at decode 16 sliding: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor. It is larger than the kernel's whole achievable gap (0.6098 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at decode 16 sliding: if the stall is real the barrier bracket should measure about 2.6217 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 25.563%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 10.256 us; a repeatable reduction below that same 10.256 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 65: GROUP phase/attn/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 88.1462 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a barrier-removed causal arm on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 88.1462 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 51.753% of the samples at decode 32 full: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor. It is larger than the kernel's whole achievable gap (33.1152 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at decode 32 full: if the stall is real the barrier bracket should measure about 88.1462 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 51.753%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 170.321 us; a repeatable reduction below that same 170.321 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 66: GROUP phase/o/dequant [(all shapes)]

cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that dequant work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places recurrent stalls in dequantization instructions; their share-derived time can overlap loads, matrix math, and other work. The largest descriptive phase equivalent is 1.0222 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a compute-only causal arm and preserving-output dequantization ablation on batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.0222 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the dequant bucket is 20.091% of the samples at decode 32 sliding; read as time that share x clean is 0.9515 µs, the wrong size for a section that overlaps the weight fetch, and the table gives the bucket no floor, so it sizes no cut. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the code that expands the stored low-precision weights/activations to BF16 before the MMA; this is conversion ALU and issue, not DRAM traffic.
  - falsifier: stamps brackets around the dequant loop at decode 32 sliding: if the bucket is real serialized work the bracket should measure about 0.9515 µs; if it measures a small fraction of that the samples are waiting inside the loop, not converting.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Bit extraction, permutation and conversion reconstruct operands. In the experts this includes NVFP4 decode; in compressed BF16 projections it includes exact reconstruction and escapes; router conversions are not evidence of lossy weights. Maximum sampled share among the row's members is 20.091%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a diagnostic compute-only/decode-ablation arm retaining the same byte traffic and staging but substituting ready operand fragments on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.736 us; a repeatable reduction below that same 4.736 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'dequant': unpacking int4/FP8 to BF16 before the MMA.
  - falsifier: compute-only arm (dequant + MMA on resident data) of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 67: GROUP phase/pooler/dequant [(all shapes)]

cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that dequant work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places recurrent stalls in dequantization instructions; their share-derived time can overlap loads, matrix math, and other work. The largest descriptive phase equivalent is 3.771 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and preserving-output dequantization ablation on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 3.771 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the dequant bucket is 22.092% of the samples at decode 32 full; read as time that share x clean is 3.008 µs, the wrong size for a section that overlaps the weight fetch, and the table gives the bucket no floor, so it sizes no cut. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the code that expands the stored low-precision weights/activations to BF16 before the MMA; this is conversion ALU and issue, not DRAM traffic.
  - falsifier: stamps brackets around the dequant loop at decode 32 full: if the bucket is real serialized work the bracket should measure about 3.008 µs; if it measures a small fraction of that the samples are waiting inside the loop, not converting.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Bit extraction, permutation and conversion reconstruct operands. In the experts this includes NVFP4 decode; in compressed BF16 projections it includes exact reconstruction and escapes; router conversions are not evidence of lossy weights. Maximum sampled share among the row's members is 22.092%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a diagnostic compute-only/decode-ablation arm retaining the same byte traffic and staging but substituting ready operand fragments on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 13.616 us; a repeatable reduction below that same 13.616 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'dequant': unpacking int4/FP8 to BF16 before the MMA.
  - falsifier: compute-only arm (dequant + MMA on resident data) of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 68: GROUP phase/moe/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 18.754 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 18.754 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 20.687% of the samples at decode 32 sliding: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor. The kernel's whole achievable gap at that shape is 25.5114 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at decode 32 sliding: if the stall is real the barrier bracket should measure about 18.754 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 20.687%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 90.656 us; a repeatable reduction below that same 90.656 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 69: GROUP phase/unpooler/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 6.1909 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a barrier-removed causal arm on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 6.1909 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 45.629% of the samples at decode 16 sliding: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at decode 16 sliding: if the stall is real the barrier bracket should measure about 6.1909 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 45.629%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 13.568 us; a repeatable reduction below that same 13.568 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 70: GROUP phase/qkv/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 0.6002 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.6002 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 5.306% of the samples at decode 32 sliding; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost. The kernel's whole achievable gap at that shape is 1.6658 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at decode 32 sliding: if staging is the limiter the slot should stay near 0.6002 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 5.306%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 11.312 us; a repeatable reduction below that same 11.312 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 71: GROUP phase/attn/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 1.2339 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.2339 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 15.301% of the samples at verify 1 sliding; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs. The kernel's whole achievable gap at that shape is 7.3997 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at verify 1 sliding: if the store is pure floor the slot should fall by about 1.2339 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 15.301%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 8.064 us; a repeatable reduction below that same 8.064 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 72: GROUP phase/o/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 0.1893 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.1893 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 3.618% of the samples at decode 1 sliding; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs. The kernel's whole achievable gap at that shape is 0.4666 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at decode 1 sliding: if the store is pure floor the slot should fall by about 0.1893 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 3.618%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 5.232 us; a repeatable reduction below that same 5.232 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 73: GROUP phase/pooler/mma [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that mma work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at matrix-math instructions, which can reflect math-pipeline pressure or dependencies rather than throughput alone. The largest descriptive phase equivalent is 1.2247 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and tile ablation on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.2247 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: mma is 7.201% of the samples at decode 1 sliding; the time in MMA is the floor's own work, so a share here says the kernel is doing its math, not where an excess is. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples issuing the tensor-core (wgmma) instructions; this is the useful math of the kernel.
  - falsifier: compute-only arm (loads kept, MMA issue removed) at decode 1 sliding: if MMA is the limiter the slot should fall by about 1.2247 µs; if it barely moves the kernel is bound by the loads or the barriers instead.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Tensor-core instructions perform the required dot products; sampled issue or scoreboard waits do not measure exclusive arithmetic latency. Maximum sampled share among the row's members is 7.201%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a diagnostic MMA-ablation bytes-only arm preserving address streams, operand conversion and barrier traffic on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 17.008 us; a repeatable reduction below that same 17.008 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'mma': warps issuing or waiting on tensor-core MMA.
  - falsifier: compute-only arm (operands from shared memory/registers, no global loads) of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 74: GROUP phase/moe/mma [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that mma work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at matrix-math instructions, which can reflect math-pipeline pressure or dependencies rather than throughput alone. The largest descriptive phase equivalent is 13.8522 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and tile ablation on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 13.8522 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: mma is 15.655% of the samples at decode 32 full; the time in MMA is the floor's own work, so a share here says the kernel is doing its math, not where an excess is. The kernel's whole achievable gap at that shape is 22.9834 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the tensor-core (wgmma) instructions; this is the useful math of the kernel.
  - falsifier: compute-only arm (loads kept, MMA issue removed) at decode 32 full: if MMA is the limiter the slot should fall by about 13.7964 µs; if it barely moves the kernel is bound by the loads or the barriers instead.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Tensor-core instructions perform the required dot products; sampled issue or scoreboard waits do not measure exclusive arithmetic latency. Maximum sampled share among the row's members is 15.655%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a diagnostic MMA-ablation bytes-only arm preserving address streams, operand conversion and barrier traffic on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 88.128 us; a repeatable reduction below that same 88.128 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'mma': warps issuing or waiting on tensor-core MMA.
  - falsifier: compute-only arm (operands from shared memory/registers, no global loads) of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 75: GROUP phase/unpooler/mma [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that mma work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at matrix-math instructions, which can reflect math-pipeline pressure or dependencies rather than throughput alone. The largest descriptive phase equivalent is 1.3348 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a compute-only causal arm and tile ablation on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.3348 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: mma is 9.259% of the samples at decode 32 sliding; the time in MMA is the floor's own work, so a share here says the kernel is doing its math, not where an excess is. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples issuing the tensor-core (wgmma) instructions; this is the useful math of the kernel.
  - falsifier: compute-only arm (loads kept, MMA issue removed) at decode 32 sliding: if MMA is the limiter the slot should fall by about 1.3348 µs; if it barely moves the kernel is bound by the loads or the barriers instead.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Tensor-core instructions perform the required dot products; sampled issue or scoreboard waits do not measure exclusive arithmetic latency. Maximum sampled share among the row's members is 9.259%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a diagnostic MMA-ablation bytes-only arm preserving address streams, operand conversion and barrier traffic on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 14.416 us; a repeatable reduction below that same 14.416 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'mma': warps issuing or waiting on tensor-core MMA.
  - falsifier: compute-only arm (operands from shared memory/registers, no global loads) of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 76: GROUP phase/qkv/mma [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that mma work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at matrix-math instructions, which can reflect math-pipeline pressure or dependencies rather than throughput alone. The largest descriptive phase equivalent is 0.9445 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and tile ablation on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.9445 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: mma is 8.314% of the samples at decode 32 full; the time in MMA is the floor's own work, so a share here says the kernel is doing its math, not where an excess is. The kernel's whole achievable gap at that shape is 1.7138 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the tensor-core (wgmma) instructions; this is the useful math of the kernel.
  - falsifier: compute-only arm (loads kept, MMA issue removed) at decode 32 full: if MMA is the limiter the slot should fall by about 0.9445 µs; if it barely moves the kernel is bound by the loads or the barriers instead.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Tensor-core instructions perform the required dot products; sampled issue or scoreboard waits do not measure exclusive arithmetic latency. Maximum sampled share among the row's members is 8.314%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a diagnostic MMA-ablation bytes-only arm preserving address streams, operand conversion and barrier traffic on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 11.36 us; a repeatable reduction below that same 11.36 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'mma': warps issuing or waiting on tensor-core MMA.
  - falsifier: compute-only arm (operands from shared memory/registers, no global loads) of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 77: GROUP phase/attn/mma [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that mma work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at matrix-math instructions, which can reflect math-pipeline pressure or dependencies rather than throughput alone. The largest descriptive phase equivalent is 7.4124 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a compute-only causal arm and tile ablation on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 7.4124 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: mma is 4.352% of the samples at decode 32 full; the time in MMA is the floor's own work, so a share here says the kernel is doing its math, not where an excess is. The kernel's whole achievable gap at that shape is 33.1152 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the tensor-core (wgmma) instructions; this is the useful math of the kernel.
  - falsifier: compute-only arm (loads kept, MMA issue removed) at decode 32 full: if MMA is the limiter the slot should fall by about 7.4124 µs; if it barely moves the kernel is bound by the loads or the barriers instead.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Tensor-core instructions perform the required dot products; sampled issue or scoreboard waits do not measure exclusive arithmetic latency. Maximum sampled share among the row's members is 4.352%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a diagnostic MMA-ablation bytes-only arm preserving address streams, operand conversion and barrier traffic on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 170.321 us; a repeatable reduction below that same 170.321 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'mma': warps issuing or waiting on tensor-core MMA.
  - falsifier: compute-only arm (operands from shared memory/registers, no global loads) of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 78: GROUP phase/o/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 0.1431 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.1431 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 3.021% of the samples at decode 32 sliding; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at decode 32 sliding: if staging is the limiter the slot should stay near 0.1431 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 3.021%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.736 us; a repeatable reduction below that same 4.736 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 79: GROUP phase/pooler/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 0.817 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.817 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 4.507% of the samples at decode 16 sliding; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at decode 16 sliding: if staging is the limiter the slot should stay near 0.817 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 4.507%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 18.128 us; a repeatable reduction below that same 18.128 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 80: GROUP phase/moe/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 2.9593 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 2.9593 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 3.358% of the samples at decode 32 full; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost. The kernel's whole achievable gap at that shape is 22.9834 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at decode 32 full: if staging is the limiter the slot should stay near 2.9593 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 3.358%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 88.128 us; a repeatable reduction below that same 88.128 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 81: GROUP phase/unpooler/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 0.6027 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.6027 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 4.176% of the samples at decode 32 full; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at decode 32 full: if staging is the limiter the slot should stay near 0.6027 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 4.176%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 14.432 us; a repeatable reduction below that same 14.432 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 82: GROUP phase/qkv/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 0.2395 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.2395 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 2.108% of the samples at decode 32 full; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs. The kernel's whole achievable gap at that shape is 1.7138 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at decode 32 full: if the store is pure floor the slot should fall by about 0.2395 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 2.108%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 11.36 us; a repeatable reduction below that same 11.36 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 83: GROUP phase/attn/atomics_merge [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=other, codex=sync_removal, kernellab=other); confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that atomics_merge work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at atomic/merge work, suggesting reduction serialization or contention without measuring a causal saving. The largest descriptive phase equivalent is 0.0467 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a causal ablation of the atomic merge on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0467 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: atomics_merge is 0.935% of the samples at decode 1 sliding: the merge is a serialization point whose cost depends on the split count, and a sample share does not give its time. The kernel's whole achievable gap at that shape is 4.3277 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the split-K/stream-K reduction atomics that merge partial tiles.
  - falsifier: stamps brackets around the merge at decode 1 sliding: if the merge is serialized it should measure about 0.0467 µs and drop when the split count is halved; if it stays flat the samples are not merge time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Counters, publication, last-arriver selection and split-result coordination connect independent work items; the instruction label is not the duration of a global phase. Maximum sampled share among the row's members is 0.935%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a diagnostic coordination-ablation arm with pre-established dependencies and stamps around merge publication, followed by a correct reduced-counter implementation on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.992 us; a repeatable reduction below that same 4.992 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'atomics_merge': split partial merge via atomics.
  - falsifier: ablation arm with the merge replaced by a plain store of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 84: GROUP phase/o/mma [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that mma work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at matrix-math instructions, which can reflect math-pipeline pressure or dependencies rather than throughput alone. The largest descriptive phase equivalent is 0.4548 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a compute-only causal arm and tile ablation on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.4548 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: mma is 10.85% of the samples at decode 32 full; the time in MMA is the floor's own work, so a share here says the kernel is doing its math, not where an excess is. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples issuing the tensor-core (wgmma) instructions; this is the useful math of the kernel.
  - falsifier: compute-only arm (loads kept, MMA issue removed) at decode 32 full: if MMA is the limiter the slot should fall by about 0.4548 µs; if it barely moves the kernel is bound by the loads or the barriers instead.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Tensor-core instructions perform the required dot products; sampled issue or scoreboard waits do not measure exclusive arithmetic latency. Maximum sampled share among the row's members is 10.85%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a diagnostic MMA-ablation bytes-only arm preserving address streams, operand conversion and barrier traffic on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.192 us; a repeatable reduction below that same 4.192 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'mma': warps issuing or waiting on tensor-core MMA.
  - falsifier: compute-only arm (operands from shared memory/registers, no global loads) of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 85: GROUP phase/pooler/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 0.1853 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.1853 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 1.361% of the samples at decode 32 full; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at decode 32 full: if the store is pure floor the slot should fall by about 0.1853 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 1.361%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 13.616 us; a repeatable reduction below that same 13.616 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 86: GROUP phase/moe/load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at global loads, consistent with memory-latency exposure but insufficient to establish a bandwidth bound. The largest descriptive phase equivalent is 0.2078 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for global traffic on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.2078 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: load is 0.939% of the samples at decode 1 sliding: issuing loads is the stream the floor is built from, so this bucket is the work, not an excess. The kernel's whole achievable gap at that shape is 8.1996 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the global loads of the kernel's weight/activation stream.
  - falsifier: bytes-only arm (the same loads with the MMA and the epilogue removed) at decode 1 sliding: the slot should fall to about 0.2078 µs if the loads are the floor; if it falls further the bytes were not the limit.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Global load instructions fetch weights, metadata or activations; asynchronous transport and its waits may be sampled elsewhere. Maximum sampled share among the row's members is 0.939%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a bytes-only arm preserving addresses, transaction widths and stage dependencies, paired with a compute-only arm on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 22.128 us; a repeatable reduction below that same 22.128 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'load': warps waiting on global/TMA loads.
  - falsifier: bytes-only arm (same loads, no math) of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 87: GROUP phase/unpooler/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 0.1367 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.1367 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 0.947% of the samples at decode 32 full; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at decode 32 full: if the store is pure floor the slot should fall by about 0.1367 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 0.947%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 14.432 us; a repeatable reduction below that same 14.432 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 88: GROUP phase/o/load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at global loads, consistent with memory-latency exposure but insufficient to establish a bandwidth bound. The largest descriptive phase equivalent is 0.0076 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a bytes-only causal arm for global traffic on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0076 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: load is 0.145% of the samples at decode 1 sliding: issuing loads is the stream the floor is built from, so this bucket is the work, not an excess. The kernel's whole achievable gap at that shape is 0.4666 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the global loads of the kernel's weight/activation stream.
  - falsifier: bytes-only arm (the same loads with the MMA and the epilogue removed) at decode 1 sliding: the slot should fall to about 0.0076 µs if the loads are the floor; if it falls further the bytes were not the limit.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Global load instructions fetch weights, metadata or activations; asynchronous transport and its waits may be sampled elsewhere. Maximum sampled share among the row's members is 0.145%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a bytes-only arm preserving addresses, transaction widths and stage dependencies, paired with a compute-only arm on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 5.232 us; a repeatable reduction below that same 5.232 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'load': warps waiting on global/TMA loads.
  - falsifier: bytes-only arm (same loads, no math) of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 89: GROUP phase/pooler/atomics_merge [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=other, codex=sync_removal, kernellab=other); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that atomics_merge work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at atomic/merge work, suggesting reduction serialization or contention without measuring a causal saving. The largest descriptive phase equivalent is 0.0609 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation of the atomic merge on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0609 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: atomics_merge is 0.358% of the samples at decode 1 sliding: the merge is a serialization point whose cost depends on the split count, and a sample share does not give its time. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples in the split-K/stream-K reduction atomics that merge partial tiles.
  - falsifier: stamps brackets around the merge at decode 1 sliding: if the merge is serialized it should measure about 0.0609 µs and drop when the split count is halved; if it stays flat the samples are not merge time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Counters, publication, last-arriver selection and split-result coordination connect independent work items; the instruction label is not the duration of a global phase. Maximum sampled share among the row's members is 0.358%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a diagnostic coordination-ablation arm with pre-established dependencies and stamps around merge publication, followed by a correct reduced-counter implementation on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 17.008 us; a repeatable reduction below that same 17.008 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'atomics_merge': split partial merge via atomics.
  - falsifier: ablation arm with the merge replaced by a plain store of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 90: GROUP phase/moe/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 0.378 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.378 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 0.694% of the samples at decode 1 sliding; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs. The kernel's whole achievable gap at that shape is 8.1996 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at decode 1 sliding: if the store is pure floor the slot should fall by about 0.1536 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 0.694%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 22.128 us; a repeatable reduction below that same 22.128 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 91: GROUP phase/unpooler/pdl_wait [(all shapes)]

cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that pdl_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at grid-dependency waits, consistent with predecessor latency exposed at kernel entry but not a measurement of removable wait. The largest descriptive phase equivalent is 0.0161 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a barrier-removed causal arm for the dependency wait on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0161 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: pdl_wait is 0.421% of samples at verify 1 sliding under ncu, which serializes the graph and hides the real wait; the phase is dependency time by definition, and a share cannot size it. The kernel's whole achievable gap at that shape is 0.8326 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples inside griddepcontrol.wait, i.e. resident CTAs waiting for the predecessor's grid to complete.
  - falsifier: stamps arm on the same phase at verify 1 sliding: under a graph replay the wait should measure about 0.0151 µs or more; if it stamps near zero the ncu bucket is an artifact of the serialized replay.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: The GDC wait protects reads of prior-node outputs. PC sampling of that instruction is neither a direct wait stopwatch nor an end-to-end saving. Maximum sampled share among the row's members is 0.421%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a causal stamps arm immediately bracketing GDC wait, paired with a dependency-satisfied control retaining the same launch geometry on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 3.584 us; a repeatable reduction below that same 3.584 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'pdl_wait': CTAs sitting in griddepcontrol.wait for the previous kernel.
  - falsifier: kernel-removed arm of the previous kernel plus stamps at griddepcontrol.wait of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 92: GROUP phase/o/pdl_wait [(all shapes)]

cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that pdl_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at grid-dependency waits, consistent with predecessor latency exposed at kernel entry but not a measurement of removable wait. The largest descriptive phase equivalent is 0.0123 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a barrier-removed causal arm for the dependency wait on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0123 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: pdl_wait is 0.293% of samples at decode 32 full under ncu, which serializes the graph and hides the real wait; the phase is dependency time by definition, and a share cannot size it. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples inside griddepcontrol.wait, i.e. resident CTAs waiting for the predecessor's grid to complete.
  - falsifier: stamps arm on the same phase at decode 32 full: under a graph replay the wait should measure about 0.0123 µs or more; if it stamps near zero the ncu bucket is an artifact of the serialized replay.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: The GDC wait protects reads of prior-node outputs. PC sampling of that instruction is neither a direct wait stopwatch nor an end-to-end saving. Maximum sampled share among the row's members is 0.293%; it is not an exclusive time. The compressed BF16 output projection streams a staged ring, performs tensor-core accumulation and row reduction, and releases the following residual/pooler path.
  - falsifier: Run a causal stamps arm immediately bracketing GDC wait, paired with a dependency-satisfied control retaining the same launch geometry on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.192 us; a repeatable reduction below that same 4.192 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Attention output projection (sk2 skinny GEMM) streaming the o weight; floor is those bytes. This row is the ncu PC-sampling phase 'pdl_wait': CTAs sitting in griddepcontrol.wait for the previous kernel.
  - falsifier: kernel-removed arm of the previous kernel plus stamps at griddepcontrol.wait of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 93: GROUP phase/pooler/load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at global loads, consistent with memory-latency exposure but insufficient to establish a bandwidth bound. The largest descriptive phase equivalent is 0.0337 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for global traffic on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0337 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: load is 0.246% of the samples at decode 32 sliding: issuing loads is the stream the floor is built from, so this bucket is the work, not an excess. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples issuing the global loads of the kernel's weight/activation stream.
  - falsifier: bytes-only arm (the same loads with the MMA and the epilogue removed) at decode 32 sliding: the slot should fall to about 0.0337 µs if the loads are the floor; if it falls further the bytes were not the limit.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving. The larger decode batch has a role-identity conflict: bfp_SK2_CONFIGS and _after_attention identify pooler32_r144 before routing/MoE, but the table tags that node unpooler; unpooler32_r144 after MoE is tagged pooler. The projection byte floors happen to match. Values are retained literally; role-specific optimization must follow the source call site.
  - mechanism: Global load instructions fetch weights, metadata or activations; asynchronous transport and its waits may be sampled elsewhere. Maximum sampled share among the row's members is 0.246%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a bytes-only arm preserving addresses, transaction widths and stage dependencies, paired with a compute-only arm on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 13.68 us; a repeatable reduction below that same 13.68 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'load': warps waiting on global/TMA loads.
  - falsifier: bytes-only arm (same loads, no math) of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 94: GROUP phase/pooler/pdl_wait [(all shapes)]

cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that pdl_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at grid-dependency waits, consistent with predecessor latency exposed at kernel entry but not a measurement of removable wait. The largest descriptive phase equivalent is 0.0088 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm for the dependency wait on batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0088 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: pdl_wait is 0.051% of samples at decode 1 sliding under ncu, which serializes the graph and hides the real wait; the phase is dependency time by definition, and a share cannot size it. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples inside griddepcontrol.wait, i.e. resident CTAs waiting for the predecessor's grid to complete.
  - falsifier: stamps arm on the same phase at decode 1 sliding: under a graph replay the wait should measure about 0.0087 µs or more; if it stamps near zero the ncu bucket is an artifact of the serialized replay.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: The GDC wait protects reads of prior-node outputs. PC sampling of that instruction is neither a direct wait stopwatch nor an end-to-end saving. Maximum sampled share among the row's members is 0.051%; it is not an exclusive time. The input projection streams BF16 weights; on small shapes the same launch also computes the router and selection/norm coordination.
  - falsifier: Run a causal stamps arm immediately bracketing GDC wait, paired with a dependency-satisfied control retaining the same launch geometry on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 17.008 us; a repeatable reduction below that same 17.008 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'pooler' projection before the MoE (sk2 skinny GEMM; router folded in at some shapes per the table note) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'pdl_wait': CTAs sitting in griddepcontrol.wait for the previous kernel.
  - falsifier: kernel-removed arm of the previous kernel plus stamps at griddepcontrol.wait of the pooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 95: GROUP phase/attn/dequant [(all shapes)]

cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that dequant work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places recurrent stalls in dequantization instructions; their share-derived time can overlap loads, matrix math, and other work. The largest descriptive phase equivalent is 32.1089 us; it is not a floor or guaranteed saving. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a compute-only causal arm and preserving-output dequantization ablation on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 32.1089 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the dequant bucket is 18.852% of the samples at decode 32 full; read as time that share x clean is 32.1089 µs, the wrong size for a section that overlaps the weight fetch, and the table gives the bucket no floor, so it sizes no cut. The kernel's whole achievable gap at that shape is 33.1152 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the code that expands the stored low-precision weights/activations to BF16 before the MMA; this is conversion ALU and issue, not DRAM traffic.
  - falsifier: stamps brackets around the dequant loop at decode 32 full: if the bucket is real serialized work the bracket should measure about 32.1089 µs; if it measures a small fraction of that the samples are waiting inside the loop, not converting.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Bit extraction, permutation and conversion reconstruct operands. In the experts this includes NVFP4 decode; in compressed BF16 projections it includes exact reconstruction and escapes; router conversions are not evidence of lossy weights. Maximum sampled share among the row's members is 18.852%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a diagnostic compute-only/decode-ablation arm retaining the same byte traffic and staging but substituting ready operand fragments on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 170.321 us; a repeatable reduction below that same 170.321 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'dequant': unpacking int4/FP8 to BF16 before the MMA.
  - falsifier: compute-only arm (dequant + MMA on resident data) of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 96: GROUP phase/glue/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 0.93 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.93 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 18.75% of the samples at verify 1 sliding; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at verify 1 sliding: if staging is the limiter the slot should stay near 0.93 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 18.75%; it is not an exclusive time. Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.96 us; a repeatable reduction below that same 4.96 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the glue kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 97: GROUP phase/glue/load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at global loads, consistent with memory-latency exposure but insufficient to establish a bandwidth bound. The largest descriptive phase equivalent is 0.1013 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence.
  - falsifier: Run a bytes-only causal arm for global traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.1013 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: load is 2.564% of the samples at decode 32 full: issuing loads is the stream the floor is built from, so this bucket is the work, not an excess.
  - mechanism: PC samples issuing the global loads of the kernel's weight/activation stream.
  - falsifier: bytes-only arm (the same loads with the MMA and the epilogue removed) at decode 32 full: the slot should fall to about 0.1013 µs if the loads are the floor; if it falls further the bytes were not the limit.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Global load instructions fetch weights, metadata or activations; asynchronous transport and its waits may be sampled elsewhere. Maximum sampled share among the row's members is 2.564%; it is not an exclusive time. Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Run a bytes-only arm preserving addresses, transaction widths and stage dependencies, paired with a compute-only arm on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 3.952 us; a repeatable reduction below that same 3.952 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny. This row is the ncu PC-sampling phase 'load': warps waiting on global/TMA loads.
  - falsifier: bytes-only arm (same loads, no math) of the glue kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 98: GROUP phase/glue/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 0.15 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.15 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 3.279% of the samples at decode 16 sliding; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at decode 16 sliding: if the store is pure floor the slot should fall by about 0.15 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 3.279%; it is not an exclusive time. Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.576 us; a repeatable reduction below that same 4.576 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the glue kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 99: GROUP phase/glue/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: kimi, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 0.075 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence.
  - falsifier: Run a barrier-removed causal arm on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.075 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 1.639% of the samples at decode 16 sliding: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at decode 16 sliding: if the stall is real the barrier bracket should measure about 0.075 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 1.639%; it is not an exclusive time. Per-token kernels perform residual gates, row-wide normalization and routing reductions between projections; the trace includes explicit boundary and selection nodes.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.576 us; a repeatable reduction below that same 4.576 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Activation-only boundary kernels (_boundary1, _boundary2, _route_split; components 'acts' in the table): elementwise / normalization / routing-split work on BF16 activations between the projections, no weight reads, so the bytes floor is tiny. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the glue kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 100: GROUP phase/qkv/load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at global loads, consistent with memory-latency exposure but insufficient to establish a bandwidth bound. The largest descriptive phase equivalent is 0.0272 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for global traffic on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0272 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: load is 0.265% of the samples at decode 16 sliding: issuing loads is the stream the floor is built from, so this bucket is the work, not an excess. The kernel's whole achievable gap at that shape is 0.6098 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the global loads of the kernel's weight/activation stream.
  - falsifier: bytes-only arm (the same loads with the MMA and the epilogue removed) at decode 16 sliding: the slot should fall to about 0.0272 µs if the loads are the floor; if it falls further the bytes were not the limit.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Global load instructions fetch weights, metadata or activations; asynchronous transport and its waits may be sampled elsewhere. Maximum sampled share among the row's members is 0.265%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a bytes-only arm preserving addresses, transaction widths and stage dependencies, paired with a compute-only arm on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 10.256 us; a repeatable reduction below that same 10.256 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'load': warps waiting on global/TMA loads.
  - falsifier: bytes-only arm (same loads, no math) of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 101: GROUP phase/attn/load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at global loads, consistent with memory-latency exposure but insufficient to establish a bandwidth bound. The largest descriptive phase equivalent is 1.5635 us; it is not a floor or guaranteed saving. Sparse warp-stall sampling affects at least one represented shape, so that attribution is low confidence. The other bucket dominates at least one represented shape, limiting attribution there.
  - falsifier: Run a bytes-only causal arm for global traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.5635 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: load is 1.693% of the samples at decode 32 sliding: issuing loads is the stream the floor is built from, so this bucket is the work, not an excess. The kernel's whole achievable gap at that shape is 5.6682 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the global loads of the kernel's weight/activation stream.
  - falsifier: bytes-only arm (the same loads with the MMA and the epilogue removed) at decode 32 sliding: the slot should fall to about 0.1715 µs if the loads are the floor; if it falls further the bytes were not the limit.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Global load instructions fetch weights, metadata or activations; asynchronous transport and its waits may be sampled elsewhere. Maximum sampled share among the row's members is 1.693%; it is not an exclusive time. The fused kernel prepares queries and new cache entries, traverses paged FP8 keys and values, performs dense attention, merges split partials, and applies norm and gate.
  - falsifier: Run a bytes-only arm preserving addresses, transaction widths and stage dependencies, paired with a compute-only arm on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 10.128 us; a repeatable reduction below that same 10.128 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: FP8-KV decode attention (attn_kernel): every key is read (whole context on the full layer, the window on sliding layers), split partials are merged. The floor is the K/V bytes at stream bandwidth. This row is the ncu PC-sampling phase 'load': warps waiting on global/TMA loads.
  - falsifier: bytes-only arm (same loads, no math) of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 102: GROUP phase/unpooler/load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=layout_repack, kernellab=fewer_bytes); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at global loads, consistent with memory-latency exposure but insufficient to establish a bandwidth bound. The largest descriptive phase equivalent is 0.0087 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for global traffic on batch=16 ctx=80000 layer=sliding load=decode 16 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0087 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: load is 0.064% of the samples at decode 16 sliding: issuing loads is the stream the floor is built from, so this bucket is the work, not an excess. It is larger than the kernel's whole achievable gap (0 µs), which is itself proof that the product is not a serialized time.
  - mechanism: PC samples issuing the global loads of the kernel's weight/activation stream.
  - falsifier: bytes-only arm (the same loads with the MMA and the epilogue removed) at decode 16 sliding: the slot should fall to about 0.0087 µs if the loads are the floor; if it falls further the bytes were not the limit.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Global load instructions fetch weights, metadata or activations; asynchronous transport and its waits may be sampled elsewhere. Maximum sampled share among the row's members is 0.064%; it is not an exclusive time. The output projection streams BF16 weights; the source dispatch uses the prescribed sliced output on small token counts.
  - falsifier: Run a bytes-only arm preserving addresses, transaction widths and stage dependencies, paired with a compute-only arm on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 13.568 us; a repeatable reduction below that same 13.568 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Dense 'unpooler' projection after the MoE (sk2 skinny GEMM) streaming its BF16 weight; floor is those bytes. This row is the ncu PC-sampling phase 'load': warps waiting on global/TMA loads.
  - falsifier: bytes-only arm (same loads, no math) of the unpooler kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 103: GROUP phase/moe/atomics_merge [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=other, codex=sync_removal, kernellab=other); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that atomics_merge work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at atomic/merge work, suggesting reduction serialization or contention without measuring a causal saving. The largest descriptive phase equivalent is 0.2874 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation of the atomic merge on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.2874 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: atomics_merge is 0.317% of the samples at decode 32 sliding: the merge is a serialization point whose cost depends on the split count, and a sample share does not give its time. The kernel's whole achievable gap at that shape is 25.5114 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the split-K/stream-K reduction atomics that merge partial tiles.
  - falsifier: stamps brackets around the merge at decode 32 sliding: if the merge is serialized it should measure about 0.2874 µs and drop when the split count is halved; if it stays flat the samples are not merge time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Counters, publication, last-arriver selection and split-result coordination connect independent work items; the instruction label is not the duration of a global phase. Maximum sampled share among the row's members is 0.317%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a diagnostic coordination-ablation arm with pre-established dependencies and stamps around merge publication, followed by a correct reduced-counter implementation on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 90.656 us; a repeatable reduction below that same 90.656 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'atomics_merge': split partial merge via atomics.
  - falsifier: ablation arm with the merge replaced by a plain store of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 104: GROUP phase/moe/pdl_wait [(all shapes)]

cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that pdl_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at grid-dependency waits, consistent with predecessor latency exposed at kernel entry but not a measurement of removable wait. The largest descriptive phase equivalent is 0.0091 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm for the dependency wait on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0091 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: pdl_wait is 0.011% of samples at decode 16 sliding under ncu, which serializes the graph and hides the real wait; the phase is dependency time by definition, and a share cannot size it. The kernel's whole achievable gap at that shape is 13.1114 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples inside griddepcontrol.wait, i.e. resident CTAs waiting for the predecessor's grid to complete.
  - falsifier: stamps arm on the same phase at decode 16 sliding: under a graph replay the wait should measure about 0.0086 µs or more; if it stamps near zero the ncu bucket is an artifact of the serialized replay.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: The GDC wait protects reads of prior-node outputs. PC sampling of that instruction is neither a direct wait stopwatch nor an end-to-end saving. Maximum sampled share among the row's members is 0.011%; it is not an exclusive time. A persistent grid routes tokens to local experts, decodes NVFP4 weights, computes the expert projections and activation, coordinates intermediate publication, normalizes and combines routed outputs.
  - falsifier: Run a causal stamps arm immediately bracketing GDC wait, paired with a dependency-satisfied control retaining the same launch geometry on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 78.256 us; a repeatable reduction below that same 78.256 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Fused W4A16 MoE kernel (moe_fused): after griddepcontrol.wait it counts routed tokens per expert, cuts the touched experts into skinny/fat jobs shared across CTAs, and streams packed int4 expert weights through a TMA + mbarrier ring into wgmma or skinny dot paths. The floor is the bytes of the experts the real routing touched, at stream bandwidth. This row is the ncu PC-sampling phase 'pdl_wait': CTAs sitting in griddepcontrol.wait for the previous kernel.
  - falsifier: kernel-removed arm of the previous kernel plus stamps at griddepcontrol.wait of the moe kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 105: GROUP phase/router/other [(all shapes)]

confidence low: kimi, deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that other work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: The mixed other bucket prevents a specific SASS-level hardware attribution and can conceal several unrelated critical paths. The largest descriptive phase equivalent is 1.7842 us; it is not a floor or guaranteed saving.
  - falsifier: Run a causal ablation after source-level attribution of the mixed bucket on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.7842 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: 'other' is 36.441% of the samples at decode 32 sliding: an unattributed bucket cannot be a cause, and read as time it would be 1.7842 µs of unknown work. The kernel's whole achievable gap at that shape is 2.1446 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples the classifier could not attribute to a named section; a large 'other' bucket means the phase split is incomplete, not that the kernel is idle.
  - falsifier: instruction-level stamps over the 'other' range at decode 32 sliding: if the bucket hides real work a bracket should measure about 1.7842 µs; if the brackets come out empty the samples are issue stalls, not a section.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Unclassified SASS covers address/control work, reductions, prologues and stalls charged to those instructions; it is not a separable algorithmic phase. Maximum sampled share among the row's members is 36.441%; it is not an exclusive time. A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.896 us; a repeatable reduction below that same 4.896 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes. This row is the ncu PC-sampling phase 'other': PC samples not in any named phase (prologue, scheduling, misc).
  - falsifier: stamps arm splitting the kernel into prologue / main / tail of the router kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 106: GROUP phase/router/barrier_wait [(all shapes)]

cut_kind differs (kimi=sync_removal, deepseek=overlap_hide, codex=overlap_hide, kernellab=sync_removal); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that barrier_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places warp stalls at barrier instructions, locating synchronization or dependency exposure rather than measuring its elapsed critical-path cost. The largest descriptive phase equivalent is 1.4525 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.4525 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: barrier_wait is 29.661% of the samples at decode 32 sliding: warps sit at a stage barrier while another stage finishes, i.e. the pipeline is imbalanced. The share is a stall indicator, not a time, and the row has no floor. The kernel's whole achievable gap at that shape is 2.1446 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples inside the barrier/mbarrier waits that separate the load, convert and MMA stages of the pipeline.
  - falsifier: stamps brackets around the barrier at decode 32 sliding: if the stall is real the barrier bracket should measure about 1.4522 µs and shrink when the stage buffers are doubled; if it stays flat the samples are not barrier time.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Sampled barrier/poll instructions wait on operand readiness, stage reuse or inter-CTA publication; producer latency can be charged here. Maximum sampled share among the row's members is 29.661%; it is not an exclusive time. A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Run a diagnostic barrier-removed arm only after supplying already-ready operands and preserving all other work; compare with stamps around the original waits on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.896 us; a repeatable reduction below that same 4.896 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `sync_removal`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes. This row is the ncu PC-sampling phase 'barrier_wait': warps parked at mbarrier/__syncthreads waits.
  - falsifier: barrier-removed timing arm (results discarded) of the router kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 107: GROUP phase/router/mma [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=tile_occupancy, deepseek=none, codex=tile_occupancy, kernellab=tile_occupancy); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that mma work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at matrix-math instructions, which can reflect math-pipeline pressure or dependencies rather than throughput alone. The largest descriptive phase equivalent is 1.3204 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and tile ablation on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 1.3204 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: mma is 26.882% of the samples at decode 32 full; the time in MMA is the floor's own work, so a share here says the kernel is doing its math, not where an excess is. The kernel's whole achievable gap at that shape is 2.1606 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples issuing the tensor-core (wgmma) instructions; this is the useful math of the kernel.
  - falsifier: compute-only arm (loads kept, MMA issue removed) at decode 32 full: if MMA is the limiter the slot should fall by about 1.3204 µs; if it barely moves the kernel is bound by the loads or the barriers instead.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Tensor-core instructions perform the required dot products; sampled issue or scoreboard waits do not measure exclusive arithmetic latency. Maximum sampled share among the row's members is 26.882%; it is not an exclusive time. A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Run a diagnostic MMA-ablation bytes-only arm preserving address streams, operand conversion and barrier traffic on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.912 us; a repeatable reduction below that same 4.912 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `tile_occupancy`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes. This row is the ncu PC-sampling phase 'mma': warps issuing or waiting on tensor-core MMA.
  - falsifier: compute-only arm (operands from shared memory/registers, no global loads) of the router kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 108: GROUP phase/router/smem_load [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=overlap_hide, codex=layout_repack, kernellab=layout_repack); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that smem_load work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at shared-memory loads, locating local data movement or dependencies rather than proving a DRAM-bandwidth limit. The largest descriptive phase equivalent is 0.3433 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for shared-memory traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.3433 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: smem_load is 6.989% of the samples at decode 32 full; staging overlaps the MMA when the pipeline is deep enough, so a share here is not by itself a serialized cost. The kernel's whole achievable gap at that shape is 2.1606 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the smem staging path (global-to-smem copies, ldmatrix, and the waits on them).
  - falsifier: bytes-only arm (loads kept, MMA removed) at decode 32 full: if staging is the limiter the slot should stay near 0.3433 µs; if it drops to the load-only time the staging was already hidden.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Shared-memory operand loads, fragment layout and row-reduction reads feed arithmetic; bank conflicts or synchronization may be charged to these instructions. Maximum sampled share among the row's members is 6.989%; it is not an exclusive time. A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.912 us; a repeatable reduction below that same 4.912 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes. This row is the ncu PC-sampling phase 'smem_load': shared-memory reads feeding the math.
  - falsifier: compute-only arm (resident data, shared-memory path kept) of the router kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 109: GROUP phase/router/dequant [(all shapes)]

cut_kind differs (kimi=fewer_flops, deepseek=overlap_hide, codex=layout_repack, kernellab=other); confidence low: codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_flops`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that dequant work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places recurrent stalls in dequantization instructions; their share-derived time can overlap loads, matrix math, and other work. The largest descriptive phase equivalent is 0.2213 us; it is not a floor or guaranteed saving.
  - falsifier: Run a compute-only causal arm and preserving-output dequantization ablation on batch=32 ctx=80000 layer=sliding load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.2213 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: the dequant bucket is 4.52% of the samples at decode 32 sliding; read as time that share x clean is 0.2213 µs, the wrong size for a section that overlaps the weight fetch, and the table gives the bucket no floor, so it sizes no cut. The kernel's whole achievable gap at that shape is 2.1446 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples in the code that expands the stored low-precision weights/activations to BF16 before the MMA; this is conversion ALU and issue, not DRAM traffic.
  - falsifier: stamps brackets around the dequant loop at decode 32 sliding: if the bucket is real serialized work the bracket should measure about 0.2213 µs; if it measures a small fraction of that the samples are waiting inside the loop, not converting.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `layout_repack`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Bit extraction, permutation and conversion reconstruct operands. In the experts this includes NVFP4 decode; in compressed BF16 projections it includes exact reconstruction and escapes; router conversions are not evidence of lossy weights. Maximum sampled share among the row's members is 4.52%; it is not an exclusive time. A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Run a diagnostic compute-only/decode-ablation arm retaining the same byte traffic and staging but substituting ready operand fragments on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.896 us; a repeatable reduction below that same 4.896 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `other`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes. This row is the ncu PC-sampling phase 'dequant': unpacking int4/FP8 to BF16 before the MMA.
  - falsifier: compute-only arm (dequant + MMA on resident data) of the router kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 110: GROUP phase/router/epilogue_store [(all shapes)]

needed differs (kimi=unknown, deepseek=needed, codex=unknown, kernellab=unknown); cut_kind differs (kimi=fewer_bytes, deepseek=none, codex=fuse_fewer_launches, kernellab=fuse_fewer_launches); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fewer_bytes`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that epilogue_store work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at epilogue stores, locating writeback pressure without proving that stores serialize the kernel. The largest descriptive phase equivalent is 0.0264 us; it is not a floor or guaranteed saving.
  - falsifier: Run a bytes-only causal arm for epilogue traffic on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0264 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `needed`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: epilogue_store is 0.538% of the samples at decode 32 full; the store bytes are part of the floor, so a share here is required work unless the store is wider than the tensor needs. The kernel's whole achievable gap at that shape is 2.1606 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples storing the kernel's result to global memory.
  - falsifier: bytes-only arm with the epilogue store removed at decode 32 full: if the store is pure floor the slot should fall by about 0.0264 µs; a larger drop means the store is costing more than its bytes.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: Output and intermediate stores publish the accumulated results; drain and dependency costs may overlap other warps and later nodes. Maximum sampled share among the row's members is 0.538%; it is not an exclusive time. A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Run a diagnostic store-ablation arm preserving arithmetic, then a correct within-replay producer/consumer fusion on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.912 us; a repeatable reduction below that same 4.912 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `fuse_fewer_launches`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes. This row is the ncu PC-sampling phase 'epilogue_store': writing outputs in the epilogue.
  - falsifier: ablation arm with the epilogue store removed of the router kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 111: GROUP phase/router/pdl_wait [(all shapes)]

cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that pdl_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at grid-dependency waits, consistent with predecessor latency exposed at kernel entry but not a measurement of removable wait. The largest descriptive phase equivalent is 0.0132 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm for the dependency wait on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0132 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: pdl_wait is 0.269% of samples at decode 32 full under ncu, which serializes the graph and hides the real wait; the phase is dependency time by definition, and a share cannot size it. The kernel's whole achievable gap at that shape is 2.1606 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples inside griddepcontrol.wait, i.e. resident CTAs waiting for the predecessor's grid to complete.
  - falsifier: stamps arm on the same phase at decode 32 full: under a graph replay the wait should measure about 0.0132 µs or more; if it stamps near zero the ncu bucket is an artifact of the serialized replay.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: The GDC wait protects reads of prior-node outputs. PC sampling of that instruction is neither a direct wait stopwatch nor an end-to-end saving. Maximum sampled share among the row's members is 0.269%; it is not an exclusive time. A separate small-output GEMM streams the FP32 router as BF16 hi and lo operands with FP32 accumulation, then hands logits to selection.
  - falsifier: Run a causal stamps arm immediately bracketing GDC wait, paired with a dependency-satisfied control retaining the same launch geometry on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 4.912 us; a repeatable reduction below that same 4.912 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: Router GEMM as its own sk2 kernel (only at the batch-32 shapes; folded into the pooler elsewhere); floor is the router weight bytes. This row is the ncu PC-sampling phase 'pdl_wait': CTAs sitting in griddepcontrol.wait for the previous kernel.
  - falsifier: kernel-removed arm of the previous kernel plus stamps at griddepcontrol.wait of the router kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

### row 112: GROUP phase/qkv/pdl_wait [(all shapes)]

cut_kind differs (kimi=overlap_hide, deepseek=none, codex=overlap_hide, kernellab=overlap_hide); confidence low: deepseek, codex, kernellab

- **kimi**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `medium`, est_us None (None), rule_risk none
  - why_lost: The untested hypothesis is that pdl_wait work is exposed on the kernel critical path; the NCU share alone cannot establish removable latency.
  - mechanism: NCU PC sampling places stalls at grid-dependency waits, consistent with predecessor latency exposed at kernel entry but not a measurement of removable wait. The largest descriptive phase equivalent is 0.0133 us; it is not a floor or guaranteed saving.
  - falsifier: Run a barrier-removed causal arm for the dependency wait on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is a whole-kernel reduction above replay noise and bounded by the descriptive 0.0133 us phase equivalent, while no reduction falsifies critical-path control. This bound is not a promised saving.
- **deepseek**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `none`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: pdl_wait is 0.117% of samples at decode 32 full under ncu, which serializes the graph and hides the real wait; the phase is dependency time by definition, and a share cannot size it. The kernel's whole achievable gap at that shape is 1.7138 µs, so the product is at most part of the excess and still not a section time.
  - mechanism: PC samples inside griddepcontrol.wait, i.e. resident CTAs waiting for the predecessor's grid to complete.
  - falsifier: stamps arm on the same phase at decode 32 full: under a graph replay the wait should measure about 0.0133 µs or more; if it stamps near zero the ncu bucket is an artifact of the serialized replay.
- **codex**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Whether this instruction class is exposed on the critical path is untested. Sampling weights and stalls can overlap transport, arithmetic and neighboring-node work; they do not identify the cause of kernel excess or an additive saving.
  - mechanism: The GDC wait protects reads of prior-node outputs. PC sampling of that instruction is neither a direct wait stopwatch nor an end-to-end saving. Maximum sampled share among the row's members is 0.117%; it is not an exclusive time. Losslessly compressed BF16 weight tiles and escape corrections feed shared-memory fragments and tensor-core accumulation before the fused attention consumer.
  - falsifier: Run a causal stamps arm immediately bracketing GDC wait, paired with a dependency-satisfied control retaining the same launch geometry on the cited representative shape. If this class is hidden or useful work rather than exposed excess, the full-kernel control should stay near 11.36 us; a repeatable reduction below that same 11.36 us control would demonstrate exposed cost, provided a matched control rules out changed launch geometry, byte traffic or dependency structure. Check complete replay time as well. Diagnostic ablations are not valid final implementations.
- **kernellab**: why_kind `untested_hypothesis`, needed `unknown`, cut_kind `overlap_hide`, confidence `low`, est_us None (None), rule_risk none
  - why_lost: Share-only row: the table gives a share of samples, not a time. A share says where warps sit, not what would disappear if the phase went away, so no cause or size is claimed.
  - mechanism: QKV projection (sk2 skinny GEMM) streaming the BF16 QKV weight; floor is those weight bytes at stream bandwidth. This row is the ncu PC-sampling phase 'pdl_wait': CTAs sitting in griddepcontrol.wait for the previous kernel.
  - falsifier: kernel-removed arm of the previous kernel plus stamps at griddepcontrol.wait of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is hidden behind others and is not lost time.

## UNCONFIRMED / NO_VALID


## Invalid rows by reviewer (first reason)

- **kimi**: 0 invalid
- **deepseek**: 0 invalid
- **codex**: 0 invalid
- **kernellab**: 0 invalid
