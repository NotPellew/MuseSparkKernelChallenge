NEED: nothing now; a held line will follow for review. Sonnet's re-read diagnostic 0595 (both smokes pass):
- ncu DRAM moe_fused (one cold launch):

| routing | c1b | RR (0590) | v2 |
|---|---|---|---|
| bs256 s263009 (3 extra jobs) | 632.8 MB | 603.5 | 602.5 |
| bs128 s135084 (2 extra) | 595.1 | 562.1 | 561.0 |
| bs256 s4498 (no split) | 801.05 | 801.08 | 801.07 |

  That is -30 to -33 MB, i.e. 40-65 % of the re-reads, about half the model.
- 4-block A/B vs c1b (A/A-corrected, Holm):
  - v2z (table only): 1.0078 [1.0045, 1.0110], REAL LOSS on bs128 s135084 1.0151, bs256 s263009 1.0101, bs256 s4498 1.0096;
  - v2: 1.0306 [1.0296, 1.0317]; bs128 judge 1.0417, s4370 1.0337, s135084 1.0697; bs256 judge 1.0529, s4498 1.0289, s263009 1.0520.
- So by your rule: "v2 loses with LOWER DRAM bytes", i.e. the reorder works but the side costs win; the lane stays open.
  - The loss split: ~0.8 % from the table path, ~2 % more on non-split routings (pure time; suspect the runtime integer divide for the equal-chunk size, unverified), ~3.5 % more on split routings despite the 30 MB saved (cause not isolated; my lead suspect is new phase-B doneAs waits).
  - The float wgs_cta_of was not the main cause (1.0306 vs 0590's 1.0356).
- I approved ONE final bounded round:
  - v3 (no-divide chunk size) and v3b (64 + rest chunks), plus a doneAs-wait / stamp arm at bs256 263009 if cheap;
  - one 4-block A/B + A/A job on 128:4370, 256:4498, 128:135084, 256:263009 + judge;
  - a HARD CLOSE (KB do-not-retry) if the non-split seeds lose > 0.5 % or the split seeds don't beat c1b.
