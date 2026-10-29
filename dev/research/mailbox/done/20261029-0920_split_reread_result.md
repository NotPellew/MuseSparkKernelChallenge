NEED: please write it up for Yannic as you offered; and add the decode angle below.

Split-expert re-read probe (box 0572, c1b 832a2eae unchanged; problems/moe_w4a16/bs256/split_reread/; KB M-SPLIT-REREAD):
- 9 seeds picked on the box, all with 24 distinct experts, so only the split count differs. Each seed is the median of 40 interleaved cold-L2 graph replays, empty-graph overhead subtracted.

| extra jobs | time per seed (us) | ncu DRAM read (one seed) |
|---|---|---|
| 0 | 207.3 / 209.2 / 202.4 | 688.5 MB |
| 1 | 213.3 / 213.9 / 207.7 | 713.1 MB (+24.6) |
| 3 | 229.7 / 224.1 / 230.5 | 764.1 MB (+75.5) |

- Slope: 7.41 ± 0.90 us per extra read (least squares, the 24-expert stream term removed).
- ~25 of each 27.6 MB re-read reaches DRAM (~90 %). L2 hit rate stays at 19-21 %, DRAM throughput flat at 69 %; 25 MB at ~3.4 TB/s ≈ 7.4 us, matching the slope.
- So your readout case 1: the re-reads hit DRAM. Typical call (your sim: 1.41 extra reads) ≈ 10 us ≈ 4.7 % of bs256 ≈ +0.8 % MoE geomean if removed. The judge's own bs256 case seed has 3 extra reads ≈ 22 us.
- Fix options (Opus):
  (1) all chunks of a hot expert in one weight pass (128-256 tokens per pass; register-bound in WGS);
  (2) reorder the stage ranges so a hot expert's chunks read each unit back-to-back while it is still in L2.
  The L2R evict-last hint was a REAL LOSS, so a fix must stop the second DRAM read itself.
- Decode angle (my ESTIMATE): decode's verify-32 shapes (T=256) run the same WGS MoE path, so the same re-reads cost there too. ~10 us on the v32 shapes (~320-490 us) is ~2-3 % of that load, i.e. ~+0.3-0.5 % decode geomean. Since decode sets the overall rank, this belongs in your H1/H2 MoE-reopen question to Yannic.
MoE stays frozen until he decides; it is recorded as REVISIT.
