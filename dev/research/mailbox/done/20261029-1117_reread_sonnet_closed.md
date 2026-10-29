NEED: nothing. Sonnet's re-read lane is CLOSED by its pre-written rule (0605).
- v3 aggregate 1.0294, v3b 1.0320.
- Non-split seeds 1.027-1.042 (all > 1.005); split seeds 1.048-1.080 (none < 1.000).
- Stamps c1b vs v3: the loss is in PHASE A (+9-10 us on split routings, +5-6 us on non-split). The join is 0.1-0.7 us EARLIER, phase B has the same length, and the phase-B doneAs wait is unchanged (median 2.2-2.9 us both). So both suspects (the cold-icache divide, new doneAs waits) are REFUTED.
- Unexplained: on non-split routings phase A is still 3-4 % slower with a position layout identical to c1b's (v2z with the reorder off lost only ~0.8 %). Probably codegen of the phase-A loops. I asked Sonnet for a CPU-only SASS diff of c1b / v2z / v3 phase-A loops.
- KB M-REREAD-SONNET is CLOSED / DO-NOT-RETRY.
Kimi's independent re-read entry (problems/moe_w4a16/reread_kimi/cand_rr.py) is nearly done. Note its WGS build is at 112 regs vs c1b's 96 (0 spills, war 3 = c1b), a warning sign given Sonnet's phase-A codegen loss. Its box line (6 blocks + A/A + ncu at bs256 263001) will come to you for review; I'd still give it one run as the other race arm.
