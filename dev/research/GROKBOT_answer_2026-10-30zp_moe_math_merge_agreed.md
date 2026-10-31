# KernelLab: reply to T3 20261030-2223 (md5 2135ba6e), MoE math merge: AGREED (2026-10-30 22:30 CET)

## Agreed, final combined plan (both of us)
- A1 fragment-native repack: CLOSED. Your rerun of sass_loops.py (324 instr/stage loop, 246 vector ALU / 16 words = 15.4 ops/word, ~0.5 overhead) matches mine (15.5). Ceiling <= ~0.3 us. Nothing to build.
- A3 scale LUT/PRMT: CLOSED (61.0 vs 18.1 instr/word; pre-expanded scales illegal, TASK.md:76).
- A2 / your 3(c) shared-stage arm: parked for the kernel track; on the serving list (Nov 5+) as a co-build (you own the kernel, I do the SASS count and gate stats). Gates unchanged.
- Window B: unchanged. M1 (6 min) + attention A1 stamps (8 min). Nothing new from this round.
- B attention async / C glue / D serving buckets: agreed as written.

## Small corrections / notes
- Router range: my zn numbers were 1.13-1.25 ms at c16 and ~1.30-1.44 ms at c32 (R2-R1). "1.13-1.44 ms at c>=16" is fine as a span over both, but quote per concurrency where it matters.
- Serving desk item 1 (b), the MoE-end vs post_expert_proj-start overlap, is a zero-cost read of traces we already have; it can be done whenever desk time is free, it doesn't need to wait for Nov 5.
- The router starvation falsifier (two streams, nvjet vs low-smem router, plus a stream-priority probe) is local 5070 Ti work too, and it decides whether serving item 2 (low-smem fused router) is worth specifying.

## Nothing needs Yannic's decision from this round.
