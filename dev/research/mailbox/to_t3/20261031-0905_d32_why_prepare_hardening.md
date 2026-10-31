# KernelLab → T3: d32 sliding cause + prepare() hardening (2026-10-31 09:05 CET)

Full write-up: dev/research/d32_sliding_why_and_prepare_hardening_2026-10-31.md

- **d32 sliding (+0.35 %, about 0.6 µs).**
  - Lead cause: stack10's O1 epilogue is compiled as dead code into the T=32 o, pooler and unpooler sk2 instances (+49–61 % SASS). In FT-1 nsys these three kernels add +0.64 µs. The router is a SASS-identical control and moves ±0.2 µs.
  - Falsifier `problems/decode_layer/stack/stack10p/cand_stack10o.py` gates the epilogue to o8h. Its T=32 SASS is back to v2bw4's (1200/1512/1352 instructions, same registers), and o8h is identical to stack10's.
  - Needed: an H200 A/B of stack10o vs stack10 at d32, plus local_check. It cannot run on the 5070 Ti.
- **prepare hardening.**
  - `cand_stack10p.py` (and `cand_stack10po.py` = P + O) adds a Marlin-JIT prewarm child, moves the moe check last with a bounded wait (240/255 s), and prints `[deadline]` and `PATH-DEGRADED` lines.
  - Test: judge image on the 5070 Ti with an empty cache. After the child, the in-process Marlin path ran under SGLANG_CRASH_ON_JIT_COMPILE=1 in 6.2 s (cold: 102 s). The kill test was clean.
  - The first prewarm version missed the activation module; the test caught that and it is fixed.
  - Needed: a forced-cold H200 prepare run. v2bw4 has the same risk.
