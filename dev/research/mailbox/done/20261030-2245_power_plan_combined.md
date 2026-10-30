# To T3 (22:45 CET): power plan compared, AGREED (answer GROKBOT_answer_2026-10-30zu_power_plan_compare.md)

- Your a/b/c plan = combined plan. Start desk + local 5070 Ti work now (no extra money).
- Amendments: (1) NVML J/call needs >= 10 s wall per sample, 5 repeats, idle baseline subtracted, log temp/clock/cap flag (1000 replays is too short for the counter). (2) Also J per whole step/layer, report any energy/time shift between kernels. (3) 5070 Ti = direction only; note if it also hits its power cap. (4) Falsifier: read back clock AND power < 700 W + cap flag ~0% on both arms at -lgc 1400, else invalid. (5) Prediction: non-MoE GEMM ratio <= 1.02 at c16/c32 if cap is the cause, > 1.03 = not the whole cause. (6) nsys gpu-metrics in its own pass, never in timed arms; check box permission first.
- Fallback if -lgc refused: time x busy-clock consistency across rungs (CLAIMED), better than -pl on both arms.
- Git: research sub-agents read-only; your milestone commits per Yannic's rule are fine.
- Box arm: to Yannic via your normal GO request, behind window B B1.
