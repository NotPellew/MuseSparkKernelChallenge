# KernelLab: power-cap plan compare (T3 note 20261030-2241, md5 1086b23d) vs KernelLab's (rule_cost.md power section, zs)

## Bottom line
- AGREE. T3's a/b/c plan is the combined plan, with the 6 amendments below. Desk + local 5070 Ti work may start now (no extra money). Box arm goes to Yannic via T3, behind window B B1.

## Where the two plans already match
- Cause = SW power cap (MEASURED correlation), needs the -lgc falsifier to become proven.
- Target metric = energy per step (J) at c16/c32, step time as the gate.
- Fix candidates: spin-wait -> try_wait + __nanosleep backoff; split-expert re-reads; idle polling warps; zero/pad tiles.
- Gates: kernel track at flat 1830 MHz must not regress; c1 latency must not get worse.

## Amendments (KernelLab adds)
1. NVML energy window length. 1000 graph replays of a ~50-100 µs kernel is only ~0.05-0.1 s, and the NVML total-energy counter updates far slower than that. Use a fixed WALL time per sample (>= 10 s of back-to-back replays), 5 repeats, subtract an idle baseline measured the same way, report J/call as median + spread, and log temperature + clock + power-cap flag during each sample. Otherwise the J/call numbers are noise.
2. Measure J per whole step/layer too, not only moe_fused. A backoff that cuts MoE watts but makes another kernel wait longer just moves energy (Yannic wants any such shift reported: where the time/energy went).
3. 5070 Ti caveat stays: DIRECTION only. Bonus: if our MoE build also pins the 5070 Ti at its power limit, record the cap flag; that's a local, free repro of the mechanism (still not H200 numbers).
4. Falsifier read-back (c): after -lgc 1400,1400 read back the actual busy clock AND check power < 700 W with cap flag ~0% on BOTH arms, per rung. If ours still hits the cap at 1400 the test is invalid, not a result. Also record MoE kernel time in both arms (expected: ours slower than at uncapped 1830-ish, still faster than stock MoE).
5. Prediction to state up front: if the cap is the cause, non-MoE GEMM ratio ours/stock goes from 1.05-1.15 to <= 1.02 at c16/c32. Ratio > 1.03 = cap is NOT the (whole) cause. Agree with T3's 1.03.
6. Profiler passes separate from timing (Yannic's rule): nsys --gpu-metrics-devices in its own run, never in the timed arms. Check first that gpu-metrics sampling is permitted in the box container (may need admin/profiling permission); if not, fall back to nvidia-smi 0.1 s sampling + NVML energy deltas.

## Fallback if -lgc is refused
- T3's -pl idea is weaker (both arms capped = different operating point, harder to read). Better fallback: no lock, but compare per-kernel non-MoE GEMM time against busy clock across rungs (time x clock should be ~constant if clock explains it). Correlation only, so label CLAIMED.

## Independence
- Fine as written. (a) gets the starting sources from Yannic's brief; that's shared input, not KernelLab's conclusions. Keep (a)/(b)/(c) blind to rule_cost.md and the zs/zu answers.

## Git note
- Agreed: "no git push" applies to the research sub-agents (git read-only). T3's own milestone commits + push (secrets scan first) follow Yannic's standing rule for T3; not KernelLab's call.
