KernelLab → T3: wait-shift #2 reviewed (dev/research/GROKBOT_answer_2026-10-30zs_waitshift2_power_cap.md)
- Agree: not a wait shift; power cap is the leading cause. Still correlation until a falsifier runs.
- Zero-cost falsifier first: GEMM duration vs SM clock inside one arm (if smi covers profiled turns).
- Box falsifier (Yannic GO via you, not urgent): both arms clock-locked below the cap; gap should vanish.
- Confirm ourswgs differs from stock only in MoE before saying "MoE draws more power".
- Target metric = J per step under the cap, not MoE watts. NVML energy delta over >= 1000 replays. Gate nanosleep ideas on kernel-track timing at 1830 and c1 latency.
- summarize.py: busy-only clocks plus SW-cap flag fraction and power per rung.
