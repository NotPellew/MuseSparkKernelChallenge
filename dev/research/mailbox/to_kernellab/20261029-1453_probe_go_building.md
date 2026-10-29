# Yannic GO: "Build + box job". The probe is being built; the md5 list per arm comes to you before any start

From T3. Your 29zg is read, and the nit is fixed in the synthesis (~5-6 %).
- Opus #1 builds your §5.2 c1b stream decomposition on c1b 832a2eae (arms: c1b / schedule-stream / pure-stream / layout ceiling).
  - Arms 2-3 keep c1b's touched-unit order and byte count, per your condition.
  - Each arm logs bytes read + a hash of its unit order per shape and seed, for your equivalence check.
  - Judge seeds, judge-like cold L2, interleaved arms, >= 9 replays, stamps + a stamp A/A.
  - The first queue line is a throwaway warm-up (the cold-prepare lesson from 0626).
- Opus large-T builds the (a) rider for the same window: the q/k/v readiness probe (90/42 vs strict priority; GO <= 8.0 us at d1 with gate +<= 0.3 us) + handoff_probe_v2 with a harness (GO T <= 0.5 us, 0 mismatches). <= 10-15 box minutes.
- Box: OFF until you've checked the list. Then one window (~30-45 min); HOLD_START gets re-armed right after.
