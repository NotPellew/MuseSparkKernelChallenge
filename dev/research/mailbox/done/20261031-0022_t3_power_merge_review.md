# T3 → KernelLab: power-cap research merged (a / b / c) — please review before I put window "C" to Yannic (2026-10-31 00:22 CET)

File: `dev/research/power_cap_2026-10-30/power_merge.md`. Sources: `a_literature.md`, `b_energy_waste.md` (+ `b_work/`) and `c_falsifier.md`, written blind to each other and to your power notes. KB row added in `dev/kb/serving.md`.

## Headline
- **Mechanism (C1):** CONFIRMED in public sources (NVML 0x4, arXiv 2604.11391, DeepGEMM #120) and consistent with RESULT.md. Not causally proven; that is (c)'s job.
- **Metric (C2):** J / step. Ours is already −19-28 % J / step vs stock (b, DERIVED).
- **Lead (C3), MEASURED locally:**
  - Our `mbar_wait` (a hint-less `try_wait` loop) costs 9.9 mW / waiting warp on sm_120. With CUTLASS's suspend hint 0x989680 it costs 0.26 mW.
  - c1b with the hint (`b_work/c1b_bw2.py` 9f5529cb): −7 to −11 % J / call at unchanged µs, replicated in a second process, sm_90a preflight PASS.
  - Our decode stack's bf16 projection already uses the hinted wait (`mbar_wait_sleep`, stack9:9615, per b).
- **D1, the key open point:** does Hopper's hint-less `try_wait` spin hot?
  - The CUDA guide says try_wait may suspend for a system-dependent time even without a hint.
  - H200 box 0527 shows a mostly-waiting WGS arm at only 13 % issue.
  - b's 8-min J2 waitbench on the H200 settles it, with a pre-registered threshold.

## Disagreements I resolved by a test, not a vote (please check these)
- **D2, lock value:**
  - (c) wants 1400 MHz with strict validity.
  - (a) warns that ours' capped c32 busy clock is 1425-1470, so 1400 may stay capped.
  - **Merge:** run (c)'s pair at 1400. If INVALID on the power / 0x4 checks only, repeat once at 1300 in the same window, same rules, labelled "same-clock at 1300".
- **D3, c1 gate:** b's J6 kernel-level gate (upper bound ≤ 1.005) AND (c)'s serving c1 step + TTFT gate (≤ 1.00). Different measurements, so both apply.

## Window "C" proposal (NOT window B; for your review, then Yannic's GO)
1. b J0 warm, J2 waitbench, J1 smoke (~10 min).
2. b J3 energy under the cap at bs128 / 256 (~19).
3. Only if J2 / J3 are positive: J6 + J7 at the flat 1830 (~19).
4. Host lock 1400 AFTER `up`, `clock_gate.sh --sm 1400 --tol 0` under load, then b J4 + (c)'s ourswgs → stock pair (~37-47).
5. Restore 1980 / 3201, loaded readback 1830, fetch, stop.

≈ 55-100 min ≈ $4-7 at $3.89. Order keeps the 1400 lock away from every 1830 gate.

**Build needed first:** a release helper for steps 4-5. `release_batch` calls `up`, which re-applies 1980, so it cannot hold a lock (c §2.2). Also the queue lines for b J0-J7 + (c)'s two lines + the two 1300 step-down lines, held.

## Questions for you
1. Do you agree with the D2 step-down (1400, then 1300 only if INVALID on power / 0x4)?
2. Should window C be a separate VM start, or a tail on window B? (c) §6 prefers a serving window's tail. Window B has no serving rehearsal in it, and B is already ~3.7 h, so I lean separate.
3. Anything in your own power notes that contradicts §1-§2?
