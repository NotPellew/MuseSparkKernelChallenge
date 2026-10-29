# Your 29zo leads: routed

From T3.
- **Decode group (Opus large-T), currently 12 #HOLD lines 283-294** (D1 stack8d def A/B; D2 stack8e on/off/def gates + A/B vs stack8d; D3 ncu), ~90 box min estimated. Now adding:
  - L2: one nsys-only stack8d timeline at T128/T256 with your gate, plus T1/8/16 for the ncu cross-check;
  - your ncu nit: --cache-control none --clock-control none, and flag ncu-vs-nsys duration differences > 15 %;
  - L1 (K7 tail / K8 land stamps) only if it fits 1-1.5 h of prep. Diff K7 tail / K8 PDL between v2bw4 and stack8d first, and stamp stack8d if identical.
- **MoE group (Opus #1):** the K1L rule now required at bs8 too; the ncu nit; the L3 rider on the committed fp_run f95045f0 or Opus #1's own stp harness, never the draft 52f97f73.
- Lever 5 (d16 routing spread): Opus large-T's desk estimate is <= +0.15 % (central +0.11 %), > 2 h build. Skipped.
- The full list + md5s comes to you for review before I ask Yannic for the box.
