# M0C qualification summary (2026-11-03T10:26:52Z)

results: `/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261103T101520Z_NyOTuj`

**QUALIFICATION FAIL** (requested stages 1,2,3,4,5,6; local=0)

- problem: timing: NOT OK (INVALID (clocks: per-round rule None: ['serving T8 recorded 0 times (exactly once required)', 'serving T32 recorded 0 times (exactly once required)', 'serving T128 recorded 0 times (exactly once required)', 'serving T256 recorded 0 times (exactly once required)']), exit 3)
- problem: nsys: SKIPPED (skipped: stage timing was not OK (strict chain), exit None)
- problem: controls: SKIPPED (skipped: stage timing was not OK (strict chain), exit None)
- problem: startup: SKIPPED (skipped: stage timing was not OK (strict chain), exit None)

- **build** (01_build): OK -- verdict PASS, exit 0, P4 VALID
  - 8 ranks racing on the default builds: wall 115.11 s, per rank [114.44, 114.66, 114.69, 114.59, 114.55, 114.55, 114.48, 114.71]; build child CUDA contexts [0]
  - other builds in parallel: 75.89 s; stock prepare + first calls 238.46 s (prepare 11.55 s; first / second call per T [(1, 226.156, 0.001), (4, 0.147, 0.0), (8, 0.344, 0.001), (32, 0.246, 0.001), (128, 0.001, 0.001), (256, 0.001, 0.001), (385, 0.001, 0.001), (1024, 0.002, 0.001)])
- **numerics** (02_numerics): OK -- verdict PASS, exit 0, P4 VALID
  - stock A/A (337 cases): batch max 3.32e-04, row max 2.20e-03, bit-identical min 0.9931
  - m0c default: 357 cases; vs oracle max 1.02e-03, row max 2.97e-03; vs stock max 1.03e-03 median 4.64e-04, row max 2.87e-03, bit-identical min 0.930; independent reference = module oracle on 357/357
  - m0c swapped: 96 cases; vs oracle max 1.02e-03, row max 2.75e-03; vs stock max 1.03e-03 median 4.74e-04, row max 2.76e-03, bit-identical min 0.930; independent reference = module oracle on 96/96
  - m0b control (report only): 33 stock-compared cases; vs stock median 4.84e-04; bit-identical min 0.1250 (default late@96 x2^-20_T32)
  - report only: m0c vs the M0b control on identical inputs: 23/33 bit-identical; without any completed output below 2^-7: 13/14 bit-identical (by construction: all)
  - report only: exact model vs stock bit min 0.8858 (default late@96 x2^-8_T32); stock-scale model vs stock bit min 0.9674 (default late@96 T256skew); down-GEMM outputs < 2^-7 max 1.000 (default board@0 x0_T32); m0c farthest from the exact model 1.02e-03 (default late@96 T1)
  - stock defect (reported, not gated; T3 decision before the run) m0c default board@0 x2^-20_T32: stock vs that variant's oracle 0.00e+00, variant vs stock 0.00e+00 (bit 1.0), variant vs its oracle 0.00e+00 (gated)
  - stock defect (reported, not gated; T3 decision before the run) m0c swapped board@0 x2^-20_T32: stock vs that variant's oracle 0.00e+00, variant vs stock 0.00e+00 (bit 1.0), variant vs its oracle 0.00e+00 (gated)
  - stock defect (reported, not gated; T3 decision before the run) m0c default board@32 x2^-20_T32: stock vs that variant's oracle 0.00e+00, variant vs stock 0.00e+00 (bit 1.0), variant vs its oracle 0.00e+00 (gated)
  - stock defect (reported, not gated; T3 decision before the run) m0c default board@64 x2^-20_T32: stock vs that variant's oracle 0.00e+00, variant vs stock 0.00e+00 (bit 1.0), variant vs its oracle 0.00e+00 (gated)
  - stock defect (reported, not gated; T3 decision before the run) m0c default board@96 x2^-20_T32: stock vs that variant's oracle 0.00e+00, variant vs stock 0.00e+00 (bit 1.0), variant vs its oracle 0.00e+00 (gated)
  - stock defect (reported, not gated; T3 decision before the run) m0c default board@128 x2^-20_T32: stock vs that variant's oracle 0.00e+00, variant vs stock 0.00e+00 (bit 1.0), variant vs its oracle 0.00e+00 (gated)
  - stock defect (reported, not gated; T3 decision before the run) m0c default board@160 x2^-20_T32: stock vs that variant's oracle 0.00e+00, variant vs stock 0.00e+00 (bit 1.0), variant vs its oracle 0.00e+00 (gated)
  - stock defect (reported, not gated; T3 decision before the run) m0c default board@192 x2^-20_T32: stock vs that variant's oracle 0.00e+00, variant vs stock 0.00e+00 (bit 1.0), variant vs its oracle 0.00e+00 (gated)
  - stock defect (reported, not gated; T3 decision before the run) m0c default board@224 x2^-20_T32: stock vs that variant's oracle 0.00e+00, variant vs stock 0.00e+00 (bit 1.0), variant vs its oracle 0.00e+00 (gated)
  - stock defect (reported, not gated; T3 decision before the run) m0c swapped board@224 x2^-20_T32: stock vs that variant's oracle 0.00e+00, variant vs stock 0.00e+00 (bit 1.0), variant vs its oracle 0.00e+00 (gated)
  - stock defect (reported, not gated; T3 decision before the run) m0c default early@96 x2^-20_T32: stock vs that variant's oracle 0.00e+00, variant vs stock 0.00e+00 (bit 1.0), variant vs its oracle 0.00e+00 (gated)
  - stock defect (reported, not gated; T3 decision before the run) m0b default late@96 x2^-20_T32: stock vs that variant's oracle 1.00e+00, variant vs stock 4.13e-08 (bit 0.125), variant vs its oracle 7.98e-04 (gated)
  - stock defect (reported, not gated; T3 decision before the run) m0c default late@96 x2^-20_T32: stock vs that variant's oracle 0.00e+00, variant vs stock 0.00e+00 (bit 1.0), variant vs its oracle 0.00e+00 (gated)
  - stock defect (reported, not gated; T3 decision before the run) m0c swapped late@96 x2^-20_T32: stock vs that variant's oracle 0.00e+00, variant vs stock 0.00e+00 (bit 1.0), variant vs its oracle 0.00e+00 (gated)
- **soak** (03_soak): OK -- verdict PASS, exit 0, P4 INVALID (reported, not gated: round-6 clock rules)
  - P4: INVALID      busy   203/  324  sm 1740.0..1980.0 mem 3201.0..3201.0  SM clock not constant (1740-1980 MHz); slowdown bits: sw_power_cap 3/203  [/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261103T101520Z_NyOTuj/03_soak/clk_soak.
  - mandatory_soak_complete: True
  - m0c default T1: PASS fail 0/2000, synced fail 0, max vs synced 4.29e-04, vs oracle 1.10e-03
  - m0c default T4: PASS fail 0/2000, synced fail 0, max vs synced 2.19e-04, vs oracle 1.11e-03
  - m0c default T8: PASS fail 0/2000, synced fail 0, max vs synced 1.55e-04, vs oracle 8.11e-04
  - m0c default T16: PASS fail 0/2000, synced fail 0, max vs synced 1.11e-04, vs oracle 9.67e-04
  - m0c default T32: PASS fail 0/2000, synced fail 0, max vs synced 7.95e-05, vs oracle 8.12e-04
  - m0c default T128: PASS fail 0/2000, synced fail 0, max vs synced 3.47e-05, vs oracle 9.28e-04
  - m0c default T256: PASS fail 0/2000, synced fail 0, max vs synced 2.55e-05, vs oracle 9.60e-04
  - m0c swapped T1: PASS fail 0/2000, synced fail 0, max vs synced 4.09e-04, vs oracle 1.10e-03
  - m0c swapped T4: PASS fail 0/2000, synced fail 0, max vs synced 2.19e-04, vs oracle 1.11e-03
  - m0c swapped T8: PASS fail 0/2000, synced fail 0, max vs synced 1.55e-04, vs oracle 8.11e-04
  - m0c swapped T16: PASS fail 0/2000, synced fail 0, max vs synced 1.08e-04, vs oracle 9.67e-04
  - m0c swapped T32: PASS fail 0/2000, synced fail 0, max vs synced 7.89e-05, vs oracle 8.12e-04
  - m0c swapped T128: PASS fail 0/2000, synced fail 0, max vs synced 3.45e-05, vs oracle 9.28e-04
  - m0c swapped T256: PASS fail 0/2000, synced fail 0, max vs synced 9.04e-07, vs oracle 9.60e-04
  - mixed: PASS fail 0/2000, synced fail 0, max vs synced 3.04e-05
  - prefill T383: PASS max vs synced 0.00e+00
  - prefill T384: PASS max vs synced 0.00e+00
  - prefill T385: PASS max vs synced 5.64e-10
  - prefill T400: PASS max vs synced 0.00e+00
  - prefill T768: PASS max vs synced 0.00e+00
  - prefill T1024: PASS max vs synced 0.00e+00
  - prefill T16384: PASS max vs synced 0.00e+00
- **timing** (04_timing): NOT OK -- verdict INVALID (clocks: per-round rule None: ['serving T8 recorded 0 times (exactly once required)', 'serving T32 recorded 0 times (exactly once required)', 'serving T128 recorded 0 times (exactly once required)', 'serving T256 recorded 0 times (exactly once required)']), exit 3, P4 VALID
  - per-round clock rule: {'verdict': None, 'expected_sm_mhz': None, 'observed_modal_sm_mhz': None, 'off_clock_reads': None, 'reads': None, 'slowdown_reads': None, 'why': None}
  - error: RuntimeError: [path] gate: arm m0b T1 vs its oracle 1.24e-03
- **nsys** (04b_nsys): SKIPPED -- verdict -, exit -, P4 - -- skipped: stage timing was not OK (strict chain)
- **controls** (05_controls): SKIPPED -- verdict -, exit -, P4 - -- skipped: stage timing was not OK (strict chain)
- **startup** (06_startup): SKIPPED -- verdict -, exit -, P4 - -- skipped: stage timing was not OK (strict chain)
