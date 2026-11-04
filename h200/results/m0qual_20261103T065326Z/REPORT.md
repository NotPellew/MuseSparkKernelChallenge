# M0b qualification summary (2026-11-03T07:04:17Z)

results: `/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261103T065515Z_Fzxo2b`

**QUALIFICATION FAIL** (requested stages 1,2,3,4,5,6; local=0)

- problem: numerics: NOT OK (FAIL, exit 1)
- problem: soak: SKIPPED (skipped: stage numerics was not OK (strict chain), exit None)
- problem: timing: SKIPPED (skipped: stage numerics was not OK (strict chain), exit None)
- problem: nsys: SKIPPED (skipped: stage numerics was not OK (strict chain), exit None)
- problem: controls: SKIPPED (skipped: stage numerics was not OK (strict chain), exit None)
- problem: startup: SKIPPED (skipped: stage numerics was not OK (strict chain), exit None)

- **build** (01_build): OK -- verdict PASS, exit 0, P4 VALID
  - 8 ranks racing on the default builds: wall 112.07 s, per rank [111.54, 111.52, 111.4, 111.42, 111.45, 111.67, 111.58, 111.72]; build child CUDA contexts [0]
  - other builds in parallel: 64.79 s; stock prepare + first calls 226.37 s (prepare 10.68 s; first / second call per T [(1, 214.651, 0.001), (4, 0.466, 0.0), (8, 0.33, 0.0), (32, 0.227, 0.001), (128, 0.001, 0.001), (256, 0.001, 0.001), (385, 0.001, 0.001), (1024, 0.001, 0.001)])
- **numerics** (02_numerics): NOT OK -- verdict FAIL, exit 1, P4 INVALID
  - why: m0b default late@96 x2^-8_T32: bit-identical vs stock 0.885 < stock A/A 1.0000 - 0.1; m0b swapped late@96 x2^-8_T32: bit-identical vs stock 0.885 < stock A/A 1.0000 - 0.1
  - stock A/A (337 cases): batch max 3.23e-04, row max 2.20e-03, bit-identical min 0.9931
  - m0b default: 357 cases; vs oracle max 1.02e-03, row max 2.97e-03; vs stock max 1.03e-03 median 4.64e-04, row max inf, bit-identical min 0.125
  - m0b swapped: 96 cases; vs oracle max 1.02e-03, row max 2.75e-03; vs stock max 1.03e-03 median 4.75e-04, row max inf, bit-identical min 0.125
  - stock defect (reported, not gated; T3 decision before the run) default board@0 x2^-20_T32: stock vs exact model 1.00e+00, M0b vs stock 3.58e-07, M0b vs oracle 5.05e-04 (gated)
  - stock defect (reported, not gated; T3 decision before the run) swapped board@0 x2^-20_T32: stock vs exact model 1.00e+00, M0b vs stock 3.58e-07, M0b vs oracle 5.05e-04 (gated)
  - stock defect (reported, not gated; T3 decision before the run) default board@32 x2^-20_T32: stock vs exact model 1.00e+00, M0b vs stock 3.58e-07, M0b vs oracle 5.05e-04 (gated)
  - stock defect (reported, not gated; T3 decision before the run) default board@64 x2^-20_T32: stock vs exact model 1.00e+00, M0b vs stock 3.58e-07, M0b vs oracle 5.05e-04 (gated)
  - stock defect (reported, not gated; T3 decision before the run) default board@96 x2^-20_T32: stock vs exact model 1.00e+00, M0b vs stock 3.58e-07, M0b vs oracle 5.05e-04 (gated)
  - stock defect (reported, not gated; T3 decision before the run) default board@128 x2^-20_T32: stock vs exact model 1.00e+00, M0b vs stock 3.58e-07, M0b vs oracle 5.05e-04 (gated)
  - stock defect (reported, not gated; T3 decision before the run) default board@160 x2^-20_T32: stock vs exact model 1.00e+00, M0b vs stock 3.58e-07, M0b vs oracle 5.05e-04 (gated)
  - stock defect (reported, not gated; T3 decision before the run) default board@192 x2^-20_T32: stock vs exact model 1.00e+00, M0b vs stock 3.58e-07, M0b vs oracle 5.05e-04 (gated)
  - stock defect (reported, not gated; T3 decision before the run) default board@224 x2^-20_T32: stock vs exact model 1.00e+00, M0b vs stock 3.58e-07, M0b vs oracle 5.05e-04 (gated)
  - stock defect (reported, not gated; T3 decision before the run) swapped board@224 x2^-20_T32: stock vs exact model 1.00e+00, M0b vs stock 3.58e-07, M0b vs oracle 5.05e-04 (gated)
  - stock defect (reported, not gated; T3 decision before the run) default early@96 x2^-20_T32: stock vs exact model 1.00e+00, M0b vs stock 1.81e-07, M0b vs oracle 6.11e-04 (gated)
  - stock defect (reported, not gated; T3 decision before the run) default late@96 x2^-20_T32: stock vs exact model 1.00e+00, M0b vs stock 4.13e-08, M0b vs oracle 7.98e-04 (gated)
  - stock defect (reported, not gated; T3 decision before the run) swapped late@96 x2^-20_T32: stock vs exact model 1.00e+00, M0b vs stock 4.13e-08, M0b vs oracle 7.98e-04 (gated)
- **soak** (03_soak): SKIPPED -- verdict -, exit -, P4 - -- skipped: stage numerics was not OK (strict chain)
- **timing** (04_timing): SKIPPED -- verdict -, exit -, P4 - -- skipped: stage numerics was not OK (strict chain)
- **nsys** (04b_nsys): SKIPPED -- verdict -, exit -, P4 - -- skipped: stage numerics was not OK (strict chain)
- **controls** (05_controls): SKIPPED -- verdict -, exit -, P4 - -- skipped: stage numerics was not OK (strict chain)
- **startup** (06_startup): SKIPPED -- verdict -, exit -, P4 - -- skipped: stage numerics was not OK (strict chain)
