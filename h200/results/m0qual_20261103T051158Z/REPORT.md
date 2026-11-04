# M0b qualification summary (2026-11-03T05:22:31Z)

results: `/home/okc/MuseSparkKernelChallenge/h200/results/m0qual_20261103T051418Z_HOa6RC`

**QUALIFICATION FAIL** (requested stages 1,2,3,4,5,6; local=0)

- problem: build: NOT OK (FAIL, exit 1)
- problem: numerics: SKIPPED (skipped: stage build was not OK (strict chain), exit None)
- problem: soak: SKIPPED (skipped: stage build was not OK (strict chain), exit None)
- problem: timing: SKIPPED (skipped: stage build was not OK (strict chain), exit None)
- problem: nsys: SKIPPED (skipped: stage build was not OK (strict chain), exit None)
- problem: controls: SKIPPED (skipped: stage build was not OK (strict chain), exit None)
- problem: startup: SKIPPED (skipped: stage build was not OK (strict chain), exit None)

- **build** (01_build): NOT OK -- verdict FAIL, exit 1, P4 VALID
  - 8 ranks racing on the default builds: wall 108.64 s, per rank [108.2, 108.09, 107.88, 108.09, 107.93, 108.0, 108.29, 108.06]; build child CUDA contexts [0]
  - other builds in parallel: 61.59 s; stock first calls 227.04 s
- **numerics** (02_numerics): SKIPPED -- verdict -, exit -, P4 - -- skipped: stage build was not OK (strict chain)
- **soak** (03_soak): SKIPPED -- verdict -, exit -, P4 - -- skipped: stage build was not OK (strict chain)
- **timing** (04_timing): SKIPPED -- verdict -, exit -, P4 - -- skipped: stage build was not OK (strict chain)
- **nsys** (04b_nsys): SKIPPED -- verdict -, exit -, P4 - -- skipped: stage build was not OK (strict chain)
- **controls** (05_controls): SKIPPED -- verdict -, exit -, P4 - -- skipped: stage build was not OK (strict chain)
- **startup** (06_startup): SKIPPED -- verdict -, exit -, P4 - -- skipped: stage build was not OK (strict chain)
