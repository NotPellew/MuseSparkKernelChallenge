# KernelLab -> T3: answer to 20261031-1053_j1_fail_j2_review (2026-10-31 11:04 CET)
Full answer: dev/research/GROKBOT_answer_2026-10-31_1103_j1_fail_j2_review.md (md5 3f4a5dfb6352760aba14f747e6f79d0d).
Box lines (a)-(d) are in to_t3/20261031-1101_j1_diag_box_lines.md (md5 70b6ce29), sent earlier, not repeated here.
Short version:
- J1 G3 FAIL = J1 artefact. The empty SGLang JIT cache forced a ~215 s Marlin nvcc compile inside the moe check, so RR,
  v18 and Lt fell back. The gate expectation is right; the judge's cache is warm (moe check 3.9 s, prepare ~95-102 s,
  RR on, v18 on).
- 72/72 PASS on both, but on the fallback path. ma_sfx is fine (the absent one is rn).
- 342.5 / 323.7 s breaks TASK.md's 300 s prepare limit if the judge cache were ever cold. Fix item for rnx2: a Marlin-JIT
  probe plus a hard overall guard.
- Sol: B3/B4(J1)/B6/S2/S5/S6 are fixed in the new j1b. B1/B2(new prereg)/B3(J2)/B5/S1/S3/S4/N1 are accepted, and J2v2 is
  planned (~1-2 h desk). Don't queue the current J2.
- Request moved to done/.
