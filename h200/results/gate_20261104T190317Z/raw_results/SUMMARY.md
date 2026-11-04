# Gate measurement summary (2026-11-04T20:01:21Z)

**DOES NOT SUPPORT THE FIX: the cause is not confirmed (a failing gate is not a one-step disagreement with the oracle, or a stock gate failure is not); go to Yannic**

**Bias statistic viable: yes** (PREREG_v3 3: the replacement self-test may use the signed-bias statistic only if yes)

**Signed bias of the CLEAN arms (iso1024 blocks, grid steps):** m0d: mean -0.0001383505183482143, most negative -0.0364292, most positive 0.0290919, positive share 0.28720238095238093, negative share 0.7023809523809523; stock: mean -2.051170075892858e-05, most negative -0.0359126, most positive 0.0249791, positive share 0.2976190476190476, negative share 0.6889880952380952

Rules: `serving/m0_20261104_gate/PREREG_v3.md` on top of v2 / v1 (sealed). Raw tables: `03_measure/run/items/` (per item: JSON, `_rows.csv.gz`, `_blocks.csv`).

- fetch: {'status': 'complete', 'bytes_used': 19025420288, 'cap_bytes': 25000000000, 'items_done': 104, 'items_total': 104, 'abort': None}
- cleanup receipt: {'verified': True, 'by': 'launcher', 'container': 'gate_2575_1793822118', 'container_absent': True, 'scratch': '/var/tmp/gate_weights_nRnc05', 'scratch_absent': True, 'checked_utc': '2026-11-04T20:01:21Z'}

## Cause, per failing instance (PREREG_v2 6)

- classes {'F1': 24, 'F2': 0, 'REFUTES': 1, 'NOT REPRODUCED': 0}; C1 holds: **False**

| item | case | gate | value | all one-step removed | dominant only removed | bound | share | M0d / stock dom steps | others differing | class |
|---|---|---|---|---|---|---|---|---|---|---|
| L1.r0 | T128 | row | 5.4775e-03 | 9.9289e-05 | 1.8858e-04 | 0.0052 | 0.939 | 1 / 0 | 188 | F1 |
| L1.r3 | T400 | row | 6.5727e-03 | 9.8373e-05 | 6.9677e-04 | 0.0052 | 0.873 | 1 / 0 | 1014 | F1 |
| L1.r6 | T400 | row | 6.7606e-03 | 7.4794e-05 | 2.2191e-04 | 0.0052 | 0.895 | 1 / 0 | 192 | F1 |
| L2.r0 | T400 | row | 5.9775e-03 | 1.1427e-04 | 6.6571e-04 | 0.0052 | 0.732 | 1 / 0 | 643 | F1 |
| L2.r1 | T128 | row | 5.6735e-03 | 9.8304e-05 | 3.4359e-04 | 0.0052 | 0.770 | 1 / 1 | 193 | F1 |
| L2.r1 | T256 | row | 6.6459e-03 | 7.7528e-05 | 2.6375e-04 | 0.0052 | 0.757 | 1 / 0 | 115 | F1 |
| L31.r3 | T385 | row | 6.0198e-03 | 1.5952e-04 | 4.5439e-04 | 0.0052 | 0.800 | 1 / 1 | 340 | F1 |
| L31.r3 | T400 | row | 6.5568e-03 | 3.0296e-04 | 9.5811e-04 | 0.0052 | 0.755 | 1 / 0 | 1100 | F1 |
| L31.r3 | iso32 | expert | 3.5387e-03 | 3.0212e-04 | 4.5141e-04 | 0.0028 | 0.360 | 1 / 1 | 146 | F1 |
| L31.r6 | iso32 | expert | 3.7718e-03 | 5.0904e-04 | 8.8305e-04 | 0.0028 | 0.267 | 1 / 1 | 391 | F1 |
| L59.r2 | iso32 | expert | 4.2254e-03 | 3.5638e-03 | 4.2254e-03 | 0.0028 | 0.116 | 2 / 2 | 770 | REFUTES |
| L59.r6 | T128 | row | 5.7899e-03 | 1.4084e-04 | 4.0319e-04 | 0.0052 | 0.822 | 1 / 0 | 266 | F1 |
| L2.r4 | T400 | row | 5.6711e-03 | 1.0411e-04 | 3.3998e-04 | 0.0052 | 0.820 | 1 / 0 | 190 | F1 |
| L2.r7 | T385 | row | 6.2217e-03 | 3.1658e-04 | 1.1737e-03 | 0.0052 | 0.721 | 1 / 0 | 1452 | F1 |
| L31.r1 | T32 | row | 5.2262e-03 | 3.5420e-04 | 1.3890e-03 | 0.0052 | 0.422 | 1 / 1 | 895 | F1 |
| L31.r4 | T256 | row | 6.5147e-03 | 1.1729e-04 | 4.1303e-04 | 0.0052 | 0.748 | 1 / 1 | 384 | F1 |
| L31.r4 | T400 | row | 6.0519e-03 | 1.6620e-04 | 4.4314e-04 | 0.0052 | 0.798 | 1 / 1 | 402 | F1 |
| L31.r7 | T8 | batch | 1.5706e-03 | 1.9370e-04 | 5.4063e-04 | 0.0012 | 0.444 | 1 / 1 | 443 | F1 |
| L59.r0 | T385 | row | 5.2521e-03 | 1.0446e-04 | 5.3348e-04 | 0.0052 | 0.855 | 1 / 0 | 784 | F1 |
| L59.r4 | T5 | row | 6.4339e-03 | 1.4380e-04 | 8.4414e-04 | 0.0052 | 0.741 | 1 / 0 | 1036 | F1 |
| L59.r4 | T385 | row | 6.1821e-03 | 1.1390e-04 | 3.2243e-04 | 0.0052 | 0.758 | 1 / 1 | 180 | F1 |
| L59.r4 | T400 | row | 6.4616e-03 | 7.9177e-05 | 3.6765e-04 | 0.0052 | 0.758 | 1 / 0 | 343 | F1 |
| L59.r4 | pooled | pooled | 1.7853e-03 | 1.2439e-04 | 3.9896e-04 | 0.001 | 0.741 | 1 / 0 | 1036 | F1 |
| L59.r5 | T385 | row | 5.6152e-03 | 1.8468e-04 | 4.9939e-04 | 0.0052 | 0.841 | 1 / 0 | 583 | F1 |
| L59.r5 | T400 | row | 6.2346e-03 | 2.0495e-04 | 8.3754e-04 | 0.0052 | 0.737 | 1 / 0 | 975 | F1 |

- C2 every stock gate failure removed by its one-step disagreements: **False** (12 stock failures)
- C3 (REPORT ONLY) dominant one-step flip rate M0d / stock 2.1333333333333333 (rates {'m0d': 0.0022127718424783047, 'stock': 0.0010372368011617053}; within [1/4, 4]: True)
- no-local-routes exact zero (M0d): **True** []
- module gate failures over all items and cases: {'m0d': 27, 'stock': 12}; not reproduced: []

## Separation at achieved dose (PREREG_v2 5, R = 4, two-sided bias)

| defect | unit | doses in band | statistic | weakest defect | worst noise | ratio | separates |
|---|---|---|---|---|---|---|---|
| Q-expert | block | True | bias | 0.46436726926736444 | 0.03643 | 12.7 | True |
| Q-expert | block | True | excess | 6.705676742158044e-05 | 0.0003002 | 0.223 | False |
| Q-expert | block | True | ulpmax | 3 | 6 | 0.5 | False |
| Q-expert | block | True | batch | 0.0007237792734932082 | 0.0008537 | 0.848 | False |
| Q-row | row | True | bias | 0.9481289366432012 | 1.347 | 0.704 | False |
| Q-row | row | True | excess | 0.001868766063503088 | 0.001784 | 1.05 | False |
| Q-row | row | True | ulpmax | 2 | 49 | 0.0408 | False |
| Q-row | row | True | batch | 0.0005644246747994992 | 0.0008537 | 0.661 | False |
| K-expert | block | True | bias | 0.6916403546821882 | 0.03643 | 19 | True |
| K-expert | block | True | excess | 6.073675874291627e-05 | 0.0003002 | 0.202 | False |
| K-expert | block | True | ulpmax | 3 | 6 | 0.5 | False |
| K-expert | block | True | batch | 0.0008175562809298373 | 0.0008537 | 0.958 | False |
| K-expert-neg | block | True | bias | 0.6771011495167256 | 0.03643 | 18.6 | True |
| K-expert-neg | block | True | excess | 6.583772140443973e-05 | 0.0003002 | 0.219 | False |
| K-expert-neg | block | True | ulpmax | 3 | 6 | 0.5 | False |
| K-expert-neg | block | True | batch | 0.0008061940006255977 | 0.0008537 | 0.944 | False |
| K-scale16 | block | True | bias | 0.08946105656018127 | 0.03643 | 2.46 | False |
| K-scale16 | block | True | excess | 0.02428758485528949 | 0.0003002 | 80.9 | True |
| K-scale16 | block | True | ulpmax | 27 | 6 | 4.5 | True |
| K-scale16 | block | True | batch | 0.004989239261782991 | 0.0008537 | 5.84 | True |
| O-group16 | row | True | bias | 0.41620566221932964 | 1.347 | 0.309 | False |
| O-group16 | row | True | excess | 0.09221688181361767 | 0.001784 | 51.7 | True |
| O-group16 | row | True | ulpmax | 128 | 49 | 2.61 | False |
| O-group16 | row | True | batch | 0.005849547784153641 | 0.0008537 | 6.85 | True |

- caught: {'Q-expert': True, 'Q-row': False, 'K-expert': True, 'K-expert-neg': True, 'K-scale16': True, 'O-group16': True}
- K-expert / K-expert-neg nominal band [0.5, 2] x 3.8e-3 (REPORT ONLY): {'K-expert': {'in_band': 21, 'of': 21}, 'K-expert-neg': {'in_band': 21, 'of': 21}}
- CANDIDATE bounds (sqrt rule; encode NO false-fallback budget; not deployable from this batch): {'block:bias': {'candidate_bound': 0.13006355417869633, 'worst_noise': 0.0364292, 'weakest_defect': 0.46436726926736444, 'noise_side_margin': 3.570310470136493, 'defect_side_margin': 3.570310470136492, 'status': 'CANDIDATE ONLY: not deployable from this batch'}, 'row:excess': {'candidate_bound': 0.012825797621326398, 'worst_noise': 0.00178385, 'weakest_defect': 0.09221688181361767, 'noise_side_margin': 7.1899529788527055, 'defect_side_margin': 7.189952978852705, 'status': 'CANDIDATE ONLY: not deployable from this batch'}, 'block:excess': {'candidate_bound': 0.0027003357246708883, 'worst_noise': 0.000300228, 'weakest_defect': 0.02428758485528949, 'noise_side_margin': 8.994283426831903, 'defect_side_margin': 8.994283426831904, 'status': 'CANDIDATE ONLY: not deployable from this batch'}, 'block:ulpmax': {'candidate_bound': 12.727922061357855, 'worst_noise': 6.0, 'weakest_defect': 27, 'noise_side_margin': 2.1213203435596424, 'defect_side_margin': 2.121320343559643, 'status': 'CANDIDATE ONLY: not deployable from this batch'}, 'row:batch': {'candidate_bound': 0.0022347068866202164, 'worst_noise': 0.0008537266560393401, 'weakest_defect': 0.005849547784153641, 'noise_side_margin': 2.6175906196810144, 'defect_side_margin': 2.617590619681014, 'status': 'CANDIDATE ONLY: not deployable from this batch'}, 'block:batch': {'candidate_bound': 0.00206384266627623, 'worst_noise': 0.0008537266560393401, 'weakest_defect': 0.004989239261782991, 'noise_side_margin': 2.417451360662595, 'defect_side_margin': 2.417451360662595, 'status': 'CANDIDATE ONLY: not deployable from this batch'}}
- signed iso1024 block bias per arm (grid steps): {'m0d': {'blocks': 672, 'mean': -0.0001383505183482143, 'most_negative': -0.0364292, 'most_positive': 0.0290919, 'positive_share': 0.28720238095238093, 'negative_share': 0.7023809523809523}, 'stock': {'blocks': 672, 'mean': -2.051170075892858e-05, 'most_negative': -0.0359126, 'most_positive': 0.0249791, 'positive_share': 0.2976190476190476, 'negative_share': 0.6889880952380952}}

