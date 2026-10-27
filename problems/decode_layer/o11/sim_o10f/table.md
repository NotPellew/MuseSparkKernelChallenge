| scenario | file | scale | late failures | sim prepare_s | lean | attention modules | a9 routes on | cuBLASLt | cz (lskc routes) | tests |
|---|---|---|---|---|---|---|---|---|---|---|
| cz_local | o10f_cz | 0.00 | - | **12.5** | 0 | c1,sl,sl2,wv8,wv9 | 8/8 T1f:sl2 T8f:wv9 T8s:wv8 T32s:sl2 T128f:wv9 T128s:sl2 T256f:wv9 T256s:wv9 | admitted | ADMIT (7) | 12/12 |
| cz_x0.85_none | o10f_cz | 0.85 | - | **186.9** | 0 | c1,sl,sl2,wv8,wv9 | 8/8 T1f:sl2 T8f:wv9 T8s:wv8 T32s:sl2 T128f:wv9 T128s:sl2 T256f:wv9 T256s:wv9 | admitted | ADMIT (7) | 12/12 |
| cz_x1.00_cz | o10f_cz | 1.00 | cz | **212.0** | 0 | c1,sl,sl2,wv8,wv9 | 8/8 T1f:sl2 T8f:wv9 T8s:wv8 T32s:sl2 T128f:wv9 T128s:sl2 T256f:wv9 T256s:wv9 | admitted | ADMIT (0) | 12/12 |
| cz_x1.00_none | o10f_cz | 1.00 | - | **219.5** | 0 | c1,sl,sl2,wv8,wv9 | 8/8 T1f:sl2 T8f:wv9 T8s:wv8 T32s:sl2 T128f:wv9 T128s:sl2 T256f:wv9 T256s:wv9 | admitted | ADMIT (7) | 12/12 |
| cz_x1.15_csl2,swv | o10f_cz | 1.15 | csl2+swv | **242.7** | 1 | c1,sl | 0/8  | skipped | SKIP (0) | 12/12 |
| cz_x1.15_none | o10f_cz | 1.15 | - | **218.9** | 0 | c1,sl,sl2,wv8,wv9 | 8/8 T1f:sl2 T8f:wv9 T8s:wv8 T32s:sl2 T128f:wv9 T128s:sl2 T256f:wv9 T256s:wv9 | admitted | SKIP (0) | 12/12 |
| cz_x1.30_csl2,swv | o10f_cz | 1.30 | csl2+swv | **274.1** | 1 | c1,sl | 0/8  | skipped | SKIP (0) | 12/12 |
| cz_x1.30_none | o10f_cz | 1.30 | - | **229.3** | 0 | c1,sl,sl2,wv8,wv9 | 8/8 T1f:sl2 T8f:wv9 T8s:wv8 T32s:sl2 T128f:wv9 T128s:sl2 T256f:wv9 T256s:wv9 | skipped | SKIP (0) | 12/12 |
| local_base | o10e | 0.00 | - | **1.6** | n/a | c1,sl,sl2,wv8,wv9 | 8/8 T1f:sl2 T8f:wv9 T8s:wv8 T32s:sl2 T128f:wv9 T128s:sl2 T256f:wv9 T256s:wv9 | no LT build | - (0) | 12/12 |
| local_base_j | _o10e_j.py | 0.00 | - | **1.6** | 0 | c1,sl,sl2,wv8,wv9 | 8/8 T1f:sl2 T8f:wv9 T8s:wv8 T32s:sl2 T128f:wv9 T128s:sl2 T256f:wv9 T256s:wv9 | admitted | - (0) | 12/12 |
| local_plain | o10f | 0.00 | - | **32.0** | 0 | c1,sl,sl2,wv8,wv9 | 8/8 T1f:sl2 T8f:wv9 T8s:wv8 T32s:sl2 T128f:wv9 T128s:sl2 T256f:wv9 T256s:wv9 | admitted | - (0) | 32/32 |
| x0.85_csl2,sl2 | o10f | 0.85 | csl2+sl2 | **229.5** | 0 | c1,sl,wv8,wv9 | 5/8 T8f:wv9 T8s:wv8 T128f:wv9 T256f:wv9 T256s:wv9 | admitted | - (0) | 12/12 |
| x0.85_none | o10f | 0.85 | - | **162.2** | 0 | c1,sl,sl2,wv8,wv9 | 8/8 T1f:sl2 T8f:wv9 T8s:wv8 T32s:sl2 T128f:wv9 T128s:sl2 T256f:wv9 T256s:wv9 | admitted | - (0) | 12/12 |
| x0.85_swv,wv8 | o10f | 0.85 | swv+wv8 | **224.0** | 0 | c1,sl,sl2 | 4/8 T1f:sl2 T32s:sl2 T128s:sl2 T256s:sl2 | admitted | - (0) | 12/12 |
| x0.85_swv,wv9 | o10f | 0.85 | swv+wv9 | **225.1** | 0 | c1,sl,sl2,wv8 | 6/8 T1f:sl2 T8f:wv8 T8s:wv8 T32s:sl2 T128s:sl2 T256s:sl2 | admitted | - (0) | 12/12 |
| x1.00_csl2,swv | o10f | 1.00 | csl2+swv | **225.0** | 0 | c1,sl | 0/8  | admitted | - (0) | 12/12 |
| x1.00_csl2 | o10f | 1.00 | csl2 | **225.0** | 0 | c1,sl | 0/8  | admitted | - (0) | 12/12 |
| x1.00_lt | o10f | 1.00 | lt | **190.5** | 0 | c1,sl,sl2,wv8,wv9 | 8/8 T1f:sl2 T8f:wv9 T8s:wv8 T32s:sl2 T128f:wv9 T128s:sl2 T256f:wv9 T256s:wv9 | admitted, failed late | - (0) | 12/12 |
| x1.00_none | o10f | 1.00 | - | **190.5** | 0 | c1,sl,sl2,wv8,wv9 | 8/8 T1f:sl2 T8f:wv9 T8s:wv8 T32s:sl2 T128f:wv9 T128s:sl2 T256f:wv9 T256s:wv9 | admitted | - (0) | 25/25 |
| x1.00_swv | o10f | 1.00 | swv | **225.8** | 0 | c1,sl,sl2 | 4/8 T1f:sl2 T32s:sl2 T128s:sl2 T256s:sl2 | admitted | - (0) | 12/12 |
| x1.12_csl2,swv | o10f | 1.12 | csl2+swv | **236.4** | 1 | c1,sl | 0/8  | skipped | - (0) | 12/12 |
| x1.12_csl2 | o10f | 1.12 | csl2 | **236.4** | 1 | c1,sl | 0/8  | skipped | - (0) | 12/12 |
| x1.12_none | o10f | 1.12 | - | **213.2** | 0 | c1,sl,sl2,wv8,wv9 | 8/8 T1f:sl2 T8f:wv9 T8s:wv8 T32s:sl2 T128f:wv9 T128s:sl2 T256f:wv9 T256s:wv9 | admitted | - (0) | 12/12 |
| x1.12_swv | o10f | 1.12 | swv | **237.3** | 0 | c1,sl,sl2 | 4/8 T1f:sl2 T32s:sl2 T128s:sl2 T256s:sl2 | skipped | - (0) | 12/12 |
| x1.15_csl2,swv | o10f | 1.15 | csl2+swv | **242.7** | 1 | c1,sl | 0/8  | skipped | - (0) | 12/12 |
| x1.15_csl2 | o10f | 1.15 | csl2 | **242.7** | 1 | c1,sl | 0/8  | skipped | - (0) | 12/12 |
| x1.15_none | o10f | 1.15 | - | **218.9** | 0 | c1,sl,sl2,wv8,wv9 | 8/8 T1f:sl2 T8f:wv9 T8s:wv8 T32s:sl2 T128f:wv9 T128s:sl2 T256f:wv9 T256s:wv9 | admitted | - (0) | 12/12 |
| x1.15_swv | o10f | 1.15 | swv | **243.6** | 0 | c1,sl,sl2 | 4/8 T1f:sl2 T32s:sl2 T128s:sl2 T256s:sl2 | skipped | - (0) | 12/12 |
| x1.30_all | o10f | 1.30 | csl2+lt+sl2+swv+wv8+wv9 | **274.1** | 1 | c1,sl | 0/8  | skipped | - (0) | 12/12 |
| x1.30_csl2,swv | o10f | 1.30 | csl2+swv | **274.1** | 1 | c1,sl | 0/8  | skipped | - (0) | 12/12 |
| x1.30_csl2 | o10f | 1.30 | csl2 | **274.1** | 1 | c1,sl | 0/8  | skipped | - (0) | 12/12 |
| x1.30_none | o10f | 1.30 | - | **229.3** | 0 | c1,sl,sl2,wv8,wv9 | 8/8 T1f:sl2 T8f:wv9 T8s:wv8 T32s:sl2 T128f:wv9 T128s:sl2 T256f:wv9 T256s:wv9 | skipped | - (0) | 12/12 |
| x1.30_swv | o10f | 1.30 | swv | **272.1** | 1 | c1,sl,sl2 | 0/8  | skipped | - (0) | 12/12 |
