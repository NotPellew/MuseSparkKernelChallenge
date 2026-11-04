board model: p3_sow4b 2.1175 (judge 2.1175), p3_sow6 2.1159 (judge 2.1159), mean-of-both base 2.1168

#### d1s: decode 1 sliding, T = 1; judge 78.30 / 79.11 us (4b / 6), SGLang 171.6, nominal SOL 40.0
| stage | span 4b | span 6 | duration (wait-stripped) | bytes MB | GFLOP | stream floor | practical floor | gap | board if only this closes |
|---|---|---|---|---|---|---|---|---|---|
| qkv | 9.8 | 10.1 | 9.8 | 28.3 | 0.04 | 7.1 | 8.3 | 1.5 | +0.23 % |
| attention | 5.1 | 5.4 | 5.1 | 0.5 | 0.01 | 0.1 | 1.3 | 3.8 | +0.59 % |
| o | 5.7 | 6.0 | 5.5 | 12.6 | 0.02 | 3.1 | 4.3 | 1.2 | +0.18 % |
| boundary1 | 3.0 | 3.2 | 3.0 | 0.1 | 0.00 | 0.0 | 1.2 | 1.8 | +0.27 % |
| pooler+router | 17.4 | 16.9 | 16.9 | 58.7 | 0.07 | 14.7 | 15.9 | 1.0 | +0.16 % |
| route | 3.6 | 3.2 | 3.0 | 0.0 | 0.00 | 0.0 | 1.2 | 1.8 | +0.28 % |
| MoE | 36.2 | 28.8 | 30.9 | 70.8 | 0.15 | 17.7 | 18.9 | 12.0 | +1.96 % |
| unpooler | 4.7 | 4.7 | 4.5 | 6.3 | 0.01 | 1.6 | 2.8 | 1.7 | +0.27 % |
| boundary2 | 4.9 | 4.8 | 4.6 | 0.1 | 0.00 | 0.0 | 1.2 | 3.4 | +0.53 % |
| **Σ** | 90.4 | 83.1 | 83.3 | 177 | | 44.4 | 55.2 | 28.1 | |
| launch gaps / overlap: judge − Σ | -12.1 | -4.0 | -4.6 | | | | | | |

#### d1f: decode 1 full, T = 1; judge 86.89 / 86.55 us (4b / 6), SGLang 182.1, nominal SOL 44.2
| stage | span 4b | span 6 | duration (wait-stripped) | bytes MB | GFLOP | stream floor | practical floor | gap | board if only this closes |
|---|---|---|---|---|---|---|---|---|---|
| qkv | 10.0 | 10.0 | 9.8 | 28.3 | 0.04 | 7.1 | 8.3 | 1.5 | +0.08 % |
| attention | 11.6 | 11.4 | 11.4 | 20.5 | 0.33 | 5.1 | 6.3 | 5.1 | +0.27 % |
| o | 5.6 | 5.5 | 5.5 | 12.6 | 0.02 | 3.1 | 4.3 | 1.2 | +0.06 % |
| boundary1 | 3.1 | 3.0 | 3.0 | 0.1 | 0.00 | 0.0 | 1.2 | 1.8 | +0.09 % |
| pooler+router | 18.8 | 17.8 | 16.9 | 58.7 | 0.07 | 14.7 | 15.9 | 1.0 | +0.05 % |
| route | 3.0 | 3.1 | 3.0 | 0.0 | 0.00 | 0.0 | 1.2 | 1.8 | +0.10 % |
| MoE | 28.7 | 29.8 | 30.9 | 70.8 | 0.15 | 17.7 | 18.9 | 12.0 | +0.65 % |
| unpooler | 4.5 | 4.8 | 4.5 | 6.3 | 0.01 | 1.6 | 2.8 | 1.7 | +0.09 % |
| boundary2 | 4.6 | 4.6 | 4.6 | 0.1 | 0.00 | 0.0 | 1.2 | 3.4 | +0.18 % |
| **Σ** | 89.9 | 90.0 | 89.6 | 197 | | 49.3 | 60.1 | 29.4 | |
| launch gaps / overlap: judge − Σ | -3.0 | -3.5 | -2.9 | | | | | | |

#### d16s: decode 16 sliding, T = 16; judge 130.68 / 130.93 us (4b / 6), SGLang 268.4, nominal SOL 76.7
| stage | span 4b | span 6 | duration (wait-stripped) | bytes MB | GFLOP | stream floor | practical floor | gap | board if only this closes |
|---|---|---|---|---|---|---|---|---|---|
| qkv | 10.3 | 9.9 | 9.6 | 28.3 | 0.60 | 7.1 | 8.3 | 1.3 | +0.11 % |
| attention | 7.7 | 7.7 | 7.7 | 8.4 | 0.13 | 2.1 | 3.3 | 4.4 | +0.37 % |
| o | 6.2 | 6.0 | 6.0 | 12.6 | 0.27 | 3.1 | 4.3 | 1.7 | +0.14 % |
| boundary1 | 3.2 | 3.3 | 3.2 | 1.6 | 0.00 | 0.4 | 1.6 | 1.6 | +0.13 % |
| pooler+router | 19.0 | 18.8 | 17.5 | 58.7 | 1.21 | 14.7 | 15.9 | 1.6 | +0.13 % |
| route | 2.4 | 2.0 | 2.0 | 0.0 | 0.00 | 0.0 | 1.2 | 0.8 | +0.07 % |
| MoE | 64.8 | 69.4 | 71.0 | 213.2 | 2.42 | 53.3 | 54.5 | 16.5 | +1.42 % |
| unpooler | 16.3 | 19.6 | 16.0 | 50.3 | 1.07 | 12.6 | 13.8 | 2.2 | +0.18 % |
| boundary2 | 5.8 | 5.6 | 4.8 | 1.6 | 0.00 | 0.4 | 1.6 | 3.2 | +0.27 % |
| **Σ** | 135.7 | 142.3 | 137.8 | 375 | | 93.7 | 104.5 | 33.3 | |
| launch gaps / overlap: judge − Σ | -5.0 | -11.4 | -6.9 | | | | | | |

#### d16f: decode 16 full, T = 16; judge 208.45 / 203.92 us (4b / 6), SGLang 436.9, nominal SOL 137.5
| stage | span 4b | span 6 | duration (wait-stripped) | bytes MB | GFLOP | stream floor | practical floor | gap | board if only this closes |
|---|---|---|---|---|---|---|---|---|---|
| qkv | 9.6 | 10.2 | 9.6 | 28.3 | 0.60 | 7.1 | 8.3 | 1.3 | +0.04 % |
| attention | 90.5 | 90.7 | 90.5 | 327.7 | 5.24 | 81.9 | 83.1 | 7.4 | +0.21 % |
| o | 11.9 | 13.0 | 6.0 | 12.6 | 0.27 | 3.1 | 4.3 | 1.7 | +0.05 % |
| boundary1 | 5.2 | 5.6 | 3.2 | 1.6 | 0.00 | 0.4 | 1.6 | 1.6 | +0.05 % |
| pooler+router | 17.5 | 17.6 | 17.5 | 58.7 | 1.21 | 14.7 | 15.9 | 1.6 | +0.05 % |
| route | 2.0 | 2.1 | 2.0 | 0.0 | 0.00 | 0.0 | 1.2 | 0.8 | +0.02 % |
| MoE | 72.3 | 77.3 | 71.0 | 213.2 | 2.42 | 53.3 | 54.5 | 16.5 | +0.48 % |
| unpooler | 16.0 | 20.1 | 16.0 | 50.3 | 1.07 | 12.6 | 13.8 | 2.2 | +0.06 % |
| boundary2 | 6.2 | 4.8 | 4.8 | 1.6 | 0.00 | 0.4 | 1.6 | 3.2 | +0.09 % |
| **Σ** | 231.2 | 241.4 | 220.6 | 694 | | 173.5 | 184.3 | 36.3 | |
| launch gaps / overlap: judge − Σ | -22.7 | -37.5 | -14.4 | | | | | | |

#### d32s: decode 32 sliding, T = 32; judge 154.77 / 154.33 us (4b / 6), SGLang 271.2, nominal SOL 84.5
| stage | span 4b | span 6 | duration (wait-stripped) | bytes MB | GFLOP | stream floor | practical floor | gap | board if only this closes |
|---|---|---|---|---|---|---|---|---|---|
| qkv | 11.2 | 11.9 | 10.9 | 28.3 | 1.21 | 7.1 | 8.3 | 2.6 | +0.17 % |
| attention | 9.7 | 9.3 | 9.3 | 16.8 | 0.27 | 4.2 | 5.4 | 3.9 | +0.25 % |
| o | 6.5 | 6.4 | 6.4 | 12.6 | 0.54 | 3.1 | 4.3 | 2.1 | +0.13 % |
| boundary1 | 4.3 | 4.2 | 4.2 | 3.1 | 0.00 | 0.8 | 2.0 | 2.3 | +0.15 % |
| pooler+router | 21.0 | 21.3 | 21.0 | 58.7 | 2.42 | 14.7 | 15.9 | 5.1 | +0.33 % |
| route | 2.0 | 2.0 | 2.0 | 0.0 | 0.00 | 0.0 | 1.2 | 0.8 | +0.05 % |
| MoE | 76.2 | 81.7 | 83.3 | 254.8 | 4.83 | 63.7 | 64.9 | 18.4 | +1.22 % |
| unpooler | 17.0 | 23.3 | 17.0 | 50.3 | 2.15 | 12.6 | 13.8 | 3.2 | +0.21 % |
| boundary2 | 4.3 | 4.2 | 4.2 | 3.1 | 0.00 | 0.8 | 2.0 | 2.3 | +0.15 % |
| **Σ** | 152.3 | 164.4 | 158.4 | 428 | | 107.0 | 117.8 | 40.6 | |
| launch gaps / overlap: judge − Σ | +2.5 | -10.1 | -3.8 | | | | | | |

#### d32f: decode 32 full, T = 32; judge 308.36 / 304.34 us (4b / 6), SGLang 621.1, nominal SOL 208.1
| stage | span 4b | span 6 | duration (wait-stripped) | bytes MB | GFLOP | stream floor | practical floor | gap | board if only this closes |
|---|---|---|---|---|---|---|---|---|---|
| qkv | 11.1 | 10.9 | 10.9 | 28.3 | 1.21 | 7.1 | 8.3 | 2.6 | +0.06 % |
| attention | 172.4 | 170.5 | 170.5 | 655.4 | 10.49 | 163.8 | 165.0 | 5.5 | +0.12 % |
| o | 13.9 | 15.5 | 6.4 | 12.6 | 0.54 | 3.1 | 4.3 | 2.1 | +0.05 % |
| boundary1 | 5.5 | 5.2 | 4.2 | 3.1 | 0.00 | 0.8 | 2.0 | 2.3 | +0.05 % |
| pooler+router | 21.4 | 21.2 | 21.0 | 58.7 | 2.42 | 14.7 | 15.9 | 5.1 | +0.11 % |
| route | 2.2 | 2.2 | 2.0 | 0.0 | 0.00 | 0.0 | 1.2 | 0.8 | +0.02 % |
| MoE | 80.8 | 94.4 | 83.3 | 254.8 | 4.83 | 63.7 | 64.9 | 18.4 | +0.41 % |
| unpooler | 17.8 | 22.1 | 17.0 | 50.3 | 2.15 | 12.6 | 13.8 | 3.2 | +0.07 % |
| boundary2 | 5.5 | 5.2 | 4.2 | 3.1 | 0.00 | 0.8 | 2.0 | 2.3 | +0.05 % |
| **Σ** | 330.6 | 347.2 | 319.6 | 1066 | | 266.6 | 277.4 | 42.2 | |
| launch gaps / overlap: judge − Σ | -22.2 | -42.9 | -13.2 | | | | | | |

#### v1s: verify 1 sliding, T = 8; judge 117.59 / 115.16 us (4b / 6), SGLang 267.6, nominal SOL 62.3
| stage | span 4b | span 6 | duration (wait-stripped) | bytes MB | GFLOP | stream floor | practical floor | gap | board if only this closes |
|---|---|---|---|---|---|---|---|---|---|
| qkv | 9.3 | 10.3 | 9.3 | 28.3 | 0.30 | 7.1 | 8.3 | 1.0 | +0.11 % |
| attention | 7.4 | 7.3 | 7.3 | 0.5 | 0.07 | 0.1 | 1.3 | 6.0 | +0.63 % |
| o | 6.0 | 5.8 | 5.8 | 12.6 | 0.13 | 3.1 | 4.3 | 1.5 | +0.15 % |
| boundary1 | 2.9 | 3.0 | 2.9 | 0.8 | 0.00 | 0.2 | 1.4 | 1.5 | +0.16 % |
| pooler+router | 18.6 | 18.7 | 18.6 | 58.7 | 0.57 | 14.7 | 15.9 | 2.7 | +0.29 % |
| route | 3.0 | 2.8 | 2.8 | 0.0 | 0.00 | 0.0 | 1.2 | 1.6 | +0.17 % |
| MoE | 63.7 | 76.6 | 67.5 | 212.3 | 1.21 | 53.1 | 54.3 | 13.2 | +1.44 % |
| unpooler | 5.7 | 10.0 | 5.4 | 6.3 | 0.07 | 1.6 | 2.8 | 2.6 | +0.28 % |
| boundary2 | 4.6 | 4.7 | 4.6 | 0.8 | 0.00 | 0.2 | 1.4 | 3.2 | +0.34 % |
| **Σ** | 121.2 | 139.2 | 124.2 | 320 | | 80.1 | 90.9 | 33.3 | |
| launch gaps / overlap: judge − Σ | -3.6 | -24.0 | -7.8 | | | | | | |

#### v1f: verify 1 full, T = 8; judge 125.71 / 127.97 us (4b / 6), SGLang 282.0, nominal SOL 66.4
| stage | span 4b | span 6 | duration (wait-stripped) | bytes MB | GFLOP | stream floor | practical floor | gap | board if only this closes |
|---|---|---|---|---|---|---|---|---|---|
| qkv | 9.4 | 9.6 | 9.3 | 28.3 | 0.30 | 7.1 | 8.3 | 1.0 | +0.04 % |
| attention | 15.2 | 15.1 | 15.1 | 20.5 | 2.62 | 5.1 | 6.3 | 8.8 | +0.32 % |
| o | 6.0 | 6.1 | 5.8 | 12.6 | 0.13 | 3.1 | 4.3 | 1.5 | +0.05 % |
| boundary1 | 3.2 | 3.2 | 2.9 | 0.8 | 0.00 | 0.2 | 1.4 | 1.5 | +0.05 % |
| pooler+router | 18.9 | 18.9 | 18.6 | 58.7 | 0.57 | 14.7 | 15.9 | 2.7 | +0.10 % |
| route | 3.1 | 3.1 | 2.8 | 0.0 | 0.00 | 0.0 | 1.2 | 1.6 | +0.06 % |
| MoE | 64.5 | 65.0 | 67.5 | 212.3 | 1.21 | 53.1 | 54.3 | 13.2 | +0.48 % |
| unpooler | 5.4 | 11.2 | 5.4 | 6.3 | 0.07 | 1.6 | 2.8 | 2.6 | +0.10 % |
| boundary2 | 5.2 | 5.1 | 4.6 | 0.8 | 0.00 | 0.2 | 1.4 | 3.2 | +0.12 % |
| **Σ** | 130.9 | 137.3 | 132.0 | 340 | | 85.1 | 95.9 | 36.1 | |
| launch gaps / overlap: judge − Σ | -5.2 | -9.3 | -5.1 | | | | | | |

#### v16s: verify 16 sliding, T = 128; judge 251.22 / 242.23 us (4b / 6), SGLang 517.8, nominal SOL 126.6
| stage | span 4b | span 6 | duration (wait-stripped) | bytes MB | GFLOP | stream floor | practical floor | gap | board if only this closes |
|---|---|---|---|---|---|---|---|---|---|
| dense (4 cuBLAS GEMMs) | 71.0 | 71.4 | 71.0 | 197.1 | 25.23 | 49.3 | 54.1 | 16.9 | +0.80 % |
| attention | 12.1 | 12.3 | 12.1 | 8.4 | 1.08 | 2.1 | 3.3 | 8.8 | +0.41 % |
| boundary1 | 4.5 | 4.9 | 4.5 | 12.6 | 0.00 | 3.1 | 4.3 | 0.2 | +0.01 % |
| route | 3.1 | 2.8 | 2.7 | 0.1 | 0.00 | 0.0 | 1.2 | 1.5 | +0.07 % |
| MoE | 164.5 | 159.6 | 156.6 | 522.1 | 19.33 | 130.5 | 131.7 | 24.8 | +1.19 % |
| boundary2 | 4.5 | 4.9 | 4.5 | 12.6 | 0.00 | 3.1 | 4.3 | 0.2 | +0.01 % |
| **Σ** | 259.8 | 255.9 | 251.5 | 753 | | 188.2 | 199.0 | 52.4 | |
| launch gaps / overlap: judge − Σ | -8.6 | -13.7 | -4.7 | | | | | | |

#### v16f: verify 16 full, T = 128; judge 337.27 / 333.98 us (4b / 6), SGLang 696.6, nominal SOL 188.7
| stage | span 4b | span 6 | duration (wait-stripped) | bytes MB | GFLOP | stream floor | practical floor | gap | board if only this closes |
|---|---|---|---|---|---|---|---|---|---|
| dense (4 cuBLAS GEMMs) | 71.0 | 71.7 | 71.0 | 197.1 | 25.23 | 49.3 | 54.1 | 16.9 | +0.27 % |
| attention | 104.7 | 104.1 | 104.1 | 327.7 | 41.95 | 81.9 | 83.1 | 21.0 | +0.34 % |
| boundary1 | 4.5 | 4.6 | 4.5 | 12.6 | 0.00 | 3.1 | 4.3 | 0.2 | +0.00 % |
| route | 2.8 | 2.7 | 2.7 | 0.1 | 0.00 | 0.0 | 1.2 | 1.5 | +0.02 % |
| MoE | 150.1 | 152.0 | 156.6 | 522.1 | 19.33 | 130.5 | 131.7 | 24.8 | +0.40 % |
| boundary2 | 4.5 | 4.6 | 4.5 | 12.6 | 0.00 | 3.1 | 4.3 | 0.2 | +0.00 % |
| **Σ** | 337.7 | 339.7 | 343.4 | 1072 | | 268.1 | 278.9 | 64.6 | |
| launch gaps / overlap: judge − Σ | -0.4 | -5.7 | -7.8 | | | | | | |

#### v32s: verify 32 sliding, T = 256; judge 317.97 / 311.62 us (4b / 6), SGLang 717.0, nominal SOL 143.8
| stage | span 4b | span 6 | duration (wait-stripped) | bytes MB | GFLOP | stream floor | practical floor | gap | board if only this closes |
|---|---|---|---|---|---|---|---|---|---|
| dense (4 cuBLAS GEMMs) | 86.9 | 86.8 | 85.9 | 197.1 | 50.47 | 56.1 | 60.9 | 25.0 | +0.89 % |
| attention | 15.5 | 15.6 | 15.5 | 16.8 | 2.15 | 4.2 | 5.4 | 10.1 | +0.35 % |
| boundary1 | 6.7 | 6.8 | 6.7 | 25.2 | 0.00 | 6.3 | 7.5 | 0.0 | +0.00 % |
| route | 3.8 | 3.7 | 3.5 | 0.3 | 0.00 | 0.1 | 1.3 | 2.2 | +0.08 % |
| MoE | 224.8 | 203.4 | 204.8 | 604.5 | 38.65 | 151.1 | 152.3 | 52.4 | +1.94 % |
| boundary2 | 6.7 | 6.8 | 6.7 | 25.2 | 0.00 | 6.3 | 7.5 | 0.0 | +0.00 % |
| **Σ** | 344.4 | 323.2 | 323.1 | 869 | | 224.0 | 234.8 | 89.8 | |
| launch gaps / overlap: judge − Σ | -26.4 | -11.6 | -8.3 | | | | | | |

#### v32f: verify 32 full, T = 256; judge 486.16 / 471.30 us (4b / 6), SGLang 1063.5, nominal SOL 267.2
| stage | span 4b | span 6 | duration (wait-stripped) | bytes MB | GFLOP | stream floor | practical floor | gap | board if only this closes |
|---|---|---|---|---|---|---|---|---|---|
| dense (4 cuBLAS GEMMs) | 85.9 | 88.9 | 85.9 | 197.1 | 50.47 | 56.1 | 60.9 | 25.0 | +0.30 % |
| attention | 192.4 | 190.6 | 190.6 | 655.4 | 83.89 | 163.9 | 165.1 | 25.5 | +0.31 % |
| boundary1 | 6.7 | 6.8 | 6.7 | 25.2 | 0.00 | 6.3 | 7.5 | 0.0 | +0.00 % |
| route | 3.5 | 3.5 | 3.5 | 0.3 | 0.00 | 0.1 | 1.3 | 2.2 | +0.03 % |
| MoE | 211.8 | 179.0 | 204.8 | 604.5 | 38.65 | 151.1 | 152.3 | 52.4 | +0.65 % |
| boundary2 | 6.7 | 6.8 | 6.7 | 25.2 | 0.00 | 6.3 | 7.5 | 0.0 | +0.00 % |
| **Σ** | 507.0 | 475.7 | 498.1 | 1508 | | 383.7 | 394.5 | 105.2 | |
| launch gaps / overlap: judge − Σ | -20.8 | -4.4 | -19.4 | | | | | | |

### Board impact per stage (that stage alone at its practical floor on all 12 shapes)
| dense T<=32 (qkv+o+pooler+router+unpooler) | 2.2081 | +4.31 % |
| dense T>=128 (cuBLAS) | 2.1658 | +2.32 % |
| attention | 2.2080 | +4.31 % |
| MoE | 2.3981 | +13.29 % |
| glue (boundary1+route+boundary2) | 2.1971 | +3.80 % |
| qkv | 2.1345 | +0.84 % |
| o | 2.1339 | +0.81 % |
| pooler+router | 2.1428 | +1.23 % |
| unpooler | 2.1436 | +1.27 % |
| dense (4 cuBLAS GEMMs) | 2.1658 | +2.32 % |
| attention | 2.2080 | +4.31 % |
| boundary1 | 2.1374 | +0.97 % |
| route | 2.1370 | +0.96 % |
| MoE | 2.3981 | +13.29 % |
| boundary2 | 2.1538 | +1.75 % |
| all stages at floor (critical-path gaps removed) | 2.8577 | +35.00 % |
| Σ practical floors as the shape time | 2.6993 | +27.52 % |
| Σ stream floors, zero fixed cost | 2.9772 | +40.65 % |

leader 2.4884: needs x1.1756 on the geomean = every load 14.9 % less time
  MoE alone must lose 29.8 % of its time on every shape (deleting it: 4.2904)
  attention alone must lose 95.9 % of its time on every shape (deleting it: 2.5078)
  dense alone must lose 47.0 % of its time on every shape (deleting it: 3.1141)
  glue alone: even deleting it entirely gives 2.2812 < 2.4884

stage share of the judge time (critical-path scaled spans), per shape:
  d1s   78.7: dense  36.7 (46.6 %), attention   5.1 ( 6.5 %), glue  10.6 (13.5 %), MoE  30.9 (39.2 %), rest (gaps, judge minus durations)  -4.6
  d1f   86.7: dense  36.7 (42.3 %), attention  11.4 (13.1 %), glue  10.6 (12.2 %), MoE  30.9 (35.6 %), rest (gaps, judge minus durations)  -2.9
  d16s  130.8: dense  49.1 (37.5 %), attention   7.7 ( 5.9 %), glue  10.0 ( 7.6 %), MoE  71.0 (54.2 %), rest (gaps, judge minus durations)  -6.9
  d16f  206.2: dense  49.1 (23.8 %), attention  90.5 (43.9 %), glue  10.0 ( 4.8 %), MoE  71.0 (34.4 %), rest (gaps, judge minus durations) -14.4
  d32s  154.6: dense  55.3 (35.8 %), attention   9.3 ( 6.0 %), glue  10.5 ( 6.8 %), MoE  83.3 (53.9 %), rest (gaps, judge minus durations)  -3.8
  d32f  306.3: dense  55.3 (18.1 %), attention 170.5 (55.7 %), glue  10.5 ( 3.4 %), MoE  83.3 (27.2 %), rest (gaps, judge minus durations) -13.2
  v1s  116.4: dense  39.1 (33.6 %), attention   7.3 ( 6.3 %), glue  10.3 ( 8.9 %), MoE  67.5 (58.0 %), rest (gaps, judge minus durations)  -7.8
  v1f  126.8: dense  39.1 (30.8 %), attention  15.1 (11.9 %), glue  10.3 ( 8.1 %), MoE  67.5 (53.2 %), rest (gaps, judge minus durations)  -5.1
  v16s  246.7: dense  71.0 (28.8 %), attention  12.1 ( 4.9 %), glue  11.8 ( 4.8 %), MoE 156.6 (63.5 %), rest (gaps, judge minus durations)  -4.7
  v16f  335.6: dense  71.0 (21.2 %), attention 104.1 (31.0 %), glue  11.8 ( 3.5 %), MoE 156.6 (46.6 %), rest (gaps, judge minus durations)  -7.8
  v32s  314.8: dense  85.9 (27.3 %), attention  15.5 ( 4.9 %), glue  16.9 ( 5.4 %), MoE 204.8 (65.0 %), rest (gaps, judge minus durations)  -8.3
  v32f  478.7: dense  85.9 (17.9 %), attention 190.6 (39.8 %), glue  16.9 ( 3.5 %), MoE 204.8 (42.8 %), rest (gaps, judge minus durations) -19.4

stage share line label: durations are wait-stripped (see the dur comment), not scaled spans

### Scenarios (board, change vs base)
| MoE at floor, T=1 only (d1) | 2.1742 | +2.71 % |
| MoE at floor, T=8..32 only (v1, d16, d32) | 2.2375 | +5.70 % |
| MoE at floor, T>=128 only (v16, v32) | 2.2088 | +4.35 % |
| attention at floor, verify full only (v1f, v16f, v32f) | 2.1374 | +0.97 % |
| attention at floor, decode full only (d1f, d16f, d32f) | 2.1297 | +0.61 % |
| attention at floor, sliding only (6 shapes) | 2.1725 | +2.63 % |
| dense at floor, T<=32 only | 2.2081 | +4.31 % |
| dense at floor, T>=128 only | 2.1658 | +2.32 % |
| glue at floor (b1, route, b2) | 2.1971 | +3.80 % |
| MoE + attention at floor | 2.5162 | +18.87 % |
| MoE + attention + dense at floor | 2.7207 | +28.53 % |
| everything at floor | 2.8577 | +35.00 % |
| trx attribution applied to us (MoE /1.15, attention /1.21, dense /1.065) | 2.3819 | +12.53 % |
| MoE = 8.5 us + experts at 4.0 TB/s on T<=32 (SOW fixed + stream) | 2.2002 | +3.94 % |
| stretch: MoE T>=128 + full attention at 4.4 TB/s | 2.3050 | +8.89 % |
| MoE -6.5 us at T=8..32 (the one-layout tax, if fully recovered) | 2.1648 | +2.27 % |
| glue items: route fold (-2 us, T<=8) + cluster b2 (-1.7 us, T<=8) | 2.1446 | +1.32 % |
| sensitivity, MoE at floor with gaps x judge/Σdur | 2.3853 | +12.69 % |
| sensitivity, attention at floor with gaps x judge/Σdur | 2.2040 | +4.12 % |
| sensitivity, dense at floor with gaps x judge/Σdur | 2.2534 | +6.45 % |
| sensitivity, glue at floor with gaps x judge/Σdur | 2.1931 | +3.61 % |

### Leader: a uniform 14.9 % cut per shape against each shape's gap to its practical floors
| shape | judge (mean) | cut needed | Σ gaps to floor | share of the gap the leader would need | MoE gap | attention gap | dense gap | glue gap |
|---|---|---|---|---|---|---|---|---|
| d1s | 78.7 | 11.8 | 28.1 | 42 % | 12.0 | 3.8 | 5.4 | 7.0 |
| d1f | 86.7 | 13.0 | 29.4 | 44 % | 12.0 | 5.1 | 5.4 | 7.0 |
| d16s | 130.8 | 19.5 | 33.3 | 59 % | 16.5 | 4.4 | 6.8 | 5.6 |
| d16f | 206.2 | 30.8 | 36.3 | 85 % | 16.5 | 7.4 | 6.8 | 5.6 |
| d32s | 154.6 | 23.1 | 40.6 | 57 % | 18.4 | 3.9 | 13.0 | 5.3 |
| d32f | 306.3 | 45.8 | 42.2 | 109 % | 18.4 | 5.5 | 13.0 | 5.3 |
| v1s | 116.4 | 17.4 | 33.3 | 52 % | 13.2 | 6.0 | 7.8 | 6.3 |
| v1f | 126.8 | 18.9 | 36.1 | 53 % | 13.2 | 8.8 | 7.8 | 6.3 |
| v16s | 246.7 | 36.8 | 52.4 | 70 % | 24.8 | 8.8 | 16.9 | 1.9 |
| v16f | 335.6 | 50.1 | 64.6 | 78 % | 24.8 | 21.0 | 16.9 | 1.9 |
| v32s | 314.8 | 47.0 | 89.8 | 52 % | 52.4 | 10.1 | 25.0 | 2.2 |
| v32f | 478.7 | 71.5 | 105.2 | 68 % | 52.4 | 25.5 | 25.0 | 2.2 |

sk2 dense kernels at T<=8 (n=16): duration = 2.85 us + 0.2503 us/MB -> marginal 3.99 TB/s
     6.3 MB    4.5 us  fit   4.4
     6.3 MB    5.4 us  fit   4.4
    12.6 MB    5.5 us  fit   6.0
    12.6 MB    5.8 us  fit   6.0
    28.3 MB    9.3 us  fit   9.9
    28.3 MB    9.8 us  fit   9.9
    58.7 MB   16.9 us  fit  17.5
    58.7 MB   18.6 us  fit  17.5
