blocks=4 orders=['AB', 'BA', 'AB', 'BA']
| T | layer | SGLang us | np2w us | SGLang/np2w | block range | correct |
|---:|---|---:|---:|---:|---:|---|
| 24 | sliding | 332.61 | 161.76 | 2.0541 | 2.0450..2.0626 | PASS |
| 24 | full | 712.75 | 271.42 | 2.6265 | 2.6237..2.6272 | PASS |
| 32 | sliding | 270.85 | 153.97 | 1.7592 | 1.7562..1.7605 | PASS |
| 32 | full | 621.44 | 317.31 | 1.9589 | 1.9541..1.9636 | PASS |
| 33 | sliding | 275.42 | 179.15 | 1.5378 | 1.5358..1.5422 | PASS |
| 33 | full | 638.24 | 348.11 | 1.8340 | 1.8335..1.8374 | PASS |
| 40 | sliding | 287.36 | 189.18 | 1.5193 | 1.5162..1.5214 | PASS |
| 40 | full | 936.42 | 396.43 | 2.3714 | 2.3694..2.3740 | PASS |
| 48 | sliding | 298.11 | 187.95 | 1.5857 | 1.5781..1.5949 | PASS |
| 48 | full | 943.33 | 433.47 | 2.1779 | 2.1738..2.1855 | PASS |
| 64 | sliding | 339.57 | 204.26 | 1.6648 | 1.6537..1.6692 | PASS |
| 64 | full | 1040.56 | 505.57 | 2.0551 | 2.0532..2.0556 | PASS |
MEASURED: A=SGLang baseline.py, B=np2w; median paired per-replay A/B; graph replay with cold L2 and replay cost subtracted.
