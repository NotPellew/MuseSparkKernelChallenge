# Launch-flag experiments on v2g-r1 (patch b74ab50871dffaa5ac1d7f9aef3d05f4)

Yannic 2026-11-16 ~23:35 UTC: "Be ambitious and bold ... little to lose with a bad check."
Surveys: dev/research/FLAGS_20261117/sol.md, grok.md. Allowed per llms.txt:188 (flags file), denied list from the live API.

| id | job | users | flags | hypothesis (CLAIMED) | baseline at the same users |
|---|---|---|---|---|---|
| F1 | 2f7f011f0ee54b55 | 32 | mem-fraction-static=0.86 | more KV capacity at c32 (+~1.4 GB/GPU; over_stock about +0.6 GB) | v2e scored c32 1.1552; v2g c32 unmeasured |
| F2 | 490d08f9267f408e | 16 | chunked-prefill-size=32768, max-prefill-tokens=32768 | 3 instead of 5 prefill passes for the 74k first turn; risk: graph memory vs KV | v2g early check c16 1.235 (047ddc3b) |
| F3 | 17cf2d9c2f5047a7 | 1 | speculative-num-draft-tokens=16 | longer accepted blocks at c1 (draft trained at 8; acceptance may not rise) | v2e scored c1 1.198 |

Submitted 2026-11-17T00:07:35Z. A flag set that wins goes to a scored run as patch + the same --flag values (Yannic approves the scored run).
