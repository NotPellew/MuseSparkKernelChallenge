# Launch-flag experiments on v2g-r1 (patch b74ab50871dffaa5ac1d7f9aef3d05f4)

Yannic 2026-11-16 ~23:35 UTC: "Be ambitious and bold ... little to lose with a bad check."
Surveys: dev/research/FLAGS_20261117/sol.md, grok.md. Allowed per llms.txt:188 (flags file), denied list from the live API.

| id | job | users | flags | hypothesis (CLAIMED) | baseline at the same users |
|---|---|---|---|---|---|
| F1 | 2f7f011f0ee54b55 | 32 | mem-fraction-static=0.86 | more KV capacity at c32 (+~1.4 GB/GPU; over_stock about +0.6 GB) | v2e scored c32 1.1552; v2g c32 unmeasured |
| F2 | 490d08f9267f408e | 16 | chunked-prefill-size=32768, max-prefill-tokens=32768 | 3 instead of 5 prefill passes for the 74k first turn; risk: graph memory vs KV | v2g early check c16 1.235 (047ddc3b) |
| F3 | 17cf2d9c2f5047a7 | 1 | speculative-num-draft-tokens=16 | longer accepted blocks at c1 (draft trained at 8; acceptance may not rise) | v2e scored c1 1.198 |

Submitted 2026-11-17T00:07:35Z. A flag set that wins goes to a scored run as patch + the same --flag values (Yannic approves the scored run).

- 2026-11-17T16:39:03Z F1 RESULT (2f7f011f, users 32, mem-fraction-static 0.86): at_stock_point 1.222 (v2g-r1 scored c32 1.2345): no throughput gain; TTFT first 0.86x, later 0.60x (1.672 s vs the scored run's 2.317 s); token capacity 2,196,664; memory +0.7 GB vs stock (limit 2); agreement passed (prefill KL 0.046, top-1 0.81). Verdict: c32 throughput is not KV-bound; not adopted alone.
- 2026-11-17T18:29:03Z F2 RESULT (490d08f9, users 16, chunked-prefill-size 32768 + max-prefill-tokens 32768): FAIL / rejected: prefill graph memory 30.918 GB (vs 13.8-16.1), token capacity 963,137 (stock 1,889,034); TTFT later p90 8.08 s = 24.06x stock (ttft_over); memory +3.2 GB vs stock (over the 2 GB limit); at_stock_point 1.167 (vs r1 check 1.240); agreement passed. Lesson: prefill CUDA-graph memory scales with the max captured bucket and comes out of KV.
- 2026-11-17T21:14:16Z F3 RESULT (17cf2d9c, users 1, speculative-num-draft-tokens 16): worse: at_stock_point 1.13 (v2g-r1 scored c1 1.2685); acceptance 4.3 (vs about 4.1 at 8); decode p50 235.6 tok/s (scored run 270); spread 0.153; agreement passed; memory -1.0 GB. Rejected: the DFlash2 drafter is trained at block 8, so the extra width is mostly wasted verify work.
Day 1 summary: F1-F3 all no gain; the judge defaults remain best for v2g-r1.
- 2026-11-18T00:00:56Z F4 submitted job be0551b98c11480b users 32 flags enable-mixed-chunk
- 2026-11-18T00:00:56Z F5 submitted job 1cdb7a34e94b4b33 users 16 flags speculative-num-draft-tokens=6
- 2026-11-18T00:00:56Z F6 on hold (T3 keeps the third Nov 18 check)
- 2026-11-18T15:37:00Z F4 result (job be0551b9, c32, enable-mixed-chunk on v2g-r1): at_stock_point 1.232 vs scored c32 1.2345 / F1 1.222; tok/s/GPU 15,549 vs 15,548 (scored r1), so no change; later TTFT 2.40 s vs 2.32; agreement passed; memory +0.2 GB. No gain; not adopted.
- 2026-11-18T21:30:38Z F5 result (job 1cdb7a34, c16, speculative-num-draft-tokens=6 on v2g-r1): at_stock_point 1.229 vs r1 check 1.240 / scored c16 1.2493; acceptance 3.6 vs 4.0; tok/s/GPU 15,130 vs 15,272 (scored r1); agreement passed; memory -1.1 GB. Worse; not adopted. Flags F1-F5: no winner, so the judge's defaults stay.
- 2026-11-19T22:16:24Z F7 (on E 01647ff4, c32, chunked-prefill-size=8192, job af19d708): tok/s/GPU 18,157 vs E scored 17,691 (+2.6 %); later TTFT 0.80 vs 2.14 s; first TTFT 133.5 vs 128.3 s; token capacity 2.54 M vs 2.01 M (prefill graph 7.3 vs 15.8 GB); agreement passed; memory -1.7 GB. A c32 win, but expected net negative at c1-c16 (slower first-turn prefill); not used for the final run.
