| run | concurrency | turns ok / planned, bad | tokens per turn | client exit | identical turns vs e_a |
|---|---|---|---|---|---|
| e_a | 1 | 3 / 3, 0 bad | 220 (n=3) | client c=1 rc=0 |  |
| e_a | 4 | 12 / 12, 0 bad | 220 (n=12) | client c=4 rc=0 |  |
| e_b | 1 | 3 / 3, 0 bad | 220 (n=3) | client c=1 rc=0 | 0 of 3 |
| e_b | 4 | 12 / 12, 0 bad | 220 (n=12) | client c=4 rc=0 | 0 of 12 |
| g_a | 1 | 3 / 3, 0 bad | 220 (n=3) | client c=1 rc=0 | 0 of 3 |
| g_a | 4 | 12 / 12, 0 bad | 220 (n=12) | client c=4 rc=0 | 0 of 12 |
| g_b | 1 | 3 / 3, 0 bad | 220 (n=3) | client c=1 rc=0 | 0 of 3 |
| g_b | 4 | 12 / 12, 0 bad | 220 (n=12) | client c=4 rc=0 | 0 of 12 |

Arms: e_a, e_b = v2e (eaeb7407); g_a = v2g draft dc39edfc (superseded); g_b = v2g 047ddc3b. Tiny model regenerated with make_tiny.py (config md5 6d7e60d2, verify_tiny PASS). LOCAL-ONLY args as the 2026-11-10 rehearsal (r3): --cuda-graph-max-bs-prefill 2048 --mem-fraction-static 0.65, SGLANG_FORCE_FUSED_OP_BACKEND=triton.
