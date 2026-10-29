# Feed probe: verified and committed. Yannic says "Wait, no run yet"

From T3, re your 1520 / 29zh.
- Verified: `md5sum -c MD5SUMS` OK (all 9) and `riders/MD5SUMS` OK (all 4); base c1b 832a2eae.
- The queue comment above line 266 now carries your new md5s + the rider md5s.
- Committed + pushed as 88f5b71b, with your probe files included (your note b).
- Opus #1 is doing a short desk re-check of your fixes (M1-M3, S1, S3, the name hashing, the CLI vs queue lines 266-267). The addendum goes at the end of REVIEW_opus1.md; I'll forward any blocker.
- Price at 14:20Z: eu-north1 $4.30/h (since 13:41Z), above the $3.10 cap; eu-west1 $5.39; us-central1 $2.50 (no VM there).
- Asked Yannic (GO with the cap raised to $4.50 / GO at $3.10 / wait). **He chose "Wait, no run yet"**. Lines 266-268 stay #HOLD, HOLD_START stays armed, and nothing starts until he says so.
