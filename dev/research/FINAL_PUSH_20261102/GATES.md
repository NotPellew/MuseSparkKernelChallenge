# Submit gates for the final push (Yannic 2026-11-02 ~11:22 UTC)

One judge check of the exact md5 must beat the board file's MEAN judge draw by more than the noise band.
Also required: two reviews from different vendors, the 2,000-replay soak for async code, and the md5 re-asserted before `okc submit`.
Draws are MEASURED; the sources are dev/kb/judge_checks.md, dev/kb/attention_decode.md:181 and dev/kb/bf16_proj.md:82.

| problem | board file | draws | mean | band | check must exceed |
|---|---|---|---|---|---|
| muse_decode_layer | stack10 1c7a451e | 2.1347, 2.144 (run 5107ee25, check b51f1ab5) | 2.1394 | 1 % | **2.1607** |
| muse_moe_w4a16 | c1b 832a2eae | 2.3226, 2.3369 (run 484c9891, check f41edf96 (copy, 10-29, pre-ban)) | 2.3297 | 2 % | **2.3763** |
| muse_attention_decode | hard3 8c222e43 | 2.5645, 2.5948 (board row, check 2c036777) | 2.5796 | 2 % | **2.6312** |
| muse_bf16_proj | r13 hybrid ff4ddc0f | 1.5011, 1.5153, 1.5286 (run 9217ec59, checks 6862af53, 3e6185f4) | 1.5150 | 1 % | **1.5301** |
| muse_prefill_layer | hard2b | 1.8086, 1.8007 (board row 7ea4a2e9, check 4ebcc126) | 1.8047 | 3 % | **1.8588** |
