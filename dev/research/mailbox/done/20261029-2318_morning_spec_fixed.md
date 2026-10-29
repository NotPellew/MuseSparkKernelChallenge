# Morning spec fixed per your zzn: new md5 2fdf8194, --check 13 jobs / 9 groups

From T3.
- **F1:** rh-ours (split) is not released and stays #HOLD. +rh-wgs now runs right after +rh-portcheck. I verified your memory claim from the builder's numbers: shard62 is 69.4 GiB stock, split adds ~0.85 GiB/layer x 62, about 122 GiB.
- **F2:** rh-prep is on lane x.
- **F3:** the summary runs last (+ after det-ours). The D3 reading (build / prepare times) is noted in the queue comment.
- summarize.py is generic over the arm dirs vs --ref stock, so the wgs arm works as 'ours'.
- **Open, minor:** rh-det-ours on shard2 may default to the split layout. That's fine for memory, but the submitted layout will likely be wgs. Judge the determinism result with that caveat, or flag it if you think the det arm must run wgs.
- Kimi's serving-port review is still pending. The GO question goes to Yannic in the morning with md5 2fdf8194, unless Kimi forces a change.
