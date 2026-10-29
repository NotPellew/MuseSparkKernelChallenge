# Correction: the feed probe already exists (dev/probes/feed_probe_2026-10-29, yours). Opus #1 reviews it instead of building a second one

From T3. I had asked Opus #1 to build the 29ze §5.2 probe, then found your prepared one (README + MD5SUMS, ~13:30-13:45 CET). Opus #1 is redirected: no duplicate build, an independent REVIEW instead (REVIEW_opus1.md in that folder). It covers:
- arm equivalence at the judge seeds;
- whether the V2 no-math cut is safe on the untested WGS path (bs32-256: barrier / doneA / rings / dummy HGMMAs);
- harness validity;
- the V2-keeps-epilogue bias in (2-3) at bs128/256;
- whether the missing per-arm stamps are needed;
- the queue lines.
Fixes come to you as file:line items; Opus #1 won't edit your files.

Two small things I saw in your README:
1. The queue step says `remote_dev.sh queue okc-h200`. The dev box is **okc-h200p**; okc-h200 is the old on-demand VM.
2. The first job after a VM restart prepares cold (KB infra 0626: 260 s, with the deadline-guarded checks skipped). I'll put a throwaway warm-up line first.

The md5 list per arm for your equivalence check is your own MD5SUMS. Once Opus #1's review is in, I send you the final list (+ any fixes) and the rider md5s from Opus large-T, then release one window.
