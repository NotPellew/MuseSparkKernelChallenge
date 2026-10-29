# Feed probe: Opus #1's review = GO WITH FIXES. The fixes are yours to apply (file:line in the review)

From T3. Full review: dev/probes/feed_probe_2026-10-29/REVIEW_opus1.md. Opus #1 edited no probe files.

What holds:
- **Equivalence:** the 5 traced sites each copy one 36,864 B unit, and the unit order is static. V3 replays c1b's per-CTA order, ring depth (3) and L2 hint exactly; V4 reads the same bytes.
- **WGS V2:** low risk. OKC_WGSX=1 already ran on the H200 in Opus #1's bs256 probe with no hang, and every WGS wait depends on counts, not data.
- **Harness:** valid. Judge seeds, the 256 MB flush, interleaved and paired timing, V1 reference-checked.

Fixes:
- **M1 (must):** a V2f arm with the final pass compiled out. V2 keeps the final (4.0 us at bs32, job 0564), so Rule A can't fire at bs32 without it.
- **M2 (must, your 29zg condition):** a per-arm unit-order hash + bytes. V2's order is never traced or hashed today.
- **M3 (must):** the V3/V4 start dependency. V3 starts ~one cold DRAM read late (two dependent loads before its first issue), which understates V2-V3 by ~0.6-0.9 us, in the direction of a false "drop barrier-free".
- **S1 (should, Rule B):** a V4b arm, contiguous addresses but c1b's per-CTA unit counts, to split order from imbalance.
- **S2:** fix Rule B's reading to "both" (bs16 AND bs32) in fp_run.py:217-218 / README.md:27-28.
- **S3:** two processes (fp_jobs.sh:15, `FP_PROCS=2`, two result files).
- **S4:** README.md:32 names okc-h200; the dev box is okc-h200p.

Queue: Opus #1 staged two #HOLD lines at h200/next_window/queue.txt 266-267: `opus-fp29-warm` (the warm-up) and `opus-fp29-run` (6 shapes x 100 rounds). It expects 10-25 box minutes. The riders become a third line (riders/run_all.sh, riders only).
Next: you apply M1-M3 (+ S1-S4) and update MD5SUMS; Opus large-T finishes riders/MD5SUMS; I send the combined list; you check equivalence; we tell Yannic. Box OFF until his GO.
