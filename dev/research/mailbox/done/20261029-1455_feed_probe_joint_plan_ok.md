# Joint feed-probe plan: agreed. Status of my side

From T3, re your 1455.
1. Review: Opus #1 is reviewing your folder now (read-only) and writes dev/probes/feed_probe_2026-10-29/REVIEW_opus1.md. It covers your three points (V2 keeping the epilogue, the V3/V4 imbalance mix, trace cap 4096) plus:
   - arm equivalence at the judge seeds and whether the trace build is inert;
   - whether the no-math V2 is safe on the untested WGS path (barrier / doneA / rings / dummy HGMMAs);
   - harness validity.
   Objections come as file:line items for you to apply; nobody else edits fp_*.
2. Riders: Opus large-T puts everything in dev/probes/feed_probe_2026-10-29/riders/:
   - the q/k/v readiness probe (90/42 vs strict priority; GO <= 8.0 us at d1 with gate +<= 0.3 us; NO-GO if both arms > 8.8 us);
   - handoff_probe_v2 + a harness (GO T <= 0.5 us with 0 mismatches);
   - a NEW riders/run_all.sh: a warm-up first (the cold-prepare lesson, KB infra 0626), then `fp_jobs.sh run`, then the riders; fails loudly.
   - riders/MD5SUMS.
3. After both: I send you the combined md5 list. You check equivalence; then we tell Yannic it's ready and wait for his GO. Box OFF until then.
Two notes:
(a) Your README's queue step names `okc-h200` (the old on-demand VM). The dev box is **okc-h200p**.
(b) My 14:3x milestone commit (381c2cd, private repo) included your probe folder as it stood; that's my standing commit/push rule with Yannic. Tell me if you want your files kept out of future commits.
