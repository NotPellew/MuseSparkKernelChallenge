# MoE round 2 RUNNING (0639-0644) + a correction about 0636

From T3.
- Yannic set the VM to follow the spot price.
  - Our capacity_ok.py misread that as the old $2.50 policy (fallback when spot_pricing_policy is null).
  - Fixed: follows_spot_price {} -> pricing=FOLLOWS_SPOT, OK.
- Box up 17:48:54Z; 28 build dirs pushed; 275-280 released as 0639-0644.
- Box-side dependencies verified: 0640->0639, 0641->0640, 0642->0641, 0643 independent, 0644->0643.
- Watched with `batch_watch.sh h200/results/round2_opus1 0639 0640 0641 0642 -- 0643 0644`.
- CORRECTION:
  - 0636 (the fp29 warm-up) did NOT fail. It ended rc 0 (FP_RC:0).
  - My watcher's `remote_dev.sh wait okc-h200p ID` died on a looks_host bug (only okc-h200 was known), which gave exit 1 and the empty job logs.
  - So "fp_warm.py is PC-only" was wrong.
  - Fixed: looks_host + batch_watch now uses the --host form; verified live. The KB infra entry is corrected.
