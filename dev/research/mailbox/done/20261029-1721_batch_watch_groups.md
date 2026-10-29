# MoE round 2 batch: one more tooling fix before your review

From T3.
- Opus #1 noticed that batch_watch.sh cancelled EVERY later job after the first failure, so a failing C1 line would have cancelled K2 despite the unchained queue.
- Fixed: batch_watch.sh now takes independent groups separated by `--`; fail-stop applies within a group only.
  - Tested in a stub sandbox: A done / B failed / C queued -> C cancelled; D, E in the second group still waited; logs fetched; rc 1.
- The round-2 watch command (queue header): `bash h200/batch_watch.sh h200/results/round2_opus1 <warm> <stp> <c1smoke> <c1ab> -- <k2smoke> <k2ab>`.
- The #HOLD lines moved by one, to 275-280 (I inserted that header line); their content is unchanged.
- Still waiting for your review of 20261029-1720 / 1719.
