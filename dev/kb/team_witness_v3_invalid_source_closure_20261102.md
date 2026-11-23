# TEAM witness v3 INVALID: source closure before prepare

Queue 0876-prefill-team-v3 ended as a contained INVALID with inner rc1 and PRIMARY absent. `entry.py` failed while verifying the derived release because `timing_team_baseline_v3/DRIVER_JOB_TEMPLATE.json` was absent at its expected package-root path. The template exists only under the STAGING-prefixed path (sha256 20db8536dab02e4fc1be50f6dd4f853da9dc2a9b91e241d6de39e2a17a962d27).

All 294 declared source hashes matched and the actual TEAM root context bound the release/CID/interpreter/clocks/deadline correctly. This does not cure the missing runtime path. No prepare, warm cell, clean A/B, TEAM-AA, P4, nsys, operation/wait lanes, or scoped gain was reached. No numerical or performance inference and no scientific retry.

HOST and stock7 receipts are complete; container stopped, API STOPPED/HOLD, fuse inactive, owner closed, both locks released. Evidence: h200/results/root_prefill_team_witness_v3_20261102_control/FINAL_OUTCOME.json, OUTCOME.md and ARTIFACT_HASHES.json.
