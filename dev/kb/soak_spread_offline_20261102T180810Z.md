# Soak spread offline review

Written UTC: 2026-11-02T18:08:10.866483+00:00. Offline review only; no GPU, box, okc, git or candidate edits.

TRIED: Rehashed and compared all archived blobs from soak2000_20261102T155033Z_Yz8Ols and soak2000_20261102T155328Z_SocH3G. BF16 md5 c3e90b88cc2093a624c62ad3012c1f27: BENIGN RK FP32 atomic order variation; 30/30 offline proposed-policy PASS. Attention md5 69bc91ed5172cf83d85e0d78cb9bcdca: benign numerical signature, 0-10 offline PASS; shape 11 numeric/cache/stale screen PASS but original checker completion UNKNOWN. Overall attention remains UNDETERMINED.

CAUSE: Three synced samples do not bound atomic-order output support; synced spreads are not all zero. RK, not the old redemit helper, was selected for both router shapes. Near-zero cancellation invalidates a fixed local-ULP-only gate. A two-reference-ULP proposal also rejected a synced BF16 binade crossing; symmetric endpoint spacing corrects it. Numerical envelopes remain post-hoc policy proposals, not race-freedom proofs.

DO-NOT-RETRY: Full soak solely because the old three-sample diameter gate failed; do not overwrite old FAIL/CRASH receipts.

REVISIT: Complete attention shape 11 only, NEW namespace, same md5, 7200 s watchdog, or finish checking retained outputs with regenerated exact inputs. No new runtime authority is granted.

Report and separately named patch proposal: h200/results/box_swaps_20261102T154819Z/SPREAD_ANALYSIS.md and soak_v2_criterion_proposal.py. Existing real unordered-copy fixture retains 187/200 queued detections, 0/48 synced failures on CPU re-score.
