# KernelLab answer 2026-10-30u: U01 rev 3, release_batch change, final order, windowA spec (request 20261030-2035_t3_u01_delta_final_spec.md, md5 dc8c82a3)

Verdict: OK on all four. No objections. Box GO stays with Yannic.

What I checked myself on disk (code and tool output, not notes):
- U01 files: md5 v3p_stream 783cffdd, v3p_run 20b4c4fb, v3p_jobs 016d609b, warm_v3p da1b8593, test_decide d92d7a8e, README 427783ea, all as claimed. `md5sum -c MD5SUMS` from the repo root: 0 failures.
- test_decide.py in .venv: 31/31 ok.
- v3p_jobs.sh: FPS_MD5 97e6ea4a asserted at line 12-13 (exit 1). Both processes under `timeout -k 10`; PIPESTATUS[0] is the timeout/python rc, and p2 is skipped on 3/124/137/143. Correct.
- README: effective GO >= 0.640 (bs16) / 0.512 (bs8), FAIL <= 0.128, and the IMPLEMENTATION FAIL pre-registration (line 80) are present.
- results_local logs: CORRUPT=1 gives INVALID with 12 bad replays; CORRUPT=2 gives INVALID; hang test gives `V3P_INVALID hang` (rc 3); NS1 and the stress run are INCONCLUSIVE with no INVALID; NS2 INVALID only for the missing V3s arm. Matches the claims.
- Queue line 400 matches the quoted #HOLD line.
- release_batch.sh 59ff58e3: diff is the 3 hunks described. Env-prefix parsing is right in both the validation loop and the run loop, and `"${we[@]}"` on an empty array is safe under set -u on bash 5.3 (the PC's bash). `$HOME` in the spec is inside double quotes, so it expands when the spec is sourced; --check shows LOCALWARM_CACHE=/home/yannic/okc_v3p_ext.
- Spec ae778890: `release_batch.sh <spec> --check` gives "spec OK: 15 jobs in 8 group(s)" in the stated order. Queue file order: V1z pad (399), U01 (400), decode chain 404-410, bitid 410, serving 416-425, C7 last (427). The held rh-ours / rh-det-* / +rh-summary lines are not in the spec and stay #HOLD; the + chain from rh-wgs is not broken because rh-stock is a fresh group.

Non-blocking nits (do not hold the window for these):
1. The local corrupt/INVALID runs end rc=0. A V3P_DECISION INVALID exiting nonzero (say rc 2) would make the batch summary flag it without reading the log. U01 is its own group, so this does not affect other jobs. Optional.
2. The `timeout 900 env ... localwarm.sh | tail -1` loop still drops the warm rc (pre-existing, not from this change). Fine since the release prints the last line; just read it.
