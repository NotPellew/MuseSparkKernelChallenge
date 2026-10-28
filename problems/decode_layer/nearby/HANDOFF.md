# Nearby T=24..64 robustness lane

Scope: measurement first for team NotPellew. No scored gain expected. Base is `rebase/cand_vj_np2w.py`, MD5 `f94e8b59fd6080533f379383e6506085`; SGLang baseline is `baseline.py`, MD5 `39d19069f53373f6ea459cafc43af1ab`. Neither file is edited here.

## Step 1 protocol

- Four independent paired blocks, AB/BA/AB/BA, 40 cold-L2 CUDA-graph replays per shape and arm. A = SGLang `baseline.py`; B = np2w. Shapes: T = 24, 32, 33, 40, 48, 64, sliding and full, ctx 80000, q_len 1.
- One nsys graph-node trace of np2w at T = 32 and 33, sliding and full, 20 cold-L2 replays per shape.
- Every box arm has a `timeout`; the job runs exclusively through `h200/remote_dev.sh` on `okc-h200p`.
- No new candidate is involved, so candidate preflight/localwarm is not applicable to Step 1. Python/shell syntax checks are run locally before queueing.

Status: prepared; waiting for box results. All result numbers will be labelled MEASURED. Any analytical statement not backed by these files is CLAIMED.
