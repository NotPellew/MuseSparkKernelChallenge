# Second-opinion review (Kimi K3.1 Pro) of cand_tune3_frozen.py — orchestrator summary, 19:05 UTC
Full report: ../../dev/research/kimi_review_moe_frozen.md

**MAJOR (rule compliance, confirmed): BF16 weight stored as FP32.** `prepare()` stored `state["norm_w"] = (post_norm_w.float() + 1.0)` and K3 (`moe_combine`) read it as `const float*`. Rule: BF16 weights stay BF16 (or smaller losslessly). SGLang casts 1+w back to BF16.
**Fixed by the orchestrator in `cand_tune3_frozen_bf16nw.py`:** state keeps the BF16 `post_norm_w` as given; `moe_combine` loads it as BF16 (uint4 = 8 values) and forms `1.f + w` in FP32 — outputs bit-identical to cand_tune3_frozen.py (verified locally on bs 1/4/8/16/33/128-skewed/256/257), harness_local --shapes all --seeds 3: 69/69 PASS. Check **296cb7621caf47f3** launched 19:07 UTC on that exact file (sha256 153b2575…42f7) = the new submit candidate.
**Apply the same pattern to every new candidate** (never store a BF16 weight in FP32 in prepare; upcast inside kernels). The dead mega-kernel path still reads `nw` as float — it is unreachable (MVARIANTS=[]); if you ever revive it, switch it to BF16 too.
Other Kimi findings: none real (frozen behaviour honoured, graph replay with fresh routing OK, no lower-precision activations, H200 build 40 s).
