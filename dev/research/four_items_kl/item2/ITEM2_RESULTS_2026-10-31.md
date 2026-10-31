# Four items (KL), item 2: heavy-tailed / outlier correctness sweep — results (2026-10-31, ~10:25 CET)

NEVER-SUBMIT test code. No okc check, no submit, nothing committed.
Spec: dev/research/plans/four_items_merged_plan_2026-10-31.md (inputs line 32; FAIL rule, disagreement 2).
Generators: dev/heavytail/heavy_tail.py (c91dbfb4). 17 dists = normal, uniform, laplace, exponential, lognormal +
{normal, laplace} x outliers k in {1,4}/row x {100,300,1000} x row RMS; seeds 1,2,3.

## bf16_proj — board1030_r13hybrid (cand_r13_hybrid_frozen.py, md5 ff4ddc0f), local 5070 Ti: **PASS**
- Runner dev/heavytail/sweep_bf16.py (5fd5c570); data item2/bf16_r13hybrid.jsonl (536df6ab), 4335 rows =
  5 layers x 17 m (scored m and m+-1: 1,2,7,8,9,15,16,17,31,32,33,127,128,129,255,256,257) x 3 seeds x 17 dists.
- 0 non-finite, 0 check failures. Worst margin 0.516 of tol (qkv_gate m=17, normal+o1x300, 5.16e-3 vs 1e-2).
- Per layer max rel-L2 vs reference (ours / SGLang-style local baseline): qkv_gate 5.16e-3 / 5.16e-3,
  o 1.6e-4 / 1.6e-4, pooler 3.33e-3 / 3.33e-3, unpooler 2.71e-3 / 3.46e-3, router (FP32 layer, tol 1e-4) 2.9e-6 / 2.9e-6.
- Never worse than the baseline vs reference on the per-layer max; FAIL rule never triggers. Outlier rows raise the
  error by at most ~10% over normal inputs, no WATCH (>4x own normal error) rows.
- Path that ran: the sm_120 build of the candidate (outputs differ from the baseline on 2,526 of 4,335 rows, so the
  candidate's own kernels ran, not a fallback to F.linear). The sm_90a/H200 build is not covered: "pending box".

## prefill_layer — local spec-limit only (board1030_hard2b needs wgmma/sm_90a; can't build on sm_120)
- Runner dev/heavytail/sweep_prefill.py (c609726b). Stream rebuilt as mean + shared structure + heavy-tailed noise
  at the noise's row RMS (outliers on top); attn_input = _rms(stream).bf16 as the generator does.
- Data item2/prefill_spec_local.jsonl (656358af): 102 rows = 2 cases (TESTS[0] sliding q300 ctx0 page1;
  full b3 q200 ctx5000 page64) x 3 seeds x 17 dists. Smoke file prefill_smoke_local.jsonl (419516ed).
- Pseudo-candidates through check_implementation: exact E4M3-Q reference (= a portable FA3-FP8 path) **102/102 PASS**;
  FP32-Q reference **102/102 PASS**; FP32-Q gold routing accepted by check_routing 102/102; 0 non-finite.
- Spec numbers: the update bound (2.5 x E4M3-vs-ref, clamped [0.03, 0.15]) stays 0.066-0.119; the E4M3 path uses
  <=0.0705 rel-L2 vs FP32-Q gold; BF16-Q ref vs gold <=0.0044. Outliers loosen the bound (heavier rows -> bigger E4M3
  error); no SPEC-LIMIT rows (nothing where both E4M3 and BF16 refs are far from gold).
- **Candidate coverage = pending box.** Box job (held, not requested; ~5 min after prepare):
  `.venv-judge/bin/python dev/heavytail/sweep_prefill.py h200/candidates/prefill_layer/board1030_hard2b/cand_vj_hard2b.py <OUT>.jsonl`
  (md5 ee8a93c7). Writes cand_ok / cand_vs_gold_update / cand_FAIL per row.
