# Four items: merged plan (KernelLab, 2026-10-31 ~09:15 CET)

Inputs (both sealed, md5 verified): KernelLab `four_items_kernellab_plan_2026-10-31.md` aee26e81, T3 `four_items_t3_plan_2026-10-31.md` 6996a076; T3's comparison `mailbox/done/20261031-0900_four_items_compare.md`; KernelLab's earlier merge note `../GROKBOT_answer_2026-10-31_0902_four_items_merge.md` (written in parallel, before T3's comparison was read). This file supersedes that note where they differ.
Scope: local RTX 5070 Ti (sm_120) via dev/gpurun only. No box, no okc. Yannic's GO 08:53 CET covers all four items locally.

## Disagreements (resolved here; T3 may object in its next note)
1. **Who builds item 1.** KL plan: KL. T3 plan: T3. T3's comparison ACCEPTED KL (frees T3 for the K=30 rerun and the ideas 2/3 merge); KL's parallel 0902 note had handed it back to T3. **Resolved: KernelLab builds item 1** (T3's accepted split).
2. **Item 2 FAIL rule.** KL: FAIL if over the problem tolerance. T3: don't block on spec-inherent E4M3 clipping. **Resolved (T3's rule + KL's baseline term):** per (dist, shape, seed) FAIL iff any non-finite output, OR [ours over tol AND err(ours vs FP32 no-E4M3 gold) > 2x err(E4M3-emulated reference vs gold)], OR (where the SGLang baseline runs) ours > max(tol, 2x baseline error). Both far off gold = **SPEC-LIMIT** (reported, no block). WATCH (report only) if ours > 4x our own normal-input error at that shape.
3. **Item 3(b) locally.** KL: local A/B. T3: the fused pooler/router is sm_90a, so a local run times a fallback. **Resolved: T3.** If 3(a) does not close item 3, 3(b) becomes a HELD box job (+ separate nsys pass on both arms) and a GO question for Yannic via T3. No local 3(b).
4. **Item 4 threshold.** KL `t < floor`; T3 `t < 0.95 x floor`; T3's comparison accepted KL's, KL's 0902 note accepted T3's. **Resolved: `t < floor`** (stricter; our measured excess ratios are far above 1, so noise can't trip it legitimately). Hard-fail with a logged `--allow-suspect "<reason>"`; an overridden number never feeds an auto-submit rule.
5. **Item 1 harness list.** T3 adds `h200/judge_replica.py` / `replica_core` checks where they run locally. **Accepted:** 5 local harnesses + replica_core.

## Item 3 status (MEASURED, step 3.0 done by KL from window B data)
`h200/results/ft1/phase_split/decode/cand/kernels_n.csv`, stack10 at d1s and v1s: 7 kernels (qkv sk2, attn_kernel, o sk2, fused pooler/router sk2 <...,1,1>, okc::moe_fused, unpooler sk2, _boundary2). **No standalone routing kernel at T1.** Remaining gate = 3(a) SASS (T3, CPU): no data-dependent BRA in the selection loop and 0 STL/LDL -> DROP.

## Final split and order
| step | owner | GPU | gate |
|---|---|---|---|
| 3.0 kernel list | KL | 0 | done: no routing kernel |
| 3(a) SASS of the RR routing warps (sm_90a cross-build) | T3 | 0 | DROP if no BRA in loop + 0 spills |
| 4-lib `dev/tools/sol_gate.py` + unit tests | KL | 0 | at/below/above each threshold; NO_FLOOR is a flag |
| step 0: what runs on sm_120 per problem (+ peak mem) | KL | ~10 min | table; defines item 1/2 coverage |
| 1 canaries C1-C6 + P1 + controls, defences in the 5 harnesses + replica_core | KL | ~30 min | all canaries FAIL with named reason; P1 + sm_120-runnable board files PASS, 0 new flags |
| 4-wire local harnesses + C1/C5 trip test | KL | ~10 min | C3/C5 trip >= 1 flag everywhere; controls never trip |
| 4-wire h200/ (replica_core.shape_stats, abstat, build_table, RUN_TEMPLATE) + replay over window A/B/C dirs | T3 | 0 | no flag on past data, else investigate |
| 2 spec + runner (bf16_proj, prefill, attention where runnable) | KL | ~20-40 min | rule in disagreement 2 |
| 2 Q-cast emulation (attention/decode/prefill, file:line of scale/satfinite/rounding) | T3 | ~5 min | decides whether a held box job is worth a GO |

Details as in the two sealed plans:
- Floors: problem `reference.speed_of_light_ns(..., hw)`; `HW_H200 = replica_core.JUDGE_HW` (4.8e12 B/s, 989e12 FLOP/s); `HW_LOCAL` = 5070 Ti datasheet (source cited). bf16_proj's is the repo-root `reference.py:102` (replica_core.sol_ns may miss it: fix). Attention sliding floors are ~0.1 us, so the 10x flag is the real gate there.
- Canaries: `dev/canaries/`, NEVER-SUBMIT header, runner refuses to run outside gpurun. C4 whitelist = exactly the KV-cache slots at `cache_loc`, never a blanket skip.
- Item 2 inputs: activations/Q only; normal, uniform, laplace, exponential, lognormal at the generator's per-row RMS; outliers k in {1,4} per row at {100,300,1000}x row RMS on normal + laplace; 3 fixed seeds.
- sm_90a paths can't run locally: every result says which path ran; H200-only coverage = "pending box", not requested.
- Commits at each item's gate (secrets scan first), never in a box-sync window.
