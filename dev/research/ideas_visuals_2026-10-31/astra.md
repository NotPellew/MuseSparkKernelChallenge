# Astra — independent research, 2026-10-31

**Decision:** port KPERM3 first; then move the sliced unpooler's unchanged residual tail before the experts; use scale-inclusive exact dequantization as the higher-upside experiment. No H200 result is claimed for these proposals. The defensible near-term portfolio is smaller than the requested rank-50 gap; do not promise that copying alygg77 closes it.

## Evidence and scope

- Read TASK.md, decode TASK/baseline, the three briefs, visuals README/model/screenshot, current KBs, glue_onepass prototypes, and all three named external repositories. Brief MD5s: `84df35d1d969fa3e2e831ad93f8017f6`, addendum `efc5984861f9c8980d9647248755117b`, addendum2 `1cf14d25d03a43715a69319e89c3daad`. Other idea agents' files were not opened.
- **S** = `problems/decode_layer/stack/stack10/cand_stack10.py`, MD5 `1c7a451ee56156b7d8ca58f37b3cdf97`. **M** = `dev/research/visuals/data/model.json`, MD5 `b00de881ad10121d0624cc52e521505d`. M lookup notation below: `shapes[tag].files.stack10.kernels[pos]`, matching by `role` or glue `short`.
- **J** = `problems/decode_layer/stack/stack10/profiles/cand_stack10.5107ee258b6a4f05.json`; **MEASURED** 2.1347397x, 13/13 checks. M embeds the earlier `b51f1ab584ea41e1` check, not J. Trace times and judge times are different experiments; neither replaces the other.
- **A** = `/home/yannic/okc_ext/okc-muse-spark-kernels/kernels/muse_decode_layer.py`; **AF** / **AN** = that repository's `docs/H200_MEASURED_FACTS.md` / `docs/NEGATIVE_RESULTS.md`; **V** = `/home/yannic/okc_ext/okc-2026-f35a41e/`, **Vold** = `/home/yannic/okc_ext/okc-2026/`; **N** = `/home/yannic/okc_ext/muse-bf16-proj/submission.py`. Inspected commits: A `6cae49a`, V `f35a41e`, Vold `3fa2f6b`, N `86aff75`. A/V are Apache-2.0, N MIT; retain attribution and license headers on any eventual port.
- Evidence labels: **MEASURED** = recorded local/judge/trace observation, with source; **EXTERNAL MEASURED** = another team's reported experiment, not reproduced; **CLAIMED** = prediction, causal hypothesis, or model-derived floor. Source facts/identities are not benchmark measurements. No kernel implementation, GPU execution, compile, remote access, okc, package install, git mutation, or external-repo modification occurred. No additional tools requested.

## Score and the ahead-of-us comparison

For each token load, `L = 46*t_sliding + 16*t_full`. A proposed reduction `D = 46*ds + 16*df` gives **CLAIMED** decode gain `100*(product_over_6_loads(L/(L-D))**(1/6)-1)`. Use J, holding the reference side fixed. First-order percentage points per microsecond saved on BOTH shapes: T1 **0.23366**, T8 **0.14948**, T16 **0.11014**, T32 **0.08551**, T128 **0.06170**, T256 **0.04598**. The brief's older-profile coefficients reproduce **0.68639%** total per microsecond; current J gives approximately **0.68648%**. Sliding-only savings get 46/62 of a coefficient; full-only 16/62. The below gain intervals are conditional targets, not confidence intervals or probabilities.

All following times are **MEASURED judge microseconds**: ours J; theirs A repository `results.json` / `RESULTS.md`. Last column is arithmetic `100*(ours/theirs-1)`, not an A/B causal result.

| Shape (T) | Ours | alygg77 | Apparent advantage |
|---|---:|---:|---:|
| d1s (1) | 69.852 | 69.332 | 0.75% |
| d1f (1) | 75.572 | 74.427 | 1.54% |
| v1s (8) | 110.128 | 110.125 | 0.00% |
| v1f (8) | 115.428 | 117.160 | -1.48% |
| d16s (16) | 131.371 | 129.354 | 1.56% |
| d16f (16) | 208.666 | 203.962 | 2.31% |
| d32s (32) | 155.294 | 149.129 | 4.13% |
| d32f (32) | 308.801 | 304.338 | 1.47% |
| v16s (128) | 247.987 | 244.169 | 1.56% |
| v16f (128) | 333.809 | 327.809 | 1.83% |
| v32s (256) | 320.906 | 303.850 | 5.61% |
| v32f (256) | 481.878 | 464.097 | 3.83% |

Their recorded **EXTERNAL MEASURED** score is 2.2058x versus our 2.1347x, an arithmetic 3.33% ratio; differing reference timings mean this is not the geomean of the raw time ratios above. Best candidates for explaining the large-shape advantage are KPERM3 plus boundary changes; the small-shape comparison mixes their exact FP32 router with our RR/O1. Different routes, allocation layouts, clocks, nodes, and measurement dates prevent attributing the whole difference to those changes. AF §7 reports **EXTERNAL MEASURED** KPERM3 decode-local +0.68%, whereas its +1.25% board claim belongs to the **standalone MoE** problem. AF's unchanged-file noise and `timing_kit/paired.py:63` argue for independent captures/blocks and A/A, not comparing one board submission with another.

## Repository mining and concrete “kernel gluing”

| Technique / evidence | Stack10 status and transfer decision | Visual time exposed |
|---|---|---|
| V versus Vold: decode `kernel_fn` V:10998, `_pick_expert_backend`:11068, `_after_attention`:11082; MoE `kernel_fn`:3320; BF16 `SK2_CONFIGS`:3044 / `kernel_fn`:3808 | AST/top-level configuration and launch-path comparison found no new scored-shape fusion, PDL setting, or launch-order optimization. Constants were named, dead branches specialized, expert fallback factored. Removing pre-sm90 fallback is a functional portability change, not an H200 win. MoE's removed `OKC_FPF` define was unused except declaration/flag. No compilation/SASS-equivalence proof: do not replace our hardened source wholesale. | No substantiated new microseconds. |
| V decode:11008 fused QK norm/RoPE/cache update/attention/merge/output gate; :9329–9335 pooler+router `sk2f`; :9722 PDL weight prestaging | **Already present** and extended. These are concrete gluing: many attention launches become one kernel; pooler/router share one launch and activation read. PDL is overlap, not fusion. Our O1/RR additionally remove boundary1/route for small T. | Attention, pr; already in all M rows. |
| A:5878 `wgs_seg`, :6851 `_kperm_src`, :6882 `_wgs_copy`, :5707 `wgs_gather`, :9907 w13 row permutation | **Missing KPERM3**. S:8310–8425 reconstructs scales inside load-group progression; S:9437–9451 packs natural K. Existing S `OKC_WGSSC2` is not cross-group scale reuse. Port the coupled code/scale/activation/row mappings, not their whole older MoE. This is relayout, not kernel gluing. | Experts T32/128/256: 88.128–198.768 us; idea 1. |
| A:13655 `_gle_frt`, :13246 `_gle_source`; exact FP32 router stages interleaved inside pooler | **Missing exact-FP32 activation path** in our BF16/O1 fused router. Concrete gluing uses CUDA-core router FMAs between pooler tensor stages. Keep our early routing warps; do not replace them with a serial tail or separate GEMV. | pr T1 16.928–17.008, T8 17.264–17.344 us. Correctness prerequisite; no positive gain booked. |
| A:13690 `_gle_after_attention`, :13577 `_gle_route`, :13882 final prepare pin | Their T1 O epilogue produces split residual/branch rows plus norm moments; routing reconstructs carry. **Equivalent broad idea already present** as S O1/RR, not a fresh boundary1 deletion. Their extra carry/tail preparation and exact router differ; T8 takes the cluster-b1 path, so a literal replacement would restore a launch we removed. | O/pr, absent b1 at T1/8; borrow only carry/tail pieces for idea 2. |
| A:12639 `_sl_cluster_finish`, :12870 `_sl_tile_after_attention` | **Missing useful schedule**: precompute unchanged residual tail, then repeat only a 1024-column live-head reduction across column-output CTAs. This glues tail preparation into an earlier producer and parallelizes the final glue; it does not delete every launch. Their 8-CTA boundary1 cluster itself is already a failed family in our KB. | b2 T1 4.272–4.400, T8 4.944–4.960 us. |
| A:12071 `_graft_boundary`, :11837 `_graft_route` | Boundary row warp choices and token×2 route work splitting; mostly known/overlapping with our failed cluster glue and current Triton rows. Potential tuning control, no assumed win. | b1/route/b2 at T16+; all listed below. |
| A:11905 `_GraftLt`, :13086 router plan, :12998 context binding | Explicit deepcopy/context wrappers are missing as named constructs in S. Audit state ownership/context only if adopting their plans. These are host/state robustness changes, **not gluing or measured latency gains**. Our v18 prepare already binds the device in workers (S:16742). | None booked. |
| N routes used by S:16742–16783 | **Already ported:** qkv128 custom, qkv256 Lt, unpooler128/256 Lt, O256 v10, O65..224 olayer, with SGLang fallback. The `[np2] v18` label denotes this subset, not every route in N. | qkv/O/unpooler large-T rows; no duplicate port credit. |
| N:7138 `V18_ROUTES`, :7166 `run_v18` | **Missing:** qkv1 decodediet, pooler1 p32_s1_o6, O8 warps_finalist. Also N:5707 `run_bundle` has qkv8, O16, pooler/unpooler16, router8/16/128/256; N:6493 `run_bundle2` has qkv16, O32, pooler/unpooler32. Our small-T bfp family is V, not these N routes. First screen qkv1/8/16; pooler/O variants need transplantation into our fused shells to retain RR/O1 and FP32 router. Separate-router ports conflict with current fusion. | qkv 9.824–10.256; O8 5.280–5.376; pool16 part of 18.128–18.240; standalone pool32 14.416–14.432 us. |
| N:155–234 stream packing/escape restoration and launch; :6406 embedded `b2o_OLAYER_CUDA` (decoded lines 99–107), :6493 O32 route | Gluing **within GEMM**: restore packed-weight escapes during consumption; O32 converts/scatters accumulator fragments directly to BF16 output, eliminating the older O epilogue's shared transpose and CTA barrier (N:1547, decoded lines 91–104). This is epilogue consolidation, not a missing whole-decode megakernel or additional launch removal. Stack10 already has packed bfp work and N's large O routes, but not this O32 selection. AF §8 reports **EXTERNAL MEASURED** O8 -0.379 us, pool8 -0.601, pool16 -0.468 on their BF16 board; these are neither our end-to-end gains nor reason to undo fusion. | At most small dense savings pending in-layer tests. |

**Precision gate before porting glue:** `problems/decode_layer/baseline.py:315–328` supplies an FP32 normalized activation and FP32 router weights at T≤8, whereas larger T uses BF16 activation and hi+lo weights. S O1 feeds BF16 split rows into its fused router. Passing J's tolerance checks does not establish compliance with the activation/weight rule. Preserve/restore the baseline precision when adopting A's router; verify inputs and accumulation explicitly. A's FP32 normalization correction at :13776 matters as much as FP32 matvec. Its persistent FP32 gate coefficient arrays should not be copied blindly: our proposals retain checkpoint BF16 storage and compute scratch coefficients inside the timed call. AF §5's interleaved-router cost was **EXTERNAL MEASURED** near board parity but v1 still slower; any such cost must be subtracted from a combined gain.

## Every timing: kernel role × token regime

Each row below covers both sliding/full occurrences; all `E` and `W` values are **MEASURED M** microseconds. `E` is exclusive attribution A, **not full node duration**. `W` is M's before-wait interval: at T≤32 it is predecessor overlap, at T128/256 true inter-node idle, and at qkv it is graph-head time. `F` is the **CLAIMED nominal roofline in M**, not a measured achievable latency. Paired values always mean sliding/full; identical floors shown once. Role-specific explanations follow the table; these also say which cause is established versus hypothesized.

| T | Role | E s/f | W s/f | F s/f | CUT / REORDER / GLUE verdict and basis |
|---:|---|---:|---:|---:|---|
| 1 | qkv | 9.824/9.936 | 3.312/3.232 | 7.864 | CUT only decode overhead; REORDER weights already; GLUE no new edge. Qs |
| 1 | attention | 4.992/11.008 | 0.768/0.800 | 0.109/4.267 | CUT fixed pipeline on sliding; REORDER metadata only; GLUE already. As/Af |
| 1 | o | 5.232/5.216 | 2.592/2.768 | 3.495 | GLUE O1 already; CUT fixed/escape tail, not all E. Os |
| 1 | pooler+router | 17.008/16.928 | 1.584/1.952 | 15.729 | GLUE RR/O1 already; REORDER exact router stages; CUT carry work later. PR |
| 1 | experts | 22.128/28.672 | 0.160/0.224 | 11.796/17.695 | CUT consumer/tail, REORDER scale work, GLUE norm selectively. MS |
| 1 | unpooler | 3.920/3.760 | 0.896/0.928 | 1.748 | GLUE early-tail b2 schedule, not grid barrier; slice already used. US |
| 1 | _boundary2 | 4.400/4.272 | 0.736/0.720 | 0.021 | REORDER unchanged tail; GLUE its producer (idea 2); CUT wide reduction. B2 |
| 8 | qkv | 9.936/10.032 | 3.648/3.520 | 7.864 | CUT only decode overhead; REORDER weights already; GLUE no new edge. Qs |
| 8 | attention | 8.064/14.672 | 0.432/0.593 | 0.109/4.267 | CUT fixed pipeline on sliding; REORDER metadata only; GLUE already. As/Af |
| 8 | o | 5.280/5.376 | 2.976/2.928 | 3.495 | GLUE O1 already; CUT fixed/escape tail, not all E. Os |
| 8 | pooler+router | 17.344/17.264 | 1.408/1.536 | 15.729 | GLUE RR/O1 already; REORDER exact router stages; CUT carry work later. PR |
| 8 | experts | 56.016/69.680 | 0.320/0.256 | 41.288/53.084 | CUT consumer/tail, REORDER scale work, GLUE norm selectively. MS |
| 8 | unpooler | 3.584/3.712 | 1.088/1.056 | 1.748 | GLUE early-tail b2 schedule, not grid barrier; slice already used. US |
| 8 | _boundary2 | 4.960/4.944 | 0.256/0.272 | 0.164 | REORDER unchanged tail; GLUE its producer (idea 2); CUT wide reduction. B2 |
| 16 | qkv | 10.256/10.192 | 3.360/3.520 | 7.864 | CUT only decode overhead; REORDER weights already; GLUE no new edge. Qs |
| 16 | attention | 7.840/89.105 | 0.960/0.576 | 1.617/63.147 | CUT fixed pipeline on sliding; REORDER metadata only; GLUE already. As/Af |
| 16 | o | 4.032/3.632 | 2.688/2.560 | 3.495 | GLUE b1 only without row barrier; CUT small tail. Os |
| 16 | _boundary1 | 4.400/4.784 | 0.768/0.448 | 0.164 | REORDER gate/stream prep; GLUE local stats only; CUT dependency depth. B1 |
| 16 | pooler+router | 18.128/18.240 | 2.560/2.368 | 15.729 | CUT router tail registers; GLUE RR already. PR |
| 16 | experts | 78.256/57.776 | 0.256/0.304 | 58.982/41.288 | CUT consumer/tail, REORDER scale work, GLUE norm selectively. MS |
| 16 | unpooler | 13.568/13.584 | 1.312/1.280 | 13.981 | GLUE epilogue statistics only; CUT little streaming time. UL |
| 16 | _boundary2 | 4.576/4.912 | 0.512/0.192 | 0.164 | REORDER gates (idea 4); CUT latency chain, not byte floor. B2 |
| 32 | qkv | 11.312/11.360 | 1.792/1.648 | 7.864 | CUT only decode overhead; REORDER weights already; GLUE no new edge. Qs |
| 32 | attention | 10.128/170.321 | 0.368/0.432 | 3.233/126.293 | CUT fixed pipeline on sliding; REORDER metadata only; GLUE already. As/Af |
| 32 | o | 4.736/4.192 | 2.096/2.688 | 3.495 | GLUE b1 only without row barrier; CUT small tail. Os |
| 32 | _boundary1 | 4.736/4.736 | 0.416/0.400 | 0.218 | REORDER gate/stream prep; GLUE local stats only; CUT dependency depth. B1 |
| 32 | pooler | 14.416/14.432 | 2.304/2.240 | 13.981 | REORDER/GLUE router only if net tail shrinks; bytes near floor. PS |
| 32 | router | 4.896/4.912 | 0.816/0.816 | 1.748 | GLUE selection with router finalizer; keep pooler norm dependency. RT |
| 32 | _route_split | 3.856/3.952 | 0.736/0.720 | 0.218 | GLUE top8 into router, pooled norm still needed; CUT serialized selection. RT |
| 32 | experts | 90.656/88.128 | 0.416/0.448 | 58.982 | REORDER KPERM3; CUT dequant/unit boundaries; GLUE epilogue carefully. MW |
| 32 | unpooler | 13.680/13.616 | 4.752/4.688 | 13.981 | GLUE epilogue statistics only; CUT little streaming time. UL |
| 32 | _boundary2 | 4.512/4.560 | 0.544/0.560 | 0.218 | REORDER gates (idea 4); CUT latency chain, not byte floor. B2 |
| 128 | qkv | 13.808/13.856 | 3.552/3.760 | 7.864 | CUT transfer/epilogue only after stamps; REORDER selective; GLUE no new edge. Qw |
| 128 | attention | 11.616/102.720 | 0.448/0.416 | 1.617/63.147 | CUT sliding pipeline (idea 5); full bytes protected; REORDER selective. As/Af |
| 128 | o | 6.528/6.896 | 0.480/0.576 | 3.495 | CUT epilogue/transfer; GLUE b1 limited by row norm. Qw |
| 128 | _boundary1 | 5.376/5.504 | 0.448/0.448 | 0.874 | REORDER gate/stream prep; GLUE local stats only; CUT dependency depth. B1 |
| 128 | pooler+router | 24.448/24.096 | 0.416/0.448 | 15.729 | CUT compute/epilogue; GLUE route requires separate row statistics. Qw/RT |
| 128 | _route | 5.040/5.120 | 0.320/0.288 | 0.874 | CUT/repartition row norm/top8; GLUE only after legal row rendezvous. RT |
| 128 | experts | 144.000/130.816 | 0.416/0.416 | 106.168/94.372 | REORDER KPERM3; CUT dequant/unit boundaries; GLUE epilogue carefully. MW |
| 128 | unpooler | 20.832/20.896 | 0.672/0.704 | 13.981 | CUT transfer/epilogue; GLUE b2 needs all-column norm. Qw/UL |
| 128 | _boundary2 | 5.760/5.856 | 0.288/0.320 | 0.874 | REORDER gates (idea 4); CUT latency chain, not byte floor. B2 |
| 256 | qkv | 18.160/18.144 | 3.648/3.600 | 9.771 | CUT transfer/epilogue only after stamps; REORDER selective; GLUE no new edge. Qw |
| 256 | attention | 15.008/194.752 | 0.288/0.288 | 3.233/126.293 | CUT sliding pipeline (idea 5); full bytes protected; REORDER selective. As/Af |
| 256 | o | 8.784/8.608 | 0.448/0.544 | 4.343 | CUT epilogue/transfer; GLUE b1 limited by row norm. Qw |
| 256 | _boundary1 | 9.536/9.408 | 0.384/0.448 | 1.748 | REORDER gate/stream prep; GLUE local stats only; CUT dependency depth. B1 |
| 256 | pooler+router | 30.928/31.072 | 0.448/0.448 | 18.457 | CUT compute/epilogue; GLUE route requires separate row statistics. Qw/RT |
| 256 | _route | 6.304/6.336 | 0.224/0.288 | 1.748 | CUT/repartition row norm/top8; GLUE only after legal row rendezvous. RT |
| 256 | experts | 198.768/195.825 | 0.416/0.416 | 129.761 | REORDER KPERM3; CUT dequant/unit boundaries; GLUE epilogue carefully. MW |
| 256 | unpooler | 24.864/24.928 | 0.720/0.704 | 17.371 | CUT transfer/epilogue; GLUE b2 needs all-column norm. Qw/UL |
| 256 | _boundary2 | 8.400/8.416 | 0.256/0.256 | 1.748 | REORDER gates (idea 4); CUT latency chain, not byte floor. B2 |


| Basis code | Why the time exists; what is known and what remains hypothetical |
|---|---|
| Qs | Weight stream + packed decode + split reduction/tail. M's size-matched achievable qkv floor is **CLAIMED model using measured bandwidth** 9.646 us, close to 9.824 us at d1s; comparing only 7.864 ideal overstates headroom. KB D-RF-QKSK/QKSW already rejects more CTAs/warps; AF §4 corroborates saturation. Smaller escape path is a falsifier, not established cause. |
| Qw | At T128/256 the projection mix is qb/custom O/Lt, not the small bfp stream. Byte traffic, tensor utilization, and epilogue drain coexist; our trace has **no causal large-T phase split**. AF §8 distinguishes qkv256 transfer-bound from O256 tensor-loop/store-bound, but that is their kernel. Glue can't remove the tensor work or cross-tile norm dependency. |
| As | Sliding attention touches little data relative to latency: QKV dependency, page lookup/cache update, short tiled MMA/softmax, merge and final normalization. M d1s 4.992 versus nominal 0.109 does not imply 4.883 removable us. Existing cluster/split changes lose; replacing the short-tile compute schedule is idea 5. |
| Af | Full attention grows with batch/context bytes: d16f 89.105, d32f 170.321, v16f 102.720, v32f 194.752. KB A-LP-CEIL measures paged load ceiling around **4.05 TB/s**; not the nominal **4.8 TB/s**. T1/8 full attention also has dependent metadata/merge round trips (AF §4). Finalizer residence includes waiting for stragglers; it is not all finalizer arithmetic. |
| Os | Small O is a short stream plus split reduction; T1/8 also carries O1 epilogue work. Its before-wait is attention's PDL overlap. Isolated-launch fixed cost cannot be added again to E. KB PP's **MEASURED -0.24 us** L2-resident O gain rejects a large weight-prefetch promise. |
| PR | Fused pooler/router shares activation staging, streams weights, then completes routing/norm and O1 carry work. T16 still has routing pressure; KB RR2B showed register/spill limits when adding warps. The pooler byte floor alone omits that epilogue. Exact FP32 router should interleave work, not append a serialized tail. |
| PS | T32 pooler sits close to its stream floor. Use graph order: pooler precedes router, unpooler follows experts. KB D-TT-ROLES-D32-FIX corrected swapped labels in older CSVs; M is correct. Use `final_v2`, not stale `final/`, for CSV corroboration. |
| RT | Router projection, sigmoid/bias/top8 and pooled RMS are distinct dependencies. The T32 router does **not** include the subsequent `_route_split` merely because M's generic explanation says “+ top-k”. T1/8/16 have no standalone route in this trace: RR already removed it. At large T the norm/top8 work plus grid waves persists; selector fusion alone cannot consume incomplete pooler sums. |
| MS | T1/8/16 use skinny/MID: routing setup, streamed gate/up, activation/norm, down projection, weighted normalization/combine. Consumer service and final tail coexist with bytes; counts depend on routed local experts, explaining the s/f differences. Old phase stamps are evidence for that mechanism, not a numerical decomposition of current E. |
| MW | T32/128/256 use WGS, despite M's generic “skinny MoE” text. A/B streams, scale reconstruction, unit-end epilogues/atomics/readback and final normalization all contribute. AF §6's **EXTERNAL MEASURED** steady rate 4.39–4.64 TB/s but unit-end stalls 1–7 us identifies a promising *different* target from steady bandwidth. Our exact distribution remains unmeasured. More weight slots, static balancing or whole-unit stealing is not the same as eliminating a unit-end boundary. |
| US | Sliced unpooler is already only 1024 output columns. Its short GEMM still needs input publication, weight fetch, compute and store; it cannot legally vanish. Final output remains 8192 columns, but only its first 1024 depend on the unpooler. That asymmetry is the reason idea 2 can move real work earlier. |
| UL | T16/32 unpooler streams the full matrix and sits at/just below the nominal floor because overlap/cache/measurement boundaries differ. There is no “negative missing time.” Large unpoolers add tensor/output traffic. The required whole-row post norm limits epilogue fusion. |
| B1 | Two dependent reductions, gate exponentials/sqrt, residual arithmetic, loads and stores; at T256 additional grid waves. T1/8 b1 is already absent. Four-moment algebra exists in `glue_onepass_2026-10-30/onepass_b1_v2.py:1`; calling it a new idea would be wrong. Its reassociation needs cancellation tests and can't silently erase BF16 stage rounding. |
| B2 | Same dependent chain plus final output writes. Only T1's nominal floor is approximately 0.02 us; T8 0.164, T128 0.874 and T256 1.748 us are different. A floor based on bytes/FLOPs omits dependent latency. S:13984 already contains dormant four-moment atomic sums; no novelty in switching it on. Idea 2 instead moves the invariant tail, with a short ordinary final grid. |

**All waits accounted for.** M confirms one stream `[7]` for every replay. At T≤32 all inter-kernel idle totals are **MEASURED 0 us**: W after the head is overlapped residency/PDL waiting, so deleting it independently double-counts producer work. Every nonfinal `wait_after` there is zero. At T128/256, preceding-row `wait_after` equals the next row's W; totals are **MEASURED** v16s/f **3.488/3.616 us**, v32s/f **3.184/3.392 us**, individual gaps **0.224–0.720 us**. **REORDER** selectively only; PDL_MAX_T=S:303 is 32, and KB D-RF-PDLX already rejected blanket extension. Even free removal of these four idle totals is only approximately **CLAIMED +0.37% decode**. Final kernels have no successor wait to save.

Qkv W is the **MEASURED graph-head interval 1.648–3.760 us**, not a per-kernel dependency. M's minimum host enqueue lead is **MEASURED 76.730 us** (brief rounded to 77); host starvation is excluded for these traces. Judge subtraction of graph overhead prevents claiming that head interval again. Multi-streaming a bandwidth-consuming pooler alongside attention is disfavored by AF §4's **EXTERNAL MEASURED 50–80% verify-attention slowdown** and our PP empty-helper loss. NVIDIA states PDL concurrency is opportunistic, not guaranteed: [programmatic dependent launch documentation](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html). Preserve producer publication, consumer waits and progress without overlap.

**Available phases, not additive explanations:** M has stamps only for d1s, v1s and d16s. The following **MEASURED stamped** triples are `(PDL wait / work / tail)` in us; they are different CTA statistics/runs, not disjoint pieces to sum into E. Instrumentation perturbs timing; no full-shape phase split is invented.

| T | qkv | O | pooler+router | experts | unpooler |
|---:|---|---|---|---|---|
| 1 | .896/8.192/.768 | 2.096/4.608/.512 | 1.216/16.384/1.536 | 2.272/20.992/.512 | .960/2.560/.384 |
| 8 | .896/8.192/.768 | 3.104/4.608/.512 | 1.248/16.384/1.664 | 2.368/46.848/.512 | .960/2.816/.512 |
| 16 | .896/8.448/1.024 | 2.144/3.072/.256 | 2.032/17.664/2.432 | unavailable | 1.136/12.544/1.024 |

Waits permit weight/input-independent preparation; work contains the actual transfer/compute/reductions; tails mean unequal CTA completion and/or finalizers. They do not prove the specific instruction responsible. Small qkv work is already near its stream limit; pooler work carries the routing epilogue; O/unpooler have latency chains; MoE has substantial consumer service. Those observations support CUT/REORDER/GLUE choices above without converting correlation into a causal percentage.

## Comparator coverage: every v2bw4 occurrence

The visuals also contain the older v2bw4 chain. These **MEASURED M** E/W pairs (s/f, us) cover its remaining 104 occurrences; together with the 100 stack10 occurrences above, this accounts for all 204 plotted rows. Lookup is the same with `files.v2bw4`. The same basis codes apply; this table makes the additional small-T boundary1 and the comparator costs explicit. F remains a **CLAIMED nominal floor**. These are explanatory controls, not savings to add to stack10.

| T | Role | E s/f | W s/f | F s/f | CUT / REORDER / GLUE verdict and basis |
|---:|---|---:|---:|---:|---|
| 1 | qkv | 9.696/9.824 | 3.520/3.424 | 7.864 | Qs; CUT decode/transfer overhead; REORDER weight prep. |
| 1 | attention | 5.088/10.960 | 0.672/0.768 | 0.109/4.267 | As/Af; CUT short-tile latency; full bytes mandatory; GLUE already. |
| 1 | o | 3.920/3.840 | 2.624/2.912 | 3.495 | Os; GLUE b1 via O1 already realized in stack10. |
| 1 | _boundary1 | 4.336/4.256 | 0.736/0.704 | 0.010 | B1; GLUE O1 already removed this node in stack10. |
| 1 | pooler+router | 18.848/17.648 | 2.496/2.400 | 15.729 | PR; REORDER router/carry work; GLUE projection and routing already. |
| 1 | experts | 22.560/29.536 | 0.448/0.416 | 11.796/17.695 | MS; CUT consumer/unit tails; REORDER scale work. |
| 1 | unpooler | 3.408/3.104 | 1.232/1.696 | 1.748 | US; REORDER untouched residual tail; GLUE producer stats. |
| 1 | _boundary2 | 4.320/4.336 | 0.736/0.704 | 0.010 | B2; REORDER early unchanged tail (T<=8) or gates; GLUE private stats. |
| 8 | qkv | 9.920/9.952 | 3.760/3.616 | 7.864 | Qs; CUT decode/transfer overhead; REORDER weight prep. |
| 8 | attention | 8.208/14.656 | 0.448/0.496 | 0.109/4.267 | As/Af; CUT short-tile latency; full bytes mandatory; GLUE already. |
| 8 | o | 3.872/3.808 | 3.568/3.264 | 3.495 | Os; GLUE b1 via O1 already realized in stack10. |
| 8 | _boundary1 | 4.880/4.768 | 0.320/0.352 | 0.082 | B1; GLUE O1 already removed this node in stack10. |
| 8 | pooler+router | 17.696/17.856 | 2.208/2.240 | 15.729 | PR; REORDER router/carry work; GLUE projection and routing already. |
| 8 | experts | 56.176/69.168 | 0.448/0.384 | 41.288/53.084 | MS; CUT consumer/unit tails; REORDER scale work. |
| 8 | unpooler | 3.856/3.968 | 0.832/0.672 | 1.748 | US; REORDER untouched residual tail; GLUE producer stats. |
| 8 | _boundary2 | 4.768/4.864 | 0.336/0.288 | 0.082 | B2; REORDER early unchanged tail (T<=8) or gates; GLUE private stats. |
| 16 | qkv | 10.048/10.176 | 3.328/3.600 | 7.864 | Qs; CUT decode/transfer overhead; REORDER weight prep. |
| 16 | attention | 8.048/89.264 | 0.768/0.496 | 1.617/63.147 | As/Af; CUT short-tile latency; full bytes mandatory; GLUE already. |
| 16 | o | 3.936/3.840 | 2.624/2.512 | 3.495 | Os/Qw; CUT epilogue; GLUE constrained by row norm. |
| 16 | _boundary1 | 4.368/4.800 | 0.768/0.464 | 0.164 | B1; REORDER gate prep; CUT reduction dependency depth. |
| 16 | pooler+router | 18.689/18.848 | 2.560/2.352 | 15.729 | PR; REORDER router/carry work; GLUE projection and routing already. |
| 16 | experts | 78.064/58.800 | 0.288/0.416 | 58.982/41.288 | MS; CUT consumer/unit tails; REORDER scale work. |
| 16 | unpooler | 13.264/13.520 | 1.408/1.296 | 13.981 | UL/Qw; CUT transfer/epilogue; GLUE limited by row norm. |
| 16 | _boundary2 | 4.544/4.944 | 0.496/0.240 | 0.164 | B2; REORDER early unchanged tail (T<=8) or gates; GLUE private stats. |
| 32 | qkv | 11.489/11.232 | 1.840/1.856 | 7.864 | Qs; CUT decode/transfer overhead; REORDER weight prep. |
| 32 | attention | 10.048/170.417 | 0.464/0.400 | 3.233/126.293 | As/Af; CUT short-tile latency; full bytes mandatory; GLUE already. |
| 32 | o | 4.544/4.032 | 1.824/2.496 | 3.495 | Os/Qw; CUT epilogue; GLUE constrained by row norm. |
| 32 | _boundary1 | 4.816/4.800 | 0.320/0.304 | 0.218 | B1; REORDER gate prep; CUT reduction dependency depth. |
| 32 | pooler | 14.160/14.080 | 2.208/2.192 | 13.981 | PS; CUT little byte time; GLUE router only if net tail shrinks. |
| 32 | router | 5.136/5.088 | 0.480/0.560 | 1.748 | RT; GLUE selector; pooled norm remains a dependency. |
| 32 | _route_split | 3.936/3.904 | 0.720/0.640 | 0.218 | RT; GLUE top8, retain pooler dependency; CUT serial selection. |
| 32 | experts | 90.336/88.209 | 0.416/0.480 | 58.982 | MW; CUT consumer/unit tails; REORDER scale work. |
| 32 | unpooler | 13.488/13.456 | 4.928/4.896 | 13.981 | UL/Qw; CUT transfer/epilogue; GLUE limited by row norm. |
| 32 | _boundary2 | 4.592/4.608 | 0.512/0.544 | 0.218 | B2; REORDER early unchanged tail (T<=8) or gates; GLUE private stats. |
| 128 | qkv | 13.824/13.824 | 3.552/3.744 | 7.864 | Qw; CUT decode/transfer overhead; REORDER weight prep. |
| 128 | attention | 11.712/101.969 | 0.448/0.416 | 1.617/63.147 | As/Af; CUT short-tile latency; full bytes mandatory; GLUE already. |
| 128 | o | 6.496/6.848 | 0.704/0.576 | 3.495 | Os/Qw; CUT epilogue; GLUE constrained by row norm. |
| 128 | _boundary1 | 5.344/5.472 | 0.416/0.448 | 0.874 | B1; REORDER gate prep; CUT reduction dependency depth. |
| 128 | pooler+router | 24.352/23.936 | 0.416/0.448 | 15.729 | Qw/RT; CUT epilogue; GLUE route needs whole-row sums. |
| 128 | _route | 5.088/5.120 | 0.384/0.320 | 0.874 | RT; GLUE top8, retain pooler dependency; CUT serial selection. |
| 128 | experts | 144.800/130.545 | 0.496/0.416 | 106.168/94.372 | MW; CUT consumer/unit tails; REORDER scale work. |
| 128 | unpooler | 20.784/20.688 | 0.704/0.704 | 13.981 | UL/Qw; CUT transfer/epilogue; GLUE limited by row norm. |
| 128 | _boundary2 | 5.920/5.952 | 0.288/0.288 | 0.874 | B2; REORDER early unchanged tail (T<=8) or gates; GLUE private stats. |
| 256 | qkv | 18.080/18.096 | 3.584/3.616 | 9.771 | Qw; CUT decode/transfer overhead; REORDER weight prep. |
| 256 | attention | 14.896/194.400 | 0.256/0.288 | 3.233/126.293 | As/Af; CUT short-tile latency; full bytes mandatory; GLUE already. |
| 256 | o | 8.800/8.736 | 0.480/0.544 | 4.343 | Os/Qw; CUT epilogue; GLUE constrained by row norm. |
| 256 | _boundary1 | 9.504/9.424 | 0.416/0.416 | 1.748 | B1; REORDER gate prep; CUT reduction dependency depth. |
| 256 | pooler+router | 30.864/30.976 | 0.416/0.448 | 18.457 | Qw/RT; CUT epilogue; GLUE route needs whole-row sums. |
| 256 | _route | 6.336/6.336 | 0.256/0.288 | 1.748 | RT; GLUE top8, retain pooler dependency; CUT serial selection. |
| 256 | experts | 198.385/195.921 | 0.400/0.416 | 129.761 | MW; CUT consumer/unit tails; REORDER scale work. |
| 256 | unpooler | 25.184/25.136 | 0.704/0.672 | 17.371 | UL/Qw; CUT transfer/epilogue; GLUE limited by row norm. |
| 256 | _boundary2 | 8.416/8.384 | 0.256/0.256 | 1.748 | B2; REORDER early unchanged tail (T<=8) or gates; GLUE private stats. |

Comparator waits follow the same interpretation: all T≤32 inter-kernel idle totals are **MEASURED zero**, nonfinal `wait_after` is zero there, and each wide-T after-wait is the next row's W. Wide idle totals (**MEASURED M**) are v16s 3.856 us, v16f 3.616 us, v32s 3.184 us, v32f 3.328 us. Do not count any one interval twice. The role explanations above cover each phase; the M stamp triples above belong to stack10, so no comparator phase measurements are inferred from them.

## Ranked experiments

All gains, effort and minutes below are **CLAIMED estimates**. H200 experiments are proposals only and require Yannic's GO through T3. First preserve the intended O1/RR/path logs after prepare, validate after graph replay on fresh inputs, then run independent-block AB/BA plus A/A. Use held-out routing/skew/nearby shapes; compare combined layer time, not only the modified kernel. Reject winners smaller than the A/A band. Compile work, if later authorized, goes through `OKC_NOLOCK=1 dev/gpurun ... --jobs 1`; the local sm120 GPU cannot qualify sm90a performance.

| Rank | Idea | Net layer savings assumed, us (both s/f unless stated) | Decode-score gain | Effort / risk |
|---:|---|---|---:|---|
| 1 | KPERM3 minimal port with our fences retained | T32 2.05; T128 3.01; T256 5.92 | **+0.64%**; target band +0.4–0.8% | 0.5–1 day; medium |
| 2 | Early unchanged-tail reduction, striped final boundary | T1/T8 1.5–2.5 | **+0.58–0.98%** | 1–1.5 days; medium/high |
| 3 | Joint FP4×scale reconstruction after KPERM | T32 2–5; T128 3–8; T256 5–12, additional to idea 1 | **+0.59–1.51%** | 1–2 days; high |
| 4 | Timed, once-per-call residual-gate evaluation | T16/T32 .5–1; T128 1–2; T256 1–3 | **+0.21–0.46%** | 0.5–1 day; medium |
| 5 | Warp-local short-tile attention for q8 sliding | T8 1–2; T128 1–3; T256 1–3, sliding only | **+0.19–0.46%** | 1–2 days; high |

### 1. KPERM3: change the scale-sharing problem, not only the decoder

**Mechanism / port:** for a 256-K stage, write packed coordinate `p=16*s+c`, `s=4*lg+j`, `t=(c>>1)&3`, `i=(c&1)|((c>>3)<<1)`; source K is `16*(4*t+j)+4*lg+i` (A:6851). This bijection makes a scale pair reusable across the four load groups. Port code nibble packing, scale layout `[warp,g,t,j,h]`, activation gather, and gate/up output row permutation together: phase B must consume exactly the same permuted intermediate, and normalization weights must remain attached to the right logical rows. Check every corresponding tensor, not just standalone decoded weights. Keep the original-layout fallback for non-WGS cases and unsupported nearby shapes.

**Physics / evidence:** AF §7 reports **EXTERNAL MEASURED** 20.12→18.44 lane instructions/word with no spill in KPERM3; KPERM2's 32-byte spill erased part of the win. S's current instruction count quoted in our KB uses a different scope, so do not subtract it from AF's count. Savings attack M's WGS experts, not attention or pr. The stated microseconds are AF's local gains transferred as a hypothesis and converted with J; a whole-MoE percentage cannot be applied to the whole layer.

**Why alive / cheapest falsifier / legality:** M-DQ9 proved optimality only inside the old scale-independent decoder family; S's WGSSC2 does not provide this layout. CPU bijection/roundtrip/one-hot checks **5–10 min**, bounded compilation/SASS **15–25 min**, then H200 in-layer AB/BA+A/A **20–30 min**. Kill if gather/layout overhead offsets scale savings or spills appear. Repack only existing NVFP4 bits/scales in prepare; no expanded persistent weights or cached activations. Retain our audited all-reader/async-proxy fences and empty-job safeguards: A is not a synchronization patch source to copy wholesale.

### 2. Make boundary2 smaller by moving only the unaffected 7168 columns

**Mechanism:** at T≤8, define `carry_j = alpha2_j*s1_j`. For `j>=1024`, `f_j=0`, so `s2_j=carry_j` and its squared-norm contribution is independent of experts/unpooler. Extend the existing distributed O1/RR carry writer (S:10930–10950) to emit **per-producer-slot** tail sums while it already has s1; preserve the s1 output. After experts/unpooler, launch ordinary output-column CTAs. Each computes the live 1024-column head and its norms, combines the short tail-partial array, then writes its own stripe of all 8192 outputs. Gate coefficients come from BF16 weights inside timed work. Start with duplicated head reduction, not a cluster/global barrier; tune duplication only after measuring the chain.

**Physics / evidence:** this moves the wide residual reduction before the long MoE critical path and parallelizes the mandatory final store. It attacks b2's M T1 **4.272–4.400 us**, T8 **4.944–4.960 us**, not the already-sliced unpooler's byte budget. A:12639 demonstrates this dependency decomposition; porting its final kernel alone is insufficient because it expects early carry/tail. There is no claim that the full b2 duration disappears. Budget **net** 1.5–2.5 us after added producer work.

**Why alive / cheapest falsifier / legality:** D-RF-F2/GLUE/GFF paid grid barriers, atomics or a last-CTA critical path; this uses existing producers, private partial slots and the existing later launch boundary. It also differs from dormant four-moment code and `onepass_b1_v2`: the live head is evaluated directly, avoiding cancellation-prone `A+2rB+r²C`. Do not copy A's BF16 casts or prepared coefficients without reconciling baseline precision: preserve each legal activation cast and evaluate tail from the actual s1 used in output. CPU dependency/numerics tests **10 min**, local isolated algebra check if useful **5 min via gpurun**, H200 chain AB with pr and b2 stamps **20–30 min**. Kill if carry-writing register growth or repeated head work consumes the projected gain; no shared atomic reset, grid spin, or cross-call state.

### 3. Change the arithmetic basis: decode the scaled weight directly

**Mechanism:** E2M1 magnitudes are `{0,.5,1,1.5,2,3,4,6}`. Per E4M3 scale `s`, form reusable bases `s` and `1.5*s`; powers of two plus sign select every magnitude. Explore a packed BF16-bit construction that produces `BF16(code*s)` directly, replacing repeated per-weight BF16 multiplies with scale-amortized exponent/sign construction. KPERM3 makes those bases live across more load groups. Preserve S's special inflated-scale/subnormal convention (`dq4`:5850, `bmul2`:5797, SCDK:6138); do not substitute a superficially equivalent exponent formula blindly.

**Local evidence / physics:** **MEASURED in this pass, lightweight CPU enumeration:** all **254 finite E4M3 bit patterns × 16 signed E2M1 codes = 4064 pairs** had an exactly BF16-representable real product, and the two-base real-value construction had **0 mismatches**. This is an algebra check, not a packed-instruction implementation: signed-zero preservation, exceptional encodings, packed lane order and exact hardware behavior still need tests. S's BF16 multiply burden and per-stage scale reuse make the question worthwhile; integer issue and register pressure can make it slower even if HMUL2 count falls. No instruction-count win has been measured.

**Why alive / cheapest falsifier / legality:** M-DQ9's optimal nine-op decoder and the rejected scale LUT address different families; this joins scale decode with value decode rather than indexing a large LUT. Stop unless the complete stage's SASS/latency improves with no spills; counting removed multiplies is insufficient. CPU exact-bit emulation **10 min**, one serial compile **20 min**, then H200 stage and in-layer AB **20–30 min**. Conditional gain table assumes only 2–12 us of WGS reduction, not the whole nominal gap. Exact reconstruction inside the kernel is legal; persistent dequantized weights or BF16 activation quantization would be **RULE-BREAK**.

### 4. Gate vectors are shared by tokens: evaluate them once during the timed call

**Mechanism:** S:14036 `_gate_ab` evaluates two sigmoids and a sqrt at many sites/tokens. Generate alpha/beta once per gate vector in an existing input-independent qkv prologue (gate1) or during the preceding long MoE stage (gate2), then let boundaries read FP32 scratch. Keep gate checkpoint storage BF16. First preserve the exact two-sigmoid arithmetic; only separately test the stable one-exponential identity using `e=exp(-abs(w))`, with sign-dependent formulas and the same clamp. A's prepared gate arrays and local `decomp2_b1.py:ab_k` suggest the cost exists but do not qualify this *timed producer placement*.

**Physics / why alive:** repeated SFU/reduction chains, not weight bytes, explain part of b1/b2's large E/F ratio. Amortization improves with T; don't book T1/T8 savings or duplicate idea 2's gain. Generating coefficients in a spare warp can instead delay first weight issue, so this is conditional on issue slack. It is not the old “precompute outside timing” experiment or a new launch saving.

**Falsifier / legality:** inspect gate SASS and live ranges **10 min** (compiler may already simplify sigmoid pairs); CPU all-finite-BF16 gate comparison **5 min**; a timed same-chain coefficient arm and A/A **15–20 min H200**. Reject on first-weight delay, spills or numerical/cancellation failures. BF16 source weights remain unchanged, all derived scratch recomputed each invocation. No prepare-time precision expansion or cross-call cache; preserve baseline activation casts.

### 5. q8 sliding attention: replace the short-tile pipeline rather than the split count

**Mechanism:** keep current page coverage and split granularity but build a warp-local MMA/softmax/PV schedule for the small q8 sliding tile, using `mma.sync`-style fragments instead of the full WGMMA transpose/barrier machinery. Treat the existing non-sm90 implementation only as an algorithmic reference, not a drop-in H200 speed prediction. Keep the same FP8 query/cache semantics and BF16 intermediates where required; process every key and masked causal position.

**Physics / why alive:** M q8 sliding E is **8.064/11.616/15.008 us** at T8/128/256, far above byte-only floors. Dependent setup/transposition/reduction can dominate a short tile even if WGMMA is throughput-optimal for long full attention. A-SP-B1 already rejects fewer/deeper CTAs and cluster merging; this keeps parallelism and changes the tile service time. Full-q8 page loads near the measured ceiling do not falsify a sliding-only latency experiment.

**Falsifier / legality:** structural/SASS cost screen **15 min**, serial Hopper compile **20–30 min**, then same-split sliding-only H200 microbenchmark and layer AB **20–30 min**. Kill if the extra warp MMA instructions exceed saved barrier/transpose latency. Score ceiling is modest and not worth a multi-day sweep without the first microbenchmark win. No sparse attention, coarse query quantization, early cutoff, or sm120-to-sm90 timing extrapolation.

## Wild ideas worth a cheap falsifier

| Direction | Distinct mechanism, ceiling and stop condition |
|---|---|
| Decouple WGS unit epilogues from the next unit's accumulator context | Double-buffer accumulator ownership so a helper consumes completed values while consumers begin the next unit; avoid the rejected helper's global write/readback. Targets AF's unit-end stalls, not old static balance. **CLAIMED 5–15 us** at each T32/128/256 would be roughly **+1–3% decode**; very uncertain. First compute required register/shared-memory footprint and barrier ownership in **30 min**; reject if it reduces residency, adds global readback, or retains the same atomic rendezvous. Existing M-FC-FINSS0 spills are a warning, not permission to remove a fence. |
| Full-width boundary moments emitted by dense epilogues | For T≥16, unpooler tiles emit private norm/mixed-moment slots, with residual-only moments made earlier; final output grid reduces slots. It could amortize both reductions across already-running CTAs. **CLAIMED +0.25–0.51%** for net b2 savings T16/32 .5–1, T128 1–2, T256 2–4 us. Four-moment algebra is already known; novelty must be producer schedule and no atomic/last-CTA finalizer. Cancellation and legal BF16 rounding may kill the identity; falsify against adversarial near-canceling streams **15 min CPU** before coding. |
| N's missing small projection cores inside our fusion shells | Screen qkv1 first; do not import all v18 machinery or replace fused pr/O with standalone GEMVs. **CLAIMED** .2–.5 us at T1/8/16, if all three improve, is only about **+0.10–0.25% decode**. Existing qkv achievable bandwidth leaves little room. Compare core decode SASS/escape handling **20 min**, then one in-layer arm **15 min H200**; stop on extra launch or altered router precision. |
| Producer epilogue emits sufficient statistics, not a normalized row | Extend O1's idea where a downstream linear map can consume split terms and one shared scalar. Exact residual/output materialization remains mandatory. This could remove a boundary rather than re-time it, but BF16 rounding makes naive linearity invalid. **No defensible gain yet**; derive a precision-preserving identity and cancellation bound **30 min CPU**. Rule out anything relying on near-tie routing to reduce expert work. |

## Stop doing

- Stop treating zero-idle PDL hatching as bubbles; stop summing node duration, exclusive E and stamped wait/tail into one budget. Stop optimizing the host in these traces, and stop counting graph-head overhead already subtracted by the judge.
- Stop repeating generic cluster-boundary, cooperative unpooler+b2, last-CTA finalize, empty-CTA prefetch and blanket PDL_MAX_T changes without a new dependency/resource argument. KB D-RF-F2, GLUE, GFF, PP and PDLX are real negative evidence.
- Stop proposing top8 fusion at T1 as new: RR already does it, and D-ITEM3-TOPK-FOLD found no data-dependent branch/spill to remove. Stop wide precision cuts, skipping experts because scores nearly tie, sparse attention, and persistent dequantization (**RULE-BREAK**).
- Stop full-q8 merge-tree/producer-only churn absent a new load-path primitive: measured page ceiling and staggered merge explain why cleaner balance can lose. `tile::gather4` is unsupported on sm90a; local sm120 success cannot change that.
- Stop re-running broad Lt or tile/warp sweeps and calling another team's standalone BF16/MoE win a decode win. Stop using old T32 pooler/unpooler labels. Preserve our fence fixes and validate the actual prepare-selected path; cold preparation previously invalidated comparisons.

**Single bet:** KPERM3. It changes the layout constraint that creates repeated scale work, is demonstrably absent from stack10, preserves the NVFP4 values, and has a measured same-base precedent. Its likely decode payoff is roughly **CLAIMED +0.64%**, not +1.25% or the whole alygg77 gap. A minimal port plus exact layout/proxy audit is affordable before the deadline and gives a reusable basis for idea 3. If it fails, stop after the paired falsifier and move to the unchanged-tail boundary schedule; do not spend the remaining days tuning its permutations blindly. The portfolio's optimistic sum is not a forecast: shared resources, router precision repair, and nonadditive glue costs require a final combined A/B.
