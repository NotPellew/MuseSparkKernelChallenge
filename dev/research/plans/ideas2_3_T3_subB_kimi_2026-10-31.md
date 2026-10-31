# Blind design plan: publish MoE routing once; robust serving-bucket tables

**Scope.** Independent desk plan for ideas 2 and 3. No GPU job, `git`, `okc`, or H200 was used. **MEASURED** below means read from code/measurement at the cited line; **CLAIMED** marks estimates, derived arithmetic, proposed thresholds, and effort. Prior-stack measurements are identified as such, not silently transferred to stack10.

## Decision in brief

- **Idea 2:** build the matched-routing falsifier first. Publish one deterministic schedule packet per call, but do not disturb standalone MoE: its `topk_ids` arrive as input, so there is no earlier producer and an extra builder can only add a launch (`dev/research/shape_knowledge_chain_2026-10-31.md:105-110`).
- **Preferred production direction, CLAIMED (design):** a tiny builder for the experiment; then fold publication into `_route_split` for decode T>16 and the already-existing fused-router routing warps for T<=16, only if the whole-chain ledger wins. Preserve exact job order and MoE math.
- **Idea 3:** fill every serving graph bucket from shape-only, robust cost/sweep evidence. Never select on hidden routing targets, judge seeds, or individual inputs. Keep generic fallbacks until matched-work nearby-shape tests pass (`AGENTS.md:26-34`; `cuda_graph_hook.py:641-656`).

## 1. Idea 2: where routing work is now, and its cost/floor

### 1.1 Decode stack10

The intended small-T path has top-k in the fused pooler+router (`_np_rr_use`, `cand_stack10.py:15325-15340`); `np_rr_route_warp` writes ids, local ids, and normalized weights with fixed tie order (`:10588-10653`). Every MoE consumer CTA still runs `route`: local-id conversion, two route scans, counts, offsets, job metadata, entries, and positions (`:5883-6003`), called at `:8791`. FAST1 also scans ids before its first weight issue (`:8607-8713`). T>16 instead uses `_route_split` (`:15482-15499`). Build selection is TINY/TINY2/MID/WGS (`:9211-9221`, `:9292-9309`).

| T | Producer today | MoE schedule work today | Achieved routing-build cost and floor |
|---|---|---|---|
| 1 | Fused router, TINY MoE | Full packet per CTA + FAST1 mask/count scan | **MEASURED (same-family stamps, not exposed time):** route ends 2.2–2.7 us; first weights land 3.7–4.4 us, so route is off that critical path (`dev/kb/moe_w4a16.md:363-367`). **MEASURED:** standalone prologue 3.24 us (`dev/research/windowB_results_2026-10-31/final/moe_agent.md:35`). |
| 8 | Fused router, TINY2 | Same | **MEASURED:** standalone prologue 3.40 us (`dev/research/windowB_results_2026-10-31/final/moe_agent.md:35`); same off-critical-path stamp above. |
| 16 | Fused router, MID | Same | **MEASURED:** standalone prologue 3.90 us (`dev/research/windowB_results_2026-10-31/final/moe_agent.md:35`). **MEASURED:** current stack10 MoE node 78.256 us at d16s (`h200/results/ft1/decode/report.md:32`). |
| 32 | Separate router + `_route_split`, WGS | Full packet per consumer CTA; producer waits on tables/ranges (`cand_stack10.py:8064-8067`) | **MEASURED (current stack10):** `_route_split` exclusive 3.856/3.952 us sliding/full (`h200/results/ft1/phase_split/decode/cand/kernels_n.csv:23,33`). **MEASURED (same-family decomposition):** route about 1 us (`dev/kb/moe_w4a16.md:340-344`). |
| 128 | Separate router + `_route_split`, WGS | Same, plus per-CTA stream-K range work | **MEASURED (stack8d, not stack10):** `_route` 5.15 us and visible route→MoE gap 0.43 us (`dev/kb/decode_layer.md:399`). **MEASURED (older np2b):** routing tables 1.8–2.8 us per shape (`dev/kb/decode_layer.md:317`). |
| 256 | Same | Same | Same older measurements. **MEASURED (current stack10):** MoE node 198.768/195.825 us at v32s/v32f (`h200/results/ft1/decode/report.md:34,50`), but no isolated current route stamp. **CLAIMED:** transfer only as a hypothesis to re-stamp. |

**Roofline, CLAIMED (derived from cited structures):** the base packet is counts/offsets plus two uint16 route arrays and the int32 ids: `64*T + 260` bytes, about 16.7 KB at T=256, excluding small job arrays. This is not a DRAM-bound problem. A separate launch has a **MEASURED** 0.476 us floor (`dev/research/windowB_results_2026-10-31/final/floors_curves.md:26`); a realistic single-builder floor is **CLAIMED** 0.5–1.0 us from that launch plus dependent L2 trips. The 1.8–2.8 us duplicated table build therefore has a **CLAIMED** 0.8–2.3 us removable span before accounting for publication and wait movement. It is not a claim of whole-shape gain.

### 1.2 Prefill r10_f5

`_routing_kernel` already emits ids, weights, local ids, and per-expert counts (`problems/prefill_layer/r10/cand_r10_f5.py:449-486`). It runs beside the pooler (`problems/prefill_layer/r10/cand_r10_f5.py:4361-4384`). This is different from decode: most scheduling is already centralized rather than recreated by every MoE CTA.

| T bucket | Consumers and schedule construction now | Cost/floor |
|---|---|---|
| 753 | All-local ck path: `ck_setup` makes active experts/offsets and `ck_scatter` makes token rows/positions (`problems/prefill_layer/r10/cand_r10_f5.py:3263-3314,4087-4101`; table `:5225`). | **MEASURED:** whole top-k routing kernel 10.9/12.0 us sliding/full (`problems/prefill_layer/r10/profiles/cand_r10_f5.eb5ae001cc3149f1.txt:31,47`). Only its count/publish fraction is targetable. ck setup/scatter time is **CLAIMED unmeasured** (hidden in profile remainder). |
| 3012 | Hot/cold split + hot `_qalign/_qscatter` + cold `ck_setup/ck_scatter` (`problems/prefill_layer/r10/cand_r10_f5.py:995-1022,4102-4126`). | **CLAIMED unmeasured:** no isolated rows in the cited profile; stamp before estimating. The schedule floor remains one 0.476 us launch **MEASURED** (`dev/research/windowB_results_2026-10-31/final/floors_curves.md:26`), but serializing all scatters into one last CTA is not a valid floor assumption. |
| 16384 | Same split with different table entry (`problems/prefill_layer/r10/cand_r10_f5.py:5225`); compaction is no longer needed by ck (`:4087-4090`). | **CLAIMED unmeasured.** The old generic fallback instead uses `_align/_scatter` (`problems/prefill_layer/r10/cand_r10_f5.py:395-443,763-776`). |

### 1.3 Serving

Stock maps global ids then calls `moe_align_block_size`, consumes `sorted_token_ids`, `expert_ids`, and padded total in two Marlin GEMMs (`serving/sglang/python/sglang/srt/layers/muse_spark_fp4_moe.py:473-499,515-576`). The fused routing op itself returns only scores/ids/packed ids (`serving/sglang/python/sglang/srt/models/muse_spark.py:866-873`). Our current fast MoE bypasses that stock align/finalize path (`serving/sglang/python/sglang/srt/layers/muse_spark_fp4_moe.py:599-606`) and retains the per-CTA route build.

- **MEASURED (stock rehearsal totals):** align = 330.609/196.340/221.391 us per step at c1/c16/c32 (`h200/results/serving_rehearsal/shard62/summary_shard62.json:224-227,478-481,696-699`). **CLAIMED (division by the 62 layers, `serving/RECON_2026-10-27.md:188-190`):** 5.33/3.17/3.57 us per layer.
- **MEASURED:** count+sort = 111.067/123.919 us per step at c16/c32 (`h200/results/serving_rehearsal/shard62/summary_shard62.json:532-535,744-747`), **CLAIMED derived:** 1.79/2.00 us per layer. No c4 profile: **CLAIMED unknown**.
- These stock numbers are not the cost in our custom path. They motivate a common packet, not a claimed saving in the current fast MoE.

## 2. Idea 2 design options and ordering contract

| Option | Publisher and consumer | Verdict |
|---|---|---|
| A. Tiny schedule kernel | Reads the same lids; publishes once; every MoE CTA loads the packet | **CLAIMED: build first** for causality. Clean isolation and all-T coverage; pays the measured 0.476 us launch floor. If A+B loses, stop before router surgery. |
| B. Existing route stage | Last-arriving `_route_split` CTA finalizes; for T<=16, the last fused-router routing CTA/warps finalize after the existing top-k epoch | **CLAIMED: preferred only after A proves net gain.** No new launch, but the publication tail can extend the router and MoE's PDL wait. Never spin all CTAs for this. |
| C. Incremental router atomics | Per-token counts/cursors, last arriver completes offsets/jobs | **CLAIMED: reject as the primary design.** Atomic placement changes expert-local order and risks reduction changes/contention. Counts alone do not remove the expensive ordered scans. |
| D. MoE-prologue rebuild | Top-k/schedule inside MoE | **MEASURED: do not reopen.** That fold lost 1.38% weighted and delayed FAST1 weight issue (`dev/kb/decode_layer.md:330`); standalone has no earlier producer. |

**Packet, CLAIMED (minimal design):** generation/epoch, shape/local-expert descriptor, `cnt`, `off`, expert-sorted ascending pair-id `ent`, inverse `pos`, and the exact existing job arrays (`jE/jS/jC`, fat/skinny counts). Consumers keep their current table/build choice. A second variant adds `jrow/wcp/wcpB`; leave per-CTA `wgr` local initially. The packet is scratch overwritten every call, never a cross-replay cache.

**Determinism, required:** expert-major then ascending pair id, identical active-expert order, chunking, stream-K ranges, first-slot behavior, and MoE epilogue order. Thus no new output or reduction reorder. A/B must compare schedule bytes and ids exactly; bitwise-compare deterministic paths, and use the existing A/A outcome-set/rate method on known atomic-nondeterministic paths (`dev/kb/decode_layer.md:407`). An atomic-cursor packet that changes order is not bit-equivalent and is out.

**PDL/memory ordering:** all schedule stores complete before the route node's dependent-launch trigger; MoE's entry `griddepcontrol.wait` remains before every schedule read (`cand_stack10.py:8593-8597`). Publication needs release semantics and the consumer acquire/PDL chain; no “early” weight issue based on unfinished jobs. FAST1 may issue immediately once the finished packet is visible. Record route tail, wait-return, first weight issue/landing, and first MMA to expose moved time. Do not move the wait or trigger based on ids alone: xm and the full packet are also dependencies.

## 3. Causal falsifier

**Harness, CLAIMED (experimental design):** extend `problems/decode_layer/moegap/` to stack10, reusing exact captured xm/ids/weights and cold-L2 CUDA graphs. Its matched full/direct methodology is established (`problems/decode_layer/moegap/HANDOFF.md:20-25,42-65`). Begin direct WGS at T=32/128/256, then capture small-T stack10 paths. Prefill needs a sibling harness built from r10's exact `_lab_routing`/replay machinery (`problems/prefill_layer/r10/cand_r10_f5.py:4307-4324,4494-4538`), not moegap.

| Arm | Timed work | What it proves |
|---|---|---|
| A: base | Current producer + every-CTA build | Reference whole graph and phases |
| B: publish-only | A + packet publisher, consumer still rebuilds | Added publisher time and router/PDL displacement |
| C: consumer-only, lab bound | Prebuilt persistent packet, publisher node removed | Removed per-CTA work and best possible MoE saving; not a submission arm |
| D: full | Publisher + packet consumer | Actual net effect and correctness |

**Required ledger per shape:** router/pooler `+x`; publication `+p`; MoE route/prologue `-y`; PDL/wait `+z`; first weight issue/landing; whole graph `D-A`. Check that `D-A` is explained by the phases rather than claimed as a pure MoE win. Log removed scans/atomics/barriers and added packet writes/reads; ncu shares are not time (`dev/research/windowB_results_2026-10-31/final/decode_stack10_agent.md:20-25`). Validate ids/weights, every packet field, job ranges, outputs, counters reset, and changing-input replay.

**Decision, CLAIMED (pre-registered):** expect net savings of 0.3–1.0 us on WGS shapes and 0–0.5 us on small shapes from A alone; central integrated estimates are in §8. Continue only with a same-run paired whole-layer win beyond its A/A band and no real-loss scored shape, using the existing six-block + A/A protocol (`problems/decode_layer/moegap/HANDOFF.md:25,79-83`). Kill a bucket if publisher+wait exceeds removed exposed work, ids/schedules differ, first weight issue moves later, or any real loss remains. Do not extrapolate a direct-MoE win to the layer.

**Local sm_120 vs later H200:** locally test packet equality, fresh-input correctness, graph capture, counter reset, odd/remote/duplicate/empty routes, and tiny/MID fallback smoke via `dev/gpurun`, one job at a time and at most three compiles. **MEASURED constraint:** sm_120 is correctness-only and some a4/W128 paths are unavailable (`dev/kb/moe_w4a16.md:214-217`). **CLAIMED non-transfer:** no adoption from local timing; WGS/WGMMA, SASS/occupancy, PDL wait, cold-L2 time, power, and serving throughput need H200.

**Later H200 list:** clock-valid stack10 stamps; paired cold-graph A/A and six-block A/B at all six T values plus nearby T; prefill phase stamps and a clock-valid rerun (the window-B prefill P1 was power-capped: `dev/research/windowB_results_2026-10-31/final/prefill_agent.md:8-14`); SASS/preflight and sanitizers; then serving all 20 buckets and real traffic. No H200 booking is assumed.

## 4. Idea 3: current tables and every serving bucket

### 4.1 Existing specialization

- **MEASURED:** standalone MoE has DEFAULTS at 1/4/8/16/32/128/256/512/1024 and chooses nearest in log T (`problems/moe_w4a16/cand_r19_fc.py:2061-2072,2272-2275`). KW hybrid covers 256/512/1024; its lower range is `int(b/1.42)+1` (`problems/moe_w4a16/cand_r19_fc.py:3581-3582,3690-3691`). Prepare validates DF-off then three-kernel fallback (`problems/moe_w4a16/cand_r19_fc.py:2499-2655`).
- **MEASURED:** decode dense picks are per-(layer,m), MoE picks are frozen, and untuned T takes the next tuned bucket (`problems/decode_layer/stack/stack10/cand_stack10.py:321-338,13541-13549`). Prepare is frozen with deadlines 190/200/225/170/235 s (`problems/decode_layer/stack/stack10/cand_stack10.py:339-346`); cold-path logging is mandatory because a missed check silently changes route.
- **MEASURED:** standalone attention `_TABLE` is keyed by window/batch/q_len/heads/page and guarded by context span (`problems/attention_decode/cand_r12_frozen_c.py:3344-3416`). Heuristic WV9/SL/FA3 routes cover misses (`problems/attention_decode/cand_r12_frozen_c.py:3443-3486`). Stack `_TUNED7` has only b32/q8 sliding relevant to serving; `_plan7` handles the rest (`problems/decode_layer/stack/stack10/cand_stack10.py:5300-5308,5322-5391`).
- **MEASURED:** prefill is nearest-log T bucket and `(layer,T bucket,ctx bucket)` attention key, with frozen no-timing replay validation (`problems/prefill_layer/r10/cand_r10_f5.py:190-191,4421-4441,5222-5225,5262-5266`).

### 4.2 Dispatch at the 20 spec graphs (code-derived **MEASURED**)

Sources: bucket list (`serving/sglang/python/sglang/srt/arg_groups/cuda_graph_hook.py:641-656`), MoE/dense/attention rules above, and stack MoE build thresholds (`problems/decode_layer/stack/stack10/cand_stack10.py:9211-9221`). `>` means fallback, `H` exact table hit, `W` heuristic WV9, `S` heuristic SL. Attention columns are full/sliding. Stack attention is generic `_plan7` except the b32 sliding override.

| bs | T | r19 MoE | Decode dense | Attention `_TABLE` | Stack MoE / attention |
|---:|---:|---|---|---|---|
| 1 | 8 | 8 H | 8 H | H/H | TINY2 / plan |
| 2 | 16 | 16 H | 16 H | W/S | MID / plan |
| 3 | 24 | >32 | >32 | W/S | WGS / plan |
| 4 | 32 | 32 H | 32 H | W/S | WGS / plan |
| 5 | 40 | >32 | >64 | W/S | WGS / plan |
| 6 | 48 | >32 | >64 | W/S | WGS / plan |
| 7 | 56 | >32 | >64 | W/S | WGS / plan |
| 8 | 64 | >32 | 64 H | W/S | WGS / plan |
| 10 | 80 | >128 | >128 | W/S | WGS / plan |
| 12 | 96 | >128 | >128 | W/S | WGS / plan |
| 14 | 112 | >128 | >128 | W/S | WGS / plan |
| 16 | 128 | 128 H | 128 H | H/H | WGS / plan |
| 18 | 144 | >128 | >256 | W/W | WGS / plan |
| 20 | 160 | >128 | >256 | W/W | WGS / plan |
| 22 | 176 | >128 | >256 | W/W | WGS / plan |
| 24 | 192 | >256, KW hybrid | >256 | W/W | WGS / plan |
| 26 | 208 | >256, KW hybrid | >256 | W/W | WGS / plan |
| 28 | 224 | >256, KW hybrid | >256 | W/W | WGS / plan |
| 30 | 240 | >256, KW hybrid | >256 | W/W | WGS / plan |
| 32 | 256 | 256 KW hybrid H | 256 H | H/H | WGS / tuned sliding |

Thus no serving T lacks a route, but most are fallbacks; the architectural transitions at MID→WGS and large-T table/engine boundaries are the places to prove smoothness, not assume it.

## 5. Idea 3 spirit-safe generation and robustness gates

1. **Static keys only, MEASURED rule:** branch on shapes/config, never input values (`problems/decode_layer/TASK.md:100-101`). Use T, q_len, window, heads, page and context span; no hidden `router_load/router_distinct`, judge seeds, captured cases, or timing-derived input keys.
2. **Independent suite, CLAIMED (generation):** choose fresh non-judge PRNG seeds before timing. Sweep uniform, published-skew, one-hot/split experts, duplicate/local/remote, empty-local, and padded routes. Score median and tail across the suite, never best-of-one routing. Use a cost model to seed candidates and robust sweeps to reject bad ones.
3. **Smooth by construction, CLAIMED:** do not paste independent noisy winners. Fit/round numeric knobs toward neighboring-T candidates; permit engine transitions only where the matched-work test shows no cliff. Correctness remains for every input, not only the tuning family.
4. **Matched-work nearby test, CLAIMED:** hold local routes fixed and add inert remote/padding slots at T±1 and T±8, plus other batch sizes/q_len values. Compare each bucket with linear interpolation of neighboring-bucket medians under cold CUDA graphs. Reject an entry when regression exceeds max(1 us, twice the measured A/A 95% band), or any correctness failure occurs. The 1-us floor targets the sub-us idea-2 scale; the factor two is a deliberate noise margin.
5. **Adoption, CLAIMED:** candidate must beat the generic fallback outside A/A on all 20 buckets without a real-loss bucket, then pass changing-input replay and a many-seed robustness set. Otherwise retain that bucket's current heuristic. Measure the full layer, not only isolated kernels.
6. **Proof of no cliff:** report per-T median, A/A-corrected paired ratio, matched-work delta to interpolation, worst random-routing tail, and the exact selected/fallback path. A table hit is not itself evidence of robustness.

## 6. Steps, files, effort, and order

| Order | Work and files | Effort / gate |
|---|---|---|
| 1 | Pre-register arms/ledger in new `problems/decode_layer/moegap/ROUTE_PUB_PREREG.md`; add `route_pub_probe.py` and `cand_moegap_routepub.py` | **CLAIMED:** 0.5–1 day. Cheapest decisive direct-WGS test; no frozen file edits. |
| 2 | If D wins, generate a stack successor from `stack10`; integrate B, FAST1 packet read, PDL and validation in `problems/decode_layer/stack/` | **CLAIMED:** 1–2 days + H200. Preserve prepare deadlines and log actual path; stop on real loss. |
| 3 | New `problems/prefill_layer/route_pub/` candidate + matched driver from r10; centralized packet for q/ck/fallback layouts | **CLAIMED:** 1–2 days + H200. Do not serialize the 16K scatter without measuring it. |
| 4 | New robust bucket generator/sweeps beside the relevant decode/MoE/attention experiments; generated tables only after §5 | **CLAIMED:** 2–4 days + H200. All 20 entries and nearby shapes, not scored-input fitting. |
| 5 | Serving: update `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py` only through `serving/rehearsal_2026-10-30/make_port.py`; router integration in `serving/sglang/python/sglang/srt/models/muse_spark.py` and `serving/sglang/python/sglang/kernels/ops/muse_spark_v12/fused_muse_spark_routing.py` | **CLAIMED:** after decode proof. Stock Marlin packet fallback is optional later; do not regress the existing fast path. |

Local jobs, if used, are only the correctness jobs in §3 through `dev/gpurun`. H200 jobs are the clock-valid timing/sanitizer/serving jobs listed there, one window at a time. No GPU was run for this plan.

## 7. Legality

- **Idea 2, decode/prefill:** exact rules: “no host syncs … and no allocating or branching on input values. Branching on shapes and `config` is fine” (`problems/decode_layer/TASK.md:100`; `problems/prefill_layer/TASK.md:86`), and “Every call gets new inputs; don't cache anything derived from `data`” (`problems/decode_layer/TASK.md:101`; `problems/prefill_layer/TASK.md:87`). **Verdict:** fixed-shape scratch rewritten each call and device-only publication are legal; no host read, data-derived host allocation/branch, or cross-replay schedule cache. Lab arm C is explicitly not submittable.
- **Precision:** “BF16 wherever SGLang's kernel keeps BF16” (`problems/decode_layer/TASK.md:103`; `problems/prefill_layer/TASK.md:89`). Exact weight rule: “Repack them in `prepare()`, and compress them losslessly if you like, but don't store them at a different precision” (`problems/decode_layer/TASK.md:102`; `problems/prefill_layer/TASK.md:88`). **Verdict:** packet indices/counts are metadata; no activation/weight precision or router score math changes. Top-k ids/weights are produced exactly as today.
- **Idea 3 / root rules:** exact general rules: “no allocating or branching on input values. Branching on shapes and `config` is fine” and “Every call gets new inputs; don't cache anything derived from `data`” (`TASK.md:97-98`); “BF16 wherever SGLang's kernel keeps BF16” (`TASK.md:100`). `AGENTS.md:28` separately bans caching/replaying outputs and lower precision. **Verdict:** legal when entries are shape-only, robust on fresh/nearby inputs, and never hidden-target/input fitted. `AGENTS.md:34` makes the nearby-shape gate material.
- **Serving:** patch only `python/sglang/`, preserve the model, BF16 activations and FP8 KV (`serving/RULES.md:50-58`). **Verdict:** the proposed files are in scope; no weight-loader edit, drafter change, or precision reduction. Output-match remains a separate end-to-end gate, not something schedule equality alone proves.

## 8. Expected gain and stop line

The decode score is a geomean over six loads, each a 46/16-weighted sliding/full sum (`problems/decode_layer/TASK.md:37-54`). **CLAIMED (derived):** multiply net per-shape savings by the measured score sensitivities in `h200/results/ft1/decode/report.md:62-85`; these are approximate speedup-percent contributions, not guarantees.

| T | Shapes | CLAIMED net saving per shape (us) | Basis | CLAIMED decode-score contribution |
|---:|---|---:|---|---:|
| 1 | d1s/d1f | 0.5 / 0.5 | Faster FAST1 start from ready jobs; route alone is off critical path | 0.117% |
| 8 | v1s/v1f | 0.5 / 0.5 | Same, less certain | 0.075% |
| 16 | d16s/d16f | 0.5 / 0.5 | Same | 0.053% |
| 32 | d32s/d32f | 0.3 / 0.3 | About 1 us build less publication/wait | 0.025% |
| 128 | v16s/v16f | 0.8 / 0.8 | Part of 1.8–2.8 us duplicated tables | 0.050% |
| 256 | v32s/v32f | 1.0 / 1.0 | Same | 0.045% |
| **Total** | | | | **0.365%** |

**CLAIMED upper sensitivity:** 1 us net on every scored shape sums to 0.679% using the same sensitivities. **CLAIMED downside:** if small-T first-weight timing does not improve, their 0.245% contribution disappears. Idea 3 has no defensible score estimate before the robust sweep; its initial value is serving coverage and nearby-shape risk reduction.

**Stop:** no integrated candidate if D is within A/A or has any real-loss shape; no per-bucket table entry that fails §5; no standalone-MoE publisher; no retry of MoE-prologue top-k, atomic-order-changing publication, or another last-CTA combine (`dev/kb/moe_w4a16.md:167-186`).

## 9. Open questions for Yannic / KernelLab

1. Is design B's existing `_route_split` last-arriver acceptable for a first integrated decode test, or should the first test keep the tiny builder through whole-layer A/B to isolate launch cost?
2. Should the packet include `jrow/wcp/wcpB` from the start, or is base jobs + local `wgs_range` the intended minimal change?
3. For prefill, is preserving atomic scatter order required, or only expert/job order and reference correctness? The safest plan assumes exact deterministic packet order until answered.
4. Does serving need a stock-Marlin schedule consumer now, or should all effort target the already-ported fast MoE and retain stock align only as fallback?
5. For idea 3, which existing harness is the canonical matched-work padding generator, and who owns its independent seed list and A/A thresholds?
6. Should adoption require no real loss on all 20 serving buckets, or allow dropping weak new entries individually while keeping their current heuristic?
