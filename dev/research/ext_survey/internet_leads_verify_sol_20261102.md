# Independent verification of the four competitor leads

Review clock: `date -u` returned **2026-11-02 10:05:02 UTC** before this write. Input MD5 verified: `98dc0cb316b6f9b30323cc816abe746a`. Source review only; no candidate imports, compilation, GPU, okc, VM, queue, git operations, installations or children. Public files were fetched through the GitHub connector as untrusted text; nothing external was executed or cloned. Only this report is written in the repository.

## Per-lead decision

Positive ranges below mean possible time saved **per layer invocation**, not per 62-layer step. Every transfer range is **CLAIMED**, includes zero, and is neither a confidence interval nor a bound on possible regression. BUILD means a bounded experiment deserves implementation, not hardware release or candidate qualification. ROUTE means retain the untested direction in its existing lane; it does not mean REJECTED.

| Lead | Verdict and owner | CLAIMED saving and basis | Current portable-line applicability | Batch disposition |
|---|---|---|---|---|
| 1. sk2 trigger after last weight issue | **BUILD**, decode scheduling lane; dense-only falsifier | **0–1.5 µs/layer** as a planning scale only: competitor's unsupported +0.9% layer statement, versus our already-overlapped tails. Producer slowdown remains plausible. | Same sk2 producer/consumer separation in **rnx6w**; preserve the compliant successor's rounding and FP32 router. | Needs a **new reviewed timing/stress packet**. May share a future VM start; cannot be inserted into an already-sealed batch. No separate rental justified solely by this review. |
| 2. smaller-smem pooler for router overlap | **ROUTE**, existing decode RPLACE/RPAR owner; first obtain actual resource/overlap census | **0–4.3 µs at T=8** is only the other implementation's observed scale, not a prediction for ours. No supported d1 forecast. | RPLACE uses a very different fused sk2 pooler and a small-smem FP32 R1 router. Resource starvation is **not established**. Does not apply unchanged to RINT. | No new pooler build yet. Add observations to a **new version** of the owner's contact/profile plan; existing correctness-only seals cannot take this arm. |
| 3. per-CTA K rotation | **ROUTE**, standalone BF16 owner first; decode port to serving unless the falsifier and full review/A/B finish by about Nov 4 | **0–2.6 µs pooler**, **0–2.0 µs unpooler**, other-code probe scales; **0–4.6 µs combined at d32** is an optimistic arithmetic scale, not a measured local gain. | Natural-order code confirmed, but r13 lsk is a different uncompressed path; decode needs an ordered-escape/ring rewrite. Not a drop-in scheduling edit. | A separate BF16 A/A/B packet is needed; it can share a future start. Do not add an invasive decode arm to existing sealed work. |
| 4. warp-parallel WGS prefixes/ranges | **BUILD, rider only**, decode/MoE WGS owner | **0–0.8 µs at d32/v16**, heuristic from Kimi's historical stage-time multiplication; external percentage denominator is not specified. Actual gain may be zero because gather overlaps the serial work. | Present in rnx6w's WGS-only line at **all T**, not only stack10's WGS sizes. Preserve our cost model and empty-job guard. | A **new sealed, reviewed rider** in an independently worthwhile future batch; no dedicated box batch. If unavailable by about Nov 4, route to serving. |

No lead warrants DROP as an established technical failure. Under `dev/kb/README.md:65-69`, neighboring failed variants and resource predictions cannot close a different unmeasured mechanism. Board cutoff used here is the task's **2026-11-05 07:59 UTC**, with the requested practical build/review/A/B cutoff around Nov 4.

## Baseline, rules and source identities

The current WGS-only portable **lineage is rnx6w**, not rnx2w: `problems/decode_layer/stack/stack10r/cand_stack10rnx6w.py`, freshly hashed MD5 **57576f4278b7f570239cd0f2631bf603**. The historical rnx2w request is `dev/research/T3_TASKS.md:1075-1078`; later KernelLab delivery `dev/research/mailbox/done/20261031-2102_rnx6_gate_delta_v6_ready.md:8-16` pins rnx6w, and the decode owner's `STATUS.md:2424-2425,2542-2545,2670-2685` uses it. The board comparison file is stack10, MD5 **1c7a451ee56156b7d8ca58f37b3cdf97**, freshly rehashed. The board identity is from the retained owner record, not a new leaderboard query.

**Important qualification:** rnx6w is not a fully accepted serving candidate. The owner records missing BF16 boundaries and attention compliance HOLD (`STATUS.md:782-788,2661-2667`). The later prospective boundary-corrected file is `problems/decode_layer/porttax/bf16b_qk_v3/cand_rnx6w_bf16b_qk.py`, freshly hashed **c727647c389b0728ab6934010950cc38**; that identity also is not proof of hardware/full compliance. Future candidate work must use an admitted compliant successor, keeping FP32 R1 at T<=8, every BF16 boundary, and one MoE weight layout. A fast stack10-only diagnostic cannot be promoted on its own.

The latest owner handoff `dev/research/problem_owners_2026-10-31/decode/HANDOFF_AFTER_ACTIVE_20261102.md:1-8,81-94` records STOPPED, consumed historical releases and no accepted portable speedup. This requested read-only review does not restart that lane. Batch answers above are prospective; **no currently released batch has been established here as available for any new arm**.

For local anchors below, **S10** = `problems/decode_layer/stack/stack10/cand_stack10.py`; **R6** = `problems/decode_layer/stack/stack10r/cand_stack10rnx6w.py`. Direct stdlib AST extraction found S10, R6 and RPLACE's `x1_rplace_v2/diag_rplace.py` have byte-identical `bfp_SK2_SRC` strings (MD5 **48ef30d13dd2f5624c97ff083baaeca1**). Their whole files and MoE sources are not identical. The corrected BF16/QK successor has a different sk2 source and requires its own exact review.

### License verification

| Source pin | File and GitHub metadata result | Reuse decision |
|---|---|---|
| keell0renz `8e30e1be994db4310794b8d04e90d18d895deb84` | [LICENSE](https://github.com/keell0renz/muse-open-kernel-challenge/blob/8e30e1be994db4310794b8d04e90d18d895deb84/LICENSE) starts with Apache License, Version 2.0; live [repository metadata](https://api.github.com/repos/keell0renz/muse-open-kernel-challenge) reports `spdx_id: Apache-2.0`. [NOTICE](https://github.com/keell0renz/muse-open-kernel-challenge/blob/8e30e1be994db4310794b8d04e90d18d895deb84/NOTICE) retains upstream attributions. | Permissive, subject to attribution/NOTICE and same review/gates. |
| infraax `896b816dc5fd418e1f167578eb35680b116b68f3` | [LICENSE](https://github.com/infraax/okc-kernel-challenge/blob/896b816dc5fd418e1f167578eb35680b116b68f3/LICENSE) is Apache 2.0; live [metadata](https://api.github.com/repos/infraax/okc-kernel-challenge) agrees. | Permissive with attribution. No reason to copy its different router/kernel for this lead. |
| nvbkdw `f13e75c51802e2cbc8f143a1128e88c66c15e74a` | Pinned LICENSE request returned 404; recursive pinned tree exposes no license file; live [metadata](https://api.github.com/repos/nvbkdw/muse-spark-open-challenge) has `license: null`. | **Ideas only; copy no implementation.** Public visibility and a challenge submission do not override our explicit public-code policy. |

GitHub commit metadata confirms keell0renz's `34352903efb5f394b6fb2fb0ba7848afc39162f0` contains the kernels and lessons; `8e30e1be...` changes README only. The last-weight trigger was also read directly at the former commit. Kimi's 07:07:38 UTC is its author timestamp; the API's committer timestamp is 07:09:13 UTC. Neither timestamp dates an isolated experiment.

## Lead 1 — producer-side PDL trigger

### External source and strength of evidence

The [pinned producer loop](https://github.com/keell0renz/muse-open-kernel-challenge/blob/8e30e1be994db4310794b8d04e90d18d895deb84/kernels/muse_decode_layer.py#L8190-L8210) really places `griddepcontrol.launch_dependents;` after the producer's ring-refill loop; its decisive comment is **“last weight stage issued”**. This is an issue point, not proof that the transfers or MMA have completed. The [LESSONS row 37](https://github.com/keell0renz/muse-open-kernel-challenge/blob/8e30e1be994db4310794b8d04e90d18d895deb84/LESSONS.md#L37) says **“+0.9% layer”**. That is an **author CLAIM**, with no per-shape raw timing, A/A, input binding or isolated job receipt in the cited evidence. It should not become MEASURED-on-our-base, or an independently verified measured causal effect.

### Our code and the PDLLATE correction

Kimi's requested S10 anchors are correct: `10852-10875` has the lane-0 producer refilling through `nstt` and returning without a launch trigger; `11304` triggers after the consumer MMA loop, **before its epilogue**, not at grid exit. R6 has the same sites at `10876-10899` and `11328`. S10 `8867-8869` is after both MoE phases/WS_JOIN but **before the global barrier and final combine**, so it already allows some unpooler overlap.

**`OKC_PDLLATE` at S10:433 is an attention macro, not a sk2 last-weight switch.** Its helper at `1325-1330` uses `#if ... && !OKC_PDLLATE`: default **0 enables** the attention tile-loop-end trigger; **1 suppresses** it, leaving implicit launch readiness at grid completion. The comment “skip the early ...” describes the enabled macro, not the default 0. R6 `1330-1342` makes the polarity explicit. The sk2 raw source is separate and does not use that macro. A macro toggle therefore cannot implement this lead.

The reviewed generator/KB search found **no measured last-weight-issue sk2 arm on our actual decode base**. This is a bounded negative finding, not proof every historical job was indexed. There was earlier ideation/a synthetic trigger experiment: `dev/research/NEWCUDA_H200_RESULTS_2026-10-28.md:31` and retained `h200/results/newcuda_2026-10-28/0303-nw-newcuda2b-pdl-trigger/pdl-trigger/verdict.txt:1-10` report an artificial nine-node chain, including early/end/mid placements. That is not an A/B of this producer loop; its synthetic RACY entry arm must not be generalized to a correctly waited PDL chain.

### What D-RF-PDLKV did and did not isolate

`problems/decode_layer/rebase/lab/make_pdlkv.py:5-16,40-54` defines:

- `v_pdlkv`: np2c plus **ATTN7 PDLKV=1** (page indices/constants/old K/V earlier, new q/k/v read differently after the wait).
- `v_pdlkvq`: **that same changed attention** plus a qkv sk2 **entry** trigger. It retains the existing late trigger.

Thus the base-to-variant losses in `dev/kb/decode_layer.md:329`—**MEASURED historically**, B/A **1.0083 / 1.0061**, six blocks with A/A ±0.43%—do not isolate a trigger-only last-issue arm. Comparing the two treatment variants does assess adding the entry trigger **conditional on the changed attention**, not the original consumer. The recorded span explanation is attention +0.7–1.8 µs, early overlap hiding 0.2–1.2 µs on sliding, qkv slowed 0.2–1.3 µs. These are a concrete **contention warning**, not a technical impossibility for the later trigger.

`D-RF-PF2` (`decode_layer.md:322`, generator `rebase/lab/make_skpf.py:1-7,26-48`) increased pre-wait stage count 2→4/16 or added 8/32 L2-prefetch stages. Those losses do not close an unchanged-byte-count, unchanged-depth trigger-placement arm. `D-RF-PP:328` reinforces that independent traffic can slow the producer. `D-L1-O7SPLITK:392` measured **0.9–1.7 µs existing K7/K8 overlap**, so that interval is already hidden, not newly recoverable. `D-RF-PDLX:325` concerns large-T edges, also different.

### Mechanism and minimal build

[NVIDIA PDL documentation](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html#api-description) and [PTX griddepcontrol](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-griddepcontrol) say launch readiness needs every prerequisite CTA to signal or complete; repeated signals within a CTA add no effect. Scheduling overlap is opportunistic. `wait` still waits for prerequisite completion/visibility.

R6 `10498-10501,10799-10848,13414-13420` shows what dependent sk2 CTAs can do: become resident if resources permit, initialize barriers/address state and prefetch **immutable weights** before waiting. `BFP_PDL_N=2`, passed through `sk2_set_pdl`, caps the initial stage count by ring/rank limits; dependent activation TMA remains after the wait. They cannot compute on unpublished activations or bypass any BF16 boundary. Attention exposes only its existing independent pre-wait work unless separately changed; MoE waits essentially at entry (`R6:8609-8618`), so earlier launch into MoE is not equivalent to useful weight prefetch.

Possible losses: the previous producer still has outstanding HBM transactions after last issue; new weight traffic can delay those, compete for L2/TMA/issue resources, and delay MMA/escape/epilogue completion. Resource-heavy CTAs can prevent co-residency; a multi-wave grid cannot release the edge until all CTAs have signaled/exited. Early trigger into an immediately waiting cooperative MoE can buy little. Do not assume weight issue means the bus is idle.

**Minimal arm:** a NEW derivative of the admitted compliant decode base, A + renamed-copy AA + B. B adds one `if (pdl)` signal in producer lane 0 immediately after the refill loop (including the no-refill case). Keep the original late signal as a harmless fallback, every wait/fence, pdl depth=2, launch attributes, packed bytes, precision, dispatch and MoE triggers unchanged. This isolates earliest trigger eligibility without another consumer rewrite. Test all affected scored geometries and nearby/official cases, both prepare states. Keep queued and synced input/route outcome distributions against A/A; require **>=2,000 queued CUDA-graph replays per affected scored shape before any judge check**. Clean balanced fresh-process whole-layer A/B is the endpoint; separate both-arm nsys/stamps determine whether time moved into producer, dependent preamble or wait. D1's >1% decode gate still applies; a tiny local win is not a board promotion.

## Lead 2 — pooler/router co-residency

### External evidence: the winning T=8 router was not RPAR

[infraax's header lines 3-7](https://github.com/infraax/okc-kernel-challenge/blob/896b816dc5fd418e1f167578eb35680b116b68f3/kernels/muse_decode_layer/sonnet_v5b.py#L3-L7) explicitly assigns last-arriver RPAR to T=1 and the half-smem pooler to T=2..8. [Dispatch constants 497-503](https://github.com/infraax/okc-kernel-challenge/blob/896b816dc5fd418e1f167578eb35680b116b68f3/kernels/muse_decode_layer/sonnet_v5b.py#L497-L503) set `ROUTER_FIX_TOKENS = 1` and `POOLER_PS1_CFG = (32, 256, 1, 4, 4)`.

The [published diagnostic log](https://github.com/infraax/okc-kernel-challenge/blob/896b816dc5fd418e1f167578eb35680b116b68f3/data/judge-runs/profiles/muse_decode_layer.095de5b0871044bf.log#L2-L14) identifies H200/CUPTI, 12 replays, three seeds and ptxas smem **pooler147/ps1 74 KB; router127/s2 45 KB**. Decisive observed fields:

| T | Published base front µs | psm front µs | rpar front µs | psmrpar front µs |
|---|---:|---:|---:|---:|
| 1 | 31.4 | 25.9 | 24.5 | 25.2 |
| 8 | 31.2 | 26.9 | 40.0 | 38.0 |
| 16 | 24.3 | 24.0 | 45.5 | 39.8 |
| 32 | 24.7 | 27.5 | 49.4 | 48.3 |

These are **MEASURED in the published diagnostic, not reproduced**. T=8 main idle falls 12.0→2.2 µs; isolated pooler **slows 18.7→20.0 µs**. This supports testing resource coexistence on that implementation, not copying its router. **Kimi's proposed T=8 “RPAR-plus-smaller-smem” falsifier names the wrong winning combination**: `psm` uses the original split-K router; `psmrpar` is 38.0, worse than 31.2. Their RPAR label means a new last-arriver router; ours means *parallel placement of unchanged R1*. They are different mechanisms despite the same acronym.

The [later judge log e9464cee59d849eb](https://github.com/infraax/okc-kernel-challenge/blob/896b816dc5fd418e1f167578eb35680b116b68f3/data/judge-runs/profiles/muse_decode_layer.e9464cee59d849eb.log#L1-L5) reports active small/large expert paths and their selfchecks, not a causal pooler-only score. Its aggregate gain cannot isolate this lead.

### Is our RPLACE actually starved?

Source supports **resource pressure, not proven exclusion**. `RPLACE_X1_DESIGN_v2.md:25-43,178` schedules unchanged FP32 R1 after boundary1 in a side stream, joining before MoE; its starvation sentence is a risk, not measured H200 occupancy. RPLACE's default is the **fused** sk2f pooler, not the separate `pooler8h_r72` selected by `R6:12725`. Fused dispatch explicitly chooses config named `pooler` (`R6:12802-12813`), at T<=8: 128 CTAs, 544 threads, six ring slots.

Historical **MEASURED compiler census**, `decode/compile_gate_bf16b_fc_baseline_v1/preflight.stdout:75-76` and its `.preflight.json` bfp kernel records, gives the two fused T8 instances **81/88 registers, 4,352 B static smem, zero spills**. It is an existing sm90a compiler result, not a newly executed occupancy query or actual loaded H200 resource measurement. Its `cta=1` cannot be interpreted as zero space for a different kernel.

**CALCULATED from source** `R6:11594-11606,12752-12775`: WBY=24,576 B, XBY=8,192 B, SST=32,768 B, NSTAGE=6; dynamic smem is **206,336 + 8*pmax B**. Including the above static smem gives **210,688 + 8*pmax B**, before driver allocation overhead. At 88 registers ×544 threads, nominal register use is **47,872**, leaving **17,664 of 65,536** before other allocation constraints. Hopper's [primary tuning guide](https://docs.nvidia.com/cuda/archive/13.0.3/hopper-tuning-guide/index.html#occupancy) gives 228 KiB shared/SM and 64K registers/SM: nominal smem headroom is **22,784−8*pmax B**, less reserved/allocation overhead. The 128-CTA grid also does not itself fill all 132 H200 SMs.

Our FP32 `_r_logits_k` (`R6:16048-16066,16109-16112`) launches **256 CTAs ×128 threads**, TP=8, EB=8, BK=64. Its explicit accumulator is 4,096 FP32 elements/CTA (32 per thread before compiler layout/live temporaries); it declares **no large shared-memory tile**. `_r_rstd_k` is one 256-thread CTA, `_r_route_k` is T 128-thread CTAs. Register allocation and Triton reduction scratch are compiler-dependent and not measured here. A 128-thread router CTA with <=138 nominal registers/thread could fit the residual register count; allocation rounding may tighten that. This is unlike infraax's **127 KB router**, which cannot fit beside its 147 KB pooler. **Our source does not establish that halving pooler smem is necessary.** Eligibility also does not establish useful overlap or a speedup; HBM, scheduling priority and the single-CTA rstd launch matter.

### Collision, status and next falsifier

`D-GATE` (`decode_layer.md:99`) closes the measured older side-stream variant, not all side-stream scheduling. BF16 **E6** (`bf16_proj.md:138-142`) is a per-slice fixed-order last-arriver reduction REVISIT, not this co-residency hypothesis and not our unchanged R1. RPLACE first contacts are **not timing wins**: historical v1 proof refusal, later local_start observer INVALID (`dev/kb/h200_0796_0811_verified_results_20261101.md:11`), successor source readiness and latest stopped handoff must stay distinct. No starvation cause can be inferred from an INVALID before useful timing.

Route to the existing decode owner: record actual loaded registers, static+dynamic smem, carveout and overlap for each R1 phase and fused pooler at T1/T8, with side-stream start/end and whole-layer finish. If placement already co-resides, do not build a smaller ring **for this premise**. If exclusion is observed, a new same-FP32-R1 / smaller-pooler-ring arm can test coexistence; record its isolated pooler slowdown and full chain, not occupancy alone. RDEAD/pooler-only and RINT are separate arms. A new fork/join or launch-policy arm needs **2,000 queued-vs-synced replays per affected scored shape**, identical routes/work and official checks before judge use. No existing correctness-only contact silently becomes a timing release.

## Lead 3 — temporal K-chunk rotation

### External source, measurements and missing controls

[Pinned submission lines 166,180-188,248-257](https://github.com/nvbkdw/muse-spark-open-challenge/blob/f13e75c51802e2cbc8f143a1128e88c66c15e74a/muse_bf16_proj/submission.py#L166-L188) compute the rotation using **`p.rotmul`**, not hard-coded 7; both activation slot loads and weight `uaddr` use the same wrapped chunk mapping. [sweep7](https://github.com/nvbkdw/muse-spark-open-challenge/blob/f13e75c51802e2cbc8f143a1128e88c66c15e74a/tools/sweep7.py#L1-L16) chooses **`ROTS = (0, 7)`**. This changes temporal K traversal within each CTA's rank slice; it does not reduce bytes/FLOPs or change the K set.

[probe7 lines 11-26](https://github.com/nvbkdw/muse-spark-open-challenge/blob/f13e75c51802e2cbc8f143a1128e88c66c15e74a/results/probe7_h200.log#L11-L26) indeed report pooler savings **0.77/1.37/1.80/2.59 µs at m1/8/16/32** and unpooler **0.13/0.13/1.22/1.95 µs**. The d16/d32 sums **3.02/4.54 µs** are arithmetic on those published diagnostic differences, not decode measurements.

**Additional correction:** [tools/make_probe.py](https://github.com/nvbkdw/muse-spark-open-challenge/blob/f13e75c51802e2cbc8f143a1128e88c66c15e74a/tools/make_probe.py#L57-L130) compiles with TIMING instrumentation, traverses the configurations then rotations in fixed order, and generates a new random `x` **inside each rotation iteration**. It uses 15 cold-L2 graph replays synchronized individually and subtracts a measured fixed graph cost (log: 5.30 µs). There is no renamed-copy A/A, independent-block balanced order or same-x rot0/rot7 pairing. The end stamps also need not move with the event medians (pooler m8 is a visible example). This is a useful published observation, **not an isolated causal rotation gain**, and supplies no queued replay safety evidence or complete outlier/probe-row qualification.

### Our code: correct natural-order observation, different paths

`dev/r13_hybrid/cand_r13_hybrid_frozen.py:624-633` really starts `c0=c_lo+warp` and advances by WK. But `:594-603` loads uncompressed uint4 weight fragments and direct global x; this **lsk** path is not decode sk2's 12-bit TMA ring. Rotating it is a cheap related falsifier, not a validation of compressed decode transfer. S10 `10760-10765` accurately documents the stage-major stream; R6 retains it at `10784-10789`. `bfp_SK2_ROT=False` (`R6:12738`) is not evidence of a measured temporal-rotation arm; no equivalent active mapping or closure was found in the reviewed code/KB.

The bandwidth premise is plausible but not established: r13/nvbkdw row-major streams can suffer a different partition/channel access pattern from our intentionally contiguous stage-major stream. Rotation can spread pressure or destroy useful contiguous/coalesced cross-CTA traffic. No specific H200 memory-partition mapping was measured here.

### Required escape, cluster and codec treatment

S10 `11013-11068` is decisive: each escape warp has a monotone `pe` over a **K-sorted** table, observes every logical stage, waits for its slot and returns **every** slot; skipped stages advance `pe` too. Wrapping K without changing that walk loses corrections for the wrapped portion. The ordered `full/empty` parity is a **logical sequence** contract; keep it indexed by sequential issue number even when physical K changes. All escape warps must still hand every slot back, retaining the proxy fence and the delayed-escape regression control.

For `CL>1`, rotate **inside** each `[gs0,gs0+nst)` rank interval. Do not change K ownership/counts, DSMEM peer stores/reduction order or cluster arrival/wait/exit lifetime. The DSMEM sum itself does not require natural K iteration, but rank-dependent completion skew and finite-precision partial sums can change. Fused sk2 also places router stages **first** (`R6:11131-11141`); do not rotate router stages into the pooler stream or vice versa.

The lossless 12-bit codec (`R6:12830-12860`) reconstructs base+code/low byte and applies exact escapes; changing traversal does not require new code bits or a new weight layout. It **does** require every W address, activation TMA K coordinate, consumer K interpretation and escape lookup to agree on the physical stage. Stage-addressed escape begin/end indices into the same table are preferable to changing the live one-layout contract; direct-x correction is another materially different arm with its own traffic. A full extra repacked weight bank is unnecessary and prohibited for the one-MoE-layout rule if generalized there. Preserve BF16 outputs and normal/outlier/probe-row checks; changed FP32 sum order need not be bitwise equal.

### Collisions and route

`M-REREAD-SONNET` (`moe_w4a16.md:191,360`) reorders **split-expert jobs/positions**, cutting 30–33 MB while losing time; `M-REREAD-KIMI:380-381` has a different physical-credit race and cooperative occupancy failure. Neither measures dense per-CTA K rotation. Their lessons about physical ownership, code generation and source-OFF controls remain useful. `B-20` (`bf16_proj.md:77`) changed **RBW=4 read patterns**, not only temporal K start. It does not close this direction. `M-MODULE-ID:400` and `infra.md:276` require attention to module/source perturbation at sub-microsecond scale.

Route to the BF16 owner for a **clean independently implemented** rot=0/7 A/A/B on its admitted low-T kernel; reuse no nvbkdw code. A cheap r13 derivative can use `c_lo+warp+((logical+rotation)%nj)*WK`, guarded for `nj==0`, consistently in all initial/refill loads, preserving D/RBW/cluster and bytes. Explicitly label this an uncompressed-path test. Use identical x/weights for paired arms, fresh independent blocks, poison/outliers/probe rows, all m1/8/16/32 plus nearby cases. A loss closes that implementation, not every compressed-stage rotation. Only a robust relevant-path result earns the more invasive decode port. Any TMA/barrier rewrite requires **>=2,000 queued versus synced replays per scored shape**, including delayed escape and fresh-input checks. Deadline favors BF16 first and serving follow-up, not a rushed board port.

## Lead 4 — warp-parallel WGS range prologue

### External source and evidence

[keell0renz lines 6150-6184](https://github.com/keell0renz/muse-open-kernel-challenge/blob/8e30e1be994db4310794b8d04e90d18d895deb84/kernels/muse_decode_layer.py#L6150-L6184) really implements 32-job chunk scans using shuffle-up, carries across chunks, then maps four endpoint outputs to lanes 0..3. The decisive prefix write is **`S.wcp[j] = (int)(carryA + sa - ia)`**. All lanes actually compute a lane-mod-4 endpoint before the lane<4 stores; “only four lanes search” is an intent-level simplification.

[LESSONS:41](https://github.com/keell0renz/muse-open-kernel-challenge/blob/8e30e1be994db4310794b8d04e90d18d895deb84/LESSONS.md#L41) claims **“+0.9% at 32 tokens, +0.5% at 128”**. No cited raw run isolates it; the text does not establish whether the denominator is MoE or full layer. Kimi's 0.76 and 0.75–0.82 µs multiplication is consequently a **CLAIMED scale**, not a verified conversion of an externally measured MoE percentage. The ~1,500-instruction critical-path statement is also an author source comment, not a profile here.

### Our path and the critical-path answer

S10 `8489-8493` and R6 `8504-8508` do contain serial prefix/range computation. However default **OKC_WGSPR=1** (`R6:7921-7922`) already moves it to **one lane of the x-producer warp, in parallel with consumers' activation gather** (`R6:8108-8116,8806-8809`). S10 `8844` is in `#if !OKC_WGSPR`; it is not the default execution site. The padded-row scan (`S10:8822-8835`) is a separate object and does not compute these cost prefixes.

The WGS weight producer waits at **WS_JOIN before its first issue** (`S10:8065-8080`, R6 counterpart). Thus ranges are a dependency **before the first WGS weight TMA**, not work hidden behind that TMA. But their latency can already be hidden behind gather: first issue depends on the slower of range production and consumer gather/fences. Reducing the shorter branch saves zero. Historical instrumented measurements (`problems/moe_w4a16/fixedcost/HANDOFF.md:10-26`, H200 0547 recorded at `moe_w4a16.md:354`) place WGS first issue after join at **4.3/4.6/6.0/8.8 µs for T16/32/128/256**; those debug-inflated numbers do not isolate serial-range duration on current R6. Kimi is right about “before first weight issue,” but not entitled to conclude the serial scan is the current exposed bottleneck.

R6 is WGS-only for small T too, so a production helper replacement also needs T1/T8/T16 coverage; restricting attention to d32/v16 misses active code. Preserve our costs: `R6:8480-8487` uses **cost<<9 / cost<<8**. The external scan includes its own WGSU/WGSUB overhead terms. **Copying those formulas would change range ownership**, violating the scheduling-only arm. Also its shown function lacks our `nj==0` protection (`S10:8482-8486`, R6 `8497-8501`); zero jobs must return all-zero ranges without calling stage_at or reading jC[0].

### Collision and minimal rider

`D-WGSB` (`decode_layer.md:359`) changed the static cost split, not parallel evaluation of identical prefixes. `M-REREAD-SONNET` changed jobs/mappings and disturbed code generation; it is a warning, not this algorithm's closure. `R-SCALE6/M10` (`moe_w4a16.md:272`, historical 0.996/0.992 full-kernel ratios) concerns scale compression; keell0renz's separate scale claim is not an additional lead or justification for modifying this rider. These closures stay closed in their measured form.

**Minimal rider:** NEW A / renamed-copy AA / B preserving cost tables, uint32 arithmetic/overflow behavior, `wgs_stage_at` semantics, job order, allocation sizes and reduction/finish ownership. All 32 x-producer lanes enter the scan; changing only the function while keeping its current lane-0 call would be incorrect. Preserve named-barrier visibility and publish complete prefix totals/ranges before WS_JOIN releases the weight producer. Before compilation, compare exact serial/parallel outputs for zero, 1/31/32/33 and maximum jobs, partial last chunks, empty CTA ranges, both phases and randomized allowed cost/count tables. No tests were executed in this review.

Then check generated main-loop schedule, resources/spills and a source-OFF/module A/A, since `infra.md:276` documents ~0.8% schedule perturbation and unexplained additional losses in earlier WGS edits. A separate stamp pass should compare range-ready versus gather-ready; clean timing must use full layer, not instruction count or removed prologue time. Although grid launch order is unchanged, the producer-warp/table publication protocol changes: require **2,000 queued-vs-synced replays per affected scored shape** before judge use, including empty/no-local-route and skewed cases. Separate both-arm nsys/P4 and per-op time/wait/floor evidence remain mandatory. No dedicated batch is justified by the current CLAIMED scale; if no timely new reviewed rider exists, keep this UNTESTED for serving.

## Review disposition

The mechanisms survive as two bounded build recommendations and two routes into existing work. None has a verified local H200 gain. The most actionable corrections are the PDLLATE/PDLKV separation, the **wrong T8 RPAR combination**, the rotation driver's **different-input fixed-order comparison**, and the **already-overlapped WGS scan**. No closed variant is reopened, no sealed batch is amended, and no source or CPU evidence grants runtime, timing, serving, check or submit acceptance.
