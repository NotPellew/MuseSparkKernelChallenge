# GROKBOT 29zzh: gap audit. What we have not tried, and what tools/data we lack (Yannic [pt214u])

Read-only desk audit, 2026-10-29 (CET). No GPU, box, okc, git or KB edits. Labels: MEASURED (cited file/judge),
DERIVED (arithmetic), GUESS (judgement, not measured). Boards: `/tmp/lb_*.json` pulled 08:55 CET plus the
later mailbox reading (decode rank 98, stack8d true level ~2.127, stack8d v2 2.1171).

## 0. Answer in six lines
1. **Best headroom per unit of effort: the serving track.** It is the only cash, ~59 % of the c=16/32 step is outside
   the verify forward and was never measured (`serving/RECON_2026-10-27.md:270-282`), and we have **zero** drafter-on data.
   On the kernel side, **decode_layer** is the only board that moves rank, and MoE is ~60 % of its gap (29q).
2. Almost every kernel-level idea from FA3 / FlashInfer / DeepGEMM / CUTLASS / Marlin / Machete is already tried or in
   flight (§3 table). The untried ones are small (≤0.5 % decode each), except the MoE dataflow work already taken (D1, multicast K1-K3).
3. The top 5 untried ideas are in §2: three are serving, one is attention q8 sliding (it is also the serving c=1 verify shape), and one is a cheap bf16 measurement.
4. Top missing data/tools (§4): (a) a node-level nsys split of the serving step at c=16/32 with DFlash on; (b) a drafter-on
   1×H200 rehearsal with the *current* MoE (c1b, not r19), plus a determinism measurement (E15); (c) wgmma-capable dev time beyond the box
   queue (sm_120 cannot run wgmma, so the bs256 stage pipeline and the K1 consumer redesign can't be built locally).
5. Serving readiness is **low (stage 1 of 4)**: tooling, the tiny model and a stock rehearsal (drafter off) are done. The port file, the fallback patch, the
   drafter-on run and E11/E13/E15 have not started, and the port plan still targets r19 (1.930×), not c1b (2.3226).
6. Two "open" items in older notes are not levers: FP8-E4M3 Q is already in hard3/hard4, and the ROOFLINE "dist soft length
   spread" load-balance idea is a misreading (dist soft = key direction, not length; §3).

## 1. Per-problem position (MEASURED, /tmp/lb_*.json 08:55 CET unless noted)

| problem | ours (rank) | top-50 line | #10 | #1 | gap to #50 | counts for |
|---|---|---|---|---|---|---|
| decode_layer | 2.1229 (84/905); later rank 98, true ~2.127 | 2.1655 (later ~2.155-2.16) | 2.3038 | 2.4029 pjmullin3 (2.4178 at 20:50) | **+1.3-2.0 %** | overall rank (= serving priority?, unconfirmed) |
| moe_w4a16 | 2.3226 (115) | 2.3736 | 2.5276 | 2.6888 | +2.2 % | nothing directly; ~60 % of the decode gap (29q) and 53-72 % of serving verify (`dev/kb/serving.md:54`) |
| attention_decode | 2.5645 (105) | 2.6201 | 2.8028 | 3.0542 LeshengJin | +2.2 % (leader +19 %) | nothing directly; ~18 % of the decode gap; 3-29 % of serving |
| bf16_proj | 1.5011 (212) | 1.5552 | — | 1.6367 | +3.6 % | nothing (`dev/kb/bf16_proj.md`: lane paused) |
| prefill_layer | 1.8086 (39, already top 50) | — | — | 2.0325 | — | nothing on the board; serving TTFT gate and chunked-prefill mixed steps (GUESS, `RECON:214`) |

Headroom ranking (GUESS, effort-weighted):
1. **Serving**: cash; unmeasured 51-70 ms "everything else" per step at c=16/32 (`RECON:270-282`); estimated first patch
   1.21-1.40× vs stock (`RECON:463-473`).
2. **decode_layer via in-layer MoE structure**: the D1 expert-lag pipeline (29zz §3, estimated +0.4…+2.9 % decode) and multicast K1-K3 are in flight. Stack9 routing spread
   adds +0.16 % realistic (`dev/kb/decode_layer.md:402`). Top 50 needs ~+1.5 %, so it takes D1 working **and** several stackers.
3. Attention: the leader's 19 % is likely sliding latency. 29g models that all sliding shapes at ~3.95 µs equal the leader's score,
   but our structural options are closed (A-SP killed, D-RF-PDLKV REAL LOSS). Small items only.
4. bf16 and prefill: no rank value before Nov 4.

## 2. Top untried ideas, ranked (each checked against the KB)

| # | idea | why untried (evidence) | gain | cost / blocker |
|---|---|---|---|---|
| 1 | **Serving non-kernel step overhead at c=16/32**: whole-step CUDA graph incl. drafter + selector, fewer Python dispatches, skip-verify-logits, overlap/TBO | RECON names these (`:486-488`), but no file implements or measures them. "Everything else" = 51 / 70 ms of 87 / 119 ms (`:274-277`) | GUESS: removing 20 % of that bucket = +12-13 % at c=16/32. Kernels alone give only ~1.09-1.15 there (`:466-468`) | needs idea A in §4 first; output-match risk is low (no numerics change) |
| 2 | **Port the decode-stack glue to SGLang, not only MoE**: pooler 8192→4096 (replicated, 6-8 %), unpooler + AR (6-8 %), router (1-2 %), two boundaries (3 %) | the port plan covers MoE (P1), attention (P2) and cuBLASLt descriptors (P3) only (`dev/kb/serving.md:101-121`). Our decode stack has tuned pooler/router/boundary kernels up to T=256 (decode KB D-RF-*) | GUESS: those shares at 1.2-1.4× → +3-5 % layer at c=1/4 | bit-exactness vs stock (router hi+lo, norms) is the risk; serving AR stays NCCL |
| 3 | **Sliding q8 ping-pong consumers with 128-key tiles**, and 2-CTA (GPC-safe) clusters with an mbarrier DSMEM push for b16/b32 | listed as "genuinely untried" in 29g (`GROKBOT_answer_2026-10-29g_attn_single_phase.md:170-172`). SP-B1 (b1 single-phase) was killed, but these two were never built. Phase 0: request wait/detect 0.9-1.6 µs and finalize 0.6-1.4 µs are the largest phases (`problems/attention_decode/sliding/HANDOFF.md`, job 0276) | GUESS: attention +1-3 %, decode ≤0.3 %. T=8 sliding verify is **the serving c=1 shape** (46 of 62 layers sliding, `RECON:272`) | 1 build (fork hard4, sliding routes only) + 1 box A/B |
| 4 | **Profile the DFlash drafter** (`speculative/dflash_worker_v2.py:2303`, `models/dflash.py:619`) and the candidate selector + lm_head | no file outside RECON/tiny_muse mentions drafter kernels (rg) | unknown: at c=1 "everything else" is 2.3 of 19 ms (12 %). At c≥16 it could be most of 51-70 ms (GUESS) | needs drafter weights in the rehearsal (§4 B) |
| 5 | **DeepGEMM real-wgmma bf16 measurement** (call `set_num_sms(n ≠ SMs)` so `bf16_gemm_nt` stops dispatching to cuBLASLt) | `dev/kb/bf16_proj.md` DeepGEMM correction: the earlier "DeepGEMM lost" result was cuBLASLt, so it was never really measured | ≤0.4 % bf16 ceiling (KB). It matters only if it carries into the decode pr/qkv/un (exposed +2-7 µs, D-NCU-PROJ) or serving P3 | measurement only, ~1 box slot; low priority |

Honourable mentions (REVISIT rows in the KB, partly explored, small):
- attention #7 single-tile chain stamps (0.3-0.5 µs/shape).
- the full-d1 cross-cluster merge (~+1.3 % attention).
- RTREE (+0.07-0.11 % decode, never built).
- bf16 TMA-fed 12-bit plane ring (the D1 NO-GO's revisit condition).
- prefill P4 16K grouped GEMM (+2.9 % if real), useful for serving TTFT only.

## 3. Library-technique coverage (so nobody re-proposes them)

| technique | status | source |
|---|---|---|
| FA3 FP8 Q (E4M3) + FP8 PV wgmma, FA4 exp2-on-FMA | **in hard3/hard4** (OKC_QDIRECT, OKC_PV8) | 29g:83,166; `rebase/cand_vj_hard3.py:1221` |
| FA3 intra-warpgroup softmax/MMA overlap (full q8) | refuted: load-bound, the load-only path is 0.93-0.96× | `dev/kb/attention_decode.md` fullq8; QUESTIONS_FOR_YANNIC:208 |
| FA3 ping-pong for **sliding q8** | **untried** (idea 3) | 29g:170-172 |
| FlashInfer split-KV planner / balanced chunks / persistent | dynamic scheduling, alt grids and stage rejected (loadpath); OKC_BALPART/UNEV no gain; RTREE not built | attention KB loadpath; `cand_vj_hard3.py:463,499` |
| FlashInfer in-image libs for bf16 | best +2.0 %, do-not-retry (O6) | bf16 KB |
| "dist soft" length load-balance (ROOFLINE G4 fix 3) | **not a lever**: `dist` sets key direction (`reference.py:43-45`, `SOFT_C2`); lengths are `spread fixed`, and every sliding request has the full 2048 window at ctx 80k | `problems/attention_decode/reference.py:43-45,169` |
| early KV issue before the Q prologue | already in hard3 | `sliding/HANDOFF.md` (MEASURED source inspection) |
| DeepGEMM bf16 | mis-measured (idea 5); FP8 grouped GEMMs are illegal | bf16 KB |
| CUTLASS stream-K | U2 refuted (m ≥ 160); MoE BCUT/stream-K variants closed | infra.md:105; moe KB |
| CUTLASS/TMA multicast | bf16 E4 REVISIT (+0.4-0.8 %); MoE multicast K0 passed, K1-K3 in flight | `mailbox/to_kernellab/20261029-2222_more_leads_one_run.md` |
| Marlin lop3/prmt dequant, stripe partitioning | in our MoE since r-series | moe KB |
| Machete wgmma-RS dequant in registers | studied in the ze redesign; the bs256 stage pipeline needs wgmma and can't be built locally | 29ze; moe KB |
| SGLang overlap scheduler / CUDA graphs / TBO | **untried** (idea 1) | RECON:486-488 |
| Megakernel (MPK/Hazy) | do-not-retry (decode KB); D-MEGA-PARTITIONS not built | decode KB |

## 4. Missing tools and data (ranked by what they unlock)

A. **Node-level serving profile (nsys, 20 steps at c=16 and c=32, DFlash on, 8×H200).** RECON calls it "the single most valuable
   thing to measure" (`:279-282`). The 8×H200 rental was dropped (`serving/PREP_STATUS.md:11`), and `okc serve check` returns no
   profile (GUESS). Without it, idea 1 is blind and we can't say whether c≥16 is drafter, scheduler or comms.
   Cheapest substitute (GUESS): profile a 1×H200 TP1 drafter-on tiny-muse run at the same T. That gives step structure but not comms.
B. **A drafter-on 1×H200 rehearsal with the current MoE port** (E10 + E11 our MoE vs Marlin in SGLang + E13 per-kernel shares
   + E15 determinism; the stub log is empty). This tells us whether stock is bit-deterministic, which decides how strict the output-match gate is (`dev/kb/serving.md:28,127-129`).
   It is also the precondition for any port. Requires a T3 box request.
C. **wgmma-capable dev time.** The local 5070 Ti is sm_120: no wgmma, and SGLang does not run on it (`PREP_STATUS.md` §2). The bs256 stage
   pipeline, the K1-class consumer redesign and every serving step need the H200 queue (VM cap 8 h/window, `sliding/HANDOFF.md`).
D. Others (smaller):
   - Per-shape leader times are MISSING; `okc status` on other teams' jobs returns "no such job" (29zz §0.1), so every leader-gap model assumes uniform speedups.
   - The cause of ncu running at 1.75-1.80 GHz is unresolved (D-NCU-PROJ).
   - The serving score aggregation (per-rung mean vs throughput aggregate) is unresolved (`RECON:483-485`), and it changes which rungs matter by ~2×.
   - The feed-probe harness uses a dirty-L2 add_ flush (moe KB caveat). A clean read-only judge-like flush harness should be the standard everywhere.

## 5. Serving readiness (Nov 5-18; plan to Nov 18 23:59 PT, `dev/kb/serving.md:10`)

| item | state | source |
|---|---|---|
| patch checker, tiny model, client, launch, runbook | done | `dev/kb/serving.md:62-69` |
| stock tiny rehearsal (drafter **off**) | passed | `serving/PREP_STATUS.md`; summary |
| MoE port file `layers/moe/muse_spark_fast_moe.py` | **not built**; the plan targets `cand_r19_fc.py` (1.930×), not c1b 484c9891 (2.3226) | `dev/kb/serving.md:103` |
| w13 global-scale collapse to the gate column (real weights differ up to 7.1×) | known requirement, not built | `dev/kb/serving.md:143` |
| bit-exact fallback patch | planned, not built | `dev/kb/serving.md:129` |
| drafter-on run E10, E11, E13, E15 | never run | summary; E15 log empty |
| EP8 cross-rank | untestable on 1 GPU; emulation only | `dev/kb/serving.md:133-135` |
| attention / projection ports | candidate bodies are old (r12 frozen_d 2.2469×; cuBLASLt r12) | `dev/kb/serving.md:116,121` |
| schedule | stage 2 waits until Nov 2 (QUESTIONS_FOR_YANNIC:3), which collides with the kernel deadline (Nov 4 23:59 PT) | — |

Risks (GUESS):
- Checks run c=16 only, the rung where kernels matter least (41 % verify share), so check feedback will barely show MoE gains.
- There are only 14 scored runs in the window.
- Day-1 tolerance probing of output match will cost a check.

Recommendation (GUESS): pull B (drafter-on rehearsal plus the c1b port skeleton) before Nov 2 through T3 if any box window is spare. It is the long pole and has no deadline-day overlap.

## 6. Not new (already taken or in flight; do not double-book)
D1 expert-lag CPU replay (zza, taken); multicast K1-K3, R1/R2 (mailbox 2222); stack9 A2+V3 (zzg, PENDING box);
round 3 (zzf); PIPE4 ≤0.15 %; D-L1-O7SPLITK +0.2 %.
