# Independent correctness + legality review: cand_v2bw4

**Verdict: CLEAN (read-only source review; no findings).**

Candidate: `problems/decode_layer/np2rr_v2b/cand_v2bw4.py`, md5 `7e60888d543edc5393147394516746db` (matches the brief).
Base: `problems/decode_layer/gemm_largeT/cand_gld_hw2.py`, md5 `408fee1e6601cb22bc88bd3b5d62887c` (matches the brief).
Reference used: `problems/decode_layer/reference.py` (not the root-level dense-projection reference).

I read the complete unified diff, the v2b generator and its np2rr v1/v2a source, the decode-layer rules/reference, HANDOFF, and the requested KB rows. I did not compile, run a GPU, invoke okc, or write to git. The 0.9918 A/B result and the preflight/gate results are **CLAIMED** by HANDOFF/preflight, not independently reproduced here. Statements below marked **verified-by-reading** are source conclusions.

## 1. Diff versus gld_hw2

All hunks are within the stated np2rr v1/v2a + v2b/P4 scope; no unrelated implementation hunk was found.

- Header/provenance and extension names: candidate lines 5, 9086-9089, 11988-11992.
- MoE RR state and rstd use: lines 5717, 5761-5767, 6033, 6440, 6481, 6515, 6748, 6789, 6823, 7636.
- P4 rstd prologue and one-shot MoE setter: lines 8601-8627, 8893-8927.
- sk2 RR host state, top-k helpers and four routing warps: lines 10296-10419.
- sk2 launch shape and PDL/router-first prologue: lines 10430-10437, 10497-10568.
- Producer, four routing warps, and escape-warp logical stage order: lines 10571-10664.
- Router-first computation, partial reductions, last-tile handoff: lines 10682-10784; pooler loop resumes at line 10785.
- Pooler epilogue norm/partials and launch plumbing: lines 10956-10995, 11077-11115, 12378-12385.
- Python RR eligibility/check/wiring: lines 14196-14197 and 14623-14794.

The header still says “2 routing warps” at line 5 although `NP_RRW` is 4 at line 10322; this is a stale description only, not a computed-code or legality issue.

## 2. Top-8 selection and numerical behavior

**Verified-by-reading:**

- Reference order is `scores = sigmoid(logits * ROUTER_MULTIPLIER)` then `biased = scores + router_bias` (`problems/decode_layer/reference.py:419-424`), with top-8 IDs at lines 559-566. The candidate does the same: sigmoid first at lines 10331/10386, biased key second at lines 10332/10387. Weights use the unbiased `sc`, normalized by `ws + 1e-15`, at lines 10347-10359 and 10402-10414.
- `np_rr_key` at lines 10318-10320 is the usual sign-dependent monotonic float-to-unsigned mapping. Eight descending selection rounds are at lines 10337-10350 and 10392-10405. Equal transformed keys take the smallest `(chunk * 32 + lane)` at lines 10343/10398, i.e. the lowest expert index. The selected entry is removed before the next round. The chosen weight is shuffled from the selected lane, not recomputed from the biased score.
- The four-warp loop uses `t0 = warp - (NW + 1 + NESC)` and `dt = NP_RRW = 4` at lines 10597-10599 and 10377. Thus every token is handled exactly once: at T=9..16 the sets are `{0,4,8,12}`, `{1,5,9,13}`, `{2,6,10,14}`, `{3,7,11,15}` (truncated at M). There is no token sharing/duplication between warps.
- Next-token loads use `nxt` at lines 10378-10380 and are committed only after the current token’s stores at lines 10410-10417. No stale prefetch is consumed on the final iteration.
- Finite infinities saturate through sigmoid to 0/1, and the key mapping preserves the biased finite ordering. Inputs produced by the reference generator have finite router weights/bias; the task separately forbids NaN/Inf in outputs (`problems/decode_layer/TASK.md:81`). No NaN-specific alternate algorithm is introduced on a valid input.

**Exact-ID claim boundary (not a legality finding):** universal bitwise equality to `reference.py` is not established by source and cannot follow for every near-tie. The reference computes logits in FP64 (`problems/decode_layer/reference.py:422`), while this path uses the explicitly permitted BF16 hi+lo/FP32 router accumulation and `__expf` (candidate lines 10717-10718 and 10331/10386). A rank-8/rank-9 gap smaller than the resulting numerical difference can select a different expert. The task expressly permits near-tie routing differences (`problems/decode_layer/TASK.md:83-88`). HANDOFF’s exact-ID success is therefore **CLAIMED for its tested cases**, not a proof of equality for every input. The selection algorithm itself, including tie order and four-warp coverage, is verified above.

## 3. Cross-CTA and MoE protocol

**Verified-by-reading:**

- Each router tile has four quarter-K CTAs. Their reduced values go to distinct `part[rt][rq]` slots at lines 10733-10740. A CTA barrier precedes the release atomic on `rcnt[rt]` at lines 10742-10749. The fourth quarter sums in fixed order and writes `outr` at lines 10751-10756.
- `fused_cnt` has 33 integers at line 12380. Per-tile counters increase once per replay and are tested modulo 4 at line 10747. `rcnt[32]` increases once per tile and is tested modulo 32 at lines 10761-10768. These monotonic counters do not need a reset between graph replays: each replay begins exactly at the next generation boundary. No output is cached across calls.
- `fused_part` is overwritten for all 16 token slots at lines 10735-10740 and only the current M entries are read at line 10753. Thus previous-call tokens cannot leak into a shorter replay.
- The last tile’s `outr` stores are followed by a consumer barrier at line 10758 and an acquire/release atomic on `rcnt[32]` at lines 10763-10767. The top verdict is published to `np_rtop` at lines 10770-10772 and handed to the four routing warps by named barrier 2 at line 10776. They wait on that barrier at line 10598 before reading logits at line 10599. Consequently a routing warp cannot run before all 32 router tiles have finalized.
- `ids/lids/wts` are written only by the designated CTA’s routing warps. Kernel completion, followed by the MoE kernel’s initial `griddepcontrol.wait` at line 8443, prevents MoE’s early ID reads and `route()` from observing incomplete routing output.
- The pooler’s `[token][cta]` partial is written at line 10995 after its reduction. The MoE computes all `S.frs[t]` entries before `route(p, S)` at lines 8601-8629. `route()` immediately reaches its CTA synchronization at line 5904, before any phase-A epilogue can consume those values.

## 4. WAR hazards on TMA-refilled shared memory

No new unprotected read/refill case was found in the changed loops.

- Router consumers issue their generic shared loads/ldmatrix, then every lane executes `fence.proxy.async.shared::cta`, a warp sync, and only then lane 0 arrives on `empty0`: lines 10696-10712. This is the required generic-proxy to async-proxy ordering before TMA refill.
- The pooler path retains the same protection at lines 10831-10835 (single unit) and 10869-10872 (multiple units).
- Escape warps’ pooler-stage reads have the same fence/sync/arrive sequence at lines 10643-10651. Their router-stage branch at lines 10617-10621 performs no shared-ring reads, so its lack of a fence introduces no WAR.
- The producer only refills after the corresponding `empty0` phase at lines 10574-10589.
- The new `np_redr` buffer at lines 10721-10731 is not a TMA ring slot. Named barrier 2 at line 10776 publishes only `np_rtop`; it does not release a TMA slot. Thus the named-barrier arrive that preflight’s BAR.ARV blind spot cannot see does not create an additional slot-release hazard.

The preflight’s reported zero unprotected pairs is **CLAIMED**, not independently regenerated; the source-level required fences are present as described above.

## 5. Rstd readiness on every path

- `S.frs` exists only in non-WGS builds at line 5761 and is read through `NP_RR_RS` at line 5767. All eight non-WGS SwiGLU sites apply it only for a valid route/token (lines 6033, 6440, 6481, 6515, 6748, 6789, 6823, 7636). Empty experts create no such phase-A epilogue call; short token tails are guarded by `tk < cnt/ntok` at those sites.
- FAST1’s warp is excluded with `RW = NW - 1` at lines 8605-8608. At NW=8, seven rstd warps use at most three tokens each (`TPW=3`), covering all M <= 16 without touching the FAST1 weight-issue warp.
- The four 32-CTA groups per token are accumulated in the same order as before at lines 8611-8617, followed by the same butterfly and store at lines 8619-8625. This is before `route()` at line 8629, hence before every phase-A use.
- M=385 chunk tails cannot inherit an earlier RR pointer: `g_rr_xpart` is consumed and cleared on every `okc_run` at lines 8925-8927. Non-RR paths use `NP_RR_RS(q) = 1` at line 5765.
- No J=0/empty-expert read of an uninitialized `ent` entry was found: each macro invocation is inside the corresponding valid-token guard. The WGS build compiles the multiplier to 1 at line 5765 and is excluded from RR by `_np_rr_use` at lines 14637-14641.

## 6. Legality and graph replay

- Routing, norm, rstd and expert work all execute inside the captured `kernel_fn` path at lines 14549-14814. No output from `data` is cached or replayed.
- The sk2 RR pointer bundle is installed by `_after_attention` at lines 14719-14733, consumed once by the next fused launch at lines 11077-11085, and reset by `sk2_rr_take` at lines 10310-10314. The MoE RR pointer is similarly one-shot at lines 14791-14794 and 8925-8927.
- The persistent counters and partials are synchronization/workspace, not cached outputs. Outputs and RR tensors are allocated per call at lines 12381-12382 and 14721-14724.
- Router accumulation uses separate FP32 hi and lo accumulators at lines 10685-10689 and 10717-10718, summed at lines 10727-10730 and across quarters at line 10754. This matches the task’s permitted BF16 hi+lo/FP32 route (`problems/decode_layer/TASK.md:102`); it is not a lower-precision substitution forbidden by the rules.
- No host synchronization, input-value branch, process/network use, harness access, timing patch, or deferred work was found in the changed code.

## Conclusion

No finding requiring a code change. The protocol, WAR fences, rstd placement, four-warp coverage and legality are sound by source inspection. Exact ID equality remains a **CLAIMED** test result for the recorded gate/prepare cases; it is not a universal guarantee, and the task does not require such a guarantee for near-ties.
