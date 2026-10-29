# Review: cand_v2bw4.py (correctness + legality)

Reviewer: Grok, read-only, independent. No compile, no GPU, no okc, no git write.
Candidate `problems/decode_layer/np2rr_v2b/cand_v2bw4.py` md5 `7e60888d543edc5393147394516746db` (787900 B, 16054 lines).
Base `problems/decode_layer/gemm_largeT/cand_gld_hw2.py` md5 `408fee1e6601cb22bc88bd3b5d62887c`.
Design: `problems/decode_layer/np2rr_v2b/HANDOFF.md`. KB: D-RF-NP2RR, D-RF-NP2RR2A, D-RF-NP2RR-P4, D-RF-NP2RR2B.
Diff vs base: 52 hunks, +489 / −114. Preflight JSON on disk: verdict PASS, `flags` empty. SASS dump dir `/home/yannic/glt_tmp/sass_w4` is present (preflight job-key filenames, `sk2_kernel` inside). Not recompiled.

**Verdict: CLEAN.** No finding with a concrete failure scenario.

## (a) Diff scope

CLAIMED (HANDOFF / line 5): v2a on gld_hw2, plus router stages first, routing warps, token-major partials, MoE rstd with the FAST1 warp excluded, `_route_split` gone at T ≤ 16.

Verified-by-reading: every hunk is that feature.

- MoE: `rr_xpart` (`5717`), `frs[16]` (`5761`), `NP_RR_RS` at the eight non-WGS SwiGLU sites (`6033`, `6440`, `6481`, `6515`, `6748`, `6789`, `6823`, `7636`), rstd loop (`8600–8627`), one-shot `okc_set_rr` (`8893–8927`).
- sk2f: router stages first in the producer (`10500`, `10531–10543`, `10579–10589`), escape hand-back (`10617–10623`) and pooler index `ps = st - NSTR` (`10623–10630`), dedicated `np_redr` (`10722`), routing warps (`10596–10600`, `10774–10783`), epilogue slot `rr_xpart[tt * 128 + cta]` (`10995`), block size `+ NP_RRW*32` when `FUSE && MT == 1` (`10430`, `11091`, `11113`).
- Host: `_np_rr_use` / `_np_rr_check` / `_after_attention` (`14623–14793`), `fused_cnt` 32 → 33 (`12380`).
- Names only: MoE and bf16_proj extensions `np2rrw_` (`9086`, `11988`). Attention stays `np2b_`. Apache header and the v18 MIT notice (`218–225`, `14817`) are still there.

Not out of scope. The header at line 5 still says "2 routing warps". The macro is 4 (`10322`). Comment drift, not a behavior change. No attention, cuBLAS, or weight-precision edits.

## (b) Top-8

CLAIMED: `np_rr_route_warp` is `np_rr_topk`'s selection (largest key, lowest expert id on ties).

Verified-by-reading, both functions (`10318–10418`):

- Score `1/(1+expf(-logit * 0.1767766952966369))` matches `ROUTER_MULTIPLIER` in `reference.py:51` and `_route_split` (`13580`).
- Key is a total order on the biased float (`10318–10320`). Eight rounds: warp max key, then `__reduce_min_sync` of `jb*32+lane`, then that key is zeroed. Same as `tl.argmax` then mask to `-inf` in `_route_split` (`13585–13590`).
- Slot `lane == kk` stores the k-th pick, descending. Weights are the unbiased scores over `(sum + 1e-15)` (`10407–10414`), matching `ROUTE_EPS` (`reference.py:53`, `463`).
- Local id `(myid - ls + 256) & 255`, keep if `< 32` (`10410–10413`), same as `_route_split` (`13593–13594`).

T = 9..16, 4 warps. Dispatch: `bfp__sk2_tokr` is 16 for m ≤ 16 and `mt = 1` (`12175–12188`, `12230–12233`), so `FUSE && MT == 1` adds `NP_RRW` warps. `t0 = warp - (NW+1+NESC)` is 0..3, `dt = 4` (`10599`). Tokens `t0, t0+4, ...` while `t < M`. For M = 9..16 each token is owned once. The prefetch loads `t+dt` only when `t+dt < M` (`10378–10380`), then copies `nxt` into `cur` (`10417`). The last token of a warp is not overwritten by a past-the-end load.

vs `reference.py` `biased.topk` (`484`, `564`): the kernel matches `_route_split`, not an FP64 matmul plus `torch.topk`. `__expf` and the BF16 hi+lo logits are not bit-identical to FP64 sigmoid. PyTorch does not document topk tie order. An exact tie may pick a different index than `torch.topk`. TASK.md allows that: a reference expert must be kept only when it beats the 9th by more than 0.03 (0.04 above 256 tokens). No failing scenario against that rule. The prepare check (`14667`) requires ids equal to `_route_split`, which this code matches.

## (c) Producer → consumer

Edges, verified-by-reading:

1. Router-tile quarters → last quarter of that tile. Each quarter `__stcg`s its partial (`10740`), `named_bar(1, NC)` (`10742`, `bar.sync` with a memory clobber, `9463`), then thread 0 `atom.add.release.gpu` on `rcnt[rt]` (`10746`). The 4th (`old & 3 == 3`) does `fence.acq_rel.gpu` and `__ldcg`s the four quarters in order (`10748–10755`). Same protocol as the base. `fused_cnt` is 33 ints and is not zeroed per replay (`12380`); `(old & 3) == 3` still fires once per four increments, so a graph replay does not need a reset.

2. Last tile → routing warps. After the tile's `outr` stores and `named_bar` (`10758`), thread 0 of a tile-finalizer does `atom.add.acq_rel.gpu` on `rcnt[32]` (`10765`). `old & 31 == 31` is the 32nd tile. That flag is `np_rtop` (`10770`). Every consumer then `bar.arrive 2` with count `NC + NP_RRW*32` (`10776`). The four routing warps `bar.sync` the same count (`10598`) and only the winning CTA calls `np_rr_route_warp`. Logit loads are `__ldcg` (`10374`, `10380`). One winner per 32 increments, so replay does not reset `rcnt[32]`. Non-RR fused launches (`rr_ids == nullptr`) still arrive the barrier and set `np_rtop = 0` (`10771–10772`), so the extra warps cannot deadlock. MT == 2 (T = 32, not on the RR path) has no extra warps and keeps the consumer top-8 (`10777–10782`).

3. Routing / xpart → MoE. Same stream. MoE `griddepcontrol.wait` is the first instruction (`8443`), before the rstd loads (`8601`). sk2f's `launch_dependents` (`10876`) is before the pooler epilogue, as in the base; the file's contract is that `wait` sees the whole producer grid (`8696–8698`). `sk2_set_rr` / `okc_set_rr` are one-shot host globals consumed into the launch arguments (`11080–11086`, `8925–8926`). On a CUDA-graph replay the captured pointers are the ones used; the host setters do not run again. A capture that does not consume exactly once clears `rr` and falls back to `_route_split` (`14735–14736`, `14767–14770`).

MoE `S.gen` (`8592–8595`) is unchanged and still picks the ss copy. It is not used for `rr_xpart`.

## (d) WAR (smem load in flight across an mbarrier arrive)

CLAIMED: K2 fences kept; new router-first stages fence before arrive; reduction does not reuse the ring.

Verified-by-reading:

- Router-stage consumers: `ld.shared` + `ldsm`, then `fence.proxy.async.shared::cta`, `__syncwarp`, then `mbar_arrive` (`10698–10712`). MMA uses registers after the arrive.
- Escape warps on router stages wait and arrive with no smem load (`10617–10621`). The producer refills only after `NW + NESC` empty arrives, which includes the consumer warps that fenced.
- Pooler stages keep the base K2 fence (`10832–10835`, `10869–10872`).
- Router k-reduction uses `__shared__ np_redr` (`10722`), not `gbase`. The ring stays with the pooler TMA. `mbar_wait(cbar)` before the pooler epilogue is still there (`10884`).

Preflight records for the new 544-thread fused instances (`sk2_kernel<1,16,4,1,8,1,5>` and `<1,8,4,1,8,1,6>`, regs 84 and 90): `lds_after_arrive = 0`, `inflight_at_arrive = 0`. MoE tiny / tiny2 / mid `inflight_at_arrive = 9` is the pre-existing count (base-family preflights are 8–10), not a new unprotected pair. `flags` is empty.

## (e) rstd, empty experts, M = 385

CLAIMED: one-round-trip sum, FAST1 warp excluded, same per-token order, M ≤ 16.

Verified-by-reading (`8600–8627`):

- `RW = NW-1` when `FAST1_ON && NW > 1`, else `NW`. `TPW = ceil(16/RW)`. Warps `0..RW-1` cover `t = lw + k*RW` for `k < TPW`. That is every `t < 16`. Stores are `t < p.M`. The butterfly is the same four `__ldcg` groups (`ll`, `ll+32`, `ll+64`, `ll+96`) then xor-16..1, lane 0 stores. Order per token matches the v2a loop the generator replaced.
- `frs` is written before `route()` (`8629`). `route`'s first `CTA_SYNC` is `5904`, after those stores, and the asm barrier has a memory clobber. SwiGLU reads `frs[ent[q] >> 3]` only after `route` returns (final `CTA_SYNC` at `5984`). `ent` holds `token*8+slot`, so `>> 3` is the token.
- Empty expert: `route` records `eid = -1` for a non-local id (`5900–5902`) and builds no job. `NP_RR_RS` runs only for a job entry. An expert with no tokens never reads `frs`. Tokens that exist still get `frs[t]`.
- M = 385: `_np_rr_use` is false for `T > 16` (`14629`). `okc_set_rr` is not called. `NP_RR_RS` is `1` (`5767`). x already has the RMS from `_route_split`. The MoE loop is chunks of `_MA_MMAX = 384` (`14789–14794`), so 385 is a 384 launch plus a 1-token launch, both with `rr_xpart == nullptr`. `TORCH_CHECK` rejects `rr_xpart` when `M > 16` (`8927`). The WGS SwiGLU (`8070`) has no `NP_RR_RS`; the macro is `1.f` under `OKC_WGS` (`5765`) and the host rejects a WGS build (`14641`).

## (f) Legality

Verified-by-reading against `problems/decode_layer/TASK.md` and the file header:

- No `reference` import, no network, no harness / timing patch in the diff. The only new `torch.cuda.synchronize` is inside `_np_rr_check` (`14664`), which `prepare` calls, not `kernel_fn`.
- `kernel_fn` branches on `T`, picks, and `state` flags, not on tensor values. The new `torch.empty` buffers (`14721–14724`) are the same per-call pattern as `ids` / `xm`.
- Workspaces `fused_part` / `fused_cnt` are not data-derived caches. Router weights stay BF16 hi+lo with FP32 acc. Pooler stays BF16. NVFP4 experts are untouched. KV stays FP8.
- v18 MIT notice and the vjeux Apache header are intact.

No failure scenario.
