# Review: np2rr v2bw4 (`cand_v2bw4.py`, md5 7e60888d) vs base `gemm_largeT/cand_gld_hw2.py` (md5 408fee1e)

Reviewer: deepseek (extra correctness read, independent of the other reviewers)
Kind: read-only, by reading the source. No compiles, no GPU, no `okc`, no edits outside this file.
Surface: candidate minus base (906 lines changed, 490 added / 115 removed), i.e. the whole np2rr
feature (v2a: token-major `rr_xpart` + fused pre-expert norm; v2b: router inside the fused pooler
launch + routing warps + `NP_RRW 4`), plus the T<=16 gating in the Python glue.

## Verdict

**CLEAN.** No finding of the required form (exact `file:line` + a concrete failure mode: race,
wrong index, missing fence, OOB, dtype) was found on any reachable path. Everything below was
established by reading the source; nothing was run.

Findings: none.

## What was verified by reading (all "verified-by-reading", not executed)

Feature gating / API surface
- `_np_rr_use` (cand:14540ff region) requires all of: `T <= 16`, `ppick == "bfpf"`, `moe == "agent"`,
  `_np_moe_build_of(T) != "main"`, defs without `-DOKC_WGS=1`, `MOE_HAS_PDL`, `state["np_rr_ok"]`.
  Together with `rr = rr and S == -1` (cand:14743) and `rr = rr and use_ma` (cand:14763) this makes
  the rr path structurally unable to run with the WGS expert build (where `NP_RR_RS` expands to
  `1.f`, cand:5765) or with Marlin. No double-`(1+gpre)`-scaling path exists: the fused pooler writes
  `out = bf16(pooled) * (1+w)` (cand:10986-10991) and the Moe applies only `rstd` (cand:6033, 7636,
  6439/6481/6515/6748/6789/6823); `_route_split` (which applied both) is not launched on the rr path.
- `sk2_set_rr` / `sk2_rr_take` (cand:10305-10315, 11080-11086, 14731-14736): the one-shot stays
  closed. `take()` clears the C++ globals unconditionally, and it is called on exactly the branch
  that set them, so a stale pointer can never be picked up by a later fused launch. Pointers are
  ordinary kernel arguments (`r0..r6`, cand:11110-11111), so CUDA-graph replay re-uses the captured
  addresses; no host re-read of the globals during replay.

Pooler / router fused kernel (`sk2_kernel<..., FUSE=true>`)
- Geometry: the fused dispatch is emitted only from the config whose name is exactly `pooler`
  (`if name != "pooler": continue`, cand:12228, emitting at cand:12234), i.e. R=32, NT=4, NWR=1,
  WSK=8, UPW=1, CL=1 (cand:12137), for tokr 8/16/32. Hence for the rr path (T<=16, tokr=8/16, MT=1):
  NW=8, NC=256, R=32, R4=8, grid = 4096/32 = 128 CTAs, `static_assert` at cand:10495 holds, and every
  index written by the feature is in range: `rr_gpre[cta*32+tid]` < 4096 (cand:10506),
  `out + tt*4096 + cta*32 + row` (cand:10991), `rr_xpart[tt*128 + cta]` < 32*128 (cand:10995),
  `part[rt*4+32*8]` and `rcnt[rt<32]`, `outr[t*256 + rt*8 + j]` (cand:10735-10756).
- Thread/barrier accounting: block = (NW+1+NESC)*32 + NP_RRW*32 = 544, barrier 2 needs
  `NC + NP_RRW*32 = 384` arrivals, i.e. the 256 consumers (`bar.arrive 2`, cand:10776) plus the 128
  routing warps (`bar.sync 2`, cand:10598). Producer warp (8) and escape warps (9..12) are correctly
  not participants; routing warps are selected by `warp >= NW+1+NESC` (cand:10597), so the three
  sets are disjoint and no named-barrier count can be short. Barrier 1 (`NC`) is used only by
  consumers, which never reach the routing-warp branch.
- Cross-CTA router-tile protocol: per quarter, `atom.add.release` on `rcnt[rt]` (cand:10746); the
  CTA that sees `(old & 3) == 3` takes `fence.acq_rel` (cand:10748), reads the four `part` quarters
  with `__ldcg`, writes its tile of `outr` (cand:10753-10756), then, after `bar.sync 1, NC`
  (cand:10758), does `atom.add.acq_rel` on `rcnt+32` (cand:10765) and sets `np_rtop` if
  `(old & 31) == 31`. The routing warps of that single CTA observe the verdict through
  `bar.arrive/bar.sync 2` (a CTA-scope fence among the 384 participants, so tid-0's acquire
  propagates) and read the logits with `__ldcg` (L2, coherent with the other CTAs' stores). Exactly
  one CTA per launch is the finalizer, and it is the last of 32 releases, so all 32 tiles are
  complete before any top-8 is computed. No missed tile, no double routing.
- Replay safety of the counters: per launch `rcnt[rt] += 4` (all four quarters) and
  `rcnt[32] += 32` (one per tile), and both tests use `& 3` / `& 31`, so every replay fires exactly
  once. `rcnt` is `state["fused_cnt"] = torch.zeros(33)` (cand:12380), `part` is
  `state["fused_part"]` (8192 floats = 32*4*16*8, cand:12379) and every slot the finalizer reads
  (`i < M*8 <= 128`) was written this launch. No generation reset needed.
- PDL: the pre-`griddepcontrol.wait` prologue issues **weights only** (cand:10531-10539); the x TMA
  for the same pre-issued stages is issued after the wait (cand:10540-10543), as is the in-loop
  producer (cand:10574ff starts at `st = P`). `np_rr_g[tid] = 1 + rr_gpre[cta*32+tid]` (cand:10506)
  reads `weights["pre_expert_norm"]`, a prepare-time weight, not a producer output, so doing it
  before the wait is safe even though it precedes `__syncthreads()` (cand:10567) and the wait
  (cand:10568). The router stages come first in the ring (`NSTR = 4`, cand:10493; `P = min(pdl,
  min(NSTAGE, NSTR))`, cand:10500), and the escape warps hand router slots back (cand:10617-10622),
  so the ring cannot wedge on the four extra stages.
- Pooler epilogue `rr_xpart` writer (cand:10961-10996): the `R4 = 8`-lane group reduction is
  `__shfl_xor` over 8 lanes and only `lane & 7 == 0` stores; `base = tid - lane` is warp-uniform and
  `NC`-strided, and `R4*M` is 8-aligned, so a group never straddles the tail (no partial sums), and
  only fully valid 4-row segments are stored. `red`/`corr` are unchanged base code and the np2rr
  branch reuses the same indices, still guarded by `ok`.

Moe kernel
- `p.rr_xpart != nullptr` requires `p.M <= 16` (`TORCH_CHECK`, cand:8927) and the slots are
  `[token][cta]` with cta < 128 on both sides (cand:10995 vs cand:8616), so no OOB and no aliasing.
- rstd (cand:8601-8628): warps `lw < RW` with `t = lw + k*RW`, `k < TPW = ceil(16/RW)`, and every
  store is guarded by `t < p.M`; all 32 lanes join the butterfly (the guard is warp-uniform), and the
  summation order per token is fixed (4 loads, then a 16/8/4/2/1 tree), so the value is
  deterministic across lanes, tokens and replays. `S.frs[t]` is written before `route(p, S)`
  (cand:8629), whose first action is `CTA_SYNC()` (cand:5904), before any read of `frs` in the
  epilogues. The excluded warp (`RW = NW-1` when `FAST1_ON`) is exactly the `tid >= NT-32`
  weight-issue warp (cand:8457), which still calls `route()` and the barrier; excluding it can only
  cost bandwidth, never a token.
- `NP_RR_RS(q)` (cand:5767) reads `frs[S.ent[q] >> 3]`, `ent[q] = token*8 + slot`, token < M <= 16, so
  `frs[16]` is never indexed out of range. Every call site is inside `tk < cnt`
  (cand:6033/6440/6481/6515/6047-by-branch/6748/6789/6823/7335-7350/7636), and `ent` is filled for
  every `i < E = M*8` (cand:5969-5983), so no stale `ent`/`short` index is ever dereferenced.
- Scaling placement matches `reference.py`: reference `x = _rms(p) * (1+w)` before the w13 GEMM, so
  `h = rstd * (p@w13^T)`; the Moe multiplies both gate and up halves by `gsc*rstd` in the w13
  epilogue only (cand:6034, 7637) and leaves the w2 epilogue unscaled (cand:6047, 7659), which is
  exactly `silu(rstd*g) * (rstd*u)`; `rstd = rsqrt(sum/4096 + 1e-5)` matches `RMS_EPS`/the old
  `_route_split`.
- Ordering with the producer: `moe_fused` starts with an unconditional `griddepcontrol.wait`
  (cand:8443) before any read of `xm`/`topk_ids`/`wts`/`rr_xpart`, including the FAST1 warp's
  `topk_ids` read (cand:8466). So the sk2f -> Moe handoff (pooled x, ids, lids, wts, rr_xpart) is
  ordered; `rr_xpart` is written by ordinary stores before CTA exit, which the launch-dependents /
  exit rule releases to the dependent grid.
- Shared-memory sizing: `okc_smem_bytes` is `ceil(sizeof(Smem)/128)*128 + max(xa, xb)`
  (cand:8893ff), so the added `float frs[16]` (cand:5761) is included; the new `__shared__`
  statics in sk2 (`np_rr_g[32]`, `np_rtop`, `np_redr[8*16*8]`) are subtracted from the opt-in
  budget through `cudaFuncSetAttribute(..., optin - fa.sharedSizeBytes)` (cand:11068).

Routing semantics
- `np_rr_topk` / `np_rr_route_warp` (cand:10318-10419) reproduce the base's selection: score
  `sigmoid(logit * 0.1767766952966369)` (=`ROUTER_MULTIPLIER`), key `sc + bias` with a monotone
  order-preserving bit key, largest first, lowest expert id on ties (`__reduce_min_sync`), weights
  `s / (sum + 1e-15)` (=`ROUTE_EPS`), `lids = ((id - ls) & 255) < 32 ? ... : -1`. Top-8 tie order is
  not a correctness requirement anyway: `reference.check_routing` compares biased scores with
  `ROUTE_TOL = 5e-2` and only enforces distinct ids, the local-load floor and the keep rule, so a
  lowest-id tie-break is a valid top-8. `ids`/`wts` are written in descending-score slots, matching
  `torch.topk(sorted=True)`, and slot order is irrelevant to both `ref_back` and `check_routing`.
- Coverage: `t0 = warp - (NW+1+NESC)` in 0..3 and `dt = NP_RRW = 4`, so tokens 0..M-1 are written
  exactly once for M <= 16; `ids/lids/wts` are fresh `torch.empty((T,8))` per call and only slots
  `t < T` are read.

Python glue
- `xm = P[0]` (cand:14762-14766) is the bf16 [T,4096] buffer the fused kernel wrote; the fallback
  `sk2_rr_take() != 1` flips `rr` to False before `ids/lids/wts` are replaced, so the
  `_route_split` fallback unpacks `(pooled, logits) = P` correctly.
- `st["bias"]` is only mutated by the prepare-time calibration (`_calib_bias`, cand:13922) and
  restored with `copy_(bias0)` (cand:14066) exactly as in the base (base:13601/13780) - not part of
  the delta, and it does not reach the timed path.
- The tuner/self-check `_np_rr_check` compares rr-on vs rr-off through the real `_after_attention`
  at T=1,3,8,12,16 x ls 0/96, which covers the whole new arithmetic (fused pooler+router, routing
  warps, rstd, epilogue scaling) against the base path and disables the feature on any miss.

## Notes, explicitly not findings

1. Load-bearing filter (cand:12228). The fused dispatch is emitted only for the config named exactly
   `pooler` (R=32). `bfp_SK2_PICK[('pooler', 8)]` is `pooler8h_r72` (R=16, UPW=4, cand:12139), which
   would both fail the `UPW == 1` static_assert (cand:10495) and break the fixed 128-CTA layout
   (`rr_xpart`, `rcnt`, `np_rr_g`) if the `if name != "pooler"` filter were ever relaxed. As written
   the fused path can only use R=32, so no reachable failure - but this is a fragile coupling worth a
   comment if the configs are ever retuned.
2. `launch_sk2` takes the rr one-shot for any FUSE launch with `M <= 32` (cand:11081), while the
   feature is gated to T <= 16 (`_np_rr_use`) and the Moe to M <= 16 (`TORCH_CHECK`, cand:8927). For
   17..32 the fused kernel still works (MT=1 only up to tokr=16; tokr=32 is MT=2 and routes through
   `np_rr_topk` in the consumer path, cand:10779-10781) but the pooler pick for `pr` at 32 is `bfp`,
   not `bfpf`, so that combination is not reachable from this glue.
3. Precision choices that differ from the reference but are self-consistent and were measured:
   rstd is summed from the bf16-rounded pooled values (cand:10982-10984) rather than fp32, and the
   routing scores come from the 12-bit-lossless/BF16-hi+lo weights. Both are inside the judge's
   tolerances by construction (`ROUTE_TOL = 5e-2`, output/stream tolerances), and `_np_rr_check`
   would have disabled rr on a mismatch.

## Not covered

- Anything runtime: no compile, no GPU run, no `okc check`, so I cannot speak to the measured
  timings, to occupancy or to whether the `NP_RRW 4` variant wins under graph replay. Only
  correctness by reading.
- The base kernel's own pre-existing PDL/timing behaviour (e.g. the exact `launch_dependents` trigger
  point at cand:8698) was taken as given where the delta does not touch it.
