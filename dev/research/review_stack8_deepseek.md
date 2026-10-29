# Review: `stack/cand_stack_rw8_o1c_tgfinpf.py` (extra correctness pass, DeepSeek V4.1 Flash)

**Verdict: CLEAN — no findings.**

Candidate `problems/decode_layer/stack/cand_stack_rw8_o1c_tgfinpf.py` (md5 0dbaf9eb) vs base
`problems/decode_layer/np2rr_v2b/cand_v2bw4.py` (md5 7e60888d). Read-only, static: full base→candidate
diff, then the three stacked changes read in isolation and against `reference.py`-equivalent math in-file.
No compiles, no GPU, no `okc`, no other reviews read. Findings format was `file:line` + one concrete
failure (race / wrong index / missing fence / OOB / deadlock / dtype); none met that bar.

## 1. `_boundary1` deleted at T<=8 (o-projection epilogue → routing warps)

- `o1sl[t][cta]` is exactly `[tt*gridDim.x + cta]` float4 (`stack/...:11441`), grid 256 (`N/R = 8192/32`,
  `bfp_SK2_CONFIGS['o8h_r88']` `R=32`), so `tt*256+cta` covers 2047 float4 = the `T*256*4` `torch.empty`
  (`stack/...:15269`). Consumer reads `o1sl + t*256 + rw*32 + lane` and `+ NP_RRW*32` (`10816-10818`)
  = CTA indices `rw*32+lane` and `+128`, 4 warps × 32 = 256, no overlap, no OOB. [read]
- epilogue sums: `sm = {Σa², Σa1²s², Σa1s·b1a, Σb1²a²}` over the CTA's 32 columns (`11416-11431`),
  `a` = the *bf16-rounded* stored projection output, so `sa`, `sss`, `ssa`, `saa` match `_boundary1`'s
  full-row sums up to summation order. `k1 = rsqrtf(ss1/8192 + 1e-5)`,
  `ss1 = sss + 2·inv·ssa + inv²·saa`, `inv = rsqrtf(sa/8192 + 1e-8)`, `k2 = k1·inv` (`10841-10848`, `np_o1w` at `10830`)
  — identical constants and formula to `_boundary1:13966ff` (`rsqrt(ssa/8192+1e-8)` for `n`,
  `rsqrt(Σs1²/8192+1e-5)` for the norm). s1 write `r = a1*s + b1*(a*inv)` (`10861-10871`) matches
  `_boundary1`'s `s1 = a1v*stv + b1v*n`. [read]
- `x2`: rows 0..7 s-part (zeros for `tt>=M`, `11431`), rows `8..8+M-1` a-part (`11428-11429`);
  `Mx = 8+M` is used consistently in the tensor map, `Mb`, `XU`, `PK = (Mx < TOKR)` and the
  `trow >= Mx → zrow` / `lane < Mx` escape guards (`10673-10676`, `11507-11514`), so the
  fused launch reads 8+M rows and never OOB (at M=8, `Mx=16=TOKR` → unpacked path, all rows written).
  [read]
- s1 coverage: 4 warps × 32 lanes, `s1t = (rw*32+lane)>>4 ∈ 0..7`, `s1c = cta*64 + (…&15)*4`
  (`10803-10809`) × 128 fused CTAs = 8192 columns of `s1`; only `t < M` stored. In bounds. [read]
- host arming is one-shot and consumed by the *o projection* launch only: `sk2_set_o1` (`15271`) →
  `dense()` takes the `pick == "bfp"` branch first (`dense()` before `_np2_v18_use`), `dense`→`_bfp_gemm`
  →`bfp__run_sk2` (single `ext.sk2` launch, choice `sk2` is required by `_np_o1_use:15117`). Launch-side
  guard is narrow: `!FUSE && sizeof(OutT)==2 && CL==1 && M<=8 && N/R==256` (`11547`), so no other sk2
  instance can steal the flags; `sk2_o1_take()` clears all ten pointers (`10501-10509`). `bfp__run_sk2`
  re-sets PDL per launch (`12837`, fused at `12857`), so the guard's PDL attributes follow `_pdl(T)`. [read]
- arming is *launcher-side host state* (`++g_o1_taken` inside `launch_sk2`), so it is graph-capture safe:
  the flags are baked into the captured launch args and `sk2_o1_take()` at capture time sees 2.
  Same convention as the base's `g_rr_taken`. [read]

## 2. rw8: router epilogue on the 4 routing warps at M<=8

- `static_assert(TOKS*8 == NP_RRW*32)` is only instantiated under `if constexpr (FUSE && MT == 1)`
  (`10799`, `10877`) → `TOKS = 16*MT = 16`, 128 == 128. (MT=2 / FUSE=false instantiations discard it, so
  the tokr=32 fused dispatch and the TOKR=8 o-projection instance still compile.) [read]
- `ri = tid - (NW+1+NESC)*32 ∈ 0..127` = (token 0..15, row 0..7); `part + ((rt*4+rq)*32*8) + ri`
  (`10892`) matches the consumer layout `pp = part + ((rt*4+rq)*32*8)` (`11083`) and the finalize
  `pr + {0,256,512,768} + i` (`10910-10911`); `part` is `32*4*32*8` (`12852`), max index
  `31*1024+768+63 < 32768`. [read]
- branch symmetry is exact: consumers `bar.arrive 5` (`11079`) ↔ routing `bar.sync 5` (`10880`), both
  `NC + NP_RRW*32 = 640`; consumers use `bar.arrive 2` ↔ routing `bar.sync 2` (`10928`) only in the
  `M > 8` arm, and the consumers' `bar.arrive 2` (`11124`) sits in the complementary `else` of the same
  `MT == 1 && M <= 8` test (`11078`) — so neither barrier 2 nor 3 ever has unmatched arrivals, and the
  routing warps' `bar.sync 3` (128, routing only) is never used elsewhere inside the kernel. [read]
- cross-CTA protocol copied from base: `atom.add.release` on `rcnt+rt` after a `bar.sync 3` that covers
  all 128 partial stores, `fence.acq_rel.gpu` on `(old&3)==3`, quarter-order sum, `atom.add.acq_rel` on
  `rcnt+32` with `(old&31)==31` — increments 4 per tile / 32 per launch, identical to the consumer path,
  so the never-re-zeroed `fused_cnt = zeros(33)` keeps wrapping at exactly the right period. [read]
- `np_rlast` is `__shared__` (`10706`), written by `ri==0` and read by all 128 routing threads after a
  `bar.sync 3` (`10904-10908`); `np_rtop` likewise after a `bar.sync 3` (`10923-10926`). No unbarriered
  shared read. [read]
- o1f router logit is `k1·(s-part row tok) + k2·(a-part row tok+8)` (`10884-10895`) = `router_w @ hh`
  exactly (x2_s `(1+w)a1s`, x2_a `(1+w)b1a` → `k1·x2_s + k2·x2_a = (1+w)·s1/rho5`). `np_redr` indices
  stay ≤ 447 with `tok < 8` in the o1f arm (buffer is `WSK*TOKS*8 = 512`, `10704`); the a-part lands in
  the second 8-row tile, which MT=1 does not otherwise use for tokens 8..15 — no aliasing. [read]

## 3. TG two-group order (UR) + FINPF, TINY MoE build

- `S.wsr` 8-entry layout is consistent at every use: producer `8799-8804`, `ur_unit` `7659-7664`,
  `ws_issue` `7666-7696`, compute-warp `skinny_ring_ws` `7441-7462`, `run_phase` `8539-8544`
  (`S.wsr + (PB ? 4 : 0)`), WSBL last-unit mapping `7608-7613`, helper `N = nA0+nA1+nB0+nB1`
  `7706-7713`. `#if OKC_UR` blocks are only reachable for `-DOKC_UR=1`, which is only in
  `MOE_TINY_DEFINES` (`9200`), so the WGS sections that also carry `#if OKC_UR` are dead code there. [read]
- credit: `doneA` is credited only for the CTA's own A segments, once per segment, with the
  `q == nA0-1` / `(q == nA-1 && nA1 > 0)` split — no double credit for `nA1 == 0`, no missed credit for
  `nA0 == 0`, and `ur_credit` maps CTA-local unit ranges to `njF + v/RB_A` like the base. `__threadfence()`
  + `__syncwarp()` precede the `atomicAdd`, and it runs in the single helper warp (warp-uniform `q`), so
  the `__syncwarp()` is safe. [read]
- `doneA` is zeroed at the end of each launch, after the `ctr`/`__threadfence` grid handshake and after
  every phase-A/B wait (`8879-8893`), so a graph replay starts from zeros; no reader of `doneA` exists
  after that barrier. [read]
- FAST1 pre-issue now targets group 0 (`nS1 = UR_J0(njob)*RB_A`, `8620-8621`; `nS = UR_J0(__popc(m))*RB_A`,
  `8675-8676`) which is bit-identical to `muldiv_g(nA0, ·)` over the same `nA0`, i.e. exactly the CTA's
  first units in the UR order. `static_assert(!SKDYN)` holds (`SKDYN` = 0 for `OKC_TINY`). [read]
- FINPF (`8860-8874`, `8963-8990`): the prefetch runs after `griddepcontrol.wait` (`8585`), after
  `route()` and after `WS_JOIN` (`8853`), reads only this CTA's `S.pos` (written by its own `route()`,
  `5986-5988`) and the launch input `p.topk_w`. `hasp = blockIdx.x < M*FSEGP`, `FSEGP == FSEG = HD/(NT*4)`,
  `tkp = itp/FSEGP`, `col = (itp%FSEG)*(NT*4) + tid*4` — same item the post-barrier block stores, and
  `it0 += gridDim.x` skips it in the loop, so nothing is processed twice. `qvp`/`wvp` are read only
  behind `qvp[s] >= 0`. [read]

## Notes (not findings)

1. **PDL trigger ordering.** The o projection executes `griddepcontrol.launch_dependents` *before* its
   epilogue (`11225` vs `11369ff`), and the fused kernel `griddepcontrol.wait`s at `10771` before reading
   `o1sl`/`x2`. This is exactly the base's shape: `_boundary1` (`13966ff`) also does
   `gdc_launch_dependents()` + `gdc_wait()` and then reads the o-projection output written after
   `11225`. Pre-existing, unchanged by this stack, and the base is a measured passing submission.
2. **Routing-warp outputs vs. the next kernel.** The routing warps write `ids/lids/wts` and return without
   synchronizing with the consumers' `launch_dependents`. Identical in base v2b (consumers `bar.arrive 2`
   without waiting, then trigger); the routing warps' work is far shorter than the pooler stages that
   follow, so this is the same base-tested pattern, not a new race introduced by rw8.
3. **o1 is near-, not bit-identical.** Deleting `_boundary1` changes rounding (split bf16 `x2` rows,
   k1/k2 factorization, per-CTA sum order). `_np_o1_check` (`15120-15198`) gates it against the
   `_boundary1` path at T = 1/2/3/5/8, `local_start` 0/96, stream scale 2/0.02/30: ids must match except
   near ties `<= 2e-3` (judge allows 5e-2), `out < 2e-2`, `s2 < 5e-3`, and any miss sets `o1_ok = False`
   → `_boundary1` path. It only runs when `_np_left(NP_CHECK_S) > 0` (`14672`); otherwise `o1_ok` stays
   False, so the unverified case is the slow path, never the O1 path.
4. Cosmetic only: the comment on `np_rlast` (`10706`) has the o1 comment appended mid-line.
