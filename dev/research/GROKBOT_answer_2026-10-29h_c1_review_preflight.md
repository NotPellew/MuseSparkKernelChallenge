# GROKBOT answer 2026-10-29h: c1 review + batch preflight (reply to 0549)

Scope: CPU-only reading of the files on the PC. No H200, no okc, no git, no local GPU runs. Labels: MEASURED = an existing
result file or judge profile, cited; ESTIMATED = arithmetic on MEASURED numbers; READ = established by reading source or SASS stats.

## TL;DR

| item | verdict |
|---|---|
| c1 correctness/legality (TG at bs<=4) | **PASS with nits** |
| c1 correctness of bs16 -> WGS | **PASS** (correct; same kernel hard4 already ran on the judge) |
| c1 promotion as-is | **FLAG (strong)**: the bs16 piece *is* hard4's routing, and hard4's judge bs16 fell to 1.845x vs 1.949-1.990x on every MID check. Recommend the ONE okc check be **c1b = hard5 + TG only (MID_MAX_M stays 16)**, or accept a likely ~-0.5 % net (ESTIMATED). |
| md5s (7 files) | all match |
| kimi-mp6 smoke/ab | **APPROVE** (nit: bit0 path is new code; gate lacks synccheck) |
| cand_mp6_alt | **APPROVE as preflight vehicle only**; it is not queued and should not be |
| opus-b256-l2r-seeds + vj_ab 1b5f45a7 | **APPROVE** (default path equivalent; byte-identity vs the immediately prior file not checkable without git) |
| opus-b256-finc | **APPROVE**; bit-identical claim holds by construction |
| opus-c1-gate | **APPROVE** (it's the right gate; add the bs16 judge caveat to the promotion decision) |
| box time | flag: kernelmap 90-min lines 0526/0531/0536 + 0544/0545 duplicates |

## (1) c1 = unitready/cand_push_c1.py 91fa031c vs rebase/cand_vj_hard5.py b5569bc7

### Diff (READ)
Only three host changes, plus CUDA changes that only take effect under `OKC_UR`:
- `OKC_UR` defaults to 0 (l.544-546). Every CUDA hunk is `#if OKC_UR` new / `#else` hard5 verbatim / `#endif`.
- `TINY_DEFINES += ("-DOKC_UR=1",)` (l.4396). This is the only build with UR=1.
- `MID_MAX_M = 15` (l.4403; was 16).
- Extension name `okc_moe_w4a16_c1_`.
- Preflight json (05:23, newer than the c1 file): the TINY SASS hash 19cf26d2 equals cand_ur_tg's. TINY2/MID/WGS/fallback hashes equal hard5's. 0 spills on the new code (the fallback's 4/4 spills are hard5's too).

### (a) bs16 -> WGS

**Build selection in `kernel_fn` (l.4647-4670) (READ)**
- M 1-4 → TINY (TG).
- M 5-8 → TINY2 (unchanged).
- M 9-15 → MID (unchanged).
- M=16 → `_main_defines(sfx)`. This is WGS when `state["sfx"]` holds PRMT (l.4615-4616, `_scales_prmt_exact` l.4385). Otherwise it is the mma.sync fallback.
- M 17-384 → main (unchanged).
- M=385 → main, chunked by MMAX=384 (l.4632). The second chunk is one token on the same WGS build, which is unchanged from hard5.

So within bs 9..16 and the nearby shapes, only M=16 changes.

**Correctness (READ): PASS**
- WGS sizes its buffers by MMAX/EMAX/JMAX (l.591, l.4637-4644), not by M.
- Every job at M=16 is skinny (cnt ≤ SK_T=8) or a single fat chunk (cnt ≤ 16 < FT_T=64). Those per-expert job shapes are a subset of what M=17 already produces on hard5.
- `OKC_BIGM` gives `moe_fused<false>` at both 16 and 17.
- The stream-K fixup counters, `doneAs` and `xready` are zeroed in-kernel after the grid barrier (l.3742-3746).
- The soak has covered guard M 16 and 17 since `0024-moe-hard-soak` ("Every guard M in {1,4,5,8,9,16,17,32,33,64,65,128,256,257,384,385}", rebase/NOTES.md:209). M=16-on-WGS itself also passed `0198-moe-h4-gate` (SOAK_ALL_OK, synccheck 0; rebase/HANDOFF.md:7).

**Nit 1.** With non-PRMT-exact weights, M=16 now falls to the mma.sync fallback (255 regs, 4/4 spills) instead of MID. The scored weights take the WGS path, and the c1 smoke and A/B used them. This is correctness-neutral and only touches perf on unscored weights.

**Cliff / perf: this is the real issue (MEASURED, judge profiles `rebase/profiles/*.json`)**

| judge check | bs16 build | bs16 speedup | bs16 median µs |
|---|---|---:|---:|
| base 8d31dd9e | MID | 1.990 | 94.26 |
| hard2 37b6ba05 | MID | 1.949 | 98.78 |
| hard3 56a1e76b | MID | 1.958 | 96.22 |
| **hard4 1a097aaf** | **WGS (MID_MAX_M 15)** | **1.845** | **105.81** |
| hard5 5c409ff9 | MID | 1.960 | 99.82 |
| hard5 cb5a6871 | MID | 1.963 | 96.57 |

- The judge has measured M=16 on WGS once, in hard4. That run is 5.3 % below the worst of five MID checks (1.845 vs 1.949).
- In both cases the dev box said the opposite: `0194` 0.9767, `0198` 0.9715 REAL WIN (rebase/HANDOFF.md:5-11). c1's 0534 bs16 0.9794 is the third box win for the same dispatch.
- rebase/HANDOFF.md:5 already concluded: "The routed shape is the regression ... Do not spend another check on this file." The sign flip was attributed to box driver 580.173.02 vs judge 580.159.03 (rebase/HANDOFF.md:7). I have no further evidence for the cause.
- ESTIMATED c1 at the judge: the bs16 ratio repeats at 1.845/1.958 = 0.942, which is −1.0 % on a 6-shape geomean. bs1 TG transfers at box 0.9737, which is +0.45 % geomean. **Net ≈ −0.5 %.**
- For comparison, judge bs1 already varies 3.017-3.114 across the six checks (≈3 %), so the bs1 win alone sits inside judge noise.
- No new cliff at M=15/17: both keep their hard5 builds. There is still no MEASURED M=15 vs M=16 continuity point on the box. This does not matter for scoring, because only bs 1/8/16/32/128/256 are timed.

**Recommendation**
- Spend the ONE check on **c1b = hard5 + TG-in-TINY only** (make_c1.py without the MID_MAX_M edit; TINY SASS unchanged).
- Or, if c1 is checked as-is, judge it per shape: bs16 must land inside 1.95-1.99 to count. Otherwise it is hard4 again.
- Even c1b is ESTIMATED at about +0.45 %, inside the 2 % judge band, so expect NEUTRAL.

### (b) TG at bs<=4: ordering, legality

**Readiness counters: release/acquire pairing (READ)**
- *Producer*:
  - The single helper warp does every epilogue in q order (`ws_helper`, l.2583-2660). When q reaches the last unit of A(G0), or the last unit of A(G1), the warp runs: all lanes `st` inter → `__threadfence()` → `__syncwarp()` → lane 0 `ur_credit` → relaxed `atomicAdd(p.doneA+jj, b-a)` (l.2645-2655, l.2567-2575).
  - This is the hard5 pattern unchanged (hard5 credited once at `q == nA-1`). The fence is cumulative through `bar.warp.sync`, so the other lanes' stores are ordered before lane 0's add.
- *Consumer*:
  - lane 0 `ld_acquire(p.doneA+j) < RB_A` spin → `__syncwarp()` → `load_x_regs<PB>` (l.2373, l.2384). This is a generic-proxy read of `p.inter`.
  - **There is no async-proxy (TMA) read of producer data**: `ws_issue`'s `cp.async.bulk` only reads the weights, which are constant per call. So no `fence.proxy.async` is needed for the new handoff.
  - hard5's own fences (`FENCE.VIEW.ASYNC` 2, `MEMBAR` 7 in TINY) are unchanged in count.
- *Credit totals*:
  - `wsr[0..7]` (l.3649-3654) split A into G0 = jobs [0, J0) and G1 = [J0, J), with J0 = ceil(J/2) (l.543), and split B the same way. Each split is an exact `muldiv_g` partition across CTAs.
  - So each job gets exactly RB_A credits, the same as hard5, and the `< RB_A` spin terminates.
  - Edge cases: nA0 = 0 goes to the G1 branch. J = 1 gives G1 empty, which is hard5's order.
  - The preissue bound `UR_J0(...)*RB_A` (l.3501, l.3556) uses the same `muldiv_g` as `wsr[0..1]`, so the preissued units are this CTA's first G0 units, matching `ur_unit` (l.2539).

**WAR / fence-pair analyzer (MEASURED, preflight)**
- There is no standalone fence-pair script in `dev/`. The analyzer is `dev/tools/preflight.py` `inflight_at_arrive` (l.250ff, the 0393 fence-stress WAR check).
- c1 TINY `lds_after_arrive` 3 = hard5. `inflight_at_arrive` is **2 vs hard5's 9**: lower, so no new WAR.
- I did not re-run it, because the existing c1 json postdates the file and a re-run would rewrite a json I may not touch.

**Counter reset across graph replays (READ)**
- `doneA[0..JMAX)` and the pool counters are zeroed in-kernel by every CTA's share after the final grid barrier (l.3738-3746).
- TG adds no new counter, and the barrier generation flips via `S.gen` as in hard5. Replay-safe, as 0533 smoke and the 0519 multi-replay A/B showed.

**Deadlock freedom (READ)**
- Phase A units never wait, and every CTA runs all of its A units (G0 then G1) before any B unit.
- B(G0) needs only the G0 credits, which every CTA issues before starting A(G1). Within a CTA the helper's credit doesn't depend on B.
- So the wait graph is acyclic, provided all CTAs are co-resident. Co-residency is guaranteed: cooperative launch at l.3989, with a hard `TORCH_CHECK` on launch failure (l.3997) and `okc_set_coop(1)` (l.4441). Occupancy "coop=1, one block per SM" was measured in 0024.

**Legality (READ)**
- `kernel_fn` has no `.item`, `.cpu`, `synchronize`, `tolist` or print. `prepare` is hard5's apart from the extension name, and its `torch.cuda.synchronize()` was already in hard5.
- All builds are compiled in `prepare` (no timed JIT). Graph-capturable as before, and it was captured in the 0534 A/B.

**Determinism (Nit 2)**
- Output is not bitwise-stable run-to-run on the small builds. This was already true of hard5: the block-0 class in 0024, bs1 1608/4000 mismatched, all at rel L2 ~2.5e-3 within check (rebase/NOTES.md:209).
- TG changes the float-atomic order, giving max abs diff ≤ 2e-3 vs hard5 (unitready/HANDOFF.md). There is no new class.
- The gate's soak should confirm the bs1 class stays in block 0 and `ref_ok` holds.

**Nit 3.** The comment at l.4403 cites "0514 bs16 0.9878". It should also mention the hard4 judge result, so nobody re-learns this.

**c1 verdict**
- Correctness and legality: **PASS with nits** (nits 1-3).
- Promotion as-is: **FLAG**. Prefer checking c1b, which is TG-only.

## (2) Batch preflight

All md5s match: c1 91fa031c, mp6 dc43d263, mp6_alt 3a90c894, l2r 9a8639b1, finc a65f927c, vj_ab 1b5f45a7, hard5 b5569bc7. Every preflight json is newer than its candidate, and every verdict is PASS.

- **kimi-mp6 (0537 smoke 20m s / 0538 ab 20m x): APPROVE.**
  - Diff vs hard5 is 3 hunks. The `red` pointer goes through `S.xbuf_ptr` under `OKC_WGSDFIN&1`; that is the same address, since `S.xbuf_ptr = xbuf` (l.3470).
  - `MP6_DEFINES = MAIN_DEFINES + -DOKC_WGSDFIN=3` is added to prepare's module list when PRMT holds.
  - Dispatch is `elif 17 <= M <= 64 and sfx` after the MID check, so it is on-target and only the WGS M=17..64 range is affected. Its 5 standard builds are device-identical to hard5's (`identical_device_code: true`).
  - Nit: the DFIN bit0 (phase-A designated finisher) path is newly enabled. hard5 defaults to `OKC_WGSDFIN 2` (l.2644), so bit0 has never been soaked on the box or run on the judge. The smoke covers gate_m385 and soak_change, but has no synccheck or memcheck. Add both before any promotion.
  - Not stacked on c1, so on mp6 M=16 stays MID.
- **cand_mp6_alt: APPROVE as preflight vehicle.** It applies DFIN=3 to every WGS call. Its WGS SASS is 96 regs with 0 spills. It is not queued, which is correct.
- **opus-b256-l2r-seeds (0539, 30m x): APPROVE.**
  - L2R is a cache-hint-only change (EVICT_LAST when the next job is the same expert), so the output is unaffected.
  - The `dep` term relies on `p.zero == 0`, the existing np2w pattern.
  - `find_split_seeds.py` is bounded at ≤ 5000 seeds per bs.
  - vj_ab: with `AB_SEEDS`/`AB_SEED_BASE` unset, `_moe_seed_plan` returns `(bsN, bs, dist, 4242+bs)` in scored order with `seeded=False`. That means no AB_SEED prints and no `_meta.seeds`. `one()` then calls `generate_input(bs, "ep8", seed=4242+bs, dist)`, the same call as the old bytecode (`__pycache__/vj_ab.cpython-314.pyc`, source 17052 B from 2026-10-28 11:50 CET).
  - Caveat: that pyc predates other edits (A/B prepare order), so I can confirm **semantic** equivalence of the default path, not byte-identity vs the immediately prior file. That would need git, which I was told not to use.
  - 30 m exceeds the queue header's "≤ 20 min" guidance.
- **opus-b256-finc (0540-0542): APPROVE.**
  - Pass 1 caches the first two *valid* routes (`kq` increments only inside `qv[sl] >= 0`). Pass 2 consumes them in the same order (`kr` under the same guard), and `ybuf` is not written between the passes.
  - So the reused float4s are the same values in the same FMA order: bit-identical holds by construction. The 0541 smoke should still diff outputs bitwise against hard5.
  - WGS is 96 regs with 0 spills. It affects every WGS shape, not only bs256.
- **opus-c1-gate (0543, 30m x): APPROVE.** It runs soak_change incl. M=385, the M=385 empty tail, and synccheck plus memcheck on the bs 1/8/16 builds (unitready/jobs.sh:24-31). Nothing in the batch calls okc or submits (grep of jobs.sh, run_mp6_*.sh, bs256/*.py).
- **Box time flag.**
  - Every 0549 job is 20-30 m; the queue header asks for ≤ 20 m per job.
  - Bigger cost: 5 kernelmap lines are queued (0526/0531/0536 at 90 m, 0544/0545 at 30 m). That is up to 5.5 h if none were deduplicated. 0549 (l.9) cancels 0536 but requeues it last. Keep one 90 m kernelmap at most.
