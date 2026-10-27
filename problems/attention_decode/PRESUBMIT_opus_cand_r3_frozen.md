# PRESUBMIT review (Opus): cand_r3_frozen.py

Job: 916f5b4ea1d14e69 (judge check, still QUEUED at 2026-10-24 10:01 CEST). Board file: cand_r2a_frozen.py (1.565x).
Lab A/B 2e0dda1dd5fd4c01 (1.718x) ran cand_r3a.py (SL v1 + TUNE_SL), not this file.
Verdict: NEEDS FIX (1 blocker). Scripts and logs: /tmp/r3rev/.

## Blocker (verified): shared-memory race between new-token store and cp.async zero-fill (sl_kernel, line 2158)

The K/V tile loop (lines 2103-2120) issues `cp.async` for every row of every tile. Rows `i >= ncached` get src-size 0,
which zero-fills them. That includes the new-token rows `[ncached, ntot)`. The owner warp of a new token then does

    asm volatile("cp.async.wait_group 0;\n" ::);          // waits for ITS OWN copies only
    if (nown) *(uint2*)(sm + nk*8192 + ... swz(ni & 31, ...)) = nw;   // line 2158
    __syncthreads();

The zero-fill for that same smem row comes from another warp: the issuer of tile nk, warp nk % 8. The owner's
`wait_group` does not order that warp's async write. So the zero-fill can land after the owner's store, and the
newest token's K and/or V become zero in smem. The global cache still gets the correct bytes. Attention then uses a
zero key (score 0) and a zero value for the newest token. This breaks "the block attends the same FP8 bytes it
stored", and the newest key is effectively dropped.

Evidence (local RTX 5070 Ti, sm_120; scripts in /tmp/r3rev):
- compute-sanitizer racecheck (`san.py`): 9 errors and 2 warnings. Every hazard is `STS.64` (verify +0x2690, decode
  +0x2210 = line 2158) against `LDGSTS` (lines 2117-2118). This includes full-window B2 ctx3000 L1/L8 n8, the scored
  geometry. memcheck and synccheck are clean.
- Probe (`probe*.py`): a copy of the kernel that counts, after the barrier, owner stores whose smem bytes != nw.
  It uses cold L2 and graph replays:
  - B32 ctx80000 L8 n8 (scored-like): 64 and 320 clobbered stores in 2000 and 3000 replays.
  - B32 ctx80000 L1 n8: 32 in 300 replays in one run, then 0 in 2000/3000/4000.
  - B16 ctx1500 L1 n4: 193 of 1500 replays clobbered.
  - B1 ctx1500 L1 n4: 2 of 1500 replays, each one FAILS the reference check (0.30 > 0.15).
  - Each event zeroes one request's whole newest K/V row (32 stores).
- Judge-like run through kernel_fn (`judgelike.py`: capture once; per replay fresh inputs, L2 flush, replay,
  reference.check_implementation). Shape `batch 16, ctx 1250, heads tp8, layer sliding, q_len 8, page 1, dist soft`
  routes to `sl/n4`, and the frozen heuristic picks n4 on the H200 too. Result: **116/150 replays FAIL** (median rel
  L2 0.198, max 0.343). The fixed copy: 0/150 (max 0.005).
- Worst case (`cand_r3_lostrace.py`, new-token rows always left zero): 0.26-0.65 on all 5 scored SL shapes (bound
  0.15). With dist soft the cached keys share a direction, so the newest key often carries much of the attention.
  That is why one lost row matters.

When it bites: the zero-fill completes with the issuer warp's other copies, after its page-table load(s) and data.
The owner's store comes after its own copies complete. So the race is close whenever the owner warp has as many or
fewer tile iterations than the issuer warp:
- Scored H200 geometries: d16/v16 at n4 (owner warp 0 and issuer warp 7 both loop twice, v16 tokens 1-7 vs warp 0's
  third iteration), d1/v1 at n16 and d32 at n8.
- Short contexts (< window) at n4/n8, which is where it fails massively: owners with fewer iterations than the issuer.

Locally the scored shapes collapse to n8 (99 KB opt-in smem, no 16-CTA clusters), and 0/200 judge-like replays
failed. I could not reproduce the H200's n4 full-window geometry here. The judge passed v1, which has the same race,
so on the H200 the scored rate is low or the errors stayed in bound. A reviewer rerun on held-out or nearby shapes,
or a compute-sanitizer run, can expose it.

Every r3 variant has it: r3/sl.cu, sl_v1.cu, sl_v2.cu, cand_r3a.py, cand_r3a_frozen_v1.py, cand_r3_frozen_{w16,m3,n6}.py,
and so all the 10_..14_ tournament files.

Fix (verified on /tmp/r3rev/cand_r3_fixB.py): don't issue cp.async for the new-token rows. Their owner is then their
only writer, and the existing `__syncthreads` orders its store before the MMAs.

```diff
       const bool ok = tk < nval;
       const size_t src = (size_t)(ok ? r : 0) * 128 + c8 * 16;
-      cp_async16(sb + k * 8192 + swz(tk, c8), p.kc + src, ok);
-      cp_async16(sb + k * 8192 + 4096 + swz(tk, c8), p.vc + src, ok);
+      if (ok || tk >= nval + L) {  // new-token rows [ncached, ntot): only their owner writes them (after its wait)
+        cp_async16(sb + k * 8192 + swz(tk, c8), p.kc + src, ok);
+        cp_async16(sb + k * 8192 + 4096 + swz(tk, c8), p.vc + src, ok);
+      }
```

Rows past ntot are still zero-filled, so masked V stays finite. Results for the fixed copy:
- racecheck: 0 hazards. Probe: 0 clobbers in all configs, including those above.
- harness_ad --set all --graph: ALL OK. Forced sweep: 552/552.
- sm_90a: 128/126/127 regs, no spills.
- Local graph-replay timing of the 6 sliding scored shapes: unchanged (ratio 0.999-1.000).

Changing the file changes the hash, so the fixed file needs its own judge check. A one-barrier alternative also works:
`wait_group 0; __syncthreads(); store; __syncthreads()`.

## Confirmed OK
- Hash proof: `dev/okc_hash.py 916f5b4ea1d14e69 cand_r3_frozen.py` -> MATCH (status=queued; content_hash is the
  payload's sha256). File mtime 08:28:59 < created_at 08:29:49. sha256 aef82b7a... = notes' 10_r3_v2_frozen.py.
- Diff vs cand_r2a_frozen.py: TUNE_SL=False flag, the SL block (_SL_CU, host, _sl_geom/_heuristic_sl/_run_sl/
  _sl_usable), 5 table entries (d1 n16, v1 n16, d16 n4, v16 n4, d32 n8; v32 stays hyb), _choice/_choice0 SL routing
  with fallback to _TABLE_OLD, _tune_sl (TUNE_SL only), and _init building SL at import. Full-layer routing is
  unchanged.
- Frozen: TUNE=False and TUNE_SL=False. LAB_SL is undefined, so `_lab_sl` (also undefined) is never called.
  _SL_TRUST is written only in _tune_sl. Import builds the extension and does nothing timed. _sl_geom runs
  cudaOccupancyMaxActiveClusters and cudaFuncSetAttribute once per shape key: a deterministic feasibility query,
  not timing.
- Rules: no PDL anywhere in the file. No weights in this problem. q is f16 after RMSNorm+RoPE, finer than E4M3. K/V
  e4m3->f16 is exact. P is f16. The cache stays FP8. Every window key is attended. Nothing is derived from data
  values on the host, and smem/grid come from shapes only (page-table capacity).
- Window/causal coverage (`sim_cover.py`): 13,416 cases (W 33/64/2048/4096; seq 0..W+40, 80000, 86000; L 1..8; NS
  1/2/4/8/16). Every query token attends exactly [max(0,p-W+1), p] once, every new token has exactly one owner CTA
  (inside its tiles), and per-CTA tiles <= the host's maxt.
- DSMEM gather/merge index math (`sim_merge.py`): every (row, rank, dim) is staged exactly once and merged by the
  right thread, for VER/NW 8,16 and NS 1..16 (NS=16 cannot run locally).
- Cluster lifetime: partials are written before arrive.release/wait.acquire. The remote reads finish (values
  stored locally) before arrive.relaxed, and the final cluster_wait comes before exit, so no peer-smem access
  after exit. The staging area does not overlap the part/plse that peers read. synccheck is clean.
- Clusters that don't all fit: no inter-cluster dependency. Locally B32/B64/B128 run in 4+ waves and pass.
- Page sizes 1/16/64, kv scale 1/64, q_len 1..8, short/edge contexts: forced-NS sweep (`sweep.py`) 552 cases, worst
  error 0.0064. Non-power-of-two pages and non-tp8 heads fail _sl_ok and use the old routes. TORCH_CHECK backs this up.
- FP8 fidelity (`fidelity.py`): new K/V bytes equal the reference's on all scored SL shapes. 1 byte differs by 1 ulp
  in 2 of 9 shapes (kv_scale 1/64, page 16), well inside the 8% bound. The notes' "bit-identical" is nearly true.
- Local suite on the frozen file: harness_ad --set all --graph: 39/39 PASS (eager + 2 fresh-input graph replays).
  The harness doesn't flush L2, so it misses the race. Use judgelike.py.
