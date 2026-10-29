# Review: MoE fixed-cost EG (`cand_eg.py` aff8cc55) vs base c1b (`cand_push_c1b.py` 832a2eae)

Reviewer: DeepSeek V4.1 Flash, extra correctness reviewer (read-only). No compiles, no GPU, no okc, no git writes.
Method: full read of the diff, of every barrier site in the WGS build, of the producer/consumer ring protocol, and of
the two preflight JSONs (`cand_eg.preflight.json`, `cand_push_c1b.preflight.json`) that are already on disk.
Everything below is **verified-by-reading** unless a line says CLAIMED.

## Verdict: CLEAN

No correctness defect found in the EG change. Barrier-8 and the re-counted barrier-2 bookkeeping are arithmetically
exact on every path I can construct (no-work CTA, empty gather range, empty stage range, `M=385` tail launch, one
expert holding all tokens, both `phases`, both producer warps). No change leaks into the TINY / TINY2 / MID /
fallback builds (SASS hashes identical to c1b, 8 of 10 kernels). The one real caveat is not correctness but
*expectation* (obs. 3) and *tool coverage* (obs. 2).

## 1. Hunks

`diff -u unitready/cand_push_c1b.py fixedcost/cand_eg.py`, 7 hunks. "WGS-only?" = all referencing code is inside
`#if OKC_WGS` (verified by preprocessor-nesting walk of the whole file).

| # | cand_eg.py lines | Change | WGS-only? |
|---|---|---|---|
| 1 | 2–3 | two header comment lines | n/a (comment) |
| 2 | 544–545 | new `WGS_JOIN_EG()` = `barrier.sync 2, NT+32` next to `WS_JOIN()` (`NTL`) | define is under `#if OKC_WS \|\| OKC_WGS` (539); **every use** is under `#if OKC_WGS` |
| 3 | 2941–2945 | `wgs_wproducer`: `WS_JOIN()` → 2 `static_assert`s + `barrier.sync 8, NTL` | yes (inside 2725) |
| 4 | 2979–2982 | `wgs_xproducer`: `+__threadfence_block()`, `+barrier.arrive 8, NTL`, `WS_JOIN()` → `WGS_JOIN_EG()` | yes (3483–3488 is the only caller) |
| 5 | 3052–3053 | `wgs_gather`: `+barrier.arrive 8, NTL` at the end of the `OKC_GATHB` branch | yes (3675–3693 is the only caller) |
| 6 | 3700 | kernel main: `WS_JOIN()` → `WGS_JOIN_EG()` | yes (3675) |
| 7 | 4442 | `load_inline` name `okc_moe_w4a16_c1b_…` → `…_eg_…` | host-side cache key only; no device code |

**Changes outside the WGS build: none.** Confirmed independently by the preflight: `moe_tiny`, `moe_tiny2`,
`moe_mid`, `moe_main_fallback` have `sass_hash` equal to c1b (`19cf26d2…`, `b0eeaef7…`, `ed1eb1c5…`, `f2b3703a…` /
`ec9cc303…`). Only `moe_main_wgs` moved: MEMBAR 113→114, BAR 61→63, instr 23568→23571, regs 96→96, spills 0→0.

The +3 instructions are exactly the intended +2 `BAR.ARV` + 1 `MEMBAR.CTA`; nothing else changed shape. Dispatch
itself (`MID_MAX_M = 16`, `MAIN_DEFINES`, `_main_defines`) is untouched, so "WGS iff M ≥ 17 **and** the PRMT scale
decode applies" still holds (line 4405, 4582–4585, 4677).

## 2. Barrier ledger (the core of the review)

Block is 576 threads = `NTL = NT + 64` with `NT = OKC_NW*32 = 512` (line 536–537; preflight reports `threads 576`).
Warp 16 (tid 512..543) = weight producer, warp 17 (tid 544..575) = x producer, tid 0..511 = consumers (3484–3488).
Both producers `return` from the kernel right after their function (3487), so they are outside every `CTA_SYNC`.

| id | count | sites (cand_eg.py) | arrivals |
|---|---|---|---|
| 1 `CTA_SYNC` | `NT`=512 | 3070, 3690, 3740, 3748 | consumers only |
| 2 | 544 (`NT+32`) | 3700 sync: 512 | 544 ✔ (+ 2982 sync: 32) |
| 3–6 | 128 | 3132, 3152, 3160, 3186 (`3+wg`, wg∈0..3) | one warpgroup |
| 7 | 544 (`NT+32`) | 3648 arrive: 512 | 544 ✔ (+ 2976 sync: 32) — unchanged |
| **8 (new)** | **576 (`NTL`)** | 3053 arrive: 512 · 2980 arrive: 32 · 2945 sync: 32 | **576 ✔** |

- All counts are multiples of 32, ≤ blockDim, and every participant of a given id uses the same count. `barrier.sync`
  (non-aligned) is used consistently with the pre-existing barrier-7 pattern, which is measured-working.
- **ID collisions: none.** Named ids in use are 1,2,3,4,5,6,7,8 (16 exist). `3+wg` saturates at 6. Note the
  *coincidence* worth knowing about: `S.bars[8]` (line 642, mbarrier 8 = x-ring full slot 2 by the `BW_F/BW_E/BX_F/BX_E`
  arithmetic at 2742, `WGS_NS`/`WGS_NX` at 2737–2743) is an mbarrier in smem, a different resource from hardware named
  barrier 8 — no aliasing.
- **Skipped-arrival audit.** `barrier.arrive 8` in `wgs_gather` (3053) sits *outside* the `qb` loop and *outside*
  the `if (q < q1)` guard, so it executes for CTAs whose `q0 == q1` (empty gather share) and for CTAs that write
  nothing. `route()` (769–887) has 4 `CTA_SYNC`s and **no** return, so all 512 consumers always reach 3648 and 3053.
  `wgs_gather` has exactly one call site (3693) and no conditional around it. `moe_fused` has no `__syncthreads()`
  (only `__syncwarp`), so the two producer warps can never be required at a full-id barrier.
- **Empty stage ranges.** `wgs_range` returns `g0 = g1 = 0` when `nj == 0` (3366), and `wgs_split(0,0)` returns 0
  (2937: `(g1 & 15) != 0` is false for `g1 == 0`). So a no-work CTA runs zero producer iterations, zero stages, and
  `wgs_flush` returns at 3127 before the `bar.sync 3+wg`. The producer never waits on an empty mbarrier it will not
  get: the `wgs_wait` for ring reuse is *inside* the stage loop (2959), so a zero-stage CTA cannot park there.
- **Ordering between the three barrier-8 sites is safe in both directions**: even if the x producer arrives first, the
  count needs the consumers' 512; even if consumers arrive first, it needs the producer warps' 64. So the weight
  producer is released only after *both* `wgs_ranges` and the end of this CTA's gather.
- **Barrier 2 (the join) is still complete.** The consumers (512, at 3700) and the x producer (32, at 2982) are the
  only participants and both are unconditional. Crucially the x producer still joins barrier 2 **after** `wgs_ranges`
  (2977 → 2982), so the consumers' and the x producer's later reads of `S.wgr` / `S.wcp` / `S.wcpB` / `S.wtot`
  (3319, 3324, 3368) remain ordered. I checked this explicitly because it is the one thing the re-count could have
  broken: it did not.
- **Early exits.** The only `return` before 3700 in `moe_fused` is the `tid >= NT` producer dispatch (3481, 3487).
  `OKC_WGSX & 8` (3294) is a dev knob, is 0 by default, returns from `wgs_seg` (not the kernel), and does not touch
  either new barrier site.

## 3. Memory ordering

- **WAR, weight ring vs the gather / consumers: none.** The weight ring is `ring + ws*UNIT_BYTES`, `ws < WGS_NS = 3`
  (2947–2965); the x ring starts at `ring + WGS_NS*UNIT_BYTES` (2984). `wgs_gather` writes only **global** `p.xA` and
  reads only `Smem` routing tables (`S.jrow`, `S.jC`, `S.ent`, `S.jS`); it never touches `xbuf`/the rings. The weight
  producer writes only the weight ring. Reuse of a weight slot is still gated by the unchanged empty mbarrier
  (`mbar_init` count NW at 3621; consumer release at 3240/3293; producer wait at 2959), so no slot can be refilled
  while a consumer reads it — EG changes *when the stream starts*, not *who may overwrite what*.
- **Nothing in barrier 8 releases ring smem.** Barrier 8 only unblocks the weight producer's warp; that warp's first
  smem write is a TMA into a slot whose empty-mbarrier phase says "free". So even an in-flight LDS at the arrive
  would be harmless.
- **x visibility for the consumers: intact.** The x ring is filled by the x producer's TMA, which still holds in this
  order: gather stores → `NP_GLOBAL_PROXY_FENCE()` 3069 → `CTA_SYNC()` 3070 → `red.release` xready 3076 → producer's
  `ld.acquire` 3004 + `NP_GLOBAL_PROXY_FENCE` 3010 → TMA read of `xA` 3013. EG did **not** move the x producer past
  the join (2982 keeps `WGS_JOIN_EG` after the gather), so this chain is byte-for-byte the c1b one.
- **Data the weight producer newly reads earlier.** It reads `S.jE` (2961) and `S.wgr` (2951). `S.jE` is written by
  `route()` on consumers, which fence with `__threadfence_block()` at 3647 before `bar.arrive 7` (3648); the consumers'
  own `barrier.arrive 8` at 3053 is later in their program order, so the barrier-8 release/acquire pair covers it.
  `S.wgr` is covered by the x producer's explicit `__threadfence_block()` at 2979 (the intended MEMBAR +1) plus the
  same arrive/sync pair. Consumers write nothing between 3647 and 3053 that the producer reads (3651–3655 and the
  gather are global writes only).
- **mbarrier initialisation vs the earlier start.** `mbar_init` at 3621 + `fence.mbarrier_init.release.cluster` 3629
  are on tid 0, before `CTA_SYNC()` 3690, which every consumer passes before its barrier-8 arrival. So the producer
  cannot touch an uninitialised mbarrier. Same chain as c1b, one barrier earlier.
- `__threadfence_block()` at 2979 is redundant given barrier release/acquire semantics (as the handoff says: belt and
  braces); it costs one MEMBAR and is the only fence delta.

## 4. Dependence on the routing

Barrier bookkeeping is routing-independent: counts come from `NT`/`NTL`, not from `nj`, `jC` or the expert histogram.
The routing only decides *ranges*:

- **many CTAs with empty gather share** (e.g. 136 rows over 132 CTAs, or the `M=385` → 384+1 tail launch where the
  second launch is M=1 on the WGS build): covered above — arrives are outside the loop, zero-stage producers do not
  wait.
- **`nj == 0` / empty ranges** (K7, 3366): zero stages, `wgs_flush` early-returns before any `bar.sync`.
- **one expert holding all 256 tokens (judge bs256 seed)**: only makes `jC[j]` large → more n-tiles per stage; the
  stage *count* per CTA and therefore the barrier arithmetic is unchanged.
- **`M > MMAX`** (512, 1000, 385): `kernel_fn` loops `for m0 in range(0, M, 384)` (4678); each launch is an
  independent CTA with fresh named-barrier state that always reaches exactly 576 arrivals, so no cross-launch
  barrier residue.

## 5. Observations (non-blocking; 0 blocking findings)

Each item is given in the required form (file:line + concrete failure). None of them is a defect in cand_eg.py as
shipped for the judge's define set.

**OBS-1 (compile-time guard is load-bearing, and it narrows the tuner).** `problems/moe_w4a16/fixedcost/cand_eg.py:2941`
`static_assert(OKC_WGSPR, …)` and `:2942` `static_assert(OKC_GATHB > 0, …)`: with `-DOKC_WGSPR=0` the x producer's
`barrier.arrive 8` (2980) is compiled out and the kernel-side `wgs_ranges` (3698) moves after the gather, so barrier 8
would get 544 of the 576 arrivals it waits for at 2945 and **every CTA would hang**; with `-DOKC_GATHB=0` the `#else`
branch at 3054 has no arrive at all, same hang. The asserts turn both into a build error, which is correct — but it
means any future tuning sweep over `OKC_WGSPR` / `OKC_GATHB` (they are `#ifndef`-guarded at 2779–2783) now fails to
build in the WGS TU. verified-by-reading of the preprocessor nesting; no such sweep exists in the tree today (grep).

**OBS-2 (the preflight's WAR gate cannot see these arrives — "war unchanged" is vacuous here).**
`dev/tools/preflight.py:175-176` (`is_arrive` matches only `SYNCS.ARRIVE`/`ARRIVE`) and `:156`/`:158`
(`barrier.arrive` → `BAR.ARV` is bucketed as `BAR`). So `inflight_at_arrive` / `lds_after_arrive` (both 3 / 64,
identical in cand and base) never inspect the two new `barrier.arrive` sites, nor the pre-existing `bar.arrive 7`
(3648). The failed mode this hides: a named-barrier arrive that releases a *ring slot* (mbarrier arrive semantics
written by hand) would pass the gate silently. For EG the conclusion is still safe (barrier 8 releases no ring slot —
§3), but the "war 3 = hard5's three sites, unchanged" evidence in HANDOFF.md §3 should not be read as "the new
arrives were analysed". verified-by-reading of the tool + of the SASS deltas (BAR 61→63 = the two `BAR.ARV`).

**OBS-3 (the size of the win is much smaller than the estimate; the first MMA is x-gated).** CLAIMED (derived from
HANDOFF.md §1's own MEASURED stamps, lines 16–19; I did not measure). `route_end + gather ≈ join` within 0.1–0.3 µs
at every WGS shape (bs16 1.9+2.1=4.0 vs 4.1; bs32 1.9+2.3=4.2 vs 4.4; bs128 2.6+3.0=5.6 vs 5.8; bs256 3.4+5.0=8.4
vs 8.7). Since `cand_eg.py:3053` is at the **end** of the whole gather loop (not after the first batch — see OBS-4),
the weight-issue point moves only by the window that the arrive skips: `NP_GLOBAL_PROXY_FENCE` (3069) + `CTA_SYNC`
(3070) + the tid-0 xready loop (3072–3079) + the join, i.e. the 0.1–0.3 µs above, **not** the 1–3 µs of §3. And at
bs16/32 the first weight lands at 8.7 vs x at 9.4, so the first MMA is x-gated and cannot move at all. Concrete
failure risk: an A/B that reads as noise (or a small loss from the extra DRAM burst during the gather) could still be
mistaken for a win if only the §3 estimate is used to decide; the okc check should be judged on the AB block, and a
null result is the expected outcome, not a surprise.

**OBS-4 (stale design note).** `problems/moe_w4a16/fixedcost/make_eg.py:6-9` still describes v1 ("as soon as this
CTA's consumers have ISSUED their x-gather loads (first GATHB batch)"), while the generated code arrives only after
the whole share is loaded and stored (`cand_eg.py:3051-3053`). HANDOFF.md §3 correctly says v2, so the risk is a
reviewer reasoning about a program point that does not exist (and about a WAR that v1 would have had). Doc-only.

## 6. Residual risk (loud, not silent)

The failure mode of a barrier miscount here is a hang (`BAR.SYNC` waiting for a count nobody reaches), not silent
corruption, so one `okc check`/smoke at an M ≥ 17 shape plus the timed shapes would expose it; it cannot hide behind
timing noise. My read says it will not fire: 32 + 32 + 512 = 576 = `NTL` and 512 + 32 = 544 = `NT + 32`, on every path
I could construct. The remaining thing reading cannot settle is whether the 0.1–0.3 µs window is worth the extra
DRAM burst during the gather (OBS-3) — that needs the A/B, not another review.
