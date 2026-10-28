# EFFICIENCY review — `problems/moe_w4a16/rebase/cand_vj_hard2.py`

Reviewer: DeepSeek (efficiency lane). Date 2026-10-28. File md5 `4fdf3674fbad4ac4ddcbd160d08cc110`
(frozen, unmodified by this review). Judge check `37b6ba05f30f4ce0` 2.2984× [2.264, 2.333],
score_us 5851.36, prepare 164.155 s; base reproduction `8d31dd9e37164978` 2.3283×, prepare 165.658 s.

Read for this review: `rebase/NOTES.md` review guide, `rebase/HANDOFF.md`, `dev/kb/moe_w4a16.md`,
`dev/kb/infra.md` §"A/B protocol", the full `diff -u cand_vj_base.py cand_vj_hard2.py` (427 lines),
the kernel bodies around all six fence sites, the launch path, `kernel_fn`, `prepare`, and the paired
A/B JSON `rebase/ab_hard2.json` (job `0115-ab-moe-h2`, which landed on disk after this review began).

**Bottom line.** The hardening's cost is now **measured, not modelled**: the paired A/B puts it at
**1.11 %** of the geometric-mean score (B/A 1.0112, 95 % CI [1.0096, 1.0128], A/A ±0.29 % —
a REAL LOSS), and **most of it sits on the two 8-warp skinny builds**: bs1 +3.3 %, bs8 +2.5 %,
bs16 +0.7 %, bs32 −0.2 %, bs128 +0.0 %, bs256 +0.6 %. Cooperative launch is bounded at ≤0.2 µs flat,
so the fence drain accounts for essentially all of the bs1/bs8 cost (~50 ns per weight stage at bs1,
28 ns at bs8, against ~10 ns on MID and ~8 ns on MAIN). Both are required by the PTX contract and the unconditional
grid barrier, so **there is no recoverable speed inside the hardening** — what is left is at most
0.2 % (pool-dry tail). The judge's −1.29 % vs base agrees with the paired 1.11 % within the two runs'
noise, so **the freeze is not hiding a regression**.

The two things worth doing are outside the hardening: **one scored question at bs16** (MID pays a
split re-stream at exactly that shape; MAIN is already compiled, so it is a one-line lab candidate)
and **a 3× prepare cut** (parallel compilation; the only prepare-side way a final rerun can fail).

---

## 0. The paired A/B, now on disk

Job `0115-ab-moe-h2`, 2026-10-28 01:01:30 UTC, rc 0: five blocks × 24 reps, A = `cand_vj_base.py`,
B = `cand_vj_hard2.py`, both prepared in one process on the same weights, both fed the judge's own
inputs (`reference.generate_input(bs, "ep8", seed=4242+bs, dist="normal")`), CUDA-graph replays timed
with paired events and overhead subtracted, A/B order alternating per block, and a shared A/A control
copy. Correctness checked on all six shapes. `dev/tools/abstat.py` on the JSON:

| bs | build | B/A | 95 % CI | verdict | Δ µs at judge scale | stages/CTA | per stage |
|---:|---|---:|---|---|---:|---:|---:|
| 1 | TINY | 1.0326 | [1.0260, 1.0393] | REAL LOSS | +0.86 | 17.5 | 49 ns |
| 8 | TINY2 | 1.0245 | [1.0210, 1.0281] | REAL LOSS | +1.60 | 58.2 | 27.6 ns |
| 16 | MID | 1.0068 | [1.0035, 1.0100] | REAL LOSS | +0.67 | 64.0 | 10.5 ns |
| 32 | MAIN | 0.9977 | [0.9951, 1.0002] | NOISE | −0.29 | 81.5 | ~0 |
| 128 | MAIN | 1.0004 | [0.9973, 1.0035] | NOISE | +0.07 | 139.6 | ~0 |
| 256 | MAIN | 1.0057 | [1.0043, 1.0071] | REAL LOSS | +1.24 | 157.1 | 7.9 ns |

**geomean B/A 1.0112, 95 % CI [1.0096, 1.0128], A/A band ±0.29 % (A/A geo 0.9989).**

Read this way it is a clean result: the cost is a **per-stage drain on the small builds**, 49 ns at
bs1, 28 ns at bs8, ~10 ns at bs16 and bs256, and unresolvable at bs32/bs128. It is *not* the
byte-proportional tax a naive fence model predicts (that would have been ~1.2-1.4 % at every shape,
largest in µs at bs256) — the big builds hide the drain almost completely, which is exactly what you
expect from a 4-warpgroup WGS pipeline with 3 slots in flight versus an 8-warp skinny build.

Absolute µs use the dev box's clocks, so the "Δ µs at judge scale" column rescales each ratio by the
judge's scored time; the dev box is −14 % to +14 % off the judge per shape (bs16 84.8 vs 94.3 µs) but
the ratios are paired and are the number that matters.

---

## 1. What each hardening item costs, by shape

### 1.1 The measurement that makes the fence countable

A fence executes **once per weight stage per warp-lane**, and a stage is one 36,864 B slot
(32 KiB codes + 4 KiB scales) = one 16-output-row unit × all 4096 k. So the fence count is set by
**bytes streamed, not by M**:

| quantity | value |
|---|---|
| bytes per touched expert (w13 + w2, codes + scales) | **28.31 MB** |
| stages per touched expert (28.31 MB / 36,864 B) | **768** |

That 28.31 MB is not just arithmetic: an ncu profile of this same kernel on the H200
(`h200/results/dev_20261028/spec/`, `void moe_fused<(bool)0>`, grid 132, ep8, graph mode) shows
**28.3-28.5 MB of DRAM reads per expert-pass**, at **70-76 % of the 4.8 TB/s DRAM peak**
(bs8 170 MB / 51.0 µs / 70.3 %, bs16 396 MB / 111.5 µs / 74.2 %, bs32 542 MB / 148.4 µs / 76.4 %).
So the kernel is DRAM-bound at ~0.7 of peak, the per-expert byte count is confirmed by hardware
counters, and time ≈ bytes / 3.5 TB/s. One caveat: that profile used a different routing draw
(6/14/19 expert-passes at bs8/16/32 where the judge's inputs touch 10/9/14 experts), so I use it only
for the byte size and the utilisation, not for per-shape pass counts.

Touched-local-expert counts with the judge's own distribution and the as-dispatched pass counts:

| bs | local slots | touched experts | bytes, one pass | build | passes as dispatched | MB as dispatched | stages/CTA | implied TB/s |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 3 | 3 | 84.9 | TINY | 3 | 84.9 | 17.5 | 3.2 |
| 8 | 17 | 10 | 283.1 | TINY2 | 10 | 283.1 | 58.2 | 4.3 |
| 16 | 36 | 9 | 254.8 | MID | **11** | **311.4** | **64.0** | **3.15** |
| 32 | 42 | 14 | 396.4 | MAIN | 14 | 396.4 | 81.5 | 3.1 |
| 128 | 200 | 24 | 679.5 | MAIN | 24 | 679.5 | 139.6 | 3.7 |
| 256 | 424 | 27 | 764.4 | MAIN | 27 | 764.4 | 157.1 | 3.5 |

**The bs16 correction matters.** The MID build (`OKC_SPLIT=1`) *re-streams* an expert whose job
exceeds `SK_T = 8` tokens (line 766: "a split expert re-streams its weights"). bs16's per-expert
histogram is **[16, 10**, 3, 2, 1×5] — two experts above 8, so 11 passes for 9 experts, +22 % bytes.
At bs8 the max is 4 and at bs32 the max is 8, so no other scored shape pays it (and the same script
shows why the band must stay closed at large M: under SPLIT, bs128 would stream 1047 MB and bs256
1897 MB). Effective bandwidth at bs16 is therefore 3.15 TB/s, in line with MAIN's 3.1 TB/s at bs32 —
bs16 is **not** 40 % off its bandwidth trend, it is a 9-expert shape with two re-streamed experts.

### 1.2 Fence cost, by shape

`fence.proxy.async.shared::cta` is one warp-instruction per stage; its cost is the drain of that
lane's outstanding generic shared ops, which the following `CTA_SYNC` / `__syncwarp` exposes. The
measured column in §0 is the authority; here is the model it replaces, and why the two differ:

| bs | stages/CTA | fence @15 cyc | @30 cyc | @60 cyc | @30 cyc as % | **measured (A/B)** |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17.5 | 0.15 µs | 0.29 µs | 0.59 µs | 1.1 % | **0.86 µs / 3.3 %** |
| 8 | 58.2 | 0.49 | 0.98 | 1.96 | 1.5 % | **1.60 / 2.5 %** |
| 16 | 64.0 | 0.53 | 1.07 | 2.13 | 1.1 % | **0.67 / 0.7 %** |
| 32 | 81.5 | 0.69 | 1.37 | 2.75 | 1.1 % | **−0.29 / −0.2 %** |
| 128 | 139.6 | 1.18 | 2.35 | 4.71 | 1.3 % | **0.07 / 0.0 %** |
| 256 | 157.1 | 1.32 | 2.65 | 5.29 | 1.2 % | **1.24 / 0.6 %** |

The model assumed the drain is exposed once per stage on every build. It is not: **the drain is
absorbed on the WGS builds and exposed on the skinny ones.** Per-stage exposure is 49 ns at bs1,
28 ns at bs8, 11 ns at bs16, ~8 ns at bs256 and unresolvable at bs32/128, i.e. the 8-warp TINY/TINY2
builds pay 3-5× more per stage than the 16-warp / 4-warpgroup builds. That is the single most
actionable fact in this review (§3 item 1).

**Is any fence on a path without a TMA refill?** Essentially no. `refill(sl)` (line 1084) claims the
next unit from the dynamic pool (`atomicAdd(pctr,1)`) and issues `ring_issue` whenever a unit is
available; the "no refill" branch only fires when the pool is **dry**, at the tail of a phase: at most
`OKC_NS = 3` iterations per CTA per phase, i.e. 3 of 17.5 stages at bs1 (17 %) down to 3 of 157 at
bs256 (2 %). Bounded recoverable gain: **≤0.2 % at bs1-16, ≤0.05 % at bs128/256**, and collecting it
needs the per-lane fence reordered behind a lane-0 pool claim in six places — a sync-protocol change
for a fifth of a percent. Not worth it; do not reopen the freeze for this.

**Can the fence be made cheaper while staying safe?** Not removed, but its *placement* is the one
thing with measured headroom. The consumers read codes and scales out of the TMA slot with *generic*
`LDS` and dequantize into registers (`cwn`/`scn` at lines 3024-3037, same pattern in the skinny and fat
loops); wgmma then reads register operands. Generic shared reads feeding an async-proxy overwrite is
exactly the case PTX requires `fence.proxy.async.shared::cta` for. Removing the LDS (B-operand
straight from shared) would remove the fence, but that is a redesign of the feed, not a review item.
What *is* possible is issuing the fence as soon as the last consumer LDS retires and letting the
drain overlap the unit's epilogue, instead of immediately before the refill. On the big builds the
drain already hides (~8-11 ns/stage); on the skinny builds it does not (28-49 ns), so that is where
the ~0.9 points sit.

The fence set is also minimal: site `2363` (the non-`WSB` empty arrive) is the `#else` of `OKC_WSB`
and is compiled into none of the four scored builds — tiny/tiny2/mid take the `WSB` side, main runs
the WGS feed — so five of the six fences are live code and none is redundant.

### 1.3 Cooperative launch

`cudaLaunchAttributeCooperative` is applied to **every** launch of both templates. That is necessary,
not lazy: the grid barrier at lines 3509-3517 (`atomicAdd(p.ctr…)` then `while (ld_acquire(bc) <
gridDim.x)`) is in the shared kernel body with **no `#if OKC_WGS`/`OKC_TINY` guard**, so every build
at every M spins on `gridDim.x` CTAs and needs co-residency. A per-shape gating of the attribute is
therefore impossible.

Cost: **≤0.2 µs per launch** — the H200 paired measurement of the same attribute on the wsk kernel
(`M-COOP` row: bs128 +0.15/+0.21 µs, bs256 −0.00/+0.02 µs, bitwise-equal output). As a fraction:
0.8 % at bs1, 0.3 % at bs8, 0.2 % at bs16/32, ≤0.1 % at bs128/256 — **≤0.3 points of the measured
1.11 %**, and possibly less under graph replay, where the attribute is baked into the graph node. The
queued hunk job (`cand_vj_h_coop.py`) settles that; it does not change any conclusion here.

### 1.4 Occupancy refusal and nearby guards (prepare only)

Both are prepare-only; the timed path touches them once, at capture
(`if M in state.get("fallback_ms", ())`, `kernel_fn:4635`), and never during a replay.

`_require_occupancy`: 4 `okc_occ()` calls, each two `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
+ two `cudaDeviceGetAttribute`. Microseconds.

`_nearby_guards`: 17 eager shapes + 3 replay-spread captures. I measured the expensive half directly
(`dev/research/moe_hard2_lab/guard_cost.py`, local GPU): the eager reference is **0.283 TFLOP**
(2,809 local token-slots × 100.66 MFLOP), and it runs in **0.39 s** — i.e. **725 GFLOPS**, ≈1.6 % of
this GPU's fp32 rate. The guard is **launch-bound** (≈1,000 thin `[n≤70,4096]×[4096,8192]` GEMMs
plus a 6.4 GB fp32 dequant cache), not FLOP-bound, so it does not grow with M and cannot blow the
budget. Cross-check from the H200 itself: job `0049` ran `hard.py` (guards + occupancy + packing +
3 replay captures) with a **warm extension cache at `prepare_s = 0.930`** ⇒ the whole non-compile
part of prepare is **≤0.93 s**. The guards are **≤0.6 % of prepare and 0 % of the score**.

The 6.4 GB fp32 dequant cache is the only footprint worth naming: peak VRAM during prepare is
~11 GB of 141 GB (weights 0.8 + state `w` 3.6 + cache 6.4). Not a risk on the judge.

### 1.5 The K1 barrier

`barrier.sync 2, NTL` vs `bar.sync 2, NTL`: both are one `BAR.SYNC` on the same barrier with the same
arrival count; the non-aligned form only drops the whole-warp convergence assumption, which is exactly
what makes the two-PC arrival legal (`cand_vj_hard.py` synccheck: 11,744 errors → `cand_vj_hard2.py`:
0). Indistinguishable at these sizes, and bs32/bs128 (the shapes where the barrier fires most often)
show no measurable cost in §0. **0.**

### 1.6 Sum, and the cross-check against the judge

| bs | measured A/B | coop (upper bound) | fence residual |
|---:|---:|---:|---:|
| 1 | 3.3 % | ≤0.8 % | ≈2.5 % |
| 8 | 2.5 % | ≤0.3 % | ≈2.2 % |
| 16 | 0.7 % | ≤0.2 % | ≈0.5 % |
| 32 | −0.2 % | ≤0.2 % | not resolvable |
| 128 | 0.0 % | ≤0.1 % | not resolvable |
| 256 | 0.6 % | ≤0.1 % | ≈0.5 % |

(coop = the M-COOP bound expressed against each judge time; fence residual = measured − coop bound,
i.e. a **lower** bound on the fence's share, since the true coop cost can only be smaller than the
bound. Where the total is below the coop bound the split is not resolvable and the hunk job is the
tiebreaker.)

Geomean: **1.11 %** of the score (fence ≈0.9 points, coop ≤0.3). Measured judge gap to base:
**−1.29 %** (2.2984 vs 2.3283). Same sign, same size, inside the ±0.29 % A/A band plus the
judge's own run-to-run spread, so the two agree.

**The judge's per-shape deltas are not hardening cost.** Judge hard2-vs-base per shape: bs1 +5.7 %,
bs8 −3.2 %, bs16 +4.8 %, bs32 −2.6 %, bs128 +1.9 %, bs256 −0.6 %. The paired A/B on the same inputs
says +3.3 %, +2.5 %, +0.7 %, −0.2 %, 0.0 %, +0.6 %. bs8 and bs32 even change sign. Per-shape swings to
~8 % from re-drawn routing are the documented noise floor (`dev/kb/moe_w4a16.md` lessons §3), and the
paired run is the measurement that resolves them; the judge's per-shape numbers are single runs.

---

## 2. Prepare: 164 s vs a 300 s cap

**Decomposition.** 164.155 s cold, and 0.930 s with the extension cache warm ⇒ **nvcc is 99.4 % of
prepare**. Four `load_inline` builds of the same 4,802-line source with different `-D` (`prepare` →
`mods` = main/WGS, tiny, tiny2, mid; judge log prints four `occ` lines), ≈41 s each. Spread over the
four cold H200 prepares on record — 164.155, 164.885 (0024), 165.658 (base), 168.635 (0048) — is
**±1.4 %**. The hardening's share (occupancy + 17 guards + 3 replay captures + the 6.4 GB cache) is
inside the 0.93 s.

**Risk: low but not zero, and it is a single-core-bound nvcc pipeline.** Margin 300/164.2 = **1.83×**.
A judge node that compiles this source ~1.8× slower than `n-3kdi624vo6hk5b4lbbknktvdw7` would time
out, and there is nothing in the file that adapts. Nothing else in prepare is node-sensitive
(the guards are ≈0.4-0.9 s of tiny GEMMs).

**Cheap cuts, best first.**

1. **Build the four modules concurrently.** The file already does exactly this in `_diag`
   (`concurrent.futures.ThreadPoolExecutor(max_workers=8)`, line 4751, `ex.map(_ext, …)`). Applied to
   `prepare`: 164 s → **~45-60 s** with four workers (2.7-3.5×; the wall clock is one ~41 s nvcc run
   plus the serial parts), ~85 s with `max_workers=2`; margin → ~5× / ~3.5×. Different `load_inline`
   names ⇒ different build dirs ⇒ no `FileBaton` lock contention (`dev/kb/infra.md` §stale-lock trap
   only bites on a *shared* dir). Watch RAM: four concurrent nvcc processes is the one thing to
   check on the judge container; use `max_workers=2` if the limit is unknown. Needs one warm-cache
   smoke on the H200 (it is a prepare-only change; score is untouched).
2. **`_replay_spread` behind `DIAG`.** 3 shapes × (2 warm-ups + capture + 3 replays + 3 clones) that
   only print. −0.2…0.3 s.
3. Guard set 17 → 13 (drop the interior points 5, 9, 17, 33; keep the band and chunk edges 4, 8, 16,
   32, 64, 65, 128, 256, 257, 384, 385 + 128-skewed): −0.1 s. **Not recommended** — it is the
   correctness net for ~0.06 % of prepare.
4. bf16 the guard's dequant cache: −0.1 s, −3.2 GB. **Not recommended** — it weakens the reference.
5. If §3 item 2 wins and M 9-16 all move to MAIN (`MID_MAX_M = 8`), **MID becomes dead code** and
   prepare drops to three modules: 164 → ~123 s serial, or ~45 s on top of the parallel build.

---

## 3. Cheap, safe speed left on the table at the scored shapes

The hardening is paid where the kernel is thinnest (bs1/bs8), so the only real score levers are
(a) hiding the drain on the two skinny builds and (b) the band question at bs16. Ranked, with the
caveat that items 3-4 are risk/prepare wins and items 5-7 are listed to be declined.

| # | proposal | expected gain | risk | effort |
|---|---|---|---|---|
| 1 | Hide the fence drain on TINY/TINY2 (bs1/bs8): issue the fence when the last consumer `LDS` retires so it drains under the unit's epilogue, or deepen the ring (`OKC_NS` 3→4) if smem allows | up to **0.95 points** of the 1.11 % (the measured bs1+bs8 share); realistically 0.3-0.6 because the drain must still finish before the TMA writes | **medium** — 6 sites, needs synccheck + the 40-rep soak, and `OKC_NS` changes smem/occupancy (nb_small=1 already) | 2-4 h + one paired lab. **Next candidate, not the frozen file** |
| 2 | Dispatch M=16 to **MAIN/WGS** (`MID_MAX_M = 16 → 15`, or `→ 8` to also retire MID); both builds already compiled, the M=16 guard becomes the check | **−2…−27 % at bs16** (MID streams 311.4 MB for 254.8 of payload; MAIN at its own bs32 efficiency ⇒ ~82 µs ⇒ −17 %) ⇒ **+0.4…+5 % geomean**, central **+3 %** | **low** — one-line band change, no new build, trivially revertible; the unknown is MAIN's efficiency at 9 experts | 1 line + one paired lab at 14/16/17/24 |
| 3 | `prepare`: build the 4 `load_inline` modules concurrently (copy the `_diag` `ThreadPoolExecutor` pattern) | prepare **164 → ~45-60 s** (2.7-3.5×); 300 s margin 1.83× → ~5×, removing the one prepare-side way a final rerun can fail | **low** — prepare-only, score untouched; needs max_workers tuning for container RAM | 3 lines + one warm-cache H200 smoke (~1 h) |
| 4 | `_replay_spread` behind `DIAG` | prepare −0.2…0.3 s | none (diagnostic print only) | 2 lines |
| 5 | Skip the fence when the slot's pool claim returns no unit (dry tail) | **≤0.2 %** at bs1-16, ≤0.05 % at bs128/256 | **medium** — per-lane fence must be ordered behind a lane-0 claim, 6 sites, sync protocol | 2-4 h + synccheck. Not worth it |
| 6 | Trim the guard set to 13 shapes | prepare −0.1 s | low, but it is the nearby net | 1 line. Not recommended |
| 7 | *Do not do*: drop fences / gate the coop attribute / lower `OKC_NS` without measuring / chase per-shape judge deltas | — | would break the PTX contract, the unconditional grid barrier, or read noise as signal | — |
| — | bs17-32 feed work (Kimi's 4-slot ring), bs32 feed rebalance (R-FEED) | not assessed here | — | **not duplicated by this review** |

**Why item 1 is the top score item.** The A/B says the hardening costs 3.3 % at bs1 and 2.5 % at bs8
against ≤0.7 % everywhere else, and the coop attribute is bounded at ≤0.2 µs flat, so the fence drain
is 49 ns/stage on TINY and 28 ns/stage on TINY2 versus ~8-11 ns on MID/MAIN. Those two shapes are
0.95 of the 1.11 points. The fence cannot be removed (generic `LDS` consumers, §1.2), but on the
skinny builds it is exposed because there is little else in flight to overlap it — which is exactly
the case where moving the instruction earlier, or giving the ring one more slot, can recover time
without weakening the contract. That is a real, measurable, upstreamable win of up to ~1 %.

**Why item 2 is worth a lab slot, and why the number is uncertain.** bs16 is the second-weakest scored
shape (1.949×) and the only one that pays MID's split tax: 36 slots over 9 experts, histogram
[16, 10, 3, 2, 1×5], so 11 passes and 311.4 MB where a non-splitting build would move 254.8 MB.
At 311.4 MB / 98.78 µs MID runs at 3.15 TB/s ≈ 66 % of DRAM peak, against the 70-76 % the same kernel
reaches on other small draws — so there is a 10-point efficiency gap and up to 56.6 MB of redundant
traffic, but the two are confounded (a 9-expert shape is also less parallel than a 14-expert one).
The band is under-evidenced, too: the MID define comment records no measured bs16 gain, and the only
MID-vs-MAIN comparison in the file is at **bs32** against the *older* `v122c` MID (line 4177); the WGS
rewrite landed after that, so "MID at 16" has never been re-measured on the current code. The
alternative build is already compiled (zero prepare cost) and `_nearby_guards` already runs M=16, so
the edit is validated by the existing guard. If MAIN is not faster, revert; if it is, and the whole
9-16 band moves, MID is dead and prepare loses a quarter of its nvcc time as a bonus.

**Nearby shapes.** No nearby penalty today (`fallback_ms=none`, all 17 guards at rel L2 ≈ 2.5e-3 vs a
1.5e-2 limit). One structural note: the band boundaries are cliffs (M=16 → MID, M=17 → MAIN), so a
nearby M can be ~30 % slower than M-1 while being *identical to base*. That does not endanger the
review (base has the same bands) but it is why item 2 is a band question, not a kernel question.

---

## 4. Direct answers

**Q1 — what each item costs by shape, and is any of it heavier than the safety needs?**
Measured, by shape: bs1 +3.3 %, bs8 +2.5 %, bs16 +0.7 %, bs32 −0.2 %, bs128 +0.0 %, bs256 +0.6 %;
geomean 1.11 % [0.96, 1.28]. Attribution: cooperative launch ≤0.2 µs flat (≤0.3 points), the fence
drain the rest (≈0.9 points) — 49/28/11/~0/0/8 ns per weight stage. Occupancy + guards: ≤0.93 s of
prepare, 0 % of the score. K1: 0. **Nothing is heavier than the safety needs.** No fence sits on a
refill-free path except the pool-dry tail (≤3 of 17.5-157 stages per CTA), the coop attribute cannot
be narrowed (the grid barrier is unconditional in every build), and the guard GEMMs are launch-bound
(≈0.4-0.9 s). **Concrete recoverable gain inside the hardening: ≤0.2 %** — nothing that justifies
touching a frozen file for speed. The measured 1.11 % is fully explained by contract-required work.

**Q2 — is 164 s of a 300 s cap a risk on a slower node?** Low: ±1.4 % across four H200 prepares, 1.83×
margin, and 99.4 % of it is four serial nvcc builds. The one real cut is **parallel compilation**
(the pattern is already in the file at line 4751) → ~3× headroom. Guards and occupancy are not the
problem and do not need cutting.

**Q3 — cheap safe speed at the scored shapes and nearby.** Table above: hide the drain on the two
skinny builds (the measured 0.95 of the 1.11 points), M=16 on MAIN (up to −27 % at one shape), a
2.7-3.5× prepare cut, one free prepare trim, and the rest is either not-worth-it or other lanes'
territory (Kimi bs17-32 ring, R-FEED bs32). Note what is *not* available: the fence and the coop
attribute are the entire hardening cost and neither can be dropped.

---

## 5. Risks this review found (none blocking)

1. **The guard is a hard gate, not just a net.** If any *scored* M ever exceeds rel L2 1.5e-2,
   `prepare` **raises** and the submission scores nothing, where the base file would have returned a
   slightly-off answer. Observed margin is 6× (2.5e-3 vs 1.5e-2) on the judge's own weights, and the
   final review reruns on held-out data. Acceptable, but it is a new failure mode introduced by the
   hardening — worth one line in the submission rationale.
2. **A nearby M that fails the guard silently becomes `_fallback_dense`** (~10-30× slower) for that
   shape. `fallback_ms=none` today; the seeds are fixed (`20261028 + m`), so it only moves if the
   weights change.
3. **The fence is now measured, but its *placement* hypothesis is not.** §3 item 1 rests on the A/B's
   per-stage numbers plus a reading of the six sites; proving that an earlier fence keeps the same
   ordering needs the synccheck plus the 40-rep soak, and the win should be re-measured with the same
   paired harness before anyone believes it.
4. **The hunk decomposition is queued, not read.** `cand_vj_h_k1/fences/fences_tma/coop/guards.py`
   exist and a batched `vj_ab.py hunks` job was launched with a shared A/A, but no JSON is on disk
   yet. My fence-vs-coop split in §1.6 is arithmetic against the M-COOP bound; the hunks make it a
   measurement.

## 6. Why no local verdict accompanies this review

The paired A/B above was run on the H200 dev box, which is the only machine that can execute this
kernel. This workstation cannot, and the reasons are worth recording:

- **Fresh builds of this file are currently impossible on this box.** The only installed nvcc is
  13.4; the venv is torch 2.11.0+cu128, whose ATen headers fail to compile under nvcc 13.4
  (`ATen/core/List_inl.h:202`, "need `typename` before `decltype`" — a hard error, `-fpermissive`
  does not help). The cached `sm120` v216x builds under `~/.cache/torch_extensions/py312_cu130/` came
  from a torch+cu130 environment that is no longer installed, so nothing can be rebuilt — including
  the ablation variants.
- **A single prepared state needs ~14.5 GB of the 15.4 GB card** (measured: `_guard_input` + eager
  reference peak 14.5 GB; a bare `prepare` OOMs mid-`_pack_codes`). Two variants in one process for a
  paired A/B is not possible locally, and the WGS/wgmma path does not exist on sm_120 anyway.
- Local fp32 matmul on this card is plain SIMT (torch reports `allow_tf32=False`,
  `float32_matmul_precision=highest`), and the guard's 0.39 s at 0.283 TFLOP is **725 GFLOPS**, ~1.6 %
  of the card's fp32 rate: the guard is launch-bound on both machines, so the local number is a usable
  order check — but I used the H200's own `prepare_s = 0.930` (job `0049`) as the authority instead.

Artifacts (new, read-only against the repo):
`dev/research/moe_hard2_lab/split_bytes.py` (runs, produces the pass/byte table in §1.1 — the MID split
tax, the number that makes §3 item 2 interesting),
`dev/research/moe_hard2_lab/guard_cost.py` (runs, produces the numbers in §1.4),
`dev/research/moe_hard2_lab/lab_fence_ab.py` (a `base` / `hard2` / `hard2-coop-off` three-way paired
A/B: reuses the cached base build, needs the H200 or an nvcc 12.8 local toolchain),
`dev/research/moe_hard2_lab/micro_cost.py` (fence/coop micro-costs; blocked by the same toolchain).
No `okc` command was run. The frozen file was not modified (md5 unchanged).
