# Speculative H200 experiments — kernel microarchitecture (Beam A, 2026-10-28)

**Owner**: research sub-agent (kernel microarchitecture angle). **Scope**: read-only ideation. No `okc`, no code changes. Each item is a *single* job of ≤ 20 min on the preemptible H200 dev box (`h200/devbox_fill.sh` only runs when the VM is already up and the queue is empty). Every item is marked legal/illegal explicitly; all items below are **legal** unless flagged. Companion: `dev/research/SPEC_system_serving_beam_2026-10-28.md` (system + serving angle).

**Premise (from H200 session #3, `h200/vjeux_cmp/RESULTS.md`)**: vjeux/okc-2026 beats us 1.08×–1.19× on every board; the gap is *kernel structure* (fewer fused persistent kernels: MoE 1 vs 3, TMA split-K dense projections, lower in-kernel fixed latency), not bytes. On our 12-bit bf16 bytes TMA ≈ LDG (within 1–3%); on scattered MoE expert reads TMA beats LDG 10–15%. Attention full-verify is softmax-bound (~83% of consumer cycles) plus a 4–6 µs merge tail. vjeux's small MoE builds are non-deterministic but correct. Scale compression M10 is dropped. `setmaxnreg` is kept by ptxas **only** in kernels declaring `__launch_bounds__` (verified on the judge image, CUDA 13.0).

**How to read**: ranked by (expected board gain ÷ build effort) on the scored shapes, with near-board (held-out) risk called out. "Payoff" figures are estimates from the cited KB / profiles, not measurements; treat as screening, not promises. Decision rule per item: adopt only if the paired in-process A/B on the dev box shows ≥ the stated threshold on the named shape(s), then one judge `okc check` (≤ 2% MoE / ≤ 1% bf16 thresholds).

---

## Ranked table (screening order)

| rank | id | experiment | primary board | expected payoff | effort | legality | go / no-go trigger |
|---|---|---|---|---|---|---|---|
| 1 | K-01 | Attention softmax: `exp2.approx.ftz` + polynomial emulation + fewer max-rescales | attention | +3–6% attention (est.) | M | legal | consumer cycles/tile drop ≥ 15% on fv16/fv32 |
| 2 | K-02 | Dispatch the dormant `moe_mega` persistent kernel (K1+K2+combine) | MoE | +1–3% MoE (est.) | S | legal | bs1–32 µs ≤ r20 by ≥ 2% |
| 3 | K-03 | `setmaxnreg` + `__launch_bounds__` register caps on WV9 / wsk / fsk | all | +1–3% (est.) | S–M | legal | SASS contains SETMAXREG; µs drop ≥ 1% |
| 4 | K-04 | DSMEM in-grid reductions (kill merge tails: attention 4–6 µs, MoE combine) | attention, MoE | +2–4% (est.) | L | legal | tail µs → ~0 with 0 correctness deltas over 2k replays |
| 5 | K-05 | PDL chain depth + earlier trigger in WV9 (hide merge tail) | attention | +1–2% (est.) | S | legal | exposed tail ≤ 2 µs on fv16/fv32 |
| 6 | K-06 | TMA multicast cluster for shared x (pooler/unpooler m ≤ 32) | bf16 | +0.4–0.8% bf16 (est.) | M | legal | pooler32 µs drop ≥ 1 µs at 4-CTA cluster |
| 7 | K-07 | Warpgroup count sweep (2/3/4) in persistent kernels | MoE, attention | +1–3% (est.) | M | legal | IPC rise + spill drop with no µs regression |
| 8 | K-08 | Smem ring depth sweep (2–5 stages) with the proxy fence | attention, MoE | +1–2% (est.) | S–M | legal | long_scoreboard stalls drop, µs drop ≥ 1% |
| 9 | K-09 | Deterministic vs atomic reductions (cost of determinism) | MoE, bf16 | informs correctness/perf trade | M | legal | quantify µs delta + replay-error rate |
| 10 | K-10 | Launch-overhead floor vs kernel count in a graph (microbench) | all | informs fusion priority | S | legal | per-kernel floor µs; fusion ROI table |
| 11 | K-11 | Instruction-mix / issue-slot ncu sweep (pooler m=16/32, fv) | bf16, attention | diagnostic | S | legal | identify dominant stall → routes other items |
| 12 | K-12 | Persistent-kernel task balance / stream-K in vjeux `moe_fused` (rebase) | MoE | +5–10% MoE if we match vjeux + our dequant | L | legal (Apache-2.0 reuse) | beat vjeux on all 6 MoE shapes |
| 13 | K-13 | Cluster size sweep (2 vs 4 CTAs) for TMA multicast | bf16, attention | +0.5–1% (est.) | S | legal | best cluster size per shape |
| 14 | K-14 | Register-pressure vs tile size (spill elimination) in WV9 | attention | +1–2% (est.) | M | legal | spills → 0, µs drop ≥ 1% |
| 15 | K-15 | Dense (non-12-bit) bf16: TMA bulk vs LDG | bf16, decode | +? (unknown; screening) | S | legal | TMA win ≥ 5% on any dense shape |
| 16 | K-16 | Cache-hint sweep on weights (sector promotion / evict) within one call | bf16 | +0.3–0.6% (est.) | S | legal | L2 hit-rate rise, µs drop ≥ 0.5% |
| 17 | K-17 | Softmax max-rescale frequency reduction (per-tile vs per-row) | attention | +1–2% (est.) | M | legal | correctness within 0.01% on fv shapes |

---

## Detailed experiments

### K-01 — Attention softmax: cheaper exp (polynomial + `exp2.approx.ftz` + fewer rescales)
- **Hypothesis**: W1 shows softmax ≈ 1,704 of 2,048 active cycles (~83%) on fv16/fv32; consumer is latency-bound on exp. Replacing `__expf`/`__exp2f` with a polynomial emulation on FMA units (FA3/FA4 style) and `exp2.approx.ftz` plus reducing max-rescale frequency (e.g. one rescale per 4–8 elements instead of per element) cuts exp latency enough to move the consumer. Do **not** repeat `ex2.f16x2` (measured no saving, KB B-list).
- **Build**: patch WV9 softmax loop in `problems/attention_decode/cand_r12_frozen_d.py` (or a lab copy) with (a) `__exp2f` baseline, (b) `exp2.approx.ftz` (PTX), (c) 5th/7th-order polynomial on FMA, (d) rescale-frequency variants. Gate under `#if` macros for an ncu A/B.
- **Measurement**: ncu `sm__cycles_elapsed` per tile and softmax share on fv16/fv32; judge check on attention (cold L2) for the best variant; correctness vs FP64 reference at 0.01% on fv shapes.
- **Payoff**: +3–6% attention if exp latency halves (softmax 83% → ~40% of consumer cycles); merge tail remains separate (K-04/K-05). Board: attention.
- **Plan impact**: if lands, becomes the new attention base and feeds the decode port; if not, confirms exp is not the lever and shifts to merge tail / TMA.
- **Effort**: M. **Legality**: legal — FP32 accumulators retained, exp approximation within judge tolerance (verify under `--use_fast_math`-style flush-to-zero; test FTZ). No precision reduction.

### K-02 — Dispatch the dormant `moe_mega` persistent kernel
- **Hypothesis**: `moe_mega` (K1+K2+combine megakernel, `cand_r20_fc.py:1507`) exists but is never dispatched; fusing all stages avoids 2 kernel launches + combine tail and may win on small bs where launch tax dominates (bs1: 3–5 round trips/SM).
- **Build**: add a dispatch path for `moe_mega` behind a flag in a lab copy; run paired A/B vs r20 on bs1/8/16/32/128/256 (normal + skewed).
- **Measurement**: µs per bs + replay-error rate (must pass the 2k-replay gate from guild t/42); ncu top kernel.
- **Payoff**: +1–3% MoE if combine tail (9–20 µs at bs16/32) is absorbed; +0% (drop) if persistent scheduling regresses small bs. Board: MoE.
- **Plan impact**: if it beats r20 by ≥ 2% on ≥ 4 of 6 shapes, promote to candidate; else close `moe_mega` dispatch as a dead end and keep r20.
- **Effort**: S. **Legality**: legal — all work in-call, no caching.

### K-03 — `setmaxnreg` + `__launch_bounds__` register budgets
- **Hypothesis**: Verified cause: ptxas keeps SETMAXREG only with `__launch_bounds__(threads, minBlocks)`. Capping consumer registers (e.g. WV9 consumer at 96–128) frees SM register file for more resident CTAs / better occupancy; or raising producer registers improves TMA throughput. Currently elided silently (rc=0) in our hand PTX.
- **Build**: add `__launch_bounds__` to WV9, wsk, fsk consumer/producer; insert `setmaxnreg` at entry; grep SASS for SETMAXREG (must be present, else the run is invalid); sweep cap values.
- **Measurement**: ncu register count, achieved occupancy, spills; µs on representative shapes; SASS verification.
- **Payoff**: +1–3% if occupancy-bound (W1 shows 132/132 CTAs, skew 0.26 → occupancy headroom questionable but worth testing). Board: all.
- **Plan impact**: if SASS lacks SETMAXREG, abort (build invalid); if µs drop ≥ 1%, adopt across kernels.
- **Effort**: S–M. **Legality**: legal — no precision change; register budgeting is a codegen hint.

### K-04 — DSMEM in-grid reductions (replace merge tails)
- **Hypothesis**: Attention full-verify merge tail ~4–6 µs (merge_tu) and MoE combine 9–20 µs exist because partials go through a separate reduction kernel / global memory. Using cluster DSMEM (`cluster.map_shared_rank` + DSMEM barriers) to reduce in-grid removes the merge kernel and its launch + global round-trip. Must follow the sync rules: cooperative launch, `fence.proxy.async.shared::cta`, in-grid waits only with proper mbarriers (guild t/42 replay bugs).
- **Build**: prototype on attention fv16 (merge_tu → DSMEM reduction across the 132-CTA grid) and MoE combine (K2 partials → DSMEM). Keep a fallback to the current path.
- **Measurement**: tail µs (nsys + CUPTI), replay-error rate over ≥ 2k replays, correctness.
- **Payoff**: +2–4% attention/MoE if tail → ~0. Board: attention, MoE.
- **Plan impact**: high-risk/high-reward; if replay errors appear, fall back to per-slice partial slots (E6-style) not atomics.
- **Effort**: L. **Legality**: legal — in-call reduction, deterministic fixed-order sum.

### K-05 — PDL chain depth + earlier trigger in WV9
- **Hypothesis**: PW (PDL pre-kernel into WV9) won on full v1 (×1.062) but only for full v1; sliding v16/v32 lost. Deeper/earlier PDL triggers (fire merge while consumer is mid-tile) could hide the 4–6 µs tail more broadly. Test trigger placement (start of tile, mid-tile, end-of-row) and chain depth 1 vs 2.
- **Build**: parameterize PDL trigger point in WV9; micro-sweep on fv16/fv32 and sd16/sd32.
- **Measurement**: exposed tail µs, µs per shape, replay errors.
- **Payoff**: +1–2% attention if tail ≤ 2 µs on ≥ 3 shapes. Board: attention.
- **Plan impact**: if sliding still loses, restrict PDL to full-verify path (as today) and close sliding PDL.
- **Effort**: S. **Legality**: legal.

### K-06 — TMA multicast cluster for shared x (bf16 pooler/unpooler)
- **Hypothesis**: E4 (untested): TMA multicast across CTAs owning different W rows shares x, cutting x traffic. Pooler m=32 showed L2 x-traffic diagnosis; x crosses DRAM once. A 4-CTA cluster multicast of x may cut pooler32 by ≥ 1 µs. Kill if not.
- **Build**: patch `_tma_kernel` / lsk to use a cluster multicast tensor map for x (CUtensorMapMulticast) on pooler/unpooler m=8/16/32; sweep cluster size.
- **Measurement**: pooler/unpooler µs, L2 read traffic (ncu), replay errors.
- **Payoff**: +0.4–0.8% bf16 if pooler32 drops ≥ 1 µs. Board: bf16.
- **Plan impact**: if cluster multicast fails, close E4 and move to wider row blocks.
- **Effort**: M. **Legality**: legal — within-call TMA.

### K-07 — Warpgroup count sweep in persistent kernels
- **Hypothesis**: vjeux's fused kernel uses a particular warpgroup split; our kernels use fixed counts. Sweeping 2/3/4 warpgroups changes register pressure vs latency hiding. More warpgroups hides TMA latency; fewer reduces spills and improves occupancy.
- **Build**: parameterize warpgroup count in wsk (MoE) and WV9; sweep on bs16/32 (MoE) and fv16 (attention).
- **Measurement**: ncu IPC, spills, long_scoreboard stalls; µs.
- **Payoff**: +1–3% if a non-default count wins on ≥ 2 shapes. Board: MoE, attention.
- **Plan impact**: adopt the winning count into the fused candidate.
- **Effort**: M. **Legality**: legal.

### K-08 — Smem ring depth sweep (with proxy fence)
- **Hypothesis**: Deeper rings hide TMA latency; but cp.async.bulk rings without `fence.proxy.async.shared::cta` had replay bugs at 2/3/5 stages (guild t/42). With the fence present (Astra/Argon consensus), sweep 2–5 stages safely.
- **Build**: parameterize ring depth in WV9/wsk (fence already in place); sweep 2/3/4/5.
- **Measurement**: long_scoreboard stalls, µs, replay errors.
- **Payoff**: +1–2% if stalls drop and µs drop ≥ 1%. Board: attention, MoE.
- **Plan impact**: adopt winning depth; if no win, keep current (3).
- **Effort**: S–M. **Legality**: legal.

### K-09 — Deterministic vs atomic reductions (cost of determinism)
- **Hypothesis**: vjeux small MoE builds are non-deterministic (atomic order) but correct; our deterministic path (per-slice slots + fixed-order sum) may cost extra. Quantify the µs delta and replay-error rate to decide whether to accept non-determinism where the judge allows it.
- **Build**: two variants of MoE combine: (a) atomic reduction into shared/global (non-det), (b) per-slice partial slots + fixed-order sum (det). Run both under 2k-replay gate.
- **Measurement**: µs per bs, replay-error rate, max rel L2 between replays.
- **Payoff**: not a direct gain; decides correctness/perf trade. If atomic is ≥ 3% faster with < 1e-4 replay spread, consider adopting (judge tolerance is ~2.5e-3). Board: MoE.
- **Plan impact**: if atomic wins big, adopt for MoE (serving cares about stock agreement — flag for serving track); else keep deterministic.
- **Effort**: M. **Legality**: legal — both within allowed precision; determinism is not required by rules, only correctness.

### K-10 — Launch-overhead floor vs kernel count in a graph
- **Hypothesis**: Graph replay fixed cost ~4 µs; each additional kernel adds launch overhead. Fusing reduces kernel count (vjeux: 13→9 decode, 3→1 MoE). Measure the floor to prioritize fusion work.
- **Build**: microbench: CUDA graph with N trivial kernels (N=1..20), cold L2 flush before each replay, measure replay time vs N; also profile our decode graph (13 kernels) vs vjeux (9).
- **Measurement**: per-kernel floor µs; decode graph launch overhead µs.
- **Payoff**: diagnostic; sets fusion ROI (e.g., if floor is 0.3 µs/kernel, fusing 4 kernels saves 1.2 µs).
- **Plan impact**: ranks fusion candidates (K-02, K-04) by launch-overhead savings.
- **Effort**: S. **Legality**: legal.

### K-11 — Instruction-mix / issue-slot ncu sweep
- **Hypothesis**: E0 (ncu stall attribution) was cancelled; the gap is kernel structure, but issue-slot data still routes optimization. Identify dominant stall (long_scoreboard / math pipe / control) on pooler m=16/32 lsk and attention fv.
- **Build**: ncu `--set full` on representative kernels; collect issue-slot utilization, stall reasons, register spills.
- **Measurement**: stall-reason breakdown per kernel.
- **Payoff**: diagnostic; feeds K-01/K-03/K-07.
- **Plan impact**: if memory-bound, focus TMA/multicast; if math-bound, focus softmax diet / dequant.
- **Effort**: S. **Legality**: legal.

### K-12 — Persistent-kernel task balance / stream-K in vjeux `moe_fused` (rebase)
- **Hypothesis**: vjeux's `moe_fused` is 1 kernel vs our 3; gap 1.14–1.17×. Rebase on vjeux (Apache-2.0, attribution required) and adapt: keep our 12-bit dequant? vjeux uses its own weight format. Test task balance (SM assignment, stream-K over experts) and early-trigger of combine. Goal: match vjeux on all 6 MoE shapes, then beat via our dequant if applicable.
- **Build**: import vjeux moe_fused into a lab file under `dev/r13_*`-style dir with license header; run paired A/B vs vjeux and vs r20 on all 6 shapes + skewed.
- **Measurement**: µs per shape, replay errors, determinism.
- **Payoff**: +5–10% MoE if we reach vjeux parity + our optimizations. Board: MoE.
- **Plan impact**: if we can't beat vjeux after rebase, MoE ceiling is vjeux's structure (accept and focus elsewhere).
- **Effort**: L. **Legality**: legal — Apache-2.0 reuse with attribution; no harness/timing tampering. Follow public-code policy (KB §public code policy).

### K-13 — Cluster size sweep for TMA multicast
- **Hypothesis**: Optimal cluster size (2 vs 4 CTAs) for multicast depends on shape; larger clusters share more but reduce per-cluster SM count.
- **Build**: sweep cluster size in K-06 experiment.
- **Measurement**: µs per shape per cluster size.
- **Payoff**: +0.5–1% if a non-default size wins. Board: bf16, attention.
- **Plan impact**: pick per-shape cluster size or a single default.
- **Effort**: S. **Legality**: legal.

### K-14 — Register pressure vs tile size in WV9
- **Hypothesis**: WV9 spills (B6 failed at 255 regs + 272 B stack). Smaller tiles (e.g. 64×64 → 32×32) reduce register pressure, eliminate spills, improve occupancy, at the cost of more tiles.
- **Build**: sweep tile size in WV9; measure spills and µs.
- **Measurement**: ncu spills, register count, µs, replay errors.
- **Payoff**: +1–2% if spills → 0 and µs drop ≥ 1%. Board: attention.
- **Plan impact**: if smaller tiles win, port to base; else close tile-size tuning.
- **Effort**: M. **Legality**: legal.

### K-15 — Dense bf16: TMA bulk vs LDG
- **Hypothesis**: On 12-bit bytes TMA ≈ LDG (H200 probe), but on *dense* (uncompressed) bf16 weights, TMA bulk may win by > 5% (vjeux's cgemv uses a different path). Test on router? router is FP32; pooler at m≥128 uses cuBLAS (TMA? `gq_kernel`). Screen dense bf16 loads.
- **Build**: microbench TMA bulk vs LDG on dense bf16 matrices of bf16_proj shapes (m=1..256, various n/k).
- **Measurement**: TB/s and µs per shape.
- **Payoff**: screening; if TMA wins ≥ 5% on any shape, port to kernels. Board: bf16, decode.
- **Plan impact**: if no win, confirm TMA is not the lever for dense (matches 12-bit result).
- **Effort**: S. **Legality**: legal.

### K-16 — Cache hints on weights within one call
- **Hypothesis**: B19 refuted x-reread `evict_last`/`evict_first` scheme (x crosses DRAM once). But weight-side sector promotion / `evict_first` on weights at small m (where x is tiny) is under-tested. Test within-call hints only (no cross-call L2 persistence — forbidden).
- **Build**: sweep cache hints (`__ldg` vs `__ldcg` vs sector promotion) on weight loads in lsk at m=1/8/16.
- **Measurement**: L2 hit rate, µs.
- **Payoff**: +0.3–0.6% if L2 hit rate rises and µs drop ≥ 0.5%. Board: bf16.
- **Plan impact**: adopt hints if win; else close cache-hint tuning (B19/M-EVF already negative).
- **Effort**: S. **Legality**: legal — within-call hints only; no L2 persistence across calls.

### K-17 — Softmax max-rescale frequency reduction
- **Hypothesis**: Rescaling per element is costly; rescaling per 4–8 elements (with a running max and correction) reduces max operations and branches while staying within tolerance.
- **Build**: variant of K-01 with rescale-frequency parameter.
- **Measurement**: correctness vs FP64 (must stay ≤ 0.01% fv), µs.
- **Payoff**: +1–2% attention if correctness holds. Board: attention.
- **Plan impact**: if correctness fails at any frequency > 1, keep per-element (current).
- **Effort**: M. **Legality**: legal — FP32 accumulators; tolerance must hold.

---

## Do-not-retry compliance (explicit)

The following measured losses are **not** retried by any item above; where an item is adjacent, the difference is stated:

- **24-bit router split (B5)** — not retried (decode ALU cost). K-15 is about TMA vs LDG on dense bytes, not bit-packing.
- **First-writer `rk_zero` (B4)** — not retried; K-04 uses per-slice slots + fixed-order sum (E6 design), distinct mechanism.
- **BN=128 S=2 WGMMA for pooler m≥128 (B6)** — not retried; K-14 reduces tile size (smaller, not larger) and targets spill elimination.
- **132-CTA one-shot unpooler (U1)** — not retried.
- **Stream-K G=132 / split-K=2 (U2)** — not retried; K-12 may use stream-K but with vjeux's balanced geometry, not G=132.
- **No-reduce qkv128/pooler128 sibling descriptors** — not retried.
- **Compressed lskc on short-K / small shapes (E1)** — not retried; M10 dropped.
- **Pooler `evict_last` x / `evict_first` W (B10)** — not retried as an x-reread scheme; K-16 tests weight-side hints only, within one call.
- **`ex2.f16x2`** — not repeated (K-01 uses `exp2.approx.ftz` and polynomial, not f16x2).
- **L2 prefetch during attention (pfa)** — not retried (K-16 is cache hints, not prefetch).
- **MoE prefetch W2 into L2 (M-W2PF)** — not retried.

## Legality summary

All 17 items compute entirely inside the timed `kernel_fn` call; no cross-call caching, no L2 persistence carried between calls, no precision below TASK.md allowances (BF16 stays BF16, router FP32 stays FP32 or hi+lo split), no harness/timing tampering, no work outside the timed call. Items that reuse public code (K-12) require Apache-2.0 attribution and pass the same review/soak gates. Items touching in-grid waits (K-04) must follow cooperative-launch + fence rules and the 2k-replay correctness gate before any judge check.

## What would change the plan

- **If K-01 (softmax) lands (≥ 15% cycle drop)**: attention base moves to the new softmax; merge tail (K-04/K-05) becomes the next lever; decode port picks up the softmax change.
- **If K-04 (DSMEM reductions) lands**: eliminates the 4–6 µs merge tail across attention and MoE combine; biggest single microarchitectural win available; also fixes the determinism question (fixed-order in-grid sum).
- **If K-12 (vjeux rebase) matches vjeux**: MoE ceiling rises to vjeux parity (~1.14× our current); combined with K-02/K-07 could exceed vjeux.
- **If K-03 (setmaxnreg) is a no-op (SASS lacks SETMAXREG or no µs change)**: close register-budget tuning; the gain is not in occupancy.
- **If K-06/K-13 (multicast) fail**: close TMA multicast for bf16; x traffic is not the bottleneck (confirms B19).
- **If K-09 (atomic) is much faster but non-deterministic**: escalate to serving track (stock agreement) before adopting; kernel-board adoption may still be OK.
- **If K-10 shows tiny per-kernel floor**: deprioritize fusion work; focus on in-kernel latency (K-01, K-04).

## Measurement discipline

- Use the dev box's exclusive lane for ncu/timing; shared lane for sanitizers.
- Cold L2 before every replay (256 MB flush + 300 µs gate), as the judge does.
- Time CUDA-graph replays of `kernel_fn`, not eager.
- Believe a delta only above the problem threshold (bf16 1%, attention 2%, MoE 2%) across ≥ 2 checks; run paired in-process A/B first.
- Soak: ≥ 2,000 queued graph replays per scored shape, bitwise vs a synced replay, before any judge check (guild t/42 gate).
- Record evidence IDs (job id / h200 log path) in the KB TRIED ledger when a check lands.
