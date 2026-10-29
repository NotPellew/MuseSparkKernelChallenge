# MoE push idea 2: phase-A → B readiness (unitready). Design, 2026-10-29 03:10 UTC

Owner: Opus #1. Base: `rebase/cand_vj_hard5.py` (md5 b5569bc7, judge 2.3197×). Lab only, never the submitted file.

## 1. Why literal per-unit publication alone cannot pay (source + MEASURED data)

- **Skinny builds (TINY / TINY2 / MID = bs 1 / 8 / 16).** A phase-B unit is 16 output rows × the WHOLE K = 4096 of its job's
  `inter`, split across the 8 warps, with one CTA barrier per unit (WSB). It needs every phase-A unit of its job.
  - Each CTA owns a CONTIGUOUS range of A units. So every K slice of `inter` is finished only when the CTAs that own it reach the
    END of their ranges.
  - Publishing each unit early, or per 256-column slice (chunked, M-CHUNK REJECTED 1.0135), therefore cannot make
    any phase-B unit ready before ≈ the owners' phase-A end.
  - MEASURED 0443 (hard3): bs1 B starts at 26.1 µs on EVERY CTA, 1.5 µs after the last A finish (24.6) and 4.1 µs after the median A finish (22.0).
    bs8 B start 55.0–56.1 vs A finish 52.5 median / 55.0 last. bs16 54.0–55.6 vs 53.0 / 54.5.
- **WGS (bs ≥ 17).** Readiness is already per (job, 256-column stage): the `doneAs` flags. MEASURED from decode's 0415 phase stamps
  (exact routing, 5 reps × 132 CTAs, my re-analysis of `decode_layer/moegap/results/phase_exact.json`):
  - At T32 / T128, a CTA's B end is NOT set by its own A end (corr 0.06–0.13). Early-A CTAs spend longer in B (corr −0.28 … −0.87): B is gated by global readiness.
  - Ideal model (every CTA starts B at its own A end, no stall): saves only **0.5 / 1.3 µs at T32, 2.5 / 1.2 at T128, 0.5 / 0.2 at T256** (0.1–1.8 %).
    The B-end spread that sets the grid barrier is mostly SYSTEMATIC per CTA (sd 1.0–2.1 µs, random 0.4–0.9): cost-model mismatch, not A spread.
    That belongs to idea 3 (tail split / rebalance), not readiness.
  - **Decision:** no WGS readiness change in this lane. Note for Kimi (idea 3):
    - the T32 B-end imbalance is static per CTA and so fixable by a static rebalance;
    - the T128 / T256 A-end imbalance is also mostly static (sd 2.2–3.9 µs vs 0.7–0.9 random).

## 2. The design: two-group phase order in the WS builds (TG)

- Split the J skinny jobs into **G0 = the first ⌈J/2⌉ jobs** and **G1 = the rest**. Every CTA runs
  **A(its G0 share), A(its G1 share), B(its G0 share), B(its G1 share)**; each share is an equal muldiv split of its group.
- **Publication per segment:**
  - The WS helper credits `doneA` for a segment's units as soon as that segment's last epilogue is stored: once mid-phase-A for G0, once at the end for G1.
  - It uses the same pattern as hard5: `__threadfence`, `__syncwarp`, then a relaxed `atomicAdd`. The consumer side is the existing `ld.acquire.gpu` poll.
- **Effect:**
  - G0 is complete everywhere while the CTAs still run A(G1), about half of phase A of slack. So **B(G0) starts at the CTA's own phase-A end** with no wait.
  - B(G0) then hides G1's finish spread and the 1.5 µs handoff.
  - The weight ring flows straight from A(G1) into B(G0).
- **Unchanged:**
  - Every unit's math, the units themselves, the consumer fences, K1 / K6 / K7, and the WGS and fallback builds are byte-identical in SASS.
  - Numerics are identical per unit; only the CTA that computes a unit and the float-atomic order of `ss` change, as before.
- **Cost (ESTIMATED):** about 1 more x / `inter` register reload per phase per CTA, at the segment switch, ≈ 0.3–0.8 µs of L2 latency on the compute warps.
  The 3-slot ring hides part of it.
- **Expected gain (ESTIMATED, needs the phase run):**
  - Up to the bubble: bs1 ≈ 1.5–4 µs, bs8 ≈ 1–3 µs, bs16 ≈ 1–2.5 µs, minus the reload cost.
  - The 3-slot B prefetch already streams during today's bubble, so the DRAM-idle part is smaller than the bubble. If the skinny phases are compute- or latency-bound, the whole bubble is idle SM time and TG recovers it.
  - ≈ +0.5 … +1.5 % geomean if it works.
- **Not the −10 % at bs16 / bs32 the plan hoped for.** bs32 is WGS (see §1). bs16's bubble is ≤ 2.5 µs of 99.8.

## 3. Implementation (`make_ur.py tg` → `cand_ur_tg.py`)

| site | hard5 | TG |
|---|---|---|
| `S.wsr` | `[4]`: A range, B range | `[8]`: A(G0), A(G1), B(G0), B(G1) |
| thread 0 after routing | muldiv of njS × RB | muldiv per group |
| FAST1 preissue (TINY / TINY2 touched mask, MID job prefix) | first units of the whole A range | first units of the G0 share |
| `skinny_ring_ws` | one range | one loop over two segments (one code copy; v = i < n0 ? v0 + i : v2 + i − n0) |
| `ws_issue` | two inlined `ring_issue<PB>` sites | one TMA site, phase chosen at run time (removes 7 producer `expect_tx` copies) |
| helper | credit at q == nA − 1 | credit at the end of each A segment |
| WSBL tail | last WSBLK units of the B range | last WSBLK units of the concatenated B sequence (same rule) |

**Preflight vs hard5: PASS.**
- tiny / tiny2 / mid regs 141 / 141 / 144 → 142 / 142 / 146, 0 spills; instr 5430 → 5232 (−3.6 %).
- **war 9 / 9 / 10 → 2 / 2 / 2.**
  - Every remaining hit, in both files, is a producer `SYNCS.ARRIVE.TRANS64` (expect_tx on the ring's full barrier S.bars @0x44e0) with an in-flight LDS of the job table S.jE (@0x4bd8).
  - That is not a consumer release, and S.jE is never written after routing.
- FENCE / MEMBAR counts unchanged. WGS and fallback builds identical to hard5.

## 4. Measurement plan (box blocked: queued in h200/next_window/queue.txt)

1. `jobs.sh smoke`: reference check at bs 1–16 (normal, skewed, custom J = 1 / 2 / 3, MID split of one expert into 2 jobs) plus bs 32 / 33 / 128 / 256, against hard5's outputs.
2. `jobs.sh phase`: OKC_DEBUG stamps, hard5 (+ the same B-wait stamps) vs TG, bs 1 / 8 / 16 / 32, 2 interleaved passes × 5 reps.
   - Pass: per-CTA stall before B(G0) ≈ 0, and B-done / barrier max drops at bs 1 / 8 / 16.
   - bs32 (WGS) is the control and must not move.
3. `jobs.sh ab`: `vj_ab.py run moe`, 6 blocks + A/A vs hard5 (order alternated), abstat v2.1.
4. If REAL WIN: `jobs.sh gate` (changing-input soak, M=385, synccheck, memcheck), then review (Kimi main, KernelLab second).

Prior art (ideas only, nothing copied):
- MonoMoE readiness flags (FlashInfer, Apache-2.0), via dev/research/GROKBOT_answer_2026-10-28g.md.
- FA3 scheduler ordering.
