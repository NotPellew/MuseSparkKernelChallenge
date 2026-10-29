# MoE bs1/8/16: three independent studies compared (T3, 2026-10-29)

Sources:
- Opus.md, Sonnet.md: Yannic's fresh sessions; blind to KernelLab and to each other.
- KernelLab: GROKBOT zx / zz / zza / zzc.
All gains below are ESTIMATES unless marked.

## Where all three agree (strong signal)
- **Not overfused.** Every split variant loses.
  - Opus: A|B split +2.1..3.0 us at bs1, +1.0..1.8 us at bs8/16.
  - Sonnet: the edge saves 0.2-0.5 us, but the straggler relaunch costs +1.5-2.5 us.
  - KernelLab: -1.5..-2.5 us; the fresh-kernel ramp is 2.4 us.
  - **Kill the split / multi-kernel direction.**
- **Job switches are expensive and are the lever behind the work handout.**
  - Opus: +0.3..0.9 us per switch, MEASURED from stamps. It is also why TG lost at bs8/16.
  - Sonnet: 0.16-0.67 us. It kills a fully dynamic cross-job queue.
  - KernelLab: R1, a cost-aware complementary cut with a job-switch penalty.
- **The expert-lag / deeper-lag pipeline is dead.** Opus and Sonnet reject it with numbers; the KernelLab zza replay predicts a loss.
- **The A->B wait is mostly slack.** Sonnet: spin->0 saves <= 0.9 us. Opus: the boundary is 0.9 / 2.4 / 3.0 us of the gap.

## Ledger (c1b minus a pure stream of the same bytes)
- Both reproduce **6.6 / 10.5-10.6 / 16.8 us** (bs1/8/16).
- Opus splits it: consumer cadence 2.5 / 3.7 / 9.7, boundary 0.9 / 2.4 / 3.0, end 2.1 / 3.5 / 2.2, prologue 1.1 / 1.0 / 1.8.
- Sonnet: cadence excess 1.6 / 2.3 / 7.4, plus a fixed end structure of ~3 us on every shape.
- So the bs16 consumer cadence is the biggest single block.

## Ranked candidates (decode %, realistic / best)
| # | idea | source | decode % | build | falsifier (box) |
|---|---|---|---|---|---|
| 1 | NW=16 compute warps in the skinny builds + a skinny-only smem budget | Opus 1 | +0.62 / +1.54 (can lose +3..7 us at bs16) | small (built locally: 96 regs, 0 spills) | NW=16 V1n/V1s stamp arm + ncu, ~10 min. GO: bs16 >= 2.0 us faster with bs1/8 <= 0.3 us slower. STOP: bs16 gain < 0.5 |
| 2 | Cheaper job switches (staged in smem) + a dynamic B tail, then TG on at bs8/16 | Opus 2 ~ Sonnet 1 (job-local end-game pool) ~ KernelLab R1 | Opus +0.87 / +1.54; Sonnet +0.27 / +0.66 | 3-4.5 days | Opus: TG-at-bs8/16 stamp arm on the EXISTING OKC_UR code, ~5 min (a cheap first read) |
| 3 | Release diet (red.release instead of fence + atomic) | Sonnet 2 | +0.14 / +0.28 | 0.5 day | stamp arm: credit_lag falls >= 0.25 us |
| 4 | Multicast of hot expert reads at T256 / bs256 | KernelLab zzc | +0.3-0.4 / +0.72 | build | K0 PASSED tonight; K1-K3 next |
| - | Helper / MIO diet (K1L) | Sonnet 3 | +0.37 | | **Conflicts** with tonight's H-HMIO INCONCLUSIVE (the FMA control explains most of the cost) and with Opus rejecting K1. Its ablation ladder E1-E3 would settle it; low priority |
| - | Paired-unit consumer (ILP) | Opus 3 | +0.46 | | fallback if NW=16 cuts the cadence but loses on sync |

## Recommendation
- Next box window (when justified), all cheap reads:
  - Opus idea 1's NW=16 arm (~10 min);
  - Opus idea 2's TG arm (~5 min, existing code);
  - the lever A stack9 A/B + a fixed re-stamp as a rider (Opus large-T).
- Build only on a falsifier GO.
- Ideas 1 + 2 stacked reach the +1.5 % target only if idea 1 passes.
