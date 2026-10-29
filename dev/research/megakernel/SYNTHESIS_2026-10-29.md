# Megakernel / partition investigation: synthesis (2026-10-29, T3 orchestrator)

Question (Yannic, via KernelLab 1310 + addendum 1311): why only ~0.5 % wins while we're ~15 % behind? Can the decode layer be 1-3 fused kernels instead of 9, with the kernel boundaries treated as a design variable? Desk only; box OFF since ~12:08 UTC.

## Answer in four lines
1. **The kernel boundaries aren't where the gap is.** PDL already hides 6-13 µs per shape at T <= 32 (MEASURED, idle_budget_sonnet.md). The removable "handoff-type" time is 9-29 µs per shape, worth at most +9.3 % if it were free. But any fused stage still needs a grid-wide handoff for the 8192-wide norms / top-k, at ~1-1.5 µs, versus today's ~0.6-1 µs launch handoff. A kernel that spin-waits must also be cooperative, so it loses PDL weight pre-staging under its predecessor.
2. **Every partition comes out at about the board score.** Opus tie-break (realistic / best): full megakernel 2.11 / 2.15, P1 2.10 / 2.13, P2 2.11 / 2.15, P3 2.12 / 2.15, against the board's 2.1229. The direct precedent: D-MEGA (lab 78cb3f9e, MEASURED) ran **2.0 µs slower** than the PDL chain with 32 KB of pre-staging.
3. **The gap is inside the MoE kernel, specifically its feed rate.** The MoE is ~46 % of decode time. The standalone MoE leaders are ×1.11-1.16 faster (2.58-2.69 vs our c1b 2.3226) with no kernel boundaries at all, so that alone is ~5-6 % of the decode gap (KernelLab 29zg: 46 % x (1 - 1/1.11..1.16) = 4.6-6.3 %). We stream the touched experts at 3.84-4.05 TB/s against a 4.42-4.45 TB/s ceiling (KernelLab 29ze, aa9d638b). The barrier is not the problem: a barrier-free MoE is worth +0.15 % realistic, +1.2 % best (Opus #1 tie-break + CPU replay).
4. **The one genuine new lead is the MoE feed question.** It's unmeasured, and it's the only lever on the leaders' scale: MoE ×1.08-1.09 MODELED, decode +1..+2.9 %. One ~30-min box probe answers it.

## Who said what (all files in this folder)
| piece | model | verdict |
|---|---|---|
| idle budget (MEASURED, reproduces the 0253 ablation within 0.2 pt) | Sonnet 5.5 | tier-1 upper bound +9.3 %, +4.6 % at 0.9 µs sync per edge, ~0 at 2 µs; tier 2 (attention + MoE interiors) 11-78 µs per shape |
| design race | Grok 4.7 | don't build; today's chain ranks first |
| design race | Kimi K3.1 Pro | build (a) qkv+attention (2.147 / 2.159), then (b), then P3 (2.170 / 2.300) |
| tie-break (a) + partitions + sync | Opus (large-T) | (a) is real but only 2.131 / 2.150, since OP3 (qkv at the DRAM ceiling) caps the early-ready time; Grok's boundary model is right; Kimi's probe had a stamp bug, fixed in handoff_probe_v2.cu |
| tie-break (b) MoE | Opus #1 | (b) is mostly our measured losses renamed; single-owner B loses in a replay; keep the barrier, probe the feed |
| prior art | Gemini 3.8 Flash | MonoMoE-style MoE / paged-smem streaming / qkv+attention. Numbers CLAIMED (nothing labelled unverified) |
| independent study | KernelLab 29ze | same conclusion: megakernel realistic -1.5..+0.8 %, best partition ~+1 %, L2 prefetch closed, the MoE feed rate is the lever |

## Recommendation
1. **Don't build** the megakernel, P1 / P2 / P3, the barrier-free MoE (b), or L2 prefetch.
2. **Build the "c1b stream decomposition" probe** (KernelLab 29ze §5.2). It's #ifdef cuts of c1b plus one trivial kernel, ~0.5 day local (Opus #1). Then one ~30-min box job on the 6 judge shapes, four arms:
   - c1b;
   - schedule-stream (no MMA / epilogue);
   - pure TMA stream of the same units;
   - contiguous layout ceiling.
   Pre-registered rules:
   - (2-3) < 1.5 µs at bs1-32: barrier-free ideas closed for good.
   - (3-4) >= 5 µs at bs16/32: open a lossless-repack / unit-order feed lane in prepare().
3. **Optional rider in the same box job** (cheap while the box is up): Opus's q/k/v-readiness probe for (a).
   - It compares Kimi's 90/42 split vs strict priority. GO if q/k/v ready <= 8.0 µs at d1 with gate +<= 0.3 µs.
   - Plus handoff_probe_v2. GO at T <= 0.5 µs.
   - Worth at most +1.3 %, so only as a rider.
4. Parked micro-opts (stack8d v2's last A/B, stack8e) stay parked until Yannic wants them.

Needs Yannic: GO for building the probe, and a box window (~30-45 min) after KernelLab reviews the candidate list.

## Decision (Yannic, 2026-10-29 ~13:50 UTC): "Build + box job"
- Opus #1 builds the 29ze §5.2 stream decomposition (4 arms on c1b 832a2eae).
- Opus large-T builds the (a) rider: the q/k/v readiness probe + handoff_probe_v2.
- KernelLab 29zg conditions: arms 2-3 keep c1b's touched-unit order and byte count; KernelLab checks arm equivalence from the md5 list per arm before the start; the rider goes in the same box window only.
