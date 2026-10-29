# K7 shared-memory early release: can K8 land earlier? (desk check)

Grok Bot, 2026-10-29. CPU only, no box / okc / GitHub run. Base: `problems/decode_layer/np2rr_v2b/cand_v2bw4.py`
(md5 7e60888d543edc5393147394516746db). Question: an external answer to H2 claimed 0.6-0.8 us per T<=8 shape by
releasing or shrinking K7's (`moe_fused`) smem before its final step, so the last K8 (sk2 unpooler) CTA lands earlier.
Labels: **MEASURED** (job / file given), **SOURCE** (read from the code), **DERIVED** (arithmetic on those),
**ESTIMATED** (model, uncertain).

## Verdict

**No dedicated box probe.** The premise is wrong at d1 and the mechanism is not available on Hopper:

1. Smem is freed only at CTA exit. K8 can't co-reside with K7 even after shrinking: it fails on smem *and* registers.
2. At d1 there is no "late lander" to fix: 128 of 132 K7 CTAs have no final work and exit right after the grid
   barrier, so all 128 K8 CTAs land in one wave about 1.7 us before K7 ends. The late-lander effect exists only at v1
   (28 K8 CTAs wait for the 32 final K7 CTAs), and H2's row claiming already targets that.
3. The one cheap piece that survives is **arrive-and-exit** for K7's non-final CTAs (skip the barrier spin). It is
   worth 0 to about 0.8 us at d1 (central ~0.4), 0 at v1: about **+0.08 %** (range 0 to +0.16 %), and it pays only if
   K8's d1 end is start-bound. Stacked with a K8-only pre-wait depth of 4 it could reach ~1 us at d1 (~+0.2 %).
   Both are below the +1 % bar and inside or near the +/-0.26 % A/A noise.
4. Recommendation: add per-CTA K7 exit and K8 land/wait/finish stamps to the **H2 stamps probe** that is already
   proposed (spec below). Build nothing until those stamps say which model sets K8's end.

The external 0.6-0.8 us per shape is not supported: at most ~0.4 us central at d1 and ~0 at v1 for this mechanism.

## Code facts (SOURCE)

- K7 builds at T<=8: MOE_TINY_DEFINES (M<=4) / MOE_TINY2_DEFINES (M<=8, FINPF=1), NW=8, NS=NSF=3, FT_T=64 (l.~9028,
  l.9066). `__launch_bounds__(NTL=288, 1)` (l.8436, l.5644-5645). Cooperative + PDL launch, grid 132.
- K7 smem: `okc_smem_bytes` (l.8882) = base + max(NS*UNIT, NSF*UNIT + 2*FT_T*XP_FT*2), UNIT = 36864 (l.6109).
  MEASURED (rebase/HANDOFF.md l.127): tiny / tiny2 = **214784 B** dynamic.
- K7 registers: tiny / tiny2 **145** (np2rr_v2b/HANDOFF.md l.23), 0 spills.
- K7 tail (l.8698-8730): `griddepcontrol.launch_dependents` right after phase B / WS_JOIN; then FINPF preload (final
  CTAs only), CTA_SYNC, grid barrier (`atomicAdd` on ctr[4+gen], spin on `ld_acquire` with `__nanosleep(64)`), then
  flag zeroing, then the final combine.
  - Final items = M * FSEGP, FSEGP = HD/(NT*4) = 4, one per CTA by blockIdx: **4 CTAs at T=1, 32 at T=8**.
  - Post-barrier zeroing: i0 = blockIdx.x*NT + tid with JMAX = 32 + 3072/64 + 8 = 88 < NT, so **only CTA 0** zeroes
    ctr[0..1] and doneA. CTA 0 is always a final CTA. So a non-final CTA does nothing after the barrier.
- K8 at T<=8 = sk2 `slice8_r192` (l.12144): 128 CTAs x 8 rows, full K, 48 KB of 12-bit weights per CTA, NSTAGE 4,
  stage = 12288 B weights + 16384 B x (l.12180), block (8+1+4)*32 = **416 threads**, smem ~**118.75 KB** per CTA.
- K8 PDL (l.10499-10570): P = BFP_PDL_N = 2 (l.12783) weight stages issued before `griddepcontrol.wait`. x for those
  stages, the escape table, and weight stages 2-3 go out only after the wait.

## Mechanisms

| | mechanism | physically possible? | what it buys | verdict |
|---|---|---|---|---|
| (a) | split the tail (barrier + combine) into its own small-smem kernel | yes | K8 lands while the 4/32 tail CTAs run, same as (b), but a kernel boundary (~1-2 us drain + launch) replaces the 0.8-1.0 us barrier | **negative** vs (b) |
| (b) | early exit: non-final CTAs `atomicAdd` the barrier and return, no spin | yes, ~5 lines; only CTA 0 (final) zeroes after the barrier | K8 can land at last trigger + launch latency instead of barrier release + exit; d1 only (v1: 28 CTAs still wait on 32 final CTAs) | **the only viable piece**; small |
| (c) | smaller K7 smem so K8 co-resides | smem: K7 214784 + 1 KB + K8 118752 + 1 KB = 336 KB > 228 KB. Dropping the dead fat region (xb 178176 vs xa 110592, unverified that tiny never takes it) gives ~147 KB; with a 2-stage K8 (~61 KB) smem fits at ~210 KB. **Registers don't**: K7 145 regs -> 152 x 288 = 43776 regs, leaving 21760 for 416 threads = **<= 48 regs**; sk2 configs use 58-106 (ROOFLINE_np2b l.789). Fitting needs K7 <= ~128 regs and K8 <= 64 | no without spills on both kernels | **dead** |
| (d) | fewer K8 smem bytes | 2 stages = ~61 KB; the register wall of (c) still applies; a 2-stage ring also halves K8's in-flight bytes | as (c) | **dead** |

Releasing smem "before the final step" inside a live CTA is not a Hopper feature: the CTA's allocation is held until
exit, and a cooperative launch keeps all 132 CTAs resident until the barrier.

## Do exit stamps already exist?

- No per-CTA exit or land stamps exist. dev/h200_lab has none; moe_phase_table.csv (job 0252) has per-phase medians
  and spreads only.
- MEASURED, consistent with the code: d1 combine (S5) 2.11 / 2.24 us (0252) vs K8 start 1.73 / 1.73 us before K7's
  end (nsys, COUNT.md). So K8's first CTA lands about 0.4-0.5 us after barrier release, which is when the 128
  non-final CTAs exit. v1: combine 0.93 / 1.28, K8 lead 1.04 / 1.22.
- MEASURED barrier cost (tail minus B spread): d1 **0.80**, v1 **~1.0** us.

## What sets K8's end at d1? Two models fit the data

The v2bw4 d1 data (lead 1.73, end-after 2.82, dur 4.53) fit both. stack8b (lead 0.93, end-after 3.82) favours (ii).

- **(i) Post-wait-bound.** Stages 2-3 (24 KB) are issued only after `griddepcontrol.wait`, which returns after K7
  completes. Chain = wait return (~0.3) + 1.0 latency + 0.73 streaming + epilogue ~0.5 = ~2.5-2.8 us after K7: today's
  2.82. Landing earlier then buys nothing; a K8-only pre-wait depth of 4 does.
- **(ii) Start-bound.** K8 takes ~4.6 us from landing whatever the overlap (COUNT.md: "every us of overlap comes
  straight off the critical path"). Landing earlier, as (b) does, then buys 1:1 until model (i)'s floor is hit.

**Correction to H2 (c), DERIVED.** At d1 all 128 K8 CTAs land in one exit wave, not spread over the 1.73 us overlap.
Row claiming has no landing spread to balance there, so its d1 saving of ~0.9 us is ~0 by the code. At v1 it stands:
100 CTAs land at barrier release + ~0.4 and 28 at K7's end.

## Savings (ESTIMATED) and score

Score per us at each shape: (w/372) * 100 / (span - s), with weights 46 sliding and 16 full, and spans d1s 83.3,
d1f 89.0, v1s 104.7, v1f 105.3. That gives **d1s 0.148, d1f 0.048, v1s 0.118, v1f 0.041 %/us**. d1s+d1f = 0.197 and
v1s+v1f = 0.159 %/us. The external answer's 0.356 %/us is the sum of all four.

| variant | d1s / d1f us | v1s / v1f us | score | cost / risk |
|---|---|---|---|---|
| (b) arrive-and-exit | 0-0.8 (central 0.4) | 0 | **+0.08 %** (0 to +0.16) | ~5 lines in the tiny tail. K8's 6.3 MB stream now overlaps the 4 final CTAs' barrier wait + combine (L2 reads): small risk of a longer K7 end |
| K8-only BFP_PDL_N 4 (T<=8 slice8 only) | model (i): ~1.0-1.2; model (ii): ~0.3 | ~0 (the 28 late landers set the end) | +0.06 to +0.24 % | 0293 lost **globally** (qkv/boundary slowed); per-K8 untested. stack8b's longer pre-wait streaming lengthened K7's tail (lead 1.73 -> 0.93). Real risk |
| (b) + pre-wait 4 | ~0.8-1.3 | ~0 | **+0.16 to +0.26 %** | both risks |
| H2 row claiming (corrected) | ~0 | 0.4-0.65 | **+0.06 to +0.10 %** | granularity <= 2 rows, claim-one-ahead, new sk2 path |
| all stacked | ~0.8-1.3 | 0.4-0.65 | **~+0.2 to +0.35 %** | all of the above |

Other shapes: zero. These changes touch only the tiny/tiny2 MoE builds and the T<=8 slice8 K8; the mid/WGS builds
(T>=16) keep their barrier, and their MoE share is unchanged.

**Stacking:** (b) and row claiming act on different shapes (d1 vs v1), so they add. Mechanisms (c)/(d) are dead and
(a) is dominated by (b), so nothing else stacks.

## Smallest probe (spec only; NOT launched)

Fold into the H2 stamps probe rather than a separate job.

- Build: DBG copy of cand_v2bw4.py, no behaviour change. `%globaltimer` stamps, lane 0 / tid 0 per CTA, into a
  [CTA][event] u64 buffer. Read back after the replay.
  - K7: phase-B end (= trigger), barrier exit, CTA exit (last instruction).
  - K8 (slice8): first instruction (land), `griddepcontrol.wait` return, last weight stage full, CTA finish.
- Shapes d1s and v1s (full shapes optional), 20 cold graph replays each, uninstrumented nsys alongside for the
  stamp overhead.
- Decision rules (CPU side):
  - d1 K8 land spread < 0.2 us confirms "one wave", so H2 row claiming is not worth it at d1.
  - If K8 finish - wait-return is ~constant (~2.3-2.6 us) while finish - land varies, d1 is model (i). Next step:
    K8-only BFP_PDL_N=4.
  - If finish - land is ~4.6 us const, model (ii). Next step: (b) arrive-and-exit.
  - v1: if the 28 latest landers' finish = K8 end, row claiming is the v1 lever.

## Files read

cand_v2bw4.py (l.5644-5688, 6109, 8436, 8698-8760, 8882, 9028-9066, 10430-10570, 12144-12180, 12783);
rebase/HANDOFF.md l.127; np2rr_v2b/HANDOFF.md l.23; o7splitk/COUNT.md; moe_phase_table.csv; ROOFLINE_np2b.md l.177,
445, 789; moe_w4a16/constant/HANDOFF.md (tinyready: per-expert readiness replacing the tiny barrier was a REAL LOSS
standalone at bs1/bs8, 1.0226 / 1.0232; that design changed the final CTAs' sync, while (b) leaves it as is);
KB D-RF-PF2 (0293).
