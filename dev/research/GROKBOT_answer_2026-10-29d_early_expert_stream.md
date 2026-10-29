# GROKBOT answer 2026-10-29d: early expert stream (pre-wait ring fill) on top of router-first

Answers `dev/research/mailbox/to_kernellab/20261029-0446_early_expert_stream.md` (T3, 04:46 CET).
Desk work only: no GPU, no okc, no git. Tags: **MEASURED** = a job or file result; **DERIVED** = arithmetic on
MEASURED numbers or code facts; **ESTIMATED** = a bound with stated assumptions.

**TL;DR.** The pre-wait fill hides at most ~0.5 µs per shape (ESTIMATED, about +0.27 % weighted at best). It is
capped by how early the cooperative MoE grid becomes resident, not by ring bytes or HBM. That is below the +1 %
rule, so the recommendation is **KB REVISIT** (attach the fill as a sub-idea to REVISIT item 10).
On the addendum, the code and the v1→v2a delta point to the **rstd plumbing inside moe_fused**: the prologue
round trips before `route()` plus the per-pair rstd lookups at the 8 SwiGLU sites. They do not point to the sk2f drain.
The existing 0493/0504 nsys spans can rule the drain suspect in or out if someone reads one column. They cannot
split the prologue cost from the epilogue cost, so one 3-arm spans run is the cheapest full discriminator.

## 0. Code facts this answer rests on

- moe_fused begins with `griddepcontrol.wait` as its first real statement. Nothing runs before it today (np2w l.8414/8421; np2rr2a l.8432/8439).
- FAST1 (TINY/TINY2/MID; TINY/MID set FAST1=2) already issues the first 2 weight units right after the wait. It does this from the last warp, in parallel with `route()`. The units are 36,864 B each (UNIT_BYTES, np2w l.6094), the source is `p.wAu + (e*RB_A + …)*UNIT_BYTES`, and the issue needs `topk_ids` (np2w l.~8432–8528; np2rr2a `S.preissued` l.8545). So the "first tile" already depends on the expert ids, and it is already off the `route()` critical path.
- Ring: `_MA_MAIN_NS = 3` is passed as `-DOKC_NS=3` on sm_90 (np2w l.9009/9034), so the ring is 3 × 36 KB = 108 KB per CTA.
- Launch: cooperative (`cudaLaunchAttributeCooperative`) plus PDL (np2rr2a l.8957–8960; np2w l.8905–8935, `g_okc_coop=1`). The grid is 132 CTAs, 1 per SM (`__launch_bounds__(NTL,1)`).
- np2rr is T ≤ 16 only (`TORCH_CHECK(p.rr_xpart == nullptr || p.M <= 16)`, np2rr2a l.~8907). T32 uses the MAIN/WGS build and still has `_route_split`.
- **MEASURED residency window** (np2b fusion timeline, `lab/results/fusion/np2b_timeline.md`; np2w = np2b + the skinny WAR fix):
  - `_route_split → moe_fused` gap→next is −0.46 (d1s), −0.42 (d16s), −0.50 (d32s) and −0.40 (v1s) µs. The MoE grid is resident only ~0.45 µs before its predecessor ends.
  - This holds even though `_route_split` calls `gdc_launch_dependents` at entry (np2w l.13248ff) and the pooler sk2 ends 2.4–2.9 µs earlier (its gap→next is −2.43 / −2.94 µs).
  - This matches 0284 (KB l.318): "the cooperative MoE launch waits for the concurrent kernel".

## (a) How much of the ~8.6 µs ramp a pre-wait ring fill can hide

The ramp is 8.6 µs, the intercept of the hard3 fit, MEASURED (ROOFLINE_moe_attn §3, 29b). It is made of `route()`
(~2 µs), launch/first fill, the A→B bubble (3–4.5 µs) and the barrier/final (1–2 µs) (DERIVED, 29b). A pre-wait fill
can only touch launch/first fill. kernel_map O6 put that at ~3 µs realistic and 8.6 µs as the ceiling.

**Bytes vs bandwidth (DERIVED).**
- The full ring is 132 × 108 KB = 14.6 MB.
- At the lab's ~4.2 TB/s cold read plus a 1.6–1.8 µs ramp, that is 1.7 + 3.5 ≈ **5.2 µs** chip-wide. Per SM that is ~30 GB/s, or ~3.6 µs for 108 KB.
- A single 36 KB unit is ~1 µs of first-byte latency plus ~1.2 µs fair-share streaming ≈ **~2 µs to the first full unit**.
- Lab fact: ≥ 32 KB in flight per SM is needed for 4.2–4.4 TB/s. One unit per SM already meets that, so filling deeper than 1 unit pre-wait buys no extra bandwidth.

**Why the realistic hide is much smaller than the bytes allow:**
1. **Window cap (MEASURED, see §0).** Pre-wait code only runs once the CTA is resident. For the cooperative MoE that is ~0.45 µs before the predecessor ends. With router-first the predecessor is sk2f: 128 big-smem persistent CTAs, so the MoE CTA cannot share an SM with a live sk2f CTA. The window is ≤ ~0.5 µs (ESTIMATED) unless the cooperative launch goes away. It cannot go away, because moe_fused has an in-grid barrier (np2rr2a l.~8880 comment, "every CTA must be resident").
2. **Ids dependency.** The first units are expert-specific. At T1 there are ~1–2 local experts and every CTA's first unit is from a known expert. At T ≥ 8 (~7–12 jobs) a CTA's first unit depends on the job split, so it needs the full top-8 plus the job prefix (the touched mask). Pre-wait, that means a release/acquire flag on ids written by sk2f's routing warp, because `griddepcontrol.wait` only returns at primary grid completion. Router-first (v2b) would publish the ids early, so ids are not the binding cap; residency is.
3. **The status quo already overlaps most of the first fill with `route()`.** FAST1 issues 2 units at wait-return, and `route()` (~2 µs, plus the np2rr rstd prologue) runs concurrently. The fill latency (~2 µs) is mostly hidden behind `route()` already (DERIVED). A pre-wait fill moves the issue ≤ 0.5 µs earlier, and that only shortens the MoE when the first unit, not `route()`, gates phase A.

| T | build | first-unit dep on ids | ESTIMATED hide (upper bound) | span (np2b, MEASURED) | per-shape gain |
|---|---|---|---|---|---|
| 1 | TINY, FAST1=2 | 1–2 local experts, known | ≤ 0.5 µs (likely 0.2–0.5) | d1s 83.3 / d1f 89.0 | ≤ 0.6 % |
| 8 | TINY2, FAST1=2 | job split needs full top-8 | ≤ 0.5 µs (likely 0–0.3) | v1s 104.7 / v1f 105.3 | ≤ 0.48 % |
| 16 | MID, FAST1=2, SPLIT | job split needs full top-8 | ≤ 0.5 µs (likely 0–0.3) | d16s 138.8 / d16f 230.1 | ≤ 0.36 % |
| 32 | MAIN/WGS, no router-first (np2rr T ≤ 16) | ids from `_route_split` | ≤ 0.5 µs (route→MoE gap −0.50 MEASURED) | d32s 176.9 / d32f 319.8 | ≤ 0.28 % |

Weighted over the 12 shapes (46/16 weights, verify T128/256 at 0): even at 0.5 µs everywhere at T ≤ 32, the result is
**≤ +0.27 %** (DERIVED).

HBM side effects. The fill would land in sk2f's last ~0.5 µs. With router-first, that tail is pooler streaming plus the
pooler epilogue. The closed family 0284 (−11.9/−28.8 %), 0293 (−0.84 to −4.84 %), 0375 (REAL LOSS) and M-PFD/M-W2PF
(3–13 % worse) shows that sk2 at T ≤ 32 is latency-bound and slows under extra DRAM traffic. 14.6 MB in 0.5 µs is
~29 TB/s demand, so the fill would queue behind sk2f's tail. That is a **negative risk** of ~0–0.5 µs on K5
(ESTIMATED). A 1-unit fill (4.9 MB) halves that risk and costs nothing in bandwidth terms (one unit already meets
≥ 32 KB in flight).

M-K3BUG: ptxas can sink loads above `griddepcontrol.wait` on sm_90. Any build of this needs a SASS check that the
flag poll and TMA stay pre-wait and the producer-data reads stay post-wait.

## (b) Does router-first grow K5 the way np2rr v1 did (16.4 → 22.5 µs at d1)?

**Not by design (ESTIMATED +~1 µs, not +6).**
- v1 grew K5 because top-8 ran on sk2f's tail: the last of 32 router-tile finalizers, rcnt mod-32 acq_rel, 1 warp per token. That is ~3 µs per top-8 round plus a ~1 µs counter-atomic return plus cold norm/bias loads (KB D-RF-NP2RR l.332, 0493 MEASURED: d1 16.4→22.5, d16 16.3→26.0, v1 16.4→22.3).
- v2a removed the cold loads and recovered only ~1–1.4 µs (0504 MEASURED: T1 22.1→20.7, T8 22.1→21.1, T16 26.0→25.0). So ≥ ~4.4 µs is tail top-8 plus the atomic.
- Router-first moves the router stages to the front of sk2f. The 32-tile reduction and the routing warp's top-8 then run under the remaining pooler stream (~12 µs of streaming), so only the counter-atomic return (~1 µs) stays exposed (10-28l §3).
- The top-8 still needs the FULL router reduction, so it can only start after the last router tile, but that point is now ~12 µs before the tail.

Residual risks:
- The routing warp competes for issue slots and smem in a latency-bound sk2 CTA (+0–0.5 µs, ESTIMATED).
- At T16 with one routing warp, 16 serial top-8s are ~6 µs (2 rounds × ~3 µs at 8 warps). That fits under ~12 µs only if spread across ≥ 2 warps or CTAs; otherwise it re-emerges on the tail.

The pre-wait fill itself adds ≤ 0–0.5 µs to K5 via DRAM contention (see (a)).

## (c) Net sign

- **Fill alone:** ≤ +0.5 µs gross per shape, minus 0–0.5 µs of K5 contention risk, gives **≈ 0 to +0.27 % weighted** (ESTIMATED).
- **Router-first (v2b), the 10-28l ceiling:** d1 ~+2.6, d16 ~+3.5, v1 ~+2.8 µs, ~+1 to +1.5 % weighted. This assumes the MoE returns to np2w. That is exactly what REVISIT item 10 (KB l.177) has not shown, because the MoE is +1.7 / +3.6 µs at T8/T16 in v2a (0504 MEASURED).
- If the MoE growth stays, the v2b net is d1 ~+2.6 (MoE −0.8 at T1), v1 ~+1.1, d16 ~−0.1 µs, about +0.5 % weighted (DERIVED), which fails the bar.

**Recommendation: KB REVISIT.** The fill's increment is < +1 % in any case. Park it under REVISIT item 10 as "v2b
add-on, ≤ 0.5 µs/shape, residency-capped, 1 unit pre-wait, flag-gated, SASS-check M-K3BUG". Its trigger is the same
as item 10's.

## Addendum: which suspect explains the np2rr MoE growth (+1.7 / +3.6 µs at T8/T16, v2a)?

**Suspect 1 (rstd plumbing) is the better fit; the drain is unlikely to be more than ~0.5 µs.** Code (np2rr2a):

- **Prologue round trips on the `route()` critical path.** These are l.8596–8608, before `route(p, S)` at l.8609 and DBG(1) at l.8614. The loop is `for (t = lw; t < M; t += NT/32)`: 4 `__ldcg` per lane from `rr_xpart + t*128`, a shuffle reduce, then `S.frs[t]`.
  - With NT/32 = 8 warps, that is 1 dependent L2 round at T ≤ 8 and 2 at T16.
  - These reads are issued exactly while FAST1's 132 × 2 × 36 KB = 9.7 MB of TMA floods the memory system, so each round sees loaded latency (~0.7–1.5 µs, ESTIMATED).
  - That gives ≈ 0.7–1.5 µs at T8 and 1.4–3 µs at T16 (ESTIMATED).
- **Per-pair rstd at the SwiGLU sites.** `NP_RR_RS(q)` (l.5760–5764) is 2 dependent smem loads, `ent[q]` then `frs[…]`, plus a select on `p.rr_xpart`, in the phase-A epilogue at 8 sites (l.6029, 6436, 6477, 6511, 6744, 6785, 6819, 7632). The cost scales with units × tokens per CTA. The MID build is partly consumer/issue-bound at T16, so this can show up as ~0.5–1.5 µs at T16, less at T8, and ~0 at T1 (ESTIMATED).
- **MEASURED support.**
  - v1 → v2a changed only the MoE-side slot layout ([cta][32] column-strided → [token][cta]), and the MoE dropped 77.4 → 74.3 at T16, 51.3 → 50.5 at T8 and 30.4 → 29.9 at T1 (0504). So the partial-read path is on the MoE critical path and its cost grows with T.
  - The growth pattern (T1 −0.8, T8 +1.7, T16 +3.6) is T-scaling, which matches suspect 1's round count and pair count.

**Suspect 2 (MoE waits for sk2f CTAs to drain instead of overlapping `_route_split`).**
- In np2b/np2w the MoE never overlapped `_route_split` meaningfully: the gap→next is only −0.40 to −0.50 µs (MEASURED, §0), because the cooperative launch waits for the concurrent kernel (0284).
- Losing that overlap in np2rr costs at most ~0.5 µs (DERIVED). That cost is roughly T-independent, because sk2f's grid and smem are the same at T1/8/16.
- It cannot produce T1 −0.8 / T8 +1.7 / T16 +3.6, and it cannot explain the v1→v2a MoE delta (−3.1 µs at T16), since launch mechanics are the same in v1 and v2a.

**Cheapest measurement that tells them apart:**
0. **Zero GPU, partial.** Read the `gap→next` of the sk2f row in the existing 0493/0504 fusion reports (fusion_analyze l.3–5, 103–109 compute median start, dur and gap per kernel). Those reports and CSVs are on the okc box under `$R/lab/results/fusion` (np2rr_jobs.sh), not on the PC, so I could not read them.
   - If sk2f→MoE gap ≈ −0.45 µs (as `_route_split`→MoE in np2b), residency is unchanged and the drain is excluded.
   - If the gap is ≥ 0 at all T, the drain adds ≤ ~0.5 µs and is still not T-scaling.
   - **The existing spans suffice for the drain half only.** 0493/0504 were nsys-only, with no intra-kernel stamps, so they cannot split the prologue from the epilogue.
1. **One spans run, 3 arms, same session as 0504** (np2w / v2a / v2a-x):
   - arm x1: v2a with the l.8596–8608 loop moved after `route()`. This is semantically identical, because `frs` is only read by the phase-A epilogue.
   - arm x2: x1 plus `NP_RR_RS(q)` replaced by a per-job hoisted value, or `1.f` for timing only.
   - Reading the result: MoE dropping toward np2w at x1 means prologue round trips; the extra drop at x2 is the epilogue sites; neither moving, while the sk2f→MoE gap moves, means drain.
   - Arm x1 is also the cheapest possible fix if it works. It hits REVISIT item 10's trigger directly ("d16-sliding MoE within 1 µs of np2w").
2. **Stamp alternative (costlier, debug build):** moe_fused already has DBG(0) at entry and DBG(1) after `route()` (np2w l.8418; np2rr2a l.8614). Add one stamp right after `griddepcontrol.wait` (l.8439). Then entry → wait-return is the drain, wait-return → DBG(1) is the prologue plus `route()`, and DBG(1) → A_done is the epilogue share. None of this was stamped in 0493/0504.

## Sources
- Request: `dev/research/mailbox/to_kernellab/20261029-0446_early_expert_stream.md` (moved to `mailbox/done/`).
- Code: `problems/decode_layer/rebase/cand_vj_np2w.py` (md5 f94e8b59…; l.6094, 8414–8528, 8830–8960, 9009, 9034, 13248ff, 14360–14378) and `cand_vj_np2rr2a.py` (md5 59519542…; l.5713, 5756–5764, 6029…7632, 8432, 8439, 8545, 8596–8614, 8905–8907, 8957–8960); `lab/fusion_analyze.py` l.3–5, 103–109.
- MEASURED: `lab/results/fusion/np2b_timeline.md` (gap/dur/incr per kernel, 12 shapes); jobs 0493 (np2rr v1), 0504 (np2rr v2a, same session as np2w and v1); 0284/0293/0375 (D-RF-PF1/PF2/PP, KB l.318/319/325); ROOFLINE_moe_attn §3 (8.6 µs + B/4.08 TB/s).
- KB `dev/kb/decode_layer.md` l.177 (REVISIT item 10), l.332/333 (D-RF-NP2RR / NP2RR2A); HANDOFF l.284–305; GROKBOT 10-28l §3; GROKBOT 29b (ramp breakdown); kernel_map O6 (l.385).
