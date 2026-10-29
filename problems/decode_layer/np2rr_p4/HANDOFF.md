# np2rr "Problem 4" HANDOFF: the unexplained MoE growth when _route_split is removed (T <= 16)

Owner: Opus sub-agent (orchestrator task 2026-10-29, Yannic asked for it). Git read-only; no okc; bases read only.
Fact (MEASURED, KB D-RF-NP2RR / D-RF-NP2RR2A, jobs 0493 / 0504, nsys incr = end(MoE) - end(previous kernel)):
MoE np2w / v1 / v2a: T1 30.7 / 30.4 / 29.9, T8 48.8 / 51.3 / 50.5, T16 70.7 / 77.4 / 74.3 us.

## 1. What the existing data and code already decide (04:20 UTC 10-29)
The 0493 / 0504 per-kernel tables (dur, gap) and CSVs exist only on the stopped box; locally only the incr numbers in the
KB survive. From those numbers and the code:

1. **The rstd prologue's read pattern is on the MoE critical path (MEASURED).** v1 -> v2a changed only the MoE-side slot
   layout ([cta][32]: 128 strided lines per token -> [token][cta]: 4 contiguous lines) and cut MoE incr by 0.5 / 0.8 / 3.1 us
   at T 1 / 8 / 16, same session (0504). v2a's other changes are sk2f-side (norm weights in smem, bias prefetch), which
   cannot change end(MoE) - end(sk2f).
2. **v2a's remaining prologue is too small to explain +1.7 / +3.6 (ESTIMATED from code).** cand_vj_np2rr2a.py: one warp per
   token, 4 coalesced __ldcg of 4 hot lines + a 5-step shuffle; ceil(T / 8) serial iterations per CTA = 1 / 1 / 2 at
   T 1 / 8 / 16, ~0.2–0.4 us each (L2 hit on lines all 132 CTAs read at once). That predicts ~0.3 / 0.3 / 0.7 us, not a
   T-proportional 0 / +1.7 / +3.6, and not the jump from T 1 to T 8 at equal iteration count.
3. **Suspect (b) as a fixed per-launch cost is ruled out (MEASURED + code).** At T = 1 the MoE got FASTER (30.7 -> 29.9,
   v2a, same session), and moe_fused waits (griddepcontrol.wait) as its very first instruction: in np2w nothing of the MoE
   overlapped _route_split either (0252 stamps, np2b: first CTA entry only 0.2 us before the wait returns, i.e. the
   cooperative grid launches only after the previous grid's CTAs are gone in both chains). A drain/launch effect would
   have to scale with T, which only fits if sk2f's tail CTA (the top-8 router, longer at T 16) delays the MoE's entry
   AFTER sk2f's own end (it should not: the coop launch needs the SMs free, which they are at sk2f's end).
4. **Third candidate (ESTIMATED, from code): phase-A epilogue work per route.** v2a's MoE multiplies gate / up by
   rstd at the 8 non-WGS SwiGLU sites via NP_RR_RS(q) = p.rr_xpart ? S.frs[S.ent[q] >> 3] : 1 (two dependent shared
   loads per epilogue element). That work is proportional to the number of local routes (∝ T), zero at T = 1 cost-wise,
   and sits in the phase-A unit epilogue. It fits the T-scaling (~0.22 us per token) better than (a) or (b), but the
   cost per element (~2 LDS) looks too small for 3.6 us unless it lengthens the critical last unit / A->B handoff.
   Other T-proportional suspects: the x' input (written by 128 sk2f CTAs as column slices) vs xm (written row-wise by
   T _route_split programs) changing the MoE's x-tile fetch latency per route.
**Verdict from existing data: suspects (a) and (b) as stated do NOT explain the residual +1.7 / +3.6 us; it scales with
the number of routes, so it is inside the MoE's per-route work (epilogue rstd lookups or x' fetch).** Needs the stamps.

## 2. The discriminating job (built, queued: last line of h200/next_window/queue.txt, label opus-p4-stamps, 20 min)
`make_p4dbg.py` -> lab-only `p4_w.py` (np2w f94e8b59) and `p4_rr.py` (rr2a 59519542), identical instrumentation:
sk2 built -DSK2_DIAG=1 with the FUSED launch given dg = 32 + a stamp buffer (sk2's own per-CTA {SM, start, end});
the MoE -DOKC_DEBUG=1 (vjeux's per-CTA DBG: entry, routing tables, phase A, phase B, barrier, exit) + after-wait and
before-route() stamps (p4_rr: after the rstd prologue); _route_split start / end stamps (p4_w). All %globaltimer.
`p4_stamps.py` (12 cold-L2 graph replays per shape, T 1 / 8 / 16 sliding + 16 full), `p4_compare.py` (rr - w),
`p4_job.sh` (step 0 re-reads 0493 / 0504's CSVs for dur | incr | gap of pr / route / moe at no GPU cost).
Local: both variants built in the judge image (localwarm, 103 s each, 2 of the 3 compile runs); MoE 154 regs 0 stack,
bf16_proj 66 kernels 0 stack; Triton %globaltimer pattern tested on the local GPU. Builds shipped in ext_cache/ (80 MB,
cp -a, .gitignore'd), installed by the job if missing.

How to read it (rr - w per T):
| result | cause | fix |
|---|---|---|
| gap_after_pred / moe_entry_minus_sk_end grows with T | (b): MoE entry waits beyond sk2f's end | launch-side (MoE without PDL, or a 1-CTA tail kernel) |
| prologue (preroute - wait) carries the growth | (a) | compute frs in a spare warp in parallel with route(), or in sk2f's last epilogue CTA |
| phaseA (or B) carries it | per-route epilogue / x' fetch | precompute rstd-scaled gate factors per route in smem once (one multiply per element, no indirection), or fetch x rows as np2w did |
| tables carries it | route() itself | (would point at ids / lids written by the sk2f tail CTA) |

## 3. ESTIMATED v2b net (to be redone with the stamps)
Per-shape arithmetic on the 0504 incr numbers, v2b's pr = np2w + 1 us (router stages first, routing warp), route gone:
- MoE growth as in v2a: T1 +3.8 us saved, T8 +1.3, T16 -0.1 -> ~+1.0 % weighted.
- MoE growth removed: T8 +3.0, T16 +3.5 -> ~+1.6 % weighted (KernelLab's ceiling +1 to +1.5 %).
So the growth is worth ~0.6 % of the v2b ceiling; any early-routing design (incl. Yannic's pre-wait expert-tile fill)
carries it unless the per-route cause is removed.

## 4. RESULT — job 0530 (04:27–04:32 UTC 10-29, okc-h200p, 12 cold-L2 graph replays per shape, medians), MEASURED
(Step 0 printed nothing: no rr_* CSVs were left in rebase/lab/results/fusion on the box; the stamps settle it anyway.)
All times us on one %globaltimer clock. MoE span = last CTA exit - first CTA entry; incr~ = MoE exit - predecessor end.

| shape | variant | pred end -> MoE entry | MoE span | rstd prologue (wait -> before route) | route() "tables" | phase A | phase B | tail |
|---|---|---|---|---|---|---|---|---|
| T1 d1 sliding | np2w / v2a | 0.35 / 0.29 | 29.98 / 29.33 | 0.56 / 0.96 | 1.63 / 1.34 | 14.80 / 14.56 | 9.54 / 9.44 | 3.09 / 2.56 |
| T8 v1 sliding | np2w / v2a | 0.35 / 0.32 | 42.72 / 45.12 | 0.54 / 0.99 | 1.74 / 3.10 | 22.99 / 23.26 | 14.54 / 14.51 | 2.66 / 2.85 |
| T16 d16 sliding | np2w / v2a | 0.35 / 0.32 | 70.80 / 74.40 | 0.61 / 1.33 | 2.14 / 3.94 | 40.11 / 40.48 | 23.71 / 23.57 | 4.27 / 5.14 |
| T16 d16 full | np2w / v2a | 0.35 / 0.32 | 82.59 / 85.57 | 0.61 / 1.31 | 2.18 / 3.89 | 48.10 / 49.01 | 27.38 / 27.38 | 4.10 / 3.79 |

(np2w's "prologue" is the LUT build only; v2a's adds the rstd loop.) sk2f's last CTA ends at 17.8–18.0 (np2w) vs
23.0–27.1 (v2a; the 2nd-latest CTA at 18.8–19.4: the top-8 tail CTA runs 4–8 us longer than the rest).

**Attribution of the MoE growth (v2a - np2w), MEASURED:** T8 +2.40 = prologue +0.45, route() +1.36, phase A +0.27,
tail +0.19, B -0.03; T16 sliding +3.60 = +0.72, +1.79, +0.37, +0.86, -0.14; T16 full +2.98 = +0.70, +1.71, +0.91,
-0.30, 0.00; T1 -0.66 (route() -0.29, tail -0.53).
- **(b) launch / drain: RULED OUT** — the MoE enters 0.29–0.32 us after sk2f's last CTA, the same as after _route_split
  in np2w (0.35). The cooperative grid starts as soon as the predecessor's last CTA leaves, in both chains.
- **(a) the rstd prologue: ~0.45–0.72 us directly, plus the dominant +1.36 / +1.79 us inside route() — ONE cause:**
  the rstd loop gives tokens to every warp (t = warp, warp + NW, ...), including the tiny/mid builds' FAST1 warp
  (tid >= NT - 32), which first does its own dependent load of the routing ids + weight-unit issue and then falls through
  (no return) into the LUT, the rstd loop and route(). At T 8 it takes token 7 (one extra L2 round trip), at T 16 tokens
  7 and 15 (two); route()'s first CTA barrier waits for it. At T 1 it has no token: route() is 0.29 FASTER. The stamp
  "before route()" is thread 0's, so the FAST1 warp's lateness shows up as route() time. (Code: cand_vj_np2rr2a.py
  ~8453–8545 FAST1 block, rstd loop right before route(p, S).)
- **Residual, per route: phase A +0.27 / +0.37 / +0.91 us** (the NP_RR_RS lookups S.frs[S.ent[q] >> 3] at the SwiGLU
  sites, or the x' layout), tail +0.19 / +0.86 / -0.30 (noisy).

**Fix (ESTIMATED, not built):** compute frs AFTER route(), while the CTA waits for its first (FAST1-preissued) weight
units anyway, with all tokens' 4-line loads issued at once (one round trip), and keep the FAST1 warp out of the
token assignment. Removes ~2.2 us at T 8 and ~2.5 us at T 16; residual ~0.3–1.0 us (phase A + tail), i.e. within
KernelLab's 1 us stop line at d16 sliding is plausible. Optional: precompute a per-pair scale in smem to drop the
indirection at the SwiGLU sites (phase A part).

**v2b net, ESTIMATED from these stamps** (v2b: router stages first + routing warp, so sk2f ends ~np2w + 1.5 us — v2a's
non-tail CTAs already end +1.3–1.5 us later; _route_split removed saves pred-end -> MoE entry 4.1 / 4.1 / 6.8 / 4.8 us
minus 0.3): with the MoE growth as in v2a **~+0.7 % decode weighted**; with the fix above **~+1.3 %** (T1 ~3.0 us,
T8 ~1.8 us, T16 sliding ~4.0 us, T16 full ~2.0 us saved). Problem 4 is worth ~0.6 % of v2b and is a small, local fix.
