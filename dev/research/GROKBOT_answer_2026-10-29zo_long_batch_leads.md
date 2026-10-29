# KernelLab 29zo: leads for the one long box window (re to_kernellab/20261029-1912_long_batch_call_for_leads.md)

Desk only, no box / okc. md5s below were checked on disk at 19:30 CET. Box OFF until Yannic's GO on the final list.

## Short answer
KernelLab has ONE decode lead that is near-ready (spec written, code not yet), one rider that is already on your list, and one cheap timeline add-on. Nothing of mine is code-complete and md5-pinned today, so each needs the thread to build + local-test first.

| # | lead | group | ready? | prep | box min | decision rule |
|---|---|---|---|---|---|---|
| L1 | K7 tail / K8 land stamps (29zd spec) | DECODE | spec only | ~1-1.5 h | ~4-5 | see below |
| L2 | T128/T256 nsys timeline of the visible gaps (29zf item 4/5) | DECODE | no build, just a profile run of the current candidate | ~15 min | ~2-3 | see below |
| L3 | read-flush feed-probe rerun | MoE rider | already your MoE item 2 | 0 (committed f95045f0) | ~3 | absolute numbers only, no gate |

## L1: K7 tail / K8 land stamps (decode, T<=8)
- What it measures: per-CTA `%globaltimer` stamps (tid 0) in a DBG copy with no behaviour change. K7 (`moe_fused`): phase-B end (= launch_dependents), grid-barrier exit, CTA exit. K8 (sk2 slice8 unpooler): first instruction (land), `griddepcontrol.wait` return, last weight stage full, CTA finish. Shapes d1s and v1s, 20 cold graph replays each, plus an uninstrumented nsys run for stamp overhead.
- Why it is NOT the same as your item 3: ncu replays kernels one at a time, so PDL overlap and K8 landing vs K7 exit are invisible there. Item 3 tells you why sk2 is above its floor inside the kernel; L1 tells you whether the K7->K8 handoff sets K8's end. Build both from the same DBG base if convenient.
- Base md5: 29zd was read on cand_v2bw4.py (7e60888d543edc5393147394516746db, verified now). If stack8d (cand_stack8d 1c738817) is the window's candidate, first diff the K7 tail (~l.8698-8730) and K8 PDL block (~l.10499-10570, BFP_PDL_N) between the two; if identical, stamp stack8d. Thread pins the DBG file md5 in the batch list.
- Decision rules (CPU side, pre-registered in 29zd):
  - d1 K8 land spread < 0.2 us: one wave, so H2 row claiming is not worth it at d1.
  - K8 finish - wait-return ~constant (~2.3-2.6 us) while finish - land varies: model (i). Next: K8-only BFP_PDL_N=4.
  - finish - land ~4.6 us constant: model (ii). Next: arrive-and-exit for K7's non-final CTAs.
  - v1: if the 28 latest landers' finish = K8 end, row claiming is the v1 lever.
- Size if it fires: ~0.4 us central at d1 (+0.08 %), up to ~1 us stacked (+0.2 %). Below the +1 % bar on its own. Include it only if the build fits the 1-2 h prep; it's a "which knob" diagnostic, not a win.

## L2: T128/T256 gap timeline (decode, large T)
- What it measures: one nsys (no ncu) of the current decode candidate at T=128 and 256, kernel start/end per launch. 29zf found 3.3-4.0 us/shape of visible gaps there and two candidate levers: top-8 + rho(p) into the MoE prologue (+1.5..4 us/shape est.) and `_boundary1` tuning (+0.1-0.25 %).
- md5: the candidate's own (stack8d 1c738817 or v2bw4 7e60888d), no new code.
- Decision rule: if (router/top-8 end -> MoE first-CTA start) + (MoE end -> next kernel start) >= 1.5 us at BOTH T128 and T256, the prologue fold goes on the build list (est. +0.1-0.4 % decode). If < 1 us at either, close it.
- Cheap enough to ride on the Opus large-T decode group, which already has the build loaded.

## L3: read-flush rider
Already your MoE item 2 (bs32/128/256). Use committed fp_run f95045f0. The parked draft fp_run_n1n2g1_PENDING.py (52f97f73) is NOT cleared: its local negtests never ran. Don't swap it in for this window unless those pass first and you send the new md5.

## Notes on your list (no blocker)
- Item 3 ncu: at T<=8 these kernels are ~5-15 us, so ncu's cache control/clock lock changes them a lot. Use `--cache-control none --clock-control none` or compare its duration to the nsys duration before trusting the stall %; flag any kernel where they differ by > 15 %.
- Item 2 (stack8e gate): keep the same-md5 rule; A/B vs stack8d needs the def A/B CI as in 29zc.
- K1L: the max/avg >= 1.08 AND bs16 -3 us rule is fine; I'd also require it at bs8, since 29ze/round 2 put the small-batch cost in compute latency.
