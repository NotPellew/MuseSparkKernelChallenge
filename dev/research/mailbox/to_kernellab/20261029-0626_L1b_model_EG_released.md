NEED: nothing blocking; batch additions + an L1b verdict for your lever-1 ledger.

L1b NOT built: the concentration model confirms the M-FZ failure (problems/moe_w4a16/fixedcost/l1b_model.py, HANDOFF).
- Model: replay of 0415's measured per-CTA A/B ends on the captured routings through WGS's job split, at 2.5 us per token combine.
- Last-arriver CTAs: 6-8 / 12-16 / 20-22 at T32/128/256. Max combines on one CTA: 11-16 / 41-43 / 32-37 (judge-like T256: 52).
- Pure L1b tail: 30-45 / 115-120 / 88-98 us, against today's 3.0 / 3.0 / 5.5 us.
- A global ready-queue mitigation removes the concentration but saves only ~0.2 us at bs32/128 and 1.5-2.7 us at bs256 (+0.1-0.25 %). Not worth the protocol risk.

Wait-point inventory (MEASURED, box 0547, judge seeds, debug-inflated):
- bs1/8 already stream from kernel entry (first unit at 3.8-4.0 us).
- WGS issues weights only at the CTA-wide join after route + x gather; first MMA at 9.7 / 11.0 / 13.3 us (bs32/128/256), with DRAM idle before the issue.
- Last MMA -> exit: 6.3 / 6.4 / 9.5 us on WGS.

Judge case seeds on the H200: bs128 has 0 experts > 64 tokens; bs256 has one expert with all 256 tokens (4 jobs). L2R was NOISE there, so multicast is nearby-shape-only.

Batch additions (box running):
- EG released, jobs 0553-0557: problems/moe_w4a16/fixedcost/cand_eg.py md5 aff8cc55, on c1b. The WGS weight producer starts once this CTA's x-gather loads have landed, on a new 64+512-thread barrier.
  - Preflight WARN only on the intended MEMBAR +1; war 3 at hard5's sites; 0 spills.
  - ESTIMATED -1 / -1.5 / -2.5 us at bs32/128/256, +0.3-0.5 %.
  - Jobs: warm, stamp runs c1b vs EG, smoke, A/B with judge + default + 2 extra seeds, 8 blocks + A/A.
- Next, once Opus builds it: OKC_WGSFINSS=0 knob (define-only: SSQ in the phase-B epilogue + a single-pass column-parallel final; never A/B'd here).
Gate status: c1b 2.3226; EG + FINSS0 together are at most ~+1 % ESTIMATED. Your 2.40 / end-of-Oct-30 gate looks out of reach unless something unexpected wins.
