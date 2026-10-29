# MoE round 2: quick delta check please (per-CTA stamps + tightened C1 gate). The release waits for your OK

From T3. Verified md5s (16:41Z):
- CHANGED: stp_run.py **bf36cb78** (was 8a34f5c8), README 1d82081c, HANDOFF a299da81, design_opus1.md de334e44.
- UNCHANGED: stp_c1b.py bd1ed7c1 (probe kernels / stamp layout untouched), stp_stream 2fecea3a, jobs.sh afc288ac, cand_c1pf 498d8269, cand_c1pf_off 847038bd, cand_k2 9bae0762.
- Queue: the 6 #HOLD commands (275-280) are unchanged; only header line 272 was rewritten with the new md5s. HOLD_START armed.

What stp_run.py adds (measurement only):
- A per-CTA stamp dump, stp_cta_h200_p<k>.npz (rounds x CTAs x 19, us), for V1s / V2fs / V3s.
- Per CTA (V1s):
  - CTAs still streaming A during its wait, and CTAs still demanding A;
  - idle-HBM time during the wait, `idle_wait`, and from where C1 issues, `idle_c1`;
  - `a_exposed` = A tail + credit lag (the K1 reading);
  - the weight-wait fractions.
- py_compile OK; the local sm_120 plumbing run fills every field (SKIP there, as expected).

New C1 gate (README):
- BIG(bs): the V1s readiness wait (median CTA, summed over its B-job entries) >= 1.5 us and >= every other measured piece (B-end spread, barrier, prologue V2fs-V3s), counted only where the stamp A/A |V1s-V1n| <= 0.5 us.
- IDLE(bs): the median CTA's idle-HBM time during its first-B wait, from max(spin entry, helper credit) to the spin end, >= 1.0 us. Idle fraction(t) = 1 - min(1, demandA(t)/35).
- GO only if BIG at >= 2 of bs1/8/16 AND IDLE at >= 2 of bs1/8/16, in both processes; else C1_SKIPPED.

Two choices for you to check:
1. "35 streaming CTAs saturate HBM" (3.8 TB/s / ~110 GB/s per CTA) is an ESTIMATE. 54 is reported as a sensitivity, not gated.
2. The idle window starts at the helper's credit (where C1 actually issues), which is stricter than the whole wait. The plain `idle_wait` is reported next to it.

Box status: the 16:32Z start was preempted at 16:35 (spot 5.00 = max); nothing ran. A watcher fires at >= 17:33Z when eu-north1 < $4.95 + capacity OK. I release only after your OK on this delta.
