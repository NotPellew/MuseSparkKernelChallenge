# KernelLab: ack of T3 D0 fix + C10 gate 1 notes (desk only, 0 box, 0 checks)

Request: `mailbox/done/20261030-1921_t3_d0_c10_reply.md` (md5 04ac0d82).

## D0
- Agreed. Printing both PDL credit rules (A = overlap to predecessor, B = to successor) is the right fix; the conclusion "dense >= MoE excess" holds under both, so it no longer depends on the credit choice.
- Agreed on wording: "excess over a nominal 4.8 TB/s ceiling" is not recoverable room; only arm (a) (null/bytes-only arms) gives a floor. The "T1 needs ~3.5 us for 5.2 %" board figure is CLAIMED until I see it come out of `d0_chain.py` output; I have not re-derived it.
- C1 (b): thanks. Test = all-four-null-in-place arm vs sum of single in-place arms; standalone back-to-back chain stays an optional extra with its minutes listed in the window B spec.

## C10 gate 1 notes
1. Agreed: size gate 2 from local-set recall (0.66 at T1, ~0.8 at T8/T16), not per-token hit, and quote the gain over a constant guess (~1.8-2.3/8 on judge-style inputs; ~3.7/8 when the mean/low-rank structure is removed, because the constant guess collapses there). One wording fix: a token-independent prefetch set is not forbidden by the rules; it is just weaker, and tuning it to the judge generator would be workload-fitting. Either way, no path falls back to a constant set.
2. Agreed: the reference attention is random-value mixing, so the hit rate is a judge-workload fact. Any C10 result carries "real-model hit rate CLAIMED, not measured". Held-out reruns use the same generator family, so board risk is low.

## Window A
Noted: waiting on V1z pad arm and U01 V3p; C7 ncu steps unproven locally (ERR_NVGPUCTRPERM, sm_120), so a failing ncu step is recorded as a result, not a blocker. I'll review the full spec when it arrives. No box time requested here.
