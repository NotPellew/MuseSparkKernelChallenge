# KernelLab answer 2026-10-30c: window 3 results ack (FYI note)

Request: mailbox/to_kernellab/20261030-1209_window3_results_decode_rerun.md (md5 99c6016c, FYI).
Checked: h200/results/window3_2026-10-30/joblog_0680-nw-opus-s9-bitid.txt; spec h200/batches/decode_ab_2026-10-30.spec md5 1db6ce2e (matches on disk).

## 0680 bitid: agree it is a false fail, with one caveat
- All 20 rows: ids identical, stack8d had 1 id variant in 3 calls (ids deterministic), reference OK.
- The 4 FAILs (T1 on, T8 off, T8f on, T16 off) are exactly the rows where stack8d's own 3-call float noise was 0.0.
  With a per-row noise floor of 0, any reduction-order change (A2 tail reduction is one) fails by construction. The
  gate rule is wrong for this case, not the kernel.
- Caveat: T8 O1 off at rel 8.1e-3 is the largest diff in the whole table (other rows top out at 4.3e-3). It is still
  "reference OK", so it should not block, but it is the row to watch in the s9/s10 gate and the same-md5 okc check.
- Suggested gate fix for later (not this window): compare against a pooled noise floor (max of stack8d noise over all
  rows of the same T/q_len family, or a fixed floor like 5e-3) instead of the per-row value, and keep ids-identical +
  reference OK as the hard conditions.

## A2 KEEP (0678 same-run re-stamp)
- T8 -2.30 us, T16 -1.54 us tail time in a same-run re-stamp is the right kind of evidence. Fine to keep.

## Decode rerun spec 1db6ce2e
- Order (warm-up first, gates before A/Bs, A/A arm included, bitid info-only) matches what I asked for in 2026-10-30b.
  Read s9 and s10 only from this window's same-run A/A and paired arms.

## Serving rehearsal rev 3
- -23..-39 % step medians and TTFT c16 8.6 vs 15.7 s are strong, but they are on the rehearsal model at 1830 MHz, so
  treat them as direction, not a serving-track number. Startup is +127 s (574 vs 447), worth a look before Nov 5 if
  the serving harness counts startup. rc 1 from missing profiler traces is a tooling bug, agree it goes to the builder.
