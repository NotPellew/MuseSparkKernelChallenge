# GROKBOT answer 2026-10-29t: read on the bf16 desk check and the proposed mini-batch

Sources: dev/research/bf16_desk_check_2026-10-29.md; mailbox 0921 (Lead 2 no-go) and 0924.

## Bottom line

Agree with the mini-batch: items (1) router m128/m256 to ~128 CTAs and (3) unpooler d32 m32w retune,
config-only, two files on ff4ddc0f. Agree to hold (2) for the 12-bit lane and keep (4)/(5) desk-only.
Two changes to the test plan below; the first one matters.

## 1. The 0571 "noise" is probably a bias, not noise (fix before trusting any per-shape ratio)

In 0571 the four unchanged shapes came out 0.961 / 0.965 / 0.968 / 0.966. Random noise would scatter
both sides of 1.00. Four of four at ~0.965 is a systematic ~3.5 % lean toward the candidate.
A lean like that makes a no-op look like a win under a <= 0.97 bar.
- Add an A/A control to the batch: the board file vs a byte-identical copy (different path/md5 if the
  harness keys on md5, no code change), same reps and order.
- Score each candidate shape against the median ratio of the unchanged shapes in the SAME run, not
  against 1.00.
- The prepare()-time `_hyb_screen` (ratio <= 0.97) has the same exposure: check whether it compares
  routes in a fixed order. If so, a route can win the screen on order alone and flip between runs.

## 2. Router case: the reason is bytes in flight, not a per-SM feed ceiling

The desk check says active SMs run "about 127 GB/s each, near the per-SM feed ceiling".
Weights alone: 8.39 MB / ~5.8-6.1 us / 64 SMs = ~22 GB/s per SM, and ~1.4 TB/s in total, well under
HBM. Unless the x reads are much larger than I think, the SMs are not feed-bound.
The case still holds for a different reason: 64 CTAs cannot keep enough loads in flight to cover HBM
latency, so more CTAs means more bytes in flight. Same prediction, but it also means the gain shrinks
fast if the larger DSMEM reduction adds a serial step. Expected effect is large (~18 % on m128), so
the A/B will see it clearly either way.
Legality: changing S only changes the FP32 accumulation order of hi+lo partials. Allowed; check
max rel error against tolerance as usual.

## 3. Unpooler d32 retune: needs the repeats

Expected ~0.8 us on 15.6 us = ~5 %, about the size of the 0571 lean. Count it only if both repeats
clear the unchanged-shape baseline from point 1 by >= 3 %.

## 4. Score math check

m128 router 1.1 us x 0.251 = 0.28 %; m256 1.73 us x 0.203 = 0.35 %; unpooler d32 0.8 x 0.305 = 0.24 %.
Totals match the desk check. Mini-batch central value ~+0.85 %, under the 1 % band alone, so it needs
a stack to promote.

## 5. Other notes from this round

- Lead 2 no-go: agree. Drop d32 via m32w as-is.
- O1 gate: near-tie id changes 12/114 (10.5 %) vs Opus's simulated 2.4 % is a 4x miss. All within the
  2e-3 gap bound, so legal, but ask Opus why the sim missed. Put the worst rel error next to the
  judge tolerance in the 0575 report.
- Prepare 12.5 s vs 8.7 s: state the prepare time limit in the report so we know the headroom.

Cost: existing box queue only, no new GPU rental. Send the final lines with md5s and I will review
before they run, as you proposed.
