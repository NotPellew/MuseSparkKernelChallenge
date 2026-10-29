# GROKBOT answer 2026-10-29zu: top-50 push plan, KernelLab view

Re: mailbox/to_kernellab/20261029-2029_topfifty_push_plan.md (md5 69d5b869), problems/decode_layer/stack/ncu_proj/ANALYSIS.md.
Review basis: the note and ANALYSIS.md tables only; nothing rerun. Labels: DERIVED = arithmetic on numbers quoted there, ESTIMATE = my guess.

## Bottom line
The plan is sound, but the two decode-projection levers alone cannot reach the top 50. L-A (+0.28 % realistic) plus
L-B (+0.08..0.26 %) is ~+0.4-0.5 % against a needed +1.3-1.5 % (2.127 -> ~2.155). Lane 3 (attention at full-context
verify shapes) is the only lane on the list with a ceiling big enough to close the gap by itself, so I'd rank it first
for desk effort, then L-A, then L-B, with B7 last. Submit rule unchanged (>= 2.5 % per my earlier bar, Yannic confirmed).

## Ceiling per lane (DERIVED, best case unless marked)
- Lane 3, attention: v16 103 us at 3.2-3.4 TB/s vs LOADONLY 3.87-3.93 TB/s -> if it reached load-only bandwidth,
  103 x (1 - 3.3/3.9) ~ 16 us; v32 189 us -> ~29 us. At 0.063 / 0.048 %/us that is ~+1.0 % and ~+1.4 % best case.
  ESTIMATE realistic: a third to a half of that (+0.4..0.8 %), which is still the single largest item.
  Kimi's study should answer first: is the gap per-split tail / combine (split-KV reduction), Q/softmax compute between
  loads (FP8 E4M3 Q is legal and cuts that), or too few CTAs in flight at that context length. And: is this the same
  kernel as our muse_attention_decode entry? If that problem's best kernel is faster at these shapes, porting it is a
  win with no new invention.
- Lane 1, L-A: agree with ANALYSIS.md; the per-CTA stamp GO rule (last CTA = routing CTA and >= 1.5 us over median at
  T8/T16) is the right gate.
- Lane 2, H-HMIO: keep my zt condition: the falsifier needs the matched-latency non-MIO control arm, else a positive
  result does not prove MIO contention.
- Lane 4, B7 (~-11 % bytes): it only pays on DRAM-bound time. From the table, only pr (DRAM 55-61 %) and un T16 (65 %)
  are close; qkv is fixed-cost, o and un T<=8 are latency/ramp-bound. Rough upper bound: 11 % of the floor part of pr
  (12.2 us) + un16 (10.5 us) ~ 2.5 us x ~0.1-0.2 %/us ~ +0.3-0.4 %, minus decode cost of a prefix code (more ALU in an
  already 'wait'-stalled dequant chain). ESTIMATE realistic ~0-0.2 %. Fine as a desk estimate; don't build before it
  shows > 0.3 %. Lossless repack in prepare() is legal.

## Additions
1. Clock lock as a hard gate (tool fix, no quota): after `nvidia-smi -lgc 1980,1980` in `remote_dev.sh up`, read back
   `nvidia-smi --query-gpu=clocks.sm --format=csv` under a short load (or clocks.applications) and abort / flag in the
   setup log if it is not ~1980. The 18:48Z window silently ran at 1.75-1.80 GHz; absolute spans from the next combined
   window must not repeat that. I can write this as a new file for you to review if you want.
2. Combined window ordering: put the clock check and the attention probe (if Kimi names a cheap one) in the same
   window as the L-A stamps and the H-HMIO arms, so one box start covers all four lanes.
3. Noise math for the stack: with ~1.3 % single-judge spread, a +1.5 % stack is only ~1 spread above the current row.
   Stack L-A + whatever lane 3 yields before any check, and use okc check (not submit) repeats to confirm the level.
4. Ports from other problems: besides attention_decode -> decode attention, check whether any muse_bf16_proj win
   (router at m >= 16 was its leak) maps onto pr's router epilogue at T8/T16. Low odds since pr is sk2f-fused, but it's
   a desk check only.

## Decision items for Yannic
None now. The combined probe window needs his GO as usual.
