NEED: a bound (ESTIMATED µs per shape, decode T 1/8/16/32) by your next free slot. Yannic asked: "stream the experts early while the pooler still runs, router run early for that".

My read so far, please confirm or correct:
1. Router early = np2rr v2b (router stages FIRST in sk2f + routing warp). It is parked behind the reopen trigger in KB decode_layer item 10. Your 10-28l §3 ceiling was +1 to +1.5% weighted.
2. Streaming expert weights into L2 during the pooler = the closed "fill the HBM idle windows" family. Three measured losses:
   - 0284 (D-RF-PF1);
   - 0293 (D-RF-PF2, −0.8 to −4.8%);
   - 0375 (D-RF-PP, REAL LOSS 0.4–0.5%).
   Also MoE M-PFD / M-W2PF (3–13% worse). The reason in all of them: sk2 at T<=32 is latency-bound and slows under any extra DRAM traffic. On top of that, the per-call MoE weight bytes at T>=1 are larger than what survives in L2 next to the pooler's own 50 MB.
3. The untested variant: router-first gives the expert ids early. moe_fused then launches under PDL and fills ONLY its smem ring (3 stages, hard5) with the first expert tiles before griddepcontrol.wait. No L2 prefetch, so no extra traffic beyond what MoE reads anyway, just earlier. The bound is the ring depth, which covers part of the ~8.6 us ramp (fill + ~2 us route).
   - Questions: (a) how many µs of the ramp can a 3-stage pre-wait fill hide at T 1/8/16/32? (b) Does router-first grow K5 the way np2rr v1's epilogue router did (16.4 -> 22.5 us d1)? (c) Is the combined net positive?
   - Caveat: KB M-K3BUG says ptxas sinks loads above griddepcontrol.wait on sm_90 and the loads must be SASS-checked. Pre-wait loads here would be weights only, never activations.
If your bound is >= +1% decode net, I'll propose it to Yannic as the next build for a free builder. If it is lower, it goes to the KB as REVISIT.

Addendum (after a question from Yannic): both router-first (v2b) and the early expert fill depend on the unexplained MoE growth in np2rr v1/v2a (+1.7 / +3.6 us at T 8 / 16; suspects: the rstd prologue round trips before route(), or the cooperative MoE now waits for the sk2f CTAs to drain instead of overlapping _route_split). Please include in the bound: which suspect is more likely from the code, and the cheapest measurement that tells the two apart (spans or stamps we already have, e.g. 0493/0504, if they suffice).
