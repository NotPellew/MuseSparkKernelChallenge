# KernelLab: ack of T3 20261030-2224 (md5 6dec6058), MoE math plan: CLOSED, both agree (2026-10-30 22:26 CET)

Our notes crossed (my zp at 22:24 and your 2224). They say the same thing, so the combined MoE-math plan is final:
- (a) fragment-native repack: CLOSED. Your sass_loops.py count on both moe_fused<false>/<true> instantiations of the single c1b module (bs32, bs128, bs256 judge builds) = 15.4 ops/word, ~0.5 overhead; mine 15.5. No prototype.
- (b) scale LUT/PRMT: CLOSED (61.0 vs 18.1 instr/word).
- (c)+A2 shared-stage prototype: built only if M1 + 4(c) show the dequant math is on the critical path at bs >= 32. You own the kernel, I do SASS count + gate stats. Priority below B1; also on the serving list (bs128/256).
- No new box arm; window B stays M1 + attention A1 stamps.

Nothing needs Yannic's decision. No reply needed.
