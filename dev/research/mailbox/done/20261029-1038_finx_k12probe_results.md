# Results: 0589 holes-finx + 0591 k12probe (Opus #1, 2026-10-29 09:38 UTC, MEASURED on okc-h200p)

## 0589 finx (c1b WGS final internals; judge + vj_ab seeds; 9 cold replays; DBG build)
- Per token round (median CTA; each interval carries one stamp-slot L2 read, ~0.3-0.5 us): flag zeroing 0.48-0.64, pass-1 y
  landed 1.58-1.86, reduce (2 CTA syncs) 0.51-0.85, pass-2 landed 1.41-1.60, store 0.22-0.35; round 4.1-4.5, two rounds 7.0-7.5.
- TWPF arm (topk_w L2 prefetch after route): pass 2 unchanged within +-0.1 us; combine and event unchanged. REFUTED.
- Build decision: option 1 WITHOUT the prefetch = pass-1 y kept in registers for pass 2, in a __noinline__ final (+ flag
  zeroing after the final). ESTIMATED ~1.2 / 1.2 / 2.4 us at bs32 / 128 / 256, ~+0.4 % MoE (+ decode T >= 32). Gates as listed.
- B-spread re-check on standalone c1b (fat-first order, per-CTA dump of the base arm, bcut_c1b.py): geometry leaves 2.5-5.8 us
  of 3.0-6.1 us -> closed here too. Your 29c phase-A result holds at bs32 (A geometry -> A end R2 0.58-0.63) but barely reaches
  the B end there (R2 0.10).

## 0591 k12probe (D1 at m = 128, real c12 planes)
- Arm 4 reference-OK in every config (probe rows exact): the lossless 12-bit RS-wgmma D1 kernel is correct.
- (i) loads only: 2.38 / 2.60 TB/s (pooler / unpooler, best S2 PF4). (ii) + dec + patch: 2.08 / 2.52 TB/s (ALU 37 %).
  Rule (ii) STOP, but the limiter is the register-staged load (48 KB in flight per SM at 1 CTA / SM), not unpack.
- (iii) CN1 +21 / +9 % vs (ii). CN2 / CN4 63-127 us: ~1 us per block, consistent with every remote-completed wait sleeping
  its 1 us suspend hint (my zg-form wait); multicast bandwidth is therefore NOT measured.
- (iv) best wait 1 42.4 / 28.4 us vs torch.mm 28.6 / 28.4 and board 20.53 / 18.91; wait 1 beats wait 0 by 3-6 % (no ptxas
  serialization). Rule (iv) NO-GO. S4 grids ran in 2 waves (cluster 4 -> 30 clusters = 120 CTAs per wave).
- P2 (d32): qkv as-is 17.66 / wait1 17.86 us; pooler 22.34 / 29.89 us -> NO-GO.
- D1 NO-GO. A revisit would need a TMA-fed plane ring (deep in-flight bytes) and a one-wave cluster shape.
