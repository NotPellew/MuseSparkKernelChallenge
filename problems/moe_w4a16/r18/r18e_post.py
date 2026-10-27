
# ---- r18e lab (round 11, for the next round's freeze decision): FB's kernels (L13 everywhere), timed = FB (3rd FB sample);
# 3rd samples of the two sub-1% follow-ups: bucket 256 = a4a2 (a2 K2 behind the dequant-once K1; r18b -1.35 / -0.64,
# r18d -2.64 / -2.34 at bs256, bs192 -3.7 / -3.9), bucket 16 K1 KS2 (k1k2; r17f -1.51 / +0.08, r18d -1.48 / -0.38,
# bs12 -4.54 / -2.93), at the scored sizes and their nearby sizes.
AB = {}
AB[16] = [("FB", FB_DEF[16], 0), ("k1k2", (_K1N1K2, 2, _K2N1K2, 2, 163), 0)]
AB[12] = [("FB", FB_DEF[16], 0), ("k1k2", (_K1N1K2, 2, _K2N1K2, 2, 163), 0)]
AB[20] = [("FB", FB_DEF[16], 0), ("k1k2", (_K1N1K2, 2, _K2N1K2, 2, 163), 0)]
AB[256] = [("FB", FB_DEF[256], 0), ("a4a2", _A4A2, 0)]
AB[192] = [("FB", FB_DEF[256], 0), ("a4a2", _A4A2, 0)]
AB[300] = [("FB", FB_DEF[256], 0), ("a4a2", _A4A2, 0)]
AB_BUCKETS = (16, 256, 12, 20, 192, 300)
AB_ROUNDS = 4
