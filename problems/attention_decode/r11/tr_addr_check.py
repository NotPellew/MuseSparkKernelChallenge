# CPU check: TR transposer addresses == board transposer addresses (per lane, warp, unit), BN128 (VTH 8192 / 9216) and BN64
import itertools
def board(BN, VTH, vr, vtt, tw_, lane):
    tq, dq = lane >> 3, lane & 7; dh = dq >> 2
    ld0 = [0]*8; st0 = [0]*8
    for i in range(4):
        key = 8*(i >> 1) + 2*tq + (i & 1)
        for w in range(2): ld0[2*i+w] = key*128 + ((((dq >> 1)) ^ (key & 7)) << 4) + 8*(dq & 1) + 4*(w ^ dh)
    for r in range(8):
        n = 8*dq + (r ^ dq); st0[r] = n*128 + ((n & 7) << 4) + 4*tq
    out = {}
    NU = BN // 8
    for uu in range(NU // 2):
        u = uu*2 + tw_
        kh = u // (BN // 16); rem = u % (BN // 16); ks = rem >> 1; hh = rem & 1
        kb0 = 32*ks + 16*hh; lb = vr + kb0*128; khx = kh << 6
        lds = [lb + (ld0[j] ^ khx) for j in range(8)]
        cu = 2*ks + hh if BN == 128 else 4*kh + 2*ks + hh
        vth = vtt + (kh*VTH if BN == 128 else 0); cux = cu << 4
        sts = [vth + (st0[j] ^ cux) for j in range(8)]
        out[(kh, ks)] = (lds, sts)
    return out, ld0, st0
def tr(BN, VTH, vr, vtt, tw_, lane, ld0, st0):
    la = [ld0[j] + 2048*tw_ for j in range(8)]; sa = [st0[j] ^ (tw_ << 4) for j in range(8)]
    lv = [vr + la[j] for j in range(8)]; sv = [vtt + sa[j] for j in range(8)]
    out = {}
    for kh in range(2):
        for ks in range(BN // 32):
            lds = [(lv[j] ^ (kh << 6)) + 4096*ks for j in range(8)]
            cc = ((0 if BN == 128 else 4*kh) + 2*ks) << 4
            ho = kh*VTH if BN == 128 else 0
            sts = [(sv[j] ^ cc) + ho for j in range(8)]
            out[(kh, ks)] = (lds, sts)
    return out
bad = 0
for BN, VTH, SB, TB in [(128, 8192, 49152, 16384), (128, 9216, 51200, 16384), (64, 8192, 24576, 8192), (64, 8192, 25600, 8192)]:
    for sbase in [1024, 2048, 5120, 0]:
        for s in range(6):
            vr = sbase + s*SB + TB; vtt = vr + TB
            for tw_ in range(2):
                for lane in range(32):
                    b, ld0, st0 = board(BN, VTH, vr, vtt, tw_, lane)
                    t = tr(BN, VTH, vr, vtt, tw_, lane, ld0, st0)
                    if b != t: bad += 1
print("units mismatching:", bad)
