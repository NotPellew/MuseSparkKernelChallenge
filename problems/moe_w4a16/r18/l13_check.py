import random
_TGT = (6, 7, 8, 15)
POS = [[[0] * 4 for _ in range(2)] for _ in range(4)]
for _h in range(2):
    for _b in range(4):
        t = _TGT[_b] + 16 * _h
        POS[0][_h][_b] = t
        POS[1][_h][_b] = t - 3
        POS[2][_h][_b] = (t - 6) if _b < 3 else (t - 1)
        POS[3][_h][_b] = (t + 3) if _b < 3 else (t - 2)
POS13 = [[[0] * 4 for _ in range(2)] for _ in range(4)]
for _h in range(2):
    for _b in range(4):
        t = _TGT[_b] + 16 * _h
        POS13[0][_h][_b] = t - 2
        POS13[1][_h][_b] = t - 6
        POS13[2][_h][_b] = (t - 12) % 32
        POS13[3][_h][_b] = (t - 8) % 32 if _b == 0 else t
assert sorted(p for o in POS13 for h in o for p in h) == list(range(32)), sorted(p for o in POS13 for h in o for p in h)
M32 = 0xFFFFFFFF
def rotl(q, s): return ((q << s) | (q >> (32 - s))) & M32
def dq11(q):
    M, MM, MS = 0x81C081C0, 0x01C001C0, 0x80008000
    return (q & M, (q << 3) & M & M32, (((q << 6) & MM) | ((q << 1) & MS)) & M32, (((q >> 3) & MM) | ((q << 2) & MS)) & M32)
def dq13(q):
    M = 0x81C081C0
    return ((q << 2) & M & M32, (q << 6) & M & M32, rotl(q, 12) & M, (q & 0x81808180) | (rotl(q, 8) & 0x00400040))
def pack(codes, pos):   # codes[o][half] 4-bit
    w = 0
    for o in range(4):
        for h in range(2):
            for b in range(4):
                w |= ((codes[o][h] >> b) & 1) << pos[o][h][b]
    return w
for _ in range(20000):
    codes = [[random.randrange(16) for h in range(2)] for o in range(4)]
    assert dq11(pack(codes, POS)) == dq13(pack(codes, POS13)), codes
print("L13 == L11 on 20000 random words")
print("POS13", POS13)
