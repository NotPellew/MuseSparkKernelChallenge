"""r18: FB = a candidate file with the L13 code layout replacing L11 everywhere (dequant13 in task_body, POS13 in the
repack). usage: python r18/freeze_r18_l13.py <in.py> <out.py>   (from problems/moe_w4a16)"""
import sys
src = open(sys.argv[1]).read()


def rep(old, new, count=1):
    global src
    assert src.count(old) == count, (src.count(old), old[:100])
    src = src.replace(old, new)


L = 2
exec(open("r18/l13_patches.py").read())
rep("""# Layout L11: output o (0..3: a0,a1,a2,a3), half (lo/hi bf16), code bit b (0 m, 1 e0, 2 e1, 3 sign) -> word bit.""",
    """# Layout L13 (r18; L11 before): output o (0..3: a0,a1,a2,a3), half (lo/hi bf16), code bit b (0 m, 1 e0, 2 e1, 3 sign)
# -> word bit; decoded by dequant13 (a0 = (q << 2) & M, a1 = (q << 6) & M, a2 = rotl(q, 12) & M,
# a3 = (q & 0x81808180) | (rotl(q, 8) & 0x00400040)).""")
rep("""        POS[0][_h][_b] = t
        POS[1][_h][_b] = t - 3
        POS[2][_h][_b] = (t - 6) if _b < 3 else (t - 1)
        POS[3][_h][_b] = (t + 3) if _b < 3 else (t - 2)""",
    """        POS[0][_h][_b] = t - 2
        POS[1][_h][_b] = t - 6
        POS[2][_h][_b] = (t - 12) % 32
        POS[3][_h][_b] = (t - 8) % 32 if _b == 0 else t""")
i = src.index('bucket 4 = the previous bucket-8 entry."""')
src = src[:i] + ('bucket 4 = the previous bucket-8 entry.\nr18 L13: the NVFP4 code bits re-placed within each 32-bit word (lossless) so the dequant takes 9 integer ops\n'
                 'instead of 11."""') + src[i + len('bucket 4 = the previous bucket-8 entry."""'):]
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2])
