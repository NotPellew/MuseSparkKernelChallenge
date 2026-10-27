"""o10a: port of the MoE track's r16 FA freeze (problems/moe_w4a16/cand_r16_fa.py, 02:05 UTC 10-25, unchecked there)
into a decode_layer frozen file: the bs1 MoE bucket's K2 becomes KS8 x RB2 (8, 8, 2, 1, 18945, adapt 0, minb 2) at
2 CTAs/SM instead of (8, 4, 1, 1, 18945, 0, 3) at 3 CTAs/SM. MoE labs C5 + LA (in-prepare, paired, FULL K1+K2+K3):
-0.75 / -0.77 us mean, -1.6 / -1.65 us median at bs1. In the layer only T1 (d1s, d1f) uses the bs1 bucket.
The variant is the same template the r15 snapshot already compiles for K1 (KS8 x RB2) with gated=0; _ms_setup
compiles only the variants the table needs, so the module keeps 14 variants ((8,4,1,1,18945,3,0) drops out).
usage: python make_o10a.py <base frozen.py> <out.py>"""
import sys

base_path, out_path = sys.argv[1:3]
s = open(base_path).read()

old_k2 = """_ms_K2_SHAPES = (
    (8, 2, 2, 1, 18945, 2, 0),"""
new_k2 = """_ms_K2_SHAPES = (
    (8, 8, 2, 1, 18945, 2, 0),   # o10a: MoE r16 FA (bs1 K2 KS8 x RB2)
    (8, 2, 2, 1, 18945, 2, 0),"""
assert s.count(old_k2) == 1, s.count(old_k2)
s = s.replace(old_k2, new_k2)

old_t = "    1: ((8, 8, 2, 1, 2049, 0, 2), 2, (8, 4, 1, 1, 18945, 0, 3), 3, 1),\n    8: ((8, 4, 2, 1, 2049, 0, 2), 2,"
new_t = ("    1: ((8, 8, 2, 1, 2049, 0, 2), 2, (8, 8, 2, 1, 18945, 0, 2), 2, 1),   # o10a: MoE r16 FA, K2 KS8 x RB2 "
         "(MoE labs C5 + LA: FULL -0.8 mean / -1.6 med us)\n    8: ((8, 4, 2, 1, 2049, 0, 2), 2,")
assert s.count(old_t) == 1, s.count(old_t)
s = s.replace(old_t, new_t)
open(out_path, "w").write(s)
print("wrote", out_path)
