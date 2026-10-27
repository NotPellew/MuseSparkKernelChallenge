"""o10f = cand_o10e_frozen.py + the o9j prepare-budget fix (o9/make_o9j.py, o10-lineage estimates) + the LAB13 winners
of check R11-1 ba9cba4a5f0c49c3 (o10/cand_o10e_lab13.py, 1.7244x; in-layer paired A/B, graph replay, cold L2,
8 order-alternated rounds, every candidate reference-checked) by the decision rules in NOTES.md:
  * DF bucket 16 (d16s / d16f): DF OFF (pdl field 1, the same DFL kernels = the lab's "dfoff": d16s 169.2 -> 167.4,
    d16f 266.7 -> 266.0 us; rule "drop any DF bucket with dfl worse than dfoff"). T8 keeps DF (v1s dfoff x0.980,
    v1f x1.004: dfl better over the bucket); T128 / T256 keep DF (dfoff x0.964 / 0.985 / 0.966 / 0.962).
  * T32 (d32s / d32f): the MS table's DFL entry (DF on, FL 2) instead of the r14 "M" kernels (O8_PLANS mk1 / mk2):
    212.6 -> 212.3, 386.9 -> 383.2 us (geo x1.0056 >= the 0.5% rule). The two M variants are then no longer
    instantiated (MS build 15 -> 13 variants; the 13 kept kernels' code is unchanged).
  * Everything else measured as the file already has it: TU + merge_tu at T128f / T256f (x1.010 / x1.018 vs static
    merge_t; x1.18 / x1.18 at mixed spread), T256s WV9 BN64 OVL s4 + merge_t (best of 4), T128s sl2 (wvs8 x1.002 <
    the 3% rule).
usage: python o11/make_o10f.py <cand_o10e_frozen.py> <out.py>"""
import hashlib
import os
import subprocess
import sys
import tempfile

BASE_MD5 = "10015febb27e4a9b8a453fb330b71d0d"  # cand_o10e_frozen.py
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
base_path, out_path = sys.argv[1:3]
assert hashlib.md5(open(base_path, "rb").read()).hexdigest() == BASE_MD5, "base changed"

tmp = tempfile.mktemp(suffix=".py")
subprocess.run([sys.executable, os.path.join(HERE, "o9", "make_o9j.py"), base_path, tmp, "--any-base"], check=True)
src = open(tmp).read()
os.unlink(tmp)


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:160])
    return s.replace(old, new)


# ---- LAB13 winner 1: DF off at bucket 16 (same DFL kernels, pdl field 1)
src = rep(src, '''    16: ((8, 4, 2, 1, 67110913, 0, 2), 2, (8, 2, 2, 1, 67127809, 0, 2), 2, 163),
''', '''    16: ((8, 4, 2, 1, 67110913, 0, 2), 2, (8, 2, 2, 1, 67127809, 0, 2), 2, 1),  # o10f: DF off (LAB13 R11-1)
''')

# ---- LAB13 winner 2: T32 runs the MS table's DFL entry (the r14 M kernels of O8_PLANS are dropped)
src = rep(src, '''for _b, _u in O9H_PLANS.items():
    DEFAULT_PLANS[_b].update(_u)
''', '''for _b, _u in O9H_PLANS.items():
    DEFAULT_PLANS[_b].update(_u)
# Round o10f FROZEN (LAB13 check R11-1 ba9cba4a5f0c49c3, in-layer paired A/B): T32 takes the MS table's r17 DFL entry
# (d32s x1.002, d32f x1.010 vs the r14 M kernels of O8_PLANS); bucket 16's DF is off in _ms_DEFAULTS (d16s x1.011).
O10F_PLANS = {32: {'mk1': None, 'mk2': None}}
for _b, _u in O10F_PLANS.items():
    DEFAULT_PLANS[_b].update(_u)
''')

# ---- header note
src = rep(src, '''Frozen: TUNE = False uses the plans of check 992e125e98454438's in-prepare sweep (DEFAULT_PLANS below).
''', '''Round o10f (o11/make_o10f.py): cand_o10e_frozen.py + the o9j prepare budget (every build, a9 self-check and warm-up
bucket admitted against PREP_DEADLINE_S with the remaining mandatory work reserved; mandatory board-route builds
first) + LAB13 R11-1's winners (MS DF off at bucket 16; T32 on the MS table's DFL entry).

Frozen: TUNE = False uses the plans of check 992e125e98454438's in-prepare sweep (DEFAULT_PLANS below).
''')

open(out_path, "w").write(src)
print(out_path, hashlib.md5(src.encode()).hexdigest())
