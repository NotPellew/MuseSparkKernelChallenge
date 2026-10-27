"""CPU only: the package's dispatch table equals the board file's.

  * bucket_of (the readable thresholds), bucket_of_log (the definition the table was tuned with) and the board's `_pick` give the same
    bucket for every bs in 1..8192;
  * for every bucket the board's DEFAULTS entry (kernels, CTAs per SM, pdl field = dataflow on/off + flush window) decodes to the
    package's TABLE entry; the board's two safety fallbacks (fallback3, generic-scale) decode to PORTABLE / GENSCALE;
  * every kernel the TABLE names is instantiated in csrc/moe_w4a16_ext.cu.

usage: OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python -I dev/upstream/moe_w4a16/tests/test_dispatch_vs_board.py
"""
from __future__ import annotations

import math
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import common as C
from muse_moe import dispatch

board_src = open(C.BOARD).read()
PICK = "min(BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))"
assert PICK in board_src, "the board's _pick line changed"
const = C.board_constants()
variants = C.ext_variants()
bad = 0

assert const["BS_CHUNK"] == dispatch.BS_CHUNK
assert tuple(sorted(const["DEFAULTS"])) == dispatch.BUCKETS == tuple(sorted(dispatch.TABLE))
for bs in range(1, 8193):
    b_board = min(dispatch.BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))   # the board's line
    if not (dispatch.bucket_of(bs) == dispatch.bucket_of_log(bs) == b_board):
        bad += 1
        print(f"BUCKET MISMATCH bs {bs}: thresholds {dispatch.bucket_of(bs)}, log {dispatch.bucket_of_log(bs)}, board {b_board}")
print(f"bucket_of == bucket_of_log == board _pick for bs 1..8192: {'OK' if not bad else 'FAIL'}")

for b, (k1, c1, k2, c2, pdl) in const["DEFAULTS"].items():
    nw, ks, rb, nt8, dss, adapt, minb = k1
    n1 = C.board_name((nw, ks, rb, nt8, dss, 1, minb, 0, adapt), variants)
    nw, ks, rb, nt8, dss, adapt, minb = k2
    n2 = C.board_name((nw, ks, rb, nt8, dss, 0, minb, 0, adapt), variants)
    df = (int(pdl) >> 1) & 31            # bit 0: dataflow on, bit 4: lazy flush (r17 DFL)
    fl = int(pdl) >> 6                   # flush window
    assert int(pdl) & 1, "every board entry PDL-launches K2"
    assert df in (0, 17), df
    want = dispatch.Entry(n1, n2, c1, c2, fl if df else 0)
    got = dispatch.TABLE[b]
    ok = want == got
    bad += not ok
    print(f"bucket {b:5d}: board {k1[1:5]}/{c1} + {k2[1:5]}/{c2} pdl {pdl:3d} -> {n1} + {n2} FL{want.dfl}   package {'==' if ok else '!= ' + str(got)}")

# the board's safety fallbacks: fallback3 (smem does not fit) and the generic-scale pair (non-fast scales)
fb3 = (C.board_name((8, 4, 1, 1, 1, 1, 3, 0, 0), variants), C.board_name((8, 4, 1, 1, 1 + 256 * 2, 0, 3, 0, 0), variants), 3, 3, 0)
gs = (C.board_name((8, 2, 1, 2, 2, 1, 2, 1, 0), variants), C.board_name((8, 2, 1, 2, 2 + 256 * 2, 0, 2, 1, 0), variants))
ok = (fb3 == (dispatch.PORTABLE.k1, dispatch.PORTABLE.k2, dispatch.PORTABLE.ctas1, dispatch.PORTABLE.ctas2, dispatch.PORTABLE.dfl)
      and gs == dispatch.GENSCALE)
bad += not ok
print(f"fallback3 -> PORTABLE, generic-scale pair -> GENSCALE: {'OK' if ok else 'FAIL'}  ({fb3[:2]}, {gs})")

used = {n for e in dispatch.TABLE.values() for n in (e.k1, e.k2)} | {dispatch.PORTABLE.k1, dispatch.PORTABLE.k2, *dispatch.GENSCALE}
missing = used - set(variants)
unused = set(variants) - used
bad += bool(missing)
print(f"all {len(used)} table kernels instantiated: {'OK' if not missing else 'MISSING ' + str(missing)}; instantiated but not in the table: {sorted(unused)}")
print("test_dispatch_vs_board:", "PASS" if not bad else f"FAIL ({bad})")
sys.exit(1 if bad else 0)
