#!/usr/bin/env python3
"""Stamp-probe copies (measurement only) of c1b and of the RR v3 candidate, with the fixedcost lab's OKC_DEBUG/OKC_STX stamps
(fixedcost/make_stx.py, reused unchanged) plus two extra stamps on the x-producer's phase-B doneAs wait:
dbg[G*8 + c*16 + 9] = ns spent in the doneAs spin, dbg[... + 10] = spin iterations. Writes stx_c1b_rr.py and stx_rr3.py here.
  python3 make_stx_rr.py"""
import os, re, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
FC = os.path.join(HERE, "..", "fixedcost")
sys.path.insert(0, FC)
import make_stx  # noqa: E402

JOBS = [("unitready/cand_push_c1b.py", "stx_c1b_rr.py", False), ("reread_sonnet/cand_reread_sonnet3.py", "stx_rr3.py", True)]
WAIT_OLD = "      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }"
WAIT_NEW = """      if (pb && !(OKC_WGSX & 8)) {
        unsigned long long _t0 = 0; int _sp = 0;
        if (OKC_DEBUG && OKC_STX) _t0 = gtimer();
        while (ld_acquire(p.doneAs + j * 16 + st) < 8) { __nanosleep(32); ++_sp; }
        if (OKC_DEBUG && OKC_STX && p.dbg && _sp) {
          atomicAdd(p.dbg + gridDim.x * 8 + blockIdx.x * 16 + 9, gtimer() - _t0);
          atomicAdd(p.dbg + gridDim.x * 8 + blockIdx.x * 16 + 10, (unsigned long long)_sp);
        }
      }"""
for src, outname, _ in JOBS:
    t = open(os.path.join(HERE, "..", src), encoding="utf-8").read()
    t = re.sub(r'name=f"okc_moe_w4a16_(c1b|rrs3)_\{tag\}_sm\{arch\}"', 'name=f"okc_moe_w4a16_c1b_{tag}_sm{arch}"', t)
    assert t.count(WAIT_OLD) == 1
    t = t.replace(WAIT_OLD, WAIT_NEW)
    tmp = os.path.join(tempfile.mkdtemp(), "src.py")
    open(tmp, "w", encoding="utf-8").write(t)
    make_stx.HERE = HERE
    sys.argv = ["make_stx.py", tmp, outname]
    make_stx.main()
