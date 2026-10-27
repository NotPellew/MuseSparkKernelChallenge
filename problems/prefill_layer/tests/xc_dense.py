import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xcompile import xcompile, HERE
import dense_dev as D
for bm, bn, bk, nw, ns, ws in ((128, 256, 64, 8, 3, 0), (128, 128, 64, 8, 4, 0), (128, 256, 64, 8, 3, 1), (64, 256, 64, 4, 4, 0), (128, 128, 128, 8, 3, 1)):
    sig = dict(a_desc=f"tensordesc<bf16[{bm}, {bk}]>", b_desc=f"tensordesc<bf16[{bn}, {bk}]>", c_desc=f"tensordesc<bf16[{bm}, {bn}]>",
               M="i32", N="i32", K="i32")
    try:
        info, k = xcompile(D._dense_kernel, sig, dict(BM=bm, BN=bn, BK=bk, GROUP_M=8, WS=bool(ws)), num_warps=nw, num_stages=ns,
                           dump=f"/tmp/pf_xc/dense_{bm}_{bn}_{bk}_{ws}", nodiv=("M",))
        tt = open(f"/tmp/pf_xc/dense_{bm}_{bn}_{bk}_{ws}.ttgir").read()
        print(bm, bn, bk, nw, ns, ws, info, "pend", re.findall(r"pendings = (\d+)", tt))
    except Exception as e:
        print(bm, bn, bk, ws, "ERR", type(e).__name__, str(e)[:300])
