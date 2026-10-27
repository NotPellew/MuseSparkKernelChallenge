import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xcompile import xcompile, HERE
import moe_dev as M

sig = dict(a_ptr="*bf16", w_ptr="*u8", sf_ptr="*i16", gs_ptr="*fp32", out_ptr="*bf16",
           sorted_ptr="*i32", bexp_ptr="*i32", total_ptr="*i32",
           N="i32", K="i32", n_routes="i32", up_off="i32",
           stride_am="i32", stride_we="i64", stride_wn="i32", stride_se="i64", stride_sn="i32", stride_om="i32")
attrs = {}
cfgs = [
    # (gated, swap, wbf16, asm, BM, BN, BK, nw, ns)
    (1, 0, 0, 1, 128, 128, 128, 8, 3),
    (1, 1, 0, 1, 128, 128, 128, 8, 3),
    (1, 1, 0, 1, 64, 128, 128, 4, 3),
    (0, 0, 0, 1, 128, 128, 128, 8, 3),
    (0, 1, 0, 1, 64, 128, 128, 4, 3),
    (0, 0, 1, 0, 128, 256, 64, 8, 3),
    (1, 0, 1, 0, 128, 128, 64, 8, 3),
]
for g, sw, wb, asm, bm, bn, bk, nw, ns in cfgs:
    s = dict(sig)
    if wb:
        s["w_ptr"] = "*bf16"
    ce = dict(GATED=bool(g), GATHER=bool(g), SCATTER=not g, SWAP=bool(sw), WBF16=bool(wb), ASM=bool(asm), BM=bm, BN=bn, BK=bk)
    name = f"g{g}sw{sw}wb{wb}_{bm}x{bn}x{bk}w{nw}s{ns}"
    try:
        info, _ = xcompile(M._moe_gemm_kernel, s, ce, num_warps=nw, num_stages=ns,
                           dump=os.path.join("/tmp/pf_xc", name), nodiv=("n_routes",))
        print(name, info)
    except Exception as e:
        print(name, "ERR", type(e).__name__, str(e)[:300])
