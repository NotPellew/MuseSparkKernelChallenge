import os, sys, re, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xcompile import xcompile, HERE
spec = importlib.util.spec_from_file_location("cand", os.path.join(HERE, sys.argv[1]))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
sig = dict(a_ptr="*bf16", w_ptr="*u8", sf_ptr="*fp8e4nv", gs_ptr="*fp32", out_ptr="*bf16",
           sorted_ptr="*i32", bexp_ptr="*i32", total_ptr="*i32", N="i32", K="i32", n_routes="i32", up_off="i32",
           stride_am="i32", stride_we="i64", stride_wn="i32", stride_se="i64", stride_sn="i32", stride_om="i32")
for spec_ in sys.argv[2:]:
    which, bm, bn, bk, sw, nw, ns = map(int, spec_.split(","))
    g = which == 1
    ce = dict(GATED=g, GATHER=g, SCATTER=not g, SWAP=bool(sw), WBF16=False, ASM=True, BM=bm, BN=bn, BK=bk)
    name = f"/tmp/pf_xc/full_{spec_.replace(',', '_')}"
    info, _ = xcompile(M._moe_gemm_kernel, sig, ce, num_warps=nw, num_stages=ns, nodiv=("n_routes",), dump=name)
    tt = open(name + ".ttgir").read()
    ptx = open(name + ".ptx").read()
    print(spec_, f"regs={info['regs']} spill={info['spill']} smem={info['smem']//1024}K", "pend:", re.findall(r"pendings = (\d+)", tt),
          "st.shared:", ptx.count("st.shared"), "ld.shared:", ptx.count("ld.shared"), "shfl:", ptx.count("shfl.sync"))
