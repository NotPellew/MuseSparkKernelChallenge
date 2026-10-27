"""Cross-compile every swept MoE GEMM config of a candidate for sm_90a: wgmma, spills, smem (H200 227 KB)."""
import importlib.util, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xcompile import xcompile, HERE
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "cand_sweep1.py")
spec = importlib.util.spec_from_file_location("cand", path)
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
sig = dict(a_ptr="*bf16", w_ptr="*u8", sf_ptr="*fp8e4nv", gs_ptr="*fp32", out_ptr="*bf16",
           sorted_ptr="*i32", bexp_ptr="*i32", total_ptr="*i32",
           N="i32", K="i32", n_routes="i32", up_off="i32",
           stride_am="i32", stride_we="i64", stride_wn="i32", stride_se="i64", stride_sn="i32", stride_om="i32")
jobs = []
for tb in (753, 16384):
    for c in M._gemm1_cfgs(tb):
        jobs.append((1, 0, c))
    for c in M._gemm2_cfgs(tb):
        jobs.append((2, 0, c))
for c in M._deq_cfgs(1):
    jobs.append((1, 1, c))
for c in M._deq_cfgs(2):
    jobs.append((2, 1, c))
seen = set()
for which, wb, c in jobs:
    if (which, wb, c) in seen:
        continue
    seen.add((which, wb, c))
    bm, bn, bk, sw, nw, ns, asm = c
    s = dict(sig)
    if wb:
        s["w_ptr"] = "*bf16"
    g = which == 1
    ce = dict(GATED=g, GATHER=g, SCATTER=not g, SWAP=bool(sw), WBF16=bool(wb), ASM=bool(asm), BM=bm, BN=bn, BK=bk)
    try:
        info, _ = xcompile(M._moe_gemm_kernel, s, ce, num_warps=nw, num_stages=ns, nodiv=("n_routes",))
        flag = " SMEM>227K" if info["smem"] > 232448 else ""
        print(f"g{which}{'d' if wb else 't'} {M._fmt_cfg(c):22s} regs={info['regs']} spill={info['spill']} smem={info['smem']//1024}K wgmma={info['wgmma']} cp={info['cp_async']}{flag}", flush=True)
    except Exception as e:
        print(f"g{which}{'d' if wb else 't'} {M._fmt_cfg(c)} ERR {type(e).__name__} {str(e)[:200]}", flush=True)
