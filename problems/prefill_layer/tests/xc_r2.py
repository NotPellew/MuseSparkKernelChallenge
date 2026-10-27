"""Cross-compile (sm_90a) every MoE GEMM config the r2 sweep can pick, plus the dequant kernel variants."""
import importlib.util, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xcompile import xcompile, HERE
path = sys.argv[1]
spec = importlib.util.spec_from_file_location("cand", path)
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
sig = dict(a_ptr="*bf16", w_ptr="*u8", sf_ptr="*fp8e4nv", gs_ptr="*fp32", out_ptr="*bf16",
           sorted_ptr="*i32", bexp_ptr="*i32", total_ptr="*i32",
           N="i32", K="i32", n_routes="i32", up_off="i32",
           stride_am="i32", stride_we="i64", stride_wn="i32", stride_se="i64", stride_sn="i32", stride_om="i32")
jobs = []
for tb in M.T_BUCKETS:
    jobs += [(1, 0, c) for c in M._gemm1_cfgs(tb)] + [(2, 0, c) for c in M._gemm2_cfgs(tb)]
    if tb >= M.DEQ_MIN_T:
        jobs += [(1, 1, c) for c in M._deq_cfgs(1, tb)] + [(2, 1, c) for c in M._deq_cfgs(2, tb)]
seen = set()
bad = 0
for which, wb, c in jobs:
    if (which, wb, c) in seen:
        continue
    seen.add((which, wb, c))
    bm, bn, bk, sw, nw, ns, asm = c[:7]
    gm = c[7] if len(c) > 7 else 1
    s = dict(sig)
    if wb:
        s["w_ptr"] = "*bf16"
    g = which == 1
    ce = dict(GATED=g, GATHER=g, SCATTER=False, SWAP=bool(sw), WBF16=bool(wb), ASM=bool(asm), BM=bm, BN=bn, BK=bk, GM=gm)
    try:
        info, _ = xcompile(M._moe_gemm_kernel, s, ce, num_warps=nw, num_stages=ns, nodiv=("n_routes",))
        flag = " SMEM>227K" if info["smem"] > 232448 else ""
        bad += bool(flag) or bool(info.get("err"))
        print(f"g{which}{'d' if wb else 't'} {M._fmt_cfg(c):24s} regs={info['regs']} spill={info['spill']} smem={info['smem']//1024}K wgmma={info['wgmma']}{flag}", flush=True)
    except Exception as e:
        bad += 1
        print(f"g{which}{'d' if wb else 't'} {M._fmt_cfg(c)} ERR {type(e).__name__} {str(e)[:200]}", flush=True)
dsig = dict(w_ptr="*u8", sf_ptr="*fp8e4nv", out_ptr="*bf16", cnt_ptr="*i32", K="i32", RPE="i32")
for br, bk, nw in M.DEQ_VARIANTS:
    for skip in (False, True):
        try:
            info, _ = xcompile(M._dequant_kernel, dsig, dict(BR=br, BK=bk, ASM=True, SKIP=skip), num_warps=nw, num_stages=1)
            print(f"deq {br}x{bk}w{nw} skip={skip} regs={info['regs']} spill={info['spill']} smem={info['smem']//1024}K", flush=True)
        except Exception as e:
            bad += 1
            print(f"deq {br}x{bk}w{nw} ERR {type(e).__name__} {str(e)[:200]}", flush=True)
print("XC OK" if not bad else f"XC {bad} BAD")
