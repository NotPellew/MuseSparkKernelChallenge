import os, sys, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xcompile import xcompile, HERE
import triton, triton.language as tl
spec = importlib.util.spec_from_file_location("cand", os.path.join(HERE, "cand_sweep1.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
_decode = M._decode

@triton.jit
def _load_w_nat(w_base, sf_base, rows, k0, stride_wn, stride_sn, BK: tl.constexpr, ASM: tl.constexpr):
    """original nibble order: byte j = e[2j] | e[2j+1] << 4 -> [BN, BK] natural order."""
    BN: tl.constexpr = rows.shape[0]
    G: tl.constexpr = BK // 16
    g3 = tl.arange(0, G)[None, :, None]
    i3 = tl.arange(0, 8)[None, None, :]
    r3 = rows[:, None, None]
    p = tl.load(w_base + r3 * stride_wn + (k0 // 2 + g3 * 8 + i3))  # [BN, G, 8] bytes
    s = tl.load(sf_base + rows[:, None] * stride_sn + (k0 // 16 + tl.arange(0, G))[None, :])  # [BN, G] e4m3
    s = (s.to(tl.float32) * (2.0 ** 118)).to(tl.bfloat16)
    s = tl.broadcast_to(s[:, :, None], (BN, G, 8))
    w_lo, w_hi = _decode(p, s, s, ASM)
    w = tl.join(w_lo, w_hi)  # [BN, G, 8, 2]
    return tl.reshape(w, (BN, BK))

@triton.jit
def k_nat(a_ptr, w_ptr, sf_ptr, out_ptr, K, stride_am, stride_wn, stride_sn, stride_om,
          SWAP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    rows = pid * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    if SWAP:
        acc = tl.zeros((BN, BM), dtype=tl.float32)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + (k0 + kk)[None, :])
        w = _load_w_nat(w_ptr, sf_ptr, rows, k0, stride_wn, stride_sn, BK, True)
        if SWAP:
            acc = tl.dot(w, tl.trans(a), acc)
        else:
            acc = tl.dot(a, tl.trans(w), acc)
    if SWAP:
        tl.store(out_ptr + offs_m[None, :] * stride_om + rows[:, None], acc.to(tl.bfloat16))
    else:
        tl.store(out_ptr + offs_m[:, None] * stride_om + rows[None, :], acc.to(tl.bfloat16))

sig = dict(a_ptr="*bf16", w_ptr="*u8", sf_ptr="*fp8e4nv", out_ptr="*bf16", K="i32", stride_am="i32", stride_wn="i32", stride_sn="i32", stride_om="i32")
for sw, bm, bn, bk, nw, ns in ((1, 128, 128, 128, 8, 3), (0, 128, 128, 128, 8, 3), (1, 64, 128, 64, 4, 4)):
    name = f"/tmp/pf_xc/nat_sw{sw}_{bm}x{bn}x{bk}"
    info, k = xcompile(k_nat, sig, dict(SWAP=bool(sw), BM=bm, BN=bn, BK=bk), num_warps=nw, num_stages=ns, dump=name)
    tt = open(name + ".ttgir").read()
    import re
    print(sw, bm, bn, bk, info, "pend:", re.findall(r"pendings = (\d+)", tt), "cvt_big:", len(re.findall(r"convert_layout[^\n]*tensor<%dx%d" % (bn, bk), tt)), "local_alloc:", tt.count("local_alloc"))
