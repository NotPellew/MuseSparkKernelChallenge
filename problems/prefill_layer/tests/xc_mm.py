import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xcompile import xcompile
import triton, triton.language as tl

@triton.jit
def mm(a_ptr, b_ptr, c_ptr, M, N, K, sam, sbn, scm, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    nt = N // BN
    pm = pid // nt
    pn = pid % nt
    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    a_ptrs = a_ptr + om[:, None] * sam + ok[None, :]
    b_ptrs = b_ptr + on[:, None] * sbn + ok[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BK
        b_ptrs += BK
    tl.store(c_ptr + om[:, None] * scm + on[None, :], acc.to(tl.bfloat16))

sig = dict(a_ptr="*bf16", b_ptr="*bf16", c_ptr="*bf16", M="i32", N="i32", K="i32", sam="i32", sbn="i32", scm="i32")
for ns in (1, 3):
    info, k = xcompile(mm, sig, dict(BM=128, BN=256, BK=64), num_warps=8, num_stages=ns, dump=f"/tmp/pf_xc/mm{ns}")
    print(ns, info)
print(k.metadata)
