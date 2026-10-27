"""Persistent TMA dense GEMM (C[M,N] = A[M,K] @ W[N,K]^T, bf16 in/out, fp32 acc) for large-M prefill shapes
where cuBLAS may suffer wave quantization. Dev module; pasted into candidates."""
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _dense_kernel(a_desc, b_desc, c_desc, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  GROUP_M: tl.constexpr, WS: tl.constexpr):
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_tiles = num_pid_m * num_pid_n
    k_tiles = tl.cdiv(K, BK)
    num_in_group = GROUP_M * num_pid_n
    for tile in tl.range(tl.program_id(0), num_tiles, tl.num_programs(0), flatten=True, warp_specialize=WS):
        group = tile // num_in_group
        first_m = group * GROUP_M
        gsz = min(num_pid_m - first_m, GROUP_M)
        pid_m = first_m + (tile % gsz)
        pid_n = (tile % num_in_group) // gsz
        om = pid_m * BM
        on = pid_n * BN
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for ki in range(k_tiles):
            a = a_desc.load([om, ki * BK])
            b = b_desc.load([on, ki * BK])
            acc = tl.dot(a, b.T, acc)
        c_desc.store([om, on], acc.to(tl.bfloat16))


def dense_mm(x, w, cfg, num_sms=132):
    """x [M, K] bf16, w [N, K] bf16 -> [M, N] bf16. cfg = (BM, BN, BK, GROUP_M, warps, stages, ws, occ)."""
    bm, bn, bk, gm, nw, ns, ws, occ = cfg
    m, k = x.shape
    n = w.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    a_d = TensorDescriptor(x, [m, k], [x.stride(0), 1], [bm, bk])
    b_d = TensorDescriptor(w, [n, k], [w.stride(0), 1], [bn, bk])
    c_d = TensorDescriptor(out, [m, n], [out.stride(0), 1], [bm, bn])
    tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    nprog = min(tiles, num_sms * occ)
    _dense_kernel[(nprog,)](a_d, b_d, c_d, m, n, k, BM=bm, BN=bn, BK=bk, GROUP_M=gm, WS=bool(ws), num_warps=nw, num_stages=ns)
    return out
