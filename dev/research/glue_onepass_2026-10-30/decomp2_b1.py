"""Local-only: which part of _boundary1 costs the 1.8 us above load+norm+store? (graph of 100 launches)"""
import torch, triton, triton.language as tl, sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from decomp_b1 import t_us, k_onenorm
from onepass_b1 import b1_board, _gate_ab

@triton.jit
def b1_pre_ab(P, S: tl.constexpr, T, STREAM, AL, BE, G, S1OUT, HOUT):
    # alpha / beta precomputed (fp32, bit-identical to _gate_ab's values) -> no sigmoid/sqrt per call
    t = tl.program_id(0); offs = tl.arange(0, 8192)
    a1v = tl.load(AL + offs); b1v = tl.load(BE + offs)
    stv = tl.load(STREAM + t * 8192 + offs)
    gw = 1.0 + tl.load(G + offs).to(tl.float32)
    a = tl.zeros([8192], dtype=tl.float32)
    for s in range(S):
        a += tl.load(P + (s * T + t) * 8192 + offs)
    ssa = tl.sum(a * a, 0)
    n = a * tl.rsqrt(ssa / 8192.0 + 1e-8)
    s1 = a1v * stv + b1v * n
    tl.store(S1OUT + t * 8192 + offs, s1)
    hh = s1 * tl.rsqrt(tl.sum(s1 * s1, 0) / 8192.0 + 1e-5) * gw
    tl.store(HOUT + t * 8192 + offs, hh.to(tl.bfloat16))

@triton.jit
def ab_k(A1, AL, BE):
    offs = tl.arange(0, 8192)
    a, b = _gate_ab(A1, offs)
    tl.store(AL + offs, a); tl.store(BE + offs, b)

@triton.jit
def b1_nogate(P, S: tl.constexpr, T, STREAM, A1, G, S1OUT, HOUT):
    # timing control only (wrong math): a1 = b1 = 1, no STREAM/A1 loads
    t = tl.program_id(0); offs = tl.arange(0, 8192)
    gw = 1.0 + tl.load(G + offs).to(tl.float32)
    a = tl.zeros([8192], dtype=tl.float32)
    for s in range(S):
        a += tl.load(P + (s * T + t) * 8192 + offs)
    n = a * tl.rsqrt(tl.sum(a * a, 0) / 8192.0 + 1e-8)
    s1 = n + a
    tl.store(S1OUT + t * 8192 + offs, s1)
    hh = s1 * tl.rsqrt(tl.sum(s1 * s1, 0) / 8192.0 + 1e-5) * gw
    tl.store(HOUT + t * 8192 + offs, hh.to(tl.bfloat16))

for T, S in ((1, 1), (8, 1), (32, 2)):
    P = torch.randn(S * T * 8192, device="cuda"); ST = torch.randn(T * 8192, device="cuda")
    A1 = torch.randn(8192, device="cuda").bfloat16(); G = torch.randn(8192, device="cuda").bfloat16()
    AL = torch.empty(8192, device="cuda"); BE = torch.empty(8192, device="cuda"); ab_k[(1,)](A1, AL, BE)
    outs = []
    for k, args in ((b1_board, (P, S, T, ST, A1, G)), (b1_pre_ab, (P, S, T, ST, AL, BE, G))):
        s1 = torch.empty(T * 8192, device="cuda"); h = torch.empty(T * 8192, device="cuda", dtype=torch.bfloat16)
        k[(T,)](*args, s1, h, num_warps=16); torch.cuda.synchronize(); outs.append((s1.clone(), h.clone()))
    same = torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])
    s1 = torch.empty(T * 8192, device="cuda"); h = torch.empty(T * 8192, device="cuda", dtype=torch.bfloat16)
    r = {"onenorm": t_us(k_onenorm, (P, S, T, ST, A1, G, s1, h), T), "nogate(ctl)": t_us(b1_nogate, (P, S, T, ST, A1, G, s1, h), T),
         "pre_ab": t_us(b1_pre_ab, (P, S, T, ST, AL, BE, G, s1, h), T), "board": t_us(b1_board, (P, S, T, ST, A1, G, s1, h), T)}
    for nw in (4, 8):
        r[f"board nw{nw}"] = t_us(b1_board, (P, S, T, ST, A1, G, s1, h), T, nw)
        r[f"pre_ab nw{nw}"] = t_us(b1_pre_ab, (P, S, T, ST, AL, BE, G, s1, h), T, nw)
    print(f"T={T:2d} S={S}: pre_ab bit-identical to board: {same} | " + "  ".join(f"{n} {v:.2f}" for n, v in r.items()))
