"""C prototype (local-only): _boundary1 with its two dependent RMS reductions merged into ONE reduction.
s1 = a1*st + b1*n, n = a*r, r = rsqrt(sum(a^2)/D + 1e-8)
sum(s1^2) = sum(X^2) + 2 r sum(X*Y) + r^2 sum(Y^2),  X = a1*st, Y = b1*a   -> all four sums in one pass.
S1OUT is computed exactly as the board does (bit-identical); only hh's rsqrt argument is reassociated."""
import torch, triton, triton.language as tl, sys

@triton.jit
def _gate_ab(G, offs):
    w = tl.load(G + offs).to(tl.float32) / 0.3
    beta = tl.sigmoid(w)
    alpha = tl.sqrt(tl.maximum(tl.sigmoid(-w) * (1.0 + beta), 1e-3))
    return alpha, beta

@triton.jit
def b1_board(P, S: tl.constexpr, T, STREAM, A1, G, S1OUT, HOUT):
    t = tl.program_id(0); offs = tl.arange(0, 8192)
    a1v, b1v = _gate_ab(A1, offs)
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
def _add4(a0, a1, a2, a3, b0, b1, b2, b3):
    return a0 + b0, a1 + b1, a2 + b2, a3 + b3

@triton.jit
def b1_onepass(P, S: tl.constexpr, T, STREAM, A1, G, S1OUT, HOUT, TUP: tl.constexpr = False):
    t = tl.program_id(0); offs = tl.arange(0, 8192)
    a1v, b1v = _gate_ab(A1, offs)
    stv = tl.load(STREAM + t * 8192 + offs)
    gw = 1.0 + tl.load(G + offs).to(tl.float32)
    a = tl.zeros([8192], dtype=tl.float32)
    for s in range(S):
        a += tl.load(P + (s * T + t) * 8192 + offs)
    x = a1v * stv; y = b1v * a
    if TUP:
        saa, sxx, sxy, syy = tl.reduce((a * a, x * x, x * y, y * y), 0, _add4)
    else:
        saa = tl.sum(a * a, 0); sxx = tl.sum(x * x, 0); sxy = tl.sum(x * y, 0); syy = tl.sum(y * y, 0)
    r = tl.rsqrt(saa / 8192.0 + 1e-8)
    s1 = a1v * stv + b1v * (a * r)                       # = the board's s1, same op order
    tl.store(S1OUT + t * 8192 + offs, s1)
    ss1 = tl.maximum(sxx + 2.0 * r * sxy + (r * r) * syy, 0.0)
    hh = s1 * tl.rsqrt(ss1 / 8192.0 + 1e-5) * gw
    tl.store(HOUT + t * 8192 + offs, hh.to(tl.bfloat16))

def run(T, S, nw):
    g = torch.Generator(device="cuda").manual_seed(T * 7 + S)
    P = torch.randn(S * T * 8192, device="cuda", generator=g)
    ST = torch.randn(T * 8192, device="cuda", generator=g)
    A1 = (torch.randn(8192, device="cuda", generator=g) * 0.5).bfloat16()
    G = (torch.randn(8192, device="cuda", generator=g) * 0.1).bfloat16()
    outs = {}
    for name, k in (("board", b1_board), ("onepass", b1_onepass)):  # onepass = 4 independent tl.sum (TUP=False)
        s1 = torch.empty(T * 8192, device="cuda"); h = torch.empty(T * 8192, device="cuda", dtype=torch.bfloat16)
        k[(T,)](P, S, T, ST, A1, G, s1, h, num_warps=nw); torch.cuda.synchronize()
        outs[name] = (s1.clone(), h.clone())
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for _ in range(100): k[(T,)](P, S, T, ST, A1, G, s1, h, num_warps=nw)
        for _ in range(3): gr.replay()
        torch.cuda.synchronize()
        ts = []
        for _ in range(30):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record(); gr.replay(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 10.0)  # us/launch
        ts.sort(); outs[name + "_us"] = ts[len(ts) // 2]
    s1b, hb = outs["board"]; s1o, ho = outs["onepass"]
    dh = (hb.float() - ho.float()).abs()
    rel = (dh.norm() / hb.float().norm()).item()
    print(f"T={T:3d} S={S} nw={nw}: s1 bit-identical={torch.equal(s1b, s1o)}  h: mismatching bf16 {int((hb != ho).sum())}/{hb.numel()} "
          f"max|d| {dh.max().item():.3g} relL2 {rel:.2e} | local us/launch board {outs['board_us']:.3f} onepass {outs['onepass_us']:.3f} "
          f"delta {outs['board_us'] - outs['onepass_us']:+.3f}")

for T, S in ((1, 1), (1, 2), (8, 1), (16, 1), (32, 2)):
    run(T, S, 16)
