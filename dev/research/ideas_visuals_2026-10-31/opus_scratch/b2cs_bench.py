"""Local directional microbench (RTX 5070 Ti, sm_120): stack10's T<=8 _boundary2 (one program per token, 8192-wide)
vs a column-split variant (grid T x C, no cross-CTA sync: every program recomputes the two per-token scalar reductions
over the NU=1024 live unpooler columns; the s1 tail term Q[t] = sum_{c>=NU} (a2_c s1_c)^2 is either recomputed per
program (csA) or given (csB, as if the upstream kernel that writes s1 also wrote it)).
Base kernel body copied from problems/decode_layer/stack/stack10/cand_stack10.py:14315 (USE_PDL off: no PDL locally).
Timing: CUDA graph of N back-to-back launches, per-launch mean; plus an exactness check vs the base.
usage: dev/gpurun .venv-judge/bin/python <this>"""
import torch, triton, triton.language as tl

@triton.jit
def _gate_ab(A, offs):
    g = tl.load(A + offs).to(tl.float32)
    a = 1.0 / (1.0 + tl.exp(-g))
    return a, 1.0 - a

@triton.jit
def b2_base(P, S: tl.constexpr, T, NU: tl.constexpr, S1, A2, GPOST, GNEXT, SOUT, HOUT):
    t = tl.program_id(0)
    offs = tl.arange(0, 8192)
    m = offs < NU
    gp = 1.0 + tl.load(GPOST + offs).to(tl.float32)
    gn = 1.0 + tl.load(GNEXT + offs).to(tl.float32)
    a2v, b2v = _gate_ab(A2, offs)
    s1v = tl.load(S1 + t * 8192 + offs)
    f = tl.zeros([8192], dtype=tl.float32)
    for s in range(S):
        f += tl.load(P + (s * T + t) * NU + offs, mask=m, other=0.0)
    f = f * gp
    n = f * tl.rsqrt(tl.sum(f * f, 0) / 8192.0 + 1e-8)
    s2 = a2v * s1v + b2v * n
    tl.store(SOUT + t * 8192 + offs, s2)
    hh = s2 * tl.rsqrt(tl.sum(s2 * s2, 0) / 8192.0 + 1e-5) * gn
    tl.store(HOUT + t * 8192 + offs, hh.to(tl.bfloat16))

@triton.jit
def b2_cs(P, S: tl.constexpr, T, NU: tl.constexpr, S1, A2, GPOST, GNEXT, SOUT, HOUT, Q, GIVENQ: tl.constexpr,
          BC: tl.constexpr):
    t = tl.program_id(0)
    c = tl.program_id(1)
    lv = tl.arange(0, NU)                       # live columns (the sliced unpooler output)
    a2l, b2l = _gate_ab(A2, lv)
    s1l = tl.load(S1 + t * 8192 + lv)
    gpl = 1.0 + tl.load(GPOST + lv).to(tl.float32)
    if GIVENQ:
        q = tl.load(Q + t)
    else:                                       # sum over the dead columns, recomputed by every program
        dc = tl.arange(0, 8192)
        a2d, _b = _gate_ab(A2, dc)
        sd = tl.where(dc >= NU, a2d * tl.load(S1 + t * 8192 + dc), 0.0)
        q = tl.sum(sd * sd, 0)
    # own output slice, written before the unpooler-dependent part where it does not depend on it (c > 0)
    co = c * BC + tl.arange(0, BC)
    a2o, b2o = _gate_ab(A2, co)
    s1o = tl.load(S1 + t * 8192 + co)
    gno = 1.0 + tl.load(GNEXT + co).to(tl.float32)
    if c > 0:
        tl.store(SOUT + t * 8192 + co, a2o * s1o)
    # (with PDL the wait would sit here)
    f = tl.zeros([NU], dtype=tl.float32)
    for s in range(S):
        f += tl.load(P + (s * T + t) * NU + lv)
    f = f * gpl
    r1 = tl.rsqrt(tl.sum(f * f, 0) / 8192.0 + 1e-8)
    s2l = a2l * s1l + b2l * (f * r1)
    r2 = tl.rsqrt((tl.sum(s2l * s2l, 0) + q) / 8192.0 + 1e-5)
    if c == 0:
        tl.store(SOUT + t * 8192 + lv, s2l)
        tl.store(HOUT + t * 8192 + lv, (s2l * r2 * (1.0 + tl.load(GNEXT + lv).to(tl.float32))).to(tl.bfloat16))
    else:
        tl.store(HOUT + t * 8192 + co, (a2o * s1o * r2 * gno).to(tl.bfloat16))


def main():
    dev = "cuda"
    torch.manual_seed(0)
    NU = 1024
    print(torch.cuda.get_device_name(), "SMs", torch.cuda.get_device_properties(0).multi_processor_count)
    for T in (1, 8):
        for S in (1, 2, 4):
            P = torch.randn(S, T, NU, device=dev)
            s1 = torch.randn(T, 8192, device=dev)
            A2 = (0.3 * torch.randn(8192, device=dev)).bfloat16()
            gpst = (0.1 * torch.randn(8192, device=dev)).bfloat16()
            gnx = (0.1 * torch.randn(8192, device=dev)).bfloat16()
            a2 = torch.sigmoid(A2.float())
            Q = ((a2[NU:] * s1[:, NU:]) ** 2).sum(1).contiguous()
            outs = {}
            def mk(kind):
                so = torch.empty(T, 8192, device=dev); ho = torch.empty(T, 8192, device=dev, dtype=torch.bfloat16)
                if kind == "base":
                    f = lambda: b2_base[(T,)](P, S, T, NU, s1, A2, gpst, gnx, so, ho, num_warps=16)
                else:
                    C, nw, given = kind
                    f = lambda: b2_cs[(T, C)](P, S, T, NU, s1, A2, gpst, gnx, so, ho, Q, GIVENQ=given,
                                              BC=8192 // C, num_warps=nw)
                return f, so, ho
            kinds = ["base", (8, 4, True), (8, 4, False), (8, 8, True), (4, 8, True), (16, 4, True)]
            res = []
            for kd in kinds:
                f, so, ho = mk(kd)
                f(); torch.cuda.synchronize()
                outs[str(kd)] = (so.clone(), ho.clone())
                N = 64
                g = torch.cuda.CUDAGraph()
                s = torch.cuda.Stream()
                with torch.cuda.stream(s):
                    f()
                    torch.cuda.synchronize()
                    with torch.cuda.graph(g, stream=s):
                        for _ in range(N):
                            f()
                for _ in range(3):
                    g.replay()
                torch.cuda.synchronize()
                ts = []
                for _ in range(15):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
                    ts.append(e0.elapsed_time(e1) * 1000 / N)
                ts.sort()
                res.append((kd, ts[len(ts) // 2]))
            bs, bh = outs["base"]
            line = f"T={T} S={S}: "
            for kd, us in res:
                so, ho = outs[str(kd)]
                es = ((so - bs).norm() / bs.norm()).item()
                eh = ((ho.float() - bh.float()).norm() / bh.float().norm()).item()
                line += f"{kd}: {us:.2f}us (rel s {es:.1e} h {eh:.1e})  "
            print(line, flush=True)

main()
