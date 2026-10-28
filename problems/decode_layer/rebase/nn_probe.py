"""NN-layout probe (H200): vjeux's T > 32 cuBLAS calls with the weight as stored ([N, K] row-major -> W.t() view, TN)
vs the same product with a prepare-time transposed copy W_T = W.t().contiguous() ([K, N] row-major, NN). Same BF16
values (a lossless permutation), same FP32 accumulation in cuBLAS; output dtype exactly as vjeux's call site:
  qkv  torch.mm(x, W.t())                 bf16 out   (kernel_fn)
  o    torch.mm(x, W.t(), out_dtype=f32)             (dense)
  un   torch.mm(x, W.t(), out_dtype=f32)             (dense)
  pr   torch.mm(h, cat[pooler, hi, lo].t(), out_dtype=f32)  (dense)
Cold-L2 graph replays, alternated, median; plus max |diff| vs the TN result and rel L2 vs an FP64 product.

usage: python3 problems/decode_layer/rebase/nn_probe.py [m,m,...]
"""
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reference  # noqa: E402


def main():
    ms = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "33,48,64,96,128,160,200,256,300,384").split(",")]
    W = reference.generate_weights(reference.WEIGHTS_SEED)
    hi = W["router"].float().to(torch.bfloat16)
    lo = (W["router"].float() - hi.float()).to(torch.bfloat16)
    mats = {"qkv": (W["qkv_gate"], None), "o": (W["o"], torch.float32), "un": (W["unpooler"], torch.float32),
            "pr": (torch.cat([W["pooler"], hi, lo], 0).contiguous(), torch.float32)}
    mats_t = {k: v[0].t().contiguous() for k, v in mats.items()}
    dev = torch.device("cuda")
    flush = torch.ones(64 * 1024, 1024, device=dev)
    sink = torch.empty(1024, device=dev)
    g0 = torch.Generator(device=dev).manual_seed(7)

    def gr(fn):
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = fn()
        g.replay()
        torch.cuda.synchronize()
        return g, out
    for m in ms:
        line = []
        for name, (w, od) in mats.items():
            wt = mats_t[name]
            x = (torch.randn(m, w.shape[1], generator=g0, device=dev) * 0.5).to(torch.bfloat16)
            if od is None:
                fa, fb = (lambda: torch.mm(x, w.t())), (lambda: torch.mm(x, wt))
            else:
                fa, fb = (lambda: torch.mm(x, w.t(), out_dtype=od)), (lambda: torch.mm(x, wt, out_dtype=od))
            ga, oa = gr(fa)
            gb, ob = gr(fb)
            ref = x.double() @ w.double().T
            ea = float((oa.double() - ref).norm() / ref.norm())
            eb = float((ob.double() - ref).norm() / ref.norm())
            ta, tb, r = [], [], []
            for i in range(50):
                ev = {}
                for k, g in (((0, ga), (1, gb)) if i % 2 == 0 else ((1, gb), (0, ga))):
                    torch.sum(flush, dim=0, out=sink)
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    g.replay()
                    b.record()
                    ev[k] = (a, b)
                torch.cuda.synchronize()
                x0 = ev[0][0].elapsed_time(ev[0][1]) * 1e3
                x1 = ev[1][0].elapsed_time(ev[1][1]) * 1e3
                ta.append(x0)
                tb.append(x1)
                r.append(x1 / x0)
            line.append(f"{name} TN {statistics.median(ta):6.2f} NN {statistics.median(tb):6.2f} "
                        f"r {statistics.median(r):.3f} (rel {ea:.1e}/{eb:.1e})")
        print(f"m={m:4d} | " + " | ".join(line), flush=True)
    print("NN PROBE DONE", flush=True)


if __name__ == "__main__":
    main()
