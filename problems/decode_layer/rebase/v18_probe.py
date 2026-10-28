"""Component probe (H200 dev box): the bf16 hybrid's v18 kernels (dev/r13_hybrid/cand_r13_hybrid_frozen.py, v18 =
github.com/NathenFernandes/muse-bf16-proj @ 86aff75e, MIT) vs the cuBLAS calls the vjeux decode layer makes at T > 32,
on the decode layer's own weights. Cold-L2 graph replays, both sides alternated, median paired ratio (v18 / cuBLAS).

  qkv  : torch.mm(x, W.T)                       (bf16 out, kernel_fn)
  o, un: torch.mm(x, W.T, out_dtype=float32)    (dense(): fp32 partial; v18 returns bf16, which SGLang also does)
  pr   : torch.mm(h, cat[pooler, hi, lo].T, fp32) vs v18 pooler (bf16) + v18 router (fp32)

usage: python3 problems/decode_layer/rebase/v18_probe.py [m,m,...]
"""
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))
import local_check as lc  # noqa: E402
import reference  # noqa: E402


def gr(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    g.replay()
    torch.cuda.synchronize()
    return g, out


def main():
    ms = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "64,128,200,256").split(",")]
    hyb = lc.load_module(os.path.join(REPO, "dev/r13_hybrid/cand_r13_hybrid_frozen.py"))
    ns = hyb._hyb_load()
    W = reference.generate_weights(reference.WEIGHTS_SEED)
    w5 = {k: W[k].detach().clone().contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")}
    st18 = ns["prepare"](w5)
    torch.cuda.synchronize()
    fn18 = ns["kernel_fn"]
    hi = W["router"].float().to(torch.bfloat16)
    lo = (W["router"].float() - hi.float()).to(torch.bfloat16)
    pr = torch.cat([W["pooler"], hi, lo], 0).contiguous()
    flush = torch.ones(64 * 1024, 1024, device="cuda")
    sink = torch.empty(1024, device="cuda")
    dev = torch.device("cuda")
    g0 = torch.Generator(device=dev).manual_seed(5)

    def v18(layer, x, n):
        return fn18({"x": x, "config": {"layer": layer, "m": x.shape[0], "n": n, "k": x.shape[1]}}, st18)

    def timed(g):
        torch.sum(flush, dim=0, out=sink)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        return a, b
    for m in ms:
        xq = (torch.randn(m, 8192, generator=g0, device=dev) * 0.5).to(torch.bfloat16)
        xo = (torch.randn(m, 1024, generator=g0, device=dev) * 0.5).to(torch.bfloat16)
        xu = (torch.randn(m, 4096, generator=g0, device=dev) * 0.5).to(torch.bfloat16)
        cases = {
            "qkv": (lambda: torch.mm(xq, W["qkv_gate"].t()), lambda: v18("qkv_gate", xq, 2304),
                    xq.double() @ W["qkv_gate"].double().T),
            "o": (lambda: torch.mm(xo, W["o"].t(), out_dtype=torch.float32), lambda: v18("o", xo, 8192),
                  xo.double() @ W["o"].double().T),
            "un": (lambda: torch.mm(xu, W["unpooler"].t(), out_dtype=torch.float32), lambda: v18("unpooler", xu, 8192),
                   xu.double() @ W["unpooler"].double().T),
            "pr": (lambda: torch.mm(xq, pr.t(), out_dtype=torch.float32),
                   lambda: (v18("pooler", xq, 4096), v18("router", xq, 256)), None),
        }
        for name, (fa, fb, ref) in cases.items():
            ga, oa = gr(fa)
            gb, ob = gr(fb)
            err = ""
            if ref is not None:
                e = float((ob.double() - ref).norm() / ref.norm())
                err = f" v18 rel {e:.1e}"
            ta, tb, r = [], [], []
            for i in range(60):
                ev = {}
                for k, g in ((0, ga), (1, gb)) if i % 2 == 0 else ((1, gb), (0, ga)):
                    ev[k] = timed(g)
                torch.cuda.synchronize()
                x = ev[0][0].elapsed_time(ev[0][1]) * 1e3
                y = ev[1][0].elapsed_time(ev[1][1]) * 1e3
                ta.append(x)
                tb.append(y)
                r.append(y / x)
            print(f"m={m:4d} {name:4s} cuBLAS {statistics.median(ta):7.2f} us  v18 {statistics.median(tb):7.2f} us  "
                  f"v18/cuBLAS {statistics.median(r):.4f} (raw, replay cost incl.){err}", flush=True)
    print("V18 PROBE DONE", flush=True)


if __name__ == "__main__":
    main()
