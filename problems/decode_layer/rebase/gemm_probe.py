"""Where does v18's T > 32 gain come from? Per (layer, m): cold-L2 graph-replay median (raw, incl. replay cost) of
  mm32   torch.mm(x, W.T, out_dtype=float32)   (vjeux dense() above T = 32: o, unpooler, pooler+router)
  mm16   torch.mm(x, W.T)                       (vjeux kernel_fn qkv above T = 32)
  lin    F.linear(x, W)
  sgl    sglang _bf16_gemm_dispatch_impl(x, W, None)   (SGLang's own BF16 GEMM dispatch, what the baseline runs)
  v18    the bf16 hybrid's v18 kernel_fn
and the kernel names each one launches (torch profiler).

usage: python3 problems/decode_layer/rebase/gemm_probe.py [m,m,...]
"""
import os
import statistics
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))
import local_check as lc  # noqa: E402
import reference  # noqa: E402


def main():
    ms = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "64,128,200,256").split(",")]
    from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl as sgl
    hyb = lc.load_module(os.path.join(REPO, "dev/r13_hybrid/cand_r13_hybrid_frozen.py"))
    ns = hyb._hyb_load()
    W = reference.generate_weights(reference.WEIGHTS_SEED)
    w5 = {k: W[k].detach().clone().contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")}
    st18 = ns["prepare"](w5)
    torch.cuda.synchronize()
    dev = torch.device("cuda")
    flush = torch.ones(64 * 1024, 1024, device=dev)
    sink = torch.empty(1024, device=dev)
    g0 = torch.Generator(device=dev).manual_seed(5)

    def gr(fn):
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        g.replay()
        torch.cuda.synchronize()
        return g

    def names(fn):
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        return sorted({e.name()[:60] for e in prof.profiler.kineto_results.events()
                       if e.device_type() == torch.autograd.DeviceType.CUDA})

    for m in ms:
        for layer, k in (("qkv_gate", 8192), ("o", 1024), ("unpooler", 4096), ("pooler", 8192)):
            w = W[layer]
            x = (torch.randn(m, k, generator=g0, device=dev) * 0.5).to(torch.bfloat16)
            fns = {
                "mm32": lambda: torch.mm(x, w.t(), out_dtype=torch.float32),
                "mm16": lambda: torch.mm(x, w.t()),
                "lin": lambda: F.linear(x, w),
                "sgl": lambda: sgl(x, w, None),
                "v18": lambda: ns["kernel_fn"]({"x": x, "config": {"layer": layer, "m": m, "n": w.shape[0], "k": k}}, st18),
            }
            gs = {n: gr(f) for n, f in fns.items()}
            ts = {n: [] for n in fns}
            order = list(fns)
            for r in range(40):
                for n in (order if r % 2 == 0 else order[::-1]):
                    torch.sum(flush, dim=0, out=sink)
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    gs[n].replay()
                    b.record()
                    torch.cuda.synchronize()
                    ts[n].append(a.elapsed_time(b) * 1e3)
            med = {n: statistics.median(v) for n, v in ts.items()}
            print(f"m={m:4d} {layer:9s} " + "  ".join(f"{n} {med[n]:6.2f}" for n in fns), flush=True)
            if m in (128, 256):
                for n in ("mm16", "sgl", "v18"):
                    print(f"        {n}: {names(fns[n])}", flush=True)
    print("GEMM PROBE DONE", flush=True)


if __name__ == "__main__":
    main()
