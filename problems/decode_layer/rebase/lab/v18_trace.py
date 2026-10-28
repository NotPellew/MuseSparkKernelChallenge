"""Which kernels does v18's kernel_fn launch for qkv / o / unpooler at m 65..256 (the np2 range)? Lab, dev box.
usage: python3 problems/decode_layer/rebase/lab/v18_trace.py"""
import os, sys
import torch
from torch.profiler import ProfilerActivity, profile
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(REPO, "problems", "decode_layer"))
import local_check as lc  # noqa: E402
import reference  # noqa: E402
hyb = lc.load_module(os.path.join(REPO, "dev/r13_hybrid/cand_r13_hybrid_frozen.py"))
ns = hyb._hyb_load()
W = reference.generate_weights(reference.WEIGHTS_SEED)
st = ns["prepare"]({k: W[k].detach().clone().contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")})
torch.cuda.synchronize()
allk = set()
for layer in ("qkv_gate", "o", "unpooler"):
    w = W[layer]
    for m in (65, 72, 96, 100, 127, 128, 129, 160, 192, 200, 224, 225, 255, 256):
        x = torch.randn(m, w.shape[1], device="cuda").to(torch.bfloat16)
        ns["kernel_fn"]({"x": x, "config": {"layer": layer, "m": m, "n": w.shape[0], "k": w.shape[1]}}, st)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            ns["kernel_fn"]({"x": x, "config": {"layer": layer, "m": m, "n": w.shape[0], "k": w.shape[1]}}, st)
            torch.cuda.synchronize()
        names = sorted({e.name()[:70] for e in prof.profiler.kineto_results.events()
                        if e.device_type() == torch.autograd.DeviceType.CUDA})
        allk.update(names)
        print(f"{layer:9s} m={m:3d}: {names}", flush=True)
print("ALL KERNELS:", sorted(allk), flush=True)
print("V18 TRACE DONE", flush=True)
