"""Local (5070 Ti) cold-L2 graph timing: lzx variants vs lzk configs at m 8/16/32 (indicative only)."""
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import reference  # noqa: E402

ns = {"torch": torch, "time": time, "os": os, "math": math}
for f in ("lzk_core_final.py", "lzx_core.py"):
    exec(compile(open(os.path.join(HERE, f)).read(), f, "exec"), ns)
ns["_lzk_build"](); ns["_lzx_build"]()
ns["LZX_SMEM_MAX"] = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
flush = torch.empty(256 * 2**20 // 4, device="cuda")


def gt(fn, reps=30):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        flush.fill_(1.0)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return sorted(ts)[len(ts) // 2]


W = reference.generate_weights(5151)
for layer, m in [("pooler", 32), ("unpooler", 32), ("qkv_gate", 32), ("o", 32), ("pooler", 16), ("qkv_gate", 16),
                 ("unpooler", 16), ("pooler", 8)]:
    w = W[layer]
    n, k = w.shape
    enc, _ = ns["_lzk_encode"](w)
    x = torch.randn((m, k), device="cuda").to(torch.bfloat16)
    res = []
    for var in ns["LZK_VARS"]:
        for s in (1, 2, 4):
            cfg = (var, s, 1, 0)
            if ns["_lzk_ok"](m, n, k, cfg):
                try:
                    res.append((gt(lambda: ns["_lzk_run"](cfg, x, enc, n)), "lzk", cfg))
                except RuntimeError:
                    torch.cuda.synchronize()
    for var in ns["LZX_VARS"]:
        for s in (1, 2, 4, 8):
            cfg = (var, s, 1, 0)
            if ns["_lzx_ok"](m, n, k, cfg):
                try:
                    res.append((gt(lambda: ns["_lzx_run"](cfg, x, enc, n)), "lzx", cfg))
                except RuntimeError:
                    torch.cuda.synchronize()
    res.sort()
    bz = next((r for r in res if r[1] == "lzk"), None)
    bx = next((r for r in res if r[1] == "lzx"), None)
    print(f"{layer[:3]}{m}: best lzk {bz[0]:.1f} {bz[2]} | best lzx {bx[0]:.1f} {bx[2]} | top: "
          + " ".join(f"{t:.1f}:{kind}{c[0]}s{c[1]}" for t, kind, c in res[:6]), flush=True)
