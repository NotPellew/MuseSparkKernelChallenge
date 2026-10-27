"""Opus review (cz7 F3): local cold-L2 CUDA-graph timing of kernel_fn at scored and nearby m (RTX 5070 Ti, indicative
only: 70 SMs, GDDR7). Cluster co-residency filters bypassed for lsk AND lskc so the frozen H200 tables run here.
usage: gpurun python nearby_time_cz7.py <cand.py> <tag>"""
import sys

import torch

import common as cm

path, tag = sys.argv[1], sys.argv[2]
mod = cm.load(path)
real = mod._LSK


class _P:
    def __getattr__(self, name):
        return getattr(real, name)

    def lsk_occupancy(self, var, s, mins):
        r = real.lsk_occupancy(var, s, mins)
        return 10 ** 9 if r > 0 else r

    def lskc_occupancy(self, var, s, mins, cap):
        r = real.lskc_occupancy(var, s, mins, cap)
        return 10 ** 9 if r > 0 else r


mod._LSK = _P()
W = cm.reference.generate_weights(4242)
state = mod.prepare({k: v.clone() for k, v in W.items()})
flush = torch.empty(256 * 2**20 // 4, device="cuda")
res = []
for layer in ("pooler", "qkv_gate", "unpooler"):
    for m in (1, 2, 4, 8, 12, 16, 24, 32):
        d = cm.reference.generate_input(m, layer, seed=3)
        static = {"x": d["x"].clone(), "config": d["config"]}
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(static, state)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            mod.kernel_fn(static, state)
        e0 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(e0):
            pass
        ts = []
        for gr in (g, e0) * 150:
            flush.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gr.replay(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
        tg = sorted(ts[0::2])[75]
        te = sorted(ts[1::2])[75]
        bk = next(bb for bb in mod.M_BUCKETS if m <= bb)
        res.append((layer, m, tg - te, mod._fmt(state["table"][(layer, bk)])))
        print(f"[time {tag}] {layer:9s} m={m:<3d} {tg - te:7.2f} us (graph {tg:.2f} - empty {te:.2f}) {res[-1][3]}", flush=True)
