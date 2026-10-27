"""Sweep skinny_mm configs per (layer, m) locally: correctness vs reference + cold-L2 graph timing."""
import itertools
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import reference  # noqa: E402
from harness import baseline_kernel, baseline_prepare, empty_graph_cost, time_graph  # noqa: E402
from skinny import Workspace, skinny_mm  # noqa: E402

layers = sys.argv[1].split(",") if len(sys.argv) > 1 else ["qkv_gate", "o", "pooler", "unpooler", "router"]
ms = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 8, 16, 32]

weights = reference.generate_weights(reference.WEIGHTS_SEED)
bstate = baseline_prepare(weights)
hi = weights["router"].to(torch.bfloat16)
lo = (weights["router"] - hi.float()).to(torch.bfloat16)
fixed = empty_graph_cost()

for layer in layers:
    for m in ms:
        data = reference.generate_input(m, layer, seed=3 + m)
        n, k = data["config"]["n"], data["config"]["k"]
        w = weights[layer][:n].contiguous() if layer != "router" else hi.contiguous()
        w2 = lo.contiguous() if layer == "router" else None
        od = torch.float32 if layer == "router" else torch.bfloat16
        wsp = Workspace(n, 64, "cuda")
        tb = time_graph(baseline_kernel, data, bstate) - fixed
        res = []
        for bn, bk, split, nw, ns in itertools.product((32, 64, 128), (64, 128, 256), (1, 2, 4, 8, 16, 32), (4,), (3, 4)):
            if n % bn or k % split or (k // split) % bk or (k // split) < bk * 2:
                continue
            if (n // bn) * split < 40 or (n // bn) * split > 2048:
                continue
            cfg = (bn, bk, split, nw, ns)
            fn = lambda d, s, cfg=cfg: skinny_mm(d["x"], w, cfg, wsp, w2=w2, out_dtype=od)
            try:
                out = fn(data, None)
                torch.cuda.synchronize()
            except Exception as e:  # noqa: BLE001
                print("  fail", cfg, type(e).__name__, str(e)[:100])
                continue
            ok, msg = reference.check_implementation(data, out, weights)
            if not ok:
                print("  WRONG", cfg, msg)
                continue
            t = time_graph(fn, data, None, reps=30) - fixed
            res.append((t, cfg))
        res.sort()
        best = res[:4]
        print(f"{layer:<9} m={m:<3} base {tb:7.2f}  best " + "  ".join(f"{t:6.2f}{c}" for t, c in best), flush=True)
