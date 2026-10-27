"""Local trend bench (5070 Ti; not transferable): TMA-tile W vs prepacked W, graph replay with cold L2."""
import torch
import torch.nn.functional as F
from wg_test import load
mod = load(["base_r3f1.py", "wg.py"], "cand_wgbench")
assert mod._wg_build() is not None
gen = torch.Generator(device="cuda").manual_seed(1)
LAY = {"qkv_gate": (2304, 8192), "pooler": (4096, 8192), "unpooler": (8192, 4096), "o": (8192, 1024)}
state = {l: (torch.randn((n, k), generator=gen, device="cuda") / k ** 0.5).to(torch.bfloat16) for l, (n, k) in LAY.items()}
mod._wg_state(state, "cuda")
flush = torch.empty(256 * 2**20 // 4, device="cuda")
for layer, m, cfgs in [("unpooler", 128, [(3, 1, 4, 0), (3, 1, 4, 4), (0, 1, 3, 0), (0, 1, 3, 4)]),
                       ("pooler", 32, [(11, 2, 4, 0), (11, 2, 4, 4), (17, 1, 7, 4)]),
                       ("qkv_gate", 16, [(13, 3, 4, 0), (13, 3, 4, 4), (14, 7, 2, 4)]),
                       ("pooler", 1, [(15, 2, 5, 0), (15, 2, 5, 4)])]:
    n, k = LAY[layer]
    x = torch.randn((m, k), device="cuda").to(torch.bfloat16)
    w = state[layer]
    t0 = mod._graph_time(lambda: F.linear(x, w), flush, 15)
    res = [f"F.linear {t0:.1f}"]
    for c in cfgs:
        t = mod._graph_time(lambda c=c: mod._run(("wg", c), layer, x, n, state), flush, 15)
        res.append(f"{mod._fmt(('wg', c))} {t:.1f}")
    print(layer, m, " | ".join(res), flush=True)
