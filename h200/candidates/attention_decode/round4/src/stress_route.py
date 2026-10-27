"""Judge-like replays of a candidate's own routing (no FORCE) on nearby shapes: capture once, fresh inputs every
replay, reference check on every replay. usage: python r4/stress_route.py <cand.py> [replays]"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import reference  # noqa: E402
from harness_ad import _copy_into, load_module, parse  # noqa: E402

mod = load_module(sys.argv[1])
REPL = int(sys.argv[2]) if len(sys.argv) > 2 else 20
SHAPES = sys.argv[3:] or [
    "batch 16, ctx 1250, heads tp8, layer sliding, page 1, q_len 8, dist soft",
    "batch 24, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft",
    "batch 40, ctx 60000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft",
    "batch 20, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft",
    "batch 48, ctx 40000, heads tp8, layer sliding, page 1, spread agentic, dist soft",
    "batch 32, ctx 80000, heads tp8, layer sliding, page 16, spread agentic, q_len 8, kv_scale 0.015625",
    "batch 12, ctx 3000, heads tp8, layer sliding, page 64, q_len 5, dist edges",
    "batch 1, ctx 80000, heads tp8, layer full, page 1, dist coherent",
    "batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8, dist coherent",
    "batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent",
    "batch 1, ctx 90000, heads tp8, layer full, page 1, q_len 6, dist soft",
]
allok = True
for i, sh in enumerate(SHAPES):
    kw = parse(sh)
    data = reference.generate_input(seed=21 + i, **kw)
    ch = mod._fmt(mod._choice(data["config"], data["page_table"].shape))
    out = mod.kernel_fn(data)
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(data, reference.collect(data, out))
    bad = 0 if ok else 1
    first = msg.split(" [")[0]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.kernel_fn(data)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = mod.kernel_fn(data)
    for r in range(REPL):
        _copy_into(data, reference.generate_input(seed=3000 + 13 * i + r, **kw))
        g.replay()
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, reference.collect(data, out))
        if not ok:
            bad += 1
            first = msg.split(" [")[0]
    del g, data, out
    torch.cuda.empty_cache()
    allok &= bad == 0
    print(f"{'PASS' if bad == 0 else 'FAIL'} {ch} | {sh} | bad {bad}/{REPL + 1} | {first}", flush=True)
print("ALL OK" if allok else "SOME FAILED")
