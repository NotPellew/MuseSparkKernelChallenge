"""SL push-merge (decode) forced on decode shapes: eager + judge-like graph replays. usage: stress_push.py <cand> [replays]"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import reference  # noqa: E402
from harness_ad import _copy_into, load_module, parse  # noqa: E402

mod = load_module(sys.argv[1])
REPL = int(sys.argv[2]) if len(sys.argv) > 2 else 5
CFGS = [(16, 0, 8, 1, 1), (8, 0, 8, 1, 1), (6, 0, 8, 1, 1), (5, 0, 8, 1, 1), (3, 0, 8, 1, 1), (2, 0, 8, 6, 1),
        (4, 0, 8, 8, 1), (7, 0, 3, 1, 1), (1, 0, 8, 1, 1), (16, 0, 16, 1, 1), (6, 0, 16, 1, 1), (4, 0, 16, 3, 1)]
if len(sys.argv) > 3:
    CFGS = CFGS[int(sys.argv[3]):]
SHAPES = ["batch 1, ctx 80000, heads tp8, layer sliding, page 1, dist soft",
          "batch 16, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft",
          "batch 3, ctx 2047, heads tp8, layer sliding",
          "batch 1, ctx 10, heads tp8, layer sliding",
          "batch 4, ctx 6000, heads tp8, layer sliding, dist edges, page 1",
          "batch 2, ctx 9000, heads tp8, layer full, kv_scale 0.015625, page 1",
          "batch 1, ctx 5000, heads tp8, layer full, page 16, dist edges",
          "batch 1, ctx 80000, heads tp8, layer sliding, page 1, q_len 8, dist soft",
          "batch 16, ctx 1250, heads tp8, layer sliding, page 1, q_len 8, dist soft",
          "batch 3, ctx 4000, heads tp8, layer sliding, q_len 5, page 1, kv_scale 0.015625",
          "batch 7, ctx 2100, heads tp8, layer sliding, page 1, q_len 8, dist edges",
          "batch 2, ctx 30, heads tp8, layer sliding, q_len 3, page 16",
          "batch 1, ctx 9000, heads tp8, layer full, page 1, q_len 8, dist edges"]
allok = True
for cfg in CFGS:
    mod.FORCE = ("sl", cfg)
    mod._SL_GEOM.clear()
    for i, sh in enumerate(SHAPES):
        kw = parse(sh)
        data = reference.generate_input(seed=41 + i, **kw)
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
            _copy_into(data, reference.generate_input(seed=5000 + 7 * i + r, **kw))
            g.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, reference.collect(data, out))
            if not ok:
                bad += 1
                first = msg.split(" [")[0]
        del g
        allok &= bad == 0
        print(f"{'PASS' if bad == 0 else 'FAIL'} {cfg} -> {ch} | {sh} | bad {bad}/{REPL + 1} | {first}", flush=True)
print("ALL OK" if allok else "SOME FAILED")
