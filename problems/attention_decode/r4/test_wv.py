"""WV (WGMMA full verify; local: WV_EMU mma.sync emulation) correctness on judge-like shapes: eager + graph
replays on fresh inputs, reference check on every replay. usage: python r4/test_wv.py <cand.py> [replays] [lab]"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import reference  # noqa: E402
from harness_ad import _copy_into, load_module, parse  # noqa: E402

mod = load_module(sys.argv[1])
REPL = int(sys.argv[2]) if len(sys.argv) > 2 else 3
SHAPES = [
    ("batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8, dist coherent", ((66, 0), (132, 1), (192, 3), (1, 2), (132, 9), (192, 11), (7, 8), (5, 10), (132, 17), (192, 19), (3, 16), (5, 18))),
    ("batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent", ((16, 3), (1, 0), (16, 9), (33, 11), (16, 17), (33, 19))),
    ("batch 2, ctx 100000, heads tp8, layer full, q_len 8, page 1", ((8, 3), (33, 2))),
    ("batch 4, ctx 6000, heads tp8, layer full, q_len 8, dist edges", ((8, 3), (3, 2))),
    ("batch 1, ctx 1, heads tp8, layer full, q_len 8", ((8, 3), (1, 2))),
    ("batch 2, ctx 20000, heads tp8, layer full, q_len 5, dist soft, page 16", ((8, 3),)),
    ("batch 3, ctx 9000, heads tp8, layer full, q_len 2, spread mixed, page 1, kv_scale 0.015625", ((8, 3), (5, 1))),
    ("batch 2, ctx 120000, heads tp8, layer full, page 1, q_len 4, dist soft", ((16, 2),)),
    ("batch 5, ctx 63, heads tp8, layer full, page 64, q_len 7", ((4, 3), (2, 2), (4, 11), (2, 9), (3, 10), (4, 19), (2, 17), (1, 18))),
    ("batch 1, ctx 80060, heads tp8, layer full, page 1, q_len 8, dist edges", ((64, 2), (192, 3), (100, 1), (191, 2))),
    ("batch 1, ctx 80000, heads tp8, layer sliding, page 1, q_len 8, dist soft", ((33, 3), (8, 0), (16, 2), (33, 11), (8, 9), (33, 19), (8, 17))),
    ("batch 32, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft", ((8, 3), (4, 1))),
    ("batch 4, ctx 6000, heads tp8, layer sliding, q_len 8, dist soft, page 1", ((8, 3), (3, 0))),
    ("batch 3, ctx 4000, heads tp8, layer sliding, q_len 8, page 1, kv_scale 0.015625", ((8, 3), (5, 2), (8, 11), (5, 8))),
    ("batch 1, ctx 2041, heads tp8, layer sliding, q_len 8, page 1, dist edges", ((4, 3), (7, 1))),
    ("batch 7, ctx 2100, heads tp8, layer sliding, page 1, q_len 8, dist edges", ((8, 3), (2, 0), (8, 11), (3, 9), (8, 19), (2, 16))),
    ("batch 5, ctx 5000, heads tp8, layer sliding, q_len 8, spread mixed, page 1", ((8, 3),)),
    ("batch 2, ctx 30, heads tp8, layer sliding, q_len 5, page 16", ((2, 3), (1, 0), (2, 11), (1, 8), (2, 19)))
    ("batch 1, ctx 80060, heads tp8, layer full, page 1, q_len 8, dist edges", ((64, 10), (192, 11), (100, 9), (64, 18), (100, 17), (7, 19))),
    ("batch 2, ctx 20000, heads tp8, layer full, q_len 5, dist soft, page 16", ((8, 11), (8, 9))),
]
allok = True
for i, (sh, splits) in enumerate(SHAPES):
    kw = parse(sh)
    for ns in splits:
        data = reference.generate_input(seed=11 + i, **kw)
        out = mod._run_wv(data, ns)
        torch.cuda.synchronize()
        ns = ns
        ok, msg = reference.check_implementation(data, reference.collect(data, out))
        bad = 0 if ok else 1
        first = msg.split(" [")[0]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod._run_wv(data, ns)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = mod._run_wv(data, ns)
        for r in range(REPL):
            _copy_into(data, reference.generate_input(seed=1000 + 7 * i + r, **kw))
            g.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, reference.collect(data, out))
            if not ok:
                bad += 1
                first = msg.split(" [")[0]
        del g
        allok &= bad == 0
        print(f"{'PASS' if bad == 0 else 'FAIL'} s{ns} | {sh} | bad {bad}/{REPL + 1} | {first}", flush=True)
if len(sys.argv) > 3:
    mod._lab_wv()
print("ALL OK" if allok else "SOME FAILED")
