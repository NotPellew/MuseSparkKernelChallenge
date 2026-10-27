"""Local (sm_120, SL native) correctness test of the r13 swap-AB decode tile (SW) through the lab-3 file's helpers.
Per shape x config: eager SW output vs the reference (judge check; error printed next to the base kernel's) and max diff vs
the same config without SW (not bitwise: different accumulation order); then a CUDA graph captured once and replayed on
fresh inputs (checked). usage: python r12/test_sw_local.py <lab3.py> [reps]"""
import importlib.util
import sys

import torch

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import harness_ad as H  # noqa: E402
import reference as R  # noqa: E402

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from labload import load_lab  # noqa: E402

m = load_lab(sys.argv[1])  # without the lab's import-time auto-run (sm_90)
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 4
assert m._l12b_module() is not None, m._L12B["err"]
dev = torch.device("cuda")
# (shape, sc = (ns, pad, nw, ncl, push, pipe))
CASES0 = [
    ("batch 1, ctx 80000, heads tp8, layer sliding, page 1, dist soft", (16, 0, 8, 1, 1, 1)),
    ("batch 1, ctx 80000, heads tp8, layer sliding, page 1, dist soft", (16, 0, 8, 1, 0, 1)),
    ("batch 1, ctx 80000, heads tp8, layer sliding, page 1, dist soft", (8, 0, 8, 1, 1, 1)),
    ("batch 1, ctx 3000, heads tp8, layer sliding, page 1, dist edges", (16, 0, 8, 1, 1, 1)),
    ("batch 1, ctx 2047, heads tp8, layer sliding, page 1, dist edges", (16, 0, 8, 1, 1, 1)),
    ("batch 1, ctx 10, heads tp8, layer sliding, page 1", (16, 0, 8, 1, 1, 1)),
    ("batch 1, ctx 33, heads tp8, layer sliding, page 1", (4, 0, 8, 1, 0, 1)),
    ("batch 3, ctx 2047, heads tp8, layer sliding, page 64", (6, 0, 8, 1, 1, 1)),
    ("batch 2, ctx 2100, heads tp8, layer sliding, page 16, kv_scale 0.015625", (8, 0, 8, 1, 0, 1)),
    ("batch 16, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft", (6, 0, 8, 1, 1, 1)),
    ("batch 32, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft", (7, 0, 8, 1, 1, 1)),
    ("batch 32, ctx 5000, heads tp8, layer sliding, page 1, spread mixed, dist edges", (5, 0, 8, 1, 1, 1)),
    ("batch 1, ctx 80000, heads tp8, layer full, page 1, dist coherent", (2, 0, 8, 132, 1, 1)),
    ("batch 1, ctx 80000, heads tp8, layer full, page 1, dist coherent", (2, 0, 8, 66, 1, 1)),
    ("batch 1, ctx 80000, heads tp8, layer full, page 1, dist coherent", (2, 0, 8, 132, 0, 1)),
    ("batch 1, ctx 100000, heads tp8, layer full, page 1, dist edges", (4, 0, 8, 66, 1, 1)),
    ("batch 1, ctx 9000, heads tp8, layer full, page 64, kv_scale 0.015625", (2, 0, 8, 40, 1, 1)),
    ("batch 1, ctx 500, heads tp8, layer full, page 16", (2, 0, 8, 8, 1, 1)),
    ("batch 2, ctx 80000, heads tp8, layer full, page 1, spread agentic, dist coherent", (2, 0, 8, 66, 1, 1)),
    ("batch 4, ctx 3000, heads tp8, layer full", (2, 0, 8, 12, 1, 1)),
]
CASES = [(sh, sc + (1,)) for sh, sc in CASES0] + [(sh, sc[:5] + (0, 1)) for sh, sc in CASES0[:6]]
bad = 0
for ci, (shape, sc) in enumerate(CASES):
    kw = H.parse(shape)
    data = R.generate_input(seed=8100 + ci, **kw)
    g = m._sl12_geom(dev, data["config"]["q_len"], data["config"]["window"], data["page_table"].shape[1] * data["config"]["page_size"], *sc)
    if g is None:
        print(f"SKIP no geometry {sc} | {shape}", flush=True)
        continue
    o_q = m._run_sl12(data, sc)
    o_n = m._run_sl12(data, sc[:6] + (0,))
    torch.cuda.synchronize()
    ok, msg = R.check_implementation(data, R.collect(data, o_q))
    okn, msgn = R.check_implementation(data, R.collect(data, o_n))
    d1 = float((o_q.float() - o_n.float()).abs().max())
    d2 = -1.0
    # graph: capture once, replay on fresh inputs
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        m._run_sl12(data, sc)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        out = m._run_sl12(data, sc)
    gbad = 0
    for r in range(reps):
        fresh = R.generate_input(seed=8100 + ci + 1000 * (r + 1), **kw)
        H._copy_into(data, fresh)
        gr.replay()
        torch.cuda.synchronize()
        okr, _ = R.check_implementation(data, R.collect(data, out))
        gbad += not okr
    good = ok and gbad == 0 and d1 < 0.05
    bad += not good
    print(f"{'PASS' if good else 'FAIL'} sc={sc} geo=n{g[0]}/smem{g[1]} | {shape} | SW {msg.split(' [')[0].replace('relative L2 error ', '')} | base {msgn.split(' [')[0].replace('relative L2 error ', '')} | maxdiff vs base {d1:.1e} | graph bad {gbad}/{reps}", flush=True)
print("done", "ALL OK" if bad == 0 else f"{bad} FAIL", flush=True)
