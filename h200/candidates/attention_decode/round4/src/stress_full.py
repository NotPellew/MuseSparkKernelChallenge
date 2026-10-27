"""SL-full (multi-cluster split + PDL merge) stress test: FORCE an SL config on full (and sliding) shapes, eager +
judge-like graph replays (captured once, fresh inputs copied in before every replay, reference check on every
replay). usage: python r4/stress_full.py <cand.py> [replays] [quick]"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import reference  # noqa: E402
from harness_ad import _copy_into, load_module, parse  # noqa: E402

mod = load_module(sys.argv[1])
REPL = int(sys.argv[2]) if len(sys.argv) > 2 else 3
QUICK = len(sys.argv) > 3

CFGS = [(4, 0, 8, 66), (8, 0, 8, 30), (2, 0, 8, 132), (16, 0, 8, 14), (8, 0, 3, 45), (8, 0, 16, 16), (6, 0, 8, 40),
        (4, 0, 8, 33)]
SHAPES = [
    "batch 1, ctx 80000, heads tp8, layer full, page 1, dist coherent",
    "batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8, dist coherent",
    "batch 1, ctx 1, heads tp8, layer full, q_len 8",
    "batch 1, ctx 1, heads tp8, layer full, page 1",
    "batch 1, ctx 10, heads tp8, layer full, page 1, q_len 3",
    "batch 1, ctx 100, heads tp8, layer full, page 16, q_len 8, dist edges",
    "batch 1, ctx 1000, heads tp8, layer full, page 64, dist edges",
    "batch 1, ctx 5000, heads tp8, layer full, page 1, q_len 5, kv_scale 0.015625, dist soft",
    "batch 1, ctx 100000, heads tp8, layer full, page 1, q_len 8, dist soft",
    "batch 1, ctx 70000, heads tp8, layer full, page 1, dist soft, kv_scale 0.015625",
    "batch 2, ctx 120000, heads tp8, layer full, page 1, q_len 4, dist soft",
    "batch 4, ctx 3000, heads tp8, layer full",
    "batch 3, ctx 9000, heads tp8, layer full, q_len 8, spread mixed, page 1",
    "batch 1, ctx 2041, heads tp8, layer sliding, q_len 8, page 1, dist edges",
    "batch 4, ctx 6000, heads tp8, layer sliding, page 1, dist edges",
]
if QUICK:
    CFGS = CFGS[:2]


def run(shape, seed, replays):
    kw = parse(shape)
    data = reference.generate_input(seed=seed, **kw)
    out = mod.kernel_fn(data)
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(data, reference.collect(data, out))
    bad = 0 if ok else 1
    first = msg.split(" [")[0]
    if replays:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(data)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = mod.kernel_fn(data)
        for r in range(replays):
            fresh = reference.generate_input(seed=seed + 100 + r, **kw)
            _copy_into(data, fresh)
            g.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, reference.collect(data, out))
            if not ok:
                bad += 1
                first = msg.split(" [")[0]
        del g
    return bad, first


allok = True
for cfg in CFGS:
    mod.FORCE = ("sl", cfg)
    mod._SL_GEOM.clear()
    for i, sh in enumerate(SHAPES):
        c = mod._choice(parse(sh) | {}, None) if False else None
        kw = parse(sh)
        d0 = reference.generate_input(seed=1, **kw)
        ch = mod._choice(d0["config"], d0["page_table"].shape)
        del d0
        rep = REPL if ("ctx 80000" in sh or "ctx 1," in sh or "ctx 10," in sh) else min(REPL, 3)
        bad, msg = run(sh, 7000 + 31 * i, rep)
        allok &= bad == 0
        print(f"{'PASS' if bad == 0 else 'FAIL'} {cfg} -> {mod._fmt(ch)} | {sh} | bad {bad}/{rep + 1} | {msg}", flush=True)
print("ALL OK" if allok else "SOME FAILED")
