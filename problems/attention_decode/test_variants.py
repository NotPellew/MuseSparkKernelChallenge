"""Local: force each K1/hybrid config through reference.check_implementation on a shape subset.

usage: python test_variants.py <cand.py> [--quick] [--configs k1:2,64,128,1,4,2,0,1 ...] [--shapes tests|scored|nearby|all]
"""
from __future__ import annotations

import argparse
import sys

import harness_ad as H

DEFAULT = [
    ("k1", (2, 64, 128, 1, 4, 2, 0, 1, 1, 0)), ("k1", (2, 64, 128, 1, 4, 2, 0, 0, 0, 0)), ("k1", (1, 64, 128, 1, 4, 2, 0, 1, 1, 0)),
    ("k1", (2, 32, 64, 1, 4, 1, 0, 1, 1, 0)), ("k1", (2, 128, 256, 1, 8, 3, 0, 0, 1, 0)), ("k1", (2, 64, 4, 0, 4, 3, 0, 0, 1, 0)),
    ("k1", (1, 64, 7, 0, 4, 4, 0, 1, 0, 0)), ("k1", (2, 64, 1, 0, 8, 2, 0, 0, 1, 2)), ("k1", (1, 64, 1, 1, 4, 1, 0, 1, 1, 2)),
    ("k1", (1, 64, 640, 1, 4, 3, 1, 0, 1, 4)), ("k1", (2, 128, 128, 1, 8, 1, 0, 1, 1, 0)), ("k1", (2, 64, 64, 1, 4, 2, 0, 1, 1, 4)),
    ("k1", (1, 32, 32, 1, 8, 2, 0, 0, 0, 8)), ("hyb", (0, None)),
]
QUICK_SHAPES = [
    "batch 1, ctx 10, heads tp8, layer sliding",
    "batch 5, ctx 5000, heads tp8, layer sliding, q_len 8, spread mixed, page 1",
    "batch 8, ctx 8192, heads dp, layer full, spread mixed",
    "batch 4, ctx 6000, heads tp8, layer sliding, dist edges, page 1",
    "batch 4, ctx 6000, heads tp8, layer full, q_len 8, dist edges",
    "batch 3, ctx 4000, heads tp8, layer sliding, q_len 8, page 1, kv_scale 0.015625",
    "batch 4, ctx 80000, heads tp8, layer full, spread mixed, dist coherent, page 1",
    "batch 2, ctx 20000, heads dp, layer full, q_len 8, dist coherent",
    "batch 1, ctx 2041, heads tp8, layer sliding, q_len 8, page 1, dist edges",
    "batch 1, ctx 1, heads tp8, layer full, q_len 8",
]


def parse_cfg(s):
    kind, _, rest = s.partition(":")
    if kind == "c1":
        return ("c1", tuple(int(x) for x in rest.split(",")))
    if kind == "hyb":
        a = rest.split(",")
        return ("hyb", (int(a[0]), None if a[1] == "None" else a[1] == "True"))
    return ("k1", tuple(int(x) for x in rest.split(",")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--configs", nargs="*")
    ap.add_argument("--shapes", default="quick")
    ap.add_argument("--graph", action="store_true")
    args = ap.parse_args()
    mod = H.load_module(args.cand)
    cfgs = [parse_cfg(c) for c in args.configs] if args.configs else DEFAULT
    sets = {"tests": H.TESTS, "scored": H.SCORED, "nearby": H.NEARBY, "quick": QUICK_SHAPES,
            "all": H.TESTS + H.SCORED + H.NEARBY}
    shapes = sets.get(args.shapes, [args.shapes])
    ok_all = True
    for c in cfgs:
        mod.FORCE = c
        print(f"=== {c}", flush=True)
        for i, shape in enumerate(shapes):
            ok_all &= H.run_case(mod, shape, 2000 + 31 * i, False)
            if args.graph:
                ok_all &= H.graph_check(mod, shape, 7000 + 31 * i)
    print("ALL OK" if ok_all else "SOME FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
