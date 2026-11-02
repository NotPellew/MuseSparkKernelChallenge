"""CPU-only: pf2 vs pf3 routes (native + plan, or fallback) on the same 2,167-shape sweep as pf2/route_check.py.
Expected: identical everywhere (pf3 changes only CUDA barriers in the WS flat kernels and the extreme-size guard).
Usage: python3 route_check_pf3.py <cand_hard3_pf2.py> <cand_hard3_pf3.py>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pf2"))
from route_check import H, data_for, load, route  # noqa: E402


def main():
    a, b = load(sys.argv[1], "c_pf2"), load(sys.argv[2], "c_pf3")
    shapes = [H.parse(s) for s in H.TESTS + H.SCORED + H.NEARBY]
    for bb in list(range(1, 129)) + [192, 256, 384, 511, 512]:
        for L in (1, 8):
            for layer in ("sliding", "full"):
                for heads in ("tp8", "dp"):
                    for page in (1, 64):
                        shapes.append(dict(batch=bb, ctx=80000, heads=heads, layer=layer, q_len=L, page=page))
    for ctx in (1, 10, 2047, 2048, 131072, 1048576, 4194304):
        for L in (1, 8):
            for layer in ("sliding", "full"):
                for bb in (1, 2, 32, 64):
                    shapes.append(dict(batch=bb, ctx=ctx, heads="tp8", layer=layer, q_len=L, page=64))
    diff = [kw for kw in shapes if route(a, data_for(**kw)) != route(b, data_for(**kw))]
    scored = sum(route(a, data_for(**H.parse(s))) == route(b, data_for(**H.parse(s))) for s in H.TESTS + H.SCORED)
    native = sum(route(b, data_for(**kw))[0] == "native" for kw in shapes)
    print(f"shapes {len(shapes)}; identical routes {len(shapes) - len(diff)}; differing {len(diff)}; "
          f"judge tests + scored identical {scored}/{len(H.TESTS) + len(H.SCORED)}; native on pf3 {native}")
    for kw in diff[:10]:
        print("  DIFF", kw)
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
