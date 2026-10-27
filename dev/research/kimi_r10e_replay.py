import argparse
import os
import re
import sys

import torch

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
AD = os.path.join(ROOT, "problems", "attention_decode")
sys.path.insert(0, AD)
import reference
from harness_ad import _copy_into, load_module, parse

ROUTE_CASES = [
    ("batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent", "tu"),
    ("batch 32, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent", "tu"),
    ("batch 16, ctx 16600, heads tp8, layer full, page 1, spread mixed, q_len 8, dist soft", "tu"),
    ("batch 16, ctx 25900, heads tp8, layer full, page 1, spread mixed, q_len 8, dist coherent", "tu"),
    ("batch 32, ctx 20000, heads tp8, layer full, page 1, spread mixed, q_len 8, dist coherent", "tu"),
    ("batch 32, ctx 30000, heads tp8, layer full, page 1, spread mixed, q_len 8, dist edges", "tu"),
    ("batch 5, ctx 16600, heads tp8, layer full, page 1, spread mixed, q_len 8, dist normal", "tu"),
    ("batch 8, ctx 20000, heads tp8, layer full, page 1, spread mixed, q_len 4, dist soft", "tu"),
    ("batch 24, ctx 20000, heads tp8, layer full, page 1, spread mixed, q_len 8, dist soft", "tu"),
    ("batch 31, ctx 26000, heads tp8, layer full, page 1, spread mixed, q_len 7, dist coherent, kv_scale 0.015625", "tu"),
    ("batch 16, ctx 64000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft, kv_scale 0.015625", "tu"),
    ("batch 32, ctx 96000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist edges", "tu"),
    ("batch 16, ctx 66392, heads tp8, layer full, page 1, q_len 8, dist coherent", "tu"),
    ("batch 32, ctx 103742, heads tp8, layer full, page 1, q_len 8, dist coherent", "tu"),
    ("batch 16, ctx 80000, heads tp8, layer full, page 16, spread agentic, q_len 8, dist coherent", "tu"),
    ("batch 32, ctx 30000, heads tp8, layer full, page 64, spread agentic, q_len 8, dist soft, kv_scale 0.015625", "tu"),
    ("batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8, dist coherent", "b1"),
    ("batch 1, ctx 50000, heads tp8, layer full, page 1, q_len 8, dist edges", "b1"),
    ("batch 2, ctx 100000, heads tp8, layer full, page 1, q_len 8, dist normal", "static"),
    ("batch 3, ctx 6000, heads tp8, layer full, page 64, q_len 2, dist edges", "static"),
    ("batch 5, ctx 16600, heads tp8, layer full, page 1, spread mixed, q_len 6, dist soft", "tu"),
    ("batch 3, ctx 20000, heads tp8, layer full, page 16, spread mixed, q_len 5, dist soft, kv_scale 0.015625", "static"),
    ("batch 4, ctx 80000, heads tp8, layer full, page 1, spread mixed, q_len 8, dist coherent", "static"),
    ("batch 4, ctx 6000, heads tp8, layer full, page 64, q_len 8, dist edges", "static"),
    ("batch 16, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft", "sliding"),
    ("batch 32, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist coherent", "sliding"),
    ("batch 16, ctx 80000, heads tp8, layer sliding, page 64, spread agentic, q_len 8, dist edges, kv_scale 0.015625", "sliding"),
    ("batch 17, ctx 3000, heads tp8, layer sliding, page 1, spread mixed, q_len 5, dist soft", "sliding"),
    ("batch 24, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft", "sliding"),
    ("batch 28, ctx 1500, heads tp8, layer sliding, page 16, q_len 8, dist soft", "sliding"),
    ("batch 32, ctx 3000, heads tp8, layer sliding, page 1, spread mixed, q_len 5, dist edges", "sliding"),
    ("batch 39, ctx 50000, heads tp8, layer sliding, page 64, spread agentic, q_len 4, dist coherent, kv_scale 0.015625", "sliding"),
    ("batch 40, ctx 50000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft", "sliding"),
    ("batch 40, ctx 2041, heads tp8, layer sliding, page 1, q_len 8, dist edges", "sliding"),
    ("batch 16, ctx 1500, heads tp8, layer sliding, page 1, q_len 8, dist edges", "sliding"),
]

TU = (132, (128, 4, 2, 1, 32), "t")
DIRECT_CASES = [
    ("batch 1, ctx 1, heads tp8, layer full, page 1, q_len 8, dist normal", TU, "TU empty 131/132"),
    ("batch 5, ctx 1, heads tp8, layer full, page 1, q_len 8, dist normal", TU, "TU empty B5"),
    ("batch 32, ctx 1, heads tp8, layer full, page 1, q_len 8, dist normal", TU, "TU empty B32"),
    ("batch 5, ctx 65, heads tp8, layer full, page 1, q_len 8, dist edges", TU, "TU tails B5"),
    ("batch 32, ctx 65, heads tp8, layer full, page 1, spread mixed, q_len 8, dist soft", TU, "TU mixed empty"),
    ("batch 16, ctx 1, heads tp8, layer full, page 1, q_len 8, dist normal", (8, (64, 6, 2, 1, 0), "t"), "static empty mt8"),
    ("batch 16, ctx 65, heads tp8, layer full, page 1, q_len 8, dist edges", (8, (64, 6, 2, 1, 0), "t"), "static tail mt8"),
    ("batch 12, ctx 700, heads tp8, layer full, page 16, q_len 5, dist soft", (16, (128, 4, 2, 0, 0), "t"), "static mt16"),
    ("batch 3, ctx 1300, heads tp8, layer full, page 64, q_len 3, dist soft", (3, (128, 4, 2, 0, 0), "t"), "static mt4"),
    ("batch 8, ctx 900, heads tp8, layer full, page 1, q_len 8, dist normal", (9, (128, 4, 2, 0, 0), "t"), "static mt16 tail"),
]
for ns in range(1, 17):
    DIRECT_CASES.append((f"batch 1, ctx {128 * ns}, heads tp8, layer full, page 1, q_len 8, dist normal",
                         (ns, TU[1], "t"), f"TU merge chunks ns{ns} tail{ns % 8}"))


def metrics(msg):
    e = re.search(r"relative L2 error ([0-9.eE+-]+)", msg)
    b = re.search(r"\[bound ([0-9.eE+-]+)", msg)
    err = float(e.group(1)) if e else float("nan")
    bound = float(b.group(1)) if b else float("nan")
    return err, bound, err / bound


def check_route(route, expected):
    if not route.startswith("wv9/"):
        return False
    if expected == "tu":
        return "/mt" in route and "bn128" in route and "s132" in route
    if expected == "b1":
        return "bn64" in route and "s132" in route
    if expected == "static":
        return "bn128" in route and "/sync" in route and "/mt" not in route
    if expected == "sliding":
        return "bn64" in route and "/mt" in route
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replays", type=int, default=3)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    mod = load_module(os.path.join(AD, "cand_r10_frozen_e.py"))
    assert mod._mt_ok(), (mod._M2["err"], mod._WV9["err"])
    flush = torch.empty(256 * 2**20, dtype=torch.uint8, device="cuda")
    jobs = [(s, None, expected) for s, expected in ROUTE_CASES]
    jobs += [(s, wc, tag) for s, wc, tag in DIRECT_CASES]
    total = bad = 0
    worst = (0.0, "", "")
    for ci, (shape, wc, expected) in enumerate(jobs):
        if args.only and args.only not in shape and args.only not in expected:
            continue
        kw = parse(shape)
        data = reference.generate_input(seed=10100 + ci, **kw)
        if wc is None:
            route = mod._fmt(mod._choice(data["config"], data["page_table"].shape))
            fn = mod.kernel_fn
            if not check_route(route, expected):
                raise AssertionError((route, expected, shape))
        else:
            route = mod._fmt(("wv9", wc)) + "/" + expected
            fn = lambda d, wc=wc: mod._run_wv9(d, wc)
        out = fn(data)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, reference.collect(data, out))
        if not ok:
            bad += 1
            print(f"FAIL EAGER {route} | {shape} | {msg}", flush=True)
            continue
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn(data)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fn(data)
        case_bad = 0
        case_worst = 0.0
        first = ""
        for r in range(args.replays):
            fresh = reference.generate_input(seed=50100 + 101 * ci + r, **kw)
            _copy_into(data, fresh)
            flush.sum()
            graph.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, reference.collect(data, out))
            err, bound, frac = metrics(msg)
            case_worst = max(case_worst, frac) if frac == frac else case_worst
            if frac == frac and frac > worst[0]:
                worst = (frac, shape, msg)
            if not ok:
                case_bad += 1
                bad += 1
                if not first:
                    first = msg
        total += args.replays
        print(f"{'PASS' if case_bad == 0 else 'FAIL'} {route} | {shape} | bad {case_bad}/{args.replays} | worst {case_worst:.3f} {first}", flush=True)
        del graph, data, out
        torch.cuda.empty_cache()
    print(f"WORST {worst[0]:.3f} | {worst[1]} | {worst[2]}", flush=True)
    print(f"{'ALL OK' if bad == 0 else 'SOME FAILED'} replays {total} failures {bad}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
