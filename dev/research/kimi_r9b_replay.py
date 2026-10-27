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

CASES = [
    ("batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8, dist coherent", "wv9"),
    ("batch 1, ctx 66392, heads tp8, layer full, page 1, q_len 8, dist normal", "wv9"),
    ("batch 1, ctx 66391, heads tp8, layer full, page 1, q_len 8, dist soft", "not-wv9"),
    ("batch 1, ctx 103742, heads tp8, layer full, page 1, q_len 8, dist edges", "wv9"),
    ("batch 1, ctx 103743, heads tp8, layer full, page 1, q_len 8, dist soft", "not-wv9"),
    ("batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent", "wv9"),
    ("batch 32, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent", "wv9"),
    ("batch 16, ctx 70000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist edges", "wv9"),
    ("batch 32, ctx 70000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist edges", "wv9"),
    ("batch 16, ctx 95000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist normal", "wv9"),
    ("batch 32, ctx 95000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft", "wv9"),
    ("batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft, kv_scale 0.015625", "wv9"),
    ("batch 32, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent, kv_scale 0.015625", "wv9"),
    ("batch 16, ctx 20000, heads tp8, layer full, page 1, spread mixed, q_len 8, dist soft", "wv9"),
    ("batch 32, ctx 20000, heads tp8, layer full, page 1, spread mixed, q_len 8, dist normal", "wv9"),
    ("batch 16, ctx 66392, heads tp8, layer full, page 1, q_len 8, dist coherent", "wv9"),
    ("batch 32, ctx 103742, heads tp8, layer full, page 1, q_len 8, dist coherent", "wv9"),
    ("batch 16, ctx 80000, heads tp8, layer full, page 16, spread agentic, q_len 8, dist coherent", "not-wv9"),
    ("batch 1, ctx 90000, heads tp8, layer full, page 1, q_len 6, dist soft", "not-wv9"),
    ("batch 8, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent", "not-wv9"),
    ("batch 24, ctx 60000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft", "not-wv9"),
    ("batch 40, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft", "not-wv9"),
]

DIRECT = [
    ("batch 1, ctx 1, heads tp8, layer full, page 1, q_len 8, dist normal", (132, (64, 6, 2, 1, 0)), "empty-131/132"),
    ("batch 16, ctx 65, heads tp8, layer full, page 1, q_len 8, dist edges", (8, (128, 4, 2, 0, 0)), "empty-6/8"),
    ("batch 2, ctx 3000, heads tp8, layer full, page 16, q_len 8, dist soft, kv_scale 0.015625", (3, (128, 4, 2, 0, 0)), "multi-tile-tail"),
]


def metrics(msg):
    e = re.search(r"relative L2 error ([0-9.eE+-]+)", msg)
    b = re.search(r"\[bound ([0-9.eE+-]+)", msg)
    err = float(e.group(1)) if e else float("nan")
    bound = float(b.group(1)) if b else float("nan")
    return err, bound, err / bound


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replays", type=int, default=21)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    mod = load_module(os.path.join(AD, "cand_r9_frozen_b.py"))
    flush = torch.empty(256 * 2**20, dtype=torch.uint8, device="cuda")
    jobs = [(s, None, expected, "route") for s, expected in CASES]
    jobs += [(s, wc, tag, "direct") for s, wc, tag in DIRECT]
    total = bad = 0
    worst = (0.0, "", "")
    for ci, (shape, wc, expected, kind) in enumerate(jobs):
        if args.only and args.only not in shape and args.only not in expected:
            continue
        kw = parse(shape)
        data = reference.generate_input(seed=7100 + ci, **kw)
        if wc is None:
            route = mod._fmt(mod._choice(data["config"], data["page_table"].shape))
            fn = mod.kernel_fn
            is_wv9 = route.startswith("wv9/")
            route_ok = is_wv9 if expected == "wv9" else not is_wv9
        else:
            route = mod._fmt(("wv9", wc)) + "/" + expected
            fn = lambda d, wc=wc: mod._run_wv9(d, wc)
            route_ok = True
        if not route_ok:
            print(f"FAIL ROUTE {route} | {shape}", flush=True)
            bad += 1
            continue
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
            fresh = reference.generate_input(seed=30000 + 101 * ci + r, **kw)
            _copy_into(data, fresh)
            flush.sum()
            graph.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, reference.collect(data, out))
            err, bound, frac = metrics(msg)
            if frac == frac and frac > case_worst:
                case_worst = frac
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
