import os
import re
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AD = os.path.join(ROOT, "problems", "attention_decode")
sys.path.insert(0, AD)
import reference
from harness_ad import _copy_into, load_module, parse


def metrics(msg):
    m = re.search(r"relative L2 error ([0-9.eE+-]+) \(worst row ([0-9.eE+-]+)\).*\[bound ([0-9.eE+-]+):", msg)
    if not m:
        return (float("nan"),) * 4
    err, row, bound = (float(x) for x in m.groups())
    return err, row, bound, max(err / bound, row / (5 * bound))


def main():
    candidate = os.path.abspath(sys.argv[1])
    replays = int(sys.argv[2])
    force = bool(int(sys.argv[3]))
    shapes = sys.argv[4:]
    if not shapes:
        raise SystemExit("usage: kimi_r8a_replay.py CANDIDATE REPLAYS FORCE SHAPE...")
    mod = load_module(candidate)
    flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
    all_ok = True
    total = 0
    for i, shape in enumerate(shapes):
        kw = parse(shape)
        data = reference.generate_input(seed=7100 + i, **kw)
        mod.FORCE = ("wv8", (132, 25089)) if force else None
        choice = mod._fmt(mod._choice(data["config"], data["page_table"].shape))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            mod.kernel_fn(data)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = mod.kernel_fn(data)
        bad = 0
        worst = (-1.0, None)
        for r in range(replays):
            fresh = reference.generate_input(seed=20000 + 101 * i + r, **kw)
            _copy_into(data, fresh)
            del fresh
            flush.neg_()
            graph.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, reference.collect(data, out))
            total += 1
            if not ok:
                bad += 1
            vals = metrics(msg)
            if vals[-1] > worst[0] or worst[1] is None:
                worst = (vals[-1], (r, ok, vals, msg))
            if not ok:
                print(f"FAIL_REPLAY shape={i} replay={r} {msg}", flush=True)
        all_ok &= bad == 0
        ratio, detail = worst
        r, ok, vals, msg = detail
        print(f"{'PASS' if bad == 0 else 'FAIL'} {choice} | {shape} | bad {bad}/{replays} | "
              f"worst replay {r}: err {vals[0]:.4e}, row {vals[1]:.4e}, bound {vals[2]:.4e}, "
              f"fraction {ratio:.3f} | {msg}", flush=True)
        del graph, data, out
        torch.cuda.empty_cache()
    print(f"{'ALL OK' if all_ok else 'SOME FAILED'}: {total} cold-L2 fresh-input replays", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
