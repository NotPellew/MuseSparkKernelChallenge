"""Optional exclusive in-layer A/B of cand_o12b_frozen.py against cand_o11a_cz_frozen.py.

Not a freeze and not an adopt. The two prepares run one at a time: a single 80k a9
self-check has held about 134 GiB, so both states are not kept together. Measurement
ctx is 8192 (O12B_AB_CTX). Sliding routes still see span 2048, so T256s takes the baked
wv9 pf route. Full-layer a9 is tuned at 83000 and does not engage at this ctx. T256
still takes wsk. Shapes are T128 and T256, sliding and full.

usage (repo root, exclusive lane): python3 problems/decode_layer/o15/h200_ab_o12b.py
"""
from __future__ import annotations

import gc
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
sys.path.insert(0, LAYER)

import local_check as lc  # noqa: E402
import reference  # noqa: E402

CTX = int(os.environ.get("O12B_AB_CTX", "8192"))
ROUNDS = 4
REPS = 8
SHAPES = (
    ("T128s", 16, 8, "sliding"),
    ("T128f", 16, 8, "full"),
    ("T256s", 32, 8, "sliding"),
    ("T256f", 32, 8, "full"),
)
FILES = (
    ("o12b", os.path.join(LAYER, "cand_o12b_frozen.py")),
    ("o11a", os.path.join(LAYER, "cand_o11a_cz_frozen.py")),
)


def capture(mod, state, data):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        mod.kernel_fn(data, state)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = mod.kernel_fn(data, state)
    torch.cuda.synchronize()
    return graph, out


def measure(mod, state, weights, tag, batch, q_len, layer, seed):
    text = (f"batch {batch}, ctx {CTX}, layer {layer}, page 1, q_len {q_len}, dist soft"
            + (", spread agentic" if batch > 1 else ""))
    case = lc.parse_case(text, seed)
    data0 = lc.make_data(case, weights)
    ok, msg = lc.check(mod, state, case, weights)
    data = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in data0.items()}
    graph, out = capture(mod, state, data)
    graph.replay()
    torch.cuda.synchronize()
    expect = tuple(t.clone() for t in out)
    rdy = state["ms"]["rdy"]
    flush = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda")
    samples = []
    worst = 0.0
    for _ in range(ROUNDS):
        for _i in range(REPS):
            flush.sum()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            torch.cuda.synchronize()
            if int(rdy.abs().sum()) != 0:
                return None, f"rdy {int(rdy.abs().sum())}"
            eh = mod._rel(out[0], expect[0])
            es = mod._rel(out[1], expect[1])
            worst = max(worst, eh, es)
            if eh >= 1e-3 or es >= 1e-3 or not torch.equal(out[2], expect[2]):
                return None, f"replay h {eh:.2e} s {es:.2e} ids differ"
            samples.append(a.elapsed_time(b) * 1e3)
    del graph, out, expect, data, data0, flush
    med = statistics.median(samples)
    print(f"[o12b-ab] {tag} {layer} eager_ok={ok} median {med:.1f} us worst_rel {worst:.2e} | {msg}", flush=True)
    return med, None


def main():
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    medians = {}
    failed = False
    for name, path in FILES:
        mod = lc.load_module(path)
        t0 = time.time()
        state = mod.prepare({k: v.clone() for k, v in weights.items()})
        torch.cuda.synchronize()
        gib = torch.cuda.memory_allocated() / 2**30
        print(f"[o12b-ab] {name} prepare {time.time() - t0:.1f}s mem {gib:.2f} GiB", flush=True)
        if gib > 120:
            print(f"[o12b-ab] FAIL {name} allocated {gib:.1f} GiB; lower O12B_AB_CTX", flush=True)
            sys.exit(1)
        for i, (tag, batch, q_len, layer) in enumerate(SHAPES):
            med, err = measure(mod, state, weights, f"{name} {tag}", batch, q_len, layer, 5100 + i)
            if med is None:
                failed = True
                print(f"[o12b-ab] FAIL {name} {tag}: {err}", flush=True)
            else:
                medians[(name, tag)] = med
        del state, mod
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    for tag, _b, _q, _layer in SHAPES:
        a = medians.get(("o12b", tag))
        b = medians.get(("o11a", tag))
        if a is None or b is None or b <= 0:
            failed = True
            print(f"[o12b-ab] {tag} ratio unavailable", flush=True)
            continue
        print(f"[o12b-ab] {tag} o12b {a:.1f} us o11a {b:.1f} us ratio {a / b:.4f}", flush=True)
    print("[o12b-ab] SOME FAILED" if failed else "[o12b-ab] ALL MEASURED", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
