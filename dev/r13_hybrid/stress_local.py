#!/usr/bin/env python3
"""Extreme finite BF16 inputs through the hybrid, graph-replayed.

Local GPU is sm_120, so OKC_HYB_SKIP must be set and this checks our own route
(the fallback). v18's route is stress-tested inside prepare on the judge.
Usage: OKC_HYB_SKIP=1 .venv-judge/bin/python dev/r13_hybrid/stress_local.py <cand>
"""
from __future__ import annotations

import importlib.util
import os
import sys

import torch

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dev", "r5"))
import mock_libs  # noqa: E402
import reference  # noqa: E402

mock_libs.install()
os.environ["OKC_HYB_SKIP"] = "1"

LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")
SCORED = (1, 8, 16, 32, 128, 256)


def load(path):
    spec = importlib.util.spec_from_file_location("cand_hyb", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cases(m, k, dev):
    spike = torch.zeros((m, k), device=dev, dtype=torch.bfloat16)
    spike[0, 0] = torch.finfo(torch.bfloat16).max
    dense = torch.empty((m, k), device=dev, dtype=torch.bfloat16)
    dense.fill_(4096)
    tiny = torch.empty((m, k), device=dev, dtype=torch.bfloat16)
    tiny.fill_(torch.finfo(torch.bfloat16).tiny)
    return ("spike", spike), ("dense4k", dense), ("tiny", tiny)


def replay(mod, data, state, weights, router):
    static = {"x": data["x"].clone(), "config": data["config"]}
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.kernel_fn(static, state)
        mod.kernel_fn(static, state)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    hold = {}

    def cap():
        hold["y"] = mod.kernel_fn(static, state)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cap()
    hold["y"].fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    out = hold["y"]
    w = weights[data["config"]["layer"]][: data["config"]["n"]]
    ref = static["x"].double() @ w.double().T
    limit = float(torch.finfo(out.dtype).max)
    comparable = torch.isfinite(ref) & (ref.abs() <= limit)
    bad = not bool(torch.isfinite(out.double()[comparable]).all())
    del g
    return bad, int(comparable.sum()), router


def main():
    path = sys.argv[1]
    mod = load(path)
    weights = reference.generate_weights(5151)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    if state.get("hyb_m"):
        print("[stress] unexpected v18 adopt under OKC_HYB_SKIP", state.get("hyb_m"))
        return 1
    dev = weights["router"].device
    fails = 0
    for layer in LAYERS:
        for m in SCORED:
            data0 = reference.generate_input(m, layer, seed=11)
            n, k = data0["config"]["n"], data0["x"].shape[1]
            for name, x in cases(m, k, dev):
                data = {"x": x, "config": dict(data0["config"])}
                try:
                    bad, ncmp, _ = replay(mod, data, state, weights, layer == "router")
                except Exception as exc:  # noqa: BLE001
                    fails += 1
                    print("[stress] FAIL %s m=%d %s %s: %s" % (layer, m, name, type(exc).__name__, str(exc)[:120]))
                    try:
                        torch.cuda.synchronize()
                    except Exception:  # noqa: BLE001
                        print("[stress] device poisoned")
                        return 1
                    continue
                if bad:
                    fails += 1
                    print("[stress] FAIL %s m=%d %s nonfinite where ref fits (%d comparable)" % (layer, m, name, ncmp))
                else:
                    print("[stress] ok %s m=%d %s comparable=%d" % (layer, m, name, ncmp))
    print("[stress] fails", fails)
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
