"""Independent cross-check of a compression candidate's prepare()-time guard + fallback on adversarial weights
(local, read-only use of the candidate file). For each weight set: prepare(), print which layers got compressed
entries, then kernel_fn (eager and one CUDA-graph replay with fresh inputs) on m in NEARBY for every layer vs
reference.check_implementation.
usage: dev/gpurun .venv-judge/bin/python dev/r7c/xval_guard.py <cand.py>"""
import importlib.util
import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dev", "r5"))
import mock_libs  # noqa: E402

mock_libs.install()
import reference  # noqa: E402

spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
MS = [1, 2, 4, 8, 12, 16, 24, 32, 33, 64, 128, 256]
LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")
KIND = ("lzk", "clsk", "lskc", "comp", "cz")


def sets():
    base = reference.generate_weights(777)
    yield "seed777", base
    g = torch.Generator(device="cuda").manual_seed(5)
    w = {k: v.clone() for k, v in base.items()}
    p = w["pooler"].view(-1)
    idx = torch.randint(0, p.numel(), (p.numel() // 200,), device="cuda", generator=g)
    p[idx] = (torch.randn(idx.numel(), device="cuda", generator=g) * 1e-30).to(torch.bfloat16)  # 0.5% exceptions
    yield "pooler 0.5% tiny", w
    w = {k: v.clone() for k, v in base.items()}
    w["qkv_gate"][32:48, ::100] = 0  # one 16-row block with 16*82 exact zeros (exceptions)
    yield "qkv block of 1312 zeros", w
    w = {k: (v * 2.0 ** -40 if v.dtype == torch.bfloat16 else v) for k, v in base.items()}
    yield "bf16 layers x 2^-40", w
    w = {k: (v * 2.0 ** 20 if v.dtype == torch.bfloat16 else v) for k, v in base.items()}
    yield "bf16 layers x 2^20", w
    w = {k: v.clone() for k, v in base.items()}
    w["o"][5, 7] = 3.0e38  # huge but finite single weight
    w["unpooler"][100, 3] = -2.0 ** -133  # subnormal
    yield "o 3e38 + unpooler subnormal", w


def comp_entries(state):
    return sorted(f"{l[:3]}{m}:{c[0]}" for (l, m), c in state["table"].items() if c[0] in KIND)


total_bad = 0
for name, w in sets():
    state = mod.prepare({k: v.clone() for k, v in w.items()})
    ce = comp_entries(state)
    bad = []
    for layer in LAYERS:
        for m in MS:
            for dist in ("normal", "outliers"):
                data = reference.generate_input(m, layer, seed=31 + m, dist=dist)
                out = mod.kernel_fn(data, state)
                torch.cuda.synchronize()
                ok, msg = reference.check_implementation(data, out, w)
                if not ok and "x 3e38" not in name:
                    bad.append(f"{layer} m{m} {dist}: {msg[:90]}")
        for m in (1, 8, 16, 32):  # graph replay with fresh inputs
            data = reference.generate_input(m, layer, seed=3 + m)
            static = {"x": data["x"].clone(), "config": data["config"]}
            mod.kernel_fn(static, state)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gout = mod.kernel_fn(static, state)
            static["x"].copy_(reference.generate_input(m, layer, seed=99 + m)["x"])
            g.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(static, gout, w)
            if not ok:
                bad.append(f"graph {layer} m{m}: {msg[:90]}")
    total_bad += len(bad)
    print(f"[xval] {name}: compressed entries {len(ce)} {' '.join(ce)} | {len(bad)} failures", flush=True)
    for b in bad[:8]:
        print("   FAIL", b, flush=True)
    del state
    torch.cuda.empty_cache()
print(f"[xval] {'ALL OK' if total_bad == 0 else str(total_bad) + ' FAILED'}")
