"""Local correctness test of the sk kernel (any GPU): every sk candidate of every SK shape + extra configs at nearby m,
3 calls each (self-resetting workspace), vs the judge's check; workspace/counters must be zero afterwards; graph replay.
usage: dev/gpurun .venv-judge/bin/python dev/r2/sk_test.py <cand.py> [--quick]"""
import importlib.util
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import mock_libs  # noqa: E402

mock_libs.install()
import reference  # noqa: E402

spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
quick = "--quick" in sys.argv
W = reference.generate_weights(reference.WEIGHTS_SEED)
mod.SK_TUNE = False
mod.LSK_TUNE = False if hasattr(mod, "LSK_TUNE") else None
mod.TMA_TUNE = False if hasattr(mod, "TMA_TUNE") else None
st = mod.prepare({k: v.clone() for k, v in W.items()})
bad, nok = [], 0
t0 = time.time()
for layer, b in mod.SK_SHAPES:
    i = mod.M_BUCKETS.index(b)
    lo = mod.M_BUCKETS[i - 1] + 1 if i else 1
    ms = sorted({lo, b, (lo + b) // 2}) if not quick else [b]
    nf, k = W[layer].shape
    inc = st["table"][(layer, b)]
    cands = mod._sk_cands(layer, b, mod._n_for(layer, b, nf), k, inc)
    extra = [("sk", (64, 16 if b <= 16 else 32, 128, 5, 4, 3, 0, 0, 0)), ("sk", (32, 16 if b <= 16 else 32, 128, 97, 4, 3, 1, 1, 1))]
    if b <= 32:
        cands += extra
    for c in cands:
        for m in ms:
            n = mod._n_for(layer, m, nf)
            c0 = c
            c = mod._try_choice(c0, layer, torch.zeros((m, k), device="cuda", dtype=torch.bfloat16), n, st)
            if c is None:
                bad.append(f"{layer} b{b} m{m} {mod._fmt(c0)}: try_choice None")
                c = c0
                continue
            for rep in range(3):
                data = reference.generate_input(m, layer, seed=31 * m + rep, dist="outliers" if rep == 1 else "normal")
                out = mod._run(c, layer, data["x"], n, st)
                torch.cuda.synchronize()
                ok, msg = reference.check_implementation(data, out, W)
                if not ok:
                    bad.append(f"{layer} b{b} m{m} rep{rep} {mod._fmt(c)}: {msg}")
                else:
                    nok += 1
            ws, cnt = st["sk_slots"][(layer, b, c[1])]
            c = c0
            if int(cnt.abs().sum()) != 0 or (c[1][7] == 1 and float(ws.abs().sum()) != 0.0):
                bad.append(f"{layer} b{b} m{m} {mod._fmt(c)}: workspace not reset")
print(f"[sk_test] eager cases ok {nok}, bad {len(bad)} ({time.time() - t0:.0f}s)")
for x in bad[:25]:
    print("BAD", x)
# graph capture/replay with fresh inputs, several replays
gbad = 0
for layer, b, c in (("router", 8, ("sk", (32, 16, 128, 8, 4, 4, 1, 0, 0))), ("router", 256, ("sk", (64, 64, 64, 8, 4, 4, 1, 1, 0))),
                    ("qkv_gate", 1, ("sk", (64, 16, 256, mod.NUM_SMS, 4, 4, 1, 1, 1))), ("pooler", 16, ("sk", (64, 16, 256, 3, 4, 4, 1, 0, 0)))):
    nf, k = W[layer].shape
    n = mod._n_for(layer, b, nf)
    c = mod._try_choice(c, layer, torch.zeros((b, k), device="cuda", dtype=torch.bfloat16), n, st)
    assert c is not None
    xs = reference.generate_input(b, layer, seed=1)["x"].clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod._run(c, layer, xs, n, st)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        go = mod._run(c, layer, xs, n, st)
    for rep in range(4):
        d = reference.generate_input(b, layer, seed=50 + rep)
        xs.copy_(d["x"])
        g.replay()
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(d, go, W)
        gbad += not ok
        if not ok:
            print("GRAPH BAD", layer, b, mod._fmt(c), msg)
print(f"[sk_test] graph bad {gbad}")
print("[sk_test] ALL OK" if not bad and not gbad else "[sk_test] FAILED")
