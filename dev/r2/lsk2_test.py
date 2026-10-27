"""Local correctness test of the lsk kernel (sm_120): every variant x S x evict on the layer shapes, m 1..32,
vs FP64, probe rows exact; plus graph capture. usage: flock /tmp/okc_gpu.lock python dev/r2/lsk_test.py [--quick]"""
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ns = {"torch": torch, "time": time, "os": os}
exec(open(os.path.join(HERE, "lsk2.py")).read(), ns)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import reference  # noqa: E402

quick = "--quick" in sys.argv
full = "--full" in sys.argv
t0 = time.time()
mod = ns["_lsk_build"]()
assert mod is not None, ns["_LSK_ERR"]
print(f"build {time.time() - t0:.1f}s")
W = reference.generate_weights(reference.WEIGHTS_SEED)
hi = W["router"].to(torch.bfloat16)
lo = (W["router"] - hi.float()).to(torch.bfloat16)
packs = {l: ns["_lsk_pack"](W[l]) for l in ("qkv_gate", "o", "pooler", "unpooler")}
packs["router"] = ns["_lsk_pack_hilo"](hi, lo)
bad, n_ok = [], 0
ms = (1, 8, 16, 32) if quick else (1, 2, 3, 5, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32)
for layer in ("qkv_gate", "o", "pooler", "unpooler", "router"):
    hilo = layer == "router"
    for m in ms:
        data = reference.generate_input(m, layer, seed=11 + m, dist="outliers" if m % 3 == 0 else "normal")
        x = data["x"]
        n = data["config"]["n"]
        k = x.shape[1]
        for var, (nb, rbw, d, hl) in ns["LSK_VARS"].items():
            if hl != hilo or m > 2 * nb * 8 or (m <= (nb // 2) * 8 and nb > 1) or (var not in (8, 9, 11, 15, 16, 17, 18) and m <= nb * 8 and not full):
                continue
            for s in ((1, 2, 4, 8) if not quick else (1, 4)):
                cfg = (var, s, (m + var) % 2, 0)
                if not ns["_lsk_ok"](m, n, k, cfg, hilo):
                    continue
                try:
                    out = ns["_lsk_run"](cfg, x, packs[layer], n, hilo)
                    torch.cuda.synchronize()
                except Exception as e:  # noqa: BLE001
                    bad.append(f"{layer} m{m} {cfg}: {type(e).__name__} {str(e)[:80]}")
                    continue
                ok, msg = reference.check_implementation(data, out, W)
                if not ok:
                    bad.append(f"{layer} m{m} {cfg}: {msg}")
                else:
                    n_ok += 1
print(f"cases ok {n_ok}, bad {len(bad)}")
for b in bad[:20]:
    print("BAD", b)
# graph capture + replay with fresh x
for layer, var, s in (("qkv_gate", 0, 1), ("router", 10, 8), ("unpooler", 3, 2)):
    hilo = layer == "router"
    m = 8
    d1 = reference.generate_input(m, layer, seed=5)
    d2 = reference.generate_input(m, layer, seed=6)
    xs = d1["x"].clone()
    n = d1["config"]["n"]
    cfg = (var, s, 1, 0)
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        ns["_lsk_run"](cfg, xs, packs[layer], n, hilo)
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        go = ns["_lsk_run"](cfg, xs, packs[layer], n, hilo)
    xs.copy_(d2["x"])
    g.replay()
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(d2, go, W)
    print(f"graph {layer} {cfg}: {'OK' if ok else 'FAIL'} {msg}")
    if not ok:
        bad.append("graph")
occ = {v: [mod.lsk_occupancy(v, s, 0) for s in (1, 2, 4, 8)] for v in ns["LSK_VARS"]}
print("occupancy (S=1 CTAs/SM, S>1 clusters):", occ)
print("ALL OK" if not bad else "FAILED")
