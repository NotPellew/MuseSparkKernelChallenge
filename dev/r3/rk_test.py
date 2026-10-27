"""Local correctness test of rk / tmap (sm_120 or H200): every candidate config of the sweep at m in its bucket and
nearby, vs reference.check_implementation; plus CUDA-graph capture/replay with fresh x (PDL fill inside a graph).
usage: dev/gpurun .venv-judge/bin/python dev/r3/rk_test.py <cand.py> [--quick]"""
import importlib.util
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import reference  # noqa: E402

spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
quick = "--quick" in sys.argv
t0 = time.time()
assert mod._rk_build() is not None, mod._RK_ERR
print(f"build {time.time() - t0:.1f}s")
W = reference.generate_weights(reference.WEIGHTS_SEED)
hi = W["router"].to(torch.bfloat16)
lo = (W["router"] - hi.float()).to(torch.bfloat16)
state = {"router_hi": hi.contiguous(), "router_lo": lo.contiguous(), "rkp": mod._lsk_pack_hilo(hi, lo),
         "ws": torch.empty(16, device="cuda"), "cnt": torch.zeros(16, dtype=torch.int32, device="cuda")}
state.update({l: W[l] for l in ("qkv_gate", "o", "pooler", "unpooler")})
mod._rk_packs(state, W)
mod._set_smem_caps()
occ = []
for var in sorted(mod.RK_VARS):
    for sc in (1, 2, 4, 8, 16):
        occ.append(f"{var}/{sc}:{mod._RK.rk_clusters(var, sc, 0)}")
print("occupancy (CTAs/SM for sc=1, else max clusters):", " ".join(occ))
cands = {}
for layer, b in mod.RK_SHAPES:
    for c in mod._rk_cands(layer, b, None):
        cands.setdefault((layer, c), set()).add(b)
ms_all = {1: (1, 2), 8: (8, 3, 5), 16: (9, 12, 16), 32: (17, 24, 31, 32), 64: (33, 48, 64), 128: (65, 100, 127, 128), 256: (129, 200, 255, 256)}
if quick:
    ms_all = {1: (1,), 8: (8, 5), 16: (16, 11), 32: (32, 20), 64: (64, 40), 128: (128, 100), 256: (256, 200)}
bad, ok_n, skipped = [], 0, []
for (layer, c), bs in cands.items():
    for b in sorted(bs):
        for m in ms_all[b]:
            data = reference.generate_input(m, layer, seed=31 + m, dist="outliers" if m % 2 else "normal")
            x = data["x"]
            nn = data["config"]["n"]
            try:
                out = mod._run(c, layer, x, nn, state)
                torch.cuda.synchronize()
            except Exception as e:  # noqa: BLE001
                skipped.append(f"{layer} {mod._fmt(c)} m{m}: {str(e)[:70]}")
                torch.cuda.synchronize()
                break
            ok, msg = reference.check_implementation(data, out, W)
            # twice: nothing carried over between calls
            out2 = mod._run(c, layer, x, nn, state)
            torch.cuda.synchronize()
            same = torch.equal(out, out2) if c[0] == "rk" and c[1][2] == 1 else torch.allclose(out, out2, rtol=1e-4, atol=1e-6)
            if ok and same:
                ok_n += 1
            else:
                bad.append(f"{layer} {mod._fmt(c)} m{m}: ok={ok} same={same} {msg}")
print(f"cases ok {ok_n}, bad {len(bad)}, not runnable here {len(skipped)}")
for s in skipped:
    print("SKIP", s)
for s in bad[:30]:
    print("BAD", s)
# graph capture + replay with fresh x (PDL zero-fill inside the graph), then a second shape in the same graph
gbad = 0
for (layer, c), bs in list(cands.items()):
    b = max(bs)
    x = reference.generate_input(b, layer, seed=5)["x"].clone()
    nn = reference.generate_input(b, layer, seed=5)["config"]["n"]
    try:
        mod._run(c, layer, x, nn, state)
        torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        torch.cuda.synchronize()
        continue
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod._run(c, layer, x, nn, state)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        go = mod._run(c, layer, x, nn, state)
        go2 = mod._run(c, layer, x, nn, state)
    for rep in range(3):
        d = reference.generate_input(b, layer, seed=77 + rep, dist="outliers" if rep % 2 else "normal")
        x.copy_(d["x"])
        g.replay()
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(d, go, W)
        ok2, msg2 = reference.check_implementation(d, go2, W)
        if not (ok and ok2):
            gbad += 1
            print(f"GRAPH BAD {layer} {mod._fmt(c)} m{b} rep{rep}: {msg} | {msg2}")
print(f"graph: {gbad} bad")
print("ALL OK" if not bad and not gbad else "FAILED")
