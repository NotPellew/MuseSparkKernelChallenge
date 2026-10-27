"""Local diagnostic: CN 2 with multicast (evict 0) vs the same paired-barrier protocol without multicast (evict 2)."""
import math, os, sys, time, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, ROOT)
import reference
ns = {"torch": torch, "time": time, "os": os, "math": math}
exec(compile(open(os.path.join(HERE, "zg.py")).read(), "zg.py", "exec"), ns)
assert ns["_zg_build"]() is not None, ns["_ZG_ERR"]
W = reference.generate_weights(reference.WEIGHTS_SEED)
state = {"zg_err": torch.zeros(4, dtype=torch.int32, device="cuda")}
w = W["o"]; n, k = w.shape
enc, why = ns["_zg_encode"](w)
x = torch.randn((128, k), device="cuda").bfloat16()
ref = (x.double() @ w.double().T)
for cfg in [(1, 1, 2, 0), (5, 1, 2, 2), (5, 1, 2, 0), (0, 2, 3, 0), (4, 2, 3, 2), (4, 2, 3, 0)]:
    nt, rw, ncw, d, cn = ns["ZG_VARS"][cfg[0]]
    ns["_zg_geo"](enc, 64 * rw * ncw, cfg[1])
    o = ns["_zg_run"](cfg, x, enc, n, state); torch.cuda.synchronize()
    err = float((o.double() - ref).norm() / ref.norm())
    ts = []
    for _ in range(3):
        t0 = time.time(); ns["_zg_run"](cfg, x, enc, n, state); torch.cuda.synchronize(); ts.append(time.time() - t0)
    print(f"{ns['_zg_fmt'](('zg', cfg)):26s} evict {cfg[3]} {min(ts) * 1e3:9.3f} ms err {err:.1e} flag {int(state['zg_err'].max())}", flush=True)
