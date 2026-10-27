"""Local wall-clock per launch of zg variants (sm_120: emulation path; only relative / pathological slowness matters)."""
import math, os, sys, time, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, ROOT)
import reference
ns = {"torch": torch, "time": time, "os": os, "math": math}
exec(compile(open(os.path.join(HERE, "zg.py")).read(), "zg.py", "exec"), ns)
assert ns["_zg_build"]() is not None, ns["_ZG_ERR"]
W = reference.generate_weights(reference.WEIGHTS_SEED)
state = {"zg_err": torch.zeros(4, dtype=torch.int32, device="cuda")}
for layer, cfgs in (("o", [(1, 1, 2, 0), (5, 1, 2, 0), (0, 2, 3, 0), (4, 2, 3, 0)]),
                    ("unpooler", [(0, 1, 3, 0), (4, 1, 2, 0), (1, 2, 2, 0), (5, 2, 2, 0)])):
    w = W[layer]; n, k = w.shape
    enc, why = ns["_zg_encode"](w)
    x = torch.randn((128, k), device="cuda").bfloat16()
    for cfg in cfgs:
        nt, rw, ncw, d, cn = ns["ZG_VARS"][cfg[0]]
        if ns["_zg_geo"](enc, 64 * rw * ncw, cfg[1]) is None:
            print(layer, cfg, "geo over cap"); continue
        try:
            ns["_zg_run"](cfg, x, enc, n, state); torch.cuda.synchronize()
            ts = []
            for _ in range(3):
                t0 = time.time(); ns["_zg_run"](cfg, x, enc, n, state); torch.cuda.synchronize(); ts.append(time.time() - t0)
            print(f"{layer:9s} {ns['_zg_fmt'](('zg', cfg)):24s} {min(ts) * 1e3:9.3f} ms  err flag {int(state['zg_err'].max())}", flush=True)
        except RuntimeError as e:
            print(layer, cfg, "launch error", str(e)[-60:]); torch.cuda.synchronize()
