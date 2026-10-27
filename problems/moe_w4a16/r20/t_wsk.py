"""Local (sm_120, emulation path) correctness of wsk K1: prepare (board + mkw + wsk self-tests), then for every size
the kernel_fn path (wsk where WS_TABLE has the bucket) vs the fp32 reference (reference.check_implementation) and vs
the r19 path, eager and graph replays with 3 fresh inputs copied in.
usage: dev/gpurun .venv-judge/bin/python r20/t_wsk.py <file.py> [sizes]
env: WSV = python list of variants, WST = python dict bucket -> (variant, df), WSK_LOCAL_S (default 2), DISTS"""
import os, sys, time
import torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import harness_local as hl
import reference
mod = hl.load_module(sys.argv[1])
mod.MKW_LOCAL_S = 4
mod.WSK_LOCAL_S = int(os.environ.get("WSK_LOCAL_S", "2"))
if os.environ.get("WSV"):
    mod.WSK_VARIANTS = eval(os.environ["WSV"])
if os.environ.get("WST"):
    mod.WS_TABLE = eval(os.environ["WST"])
sizes = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 3, 6, 8, 11, 12, 16, 22, 23, 24, 32, 33, 45, 46, 64, 91, 128, 181]
dists = os.environ.get("DISTS", "normal,skewed").split(",")
W = hl.local_weights()
t0 = time.time()
st = mod.prepare(W)
print(f"prepare {time.time() - t0:.1f}s ws={st.get('ws')} mx={st.get('ws_mx')} kw={sorted(st.get('kw', {}))}", flush=True)
bad = 0
for bs in sizes:
    for dist in dists:
        d = reference.generate_input(bs, "ep8", 900 + bs, dist=dist)
        b = mod._bucket(bs)
        key = st["ws"].get(b)
        if key is not None and not (getattr(mod, "WS_MINBS", {}).get(b, 0) <= bs <= st["ws_mx"].get(b, 0)):
            key = None   # the dispatch guards (r20 fb WS_MINBS, shared-memory max): this size runs the r19 path
        out = mod.kernel_fn(d, st)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(d, out, W)
        save = st["ws"]
        st["ws"] = {}
        bo = mod.kernel_fn(d, st)   # the r19 path
        st["ws"] = save
        torch.cuda.synchronize()
        rd = mod._rel(out, bo)
        x_s, i_s, w_s = d["hidden_states"].clone(), d["topk_ids"].clone(), d["topk_weights"].clone()
        dd = dict(d, hidden_states=x_s, topk_ids=i_s, topk_weights=w_s)
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(dd, st)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            go = mod.kernel_fn(dd, st)
        gok = True
        for r in range(3):
            d2 = reference.generate_input(bs, "ep8", 5000 + 7 * bs + r, dist=dist)
            x_s.copy_(d2["hidden_states"]); i_s.copy_(d2["topk_ids"]); w_s.copy_(d2["topk_weights"])
            g.replay(); torch.cuda.synchronize()
            ok2, msg2 = reference.check_implementation(d2, go, W)
            gok = gok and ok2
        del g
        bad += (not ok) + (not gok) + (rd > 5e-3)
        print(f"bs{bs:5d} {dist:6s} bucket {b:4d} ws={key} ok={ok} ({msg}) vs_r19={rd:.2e} graph3={gok} rdy={int(st['rdy'].abs().sum())}", flush=True)
print("ALL OK" if bad == 0 else f"FAILURES {bad}")
