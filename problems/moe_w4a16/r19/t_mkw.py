"""Local (sm_120, emulation path) correctness of the mkw port: prepare (board + mkw self-tests), then every kw entry
vs the fp32 reference (reference.check_implementation) and vs the board path, eager and graph replays with fresh inputs.
usage: dev/gpurun .venv-judge/bin/python r19/t_mkw.py <file.py> [sizes]"""
import importlib.util, os, sys, time
import torch
HERE = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16"
sys.path.insert(0, HERE)
import harness_local as hl
import reference
mod = hl.load_module(sys.argv[1])
mod.MKW_LOCAL_S = int(os.environ.get("MKW_LOCAL_S", "4"))
sizes = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [91, 128, 181, 200, 256, 257, 300, 384, 512, 700, 1024]
LOCAL_TABLE = eval(os.environ["KWT"]) if os.environ.get("KWT") else None
if LOCAL_TABLE is not None:
    mod.KW_TABLE = LOCAL_TABLE
W = hl.local_weights()
t0 = time.time()
st = mod.prepare(W)
print(f"prepare {time.time() - t0:.1f}s kw={sorted(st.get('kw', {}))} mx={st.get('kw_mx')}", flush=True)
bad = 0
for bs in sizes:
    for dist in ("normal", "skewed"):
        d = reference.generate_input(bs, "ep8", 900 + bs, dist=dist)
        b = mod._bucket(bs)
        kw = st["kw"].get(b)
        out = mod.kernel_fn(d, st)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(d, out, W)
        kwsave = st["kw"]
        st["kw"] = {}
        bo = mod.kernel_fn(d, st)   # the board path (chunked above 1024)
        st["kw"] = kwsave
        torch.cuda.synchronize()
        rd = mod._rel(out, bo)
        # graph: capture once, replay with 3 fresh inputs copied in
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
        print(f"bs{bs:5d} {dist:6s} bucket {b:4d} kw={kw} ok={ok} ({msg}) vs_board={rd:.2e} graph3={gok}", flush=True)
print("ALL OK" if bad == 0 else f"FAILURES {bad}")
