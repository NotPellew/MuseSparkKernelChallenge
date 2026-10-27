"""r20 fb checks on a local twin (sm_120, emulation path): the three fb changes.
  T1 WS_MINBS: bs below the bucket's WS_MINBS never calls the fused wsk path, bs at / above it does (bucket edges
     90/91 and 181/182 + the bucket's sizes); every output vs the fp32 reference.
  T2 cooperative launch: WSK_COOP 1 vs 0 give bit-identical outputs, eager and under graph replay with fresh inputs.
  T3 refusal: an oversized cooperative grid is refused (nothing runs), the call falls back to the r19 path eagerly,
     the output is correct, rdy stays 0 and the "[wsk] ... refused" line is printed once.
usage: dev/gpurun .venv-judge/bin/python r20/rev/t_fb.py <twin.py>"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
import harness_local as hl  # noqa: E402
import reference  # noqa: E402

mod = hl.load_module(sys.argv[1])
W = hl.local_weights()
st = mod.prepare(W)
print(f"prepare ws={st.get('ws')} mx={st.get('ws_mx')} minbs={mod.WS_MINBS} coop={mod.WSK_COOP}", flush=True)
assert st.get("ws"), "wsk not active in prepare"
calls = {"n": 0}
_orig = mod._ws_fused


def counting(*a, **k):
    calls["n"] += 1
    return _orig(*a, **k)


mod._ws_fused = counting
bad = 0
# ---- T1
for bs in (64, 65, 89, 90, 91, 92, 128, 180, 181, 182, 256, 362):
    d = reference.generate_input(bs, "ep8", 700 + bs)
    b = mod._bucket(bs)
    want = b in st["ws"] and mod.WS_MINBS.get(b, 0) <= bs <= st["ws_mx"].get(b, 0)
    calls["n"] = 0
    out = mod.kernel_fn(d, st)
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(d, out, W)
    used = calls["n"] > 0
    good = ok and used == want and int(st["rdy"].abs().sum()) == 0
    bad += not good
    print(f"T1 bs{bs:4d} bucket {b:4d} wsk used={used} expected={want} ok={ok} ({msg}) {'OK' if good else 'BAD'}", flush=True)
# ---- T2
for bs in (96, 128, 181, 200, 256):
    d = reference.generate_input(bs, "ep8", 800 + bs)
    outs = {}
    for coop in (1, 0):
        mod.WSK_COOP = coop
        outs[coop] = mod.kernel_fn(d, st).clone()
    torch.cuda.synchronize()
    eq = bool(torch.equal(outs[0], outs[1]))
    mod.WSK_COOP = 1
    x_s, i_s, w_s = d["hidden_states"].clone(), d["topk_ids"].clone(), d["topk_weights"].clone()
    dd = dict(d, hidden_states=x_s, topk_ids=i_s, topk_weights=w_s)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.kernel_fn(dd, st)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        go = mod.kernel_fn(dd, st)
    gok = True
    for r in range(4):
        d2 = reference.generate_input(bs, "ep8", 9000 + 13 * bs + r)
        x_s.copy_(d2["hidden_states"]); i_s.copy_(d2["topk_ids"]); w_s.copy_(d2["topk_weights"])
        g.replay()
        torch.cuda.synchronize()
        ok2, _ = reference.check_implementation(d2, go, W)
        gok = gok and ok2 and int(st["rdy"].abs().sum()) == 0
    del g
    good = eq and gok
    bad += not good
    print(f"T2 bs{bs:4d} coop==plain bitwise {eq}; coop graph x4 fresh inputs ok {gok} {'OK' if good else 'BAD'}", flush=True)
# ---- T3
_grid = mod._wsk_grid
mod._wsk_grid = lambda state, vi, bs: _grid(state, vi, bs) + mod._num_sms()   # more CTAs than can be co-resident
for bs in (128, 256):
    d = reference.generate_input(bs, "ep8", 600 + bs)
    calls["n"] = 0
    out = mod.kernel_fn(d, st)
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(d, out, W)
    good = ok and calls["n"] > 0 and int(st["rdy"].abs().sum()) == 0 and st.get("ws_refused_logged")
    bad += not good
    print(f"T3 bs{bs:4d} oversized coop grid: wsk tried={calls['n'] > 0} fell back ok={ok} ({msg}) rdy=0 "
          f"logged={bool(st.get('ws_refused_logged'))} {'OK' if good else 'BAD'}", flush=True)
mod._wsk_grid = _grid
d = reference.generate_input(128, "ep8", 4242)
out = mod.kernel_fn(d, st)
torch.cuda.synchronize()
ok, msg = reference.check_implementation(d, out, W)
bad += not ok
print(f"T3 after restore bs128 ok={ok}", flush=True)
print("T_FB ALL OK" if bad == 0 else f"T_FB FAILURES {bad}")
