"""DFL poison gate of the wsk K1 -> board DFL K2 edge (local, emulation path). Every call: torch.empty floating
buffers (inter, y, out) come back NaN-filled; the consumers of every 5th K1 CTA sleep WSK_SLOW us per task before
their inter stores. Real: K2 polls rdy[e] up to k1_need = chunks x NRBG -> 0 poisoned, rdy 0 after every call.
Control (CTRL=1): K2 is told NRBG = 1 (k1_need too small) -> it reads inter before K1 finished -> poisoned.
usage: dev/gpurun .venv-judge/bin/python r20/poison_wsk.py <file.py>     env: WSV, WST, CTRL, SLOW, SIZES"""
import os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import harness_local as hl
import reference
mod = hl.load_module(sys.argv[1])
mod.MKW_LOCAL_S = 4
mod.WSK_LOCAL_S = int(os.environ.get("WSK_LOCAL_S", "2"))
mod.WSK_VARIANTS = eval(os.environ["WSV"])
mod.WS_TABLE = eval(os.environ["WST"])
W = hl.local_weights()
st = mod.prepare(W)
print("ws", st["ws"], flush=True)
assert st["ws"], "no wsk bucket passed its self-test"
mod.WSK_SLOW = int(os.environ.get("SLOW", "40"))
ctrl = os.environ.get("CTRL", "0") == "1"
if ctrl:
    mod._ws_nrbg = lambda state, key: 1      # board DFL K2: k1_need too small
    mod._WSK_TEST["k2nrbg"] = 1              # wsk K2: k1_need too small
orig_empty = torch.empty
def nan_empty(*a, **k):
    t = orig_empty(*a, **k)
    if t.is_floating_point():
        t.fill_(float("nan"))
    return t
torch.empty = nan_empty
sizes = [int(v) for v in os.environ.get("SIZES", "6,8,11,12,16,22,24,33,46,64,91,128,181").split(",")]
pois = tot = 0
rdy_bad = 0
for bs in sizes:
    for dist in ("normal", "skewed"):
        for r in range(2):
            d = reference.generate_input(bs, "ep8", 31 + 13 * bs + r, dist=dist)
            out = mod.kernel_fn(d, st)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(d, out, W)
            nan = not bool(torch.isfinite(out).all())
            rd = int(st["rdy"].abs().sum())
            rdy_bad += rd != 0
            tot += 1
            pois += (not ok) or nan
            if (not ok) or nan or rd:
                print(f"bs{bs} {dist} r{r}: ok={ok} nan={nan} rdy={rd} {msg[:60]}", flush=True)
            if rd:
                st["rdy"].zero_()
torch.empty = orig_empty
print(f"{'CONTROL' if ctrl else 'REAL'} slow={mod.WSK_SLOW}us: poisoned {pois}/{tot}, rdy nonzero after {rdy_bad} calls")
