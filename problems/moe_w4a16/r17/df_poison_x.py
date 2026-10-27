"""DF sensitivity test: K1 (DF release, DFSLOW build: every 5th CTA sleeps 40 us per task) then K2 (PDL, DF) on a
NaN-poisoned inter; with polls y must be NaN-free, with the MOE_DFNOPOLL control build K2 should read poison.
Also times K1 alone vs K1+K2 (eager events). usage: python r16/df_poison.py <cand.py> bs,..."""
import os, sys, math
import torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import harness_local as H
import reference
mod = H.load_module(sys.argv[1])
mod.VERBOSE = False
w = H.local_weights()
st = mod.prepare(w)
print("mode", st["mode"], flush=True)
for bs in [int(b) for b in sys.argv[2].split(",")]:
    d = reference.generate_input(bs, "ep8", 4242 + bs)
    ids = d["topk_ids"].to(torch.int32).contiguous()
    x = d["hidden_states"].contiguous()
    b = min(mod.BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))
    k1, c1, k2, c2, pdl = mod.DEFAULTS[b][:5]   # the DEFAULTS entry itself (not the self-tested table)
    v1 = mod._vid(*k1[:5], 1, 0, k1[5], k1[6])
    v2 = mod._vid(*k2[:5], 0, 0, k2[5], k2[6])
    if not (mod._smem_ok(v1, bs) and mod._smem_ok(v2, bs)):
        v1, c1, v2, c2 = st["fallback3"][:4]
    print(f"bs{bs} table entry pdl={st['table'][b][4]} (DEFAULTS {pdl})", flush=True)
    df = mod._dfl(pdl)
    bad = 0
    for rep in range(5):
        inter = torch.full((bs * 8, mod.HD), float("nan"), dtype=torch.bfloat16, device="cuda")
        y = torch.zeros((bs * 8, mod.HD), dtype=torch.float32, device="cuda")
        st["rdy"].zero_()
        torch.cuda.synchronize()
        e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        e0.record()
        mod._gemm1(st, v1, mod._grid(v1, bs, c1), ids, x, inter, 0, 32, False, 0, 0, 0, 0, 0, 0, dflow=df, dfl=mod._dff(pdl))
        mod._gemm2(st, v2, mod._grid(v2, bs, c2), ids, inter, y, 0, 32, True, 0, 0, 0, 0, dflow=df, v1=v1, k1grid=mod._grid(v1, bs, c1))
        e2.record()
        torch.cuda.synchronize()
        # rows of y that belong to local pairs
        loc = ((ids >= 0) & (ids < 32)).reshape(-1)
        nan_rows = int(torch.isnan(y[loc]).any(dim=1).sum())
        bad += nan_rows > 0
        if rep == 0:
            print(f"bs{bs} df={df} K1+K2 {e0.elapsed_time(e2)*1e3:.1f} us  nan_rows={nan_rows} "
                  f"rdy={st['rdy'][:8].tolist()}", flush=True)
    print(f"bs{bs}: {bad}/5 runs with poisoned rows", flush=True)
