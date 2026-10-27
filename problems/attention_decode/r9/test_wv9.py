"""Local (sm_120: WV_EMU) correctness test of r9/wv9.cu through the lab file's helpers: eager + graph replay with
fresh inputs, every emu config x shapes (batch, q_len, sliding, ctx, page, splits). usage: python r9/test_wv9.py <lab.py>"""
import importlib.util
import sys

import torch

spec = importlib.util.spec_from_file_location("lab", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
dev = torch.device("cuda")
mod = m._wv9_module()
cfgs = [int(x) for x in mod.wv9_cfgs()]
dec = lambda c: (c & 255, (c >> 8) & 15, (c >> 12) & 15, (c >> 16) & 15, c >> 20)
CF = [dec(c) for c in cfgs]
only = eval(sys.argv[2]) if len(sys.argv) > 2 else None
SHAPES = [(2, 8, False, 3000, 1, 3), (3, 5, False, 1000, 16, 2), (1, 8, False, 5000, 1, 8), (2, 8, True, 3000, 1, 2),
          (4, 1, False, 700, 64, 3), (2, 3, True, 1500, 1, 2), (1, 8, False, 10, 1, 4), (5, 8, False, 2049, 1, 1),
          (2, 7, True, 2100, 16, 3), (5, 8, False, 300, 1, 3), (3, 8, False, 40, 1, 13), (7, 2, True, 2500, 1, 9)]
bad = 0
for (B, L, sl, ctx, page, ns) in SHAPES:
    data = m._synth(B, L, sl, dev, seed=B * 100 + L, ctx=ctx, page=page)
    bs = list(range(B))
    for c in CF:
        if only is not None and c not in only:
            continue
        diag = c[4] & 3
        if (c[4] & 512) and ns > 8:  # CLM: cluster size = splits (portable <= 8 on the 5070 Ti)
            continue
        try:
            prof = torch.zeros((B * ns * 16 + 64 * 16,), dtype=torch.int64, device=dev) if c[4] & 8 else None
            out = m._run_wv9(data, ns, c, prof=prof)
            torch.cuda.synchronize()
            if diag:
                print(f"B{B} L{L} {'s' if sl else 'f'} ctx{ctx} p{page} {m._fmt9(ns, c)}: ran (diag)", flush=True)
                continue
            err, kerr = m._self_check(data, out, bs, qf8=True)
            # graph: capture once, fresh qkv, replay, check again
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                m._run_wv9(data, ns, c, prof=prof)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            holder = {}
            with torch.cuda.graph(g):
                holder["o"] = m._run_wv9(data, ns, c, prof=prof)
            errs = []
            for r in range(3):
                data["qkv"].copy_((torch.randn_like(data["qkv"].float()) * 2).to(torch.bfloat16))
                g.replay()
                torch.cuda.synchronize()
                errs.append(m._self_check(data, holder["o"], bs, qf8=True)[0])
            ok = err < 0.03 and max(errs) < 0.03 and kerr < (0.02 if c[4] & 16 else 1e-6)  # FUSE: own rope/quant (CACHE_TOL 8e-2)
            bad += not ok
            print(f"B{B} L{L} {'s' if sl else 'f'} ctx{ctx} p{page} {m._fmt9(ns, c)}: err {err:.4f} graph {max(errs):.4f} "
                  f"kerr {kerr:.1e} {'OK' if ok else 'BAD'}", flush=True)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"B{B} L{L} {'s' if sl else 'f'} ctx{ctx} p{page} {m._fmt9(ns, c)}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
print("ALL OK" if bad == 0 else f"{bad} BAD")
